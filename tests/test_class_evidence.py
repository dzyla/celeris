# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The class gallery's measured facts (classevidence.py): signal, share of particles with a neighbouring pick and
straight-edge fit per class, kept as a file by the job, read (never computed) by the gallery, the API and its sorts;
an older job without the file shows nothing. CPU only, seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_class_evidence.py
"""
import numpy as np
import pytest

import celeris as cel
from celeris import autoselect, classevidence as ce

B, APIX, MASK = 64, 4.0, 200.0
K, N = 4, 200


@pytest.fixture()
def job(tmp_path, monkeypatch):
    from celeris.jobs import Class2DSettings
    from celeris.jobspec import params_of
    rng = np.random.default_rng(2)
    p = cel.open(str(tmp_path / "prj"), create=True)
    s = p.store
    y, x = np.mgrid[:B, :B] - B // 2
    imgs = np.stack([np.exp(-(x ** 2 + y ** 2) / 120.0) + 0.02 * rng.standard_normal((B, B)) for _ in range(K - 1)]
                    + [(x > 4).astype(float) + 0.02 * rng.standard_normal((B, B))]).astype(np.float32)   # last: an edge
    cls = np.repeat(np.arange(K), N).astype(np.int32)
    movie = np.repeat(np.arange(K), N)
    c2 = s.new_job("Class2D", params_of(Class2DSettings()), [], "sim")
    s.table(c2, "particles").write(dict(uid=np.arange(len(cls), dtype=np.int64), cls=cls), movie.astype(np.int64))
    s.write_mrc(c2.out("classes.mrcs"), imgs, APIX)
    table = [dict(cls=k + 1, particles=N, conf=0.9, res_a=12.0, signal_nats=100.0 - 30 * k) for k in range(K)]
    summ = dict(particles=len(cls), classes=K, mask_a=MASK, table=table)
    s.set_status(c2, "finished", summ)
    # positions: class 1's particles 100 A apart on a line (all neighbours, under 0.6 x 200 A), class 2's 1000 A apart
    xy = np.zeros((len(cls), 2))
    xy[:, 0] = np.where(cls == 0, 100.0, 1000.0) * np.tile(np.arange(N), K)
    xy[:, 1] = 7.0
    monkeypatch.setattr(autoselect, "_measured_positions", lambda project, job_: (np.arange(len(cls), dtype=np.int64), xy))
    return p, s.job(c2.id), summ


def test_facts_are_measured_and_kept(job):
    p, c2, summ = job
    rec = ce.compute(p.store, c2, summ)
    rows = {r["cls"]: r for r in rec["classes"]}
    assert rows[1]["near_pick_share"] == 1.0 and rows[2]["near_pick_share"] == 0.0
    assert rows[1]["signal_nats"] == 100.0 and rows[4]["signal_nats"] == 10.0
    assert rows[4]["edge_r2"] > 0.8 > rows[1]["edge_r2"]
    assert c2.find(ce.RESULT) is None
    ce.keep(c2, rec)
    assert ce.read(c2)[1]["near_pick_share"] == 1.0


def test_gallery_sorts_and_api_columns_read_the_file_only(job, monkeypatch):
    from celeris.gallery import class_gallery
    p, c2, summ = job
    ce.keep(c2, ce.compute(p.store, c2, summ))
    monkeypatch.setattr(ce, "compute", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed on a poll")))
    monkeypatch.setattr(autoselect, "neighbour_overlap", lambda *a, **k: (_ for _ in ()).throw(AssertionError("computed")))
    sig = [c["cls"] for c in class_gallery(p.store, c2.name, sort="signal")["classes"]]
    assert sig == [1, 2, 3, 4]
    nb = class_gallery(p.store, c2.name, sort="neighbours")["classes"]
    assert nb[-1]["cls"] == 1 and nb[-1]["near_pick_share"] == 1.0
    assert class_gallery(p.store, c2.name, sort="edge")["classes"][-1]["cls"] == 4
    t = p.job(c2.id).classes(sort="signal").table
    assert list(t["cls"]) == [1, 2, 3, 4] and {"signal_nats", "near_pick_share", "edge_r2"} <= set(t)
    assert list(p.job(c2.id).classes(sort="neighbours").table["cls"])[-1] == 1


def test_an_older_job_shows_nothing(job):
    from celeris.gallery import class_gallery
    p, c2, _ = job
    assert c2.find(ce.RESULT) is None and ce.read(c2) == {}
    g = class_gallery(p.store, c2.name)
    assert all("signal_nats" not in c and "near_pick_share" not in c for c in g["classes"])
    t = p.job(c2.id).classes().table
    assert t["signal_nats"].isna().all()


def test_no_positions_leaves_the_neighbour_fact_out(job, monkeypatch):
    p, c2, summ = job
    monkeypatch.setattr(autoselect, "_measured_positions", lambda *a: None)
    rec = ce.compute(p.store, c2, summ)
    assert all("near_pick_share" not in r and "signal_nats" in r for r in rec["classes"])


def test_empty_class_helical_and_single_class(job, monkeypatch):
    p, c2, summ = job
    summ = dict(summ, table=[dict(r, particles=0) if r["cls"] == 2 else r for r in summ["table"]])
    rows = {r["cls"]: r for r in ce.compute(p.store, c2, summ)["classes"]}
    assert "near_pick_share" not in rows[2] and "near_pick_share" in rows[1]
    rec = ce.compute(p.store, c2, dict(summ, helical_2d={}))
    assert all("edge_r2" in r for r in rec["classes"])      # an empty dict: not helical
    rec = ce.compute(p.store, c2, dict(summ, helical_2d=dict(tube_a=100.0)))
    assert all("edge_r2" not in r and "near_pick_share" not in r and "signal_nats" in r for r in rec["classes"])


def test_a_class_without_measured_positions_has_no_neighbour_fact(job, monkeypatch):
    """Positions measured for a part of the particles only (a joined set: picks and an imported stack): a class none of
    whose particles has one gets no neighbour share - it read 0, as a class whose particles all stand alone."""
    p, c2, summ = job
    n = K * N
    xy = np.zeros((n, 2))
    xy[:, 0] = 1000.0 * np.arange(n)
    have = np.arange(n)[np.repeat(np.arange(K), N) != 2]                   # class 3's particles: no positions
    monkeypatch.setattr(autoselect, "_measured_positions", lambda project, job_: (have.astype(np.int64), xy[have]))
    near = autoselect.neighbour_overlap(p.store, c2, MASK, K)
    assert np.isnan(near[2]) and (near[[0, 1, 3]] == 0.0).all()
    rows = {r["cls"]: r for r in ce.compute(p.store, c2, summ)["classes"]}
    assert "near_pick_share" not in rows[3] and rows[1]["near_pick_share"] == 0.0
    ce.keep(c2, ce.compute(p.store, c2, summ))                             # (and the file is kept: no NaN in it)
    assert ce.read(c2)[1]["near_pick_share"] == 0.0


def test_neighbour_share_by_micrograph(job, monkeypatch):
    """Neighbours count on the same micrograph only, whatever the order of the particles."""
    p, c2, _ = job
    n = K * N
    xy = np.zeros((n, 2))                                                  # every particle at one place ...
    s = p.store
    perm = np.random.default_rng(5).permutation(n)
    movie = np.arange(n)                                                   # ... each on a micrograph of its own,
    movie[perm[:20]] = 10 ** 6                                             # but 20 of them, which share one
    cls = np.repeat(np.arange(K), N).astype(np.int32)
    s.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=cls), movie.astype(np.int64))
    monkeypatch.setattr(autoselect, "_measured_positions", lambda project, job_: (np.arange(n, dtype=np.int64), xy))
    near = autoselect.neighbour_overlap(s, c2, MASK, K)
    want = np.bincount(cls[perm[:20]], minlength=K) / N
    assert np.allclose(near, want)


def test_neighbour_share_of_a_kept_round_reads_its_labels(job, monkeypatch):
    """A continuous Class2D's kept round (live_round: uid, cls, movie) is judged by its own labels, not the job's table,
    which the next round may already have rewritten (as detector_classes)."""
    p, c2, _ = job
    n = K * N
    xy = np.zeros((n, 2))
    xy[:, 0] = 1000.0 * np.arange(n)
    xy[1, 0] = xy[0, 0]                                                    # particles 0 and 1: one spot, one micrograph
    s = p.store
    movie = np.zeros(n, np.int64)
    s.table(c2, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=np.zeros(n, np.int32)), movie)
    monkeypatch.setattr(autoselect, "_measured_positions", lambda project, job_: (np.arange(n, dtype=np.int64), xy))
    cls = np.repeat(np.arange(K), N).astype(np.int32)                      # the round: 0 and 1 in class 1 of K
    kept = dict(uid=np.arange(n, dtype=np.int64), cls=cls, movie=movie)
    near = autoselect.neighbour_overlap(s, c2, MASK, K, kept=kept)
    assert near[0] == 2 / N and (near[1:] == 0.0).all()
    table = autoselect.neighbour_overlap(s, c2, MASK, K)                   # the job's table: everything in class 1
    assert table[0] == 2 / n and np.isnan(table[1:]).all()


def test_filament_segments_classified_without_the_helical_prior_get_no_ring_facts(job, monkeypatch):
    """Segments of a filament Pick classified with helical off: the summary has no helical_2d, but the segments still
    overlap by design and lie as a band across the ring - no neighbour share, no edge fit."""
    p, c2, summ = job
    s = p.store
    pick = s.new_job("Pick", dict(filament_width_a=100.0), [], "fil")
    monkeypatch.setattr(type(s), "ancestor", lambda self, j, types: pick if "Pick" in types else None)
    rec = ce.compute(s, c2, summ)
    assert all("edge_r2" not in r and "near_pick_share" not in r and "signal_nats" in r for r in rec["classes"])
