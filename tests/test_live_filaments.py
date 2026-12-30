# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Traced filaments in a Live session (CPU, ~30 s; simulated filament micrographs as tests/test_helical_pick.py): a
filament Pick (filament_width_a) and its Extract running live as one chain (pipeline._live) take each micrograph the
MotionCtf makes after they started; the segments keep psi_prior_deg / filament_id / track_len_a into the particles and
RELION's helical columns, no region filter; a threshold changed on the running Pick keeps or drops whole filaments
(pickthreshold); duplicates are half a segment step apart and gold-standard halves keep a filament in one half, also for
segments that join a continuous refinement in a later round (jobs.filament_new_halves); a continuous 2D round on the
segments gets their in-plane priors and the filament mask (helical auto, jobs.class2d_diameter); the Live page's pick
stage given a filament Pick in place of a blob Pick rewires the extract stage with a box made for the filaments.

    pytest -q tests/test_live_filaments.py
"""
import threading
import time

import numpy as np
import pytest

from celeris import filament as fl
from celeris import jobs as J
from celeris import livesession as L
from celeris import pickthreshold as pt
from celeris import pipeline as pl
from celeris import preprocess as pp
from celeris import scheduler
from celeris.project import Project

APIX, WIDTH, STEP, DF = 2.0, 100.0, 44.0, 15000.0
SHAPE = (1024, 1024)


def _unit(r0=32.0, ext=(14.0, 18.0, 11.0), step=4.0):
    g = np.arange(-20, 20.1, step)
    X, Y, Z = np.meshgrid(g, g, g, indexing="ij")
    ok = (X / ext[0]) ** 2 + (Y / ext[1]) ** 2 + (Z / ext[2]) ** 2 <= 1
    return np.stack([X[ok] + r0, Y[ok], Z[ok]], 1)


def _project(tmp, n=3):
    movies = []
    for i in range(n):
        f = tmp / "raw" / f"fil_{i:03d}.tif"
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(bytes(4096))                         # placeholder movies: the micrographs are written below
        movies.append(str(f))
    prj = Project(str(tmp / "prj"))
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, amp_contrast=0.07, patch_ctf="off",
                                                   figures="none"))
    return prj, imp, mc


def _mic(prj, mc, mid):
    mic, _ = fl.simulate_filaments(SHAPE, APIX, 22.0, 60.0, _unit(), n_filaments=4, length_a=(700.0, 1200.0),
                                   sigma_a=4.0, noise=1.0, defocus_a=DF, seed=11 + 2 * int(mid))
    path = mc.per_movie("Micrographs", prj.movie(mid), ".mrc")
    prj.write_mrc(path, mic.cpu().numpy(), APIX, "float32")
    prj.add_micrograph(mc, mid, path, APIX, SHAPE, pp.CTFFit(DF, DF, 0.0, 6.0, 1.0, {}))


def _wait(cond, timeout=120.0, what=""):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if cond():
            return
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {what}")


def _whole_filaments(z):
    for key in set(zip(z["movie"].tolist(), z["filament_id"].tolist())):
        k = (z["movie"] == key[0]) & (z["filament_id"] == key[1])
        assert len(set(z["keep"][k].tolist())) == 1, key


@pytest.fixture(scope="module")
def live_chain(tmp_path_factory):
    """Pick (filaments) -> Extract, live, beside a running MotionCtf: two micrographs, a third after it caught up, a
    threshold changed while it runs, then the end of the session."""
    mp = pytest.MonkeyPatch()
    mp.setattr(pl, "LIVE_POLL_S", 0.05)
    mp.setattr(pl, "LIVE_REFRESH_S", 0.0)
    try:
        prj, imp, mc = _project(tmp_path_factory.mktemp("livefil"))
        ids = [int(i) for i in prj.movies()["id"]]
        for m in ids[:2]:
            _mic(prj, mc, m)
        pj = pl.pick_job(prj, mc, pl.PickSettings(filament_width_a=WIDTH, filament_step_a=STEP, figures="none"))
        ex = pl.extract_job(prj, pj, pl.ExtractSettings(raw_box=128, box_px=64))
        prj.set_status(prj.job(mc.id), "running", {})
        for j in (pj, ex):
            prj.update_params(prj.job(j.id), live=True)
            prj.set_status(prj.job(j.id), "running", {})
        out, logs = {}, []
        th = threading.Thread(target=lambda: out.update(pl._live(prj, [prj.job(pj.id), prj.job(ex.id)], logs.append)),
                              daemon=True)
        th.start()
        done = lambda j: pl._done_ids(prj, prj.job(j.id))                                  # noqa: E731
        _wait(lambda: done(ex) == set(ids[:2]), what="the first micrographs extracted")
        first = prj.table(prj.job(pj.id), "picks").read()
        _mic(prj, mc, ids[2])                              # a micrograph after the chain caught up
        _wait(lambda: done(ex) == set(ids), what="the new micrograph")
        z = prj.table(prj.job(pj.id), "picks").read()
        th_new = float(np.median(np.unique(z["score"][z["keep"] > 0])))
        r = pt.set_threshold(prj, prj.job(pj.id), th_new)  # on its page while it runs: the job applies it
        assert r["in_place"] and r["pending"]
        _wait(lambda: not pt.pending(prj.job(pj.id)), what="the running Pick applying the threshold")
        after = prj.table(prj.job(pj.id), "picks").read()
        for j in (pj, ex):
            prj.update_params(prj.job(j.id), live_end=True)
        prj.set_status(prj.job(mc.id), "finished", {})
        th.join(120)
        assert not th.is_alive(), logs[-5:]
        yield dict(prj=prj, mc=mc, pj=prj.job(pj.id), ex=prj.job(ex.id), ids=ids, out=out, first=first, z=z,
                   after=after, th=th_new)
    finally:
        mp.undo()


def test_live_filament_chain_takes_new_micrographs(live_chain):
    c = live_chain
    prj, pj, ex = c["prj"], c["pj"], c["ex"]
    assert c["out"]["status"] == "finished" and pj.status == "finished" and ex.status == "finished"
    assert set(c["first"]["movie"].tolist()) == set(c["ids"][:2])
    assert {"psi_prior_deg", "filament_id", "track_len_a", "bend_deg"} <= set(c["z"])
    assert "region" not in c["z"]                          # filaments cross regions: never region-filtered
    df = prj.particles(ex)
    assert set(df["movie_id"]) == set(c["ids"]) and len(df) > 30
    assert {"psi_prior_deg", "filament_id", "track_len_a"} <= set(df.columns)
    parts = J.particle_source(prj, ex).parts
    for col in ("rlnHelicalTubeID", "rlnAnglePsiPrior", "rlnHelicalTrackLengthAngst"):
        assert col in parts.columns, col


def test_threshold_on_the_running_pick_keeps_whole_filaments(live_chain):
    c = live_chain
    after = c["after"]
    _whole_filaments(c["z"])
    _whole_filaments(after)
    assert 0 < after["keep"].sum() < c["z"]["keep"].sum()
    assert (after["score"][after["keep"] > 0] >= c["th"]).all()
    assert c["pj"].params["threshold"] == pytest.approx(c["th"])


def test_duplicates_and_halves_keep_filaments_together(live_chain):
    """Duplicate distance = half the step; the halves of a refinement by filament; segments that join a continuous
    refinement later (search_new) take their filament's half, a filament new altogether one half fixed by its
    micrograph and number (the same in every round)."""
    c = live_chain
    prj, ex = c["prj"], c["ex"]
    assert J.duplicate_distance(prj, ex) == 0.5 * STEP
    src = J.particle_source(prj, ex)
    n = len(src.parts)
    img = np.arange(n)
    half, _ = J.filament_halves(src, img, None, lambda *a: None)
    key = np.stack([src.parts["celMovie"].to_numpy(), src.parts["rlnHelicalTubeID"].to_numpy()], 1)
    fils = np.unique(key, axis=0)
    assert len(fils) >= 6
    # a later round: the first filament's segments partly known, two filaments entirely new, uid_half put each new
    # segment in a half of its own (the bug: one filament in both halves)
    f0, f1, f2 = (np.flatnonzero((key == f).all(1)) for f in fils[:3])
    free = np.zeros(n, bool)
    free[f0[::2]] = True
    free[f1] = True
    free[f2] = True
    bad = half.copy()
    bad[free] = J.uid_half(src.parts["celUid"].to_numpy()[free])
    new = J.filament_new_halves(src, img, bad, free, lambda *a: None)
    assert (new[~free] == half[~free]).all()               # fixed rows untouched
    assert len(f0) > 1 and set(new[f0].tolist()) == {int(half[f0[1]])}   # with its filament's fixed segments
    for f in (f1, f2):
        assert len(set(new[f].tolist())) == 1
    perm = np.random.default_rng(3).permutation(n)          # the same rows in another order: the same halves
    again = J.filament_new_halves(src, img[perm], bad[perm], free[perm], lambda *a: None)
    assert np.array_equal(again, new[perm])                # fixed by the filament, not by the order
    # a filament whose fixed segments sit in one half keeps it even when its touching group's majority is the other
    # (a group joined only by the newcomers): its own segments first
    g = np.zeros(n, np.int64)
    g[f0], g[f1] = 1, 1
    mixed = half.copy()
    mixed[f1] = 1 - half[f0[1]]                            # f1 fixed in the other half than f0
    free2 = np.zeros(n, bool)
    free2[f1[::2]] = True
    import celeris.filament as F
    real = F.touching_filaments
    try:
        F.touching_filaments = lambda key, xy, frac=0.5: (np.where(g > 0, 0, np.arange(n) + 1), 1)
        h2 = J.filament_new_halves(src, img, mixed, free2, lambda *a: None)
    finally:
        F.touching_filaments = real
    assert set(h2[f1].tolist()) == {int(mixed[f1[1]])}
    from types import SimpleNamespace
    import pandas as pd
    other = SimpleNamespace(parts=pd.DataFrame(dict(celMovie=[1, 1])))
    h = np.array([0, 1])
    assert J.filament_new_halves(other, np.arange(2), h, np.ones(2, bool)) is h      # not filaments: as given


def test_a_piece_selected_alone_takes_its_filaments_earlier_half(live_chain):
    """A continuous refinement's round (filament_round_halves) whose selection holds only one piece of a filament
    (its other piece was in an earlier round): the piece takes the half the filament had then (by the filament's key:
    Pick job, micrograph, its picking, filament number), and a row of an earlier round in the other half than its
    group's majority is left out of the round, never in both halves."""
    c = live_chain
    prj, ex = c["prj"], c["ex"]
    src = J.particle_source(prj, ex)
    n = len(src.parts)
    uid = src.parts["celUid"].to_numpy(np.int64)
    mv = src.parts["celMovie"].to_numpy(np.int64)
    tube = src.parts["rlnHelicalTubeID"].to_numpy(np.int64)
    assert np.array_equal(J.particle_tubes(prj, ex, uid), tube)
    tk = J.tube_keys(prj, ex, mv, tube)
    assert (tk >= 0).all() and len(np.unique(tk)) == len(np.unique(np.stack([mv, tube], 1), axis=0))
    f0 = np.flatnonzero((mv == mv[0]) & (tube == tube[0]))
    assert len(f0) >= 4
    left, right = f0[: len(f0) // 2], f0[len(f0) // 2:]
    rows = np.setdiff1d(np.arange(n), left)                # this round: the filament's left piece not selected
    half = J.uid_half(uid[rows])
    fixed = ~np.isin(rows, right)                          # (the right piece new this round)
    none = tuple(np.zeros(0, t) for t in (np.int64, np.int64, np.int64, float, float, np.int64))
    h0, k0 = J.filament_round_halves(prj, ex, src, rows, half, np.zeros(len(rows), bool), none, lambda *a: None)
    h_then = 1 - int(h0[np.isin(rows, right)][0])          # the earlier round put the left piece in the other half
    o = np.argsort(uid[left])
    known = (uid[left][o], np.full(len(left), h_then), mv[left][o], np.zeros(len(left)), np.zeros(len(left)),
             tk[left][o])
    got, keep = J.filament_round_halves(prj, ex, src, rows, half, np.zeros(len(rows), bool), known, lambda *a: None)
    assert set(got[np.isin(rows, right)].tolist()) == {h_then} and keep.all()
    # both pieces back, the right one's rows of an earlier round in the other half: left out, not split
    k2 = (np.r_[known[0], uid[right]], np.r_[known[1], np.full(len(right), 1 - h_then)],
          np.r_[known[2], mv[right]], np.zeros(len(f0)), np.zeros(len(f0)), np.r_[known[5], tk[right]])
    o = np.argsort(k2[0])
    k2 = tuple(np.asarray(x)[o] for x in k2)
    rows2 = np.arange(n)
    got2, keep2 = J.filament_round_halves(prj, ex, src, rows2, J.uid_half(uid), np.zeros(n, bool), k2,
                                          lambda *a: None)
    lost = ~keep2[f0]
    assert lost.any() and len(set(got2[f0][keep2[f0]].tolist())) == 1
    assert lost.sum() == min(len(left), len(right))        # (the minority's rows)


def test_halves_never_split_a_group_over_many_rounds():
    """Property: random selections over many rounds of a continuous refinement, with filaments cut into pieces (one
    key), crossing filaments (one group while both are selected), pieces with keys of their own that are joined only
    when found collinear, and filaments picked again (new uids, new key): in every round no group has segments in
    both halves, and a particle keeps its half in every round it is used."""
    for seed in range(300):
        rng = np.random.default_rng(seed)
        F = int(rng.integers(3, 12))
        seg_tk, seg_fil, nxt_uid, nxt_key = [], [], 0, 1000
        segs = {}                                          # uid -> (filament, key)
        fkey = {}
        for f in range(F):
            fkey[f] = [nxt_key] if rng.random() < 0.6 else [nxt_key, nxt_key + 1]     # (pieces with keys of their own)
            nxt_key += 2
            for _ in range(int(rng.integers(2, 12))):
                segs[nxt_uid] = (f, int(rng.choice(fkey[f])))
                nxt_uid += 1
        cross = {(int(a), int(b)) for a, b in rng.integers(0, F, (int(rng.integers(0, F)), 2)) if a != b}
        hist = {}                                          # uid -> half
        hist_key = {}
        for rnd in range(8):
            if rnd and rng.random() < 0.3:                 # a filament picked again: new uids, a new key
                f = int(rng.integers(0, F))
                old = [u for u, v in segs.items() if v[0] == f]
                for u in old:
                    segs.pop(u)
                fkey[f] = [nxt_key]
                nxt_key += 1
                for _ in range(len(old)):
                    segs[nxt_uid] = (f, fkey[f][0])
                    nxt_uid += 1
            p = rng.uniform(0.2, 1.0)
            rows = np.array([u for u in segs if rng.random() < p], np.int64)
            if not len(rows):
                continue
            fil = np.array([segs[u][0] for u in rows])
            tk = np.array([segs[u][1] for u in rows], np.int64)
            par = {k: k for k in tk.tolist()}             # groups: keys, joined by crossings and collinear pieces

            def find(a):
                while par[a] != a:
                    par[a] = par[par[a]]
                    a = par[a]
                return a
            for f in range(F):
                ks = sorted(set(tk[fil == f].tolist()))
                if len(ks) > 1 and rng.random() < 0.7:     # (collinear pieces found: one group)
                    for k in ks[1:]:
                        par[find(k)] = find(ks[0])
            for a, b in cross:
                ka, kb = tk[fil == a], tk[fil == b]
                if len(ka) and len(kb):
                    par[find(int(kb[0]))] = find(int(ka[0]))
            group = np.array([find(int(k)) for k in tk])
            vote = np.array([hist.get(int(u), -1) for u in rows], np.int64)
            gone = [u for u in hist if u not in set(rows.tolist())]
            h, keep = J.group_halves(group, tk, vote, np.array([hist_key[u] for u in gone], np.int64),
                                     np.array([hist[u] for u in gone], np.int64))
            assert keep.sum() > 0 or (vote >= 0).all()
            for g in np.unique(group[keep]):
                assert len(set(h[keep & (group == g)].tolist())) == 1, (seed, rnd)
            for u, hh, k in zip(rows, h, keep):
                if k and int(u) in hist:
                    assert hist[int(u)] == int(hh), (seed, rnd)   # its half in every round it is used
                elif k:
                    hist[int(u)], hist_key[int(u)] = int(hh), segs[int(u)][1]


def test_live_2d_round_on_segments_gets_their_priors(live_chain, monkeypatch):
    """A continuous Class2D on the live filament Extract: its round's session gets the segments' in-plane prior
    (helical auto) and the filament mask (0.86 x the box)."""
    c = live_chain
    prj, ex = c["prj"], c["ex"]
    c2 = scheduler.queue_job(prj, "Class2D", dict(particles=ex.id), dict(n_classes=2, stream=True))
    prj.update_params(prj.job(c2.id), live=True, live_min=1, live_end=True)
    got = []

    class Ses:
        def __init__(self, src):
            self.clf = type("C", (), {"class_images": lambda s: None, "p": type("P", (), {"n_iter": 25})()})()

        def classify(self, name, K, seeds, init_from):
            pass

    def session(project, job, src, diameter, *a, **k):
        got.append(dict(diameter=diameter, box=src.box, apix=src.apix, **k))
        return Ses(src), {}
    from celeris import jobs_class2d  # (split: patched where used)
    for _mod in (J, jobs_class2d):
        monkeypatch.setattr(_mod, "LIVE_2D_POLL_S", 0.05)
    from celeris import jobs_sources, jobs_class2d, jobs_initial  # (split: patched where used)
    for _mod in (J, jobs_sources, jobs_class2d, jobs_initial):
        monkeypatch.setattr(_mod, "_session", session)
    from celeris import jobs_class2d  # (split: patched where used)
    for _mod in (J, jobs_class2d):
        monkeypatch.setattr(_mod, "_class2d_results", lambda project, job, s, ses, src, *a, **k: dict(
            particles=int(src.N), classes=2, table=[]))
    from celeris import jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero  # (split: patched where used)
    for _mod in (J, jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero):
        monkeypatch.setattr(_mod, "release_cache", lambda: None)
    prj.set_status(prj.job(c2.id), "running", {})
    s = J.settings_of(prj.job(c2.id), J.Class2DSettings)
    J._live_class2d(prj, prj.job(c2.id), s, {}, time.time(), lambda *a: None)
    assert len(got) == 1
    assert got[0]["psi_prior_sigma_deg"] == pytest.approx(s.helical_psi_sigma_deg)
    assert got[0]["diameter"] == pytest.approx(round(J.FILAMENT_MASK_BOX * got[0]["box"] * got[0]["apix"], 1))


def test_pick_stage_blob_to_filaments_rewires_the_extract_box(tmp_path, monkeypatch):
    """The Live page's pick stage given a filament Pick in place of a blob Pick: the next tick's Extract on the new picks
    has the box of the filaments (1.3 x the width), not the blob Pick's particle size, at the old pixel size."""
    prj, imp, mc = _project(tmp_path, 2)
    for m in prj.movies()["id"]:
        _mic(prj, mc, int(m))
    pk = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(diameter_a=250.0, figures="none"))
    ex = scheduler.queue_job(prj, "Extract", dict(picks=pk.id), dict(particle_a=300.0, box_px=96))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(prj, k, job=j.id, state="running")
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: project.set_status(
        project.job(j), "cancelled", dict(error="stopped by the user")))
    fil = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id),
                              dict(filament_width_a=WIDTH, filament_step_a=STEP, figures="none"))
    L.set_stage(prj, "pick", job=fil.id)
    L.tick(prj)
    ex2 = prj.job(L.load(prj)["stages"]["extract"]["job"])
    assert ex2.id != ex.id and int(ex2.params["picks"]) == fil.id and ex2.params.get("live")
    old = prj.job(ex.id).params
    assert old["particle_a"] == 300.0 and ex2.params["particle_a"] == pytest.approx(1.3 * WIDTH)
    assert ex2.params["src_box"] < old["src_box"]                  # the automatic raw box follows the filaments
    assert int(ex2.params["box_px"]) == 96 == int(ex2.params["box"])   # the saved box the user typed stays
    assert L._extract_overrides(prj, prj.job(ex2.id), prj.job(fil.id)) == dict(   # same picks: the session's box kept
        select=0, recenter=0, raw_box=int(ex2.params["src_box"]), box_px=96)


def test_pick_stage_new_diameter_keeps_a_typed_raw_box(tmp_path, monkeypatch):
    """A raw box the user typed (the stage's Extract job's settings) stays when the pick
    stage gets a Pick job with another diameter; an automatic one follows the new diameter (the typed box is not
    replaced by the automatic one)."""
    prj, imp, mc = _project(tmp_path, 2)
    for m in prj.movies()["id"]:
        _mic(prj, mc, int(m))
    pk = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(prj, "Extract", dict(picks=pk.id), dict(raw_box=320))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(prj, k, job=j.id, state="running")
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: project.set_status(
        project.job(j), "cancelled", dict(error="stopped by the user")))
    pk2 = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(diameter_a=200.0, figures="none"))
    L.set_stage(prj, "pick", job=pk2.id)
    L.tick(prj)
    ex2 = prj.job(L.load(prj)["stages"]["extract"]["job"])
    assert ex2.id != ex.id and int(ex2.params["picks"]) == pk2.id
    assert int(ex2.params["raw_box"]) == 320 == int(ex2.params["src_box"])
    auto = scheduler.queue_job(prj, "Extract", dict(picks=pk.id), {})
    over = L._extract_overrides(prj, prj.job(auto.id), prj.job(pk2.id))
    assert over["raw_box"] == 0 and over["box_px"] == 0 and over["particle_a"] == 0.0   # automatic: follows


def _successor_chain(tmp_path, monkeypatch, extract: dict, diameters):
    """The Live pick stage given a new blob Pick job per diameter in turn (the first is the stage's own): the extract
    stage's Extract jobs, the first one made with these settings, each later one the tick's successor
    (_rewire_extract)."""
    prj, imp, mc = _project(tmp_path, 2)
    for m in prj.movies()["id"]:
        _mic(prj, mc, int(m))
    pk = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(diameter_a=float(diameters[0]), figures="none"))
    ex = scheduler.queue_job(prj, "Extract", dict(picks=pk.id), dict(extract))
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(prj, k, job=j.id, state="running")
    monkeypatch.setattr(scheduler, "stop", lambda project, j, grace=15.0: project.set_status(
        project.job(j), "cancelled", dict(error="stopped by the user")))
    out, picks = [prj.job(ex.id)], [prj.job(pk.id)]
    for d in diameters[1:]:
        pk = scheduler.queue_job(prj, "Pick", dict(micrographs=mc.id), dict(diameter_a=float(d), figures="none"))
        L.set_stage(prj, "pick", job=pk.id)
        L.tick(prj)
        ex = prj.job(L.load(prj)["stages"]["extract"]["job"])
        assert ex.id != out[-1].id and int(ex.params["picks"]) == pk.id
        out.append(ex)
        picks.append(prj.job(pk.id))
    return prj, out, picks


def test_live_successor_box_follows_a_new_size_after_a_same_size_one(tmp_path, monkeypatch):
    """Pick diameters 50 -> 50 -> 150 A with the box left automatic: the second Extract keeps the first one's box (same
    size), the third has the box Extract chooses for 150 A - the box carried by the second is not read as typed (it
    was: a 576 px box stayed where 150 A needs 900 px at 0.4 A/px)."""
    prj, ex, picks = _successor_chain(tmp_path, monkeypatch, {}, (50, 50, 150))
    assert (ex[1].params["src_box"], ex[1].params["box"]) == (ex[0].params["src_box"], ex[0].params["box"])
    auto = pl.extract_box(prj, picks[2], pl.ExtractSettings())
    assert auto["src_box"] > ex[0].params["src_box"]
    assert (ex[2].params["src_box"], ex[2].params["box"]) == (auto["src_box"], auto["box"])
    assert int(ex[2].params["raw_box"]) == 0 and int(ex[2].params["box_px"] or 0) == 0
    assert ex[2].params["particle_a"] == pytest.approx(1.3 * 150)


def test_live_successor_keeps_typed_boxes(tmp_path, monkeypatch):
    """A raw box and a saved box the user typed stay through every successor, of the same size or another."""
    prj, ex, picks = _successor_chain(tmp_path, monkeypatch, dict(raw_box=320, box_px=96), (50, 50, 150, 150))
    for j in ex:
        assert (int(j.params["raw_box"]), int(j.params["box_px"])) == (320, 96)
        assert (j.params["src_box"], j.params["box"]) == (320, 96)


def test_live_same_size_successors_keep_identical_boxes(tmp_path, monkeypatch):
    """Successors on picks of the same size keep the first job's boxes (joined particle sets, 2D classes started on
    the old particles), also several in a row and with a saved box typed; a later size change then follows the new
    size with the typed saved box."""
    prj, ex, picks = _successor_chain(tmp_path, monkeypatch, dict(box_px=64), (50, 50, 50, 150))
    first = (ex[0].params["src_box"], ex[0].params["box"])
    assert first[1] == 64
    for j in ex[1:3]:
        assert (j.params["src_box"], j.params["box"]) == first
    auto = pl.extract_box(prj, picks[3], pl.ExtractSettings(box_px=64))
    assert (ex[3].params["src_box"], ex[3].params["box"]) == (auto["src_box"], 64) and auto["src_box"] > first[0]
    assert int(ex[3].params["raw_box"]) == 0 and int(ex[3].params["box_px"]) == 64


def test_live_carried_box_changed_by_the_user_is_typed(tmp_path, monkeypatch):
    """A queued successor's carried raw box changed by the user (Change settings), even back to the carried value, is
    typed: the next successor on picks of another size keeps it (the marker must not outlive the user's edit)."""
    prj, ex, picks = _successor_chain(tmp_path, monkeypatch, {}, (50, 50))
    carried = int(ex[1].params["raw_box"])
    assert carried == ex[0].params["src_box"] and int(ex[1].params["live_auto_raw_box"]) == carried
    assert L._typed_boxes(prj, ex[1])["raw_box"] == 0
    if ex[1].status != "queued":
        prj.set_status(ex[1], "queued")
    other = pl.nice_box(carried + 40)
    scheduler.change_settings(prj, ex[1].id, dict(raw_box=other))
    scheduler.change_settings(prj, ex[1].id, dict(raw_box=carried))
    assert L._typed_boxes(prj, prj.job(ex[1].id))["raw_box"] == carried
    pk = scheduler.queue_job(prj, "Pick", dict(micrographs=picks[0].params["micrographs"]),
                             dict(diameter_a=150.0, figures="none"))
    L.set_stage(prj, "pick", job=pk.id)
    L.tick(prj)
    ex3 = prj.job(L.load(prj)["stages"]["extract"]["job"])
    assert int(ex3.params["picks"]) == pk.id and ex3.params["src_box"] == carried == int(ex3.params["raw_box"])
    assert not ex3.params.get("live_auto_raw_box")
