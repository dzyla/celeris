# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An Extract reads only the micrographs it cuts particles from (CPU, ~20 s): micrographs whose picks job kept no pick
are not read, not junk-mapped and get no empty stack or chunk row (counted as "no picks" in the log and summary); an
Extract-only chain reads its micrographs ahead on a few threads within its host-memory reservation; micrographs with
picks that the panel's limits leave out are said with their count; a cluster ingest writes the summary's particle
count from the catalog.

    CELERIS_DEVICE=cpu pytest -q tests/test_extract_no_picks.py
"""
import json
import os
import threading

import numpy as np
import pytest

from celeris import gpu
from celeris import maputil
from celeris import pipeline as pl
from celeris import pipeline_movie as pm
from celeris import preprocess as pp
from celeris import scheduler
from celeris.project import Project

APIX, DIAM = 2.0, 120.0
needs_device = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


@pytest.fixture(autouse=True)
def _fresh_caches():
    """This thread's micrograph cache, reads ahead and re-centring cache as a run starts them (an earlier test in the
    same process - a movie chain run on this thread - can leave micrographs of the same movie ids in _mem)."""
    caches = (pm._mem, pm._ahead, pm._rc_cache, pm._mem_picks, pm._pick_writes)
    for c in caches:
        c.clear()
    yield
    for c in caches:
        c.clear()


def _chain(tmp_path, kept=(12, 0, None, 12)):
    """MotionCtf with one micrograph per movie, a Pick job with `kept[i]` kept picks on movie i (0: candidates, none
    kept; None: no candidate at all), an Extract on it."""
    rng = np.random.default_rng(3)
    raw = tmp_path / "raw"
    raw.mkdir()
    paths = []
    for i in range(len(kept)):
        f = raw / f"m{i}.tif"
        f.write_bytes(b"x" * 64)
        paths.append(str(f))
    prj = Project(str(tmp_path / "prj"))
    imp = prj.import_movies(paths)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    ids = [int(m) for m in prj.movies()["id"]]
    for m in ids:
        img = rng.standard_normal((512, 512)).astype(np.float32)
        path = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
        prj.write_mrc(path, img, APIX, "float16")
        prj.add_micrograph(mc, m, path, APIX, img.shape, pp.CTFFit(15000.0, 15000.0, 0.0, 6.0, 1.0, {}))
    pl.finish(prj, mc)
    pk = pl.pick_job(prj, mc, pl.PickSettings(diameter_a=DIAM, figures="none", region_filter=False))
    g = np.stack(np.meshgrid(np.linspace(150, 850, 4), np.linspace(150, 850, 4)), -1).reshape(-1, 2)
    for m, k in zip(ids, kept):
        n = 0 if k is None else 12
        prj.add_picks(pk, m, dict(xy_a=g[:n], score=rng.uniform(0, 1, n), local_std=np.ones(n)),
                      np.arange(n) < (k or 0), 0.0)
    pl.finish(prj, pk)
    ex = pl.extract_job(prj, pk, pl.ExtractSettings(particle_a=DIAM, raw_box=90))
    return prj, mc, pk, ex, ids


def _rows(prj, job):
    with prj._db() as c:
        return sorted(int(r[0]) for r in c.execute("SELECT movie_id FROM chunks WHERE job_id=?", (job.id,)))


@pytest.fixture
def reads(monkeypatch):
    """Every micrograph file read (path, thread name)."""
    seen = []
    real = maputil.read_micrograph

    def counting(path, *a, **k):
        seen.append((str(path), threading.current_thread().name))
        return real(path, *a, **k)
    monkeypatch.setattr(maputil, "read_micrograph", counting)
    return seen


@needs_device
def test_micrographs_without_kept_picks_are_not_read(tmp_path, reads):
    """Picks on 2 of 4 micrographs (one with candidates none kept, one with none at all): an Extract read, junk-mapped
    and wrote an empty stack and chunk row for every micrograph (a hand-drawn job on 20 of 22,758 micrographs ran
    3.3 h). Now the two are left out before reading, counted in the log and summary."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    logs = []
    scheduler.run_job(prj, ex, log=logs.append)
    assert _rows(prj, ex) == [ids[0], ids[3]]
    want = {prj.abs(prj.micrograph(mc, m)["path"]) for m in (ids[0], ids[3])}
    assert {p for p, _ in reads} == want and len(reads) == 2          # each once, the others never
    assert any("2 micrographs with no kept picks" in str(x) for x in logs), logs
    s = prj.summary_of(prj.job(ex.id))
    assert s["particles"] == 24 and s["micrographs"] == 2 and s["no_picks"] == 2
    assert prj.job(ex.id).status == "finished"


@needs_device
def test_an_extract_alone_reads_ahead_on_threads(tmp_path, reads, monkeypatch):
    """An Extract-only chain (no MotionCtf decode workers): its micrographs are read on the read-ahead threads while
    the GPU loop cuts the one before; each once."""
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    prj, mc, pk, ex, ids = _chain(tmp_path, kept=(12, 12, 12, 12))
    scheduler.run_job(prj, ex, log=lambda *a: None)
    assert len(reads) == 4 and all(t.startswith("mic-read") for _, t in reads), reads
    assert _rows(prj, ex) == ids and not pm._ahead                   # nothing left held


@needs_device
def test_in_chain_picks_none_kept_not_read(tmp_path, reads):
    """The picker in the same run (its rows made just before): the micrograph is not read when it kept no pick, and
    no chunk is written; a pick run kept elsewhere still cuts."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ex = pl.ensure_box(prj, ex)
    assert pm.process_movie_extract(prj, ex, ids[1]) == dict(particles=0, no_picks=1)
    assert pm.process_movie_extract(prj, ex, ids[2]) == dict(particles=0, no_picks=1)
    assert reads == [] and _rows(prj, ex) == []
    assert pm.process_movie_extract(prj, ex, ids[0])["particles"] == 12 and len(reads) == 1


def test_takes_leaves_out_micrographs_without_kept_picks(tmp_path):
    """pipeline._takes (batch run, cluster part, live pass, pending): picked with none kept -> "no_picks"; with the
    picker in the run, only micrographs every earlier job has done (a micrograph to be picked again is kept); a
    threshold change not yet applied: the keep it makes decides (n_kept is the old threshold's)."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert tk["ids"] == [ids[0], ids[3]] and sorted(tk["out"]["no_picks"]) == [ids[1], ids[2]]
    pv = pl.pending(prj, prj.job(ex.id))
    assert pv["todo"] == 2 and pv["left_out"]["no_picks"] == 2
    prj.forget(prj.job(pk.id), [ids[1]])                             # to be picked again in this run
    tk = pl._takes(prj, [prj.job(pk.id), prj.job(ex.id)], ids, log=None, write=False)
    assert ids[1] in tk["ids"] and tk["out"]["no_picks"] == [ids[2]]
    prj.update_params(prj.job(pk.id), threshold=-1.0, threshold_rev=3)    # saved, not applied: every candidate kept
    tk = pl._takes(prj, [prj.job(pk.id), prj.job(ex.id)], [ids[1], ids[2], ids[3]], log=None, write=False)
    assert ids[1] in tk["ids"] and tk["out"]["no_picks"] == [ids[2]]


def test_junk_map_only_for_particles_cut(tmp_path, monkeypatch):
    """No particle cut on a micrograph: no region map is made for it (0.2 s a micrograph); its columns are empty."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    monkeypatch.setattr(pm, "regions_for", lambda *a, **k: (_ for _ in ()).throw(AssertionError("map made")))
    ice, cols = pm._junk(prj, prj.job(ex.id), ids[0], None, APIX, np.zeros((0, 2)))
    assert ice is None and set(cols) == {"junk_box", "junk_dist_a"} and all(len(v) == 0 for v in cols.values())


def test_read_ahead_stays_in_its_memory_share(tmp_path, monkeypatch):
    """The micrographs held at once (queued + being cut + the one waiting) fit in the chain's reservation and in
    CHAIN_TIGHT_SHARE of what the host has; none for a chain with MotionCtf or a host with no room."""
    from celeris import hostmem
    prj, mc, pk, ex, ids = _chain(tmp_path)
    jobs = [prj.job(ex.id)]
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    th, depth = pl._extract_read_ahead(prj, jobs, ids)
    assert 2 <= th <= pl.EXTRACT_READ_THREADS and 1 <= depth <= 2 * th
    monkeypatch.setenv("CELERIS_MOVIE_READ", "sequential")          # a spinning disk: one read at a time, ahead
    assert pl._extract_read_ahead(prj, jobs, ids)[0] == 1
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    assert (depth + 2) * 5e7 <= pl.chain_peak_bytes(prj, jobs)
    assert pl._extract_read_ahead(prj, [prj.job(mc.id), prj.job(pk.id), prj.job(ex.id)], ids) == (0, 0)
    monkeypatch.setattr(hostmem, "available", lambda: 1e8)          # 35 MB to plan with: no read-ahead
    assert pl._extract_read_ahead(prj, jobs, ids) == (0, 0)


def test_micrographs_with_picks_left_out_by_limits_are_said(tmp_path):
    """The panel's limits left out two picked micrographs (17 % of a hand-drawn job's picks) without a word: now the
    run log and the summary say how many micrographs and picks."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    w = pl.limits_picks_warning(prj, prj.job(pk.id), [ids[0], ids[1], ids[3]])
    assert w.startswith("2 micrographs with 24 picks were left out by the micrograph limits")
    assert pl.limits_picks_warning(prj, prj.job(pk.id), [ids[1], ids[2]]) == ""
    ex = prj.job(ex.id)
    with open(ex.out("left_out.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(left_out={prj.movie(ids[3])["stem"]: "ctf_fit_res"}, limits={}, source={}), fh)
    prj.add_particles(ex, ids[0], np.full((1, 2), 300.0), np.zeros((1, 8, 8), np.float32), 4.0)
    pl.finish(prj, prj.job(ex.id))
    s = prj.summary_of(prj.job(ex.id))
    assert s["warnings"][0].startswith("1 micrograph with 12 picks was left out by the micrograph limits"), s
    assert s["left_out_with_picks"] == 12


def test_filament_hand_picking_takes_a_micrograph_set(tmp_path):
    """Pick filaments by hand took only a MotionCtf job as its micrographs: a job drawn on a few micrographs of a large
    set had no gate, and its Extract went through every micrograph. Like the other pickers it now takes a Curate /
    Starred / Best micrographs job: stored as micrographs = the MotionCtf job, curate = the set; its page lists only
    those micrographs, and an Extract of it reads only those, without the panel limits."""
    from celeris import filamentpick as fp
    from celeris import starred, stars
    prj, mc, pk, ex, ids = _chain(tmp_path)
    for m in (ids[1], ids[3]):
        stars.star(prj, prj.movie(m)["stem"])
    sj = starred.starred_job(prj, mc.id, starred.StarredSettings())
    starred.run_starred(prj, sj)
    j = scheduler.queue_job(prj, "FilamentPick", dict(micrographs=sj.id), dict(filament_width_a=100.0))
    j = prj.job(j.id)
    assert j.params["micrographs"] == mc.id and j.params["curate"] == sj.id
    assert [r["movie_id"] for r in fp.state(prj, j)["mics"]] == [ids[1], ids[3]]
    j2 = fp.filamentpick_job(prj, sj.id, None, fp.FilamentPickSettings(filament_width_a=100.0))   # (the make itself)
    assert j2.params["micrographs"] == mc.id and j2.params["curate"] == sj.id
    fp.set_mic(prj, j, prj.movie(ids[3])["stem"], dict(fil=[[[150.0, 200.0], [850.0, 700.0]]]))
    fp.confirm(prj, j)
    e = pl.extract_job(prj, prj.job(j.id), pl.ExtractSettings(particle_a=100.0, raw_box=64))
    tk = pl._takes(prj, [prj.job(e.id)], ids, log=None, write=False)
    assert tk["ids"] == [ids[3]] and sorted(tk["out"]["gate"]) == [ids[0], ids[2]] and "limits" not in tk["out"]


def test_recentring_extract_keeps_micrographs_whose_picks_are_now_none(tmp_path):
    """A re-centring Extract takes the aligned particles (recentred_positions), not today's keeps of the picks job: a
    micrograph its picker now keeps none on still holds aligned particles and is not left out as "no picks"."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    prj.update_params(prj.job(ex.id), recenter=pk.id)               # (any job: _takes only looks at the setting)
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert "no_picks" not in tk["out"] and ids[1] in tk["ids"]


def test_membrane_change_waiting_is_judged_as_it_will_keep(tmp_path):
    """A membrane change saved on the Pick page and not applied yet: n_kept may be the old one's - each micrograph's
    keep is computed with the values now (here: no membranes file, every candidate kept at threshold -1); once applied,
    the catalog decides again. A TemplateMatch's own membrane modes (edge, face, both) raise nothing."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    prj.update_params(prj.job(pk.id), membrane="avoid", membrane_rev=2, membrane_applied=dict(rev=1), threshold=-1.0)
    assert pl._no_kept_picks(prj, prj.job(pk.id)) == {ids[2]}
    prj.update_params(prj.job(pk.id), membrane_applied=dict(rev=2), threshold_applied=dict(rev=0))
    assert pl._no_kept_picks(prj, prj.job(pk.id)) == {ids[1], ids[2]}


def test_import_picks_without_kept_picks_are_left_out(tmp_path):
    """ImportPicks writes catalog picks rows like a picker (not a PER_MOVIE job): its micrographs with none kept are
    left out too."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    with prj._db() as c:
        c.execute("UPDATE jobs SET type='ImportPicks' WHERE id=?", (pk.id,))
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert sorted(tk["out"]["no_picks"]) == [ids[1], ids[2]]


def test_limits_leaving_out_every_micrograph_still_say_the_picks(tmp_path):
    """The panel's limits left out every micrograph of the pass: the run log said nothing about the picks on them
    (the picks job was looked up only for micrographs left)."""
    from celeris import miclimits as ml
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ml.save(prj, mc, hand={prj.movie(m)["stem"]: False for m in ids})
    logs = []
    pl._said_limits.clear()
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=logs.append, write=True)
    assert tk["ids"] == [] and sorted(tk["out"]["limits"]) == sorted(ids)
    assert any("2 micrographs with 24 picks were left out by the micrograph limits" in str(x) for x in logs), logs


def test_summary_counts_no_picks_apart_from_the_limits(tmp_path):
    """The summary's "no picks" are the micrographs left out for that only: one the limits left out is theirs, and the
    share the limits left out is of every micrograph judged (no picks included) - not "most micrographs" because the
    ones with no picks have no chunk."""
    prj, mc, pk, ex, ids = _chain(tmp_path, kept=(12, 0, 0, 0, 0))
    ex = prj.job(ex.id)
    with open(ex.out("left_out.json"), "w", encoding="utf-8") as fh:
        json.dump(dict(left_out={prj.movie(ids[1])["stem"]: "ctf_fit_res", prj.movie(ids[2])["stem"]: "ctf_fit_res"},
                       limits={}, source={}), fh)
    prj.add_particles(ex, ids[0], np.full((1, 2), 300.0), np.zeros((1, 8, 8), np.float32), 4.0)
    pl.finish(prj, prj.job(ex.id))
    s = prj.summary_of(prj.job(ex.id))
    assert s["no_picks"] == 2 and s["left_out_by_limits"] == 2
    assert not any(str(w).startswith("Most micrographs") for w in s.get("warnings") or []), s


def test_read_ahead_counts_the_queue_largest_files_and_the_reservation(tmp_path, monkeypatch):
    """The micrographs held at once stay within the plan: the queue holds the planned depth (not more: it was sized to
    the decode workers, 2, beside a depth of 1), each counted at twice the largest of the first files (a later 4x
    larger micrograph overran it), within the chain's reservation (a reservation from an earlier run's peak)."""
    import os
    import queue as _queue
    import types
    from celeris import hostmem
    monkeypatch.setenv("CELERIS_MOVIE_READ", "parallel")
    prj, mc, pk, ex, ids = _chain(tmp_path, kept=(12, 12, 12, 12))
    jobs = [prj.job(ex.id)]
    big = prj.abs(prj.micrograph(mc, ids[2])["path"])
    small = os.path.getsize(big)
    os.truncate(big, 200_000_000)                                    # (sparse; only its size is read)
    monkeypatch.setattr(hostmem, "available", lambda: 3e9)           # 1.05 GB to plan with: 2 of 400 MB
    assert pl._extract_read_ahead(prj, jobs, ids) == (0, 0)
    os.truncate(big, small)
    monkeypatch.setattr(hostmem, "available", lambda: 1e12)
    prj.update_params(prj.job(ex.id), mem_peak_gb=3.8)               # reserved 4.2 GB, 4 GB of it the chain's own
    assert pl._extract_read_ahead(prj, [prj.job(ex.id)], ids) == (0, 0)
    prj.update_params(prj.job(ex.id), mem_peak_gb=0)
    sizes = []

    class Rec(_queue.Queue):
        def __init__(self, maxsize=0):
            sizes.append(maxsize)
            super().__init__(maxsize)
    fake = types.ModuleType("queue")
    fake.__dict__.update(_queue.__dict__)
    fake.Queue = Rec
    monkeypatch.setattr(pl, "queue", fake)
    monkeypatch.setattr(pl, "_extract_read_ahead", lambda *a, **k: (2, 1))
    if gpu.count():
        scheduler.run_job(prj, prj.job(ex.id), log=lambda *a: None)
        assert sizes and sizes[0] == 1, sizes


def test_read_ahead_takes_a_rewritten_file_and_nothing_after_the_pool_ends(tmp_path, monkeypatch):
    """A micrograph read ahead and then made again at the same path (MotionCtf's gain remake): its new pixels are cut,
    not the old ones with the new CTF row. A read asked for once the run's pool has shut holds nothing (the reader
    racing the cleanup left a read held)."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(gpu, "default", lambda: "cpu")
    prj, mc, pk, ex, ids = _chain(tmp_path)
    m = ids[0]
    path = prj.abs(prj.micrograph(mc, m)["path"])
    pool = ThreadPoolExecutor(1)
    pm.read_ahead(pool, prj, mc, m)
    pm._ahead[pm._ahead_key(prj, mc, m)].result()
    new = np.full((512, 512), 7.0, np.float32)
    prj.write_mrc(path, new, APIX, "float16")                       # (the same file: the catalog path is relative)
    st = os.stat(path)
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
    img, _, _ = pm._load_mic(prj, mc, m)
    assert float(img.mean()) == 7.0
    pool.shutdown(wait=True)
    pm.read_ahead(pool, prj, mc, ids[3])
    assert pm._ahead_key(prj, mc, ids[3]) not in pm._ahead


def test_recentring_and_selected_extracts_read_ahead_only_what_they_cut(tmp_path, monkeypatch):
    """Read-ahead ran before the selection or the re-centring was looked at: a sparse selected extraction read every
    micrograph. A re-centring one now reads ahead only micrographs holding an aligned particle; a selection (known
    per micrograph only once its picks are read) is not read ahead."""
    prj, mc, pk, ex, ids = _chain(tmp_path, kept=(12, 12, 12, 12))
    pm._rc_cache.clear()
    monkeypatch.setattr(pm, "_recentred", lambda project, job: {ids[0]: None})
    prj.update_params(prj.job(ex.id), recenter=pk.id)
    assert pm.extract_reads(prj, prj.job(ex.id), ids[0]) and not pm.extract_reads(prj, prj.job(ex.id), ids[1])
    pm._rc_cache.clear()
    prj.update_params(prj.job(ex.id), recenter=0, select=pk.id)
    assert pl._extract_read_ahead(prj, [prj.job(ex.id)], ids) == (0, 0)


def test_filament_hand_picking_refuses_a_set_of_other_micrographs(tmp_path):
    """FilamentPick with traces (micrographs = the traces job's) and a set of another MotionCtf job's micrographs as
    curate: every trace was filtered away without a word. Refused now; and a job whose set has not finished does not
    wait for the user yet (its page opened an unfinished gate)."""
    from celeris import filamentpick as fp
    from celeris import starred, stars
    prj, mc, pk, ex, ids = _chain(tmp_path)
    mc2 = pl.motion_job(prj, prj.ancestor(prj.job(mc.id), "Import"),
                        pl.MotionSettings(apix=APIX, dose_total=40, figures="none"))
    stars.star(prj, prj.movie(ids[1])["stem"])
    sj = starred.starred_job(prj, mc2.id, starred.StarredSettings())
    with pytest.raises(ValueError, match="other micrographs"):
        fp.filamentpick_job(prj, mc.id, None, fp.FilamentPickSettings(filament_width_a=100.0, curate=sj.id))
    sj1 = starred.starred_job(prj, mc.id, starred.StarredSettings())   # (queued, not run)
    j = fp.filamentpick_job(prj, sj1.id, None, fp.FilamentPickSettings(filament_width_a=100.0))
    assert j.status != "waiting"


def test_ingest_counts_particles_with_no_summary_yet(tmp_path):
    """A cluster ingest before the node's summary.json: the catalog's count was not written (only an existing summary
    was corrected); and a local Extract with no chunk row says 0 particles, not None."""
    from celeris import cluster
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ex = prj.job(ex.id)
    s = pl._movie_summary(prj, ex, "finished")
    assert s["particles"] == 0
    prj.add_particles(ex, ids[0], np.full((1, 2), 300.0), np.zeros((1, 8, 8), np.float32), 4.0)
    assert not prj.summary_of(ex)
    cluster._count_particles(prj, ex)
    assert prj.summary_of(prj.job(ex.id)).get("particles") == 1


def test_waiting_change_of_any_picker_type_is_read_without_error(tmp_path):
    """The waiting-change check reads membrane_rev / membrane_applied only: a TemplateMatch job's membrane modes (edge,
    face, both) are not Pick's, and the Pick-mode check raised on them - every Extract and pending() of it failed."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    prj.update_params(prj.job(pk.id), membrane="edge")
    assert pl._no_kept_picks(prj, prj.job(pk.id)) == {ids[1], ids[2]}
    assert pl.pending(prj, prj.job(ex.id))["left_out"]["no_picks"] == 2


@needs_device
def test_a_waiting_change_keeping_none_is_left_out_not_taken_for_ever(tmp_path, reads):
    """A threshold change waiting (its apply failed, say) that keeps nothing on micrographs the catalog says hold
    picks: the extraction wrote nothing, the micrograph stayed not done and every live pass took it again (a live_end
    session never ended). Now _takes judges the keep the change makes and leaves it out, not done."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ex = pl.ensure_box(prj, ex)
    prj.update_params(prj.job(pk.id), threshold=2.0, threshold_rev=3)       # (scores 0 - 1: none kept)
    assert pm.process_movie_extract(prj, prj.job(ex.id), ids[0]) == dict(particles=0, no_picks=1)
    assert _rows(prj, ex) == [] and reads == []
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert tk["ids"] == [] and sorted(tk["out"]["no_picks"]) == sorted(ids)
    assert pm.picks_pending(prj.job(pk.id)) and prj.picks(prj.job(pk.id), ids[0])["keep"].sum() == 12


def test_read_ahead_takes_the_row_of_a_remake_ended_while_waiting(tmp_path, monkeypatch):
    """A gain remake ended while the GPU loop waited for the read ahead: the new pixels were read again (the file
    changed) but cut with the CTF of the row read before the wait. Now the row is read after the wait."""
    import os
    from concurrent.futures import ThreadPoolExecutor
    monkeypatch.setattr(gpu, "default", lambda: "cpu")
    prj, mc, pk, ex, ids = _chain(tmp_path)
    m = ids[0]
    row0 = prj.micrograph(mc, m)["path"]
    real = pm._read_one

    def remade_meanwhile(project, mic_job, movie_id):
        out = real(project, mic_job, movie_id)
        row = project.micrograph(mic_job, movie_id)
        f = project.abs(row["path"])                 # (the same file: the catalog path is relative)
        project.write_mrc(f, np.full((512, 512), 3.0, np.float32), APIX, "float16")
        st = os.stat(f)
        os.utime(f, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))
        project.add_micrograph(mic_job, movie_id, f, APIX, (512, 512),
                               pp.CTFFit(20000.0, 20000.0, 0.0, 6.0, 1.0, {}))
        return out
    monkeypatch.setattr(pm, "_read_one", remade_meanwhile)
    pool = ThreadPoolExecutor(1)
    pm.read_ahead(pool, prj, mc, m)
    img, _, ctf = pm._load_mic(prj, mc, m)
    pool.shutdown(wait=True)
    assert prj.micrograph(mc, m)["path"] == row0                      # (the same path, made again)
    assert float(img.mean()) == 3.0 and float(ctf.defocus_u) == 20000.0


def test_a_waiting_change_decides_what_is_left_out_and_reads_only_the_pass(tmp_path, monkeypatch):
    """While a threshold change waits, what an Extract leaves out follows the keep the change makes, not the stored
    keep or n_kept (a change being applied writes keep before n_kept; one that failed writes neither): a lower
    threshold brings micrographs back, a higher one leaves them out - not done either way; the picks table is read
    once, for the micrographs of the pass only."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    asked = []
    cls = type(prj.table(prj.job(pk.id), "picks"))
    real = cls.read

    def read(self, *a, **k):
        asked.append(sorted(k.get("movies") or []))
        return real(self, *a, **k)
    monkeypatch.setattr(cls, "read", read)
    prj.update_params(prj.job(pk.id), threshold=-1.0, threshold_rev=3)      # every candidate kept
    tk = pl._takes(prj, [prj.job(ex.id)], [ids[1], ids[2], ids[3]], log=None, write=False)
    assert tk["ids"] == [ids[1], ids[3]] and tk["out"]["no_picks"] == [ids[2]]
    assert len(asked) == 1 and set(asked[0]) <= {ids[1], ids[2], ids[3]}, asked    # (one read, the pass's only)
    prj.update_params(prj.job(pk.id), threshold=2.0, threshold_rev=4)       # none kept
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert tk["ids"] == [] and sorted(tk["out"]["no_picks"]) == sorted(ids)


def test_beside_a_change_being_applied_one_unreadable_micrograph_holds_only_itself(tmp_path, monkeypatch):
    """One micrograph's picks unreadable while a change waits: only it is left out (a later pass looks again), not
    every micrograph read with it."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    prj.update_params(prj.job(pk.id), threshold=-1.0, threshold_rev=3)      # every candidate kept
    cls = type(prj.table(prj.job(pk.id), "picks"))
    real = cls.read

    def read(self, *a, **k):
        if ids[3] in (k.get("movies") or []):
            raise OSError("unreadable shard")
        return real(self, *a, **k)
    monkeypatch.setattr(cls, "read", read)
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert tk["ids"] == [ids[0], ids[1]] and sorted(tk["out"]["no_picks"]) == [ids[2], ids[3]]


@needs_device
def test_an_extract_cuts_a_waiting_change_not_the_stored_keep(tmp_path, reads):
    """A threshold saved on a finished picker's page and not yet applied to its stored picks (its re-flag still
    running, or failed): an Extract cut the stored keep - the old threshold's - and the micrograph was done for ever.
    The keep the change makes is now computed from the stored candidates and cut; nothing of the picker is written."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ex = pl.ensure_box(prj, ex)
    prj.update_params(prj.job(pk.id), threshold=-1.0, threshold_rev=1)     # every candidate kept, once applied
    out = pm.process_movie_extract(prj, prj.job(ex.id), ids[1])
    assert out["particles"] == 12 and _rows(prj, ex) == [ids[1]], out
    assert pm.picks_pending(prj.job(pk.id)) and not prj.picks(prj.job(pk.id), ids[1])["keep"].any()


def test_split_parts_keep_each_others_left_out_micrographs(tmp_path):
    """The parts of a split cluster run each judge their own micrographs with their own Gate and wrote their own list
    over left_out.json: the last part's alone was left (the summary's and page's counts too low). Each part's verdicts
    are now merged into the file as it is; a stem a part has not judged keeps the file's entry."""
    from celeris import miclimits as ml
    prj, mc, pk, ex, ids = _chain(tmp_path)
    st = {m: prj.movie(m)["stem"] for m in ids}
    ml.save(prj, mc, hand={st[ids[0]]: False, st[ids[3]]: False})
    a = ml.Gate(prj, prj.job(mc.id), prj.job(ex.id))                # (both started before either wrote)
    b = ml.Gate(prj, prj.job(mc.id), prj.job(ex.id))
    assert not a.accepted(ids[0]) and a.accepted(ids[1])
    assert not b.accepted(ids[3]) and b.accepted(ids[2])
    assert set(ml.left_out(prj.job(ex.id))) == {st[ids[0]], st[ids[3]]}
    ml.save(prj, mc, hand={st[ids[3]]: False})                      # (a's micrograph kept by hand now: a new Gate)
    c = ml.Gate(prj, prj.job(mc.id), prj.job(ex.id))
    assert c.accepted(ids[0])
    assert set(ml.left_out(prj.job(ex.id))) == {st[ids[3]]}


def test_a_left_out_list_read_failing_is_not_written_over(tmp_path, monkeypatch):
    """A part whose read of left_out.json failed for a moment merged into nothing and wrote its own verdicts over the
    other parts'. Now it leaves the file as it is (its next verdict writes); a missing file is a new one."""
    import builtins
    from celeris import miclimits as ml
    prj, mc, pk, ex, ids = _chain(tmp_path)
    st = {m: prj.movie(m)["stem"] for m in ids}
    ml.save(prj, mc, hand={st[ids[0]]: False, st[ids[3]]: False})
    a = ml.Gate(prj, prj.job(mc.id), prj.job(ex.id))
    b = ml.Gate(prj, prj.job(mc.id), prj.job(ex.id))
    assert not a.accepted(ids[0])
    real, path = builtins.open, prj.job(ex.id).out(ml.LEFT_OUT)

    def flaky(f, mode="r", *k, **kw):
        if str(f) == path and "r" in mode:
            raise PermissionError("busy")
        return real(f, mode, *k, **kw)
    monkeypatch.setattr(builtins, "open", flaky)
    assert not b.accepted(ids[3])
    monkeypatch.setattr(builtins, "open", real)
    assert set(ml.left_out(prj.job(ex.id))) == {st[ids[0]]}
    assert not b.accepted(ids[3])                                   # (asked again: merged now)
    assert set(ml.left_out(prj.job(ex.id))) == {st[ids[0]], st[ids[3]]}


@needs_device
def test_picks_written_in_the_extracts_thread_get_a_change_saved_after(tmp_path, reads):
    """One GPU: the picker's picks written in this thread (_mem_picks) were cut as they were made, a threshold saved
    on its page after the write unapplied. Now a waiting change sends the Extract to the table, where it is applied."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ex = pl.ensure_box(prj, ex)
    pm._mem_picks[(pk.id, ids[1])] = prj.picks(prj.job(pk.id), ids[1])      # (written here: none kept)
    prj.update_params(prj.job(pk.id), threshold=-1.0, threshold_rev=1)     # saved after: every candidate kept
    assert pm.process_movie_extract(prj, prj.job(ex.id), ids[1])["particles"] == 12


@needs_device
def test_a_change_that_cannot_be_computed_cuts_nothing_now(tmp_path, reads, monkeypatch):
    """The keep a waiting change makes could not be computed here (a region map unreadable for a moment, say): the
    stored keep - the old one's - was cut and the micrograph done for ever. Now nothing is cut and it stays not done."""
    from celeris import pickthreshold as pt
    prj, mc, pk, ex, ids = _chain(tmp_path)
    ex = pl.ensure_box(prj, ex)
    prj.update_params(prj.job(pk.id), threshold=2.0, threshold_rev=1)

    def broken(*a, **k):
        raise OSError("region map unreadable")
    monkeypatch.setattr(pt, "keep_for", broken)
    assert pm.process_movie_extract(prj, prj.job(ex.id), ids[0])["particles"] == 0
    assert _rows(prj, ex) == []


def test_a_micrograph_without_candidates_is_judged_too_while_a_change_waits(tmp_path, monkeypatch):
    """A membrane change (mode along) can make candidates on a micrograph that has none stored: it was left out
    before its keep was computed. Now it is judged like the others (here: a computed keep holding one pick)."""
    prj, mc, pk, ex, ids = _chain(tmp_path)
    prj.update_params(prj.job(pk.id), threshold_rev=1)
    real = pl.current_picks

    def made(project, pj, m, z, **k):
        if m == ids[2]:
            return dict(z, keep=np.ones(1, bool))
        return real(project, pj, m, z, **k)
    monkeypatch.setattr(pl, "current_picks", made)
    tk = pl._takes(prj, [prj.job(ex.id)], ids, log=None, write=False)
    assert ids[2] in tk["ids"] and ids[2] not in tk["out"].get("no_picks", [])


def test_a_gate_begun_on_an_unreadable_list_still_takes_an_entry_off(tmp_path, monkeypatch):
    """left_out.json unreadable when a Gate began: it read no entries, so a micrograph now kept was no change to it and
    the file kept saying it was left out. Now that Gate's first verdict merges into the file."""
    import builtins
    from celeris import miclimits as ml
    prj, mc, pk, ex, ids = _chain(tmp_path)
    st = {m: prj.movie(m)["stem"] for m in ids}
    ml.save(prj, mc, hand={st[ids[0]]: False})
    assert not ml.Gate(prj, prj.job(mc.id), prj.job(ex.id)).accepted(ids[0])
    assert set(ml.left_out(prj.job(ex.id))) == {st[ids[0]]}
    ml.save(prj, mc, hand={})
    real, path = builtins.open, prj.job(ex.id).out(ml.LEFT_OUT)

    def flaky(f, mode="r", *k, **kw):
        if str(f) == path and "r" in mode:
            raise PermissionError("busy")
        return real(f, mode, *k, **kw)
    monkeypatch.setattr(builtins, "open", flaky)
    c = ml.Gate(prj, prj.job(mc.id), prj.job(ex.id))
    monkeypatch.setattr(builtins, "open", real)
    assert c.accepted(ids[0])
    assert ml.left_out(prj.job(ex.id)) == {}
