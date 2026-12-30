# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What the simulated CB1-Gi collection (2,756 movies at 400 per hour, records/benchmarks/live-sim.md) found in a Live session on defaults:

- a live gain re-estimate made EVERY micrograph again at every doubling once the estimate's sample was capped at
  gain_movies (200): 336 -> 672 movies 1.31 % apart, all noise of two equal-size estimates (gainest.remake_needed:
  again only when the new gain is that much better or the difference is past the two estimates' errors; a movie whose
  segment changed - a re-gain found since - by the difference alone);
- a continuous Refine3D round started 51 s after such a remake on the 334 of its selection's 190,024 particles whose
  images were still there (jobs._short_selection: the round waits);
- the continuous Refine3D's pinned particle stores of every round stayed with the process (PyTorch's host allocator
  cache, power-of-two blocks: 8 + 16 + 32 GB after rounds of 7.3 / 9.4 / 23.9 GB), until its memory limit killed the
  session (gpu.empty_host_cache in engine.release_cache, and after each live round).

    CELERIS_DEVICE=cpu pytest -q tests/test_live_sim_fixes.py
"""
import time

import pytest

from celeris import gainest as ge
from celeris import gpu
from celeris import jobs as J


def test_remake_needed_on_noise_and_on_change():
    # measured: 20 -> 40 -> 80 -> 160 movies (a larger sample each time): made again
    assert ge.remake_needed(1.58, 2.74, 2.23) and ge.remake_needed(1.42, 2.23, 1.72) and ge.remake_needed(1.18, 1.72, 1.28)
    # 168 -> 200 of 336 and 200 of 336 -> 200 of 672: noise of two estimates of about the same error - kept
    assert not ge.remake_needed(1.16, 1.28, 1.19) and not ge.remake_needed(1.31, 1.19, 1.19)
    # a difference well past both estimates' errors (a changed pattern): made again
    assert ge.remake_needed(4.0, 1.19, 1.19)
    assert not ge.remake_needed(0.9, 3.0, 1.0)                     # below REMAKE_PCT: never
    assert ge.remake_needed(1.2, None, None)                       # residuals unknown (an older record): as before


def test_host_cache_released(monkeypatch):
    calls = []
    monkeypatch.setattr(gpu, "available", lambda: True)
    monkeypatch.setattr(gpu, "empty_cache", lambda: calls.append("gpu"))
    monkeypatch.setattr(gpu.torch._C, "_host_emptyCache", lambda: calls.append("host"), raising=False)
    from celeris.engine import release_cache
    release_cache()
    assert calls == ["gpu", "host"]


def test_short_selection_waits_then_gives_up(tmp_path):
    """A Select of 1,000 particles on 10 micrographs; 9 of them made again, their particles with new uids (the picks
    moved with the new gain): the round waits; past LIVE_SHORT_WAIT_S, or more than the best round had: it runs."""
    import numpy as np
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    ex = p.new_job("Extract", {}, [], "x")
    sel = p.new_job("Select", {}, [ex], "s")
    uid, mv = np.arange(1000, dtype=np.int64), np.repeat(np.arange(1, 11), 100)
    p.table(sel, "particles").write(dict(uid=uid), mv)
    p.table(ex, "particles").write(dict(uid=np.where(mv == 1, uid, uid + 10_000)), mv)
    sel = p.job(sel.id)
    why = J._short_selection(p, sel, 1000, None)
    assert why and "100 of the 1,000" in why
    assert "100 of" in J._short_selection(p, sel, 1000, None, floor=900)              # fewer than the best round
    assert J._short_selection(p, sel, 1000, None, floor=50) is None                  # more than it: a larger round
    assert J._short_selection(p, sel, 1000, time.time() - J.LIVE_SHORT_WAIT_S - 1) is None    # waited enough
    p.table(ex, "particles").write(dict(uid=uid), mv)                                # the same particles: it runs
    assert J._short_selection(p, sel, 1000, time.time()) is None


pytestmark_gpu = pytest.mark.skipif(not gpu.count(), reason="needs a GPU (or CELERIS_DEVICE=cpu)")


@pytestmark_gpu
def test_capped_reestimate_keeps_micrographs_and_a_regain_remakes_its_movies(tmp_path, monkeypatch):
    """Synthetic counting movies (tests/test_gain_estimate.py), a re-gain at movie 12 of 24. Estimates capped at 6
    movies: the second (6 of 12) keeps the micrographs of the first; at 24 the change point is found and the movies
    after it, made with the one gain before, are made again."""
    from test_gain_estimate import NX, NY, _project
    monkeypatch.setattr(ge, "LIVE_MIN_MOVIES", 6)
    prj, imp, mc = _project(tmp_path, [(NY, NX)], regain_at=12, n_each=24)
    prj.update_params(mc, gain_movies=6)
    mc = prj.job(mc.id)
    ids = [int(i) for i in prj.movies(imp)["id"]]
    log = lambda *a: None
    assert ge.live_step(prj, mc, ids[:6], log)[0]

    def made(upto):                                           # micrographs of ids[:upto] with the estimate there is now
        rec = ge.read_record(mc)
        for m in ids[:upto]:
            seg = ge._segment(rec, f"{NY}x{NX}", m, prj)
            p = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
            prj.add_micrograph(mc, m, p, 1.0, (NY, NX), meta=dict(gain_file=seg["file"], gain_group=f"{NY}x{NX}"))
    made(6)
    ready, remake = ge.live_step(prj, mc, ids[:12], log)      # 6 of 12 movies, as many as before: noise
    assert ready and remake == []
    made(12)
    prj.update_params(mc, gain_movies=24)
    mc = prj.job(mc.id)
    for m in ids[12:20]:                                      # made after the re-gain with the one gain there was
        seg = ge._segment(ge.read_record(mc), f"{NY}x{NX}", m, prj)
        p = mc.per_movie("Micrographs", prj.movie(m), ".mrc")
        prj.add_micrograph(mc, m, p, 1.0, (NY, NX), meta=dict(gain_file=seg["file"], gain_group=f"{NY}x{NX}"))
    ready, remake = ge.live_step(prj, mc, ids[:24], log)
    rec = ge.read_record(mc)
    assert len(rec["groups"][0]["segments"]) == 2, rec["groups"][0].get("changes")
    assert set(ids[12:20]) <= set(remake), (sorted(remake), ids[12:20])


def test_queued_stage_job_says_it_waits_for_a_gpu(tmp_path):
    """Every GPU held by other projects' jobs and programs (the simulated collection's restart): the motion
    card said nothing while its job sat queued, and its stall read "nothing runs - is the dashboard's queue on?". A
    queued stage job with the queue's GPU wait (summary gpu_wait) says it, on the card and in the stall."""
    from celeris import livesession as L
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(mc.id), "queued", {})
    p.write_summary(p.job(mc.id), dict(p.summary_of(p.job(mc.id)),
                                       gpu_wait="GPU 0: another program in use (python, 6 GB); GPU 1: hetero x, {t:1}"))
    with p._db() as c:                                       # queued 10 min ago, its input (the Import) done
        c.execute("UPDATE jobs SET updated=? WHERE id=?", (time.time() - 600, mc.id))
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert "queued for a GPU: GPU 0: another program in use" in row["why"], row["why"]
    assert "{t:" not in row["why"] + row["stall"]
    assert row["stall"] and "no GPU free" in row["stall"] and "is the dashboard's queue on" not in row["stall"], row


def test_waiting_refinement_and_2d_take_turns_on_a_gpu(tmp_path, monkeypatch):
    """Two GPUs left to the session (the others held by other projects): the continuous refinement, waiting
    between rounds for a larger selection, held one and continuous 2D sat queued for it. The waiting refinement makes
    room (stopped by the session, not by the user: the stage stays running) and is queued again as itself, from its
    best round, once its next round is due; 2D waiting between rounds makes room for a refinement queued for a round."""
    from celeris import livesession as L
    from celeris import scheduler
    from test_live_swaps import _chain, _fake_stop, _mic, _project, _rows, _running, _stage
    _fake_stop(monkeypatch)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [3])
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    pk, ex = _chain(p, mc, rng, n=30)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    sel = p.new_job("Select", {}, [ex], "s1")
    p.set_status(p.job(sel.id), "finished", dict(particles=60))
    L.set_stage(p, "select", job=sel.id, state="running")
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=sel.id, particles=sel.id, n=60))
    L.set_stage(p, "refine", job=rf.id, state="running", options=dict(min_particles=50))
    _running(p, rf, run_gpus=[3])
    # its round on s1 handed over, not begun yet (the job reads its params every 10 s: still "waiting"): not stopped
    p.write_summary(p.job(rf.id), dict(live=dict(state="waiting", rounds=0)))
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10),
                             params=dict(live=True, stream=True, live_extracted=90))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    p.set_status(p.job(c2.id), "queued", dict(gpu_wait="GPU 3: project prj job %03d, {t:%d}" % (rf.id, time.time())))
    did = L.tick(p)
    assert p.job(rf.id).status == "running" and not p.job(rf.id).params.get("live_yield"), did
    p.write_summary(p.job(rf.id), dict(live=dict(state="waiting", rounds=1, best_round=1,
                                                 history=[dict(round=1, select=sel.id)])))   # its round done
    did = L.tick(p)
    assert p.job(rf.id).status == "cancelled" and p.job(rf.id).params.get("live_yield"), did
    assert any("Refine" in t and "makes room for" in t for t in did), did
    assert _stage(p, "refine")["state"] == "running" and "made room" in str(_rows(p)["refine"]["why"])
    L.tick(p)                                              # no larger selection: it stays stopped, the card says why
    assert p.job(rf.id).status == "cancelled" and "next round at a selection of" in _rows(p)["refine"]["why"]
    sel2 = p.new_job("Select", {}, [ex], "s2")             # a larger selection: queued again as itself, its round on it
    p.set_status(p.job(sel2.id), "finished", dict(particles=90))
    L.set_stage(p, "select", job=sel2.id)
    L.tick(p)
    j = p.job(rf.id)
    assert j.status == "queued" and not j.params.get("live_yield") and j.params["live_round"]["select"] == sel2.id
    # now 2D runs on GPU 3, waiting between rounds, and the refinement is queued for that GPU: 2D makes room
    _running(p, c2, run_gpus=[3])
    p.write_summary(p.job(c2.id), dict(live=dict(state="waiting", round=1, extracted=90, particles=90)))
    p.write_summary(p.job(rf.id), dict(p.summary_of(p.job(rf.id)), gpu_wait="GPU 3: project prj job %03d" % c2.id))
    did = L.tick(p)
    assert p.job(c2.id).status == "cancelled" and p.job(c2.id).params.get("live_yield"), did


@pytest.mark.parametrize("bits", [8, 16])
def test_host_store_in_pieces_reads_as_one(monkeypatch, bits):
    """The packed host store pinned in pieces of at most PIN_CHUNK bytes (PyTorch rounds each pinned block up to a power
    of two: one 47 GB store took 64 GB): many shards, the same values as one - put, get of runs across the cuts, of
    scattered rows, crops, add."""
    import torch
    from celeris import specstore as ss
    n, b = 40, 48
    ft = torch.fft.rfft2(torch.randn(n, b, b, generator=torch.Generator().manual_seed(0)), norm="forward")
    one = ss.PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    monkeypatch.setattr(ss, "PIN_CHUNK", 7 * len(one.pos) * 2 * (1 if bits == 8 else 2))   # 7 rows a piece
    many = ss.PackedSpectra(n, b, bits, float(b), None, "host", ["cpu"])
    assert len(one.shards) == 1 and len(many.shards) == 6 and many.shards[-1][2] == n
    for st in (one, many):
        st.put(torch.arange(n), ft)
    for idx in (torch.arange(5, 30), torch.tensor([3, 7, 1, 30, 31, 32, 39, 0]), torch.arange(n)):
        for bc in (b, 32):
            assert torch.equal(one.get(idx, "cpu", bc), many.get(idx, "cpu", bc))
    d = 0.1 * ft[:9]
    for st in (one, many):
        st.add(torch.arange(4, 13), d, "cpu")
    assert torch.equal(one.get(torch.arange(n), "cpu", b), many.get(torch.arange(n), "cpu", b))


def test_a_killed_process_is_transient():
    """The out-of-memory killer's SIGKILL ("the job's process ended (exit code -9): ...") is retried, as "killed" and
    "out of memory" are; a stop (-15) or an error that would come again is not."""
    from celeris import livesession as L
    assert L._transient("the job's process ended (exit code -9): [load] 443390/553143 particles")
    assert not L._transient("ValueError: 004 holds 0 particles")


def test_gave_up_cleared_once_the_job_runs_again(tmp_path):
    """A stage's "not started again" stall stays only while its job does not run: started again (here by hand, as a
    retry after new code) the card shows no stall."""
    from celeris import livesession as L
    from celeris import scheduler
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10),
                             params=dict(live=True, stream=True, live_extracted=120))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    d = L.load(p)
    d["stages"]["class2d"]["gave_up"] = "006 failed: ... - not started again"
    L.save(p, d)
    p.set_status(p.job(c2.id), "running", {})
    L.tick(p)
    assert not L.load(p)["stages"]["class2d"].get("gave_up")
    assert not {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]["stall"]


@pytestmark_gpu
def test_host_reserve_keeps_room_for_the_job(monkeypatch, tmp_path):
    """A 3D job's packed host store leaves Params.host_reserve_b per particle of the available host memory free for the
    job's own other memory: with the reserve, a store that would fit by 0.6 x available goes partly to disk."""
    from celeris import engine
    from celeris.engine import Classifier2D, Params
    from celeris.sources import StackSource
    from celeris.specstore import packed_bytes
    import mrcfile
    import numpy as np
    ims = np.random.default_rng(0).standard_normal((300, 64, 64)).astype(np.float32)
    path = str(tmp_path / "s.mrcs")
    with mrcfile.new(path) as m:
        m.set_data(ims)
        m.voxel_size = 2.0
    monkeypatch.setattr(engine, "_ram_fs", lambda p: False)
    store = 300 * packed_bytes(64, 8)
    monkeypatch.setattr(engine, "_host_available", lambda: store / 0.5)       # 0.6 x available holds all of it
    monkeypatch.setattr(engine, "HOST_OWN_2D_B", 0)                           # (a job's own memory: the reserve alone)

    def clf(reserve):
        prm = Params(n_classes=2, n_iter=2, diameter_a=80, max_res_a=4.0, nyquist_margin=1.0, seed=5,
                     image_mask_a=-1.0, store_bits=8, spill_dir=str(tmp_path), host_reserve_b=reserve)
        with monkeypatch.context() as m:
            m.setattr(engine, "gpu_free", lambda dev: 0)
            c = Classifier2D(StackSource(path, apix=2.0, no_ctf=True), prm, devices=(gpu.default(),),
                             log=lambda *a: None)
        c._wait_loaded(c.N)
        return c
    assert clf(0.0)._packed.disk is None
    part = clf(0.5 * packed_bytes(64, 8) / 0.5)                               # half the store's size kept free
    assert part._packed.disk is not None and part._packed.mem_bytes < 0.6 * store


def test_failures_in_a_row_reset_by_a_round(tmp_path):
    """MAX_RETRIES counts failures in a row: a continuous job that finished a round since it was started again has
    its count cleared (the simulated collection's refinement had 3 after three out-of-memory kills between good rounds)."""
    from celeris import livesession as L
    from celeris import scheduler
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10),
                             params=dict(live=True, stream=True, live_extracted=120))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    d = L.load(p)
    d["stages"]["class2d"]["fails"] = 3
    L.save(p, d)
    p.set_status(p.job(c2.id), "running", {})
    p.update_params(p.job(c2.id), run_started=time.time() - 100)
    p.write_summary(p.job(c2.id), dict(live=dict(state="waiting", round=2, round_t=time.time() - 200)))
    L.tick(p)
    assert L.load(p)["stages"]["class2d"].get("fails") == 3          # no round since it started: still counted
    p.write_summary(p.job(c2.id), dict(live=dict(state="waiting", round=3, round_t=time.time())))
    L.tick(p)
    assert not L.load(p)["stages"]["class2d"].get("fails")


def test_new_stage_job_starts_without_the_old_ones_failures(tmp_path):
    """A job the session makes for a stage (t.use) starts with no failure count, and a refinement killed before its
    first round (out of memory) is no reason for a new ab initio map."""
    from celeris import livesession as L
    from test_live_control import _session
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    d = L.load(p)
    d["stages"]["refine"].update(fails=4, gave_up="old: failed 4 times in a row")
    L.save(p, d)
    t = L._Tick(p, print)
    j = p.new_job("Refine3D", dict(sym="C1"), [ex], "new")
    t.use("refine", j)
    assert not t.st["refine"].get("fails") and not t.st["refine"].get("gave_up")
    ab = p.new_job("InitialModel", dict(sym="C1"), [ex], "ab")
    p.set_status(p.job(ab.id), "finished", {})
    p.update_params(p.job(j.id), reference=ab.id)
    p.set_status(p.job(j.id), "failed", dict(error="the process ended without finishing (crashed or killed)"))
    sel = p.new_job("Select", {}, [ex], "s")
    assert not L._start_unusable(L._Tick(p, print), p.job(ab.id), p.job(sel.id))


def _two_waiting(tmp_path, monkeypatch):
    """A session whose continuous 2D and continuous refinement both wait between rounds on GPU 3."""
    from celeris import livesession as L
    from celeris import scheduler
    from test_live_swaps import _chain, _fake_stop, _mic, _project, _running
    _fake_stop(monkeypatch)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [3])
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    pk, ex = _chain(p, mc, rng, n=30)
    for j in (pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    sel = p.new_job("Select", {}, [ex], "s1")
    p.set_status(p.job(sel.id), "finished", dict(particles=60))
    L.set_stage(p, "select", job=sel.id, state="running")
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=sel.id, particles=sel.id, n=60))
    L.set_stage(p, "refine", job=rf.id, state="running", options=dict(min_particles=50))
    _running(p, rf, run_gpus=[3])
    p.write_summary(p.job(rf.id), dict(live=dict(state="waiting", rounds=1, best_round=1,
                                                 history=[dict(round=1, select=sel.id)])))
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10),
                             params=dict(live=True, stream=True, live_extracted=90))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    _running(p, c2, run_gpus=[3])
    p.write_summary(p.job(c2.id), dict(live=dict(state="waiting", round=1, extracted=90, particles=90)))
    return L, p, mc, ex, rf, c2


def test_one_queued_job_stops_one_waiting_job(tmp_path, monkeypatch):
    """A Motion job queued for GPU 3, where 2D and the refinement both wait between rounds: one of them makes room in
    a tick, not both."""
    L, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    p.set_status(p.job(mc.id), "queued", dict(gpu_wait="GPU 3: project prj job %03d, {t:%d}" % (c2.id, time.time())))
    did = L.tick(p)
    stopped = [j.id for j in (rf, c2) if p.job(j.id).status == "cancelled"]
    assert len(stopped) == 1, did


def test_2d_that_made_room_ends_after_the_collection(tmp_path, monkeypatch):
    """2D waiting between rounds made room for the refinement's round; then the collection ended with no particle
    after 2D's last round: 2D is queued again (to end - the refinement's last round waits for it to finish), not left
    stopped for particles that never come."""
    L, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    L.configure(p, gpu_yield=True)
    p.set_status(p.job(mc.id), "finished", {})
    p.set_params(p.job(c2.id), live_yield=True)
    p.set_status(p.job(c2.id), "cancelled", dict(p.summary_of(p.job(c2.id))))
    L.tick(p)
    assert p.job(c2.id).status == "cancelled"                  # the collection goes on: it waits for particles
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    from celeris import pipeline
    monkeypatch.setattr(pipeline, "input_done", lambda j: True)
    L.tick(p)
    assert p.job(c2.id).status == "queued" and not p.job(c2.id).params.get("live_yield")


@pytest.mark.parametrize("yielded", [False, True])
@pytest.mark.parametrize("particles", [55, 60, 61])
def test_refinement_ends_on_last_automatic_selection(tmp_path, monkeypatch, yielded, particles):
    """After a round on 60 particles, the last rule-based selection can shrink or stay level.
    Finalize the best round in that case. Even one extra particle still warrants a last round."""
    from pathlib import Path
    from test_live_gate import _over
    L, p, _, _, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    previous = p.job(rf.id).params["live_round"]
    if yielded:
        p.set_params(rf, live_yield=True)
        p.set_status(p.job(rf.id), "cancelled", p.summary_of(rf))
    sel = p.new_job("Select", dict(source=c2.id, source_round=2), [c2], f"live_of{c2.id:03d}r2")
    p.set_status(sel, "finished", dict(particles=particles))
    L.set_stage(p, "select", job=sel.id)
    _over(p)
    p.write_summary(c2, dict(round=2))
    L._t_refine(L._Tick(p, print))
    assert not p.job(rf.id).params.get("live_end")
    assert p.job(rf.id).status == ("cancelled" if yielded else "running")

    # Class2D can finish a newer round before its selection is published.
    p.set_status(c2, "finished", dict(round=3))
    L._t_refine(L._Tick(p, print))
    assert not p.job(rf.id).params.get("live_end")
    assert p.job(rf.id).params["live_round"] == previous

    last = p.new_job("Select", dict(source=c2.id, source_round=3), [c2], f"live_of{c2.id:03d}r3")
    p.set_status(last, "finished", dict(particles=particles))
    L.set_stage(p, "select", job=last.id)
    if particles > 60:
        with monkeypatch.context() as blocked:
            blocked.setattr(L.jobs, "_chain_down", lambda t: "waiting for memory")
            L._t_refine(L._Tick(p, print))
            assert not p.job(rf.id).params.get("live_end")
            assert p.job(rf.id).params["live_round"] == previous
    L._t_refine(L._Tick(p, print))
    job = p.job(rf.id)
    assert job.status == ("queued" if yielded else "running")
    assert job.params.get("live_end") and not job.params.get("live_yield")
    if particles > 60:
        assert job.params["live_round"]["select"] == last.id
    else:
        assert job.params["live_round"] == previous
        Path(job.data_path, "live", "best").mkdir(parents=True)
        summary = J._live_refine3d(p, job)
        assert summary["live"]["state"] == "ended" and summary["live"]["best_round"] == 1


@pytest.mark.parametrize("how", ["stage_stop_play", "yielded_then_stop_play"])
def test_a_stopped_and_played_2d_finishes_after_the_collection(tmp_path, monkeypatch, how):
    """■ then ▶ of the 2D stage after its continuous job classified everything extracted, no particle after the ▶: once
    the collection is over the job is started again to finish (as one that had made room, or was killed). It stayed
    cancelled - "again when more come" - so the last selection never came, the continuous refinement never got its
    end and held its GPU: the session never ended."""
    L, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    p.set_status(p.job(mc.id), "finished", {})
    if how == "yielded_then_stop_play":
        p.set_params(p.job(c2.id), live_yield=True)
        p.set_status(p.job(c2.id), "cancelled", dict(p.summary_of(p.job(c2.id)), error="stopped by the user"))
    L.set_stage(p, "class2d", state="stopped")
    assert p.job(c2.id).status == "cancelled"
    L.set_stage(p, "class2d", state="running")
    L.tick(p)
    assert p.job(c2.id).status == "cancelled"              # (the collection goes on: again when more come)
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    from celeris import pipeline
    monkeypatch.setattr(pipeline, "input_done", lambda j: True)
    for _ in range(3):
        L.tick(p)
    s = L.load(p)["stages"]
    assert s["class2d"]["state"] == "running"
    assert p.job(c2.id).status in ("queued", "running", "finished"), s["class2d"].get("why")


@pytest.mark.parametrize("grown", [False, True])
def test_a_stopped_and_played_refinement_goes_on_as_itself(tmp_path, monkeypatch, grown):
    """■ then ▶ of the refine stage (a continuous Refine3D with a round done): the same job goes on from its best round
    when the next selection comes or the collection is over. It stayed cancelled for ever on the selection it had, and
    any other selection made a new Refine3D from the ab initio map (the stopped job's rounds dropped)."""
    from test_live_gate import _over
    L, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    sel0 = L._Tick(p, print).job("select")
    ab = p.new_job("InitialModel", dict(select=sel0.id), [sel0], "ab")
    p.set_status(ab, "finished", {})
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    L.set_stage(p, "refine", state="stopped")
    assert p.job(rf.id).status == "cancelled"
    L.set_stage(p, "refine", state="running")
    L.tick(p)
    p.set_status(mc, "finished", {})                       # the collection ends: the last 2D round's selection
    p.set_status(p.job(ex.id), "finished", {})             # (the movie jobs end: no selection is final before)
    p.set_status(c2, "finished", dict(round=2))
    sel = p.new_job("Select", dict(source=c2.id, source_round=2), [c2], f"live_of{c2.id:03d}r2")
    p.set_status(sel, "finished", dict(particles=200 if grown else 60))
    L.set_stage(p, "select", job=sel.id)
    _over(p)
    for _ in range(3):
        L.tick(p)
    s = L.load(p)["stages"]["refine"]
    now = p.job(s["job"])
    assert now.id == rf.id and now.status in ("queued", "running"), (now.name, now.status, s.get("why"))
    assert not len(p.jobs("Refine3D")[p.jobs("Refine3D")["id"] != rf.id])      # (no new refinement beside it)


def test_a_2d_job_that_failed_for_good_after_the_last_particles_is_shown_failed(tmp_path, monkeypatch):
    """A continuous 2D that failed with an error that is not transient after it classified everything, the collection
    over: the card says it failed, why, and that ▶ starts it again (stall) - and ▶ does. It showed a plain wait ("again
    when more come") for ever, and ▶ changed nothing."""
    L, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    p.set_status(p.job(mc.id), "finished", {})
    p.set_status(p.job(c2.id), "failed", dict(p.summary_of(p.job(c2.id)), error="ValueError: a setting no job runs with"))
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    from celeris import pipeline
    monkeypatch.setattr(pipeline, "input_done", lambda j: True)
    L.tick(p)
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "class2d")
    assert p.job(c2.id).status == "failed"
    assert row["stall"] and "failed" in row["stall"] and "a setting no job runs with" in row["stall"], row
    time.sleep(0.02)
    L.set_stage(p, "class2d", state="running")             # ▶: once more
    L.tick(p)
    assert p.job(c2.id).status == "queued", L.load(p)["stages"]["class2d"].get("why")


def test_a_failed_last_batch_2d_round_is_shown_failed_and_play_runs_it_again(tmp_path, monkeypatch):
    """Batch 2D (continuous off): the last round failed, the collection over - no later round will come. The card says
    the round failed and why (stall); ▶ makes it again on the same particles. It showed "next round at N particles"."""
    from test_live_control import _session
    from celeris import livesession as L
    from celeris import scheduler
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=10))
    n = L._so_far(p, p.job(ex.id))[1]
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10), params=dict(live_extracted=n))
    L.set_stage(p, "class2d", job=c2.id)
    p.set_status(p.job(c2.id), "failed", {"error": "ValueError: a setting no job runs with"})
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    time.sleep(0.02)
    L.tick(p)
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "class2d")
    assert row["stall"] and "the last 2D round, failed" in row["stall"], row.get("why")
    before = len(p.jobs("Class2D"))
    L.set_stage(p, "class2d", state="running")             # ▶
    L.tick(p)
    assert len(p.jobs("Class2D")) == before + 1, L.load(p)["stages"]["class2d"].get("why")


@pytest.mark.parametrize("over", [False, True])
def test_a_refinement_stopped_before_its_first_round_is_started_again_by_play(tmp_path, monkeypatch, over):
    """■ on the refine stage while its continuous Refine3D is queued or computing round 1 (no round done), then ▶: the
    same job is started again for that round. With no completed round the resume was passed over and "has this
    selection: again when a larger one comes" left it cancelled - after the last selection, for ever."""
    from test_live_gate import _over
    L, p, mc, ex, rf, c2 = _two_waiting(tmp_path, monkeypatch)
    monkeypatch.setattr(L.jobs, "_free_gb", lambda *a: 32.)
    p.write_summary(p.job(rf.id), dict(live=dict(state="working")))          # round 1 under way: none done
    sel0 = L._Tick(p, print).job("select")
    ab = p.new_job("InitialModel", dict(select=sel0.id), [sel0], "ab")
    p.set_status(ab, "finished", {})
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    L.set_stage(p, "refine", state="stopped")
    assert p.job(rf.id).status == "cancelled"
    if over:
        p.set_status(mc, "finished", {})
        p.set_status(p.job(ex.id), "finished", {})         # (the movie jobs end: no selection is final before)
        p.set_status(c2, "finished", dict(round=1))
        _over(p)
    L.set_stage(p, "refine", state="running")
    for _ in range(2):
        L.tick(p)
    s = L.load(p)["stages"]["refine"]
    now = p.job(s["job"])
    assert now.id == rf.id and now.status in ("queued", "running"), (now.name, now.status, s.get("why"))
    assert not len(p.jobs("Refine3D")[p.jobs("Refine3D")["id"] != rf.id])


def test_a_second_continuous_job_is_not_stopped_for_a_waiter_served_a_tick_ago(tmp_path, monkeypatch):
    """Continuous 2D, waiting between rounds, is stopped for a queued movie job; its process takes seconds to go and
    the queue has not tried the slot yet, so the movie job still shows its refusal at the next tick. What a tick made
    room for was that tick's own note: the refinement, waiting too, was stopped for the same job ten seconds later
    (both reload every particle afterwards). The room being made is remembered while it is being made."""
    from celeris import livesession as L
    from celeris import scheduler
    from test_live_swaps import _chain, _fake_stop, _mic, _project, _running
    _fake_stop(monkeypatch)
    monkeypatch.setattr(scheduler, "queue_gpus", lambda: [3, 4])
    p, imp, mc, folder, rng = _project(tmp_path)
    for m in p.movies()["id"]:
        _mic(p, mc, m)
    pk, ex = _chain(p, mc, rng, n=30)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    sel = p.new_job("Select", {}, [ex], "s1")
    p.set_status(p.job(sel.id), "finished", dict(particles=60))
    L.set_stage(p, "select", job=sel.id, state="running")
    rf = p.new_job("Refine3D", dict(sym="C1"), [ex], "live")
    p.update_params(p.job(rf.id), live=True, live_round=dict(select=sel.id, particles=sel.id, n=60))
    L.set_stage(p, "refine", job=rf.id, state="running", options=dict(min_particles=50))
    _running(p, rf, run_gpus=[4])
    p.write_summary(p.job(rf.id), dict(live=dict(state="waiting", rounds=1, best_round=1,
                                                 history=[dict(round=1, select=sel.id)])))   # its round done
    c2 = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=10),
                             params=dict(live=True, stream=True, live_extracted=90))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    _running(p, c2, run_gpus=[3])
    p.write_summary(p.job(c2.id), dict(live=dict(state="waiting", round=1, particles=90)))
    wait = dict(gpu_wait="GPU 3, 4: in use")
    p.set_status(p.job(mc.id), "queued", wait)                     # the movie job, refused a slot on either card
    did = L.tick(p)
    assert p.job(c2.id).status == "cancelled" and p.job(c2.id).params.get("live_yield"), did
    assert p.job(rf.id).status == "running", did                   # (one job a tick: as before)
    if p.job(mc.id).status != "queued" or not p.summary_of(p.job(mc.id)).get("gpu_wait"):
        p.set_status(p.job(mc.id), "queued", wait)                 # (the queue has not come by yet)
    did = L.tick(p)
    assert p.job(rf.id).status == "running" and not p.job(rf.id).params.get("live_yield"), did
    assert p.job(c2.id).params["live_yield_for"] == ["gpu", mc.id]
    monkeypatch.setattr(L.gpus, "ROOM_SETTLE_S", 0.0)              # the room was made long ago and the job still waits:
    if p.job(mc.id).status != "queued" or not p.summary_of(p.job(mc.id)).get("gpu_wait"):
        p.set_status(p.job(mc.id), "queued", wait)
    did = L.tick(p)                                                # the refinement's turn
    assert p.job(rf.id).status == "cancelled" and p.job(rf.id).params.get("live_yield"), did
