# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The live session's control and failure cases (livesession.py), found replaying a collection (CPU, instant): a gate
that rejects everything, a stage whose tick fails, a movie job failing again and again, a job stopped on its page,
a corrupt movie, two ticks at once, a 2D round no class of which passes, the refinement rounds (later ones from the
best map and poses, the particles selected since searching first; a full-size re-extraction), the last round once the collection is over, the
page's numbers against the catalog, run once with auto off, an Import job made while a movie is being written.

    pytest -q tests/test_live_control.py
"""
import os
import shutil
import threading
import time

import numpy as np
import pytest

from celeris import livesession as L
from celeris import scheduler
from celeris.project import Project


def _session(tmp_path, n_movies=3, per_movie=40):
    """Import -> MotionCtf -> Pick -> Extract with per_movie particles on each movie, as a live chain leaves them."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "movies"
    folder.mkdir()
    for i in range(n_movies):
        (folder / f"m{i}.tif").write_bytes(rng.bytes(2048))
    p = Project(str(tmp_path / "prj"))
    from celeris.moviejobs import ImportSettings, import_job
    imp = import_job(p, ImportSettings(movies=str(folder)))
    mc = scheduler.queue_job(p, "MotionCtf", dict(movies=imp.id), dict(apix=1.0, dose_total=40, figures="none"))
    pk = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    ex = scheduler.queue_job(p, "Extract", dict(picks=pk.id), dict(particle_a=180.0))
    for m in p.movies()["id"]:
        _extract(p, mc, pk, ex, int(m), per_movie, rng)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    for k, j in (("import", imp), ("motion", mc), ("pick", pk), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    L._sizes.clear()
    L._folder.clear()
    return p, imp, mc, pk, ex, folder


def _extract(p, mc, pk, ex, m, n, rng):
    path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, m, path, 1.0, (64, 64))
    xy = rng.uniform(100, 4000, (n, 2))
    score = rng.uniform(0, 1, n)
    p.add_picks(pk, m, dict(xy_a=xy, score=score), np.ones(n, bool), 0.1)
    p.add_particles(ex, m, xy, rng.standard_normal((n, 8, 8)).astype(np.float32), 4.0,
                    columns=dict(score=score.astype(np.float32)))


def _new_movie(p, imp, mc, pk, ex, folder, name, rng, n=40):
    (folder / name).write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / name)], job=imp, live=True)
    m = int(p.movies()["id"].max())
    _extract(p, mc, pk, ex, m, n, rng)


def _jobs(p, typ):
    return [int(i) for i in p.jobs(typ)["id"]]


def test_gate_rejecting_everything(tmp_path):
    """A gate nothing passes raised out of the tick at every tick (filtersel: "no particle is inside these ranges"),
    so the stages after it never ran; now 2D waits for more particles, and no Select job is made at every tick."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "gate", state="running", options=dict(rules=[dict(col="score", min=5.0, max=None)]))
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100, grow=1.5))
    did = L.tick(p)
    assert any("none of 120 particles pass" in t for t in did), did
    n_sel = len(_jobs(p, "Select"))
    assert not _jobs(p, "Class2D")
    L.tick(p)
    assert len(_jobs(p, "Select")) == n_sel and not _jobs(p, "Class2D")       # no job at every tick
    row = {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]
    assert "particle filter" in row["why"] and not row["error"]
    L.set_stage(p, "gate", options=dict(rules=[dict(col="score", min=0.0, max=None)]))   # rules that pass
    did = L.tick(p)
    assert any(t.startswith("Particle filter: 120 of 120") for t in did) and _jobs(p, "Class2D"), did


def test_gate_with_a_region(tmp_path):
    """A gate of a region drawn on a 2D plot alone (no ranges; filtersel.region_mask) makes the batch round's Select of
    the particles inside it; continuous 2D gets the regions as its job's live_regions / live_invert."""
    from celeris import filtersel
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    v = filtersel.values(p, ex)
    box = [[0.0, 0.0], [5000.0, 0.0], [5000.0, 0.5], [0.0, 0.5]]          # x_a anywhere, score below 0.5
    reg = [dict(x="x_a", y="score", op="add", kind="box", poly=box)]
    with pytest.raises(ValueError, match="3 finite corners"):
        L.set_stage(p, "gate", options=dict(regions=[dict(reg[0], poly=box[:2])]))
    L.set_stage(p, "gate", state="running", options=dict(regions=reg))
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100, grow=1.5))
    did = L.tick(p)
    want = int((v["score"] <= 0.5).sum())
    assert any(t.startswith(f"Particle filter: {want} of 120") for t in did), did
    sel = p.job(max(_jobs(p, "Select")))
    assert set(p.selected_uids(sel)) == set(v["uid"][v["score"] <= 0.5]) and sel.params["regions"][0]["poly"] == box
    (tmp_path / "b").mkdir()
    p2, *_ = _session(tmp_path / "b")
    L.set_stage(p2, "gate", state="running", options=dict(regions=reg, invert=True))
    L.set_stage(p2, "class2d", state="running", options=dict(min_particles=100))
    L.tick(p2)
    c2 = p2.job(L.load(p2)["stages"]["class2d"]["job"])
    assert c2.params["live_regions"][0]["poly"] == box and c2.params["live_invert"] is True
    from celeris.jobs import _live_round_source
    src, n_all = _live_round_source(p2, c2.params["particles"], [], c2.params["live_regions"], True)
    v2 = filtersel.values(p2, p2.job(c2.params["particles"]))
    assert n_all == 120 and src.N == int((v2["score"] > 0.5).sum())


def test_a_failing_stage_does_not_stop_the_others(tmp_path):
    """An error in one stage (here a gate rule on a value that does not exist) is shown on that stage; the movie
    chain in the same tick still runs."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "gate", state="running", options=dict(rules=[dict(col="no_such_value", min=1.0)]))
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    rng = np.random.default_rng(3)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)    # MotionCtf lags: queued again
    L.tick(p)
    assert p.job(mc.id).status == "queued"
    row = {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]
    assert "no_such_value" in (row["error"] or ""), row


def test_movie_job_retried_then_given_up(tmp_path):
    """A failed movie job was queued again at every tick for ever: now a transient failure (a locked catalog, memory, a
    crash) up to MAX_RETRIES times in a row, then the stage shows why; one that fails the same way every time (a gain
    file that is gone) is not started again at all - the card says what failed; ▶ (running again) retries."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(4)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    for k in range(L.MAX_RETRIES):
        p.set_status(p.job(mc.id), "failed", dict(error="sqlite3.OperationalError: database is locked"))
        L.tick(p)
        assert p.job(mc.id).status == "queued", k
    p.set_status(p.job(mc.id), "failed", dict(error="sqlite3.OperationalError: database is locked"))
    did = L.tick(p)
    assert p.job(mc.id).status == "failed" and any("not started again" in t for t in did)
    L.tick(p)
    assert p.job(mc.id).status == "failed"
    L.set_stage(p, "motion", state="running")                # ▶: retries, the count from 0
    L.tick(p)
    assert p.job(mc.id).status == "queued"
    p.set_status(p.job(mc.id), "failed", dict(error="FileNotFoundError: gain.mrc"))
    did = L.tick(p)
    assert p.job(mc.id).status == "failed" and any("gain.mrc" in t for t in did)     # at once: not transient
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert "gain.mrc" in row["stall"] and "gain.mrc" in row["error"] and "same way" in row["stall"]
    L.set_stage(p, "motion", state="running")                # the user fixed it
    L.tick(p)
    assert p.job(mc.id).status == "queued"


def test_stopping_a_stage_and_its_chain(tmp_path):
    """Stopping the Pick stage stops its chain's process (MotionCtf and Extract run in it): MotionCtf, stopped with it,
    is started again (live jobs start whatever their input does); the Extract stopped with it waits, without a job
    and its GPU slot, until the Pick runs again - started alone it held a slot waiting for picks, and the Pick's ▶
    then waited for a slot; ▶ on the Pick starts both. A job stopped on its own page pauses its stage."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(5)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    p.set_status(p.job(mc.id), "cancelled", dict(error=f"stopped with {pk.name}"))
    p.set_status(p.job(pk.id), "cancelled", dict(error="stopped by the user"))
    p.set_status(p.job(ex.id), "cancelled", dict(error=f"stopped with {pk.name}"))
    L.set_stage(p, "pick", state="stopped")
    L.tick(p)
    assert p.job(mc.id).status == "queued" and p.job(pk.id).status == "cancelled"
    assert p.job(ex.id).status == "cancelled"                    # (waits for its Pick: no GPU slot held for it)
    row = {s["stage"]: s for s in L.status(p)["stages"]}["extract"]
    assert "cancelled" not in str(row.get("why")) and pk.name in str(row.get("why"))
    # resumed: both queued again
    p.set_status(p.job(mc.id), "finished", {})
    L.set_stage(p, "pick", state="running")
    L.tick(p)
    assert p.job(pk.id).status == "queued" and p.job(ex.id).status == "queued"
    # a 2D round stopped on its job page: the 2D stage pauses (not a new round at the next tick)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    time.sleep(0.01)
    p.set_status(c2, "cancelled", dict(error="stopped by the user"))
    did = L.tick(p)
    assert L.load(p)["stages"]["class2d"]["state"] == "paused" and any("stopped on its page" in t for t in did)
    assert len(_jobs(p, "Class2D")) == 1
    # stopped on its page and ▶ pressed before the next tick (the stage still "running"): the tick paused it anyway
    # (resumed was only noted when the state changed) and the session sat idle; now ▶ is a "go on"
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False))
    L.tick(p)
    c3 = p.job(L.load(p)["stages"]["class2d"]["job"])
    time.sleep(0.01)
    p.set_status(c3, "cancelled", dict(error="stopped by the user"))
    time.sleep(0.01)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False))
    L.tick(p)
    assert L.load(p)["stages"]["class2d"]["state"] == "running" and len(_jobs(p, "Class2D")) == 3


def test_unreadable_movie_is_not_retried_for_ever(tmp_path):
    """A corrupt movie the MotionCtf job skips kept it lagging: queued again at every tick, reading it each time.
    pipeline.run counts the runs that could not read it (MotionCtf `unreadable`); after two it counts as done (the
    live job does not try it again either)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    (folder / "bad.tif").write_bytes(b"not a tiff")
    p.import_movies([str(folder / "bad.tif")], job=imp, live=True)
    from celeris.pipeline import _note_unreadable
    _note_unreadable(p, p.job(mc.id), ["bad"])
    L.tick(p)
    assert p.job(mc.id).status == "queued"                 # once: maybe a file still being written - again
    p.set_status(p.job(mc.id), "finished", {})
    _note_unreadable(p, p.job(mc.id), ["bad"])
    assert p.job(mc.id).params["unreadable"] == {"bad": 2}
    L.tick(p)                                               # (live: the job runs for the session - queued again
    assert p.job(mc.id).status == "queued"                  # to wait for new movies, the bad one counted as done)
    assert p.job(mc.id).params.get("live")
    from celeris import pipeline as pl
    assert pl._live_input(p, p.job(mc.id))[0]               # (its movies) ...
    _note_unreadable(p, p.job(mc.id), [])                   # one that was read since is taken off
    assert p.job(mc.id).params["unreadable"] == {"bad": 2}


def test_one_tick_at_a_time(tmp_path):
    """Two dashboards (or a dashboard and a script) on one project ticked at once and made every job twice: a tick
    while another holds the project's tick lock does nothing."""
    from celeris import flocks as fcntl
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    with open(L.path(p) + ".tick", "a", encoding="utf-8") as f:              # another process ticking
        fcntl.flock(f, fcntl.LOCK_EX)
        assert L.tick(p) == [] and not _jobs(p, "Class2D")
        fcntl.flock(f, fcntl.LOCK_UN)
    results = []
    th = [threading.Thread(target=lambda: results.append(L.tick(p))) for _ in range(4)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    assert len(_jobs(p, "Class2D")) == 1


def _finished_round(p, c2, res=(20.0, 20.0), parts=(60, 60), apix=None):
    rows = [dict(cls=str(k + 1), particles=n, res_a=r) for k, (r, n) in enumerate(zip(res, parts))]
    uids = p.table(p.job(c2.params["particles"]), "particles").read(["uid"])["uid"] if \
        p.job(c2.params["particles"]).type == "Extract" else p.selected_uids(p.job(c2.params["particles"]))
    cls = np.arange(len(uids)) % len(rows)
    ex = p.job(p.ancestor(p.job(c2.params["particles"]), ("Extract",)))
    mv = p.table(ex, "particles").read(["uid"])
    movie = dict(zip(mv["uid"].tolist(), mv["movie"].tolist()))
    p.table(c2, "particles").write(dict(uid=np.asarray(uids), cls=cls.astype(np.int32)),
                                   np.array([movie[int(u)] for u in uids], np.uint32))
    p.set_status(c2, "finished", dict(particles=len(uids), table=rows, **({"apix": apix} if apix else {})))


def test_select_no_class_passes_noted_once(tmp_path):
    """A 2D round no class of which passes the rule was looked at again at every tick, silently: the page said
    nothing while the session waited. Now noted once, with the best resolution, and shown on the stage."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0, relax=False))   # (the rule as set)
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(20.0, 15.5))
    did = L.tick(p)
    assert [t for t in did if "no class of" in t and "best 15.5" in t], did
    assert [t for t in did if "passes (12 A or better" in t and "{rule}" not in t], did     # the rule, written out
    assert not [t for t in L.tick(p) if "no class" in t]   # once
    row = {s["stage"]: s for s in L.status(p)["stages"]}["select"]
    assert "best 15.5" in row["why"]
    L.set_stage(p, "select", options=dict(max_res_a=16.0))  # the rule changed: looked at again
    did = L.tick(p)
    assert [t for t in did if t.startswith("Select classes: 1 of 2 classes")], did


def test_select_limit_finer_than_the_classes_nyquist(tmp_path):
    """A Live session: classes at 5.28 A/px (Nyquist 10.56 A) and the select rule's default 10 A - no class could
    ever pass, and the card only said "no class passes". It now says why and what to change."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=10.0, relax=False))   # (the rule as set)
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(20.0, 14.7), apix=5.28)
    did = L.tick(p)
    assert [t for t in did if "Nyquist 10.6" in t and "coarser than 10.6" in t], did
    L.set_stage(p, "select", options=dict(max_res_a=16.0))
    did = L.tick(p)
    assert [t for t in did if t.startswith("Select classes: 1 of 2 classes")], did


def test_select_on_stain_waits_for_the_user(tmp_path):
    """Negative stain (MotionCtf stain): neither the resolution rule nor auto separates stain classes (NF155: speck
    junk classes resolve to 17-21 A, the particle's to 20-25 A), so each round gets a Select job waiting for the user's
    choice; ab initio waits for its particles."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.update_params(p.job(mc.id), stain=True)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=30.0))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(20.0, 15.5))
    did = L.tick(p)
    assert [t for t in did if "negative stain" in t], did
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert sel.type == "Select" and sel.params["mode"] == "wait" and sel.params["source"] == c2.id
    assert not [t for t in L.tick(p) if t.startswith("Select classes")]         # once per round


def _fake_ab(p, sel):
    ab = p.new_job("InitialModel", dict(class2d=sel.params["source"], select=sel.id, sym="C1", n_models=1), [sel],
                   "fake")                              # (as new_job stores a Select given as class2d)
    p.set_status(ab, "finished", dict(resolution_a=8.0, particles=10))
    return ab


def test_refine_rounds(tmp_path):
    """Later refinements took the ab initio job's poses, so particles selected after it never counted (the
    refinement uses only particles with poses): now the first refinement starts from the ab initio poses when the
    selection is the one it saw, later ones from the best refinement's poses and map, the particles without a pose
    (selected since) searching first (search_new; restarting every particle from the map diverged on INX-6). With
    reextract_box_a, each on a full-size re-extraction of the selection."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    import sys
    from celeris import lanes
    lanes.save(p, dict(name="gpu-test", kind="slurm", queue="gpu", python=sys.executable), scope="project", approve_=True)   # (saved by this user: approved)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0))
    L.set_stage(p, "refine", state="running", options=dict(continuous=False, min_particles=10, grow=1.2, reextract_box_a=200.0,
                                                            lane="gpu-test"))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(8.0, 8.0))
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    ab = _fake_ab(p, sel)
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    did = L.tick(p)
    assert [t for t in did if t.startswith("Refine:") and "re-extracted" in t], did
    rf = p.job(L.load(p)["stages"]["refine"]["job"])
    rx = p.job(rf.params["particles"])
    assert rx.type == "Extract" and rx.params["select"] == sel.id and rx.params["box_px"] == 0
    from celeris.pipeline import box_inputs
    assert abs(rx.params["raw_box"] - 200.0 / box_inputs(p, p.job(rx.params["picks"]))["mic_apix"]) <= 1
    assert "box_a" not in rx.params and rx.status == "queued"
    # the re-extraction runs where the refinements run (queued without a lane it ran on the dashboard machine)
    assert rx.params["lane"]["name"] == "gpu-test" and rf.params["lane"]["name"] == "gpu-test"
    assert rf.params["poses"] == ab.id and rf.params["reference"] == ab.id and rf.params["live_select"] == sel.id
    assert not [t for t in L.tick(p) if t.startswith("Refine:")]       # busy
    p.set_status(rf, "finished", dict(particles=120, resolution_a=4.0))
    p.set_status(rx, "finished", {})
    assert not [t for t in L.tick(p) if t.startswith("Refine:")]       # the same selection
    # a larger selection (a new 2D round): every particle searches, from the last refinement's map
    rng = np.random.default_rng(7)
    for name in ("m5.tif", "m6.tif"):
        _new_movie(p, imp, mc, pk, ex, folder, name, rng, n=60)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    L.tick(p)
    c3 = p.job(L.load(p)["stages"]["class2d"]["job"])
    assert c3.id != c2.id
    _finished_round(p, c3, res=(8.0, 8.0))
    did = L.tick(p)
    rf2 = p.job(L.load(p)["stages"]["refine"]["job"])
    assert rf2.id != rf.id and [t for t in did if "searching first" in t], did
    assert rf2.params["poses"] == rf.id and rf2.params["reference"] == rf.id and rf2.params["search_new"]
    time.sleep(0.01)                                        # stopped on its page: the stage pauses, nothing re-made
    p.set_status(p.job(rf2.id), "cancelled", dict(error="stopped by the user"))
    did = L.tick(p)
    assert L.load(p)["stages"]["refine"]["state"] == "paused" and len(_jobs(p, "Refine3D")) == 2, did


def test_helical_lattice_refine_needs_no_ab_initio(tmp_path):
    """A helical refine stage with a lattice start waited for an ab initio map it does not use, and every round would
    have started from the lattice again: now the first round starts at once from the lattice (no poses, no map) and
    later ones from the last refinement's map and poses (helical_start map, the segments selected since searching).
    MAVS CARD (EMPIAR-10031): the ab initio route 13.4 A, the lattice start 3.9 A."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    hel = dict(helical_rise_a=5.06, helical_twist_deg=-101.21, helical_start="lattice", n_iter=15)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0))
    L.set_stage(p, "refine", state="running", options=dict(continuous=False, min_particles=10, grow=1.2, settings=hel))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(8.0, 8.0))
    did = L.tick(p)                                     # no ab initio job at all
    assert [t for t in did if t.startswith("Refine:") and "helical lattice" in t], did
    rf = p.job(L.load(p)["stages"]["refine"]["job"])
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    assert rf.type == "Refine3D" and rf.params["particles"] == sel.id
    assert not rf.params.get("poses") and not rf.params.get("reference")
    assert rf.params["helical_start"] == "lattice" and rf.params["helical_rise_a"] == 5.06
    p.set_status(rf, "finished", dict(particles=120, resolution_a=4.0))
    rng = np.random.default_rng(7)
    for name in ("m5.tif", "m6.tif"):
        _new_movie(p, imp, mc, pk, ex, folder, name, rng, n=60)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    L.tick(p)
    _finished_round(p, p.job(L.load(p)["stages"]["class2d"]["job"]), res=(8.0, 8.0))
    did = L.tick(p)
    rf2 = p.job(L.load(p)["stages"]["refine"]["job"])
    assert rf2.id != rf.id and [t for t in did if "searching first" in t], did
    assert rf2.params["poses"] == rf.id and rf2.params["reference"] == rf.id and rf2.params["search_new"]
    assert rf2.params["helical_start"] == "map" and rf2.params["helical_twist_deg"] == -101.21
    assert not L._helical_lattice(dict(helical_start="lattice")) and not L._helical_lattice(dict(helical_rise_a=5.0))


def test_continuous_helical_lattice_refine_starts_without_ab_initio(tmp_path):
    """The continuous refine stage (one Refine3D job, a round per selection) with a lattice start: its job is made at
    once without poses or a map (its later rounds go on from its own best round: jobs._live_refine3d)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    hel = dict(helical_rise_a=5.06, helical_twist_deg=-101.21, helical_start="lattice", n_iter=15)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0))
    L.set_stage(p, "refine", state="running", options=dict(min_particles=10, grow=1.2, settings=hel))
    L.tick(p)
    _finished_round(p, p.job(L.load(p)["stages"]["class2d"]["job"]), res=(8.0, 8.0))
    did = L.tick(p)
    assert [t for t in did if t.startswith("Refine:") and "helical lattice" in t], did
    rf = p.job(L.load(p)["stages"]["refine"]["job"])
    assert rf.params.get("live") and not rf.params.get("poses") and not rf.params.get("reference")
    assert rf.params["helical_start"] == "lattice" and rf.params["live_round"]["select"] == rf.params["particles"]


def test_a_worse_refinement_does_not_replace_the_best(tmp_path):
    """INX-6, 140 movies: the last round (35k particles, restarted from the map) came out at 11.0 A after 5.1 A on
    20k. The page said nothing and a further round would have started from the worse map: now it is noted, the best
    map stays on the card and the next round starts from it."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "refine", state="running", options=dict(continuous=False))
    good = p.new_job("Refine3D", dict(sym="C8", live_select=1), [ex], "good")
    p.set_status(good, "finished", dict(resolution_a=5.1, particles=20000))
    L.set_stage(p, "refine", job=good.id)
    L.tick(p)
    assert L.load(p)["stages"]["refine"]["best"] == good.id
    bad = p.new_job("Refine3D", dict(sym="C8", live_select=2), [ex], "bad")
    p.set_status(bad, "finished", dict(resolution_a=11.0, particles=35000))
    L.set_stage(p, "refine", job=bad.id)
    did = L.tick(p)
    assert [t for t in did if "came out worse" in t and good.name in t], did
    assert not [t for t in L.tick(p) if "came out worse" in t]          # once
    row = {s["stage"]: s for s in L.status(p)["stages"]}["refine"]
    assert row["done"] == 11.0 and row["last"]["job"] == good.name + " (best)" and row["last"]["done"] == 5.1


def test_last_round_when_the_collection_is_over(tmp_path):
    """The last movies' particles (fewer than grow x the last round's) were never classified: once no movie has
    come for end_after_s and the extraction has finished, 2D runs once more on everything."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(end_after_s=60.0))
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100, grow=1.5))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    p.set_status(c2, "finished", dict(particles=120, table=[]))
    rng = np.random.default_rng(8)
    _new_movie(p, imp, mc, pk, ex, folder, "m5.tif", rng)                # 160 < 1.5 x 120
    p.set_status(p.job(ex.id), "finished", {})
    assert not [t for t in L.tick(p) if t.startswith("2D")]
    with p._db() as c:                                                   # the microscope stopped a while ago
        c.execute("UPDATE movies SET added=?", (time.time() - 120,))
    did = L.tick(p)                                                      # the live movie jobs told to end ...
    assert p.job(ex.id).params.get("live_end"), did
    for j in (mc, pk, ex):                                               # ... and ended
        p.set_status(p.job(j.id), "finished", {})
    did = L.tick(p)
    assert p.job(ex.id).status == "finished"                             # (not started again: nothing left)
    assert [t for t in did if t.startswith("2D classes") and "collection is over" in t], did
    assert p.job(L.load(p)["stages"]["class2d"]["job"]).params["live_extracted"] == 160


def test_short_collection_starts_3d_on_the_last_selection(tmp_path):
    """A collection that ended before the selection reached ab initio's min_particles left ab initio (and so the
    refinement) waiting for ever (a collection that ended at 10,595 of 50,000). Once the collection is over and the selection is the
    last 2D round's, ab initio and the first refinement start on it when it holds min_final; below that they wait,
    and say why."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(end_after_s=60.0))
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0))
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=1000, min_final=200))
    L.set_stage(p, "refine", state="running", options=dict(continuous=False, min_particles=1000, min_final=50))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(8.0, 8.0, 8.0), parts=(40, 40, 40))   # (3: ab initio from 2D classes needs 3)
    L.tick(p)
    sel = p.job(L.load(p)["stages"]["select"]["job"])
    n = int(p.summary_of(sel).get("particles") or 0)
    assert 0 < n < 1000
    L.tick(p)
    assert not _jobs(p, "InitialModel")                                  # movies may still come
    row = {s["stage"]: s for s in L.status(p)["stages"]}["abinitio"]
    assert "waiting for a selection of 1,000" in row["why"]
    with p._db() as c:                                                   # the microscope stopped a while ago
        c.execute("UPDATE movies SET added=?", (time.time() - 120,))
    L.tick(p)                                                            # the live movie jobs told to end ...
    for j in (mc, pk, ex):                                               # ... and ended (no selection is final
        p.set_status(p.job(j.id), "finished", {})                        # while the extraction runs)
    L.tick(p)
    assert not _jobs(p, "InitialModel")                                  # n < min_final 200
    row = {s["stage"]: s for s in L.status(p)["stages"]}["abinitio"]
    assert "collection is over" in row["why"] and "min_final" in row["why"], row["why"]
    L.set_stage(p, "abinitio", options=dict(min_final=min(50, n)))
    did = L.tick(p)
    assert [t for t in did if t.startswith("Ab initio:") and "queued" in t], did
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    p.set_status(ab, "finished", dict(resolution_a=8.0, particles=n))
    did = L.tick(p)
    assert [t for t in did if t.startswith("Refine:") and "queued" in t], did


def test_resumed_outside_the_session_is_an_ordinary_job(tmp_path, monkeypatch):
    """A MotionCtf the session made live (live, jobs_per_gpu 5 from the session's share on one GPU), resumed from its
    page after every stage was stopped, ran as a live job capped at a fifth of the card: out of memory on a 0.66 A/px
    movie (a 4.39 GiB frame stack, 2.86 GiB allowed). Resumed while no stage runs it, it is an ordinary job again; while
    its stage runs it stays live; a jobs_per_gpu the user set stays."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(movies=5, class2d=5, three_d=5))
    L.set_stage(p, "motion", job=mc.id, state="running")
    j = p.job(mc.id)
    assert j.params["live"] and j.params["jobs_per_gpu"] == 5 and j.params["live_share"]
    p.set_status(j, "failed", {})
    scheduler.resume_job(p, j, log=lambda *a: None, alone=True)         # the session's own resume: still live
    assert p.job(mc.id).params["live"] and p.job(mc.id).params["jobs_per_gpu"] == 5
    p.set_status(p.job(mc.id), "failed", {})
    scheduler.resume_job(p, mc.id, log=lambda *a: None)                 # by the user, the stage running: still live
    assert p.job(mc.id).params["live"] and p.job(mc.id).params["jobs_per_gpu"] == 5
    for k in ("import", "motion", "pick", "extract"):
        L.set_stage(p, k, state="stopped")
    p.set_status(p.job(mc.id), "failed", {})
    said = []
    j = scheduler.resume_job(p, mc.id, log=said.append)
    assert j.status == "queued" and not j.params.get("live") and not j.params.get("jobs_per_gpu")
    assert scheduler.job_limit(j, 1) == 1 and [s for s in said if "ordinary job" in s], said
    p.update_params(p.job(pk.id), jobs_per_gpu=3, live_share=False, live=True)   # the user's own share
    p.set_status(p.job(pk.id), "failed", {})
    scheduler.resume_job(p, pk.id, log=lambda *a: None)
    assert p.job(pk.id).params["jobs_per_gpu"] == 3 and not p.job(pk.id).params["live"]


def test_restarted_movie_job_goes_to_the_chains_gpu(tmp_path, monkeypatch):
    """3 GPUs or more: the movie jobs share one GPU; a Pick started again on its own goes where the live MotionCtf
    runs (it took an idle GPU and kept it for the session, so 3D waited). A user's own gpus setting stays."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(L.gpus, "gpu_share", lambda project=None: dict(movies=3, class2d=None, three_d=None))
    p.update_params(p.job(mc.id), live=True, run_gpus=[2], run_device="")
    p.set_status(p.job(mc.id), "running", {})
    L._make_live(p, "pick", p.job(pk.id))
    assert p.job(pk.id).params["gpus"] == "2" and p.job(pk.id).params["live_gpus"]
    p.set_status(p.job(mc.id), "finished", {})                 # nothing to share: anywhere again
    L._make_live(p, "pick", p.job(pk.id))
    assert p.job(pk.id).params["gpus"] == "auto"
    p.update_params(p.job(ex.id), gpus="1")                      # the user's choice
    p.set_status(p.job(mc.id), "running", {})
    L._make_live(p, "extract", p.job(ex.id))
    assert p.job(ex.id).params["gpus"] == "1"


def test_curated_pick_ends_with_the_collection(tmp_path):
    """A Pick with a Curate job never writes rows for the micrographs the Curate job rejects; the tick counted them as
    left for it, so once the collection was over the finished live Pick was queued again at every tick and its
    Extract (and the last 2D round / refinement) never ended."""
    from celeris.curate import CurateSettings, curate_job
    p, imp, mc, pk, ex, folder = _session(tmp_path, n_movies=2)
    (folder / "m_bad.tif").write_bytes(np.random.default_rng(4).bytes(2048))
    p.import_movies([str(folder / "m_bad.tif")], job=imp, live=True)
    bad = int(p.movies()["id"].max())
    path = mc.per_movie("Micrographs", p.movie(bad), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, bad, path, 1.0, (64, 64))                       # a micrograph, no picks: rejected
    cj = curate_job(p, mc, CurateSettings(mode="auto"),
                    decisions={int(m): int(m) != bad for m in p.movies()["id"]})
    p.set_status(cj, "finished", dict(limits={}))
    p.update_params(p.job(pk.id), curate=cj.id)
    L.set_stage(p, "import", options=dict(end_after_s=60.0))
    with p._db() as c:                                                   # the microscope stopped a while ago
        c.execute("UPDATE movies SET added=?", (time.time() - 120,))
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    L.tick(p)
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    L.tick(p)
    L.tick(p)
    assert p.job(pk.id).status == "finished" and p.job(ex.id).status == "finished"


def test_status_numbers_errors_and_stalls(tmp_path, monkeypatch):
    """The page: counts from the catalog, a failed job's error and log tail, a job queued too long, what a stage
    waits for and when it should run, the movies' arrival."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=1000))
    L.tick(p)
    st = L.status(p)
    row = {s["stage"]: s for s in st["stages"]}
    with p._db() as c:
        assert row["import"]["done"] == c.execute("SELECT COUNT(*) FROM movies").fetchone()[0] == 3
        assert row["motion"]["done"] == c.execute("SELECT COUNT(*) FROM micrographs WHERE job_id=?", (mc.id,)).fetchone()[0]
        assert row["pick"]["picks"] == c.execute("SELECT SUM(n_kept) FROM picks WHERE job_id=?", (pk.id,)).fetchone()[0]
        assert row["extract"]["particles"] == c.execute("SELECT SUM(n) FROM chunks WHERE job_id=?", (ex.id,)).fetchone()[0]
    assert "first round at 1,000" in row["class2d"]["why"] and st["movies"]["total"] == 3
    assert st["movies"]["last_s"] < 60 and st["ticked_s"] is not None and st["disk_free_gb"] > 0
    # a failed job: its error and the end of its log
    p.set_status(p.job(mc.id), "failed", dict(error="RuntimeError: CUDA error"))
    with open(scheduler.process_log(p.job(mc.id)), "w", encoding="utf-8") as f:
        f.write("line 1\nTraceback (most recent call last):\nRuntimeError: CUDA error\n")
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert row["error"] == "RuntimeError: CUDA error" and row["log_tail"][-1] == "RuntimeError: CUDA error"
    # queued with its inputs done, for longer than STALL_QUEUED_S
    monkeypatch.setattr(L.state, "STALL_QUEUED_S", -1.0)
    p.set_status(p.job(mc.id), "queued")
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert row["stall"] and "nothing runs" in row["stall"]


def test_auto_off_shows_what_it_would_do_and_runs_once(tmp_path):
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", auto=False, options=dict(continuous=False, min_particles=100))
    L.tick(p)
    assert not _jobs(p, "Class2D")
    row = {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]
    assert "start a round on 120" in row["pending"]
    L.set_stage(p, "class2d", once=True)
    L.tick(p)
    assert len(_jobs(p, "Class2D")) == 1 and not L.load(p)["stages"]["class2d"].get("once")


def test_restart_recovers_without_duplicates(tmp_path):
    """A dashboard restart: the module's memory is gone, live.json stays. A job left running by a process that
    died is failed by reap_stale and the chain queues it again; a round already made is not made twice."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100))
    L.tick(p)
    n2 = len(_jobs(p, "Class2D"))
    L._sizes.clear()
    L._folder.clear()                                       # (a new process)
    rng = np.random.default_rng(9)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    p.set_status(p.job(mc.id), "running", pid=2 ** 22 + 12345)       # its process is gone
    p.reap_stale()
    assert p.job(mc.id).status == "failed"
    L.tick(p)
    assert p.job(mc.id).status == "queued" and len(_jobs(p, "Class2D")) == n2


def test_import_job_leaves_a_movie_being_written_out(tmp_path):
    """An Import job made while the microscope writes a movie took it in half written (a live session's first
    Import job): now a file that grows is left out, named in the warnings, and the live session takes it later."""
    from celeris.moviejobs import ImportSettings, import_job
    folder = tmp_path / "movies"
    folder.mkdir()
    (folder / "m0.tif").write_bytes(b"x" * 4096)
    stop = threading.Event()

    def writer():
        with open(folder / "m1.tif", "wb") as f:
            while not stop.is_set():
                f.write(b"y" * 1024)
                f.flush()
                time.sleep(0.05)
    th = threading.Thread(target=writer)
    th.start()
    try:
        time.sleep(0.2)
        p = Project(str(tmp_path / "prj"))
        j = import_job(p, ImportSettings(movies=str(folder)))
    finally:
        stop.set()
        th.join()
    assert [os.path.basename(x) for x in p.movies(j)["path"]] == ["m0.tif"]
    assert any("still being written" in w for w in p.summary_of(j)["warnings"])


def test_dashboard_restart_reopens_a_live_project(tmp_path):
    """A dashboard restarted (no --project) during a live session ticked nothing until someone opened the page: the
    last project, if its live session runs, is opened at the start."""
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    web = str(tmp_path / "web")
    os.makedirs(web)
    c = TestClient(create(web, project_dir=p.root))
    assert c.get("/api/project/session").status_code == 200
    c2 = TestClient(create(web))                            # restarted, no project given
    st = c2.get("/api/project/session")
    assert st.status_code == 200 and st.json()["running"]
    for k in L.STAGES:
        L.set_stage(p, k, state="stopped")
    c3 = TestClient(create(web))                            # nothing running: not opened by itself
    assert c3.get("/api/project/session").status_code != 200


def test_low_disk_and_no_particles(tmp_path, monkeypatch):
    """The page warns when the project's disk is nearly full; 2D with no particles yet waits (min_particles 0)."""
    import collections
    p, imp, mc, pk, ex, folder = _session(tmp_path, per_movie=0)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=0))
    assert not [t for t in L.tick(p) if t.startswith("2D")] and not _jobs(p, "Class2D")
    du = collections.namedtuple("du", "total used free")
    monkeypatch.setattr(shutil, "disk_usage", lambda path: du(1e12, 1e12 - 5e9, 5e9))
    st = L.status(p)
    assert st["low_disk"] and st["disk_free_gb"] == 5.0


def test_paused_motion_does_not_requeue_the_rest(tmp_path):
    """With Motion & CTF paused and movies waiting, Pick and Extract (which had every micrograph there was) were
    queued again at every tick: a process started every 10 s with nothing to do. Now they are live jobs, started once
    to wait for new micrographs; the paused stage's job is not started until ▶."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(11)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    L.set_stage(p, "motion", state="paused")
    n = len(p.jobs())
    for _ in range(2):                         # live jobs: Pick and Extract started once, to wait for new data
        L.tick(p)
        assert [p.job(j.id).status for j in (mc, pk, ex)] == ["finished", "queued", "queued"]
    assert len(p.jobs()) == n                  # (the same jobs, not again at every tick)
    L.set_stage(p, "motion", state="running")
    did = L.tick(p)
    assert [p.job(j.id).status for j in (mc, pk, ex)] == ["queued"] * 3, did
    assert [t for t in did if t.startswith("Motion & CTF: queued for 1 new")], did


def test_a_round_is_selected_before_the_next_replaces_it(tmp_path):
    """The tick made the next 2D round (the stage's job) before the select rule looked at the round that had just
    finished: that round was never selected (the extraction grew fast, or the collection ended)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100, grow=1.2))
    L.set_stage(p, "select", state="running", options=dict(max_res_a=12.0))
    L.tick(p)
    c2 = p.job(L.load(p)["stages"]["class2d"]["job"])
    _finished_round(p, c2, res=(8.0, 20.0))
    rng = np.random.default_rng(13)
    _new_movie(p, imp, mc, pk, ex, folder, "m5.tif", rng)            # 160 >= 1.2 x 120: a new round too
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "finished", {})
    did = L.tick(p)
    assert [t for t in did if t.startswith(f"Select classes: 1 of 2 classes of {c2.name}")], did
    assert [t for t in did if t.startswith("2D classes:")], did


def test_movie_cut_short_is_skipped(tmp_path):
    """A TIFF movie cut short (a copy interrupted, a file read while still written) reads as a movie with fewer
    frames: it became a micrograph of 7 of 24 frames, silently. Now a movie with < 80 % of the frames the job has
    seen is skipped like an unreadable one (MotionCtf `unreadable`)."""
    tifffile = pytest.importorskip("tifffile")
    from celeris import pipeline as pl
    rng = np.random.default_rng(12)
    raw = tmp_path / "raw"
    raw.mkdir()
    for name, nf in (("m0.tif", 10), ("m1.tif", 10), ("m2_cut.tif", 4)):
        tifffile.imwrite(str(raw / name), rng.poisson(2.0, (nf, 1024, 1024)).astype(np.uint8))
    p = Project(str(tmp_path / "prj"))
    imp = p.import_movies(sorted(str(f) for f in raw.iterdir()))
    mc = pl.motion_job(p, imp, pl.MotionSettings(apix=1.0, dose_total=40, patches=0, figures="none"))
    pl.run(p, [mc])
    assert sorted(p.micrographs(mc)["stem"]) == ["m0", "m1"]
    assert p.job(mc.id).params["unreadable"] == {"m2_cut": 1}


def test_refine_search_new_rows(tmp_path):
    """Refine3D search_new (_with_unposed): the particles without any pose in the poses job join, in the particles
    job's order, with their own rows (zero pose and shift, halves alternating); those with poses keep theirs; the
    ones the poses job has but _posed_particles left out (duplicates) stay out; a newcomer picked within the duplicate
    distance of a posed particle (or of a better newcomer) stays out too."""
    from celeris.jobs import _centres, _pick_scores, _with_unposed, duplicate_distance, particle_source, unique_points
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    u = p.table(ex, "particles").read(["uid"])["uid"].astype(np.int64)        # 120 particles
    qj = p.new_job("Refine3D", dict(sym="C1"), [ex], "poses")
    mv = p.table(ex, "particles").read(["uid"])["movie"]
    p.table(qj, "particles").write(dict(uid=u[:60]), mv[:60])                 # poses for the first 60
    src = particle_source(p, ex)
    posed = np.arange(5, 60)                                                  # 0-4: duplicates left out
    src.subset(posed)
    poses = dict(uid=u[posed], rot=np.full(55, 10.0, np.float32), tilt=np.full(55, 20.0, np.float32),
                 psi=np.full(55, 30.0, np.float32))
    t_start, half = np.ones((55, 2), np.float32), np.ones(55, np.int64)
    full, P, t, h, img, new = _with_unposed(p, qj, ex, qj, src, poses, t_start, half, log=lambda *a: None)
    # the newcomers kept by the duplicate rule (posed ones first)
    cand = u[5:]
    mvc = np.asarray(p.table(ex, "particles").read(["uid"])["movie"])[5:]
    old_ = np.isin(cand, u[posed])
    pri = np.where(old_, np.inf, np.nan_to_num(_pick_scores(p, ex, cand), nan=-1e30))
    k = unique_points(_centres(p, ex, cand), mvc, pri, duplicate_distance(p, ex), tie=cand)
    n_new = int((k & ~old_).sum())
    assert 50 <= n_new <= 60 and full.N == 55 + n_new and new.sum() == n_new and (~new).sum() == 55
    assert list(img) == list(range(full.N))
    got = full.parts["celUid"].to_numpy(np.int64)
    assert set(got) == set(cand[old_ | k]) and np.array_equal(P["uid"], got)    # rows follow the source
    assert (P["rot"][~new] == 10).all() and (P["rot"][new] == 0).all() and (t[new] == 0).all() and (t[~new] == 1).all()
    assert set(h[new]) == {0, 1} and (h[~new] == 1).all()


def test_a_lane_removed_makes_no_job_at_every_tick(tmp_path, monkeypatch):
    """The round's input is made first; the round on a lane no longer configured then refused: a new Select job (with
    reextract_box_a, a whole new extraction) at every tick, for ever, and no round."""
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(lane=dict(name="gone")), [ex], "c2")
    p.set_status(c2, "finished", dict(particles=50))
    L.set_stage(p, "class2d", job=c2.id, state="running", options=dict(continuous=False, min_particles=100, grow=1.5))
    L.tick(p)
    L.tick(p)
    assert not _jobs(p, "Select") and _jobs(p, "Class2D") == [c2.id]
    assert "gone" in {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]["error"]


def test_session_numbers_are_on_a_job_before_it_can_start(tmp_path, monkeypatch):
    """Written after the job was queued, they could overwrite what the queue's start() had just recorded (its process,
    its GPUs: the job then read as running inside the dashboard, and was reaped as dead after a restart of it)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "class2d", state="running", options=dict(continuous=False, min_particles=100, grow=1.5))
    seen = []
    real = Project.set_status

    def spy(self, job, status, *a, **k):
        real(self, job, status, *a, **k)
        if status == "queued" and job.type == "Class2D":
            seen.append(self.job(job.id).params.get("live_extracted"))
    monkeypatch.setattr(Project, "set_status", spy)
    L.tick(p)
    assert seen == [120]


def _running_here(p, j):
    """A job marked running in a process that is alive (this one): as one started by hand from its own form."""
    import socket
    p.set_status(p.job(j.id), "running")
    p.update_params(p.job(j.id), run_pid=os.getpid(), run_host=socket.gethostname(), run_started=time.time())


def _one_more_micrograph(p, imp, mc, folder, rng):
    """A new movie, and the running MotionCtf's micrograph of it (no picks, no particles yet)."""
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    m = int(p.movies()["id"].max())
    path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, m, path, 1.0, (64, 64))


def test_a_running_motionctf_adopted_and_pick_started_beside_it(tmp_path):
    """MotionCtf started as an ordinary job and still running (5,601 movies, 246 done), Pick queued after it: the
    Pick waited for the whole MotionCtf. Now the running job is taken as the stage's job as it is, the Pick stage's job
    is set to follow, and the queue starts it beside the MotionCtf on the micrographs made so far; the card says so."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    _one_more_micrograph(p, imp, mc, folder, np.random.default_rng(21))
    _running_here(p, mc)
    pk2 = scheduler.queue_job(p, "Pick", dict(micrographs=mc.id), dict(diameter_a=150.0, figures="none"))
    assert scheduler.next_job(p) is None                         # queued "after 002": waits for it to finish
    d = L.set_stage(p, "motion", job=mc.id)                      # adopted as it runs: not restarted
    assert p.job(mc.id).status == "running" and "(running)" in d["events"][0]["text"]
    d = L.set_stage(p, "pick", job=pk2.id)
    assert p.job(pk2.id).params["follow"] is True and f"starts beside {mc.name}" in d["events"][0]["text"]
    assert scheduler.next_job(p).id == pk2.id                    # it starts now, beside it
    row = {s["stage"]: s for s in L.status(p)["stages"]}["pick"]
    assert f"starts beside {mc.name}" in (row["why"] or "") and row["follow"]
    L.tick(p)
    assert p.job(mc.id).status == "running" and p.job(pk2.id).status == "queued"   # nothing restarted
    _running_here(p, pk2)                                        # the queue started it: its card
    p.write_summary(p.job(pk2.id), dict(follows=mc.name, follows_done=4, follows_total=4, follows_status="running"))
    row = {s["stage"]: s for s in L.status(p)["stages"]}["pick"]
    assert row["beside"] == dict(job=mc.name, done=4, total=4, type="MotionCtf")


def test_a_finished_stage_job_follows_its_running_input_from_the_tick(tmp_path):
    """A Pick stage job queued again by the tick while the MotionCtf runs in a process of its own starts beside it."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    _one_more_micrograph(p, imp, mc, folder, np.random.default_rng(22))
    _running_here(p, mc)
    assert p.job(pk.id).params["follow"]                         # set when chosen for the stage
    p.update_params(p.job(pk.id), follow=False)                  # (a stage job chosen before this existed)
    did = L.tick(p)
    assert p.job(pk.id).status == "queued" and p.job(pk.id).params["follow"] and p.job(pk.id).params["live"], did
    assert scheduler.next_job(p).id == pk.id


def test_a_failed_stage_job_resumes_with_its_tail_checked(tmp_path):
    """A failed movie job is resumed by the tick (scheduler.resume_job: its last micrographs checked, made again when
    cut short); its card has a Resume button meanwhile."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(23)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)
    p.set_status(p.job(mc.id), "failed", dict(error="RuntimeError: CUDA error"))
    L.set_stage(p, "motion", auto=False)
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert row["resumable"] and "CUDA error" in row["error"]
    last = p.micrographs(mc).sort_values("created")["path"].iloc[-1]
    with open(p.abs(last), "r+b") as f:                          # cut short when it crashed
        f.truncate(100)
    L.set_stage(p, "motion", auto=True)
    L.tick(p)
    r = p.summary_of(p.job(mc.id))["resumed"]
    assert p.job(mc.id).status == "queued" and r["kept"] == 2 and len(r["redone"]) == 1
    assert not {s["stage"]: s for s in L.status(p)["stages"]}["motion"]["resumable"]


def test_running_stages_for_the_header_button(tmp_path):
    """The header's Live button glows while a stage runs: running_stages reads live.json only (no file: none)."""
    prj = Project(str(tmp_path / "p"))
    assert L.running_stages(prj) == []
    d = L.load(prj)
    L.save(prj, d)
    assert L.running_stages(prj) == []                      # every stage stopped
    d["stages"]["motion"]["state"] = "running"
    d["stages"]["pick"]["state"] = "paused"
    L.save(prj, d)
    assert L.running_stages(prj) == ["motion"]


LIVE_ROUND = dict(live_cap=5000, live_regions=[[0.0, 1.0]], live_invert=True, live_yield_mem=True)


def test_a_job_writing_from_an_older_read_keeps_the_session_s_per_round_settings(tmp_path):
    """update_params kept only SESSION_KEYS as the catalog had them, and
    continuous 2D's per-round subset cap and gate regions (live_cap, live_regions, live_invert) and live_yield_mem were
    not among them: a running Class2D writing its parameters from a read made before the session changed them put the
    old values back, and its next rounds ran on the old cap / regions. The same holds for a planned input change
    (scheduler._repoint_apply) of a queued job."""
    prj = Project(str(tmp_path / "p"))
    j = prj.new_job("Class2D", dict(K=10, live=True), [], "c2")
    prj.set_status(prj.job(j.id), "running", {})
    old = prj.job(j.id)                                           # (the job's read)
    prj.set_params(prj.job(j.id), **LIVE_ROUND)                   # (the session, meanwhile)
    prj.update_params(old, live_round=3)                          # (the job writes its parameters)
    got = prj.job(j.id).params
    assert {k: got.get(k) for k in LIVE_ROUND} == LIVE_ROUND and got["live_round"] == 3
    q = prj.new_job("Class2D", dict(K=10, live=True), [], "q")
    prj.set_status(prj.job(q.id), "queued", {})
    q = prj.job(q.id)
    plan = [(q.id, list(q.inputs), dict(q.params))]
    prj.set_params(prj.job(q.id), **LIVE_ROUND)
    scheduler._repoint_apply(prj, plan)
    got = prj.job(q.id).params
    assert {k: got.get(k) for k in LIVE_ROUND} == LIVE_ROUND


def _gated(prj, status):
    """A Pick job with a micrograph gate (curate 7) and a per-round key of the session, at status."""
    j = prj.new_job("Pick", dict(diameter_a=150.0, curate=7, live_cap=100), [], "pk")
    prj.set_status(prj.job(j.id), status, {})
    return prj.job(j.id)


def test_a_restart_with_new_inputs_drops_the_old_micrograph_gate(tmp_path):
    """Keeping every SESSION_KEY in _made_into put an edit's curate=0
    (a Curate input replaced by an unfiltered MotionCtf) back to the old gate's id. curate is the edit's."""
    prj = Project(str(tmp_path / "p"))
    j = _gated(prj, "failed")
    prj._made_into(j.id, "Pick", dict(j.params, curate=0), [], "pk")
    assert prj.job(j.id).params["curate"] == 0


def test_an_input_change_repoints_the_downstream_gate(tmp_path):
    """Scenario 2: an input change replacing a queued Curate job repoints a queued Pick's curate to the replacement;
    _repoint_apply writes the plan's curate, not the catalog's old one."""
    prj = Project(str(tmp_path / "p"))
    j = _gated(prj, "queued")
    scheduler._repoint_apply(prj, [(j.id, list(j.inputs), dict(j.params, curate=9))])
    assert prj.job(j.id).params["curate"] == 9


def test_an_undone_settings_change_puts_the_gate_back(tmp_path):
    """Scenario 3: a Change settings that cleared curate and then failed (its job.json write) is undone by _put_row,
    which puts the saved curate back - not the edit's curate=0."""
    prj = Project(str(tmp_path / "p"))
    j = _gated(prj, "failed")
    snap = (j.name, j.label, dict(j.params), list(j.inputs), j.status)
    prj.set_params(prj.job(j.id), curate=0)                      # (the edit's write)
    prj._put_row(j.id, *snap)
    assert prj.job(j.id).params["curate"] == 7


def test_the_edit_paths_keep_the_session_s_per_round_settings(tmp_path):
    """A Restart in place (_made_into) and its undo (_put_row) write whole parameters from a read
    made before the Live session changed a per-round key: the session's value stays. The undo puts back what it saved
    otherwise - a per-round key the session did not change comes back as saved."""
    prj = Project(str(tmp_path / "p"))
    j = _gated(prj, "failed")
    snap = (j.name, j.label, dict(j.params, live_invert=False), list(j.inputs), j.status)
    prj.set_params(prj.job(j.id), live_cap=5000)                 # (the session, after the edit's read)
    prj._made_into(j.id, "Pick", dict(j.params, curate=0), [], "pk")
    assert prj.job(j.id).params["live_cap"] == 5000
    prj.set_status(prj.job(j.id), "failed", {})
    prj.set_params(prj.job(j.id), live_cap=6000, live_invert=False)   # (the session again, before the undo)
    prj._put_row(j.id, *snap)
    got = prj.job(j.id).params
    assert got["curate"] == 7 and got["live_cap"] == 6000 and got["live_invert"] is False


def test_play_of_a_stage_whose_job_never_ran(tmp_path):
    """■ on a stage whose job was still queued (it never ran: no run_finished), then ▶: the stage runs again, also
    when a parameter of the job is written after the ▶ (live_end taken back, a GPU pin, the gate). The end of such a
    job was read from the catalog row's `updated`, which that write moved past the ▶: "stopped on its page - the
    stage is paused", and the ▶ was lost."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(5)
    (folder / "m9.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "m9.tif")], job=imp, live=True)     # one movie to do: the stage has work
    assert p.job(ex.id).params.get("run_finished") is None            # never ran
    p.set_status(p.job(ex.id), "queued", {})
    p.set_params(p.job(ex.id), live_end=True)                         # (the collection counted as over meanwhile)
    L.set_stage(p, "extract", state="stopped")                        # ■: cancelled, never started
    assert p.job(ex.id).status == "cancelled" and p.job(ex.id).params.get("ended_at")
    time.sleep(0.05)
    L.set_stage(p, "extract", state="running")                        # ▶
    time.sleep(0.05)
    did = L.tick(p)
    s = L.load(p)["stages"]["extract"]
    assert s["state"] == "running", (s["state"], did)
    assert p.job(ex.id).status == "queued", did
    # the wall clock stepped back between the ■ and the ▶ (the stop's time reads later than the ▶): as for a job that
    # ran (run_finished), the ▶ is not read as older than the stop
    L.set_stage(p, "extract", state="stopped")
    p.set_params(p.job(ex.id), ended_at=time.time() + 1.5)
    L.set_stage(p, "extract", state="running")
    did = L.tick(p)
    assert L.load(p)["stages"]["extract"]["state"] == "running", did
    p.set_status(p.job(ex.id), "running")                             # a new run: the old end's time is gone
    assert "ended_at" not in p.job(ex.id).params


def test_a_file_filled_after_its_size_was_set_is_not_taken_in(tmp_path):
    """A copy that sets the file's full size first and fills it afterwards (a share's copy, --preallocate, --inplace):
    its size holds still while its content and modification time change. By the size alone it was taken in after
    stable_s, half written."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._sizes.clear()
    f = folder / "pre.tif"
    f.write_bytes(b"\0" * 4096)                       # full size, nothing in it yet
    assert L._new_movies(p, imp, 0.2) == []
    for i in range(3):                                # still being written: bytes land, the size is the same
        time.sleep(0.15)
        with open(f, "r+b") as fh:
            fh.seek(i * 1024)
            fh.write(os.urandom(1024))
        os.utime(f, ns=(time.time_ns(), time.time_ns()))
        assert L._new_movies(p, imp, 0.2) == []       # (written since the last look: the wait starts again)
    time.sleep(0.25)
    assert [os.path.basename(x) for x in L._new_movies(p, imp, 0.2)] == ["pre.tif"]      # left alone for stable_s


def test_a_file_that_cannot_be_read_does_not_block_the_import(tmp_path):
    """A file in the watched folder that cannot be opened (another account's, held by its writer): left out, named on
    the card and looked at again - the movies beside it are taken in. Passed on, it failed the import of every movie
    of the tick (PermissionError), each tick, while the folder looked quiet and the collection counted as over."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(stable_s=0.0))
    L._sizes.clear()
    rng = np.random.default_rng(3)
    (folder / "bad.tif").write_bytes(rng.bytes(2048))
    os.chmod(folder / "bad.tif", 0)
    if os.access(folder / "bad.tif", os.R_OK):
        pytest.skip("this account reads any file (root)")
    (folder / "good.tif").write_bytes(rng.bytes(2048))
    try:
        for _ in range(3):
            L.tick(p, log=lambda *a: None)
            time.sleep(0.05)
        assert "good" in set(p.movies()["stem"]) and "bad" not in set(p.movies()["stem"])
        assert not L.load(p)["stages"]["import"].get("error")
        assert L.status(p)["movies"]["unreadable"] == ["bad.tif"]
    finally:
        os.chmod(folder / "bad.tif", 0o644)
    for _ in range(2):                                 # readable now: taken in
        L.tick(p, log=lambda *a: None)
        time.sleep(0.05)
    assert "bad" in set(p.movies()["stem"]) and not L.status(p)["movies"]["unreadable"]


def test_stop_while_the_queue_starts_the_stages_job(tmp_path, monkeypatch):
    """■ on a stage whose job the queue starts between the stop's read of it (queued) and its cancel: the cancel is
    refused ("is running") - the job is stopped as the running job it is now. The refusal was swallowed, the job ran
    on and the next tick adopted it: the stage ran again though the user had stopped it."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(ex.id), "queued", {})
    real, stopped = scheduler.cancel, []

    def cancel(project, job):                     # the queue's thread starts it first
        project.set_status(project.job(job.id), "running", {})
        project.update_params(project.job(job.id), run_started=time.time(), run_pid=1, run_host="elsewhere")
        return real(project, job)

    def stop(project, job):
        stopped.append(project.job(job.id).id)
        project.set_status(project.job(job.id), "cancelled", {"error": "stopped by the user"})
    monkeypatch.setattr(scheduler, "cancel", cancel)
    monkeypatch.setattr(scheduler, "stop", stop)
    L.set_stage(p, "extract", state="stopped")
    assert stopped == [ex.id] and L.load(p)["stages"]["extract"]["state"] == "stopped"
    monkeypatch.setattr(scheduler, "cancel", real)
    L.tick(p)
    assert p.job(ex.id).status == "cancelled" and L.load(p)["stages"]["extract"]["state"] == "stopped"


def test_a_stop_that_fails_is_said_on_the_card(tmp_path, monkeypatch):
    """■ on a stage whose job cannot be stopped (a cluster's cancel command unreachable): the card and the events say
    so. The refusal was swallowed: the card showed stopped ("ends within a few seconds") while the job ran on."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.set_status(p.job(ex.id), "running", {})
    p.update_params(p.job(ex.id), run_started=time.time(), run_pid=1, run_host="elsewhere")

    def stop(project, job):
        raise ValueError("the cluster did not answer (scancel: connection timed out)")
    monkeypatch.setattr(scheduler, "stop", stop)
    L.set_stage(p, "extract", state="stopped")
    row = next(r for r in L.status(p)["stages"] if r["stage"] == "extract")
    assert "could not be stopped" in row["why"] and "did not answer" in row["stall"]
    assert any("could not be stopped" in str(e) for e in L.load(p)["events"])
    monkeypatch.undo()
    p.set_status(p.job(ex.id), "cancelled", {"error": "stopped by the user"})
    L.set_stage(p, "extract", state="stopped")                     # ■ again, it stops: the note goes
    assert not L.load(p)["stages"]["extract"].get("stop_failed")
    # a cancel refused because the queue started the job, the stop of the running job then taken: no such note
    p.set_status(p.job(ex.id), "queued", {})
    L.set_stage(p, "extract", state="running")

    def cancel(project, job):
        project.set_status(project.job(job.id), "running", {})
        raise ValueError("it has started")
    monkeypatch.setattr(scheduler, "cancel", cancel)
    monkeypatch.setattr(scheduler, "stop", lambda project, job, **k: None)
    L.set_stage(p, "extract", state="stopped")
    assert p.job(ex.id).status == "running" and not L.load(p)["stages"]["extract"].get("stop_failed")


def test_micrographs_cut_before_they_were_picked_are_extracted_again(tmp_path):
    """A session hit by the shared-process fault (a picker stopped out of the movie process: every later micrograph was
    cut before it was picked - an empty chunk, done for ever): the next tick finds those micrographs (0 particles, the
    picker kept picks later) and the Extract takes them again. Once per micrograph; a micrograph with particles and
    one whose picker kept nothing are left alone."""
    from celeris import pipeline as pl, pipeline_movie as pm
    from celeris.pipeline_jobs import ensure_box
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(5)

    def mic(name):
        (folder / name).write_bytes(rng.bytes(2048))
        p.import_movies([str(folder / name)], job=imp, live=True)
        m = int(p.movies()["id"].max())
        path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
        p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
        p.add_micrograph(mc, m, path, 1.0, (64, 64))
        return m
    xy = rng.uniform(10, 50, (5, 2))
    m1 = mic("a.tif")                                # (picked: the Pick table has the real columns)
    p.add_picks(pk, m1, dict(xy_a=xy, score=rng.uniform(0, 1, 5), local_std=np.ones(5)), np.ones(5, bool), 0.1)
    e = ensure_box(p, p.job(ex.id))
    m2, m3 = mic("b.tif"), mic("c.tif")              # made, not picked: cut at once (the fault)
    for m in (m2, m3):                               # (as the code of then wrote them: an empty chunk each)
        p.add_particles(p.job(e.id), m, np.zeros((0, 2)), np.zeros((0, e.params["box"], e.params["box"]), np.float32),
                        e.params["out_apix"], dtype=e.params["dtype"], uid=np.zeros(0, np.int64),
                        pick_xy_a=np.zeros((0, 2)), columns=dict(score=np.zeros(0)))
        assert p.done(p.job(ex.id), m)
    time.sleep(0.02)
    p.add_picks(pk, m2, dict(xy_a=xy, score=rng.uniform(0, 1, 5), local_std=np.ones(5)), np.ones(5, bool), 0.1)
    p.add_picks(pk, m3, dict(xy_a=xy, score=rng.uniform(0, 1, 5), local_std=np.ones(5)), np.zeros(5, bool), 0.1)
    before = L._so_far(p, p.job(ex.id))[1]
    did = L.tick(p)
    assert any("cut before it was picked" in x for x in did), did
    todo = pl.pending(p, p.job(ex.id))["ids"]
    assert m2 in todo and m3 not in todo             # (m3: its picker kept nothing - empty is right)
    assert L._so_far(p, p.job(ex.id))[1] == before   # no particle dropped
    assert p.done(p.job(ex.id), m2)                  # nothing deleted: the empty chunk stays until it is replaced
    pm.process_movie_extract(p, p.job(e.id), m2)     # the Extract takes it again: its own write replaces the chunk
    assert m2 not in pl.pending(p, p.job(ex.id))["ids"]
    got = L._so_far(p, p.job(ex.id))[1]
    assert got > before
    L.tick(p)                                        # (a repair after the replacement drops nothing of it)
    assert L._so_far(p, p.job(ex.id))[1] == got
    assert len(p.table(p.job(ex.id), "particles").read(movies=[m2])["uid"]) == got - before
    with p._db() as c:                               # (as if empty again and older than its picks: left so)
        c.execute("UPDATE chunks SET n=0, created=0 WHERE job_id=? AND movie_id=?", (ex.id, m2))
    did = L.tick(p)
    assert not any("cut before" in x for x in did) and m2 not in pl.pending(p, p.job(ex.id))["ids"]



def test_an_extract_takes_only_micrographs_its_picks_job_has_picked(tmp_path):
    """One rule for every path (pipeline._takes: a batch run, a cluster part, a live pass): an Extract run without its
    picks job takes only the micrographs that job has picked. A batch Extract beside a Motion ahead of the Pick took
    every micrograph made: an empty chunk for the unpicked ones, done for ever."""
    from celeris import pipeline as pl
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(6)
    (folder / "new.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "new.tif")], job=imp, live=True)
    m = int(p.movies()["id"].max())
    path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, m, path, 1.0, (64, 64))                  # made, not picked
    ids = [int(i) for i in p.movies()["id"]]
    tk = pl._takes(p, [p.job(ex.id)], ids, log=None, write=False)
    assert m not in tk["ids"] and tk["out"]["not_picked"] == [m] and len(tk["ids"]) == len(ids) - 1
    tk = pl._takes(p, [p.job(pk.id), p.job(ex.id)], ids, log=None, write=False)     # with its picker: picked first
    assert m in tk["ids"] and "not_picked" not in tk["out"]
    # and the write itself holds the rule: called for the unpicked micrograph, it cuts and writes nothing
    assert pl.process_movie_extract(p, p.job(ex.id), m) == dict(particles=0, not_picked=True)
    assert not p.done(p.job(ex.id), m)


def test_an_extract_reading_no_picks_looks_again_whether_the_micrograph_is_picked(tmp_path, monkeypatch):
    """The write's rule looked once (project.done), then read the picks: a picks job rebuilt by another process between
    the two (its row gone) gave no picks, and an empty chunk was written - done for ever. Picks read as none: looked
    at again."""
    from celeris import pipeline as pl
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rng = np.random.default_rng(7)
    (folder / "new2.tif").write_bytes(rng.bytes(2048))
    p.import_movies([str(folder / "new2.tif")], job=imp, live=True)
    m = int(p.movies()["id"].max())
    path = mc.per_movie("Micrographs", p.movie(m), ".mrc")
    p.write_mrc(path, np.zeros((64, 64), np.float32), 1.0)
    p.add_micrograph(mc, m, path, 1.0, (64, 64))                  # made; its picks row goes before the read
    real, first = p.done, []

    def done(job, mid):
        if job.id == pk.id and mid == m and not first:
            first.append(1)
            return True                                            # (the look: picked)
        return real(job, mid)
    monkeypatch.setattr(p, "done", done)
    assert pl.process_movie_extract(p, p.job(ex.id), m) == dict(particles=0, not_picked=True)
    assert not real(p.job(ex.id), m)


def test_a_file_whose_size_and_time_are_cached_is_judged_by_its_content(tmp_path):
    """A network file system answering a file still being filled with the size and modification time it cached: both
    hold still while the content changes. The file's ends are read again when it would be taken in: changed, the wait
    starts again. And a file read once that has become unreadable since (the same size and time) is left out - its
    kept key passed it on to the import, whose read failed every movie of the tick."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._sizes.clear()
    f = folder / "nfs.tif"
    f.write_bytes(b"\0" * 4096)
    st = os.stat(f)
    same = (st.st_atime_ns, st.st_mtime_ns)
    assert L._new_movies(p, imp, 0.0) == []           # first look
    with open(f, "r+b") as fh:                        # written since - size and time as cached
        fh.write(os.urandom(1024))
    os.utime(f, ns=same)
    assert L._new_movies(p, imp, 0.0) == []           # (its content changed: not taken, the wait starts again)
    assert [os.path.basename(x) for x in L._new_movies(p, imp, 0.0)] == ["nfs.tif"]      # held still: taken
    assert L.content_key(str(f)) is not None          # (its key is kept)
    os.chmod(f, 0)
    if os.access(f, os.R_OK):
        os.chmod(f, 0o644)
        pytest.skip("this account reads any file (root)")
    try:
        assert L._new_movies(p, imp, 0.0) == []       # unreadable now, size and time the same: left out
        assert L._folder[p.root]["unreadable"] == ["nfs.tif"]
    finally:
        os.chmod(f, 0o644)


def test_a_stopped_import_does_not_hold_the_end_of_the_collection(tmp_path):
    """The Import stage stopped while the folder's last look held a movie still being written: no later tick looks at
    the folder, the stale "growing" list said a movie was arriving for ever, and the collection never counted as over
    (the workers below never got their end). A folder that is not looked at holds nothing back."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(stable_s=3600.0, end_after_s=60.0))
    with p._db() as c:                                     # (the last movie came long ago)
        c.execute("UPDATE movies SET added=added-1000")
    L._sizes.clear()
    (folder / "late.tif").write_bytes(b"\0" * 2048)
    L.tick(p, log=lambda *a: None)
    assert L._folder[p.root]["growing"] == ["late.tif"]
    t = L._Tick(p, log=lambda *a: None)
    assert not L._collection_over(t)                       # (looked at: a movie is arriving)
    L.set_stage(p, "import", state="stopped")
    L.tick(p, log=lambda *a: None)
    t = L._Tick(p, log=lambda *a: None)
    assert L._collection_over(t)


def test_movies_of_another_import_are_said_and_a_deleted_imports_are_taken_over(tmp_path):
    """A movie of the watched folder that another Import job of the project holds was passed over without a word: the
    Live import never took it, and nothing said why its micrograph did not come. It is counted and said on the card;
    once that job is deleted (or gone), the stage's Import takes the movie over, as importing a folder again does."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(stable_s=0.0))
    for name in ("x1.tif", "x2.tif"):
        (folder / name).write_bytes(np.random.default_rng(len(name)).bytes(2048) + name.encode())
    other = p.import_movies([str(folder / "x1.tif")], label="by hand")
    assert other.id != imp.id and p.movie_count(other) == 1
    L._sizes.clear()
    L.tick(p, log=lambda *a: None)
    did = L.tick(p, log=lambda *a: None)                   # (the second look: x2 has held still)
    assert {os.path.basename(x) for x in p.movies(imp)["path"]} == {"m0.tif", "m1.tif", "m2.tif", "x2.tif"}, did
    row = {s["stage"]: s for s in L.status(p)["stages"]}["import"]
    assert "1 movie in the folder belongs to" in row["warn"] and p.job(other.id).name in row["warn"]
    assert L.status(p)["movies"]["elsewhere"] == {p.job(other.id).name: 1}
    assert sum("belongs to" in e["text"] for e in L.load(p)["events"]) == 1
    L.tick(p, log=lambda *a: None)
    assert sum("belongs to" in e["text"] for e in L.load(p)["events"]) == 1      # (said once)
    p.delete_job(other.id, force=True)
    L.tick(p, log=lambda *a: None)
    L.tick(p, log=lambda *a: None)
    assert "x1.tif" in {os.path.basename(x) for x in p.movies(imp)["path"]}
    assert p.movie_count() == 5                            # (the same row: no second copy)
    assert not {s["stage"]: s for s in L.status(p)["stages"]}["import"].get("warn")


def _tree(root, rng):
    """A watched tree with what movie_paths has rules for: sub-folders, hidden names, gain references, side files,
    a link to a folder (os.walk does not go into it, glob's ** does)."""
    for d in ("", "sq1", "sq2", "sq2/deep", ".hidden"):
        os.makedirs(root / d, exist_ok=True)
    for n in ("a.mrc", "b.tif", "notes.txt", "gain.mrc", ".h.mrc", "sq1/c.mrc", "sq1/c.mrc.xml", "sq2/d.MRC",
              "sq2/deep/e.mrc", ".hidden/f.mrc", "sq2/x.eer"):
        (root / n).write_bytes(rng.bytes(16))
    os.makedirs(root.parent / "outside", exist_ok=True)
    (root.parent / "outside" / "g.mrc").write_bytes(b"x")
    os.symlink(root.parent / "outside", root / "link")


def test_the_folder_look_answers_as_movie_paths(tmp_path, monkeypatch):
    """Listing the whole watched tree on every 10 s Live tick takes 3.15 s at 20,000 movies. FolderLook keeps
    each folder's listing and lists again only the folders whose time changed - and answers exactly as movie_paths,
    for a folder and the two pattern forms, through files made, removed and renamed, folders made and removed."""
    from celeris import moviejobs as mj
    rng = np.random.default_rng(1)
    root = tmp_path / "w" / "movies"
    os.makedirs(root)
    _tree(root, rng)
    forms = [str(root), str(root) + "/", str(root / "*.mrc"), str(root / "**" / "*.mrc"), str(root / "**" / "*"),
             str(root / "**" / ".*.mrc"), str(root / "sq*" / "*.mrc")]    # (the last: not a kept form - listed whole)
    looks = {f: mj.FolderLook(f) for f in forms}
    for lk in looks.values():
        lk.RACY_NS = 0                           # (a listing trusted at once: the kept listings are what is checked)
    calls = []
    real = os.scandir
    monkeypatch.setattr(mj.os, "scandir", lambda d: calls.append(d) or real(d))

    def check(step):
        for f, lk in looks.items():
            try:
                want = mj.movie_paths(f)
            except ValueError:
                want = "none"
            try:
                got = lk.paths()
            except ValueError:
                got = "none"
            assert got == want, (step, f)

    def touch(*names):
        for n in names:
            (root / n).write_bytes(b"y")

    check("first")
    calls.clear()
    for f in forms[:6]:
        looks[f].paths()
    assert not calls                             # nothing changed: no folder listed again
    steps = [lambda: touch("new.mrc"), lambda: touch("sq1/n2.mrc", "sq2/deep/n3.mrc"),
             lambda: os.remove(root / "a.mrc"), lambda: os.rename(root / "sq1" / "c.mrc", root / "sq1" / "c2.mrc"),
             lambda: os.makedirs(root / "sq3" / "z"), lambda: touch("sq3/z/q.mrc", "sq3/gain_ref.mrc"),
             lambda: shutil.rmtree(root / "sq2"), lambda: touch(".hidden/g.mrc", "link/h.mrc", ".hidden/.a.mrc",
                                                                 "sq1/.b.mrc"),
             lambda: os.symlink(root.parent / "outside" / "later.mrc", root / "sq1" / "dl.mrc"),    # (dangling)
             lambda: (root.parent / "outside" / "later.mrc").write_bytes(b"z")]    # (its target made elsewhere)
    for i, step in enumerate(steps):
        time.sleep(0.02)                         # (past the kernel's coarse clock tick: each change is a new time)
        step()
        check(i)
    shutil.rmtree(root)                          # gone: movie_paths' "no movies" for each
    check("gone")


def _many(p, imp, folder, n, per=200):
    """n empty movie files in sub-folders of `per`, each already a movie of imp in the catalog."""
    rows = []
    for k in range(n):
        d = folder / f"sq{k // per:04d}"
        if k % per == 0:
            os.makedirs(d, exist_ok=True)
        f = d / f"m_{k:06d}.tif"
        f.touch()
        rows.append((str(f), f"m_{k:06d}", d.name, f"fp{k}", imp.id, time.time()))
    with p._db() as c:
        c.executemany("INSERT INTO movies (path, stem, subdir, fingerprint, import_job, added) VALUES (?,?,?,?,?,?)",
                      rows)


def test_the_import_look_does_not_grow_with_the_movies(tmp_path, monkeypatch):
    """_new_movies with no new movie takes 0.13 s at 1,000 catalog movies, 0.72 s at 5,000 and 3.15 s at 20,000 when
    every tick walks the folders and reads the whole movies table into pandas, a path key per row. With 20,000
    movies a look with nothing new lists no folder and computes no path key, and a new movie or a removed catalog
    row is found as by a full walk."""
    from celeris import moviejobs as mj
    from celeris import pathmap
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    _many(p, imp, folder, 20000)
    assert L._new_movies(p, imp, 0.0) == []      # first look: everything is the project's already
    time.sleep(2.1)                              # (past FolderLook.RACY_NS: the next listings are trusted)
    assert L._new_movies(p, imp, 0.0) == []
    calls, keys = [], []
    real_scan, real_key = os.scandir, pathmap.key
    monkeypatch.setattr(mj.os, "scandir", lambda d: calls.append(d) or real_scan(d))
    monkeypatch.setattr(pathmap, "key", lambda x: keys.append(x) or real_key(x))
    t0 = time.perf_counter()
    assert L._new_movies(p, imp, 0.0) == []
    took = time.perf_counter() - t0
    assert not calls and not keys, (len(calls), len(keys))
    assert took < 0.5, took
    new = folder / "sq0007" / "fresh.tif"
    new.write_bytes(b"\0" * 64)
    assert L._new_movies(p, imp, 0.0) == []      # seen once (its size and time)
    assert calls == [str(folder / "sq0007")], calls   # (only its folder listed again)
    assert [os.path.basename(x) for x in L._new_movies(p, imp, 0.0)] == ["fresh.tif"]
    with p._db() as c:                           # a catalog row removed: read whole again, its file is new again
        c.execute("DELETE FROM movies WHERE stem='m_000005'")
    got = sorted(os.path.basename(x) for x in L._new_movies(p, imp, 0.0))
    assert got == ["fresh.tif"], got             # (m_000005 is seen first: its size and time)
    assert sorted(os.path.basename(x) for x in L._new_movies(p, imp, 0.0)) == ["fresh.tif", "m_000005.tif"]
