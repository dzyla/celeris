# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live sessions under faults (livesession.py), each found by a short fault-injection replay and
reproduced here on the CPU in seconds: a full disk, ...

    pytest -q tests/test_live_faults.py
"""
import shutil
import time
from collections import namedtuple

import pytest

from celeris import livesession as L
from celeris import scheduler

from test_live_control import _session

_Usage = namedtuple("_Usage", "total used free")


def _fail(p, j, err):
    """j ended failed with err, after it was chosen for its stage (a failure the session sees)."""
    p.update_params(p.job(j.id), run_started=time.time() - 5, run_finished=time.time())
    p.set_status(p.job(j.id), "failed", {"error": err})


def _back(p, j, s, stage_only=False):
    """The last out-of-memory kill of j (its stage's record, and its end unless stage_only) s seconds earlier."""
    d = L.load(p)
    for st in d["stages"].values():
        if (st.get("oom") or {}).get("job") == j.id:
            st["oom"]["at"] = float(st["oom"]["at"]) - s
        for k in ("resumed", "assigned"):                    # (the session's start: before it, as everything)
            if st.get(k) and not stage_only:
                st[k] = float(st[k]) - s
        seen = st.get("seen_end")                            # (the end the stage saw at its ▶, moved with it)
        if not stage_only and isinstance(seen, list) and seen[0] == j.id and seen[1] is not None:
            st["seen_end"] = [seen[0], float(seen[1]) - s]
    L.save(p, d)
    if not stage_only:
        p.update_params(p.job(j.id), run_finished=float(p.job(j.id).params.get("run_finished") or time.time()) - s)


def _chain_runs(p, *jobs):
    """The movie chain's jobs run in one process, minutes in (what they need is held: livesession._starting_gb)."""
    for j in jobs:
        p.set_status(p.job(j.id), "running", {})
        p.update_params(p.job(j.id), run_started=time.time() - 600, run_pid=1)


def _free(monkeypatch, gb):
    real = shutil.disk_usage
    monkeypatch.setattr(shutil, "disk_usage", lambda path: _Usage(1e12, 1e12 - gb * 1e9, gb * 1e9)
                        if gb is not None else real(path))


def test_a_full_disk_waits_for_space_and_goes_on(tmp_path, monkeypatch):
    """A live MotionCtf whose micrograph write hit a full disk fails "writing results failed (because of OSError:
    [Errno 28] No space left on device: ...)". Before, that was "not started again (it would fail the same way):
    change what it says" - the stage stopped for good, and freeing space left it stopped until ▶. Now the stage waits
    for space, says so, and goes on by itself once DISK_RESUME_GB are free, the failure not counted; a Refine3D that
    failed on a full disk before its first round is no reason for a new ab initio."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._make_live(p, "motion", p.job(mc.id))
    err = (f"RuntimeError: writing results failed (because of OSError: [Errno 28] No space left on device: "
           f"'{p.root}/data/002/Micrographs/m0.mrc')")
    _fail(p, mc, err)
    _free(monkeypatch, 0.3)
    L.tick(p)
    assert p.job(mc.id).status == "failed"                       # not started again on a full disk
    row = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]
    assert "the disk is full (0.3 GB free" in row["stall"] and "goes on by itself" in row["stall"], row["stall"]
    assert "would fail the same way" not in row["stall"]
    L.tick(p)
    assert p.job(mc.id).status == "failed" and not L.load(p)["stages"]["motion"].get("fails")
    _free(monkeypatch, 50.0)                                    # space freed: no ▶ needed
    did = L.tick(p)
    assert p.job(mc.id).status == "queued", did
    st = L.load(p)["stages"]["motion"]
    assert not st.get("fails") and not st.get("gave_up") and st["state"] == "running"
    assert any("disk space again" in e for e in did), did
    assert L._disk_full("sqlite3.OperationalError: database or disk is full")
    assert L._disk_full("OSError: [Errno 122] Disk quota exceeded")
    assert not L._disk_full("ValueError: 004 holds 0 particles")


def test_a_refinement_failed_on_a_full_disk_is_no_reason_for_a_new_ab_initio(monkeypatch):
    """_start_unusable: a refinement that failed before its first round on a full disk did not fail because of the
    ab initio map (as a killed one did not)."""
    from types import SimpleNamespace as NS
    ab, sel = NS(id=7, name="007"), NS(id=12, name="012")
    monkeypatch.setattr(L.select, "_ab_selection", lambda a: 3)          # (ab initio made from an older selection)
    for err, redo in (("OSError: [Errno 28] No space left on device", False), ("ValueError: the map is empty", True)):
        rf = NS(id=9, name="009", status="failed", params=dict(reference=7))
        p = NS(summary_of=lambda j, e=err: dict(error=e), job=lambda i: NS(id=i, params={}), _db=None)
        st = dict(abinitio={}, refine={})
        t = NS(p=p, st=st, job=lambda k, rf=rf: rf, set=lambda k, **kw: st[k].update(kw), note=lambda s: None)
        assert L._start_unusable(t, ab, sel) is redo, err


def _choice(p, c2, classes, rnd, **params):
    from celeris.jobs import select_classes
    s = select_classes(p, c2, classes, label=f"live_of{c2.id:03d}r{rnd}")
    p.update_params(s, source_round=rnd, live_hand=True, **params)
    return p.job(s.id)


def test_a_smaller_class_choice_of_yours_gets_a_refinement_round(tmp_path):
    """Rule hand: the user takes junk classes out of the choice (a smaller selection). Before, the continuous
    refinement waited for a selection of grow x its last round's particles, so the cleaner choice never reached it -
    not even once the collection was over (the last round needs more particles than the one before) - and the final
    map kept the classes the user had left out. Now a choice of the user's that leaves out CHOICE_DROP of the last
    round's particles gets a round at once; the same choice carried to a later round, or a rule's selection that
    shrinks, does not."""
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)            # 120 particles
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    s1 = _choice(p, c2, [1, 2], 1)                             # round 1: every class
    rf = p.new_job("Refine3D", dict(sym="C1", live=True, live_round=dict(select=s1.id, particles=s1.id, n=120)),
                   [s1], "live")
    p.set_status(rf, "running", {})
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", job=s1.id, state="running", options=dict(rule="hand"))
    L.set_stage(p, "refine", job=rf.id, state="running", options=dict(min_particles=50, min_final=10))
    _round(p, c2, 2)
    carried = _choice(p, c2, [1], 2, carried_from=s1.id)       # s1 carried to round 2 (fewer particles: the vote)
    L.set_stage(p, "select", job=carried.id)
    L.tick(p)
    assert p.job(rf.id).params["live_round"]["select"] == s1.id   # the same choice: no round
    from celeris.jobs import select_classes
    rule = select_classes(p, c2, [2], label=f"live_of{c2.id:03d}r2")   # a rule's (resolution) selection that shrinks
    p.update_params(rule, source_round=2)
    L.set_stage(p, "select", job=rule.id)
    L.tick(p)
    assert p.job(rf.id).params["live_round"]["select"] == s1.id
    mine = _choice(p, c2, [1], 2)                              # your new choice: class 2 taken out (half the particles)
    L.set_stage(p, "select", job=mine.id)
    did = L.tick(p)
    lr = p.job(rf.id).params["live_round"]
    assert lr["select"] == mine.id and lr["n"] == 60, did
    assert any("your new class choice" in e for e in did), did


def test_particles_picked_again_keep_their_half(tmp_path):
    """A micrograph made again (a new gain estimate, a re-gain) is picked again: its particles come back with new
    uids. A continuous refinement gave a newcomer uid_half(uid), so about half of them changed half set - the next round
    aligned each half against a map holding the other half's particles. Now the halves file keeps where each particle
    was (movie, centre) and a newcomer within the duplicate distance of a known particle on the same movie takes its
    half; a particle new altogether still gets uid_half."""
    import numpy as np
    from celeris import jobs as J
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    t = p.table(ex, "particles").read(["uid", "x_a", "y_a"])
    u = np.asarray(t["uid"], np.int64)
    mv, xy = J.particle_places(p, ex, u)
    assert (mv == np.asarray(t["movie"])).all() and np.allclose(xy[:, 0], t["x_a"])
    half = 1 - J.uid_half(u)                                    # (halves that uid_half would not give)
    o = np.argsort(u)
    known = (u[o], half[o], mv[o], xy[o, 0], xy[o, 1])
    m0 = int(mv[0])
    on0 = mv == m0
    new_xy = xy[on0] + 3.0                                      # picked again 3 A off, with new uids
    got = J.halves_by_place(np.full(int(on0.sum()), m0), new_xy, known, dist=50.0)
    assert (got == half[on0]).all()
    far = J.halves_by_place(np.array([m0]), np.array([[-1e4, -1e4]]), known, dist=50.0)
    other = J.halves_by_place(np.array([m0 + 99]), xy[:1], known, dist=50.0)
    assert far[0] == -1 and other[0] == -1                     # new altogether / another movie: no half from here
    assert (J.halves_by_place(np.array([m0]), xy[:1], known[:2], dist=50.0) == -1).all()   # an old halves file
    um, uxy = J.particle_places(p, ex, np.array([10 ** 15]))
    assert um[0] == -1 and np.isnan(uxy).all()
    # refinecore.load's newcomers (known_halves_of): movie m0's particles withdrawn and extracted again 3 A off with
    # new uids - they take the half of the particle they were; a returning uid its own; a new one keeps uid_half
    rng = np.random.default_rng(5)
    keep = ~on0
    m_new = int(mv[on0][0])
    path = p.job(mc.id).per_movie("Micrographs", p.movie(m_new), ".mrc")
    new_uid = p.add_particles(ex, m_new, xy[on0] + 3.0, rng.standard_normal((int(on0.sum()), 8, 8)).astype(np.float32),
                              4.0, uid=u[on0] + 10 ** 12)          # (the micrograph remade: its rows replaced)
    assert path and not np.isin(u[on0], p.table(ex, "particles").read(["uid"])["uid"]).any()
    probe = np.concatenate([new_uid, u[keep][:3], [10 ** 14]])
    h0 = J.uid_half(probe)
    h, fixed = J.known_halves_of(p, ex, probe, h0, known, 50.0, log=lambda *a: None)
    n0 = len(new_uid)
    assert (h[:n0] == half[on0]).all() and fixed[:n0].all()      # by place
    assert (h[n0:n0 + 3] == half[keep][:3]).all() and fixed[n0:n0 + 3].all()   # by uid
    assert not fixed[-1] and h[-1] == h0[-1]                    # new altogether
    h2, fixed2 = J.known_halves_of(p, ex, probe, h0, known[:2], 50.0)          # an old halves file: uids only
    assert not fixed2[:n0].any() and fixed2[n0:n0 + 3].all()



def test_a_weak_change_point_remakes_nothing_within_the_noise():
    """A 42-movie live estimate of EMPIAR-10288 movies 00100-00145 split them at movie 20 / 21 (cross-correlation
    0.87; the deposition's re-gain is at 00826) and remade the second segment's micrographs on a 2.75 % rms
    difference, less than the two estimates' errors (3.89 %): their particles were withdrawn under the running 2D and
    refinement for nothing. A movie moved to another segment is now made again only on a difference past the errors;
    a real re-gain (the session's: 0.25 - 0.37) differs far more."""
    from celeris import gainest as ge
    assert not ge.remake_needed(2.75, 2.75, 2.76, moved=True)
    assert ge.remake_needed(6.0, 2.75, 2.76, moved=True)        # a real re-gain of 20-movie segments
    assert ge.remake_needed(2.0, 1.2, 1.2, moved=True)          # ... of large segments (errors 1.7 %)
    assert not ge.remake_needed(2.0, 1.2, 1.2)                  # not moved: 1.5 x the errors, as before
    assert not ge.remake_needed(0.9, 0.3, 0.3, moved=True)      # below REMAKE_PCT: never


def test_ab_initio_failed_for_a_transient_reason_runs_again(tmp_path):
    """An ab initio job that failed out of memory, killed, or because particle stacks were written again while it
    read them (a new gain estimate) waited for the NEXT selection - none comes once the collection is over, and the
    card asked the user to change settings. Now it runs again on the same selection, MAX_RETRIES in a row; a failure
    that would come again (a setting) still waits for the next selection."""
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1, res=(8.0, 9.0, 10.0))
    sel = _choice(p, c2, [1, 2, 3], 1)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", job=sel.id, state="running", options=dict(rule="hand"))
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=50, settings=dict(sym="C1")))
    L.tick(p)
    ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
    assert ab.type == "InitialModel"
    made = [ab.id]
    for k in range(L.MAX_RETRIES):
        _fail(p, ab, "OSError: particle stack data/004/x.mrcs was written again after its particle table was read")
        did = L.tick(p)
        ab = p.job(L.load(p)["stages"]["abinitio"]["job"])
        assert ab.id not in made and ab.status == "queued", did
        assert int(L._ab_selection(ab)) == sel.id
        assert any(f"retry {k + 1} of {L.MAX_RETRIES}" in e for e in did), did
        made.append(ab.id)
    _fail(p, ab, "torch.OutOfMemoryError: CUDA out of memory")
    L.tick(p)
    assert L.load(p)["stages"]["abinitio"]["job"] == ab.id               # given up: the card says so
    assert "failed 4 times in a row" in {s["stage"]: s for s in L.status(p)["stages"]}["abinitio"]["stall"]
    (tmp_path / "b").mkdir()
    p2, imp2, mc2, pk2, ex2, _ = _session(tmp_path / "b")
    c22 = p2.new_job("Class2D", dict(particles=ex2.id, live=True, stream=True), [ex2], "live")
    p2.set_status(c22, "running", {})
    _round(p2, c22, 1, res=(8.0, 9.0, 10.0))
    sel2 = _choice(p2, c22, [1, 2, 3], 1)
    L.set_stage(p2, "class2d", job=c22.id, state="running")
    L.set_stage(p2, "select", job=sel2.id, state="running", options=dict(rule="hand"))
    L.set_stage(p2, "abinitio", state="running", options=dict(min_particles=50))
    L.tick(p2)
    ab2 = p2.job(L.load(p2)["stages"]["abinitio"]["job"])
    _fail(p2, ab2, "ValueError: InitialModel mask 'x': 'auto' or 'none'")
    L.tick(p2)
    did = L.tick(p2)
    assert L.load(p2)["stages"]["abinitio"]["job"] == ab2.id                # (would fail the same way)
    assert not any("failed" in e for e in did)                              # (said once, at the first tick)
    assert any(f"Ab initio: {ab2.name} failed (ValueError" in e["text"] for e in L.load(p2)["events"])
    assert "again on the next selection" in {s["stage"]: s for s in L.status(p2)["stages"]}["abinitio"]["why"]


def test_a_copy_of_a_movie_under_another_name_is_left_out(tmp_path):
    """A movie copied again into the folder under another name (a folder copied twice, a transfer sent again with a
    suffix) was taken in as a new movie: its micrograph's particles were the first one's images again, one copy in each
    half set (duplicates are removed per micrograph). Now it is left out, the import card and the events say which
    movie it copies; a movie of new content is taken in."""
    import os
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.set_stage(p, "import", options=dict(stable_s=0.0))
    first = p.movies()["path"].iloc[0]
    (folder / "copy_of_m0.tif").write_bytes(open(first, "rb").read())
    (folder / "m9.tif").write_bytes(os.urandom(2048))
    L.tick(p)                                                   # (seen once: its size)
    did = L.tick(p)
    names = [os.path.basename(x) for x in p.movies()["path"]]
    assert "m9.tif" in names and "copy_of_m0.tif" not in names, (names, did)
    assert any("copy_of_m0.tif (= m0)" in e for e in did), did
    assert L.status(p)["movies"]["duplicates"] == ["copy_of_m0.tif (= m0)"]
    did = L.tick(p)
    assert not any("left out" in e for e in did)              # said once
    assert "copy_of_m0.tif" not in [os.path.basename(x) for x in p.movies()["path"]]


def test_refine_card_says_why_a_round_waits(tmp_path):
    """A continuous refinement's round waiting for a selection's particles (micrographs made again) read "round None
    waits for the full-size extraction 010_select..." although nothing was re-extracted."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rf = p.new_job("Refine3D", dict(sym="C1", live=True, live_round=dict(select=ex.id, particles=ex.id, n=120)),
                   [ex], "live")
    p.set_status(rf, "running", dict(live=dict(state="waiting_particles", rounds=0, waiting_for="010_select",
                                               why="8,929 of the 15,408 particles of 010_select have their images now")))
    L.set_stage(p, "refine", job=rf.id, state="running")
    L.tick(p)
    why = {s["stage"]: s for s in L.status(p)["stages"]}["refine"]["why"]
    assert why.startswith("round 1 waits: 8,929 of the 15,408") and "None" not in why and "full-size" not in why, why


def test_a_stack_written_again_with_as_many_particles_is_never_read_under_the_old_rows(tmp_path, monkeypatch):
    """The window sources.StackChanged's file times missed: Project.add_particles wrote the new stack ONTO the old
    one's name, then the micrograph's rows; a reader whose table snapshot fell between the two read the new images
    under the old particles (uids, centres, CTF) silently when the count was the same. Now each write after the first
    has a name of its own (<stem>.w<k>, particlestore.next_stack_path), the old chunk row goes first and the old file
    only once the new rows are in: a reader of the old rows reads the old file or, gone, gets StackChanged; and
    Project.particles reads the chunks before and after the table, again when a stack was written in between."""
    import os
    import numpy as np
    from celeris import jobs as J
    from celeris.particlestore import stack_versions
    from celeris.sources import StackChanged
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    m0 = int(p.movies()["id"].iloc[0])
    old = p.particles(ex, movies=[m0])
    old_stack = p.abs(old["stack"].iloc[0])
    src = J.particle_source(p, ex)                           # a round's snapshot
    xy = old[["x_a", "y_a"]].to_numpy()
    real_remove = os.remove
    monkeypatch.setattr(os, "remove", lambda path: None)     # (the window: the new rows not in yet, old file kept)
    p.add_particles(ex, m0, xy + 1.0, np.full((len(xy), 8, 8), 5.0, np.float32), 4.0)
    new = p.particles(ex, movies=[m0])
    new_stack = p.abs(new["stack"].iloc[0])
    assert new_stack != old_stack and ".w2." in os.path.basename(new_stack) and len(new) == len(old)
    assert [v for v, _ in stack_versions(new_stack)] == [1, 2]
    imgs = np.concatenate([im for _, im in src.chunks()])
    assert not np.any(np.all(np.isclose(imgs, 5.0, atol=0.1), axis=(1, 2)))   # the old rows read the old images
    monkeypatch.setattr(os, "remove", real_remove)
    p.add_particles(ex, m0, xy, np.full((len(xy), 8, 8), 7.0, np.float32), 4.0)   # once more: w3, w1 and w2 removed
    assert [v for v, _ in stack_versions(new_stack)] == [3]
    with pytest.raises(StackChanged):                        # the old rows' file is gone: the round starts again
        list(src.chunks())
    src2 = J.particle_source(p, ex)                          # read again: consistent
    assert sum(len(r) for r, _ in src2.chunks()) == 120
    tab = p.table(ex, "particles")                           # a rewrite between the chunks and the table read
    from celeris import tables
    real_read, hit = tables.ShardedTable.read, {"n": 0}

    def read_midway(self, *a, **k):
        out = real_read(self, *a, **k)
        if hit["n"] == 0:
            hit["n"] += 1
            p.add_particles(ex, m0, xy, np.full((len(xy), 8, 8), 9.0, np.float32), 4.0)
        return out
    monkeypatch.setattr(tables.ShardedTable, "read", read_midway)
    got = p.particles(ex, movies=[m0])                       # (read again: rows and stack of one write)
    monkeypatch.setattr(tables.ShardedTable, "read", real_read)
    assert hit["n"] == 1 and ".w4." in os.path.basename(got["stack"].iloc[0])
    assert np.allclose(np.sort(got["x_a"]), np.sort(xy[:, 0]))


def test_a_continuous_job_replaced_on_its_stage_is_stopped(tmp_path, monkeypatch):
    """The user gives the refine (or 2D) stage another job - ⚙ on the card makes a new job from the current one's
    settings, e.g. another symmetry. The old continuous job went on running beside it: no round was handed to it any
    more and nothing ended it, so it held its GPU slot (and host memory) for the rest of the session. Now it is
    stopped as replaced (live_replaced: never read as stopped by the user); its rounds' results stay."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for stage, typ in (("refine", "Refine3D"), ("class2d", "Class2D")):
        old = p.new_job(typ, dict(sym="C1", live=True, particles=ex.id), [ex], f"live_{stage}")
        p.set_status(old, "running", {})
        L.set_stage(p, stage, job=old.id, state="running")
        new = p.new_job(typ, dict(sym="D2", particles=ex.id), [ex], f"mine_{stage}")
        p.set_status(new, "queued", {})
        stopped = []
        monkeypatch.setattr(scheduler, "stop", lambda project, j, **kw: stopped.append(j.id))
        L.set_stage(p, stage, job=new.id)
        assert stopped == [old.id], stage
        assert p.job(old.id).params.get("live_replaced")
        assert L.load(p)["stages"][stage]["job"] == new.id


def test_refine_card_says_a_round_was_handed_over(tmp_path):
    """The tick that hands a round over said "round 2 done 6 s ago: waiting for a larger selection" beside its own
    event "a new round on the larger selection"."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    rf = p.new_job("Refine3D", dict(sym="C1", live=True, live_round=dict(select=ex.id, particles=ex.id, n=120)),
                   [ex], "live")
    p.set_status(rf, "running", dict(live=dict(state="waiting", rounds=2, round_t=time.time(),
                                               history=[dict(round=2, select=9999)])))
    L.set_stage(p, "refine", job=rf.id, state="running")
    L.tick(p)
    why = {s["stage"]: s for s in L.status(p)["stages"]}["refine"]["why"]
    assert why.startswith("round 3 on 120 particles handed over"), why


def test_a_movie_taken_in_half_written_is_recorded_again_when_complete(tmp_path):
    """A movie whose share stalled past stable_s was taken in at its partial size; the audit hasher later flagged it
    "changed after it was recorded" although only its copy had finished. Its first complete read records it again,
    with an explicit audit entry keeping what was registered first; a movie changed (not grown) is a change as
    before, and one changed after its complete record too."""
    import os
    from celeris import audit, integrity
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    m = folder / "late.tif"
    m.write_bytes(os.urandom(500))
    p.import_movies([str(m)], job=imp, live=True)
    with open(m, "ab") as f:
        f.write(os.urandom(1500))                               # the copy finishes
    assert integrity.changed_input(p, str(m)) == "size 500 -> 2000"
    assert integrity.completed_after_registration(p, str(m))
    assert integrity.changed_input(p, str(m)) is None
    e = audit.entries(p, action="file.completed_after_registration")
    assert len(e) == 1
    d = e[0] if isinstance(e[0], dict) else dict(e[0])
    assert "500" in json_dump(d) and "2000" in json_dump(d)
    assert not integrity.completed_after_registration(p, str(m))   # once
    m.write_bytes(os.urandom(2000))                             # changed after: as any file of record
    assert integrity.changed_input(p, str(m)) is not None and not integrity.completed_after_registration(p, str(m))
    # hashed while partial: only a file that begins with the hashed part is its completion
    for grown, ok in ((False, False), (True, True)):
        m2 = folder / f"late_{int(grown)}.tif"
        part = os.urandom(300)
        m2.write_bytes(part)
        p.import_movies([str(m2)], job=imp, live=True)
        integrity.hash_pending(p)
        assert integrity.input_record(p, str(m2))["sha256"]
        m2.write_bytes((part if grown else os.urandom(300)) + os.urandom(700))
        assert integrity.completed_after_registration(p, str(m2)) is ok


def json_dump(d):
    import json
    return json.dumps(d, default=str)


def test_a_movie_overwritten_after_processing_is_not_made_again(tmp_path):
    """A movie file overwritten (same name) after its micrograph was made: a later remake (a new gain estimate) read
    the new content under the old movie's name. Now pipeline.changed_since_made leaves it out of the remake, the
    MotionCtf job names it (changed_movies) and the session says so in the events and on the card."""
    import os
    from celeris import pipeline as pl
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    ids = [int(i) for i in p.movies()["id"]]
    path = p.movie(ids[1])["path"]
    with open(path, "wb") as f:
        f.write(os.urandom(4096))                               # another movie's content, same name
    ch = pl.changed_since_made(p, ids)
    assert list(ch) == [ids[1]] and "2048 -> 4096" in ch[ids[1]]
    p.update_params(p.job(mc.id), changed_movies={p.movie(ids[1])["stem"]: ch[ids[1]]})
    did = L.tick(p)
    assert any("changed after its micrograph was made" in e for e in did), did
    assert "changed after processing" in {s["stage"]: s for s in L.status(p)["stages"]}["motion"]["why"]
    assert not any("changed after" in e for e in L.tick(p))     # said once


def test_a_refinement_made_with_the_gear_becomes_the_continuous_one(tmp_path, monkeypatch):
    """⚙ on the refine card makes a new Refine3D from the continuous one's settings (here another symmetry); the form
    carries the old job's inputs, so it refined round 1's selection from the ab initio map, once, beside the session.
    Now the session makes it the continuous refinement: the user's settings (D2), the newest selection, the best
    round's map and poses; the user's job as made is cancelled and the old continuous one stopped."""
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    s1 = _choice(p, c2, [1, 2], 1)
    ab = p.new_job("InitialModel", dict(class2d=s1.id, sym="C1"), [s1], "ab")
    p.set_status(ab, "finished", {})
    old = p.new_job("Refine3D", dict(sym="C1", live=True, live_select=s1.id, particles=s1.id, poses=ab.id,
                                     reference=ab.id, live_round=dict(select=s1.id, particles=s1.id, n=120)),
                    [s1, ab], "live")
    p.set_status(old, "running", dict(resolution_a=6.0))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    L.set_stage(p, "refine", job=old.id, state="running", options=dict(min_particles=10))
    _round(p, c2, 2)                                          # (no `best`: a continuous job never finishes while
    s2 = _choice(p, c2, [1, 2], 2, carried_from=s1.id)         # the session runs - the replaced one is the start)
    L.set_stage(p, "select", job=s2.id, state="running", options=dict(rule="hand"))
    mine = scheduler.queue_job(p, "Refine3D", dict(particles=s1.id, poses=ab.id, reference=ab.id), dict(sym="D2"))
    monkeypatch.setattr(scheduler, "stop", lambda project, j, **kw: project.set_status(   # (its results kept)
        project.job(j.id), "cancelled", dict(project.summary_of(project.job(j.id)), error="stopped by the session")))
    L.set_stage(p, "refine", job=mine.id)
    did = L.tick(p)
    new = p.job(L.load(p)["stages"]["refine"]["job"])
    assert new.id not in (mine.id, old.id), did
    assert new.params.get("live") and new.params["sym"] == "D2" and new.params["particles"] == s2.id
    assert new.params["poses"] == old.id and new.params["reference"] == old.id      # the best round's
    assert new.params["live_round"]["select"] == s2.id
    assert p.job(mine.id).status == "cancelled" and p.job(old.id).status == "cancelled"
    assert any("becomes the continuous refinement" in e and "D2 frame" in e for e in did), did


def test_a_disk_that_fills_again_and_again_waits_for_the_user(tmp_path, monkeypatch):
    """Going on with DISK_RESUME_GB free is a guess: a job that fills the disk again soon after, MAX_RETRIES times in a
    row, waits for ▶ (for ab initio each retry is a new job: without a bound one per failure for ever). The free space
    not known (disk_usage failing) never breaks the tick."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._make_live(p, "motion", p.job(mc.id))
    err = "RuntimeError: writing results failed (because of OSError: [Errno 28] No space left on device)"
    _free(monkeypatch, 50.0)
    for k in range(L.MAX_RETRIES):
        _fail(p, mc, err)
        L.tick(p)
        assert p.job(mc.id).status == "queued", k
    _fail(p, mc, err)
    L.tick(p)
    assert p.job(mc.id).status == "failed"
    stall = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]["stall"]
    assert "needs more: free more space" in stall, stall
    L.set_stage(p, "motion", state="running")                  # ▶: once more
    assert "disk_resumed" not in L.load(p)["stages"]["motion"]
    _fail(p, mc, err)
    d = L.load(p)
    d["stages"]["motion"]["gave_up"] = f"{mc.name} stopped: the disk is full (0.1 GB free at x) - ..."
    L.save(p, d)

    def broken(path):
        raise OSError("not mounted")
    monkeypatch.setattr(shutil, "disk_usage", broken)
    did = L.tick(p)
    assert p.job(mc.id).status == "queued" and any("? GB free" in e for e in did), did


def test_ab_initio_reads_its_centres_before_it_loads(tmp_path, monkeypatch):
    """Ab initio read its particles' picked centres from the extraction's table only at its duplicate check, after
    loading the images (minutes): a micrograph made again meanwhile (a Live gain estimate) had taken its particles out
    of that table - "004 lacks some of the particles", the job failed after 185 s. The centres are read
    with the source, before the load."""
    import numpy as np
    from celeris import jobs as J
    from celeris import sgd3d
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path, per_movie=100)      # 300 particles
    c2 = p.new_job("Class2D", dict(particles=ex.id), [ex], "c")
    _round(p, c2, 1, res=(8.0, 9.0, 10.0))
    p.set_status(p.job(c2.id), "finished", p.summary_of(p.job(c2.id)))
    sel = _choice(p, c2, [1, 2, 3], 1)
    ab = p.new_job("InitialModel", dict(class2d=sel.id, sym="C1"), [sel], "ab")
    m0 = int(np.asarray(p.table(ex, "particles").read(["uid"])["movie"])[0])

    def loading(project, job, src, *a, **k):                    # the images load; the micrograph is made again
        xy = np.random.default_rng(1).uniform(100, 4000, (100, 2))
        project.add_particles(ex, m0, xy, np.zeros((100, 8, 8), np.float32), 4.0)
        return None, None, None
    kept = {}

    def run_particles(clf, path, prm, rs, dedup=None, **k):
        n = 300
        kept["n"] = int(dedup(np.zeros((n, 2)), np.ones(n), np.arange(n)).sum())
        return {}
    from celeris import jobs_initial, jobs_hetero  # (split: patched where used)
    for _mod in (J, jobs_initial, jobs_hetero):
        monkeypatch.setattr(_mod, "session_3d", loading)
    monkeypatch.setattr(sgd3d, "run_particles", run_particles)
    from celeris.jobs import registry
    st = registry()["InitialModel"].settings()
    J._initial_model_from_particles(p, p.job(ab.id), st, lambda *a: None)   # (no "lacks some of the particles")
    assert kept["n"] > 0


def test_a_refinement_waiting_for_disk_space_gets_no_successor(tmp_path, monkeypatch):
    """A continuous refinement failed on a full disk: the refine tick fell through to "failed on ...: again on the next
    selection" (or made a NEW refinement on a newer selection) while the old one waited for space."""
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    s1 = _choice(p, c2, [1, 2], 1)
    ab = p.new_job("InitialModel", dict(class2d=s1.id, sym="C1"), [s1], "ab")
    p.set_status(ab, "finished", {})
    rf = p.new_job("Refine3D", dict(sym="C1", live=True, live_round=dict(select=s1.id, particles=s1.id, n=120)),
                   [s1], "live")
    _round(p, c2, 2)
    s2 = _choice(p, c2, [1, 2], 2, carried_from=s1.id)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", job=s2.id, state="running", options=dict(rule="hand"))
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    L.set_stage(p, "refine", job=rf.id, state="running", options=dict(min_particles=10))
    _fail(p, rf, "OSError: [Errno 28] No space left on device")
    _free(monkeypatch, 0.2)
    L.tick(p)
    assert len(p.jobs("Refine3D")) == 1 and L.load(p)["stages"]["refine"]["job"] == rf.id
    row = {s["stage"]: s for s in L.status(p)["stages"]}["refine"]
    assert "the disk is full" in row["stall"] and "again on the next selection" not in str(row["why"]), row


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="oom_score_adj: Linux")
def test_a_job_process_is_the_kernels_first_choice_when_memory_runs_out(tmp_path):
    """Replay 5: a Live session in a 10 GB memory limit - the kernel's out-of-memory killer took the dashboard with its
    jobs (every process scored 0) and the session ended. A job process the queue starts now raises its own
    oom_score_adj (oomguard.JOB_OOM_SCORE_ADJ); the dashboard keeps its own."""
    import os
    from celeris import oomguard
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    j = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=2))
    proc = scheduler.start(p, j, device="cpu")
    seen, until = None, time.monotonic() + 120
    try:
        while time.monotonic() < until:                         # (until the job's process has started Python and
            s = oomguard.score_of(proc.pid)                     # imported celeris: 4 s were too few on a loaded machine)
            if s is None:
                break
            if s == oomguard.JOB_OOM_SCORE_ADJ:
                seen = s
                break
            time.sleep(0.01)
    finally:
        proc.kill()
        proc.wait(timeout=60)
    assert seen == oomguard.JOB_OOM_SCORE_ADJ
    assert oomguard.score_of(os.getpid()) == 0 or oomguard.score_of(os.getpid()) < oomguard.JOB_OOM_SCORE_ADJ


def test_a_job_killed_for_memory_says_so(tmp_path, monkeypatch):
    """A job process killed by the kernel for lack of memory read "the process ended without finishing (crashed or
    killed)" - now, when the machine's (or its cgroup's) out-of-memory kill count went up while it ran, its card says
    "out of memory", which a Live session retries as transient."""
    from celeris import oomguard
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    j = p.job(mc.id)
    p.set_status(j, "running", {})
    p.update_params(p.job(j.id), run_pid=2 ** 22 + 12345, run_host=__import__("socket").gethostname(), run_oom_kills=4,
                    run_started=time.time() - 60)
    monkeypatch.setattr(oomguard, "kills", lambda: 5)
    assert oomguard.explain(-9, 4) and not oomguard.explain(-9, 5) and not oomguard.explain(1, 4)
    p.reap_stale()
    err = p.summary_of(p.job(j.id))["error"]
    assert "out of memory" in err and L._transient(err), err


DASHBOARD_ITSELF = {"_rescue.py", "selfupdate.py", "webapp.py", "install_flow.py", "installer.py", "install_build.py",
                    "install_cluster.py", "install_shortcuts.py", "install_survey.py"}   # (start a dashboard: stays 0)


def test_every_worker_the_dashboard_starts_is_first_in_line_when_memory_runs_out():
    """Every launch of a Celeris process that does work (a job, a model editor's worker, a render, the checksum
    hasher, a class-average size select ...) passes oomguard.child_env, so the child raises its own oom_score_adj and
    an out-of-memory kill takes it, not the dashboard: a walk over the launch sites, so a new one cannot forget it."""
    import os
    import re
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris")
    missing, seen = [], 0
    for name in sorted(os.listdir(root)):
        if not name.endswith(".py") or name in DASHBOARD_ITSELF:
            continue
        lines = open(os.path.join(root, name), encoding="utf-8").read().split("\n")
        for i, line in enumerate(lines):
            if not re.search(r"subprocess\.(Popen|run|call|check_call|check_output)\(", line):
                continue
            stmt, depth, k = "", 0, i
            while k < len(lines):                     # the call's whole statement (balanced parentheses)
                stmt += lines[k] + "\n"
                depth += lines[k].count("(") - lines[k].count(")")
                k += 1
                if depth <= 0:
                    break
            context = "\n".join(lines[max(0, i - 40):i]) + "\n" + stmt
            celeris_child = "sys.executable" in context and re.search(r"celeris[.\s]", stmt + context) and (
                "sys.executable" in stmt or re.search(r"\bcmd\b", stmt))
            if not celeris_child:
                continue
            seen += 1
            if "child_env(" not in stmt:
                missing.append(f"{name}:{i + 1}")
    assert seen >= 10, seen                        # (the walk finds the launch sites)
    assert not missing, f"launch sites without oomguard.child_env: {missing}"


def test_every_worker_entry_point_applies_the_score_and_a_dashboard_drops_it():
    """child_env only sets CELERIS_OOM_ADJ; the worker's own entry point raises its score (oomguard.apply) - never
    the package import, so a dashboard started from a process that has the variable keeps its own score (webapp main
    and _rescue drop it)."""
    import os
    import re
    root = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "celeris")
    launched = set()
    for name in os.listdir(root):
        if name.endswith(".py") and name not in DASHBOARD_ITSELF:          # (an installer's doctor / uninstall: no work)
            launched |= set(re.findall(r'"-m",\s*"celeris\.(\w+)"', open(os.path.join(root, name), encoding="utf-8").read()))
    workers = sorted(launched - {"webapp"})
    assert len(workers) >= 10, workers
    for m in workers:
        src = open(os.path.join(root, m + ".py"), encoding="utf-8").read()
        assert "oomguard import apply" in src, f"celeris.{m} is started with child_env but never applies it"
    assert "CELERIS_OOM_ADJ" not in open(os.path.join(root, "__init__.py"), encoding="utf-8").read()
    assert "drop()" in open(os.path.join(root, "webapp.py"), encoding="utf-8").read()


@pytest.mark.skipif(not __import__("sys").platform.startswith("linux"), reason="oom_score_adj: Linux")
def test_child_env_raises_a_workers_score_and_never_a_dashboards(tmp_path):
    import os
    import socket
    import subprocess
    import sys
    from celeris import oomguard
    here = oomguard.score_of(os.getpid())
    repo = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    env = dict(os.environ, PYTHONPATH=repo + os.pathsep + os.environ.get("PYTHONPATH", ""),
               CELERIS_CONFIG_DIR=str(tmp_path / "cfg"))
    env.pop(oomguard.ENV, None)
    worker = ("from celeris.oomguard import apply; apply(); "
              "print(open('/proc/self/oom_score_adj').read().strip())")
    assert subprocess.run([sys.executable, "-c", worker], env=oomguard.child_env(env), capture_output=True,
                          text=True).stdout.strip() == str(oomguard.JOB_OOM_SCORE_ADJ)
    imported = "import celeris; print(open('/proc/self/oom_score_adj').read().strip())"
    assert subprocess.run([sys.executable, "-c", imported], env=oomguard.child_env(env), capture_output=True,
                          text=True).stdout.strip() == str(here)               # (import alone: no raise)
    with socket.socket() as so:
        so.bind(("127.0.0.1", 0))
        port = so.getsockname()[1]
    dash = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--host", "127.0.0.1", "--port", str(port),
                             "--workdir", str(tmp_path / "web")], env=oomguard.child_env(env),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        seen = []
        for _ in range(300):                       # (its main has run: a few seconds in, it still keeps its score)
            seen.append(oomguard.score_of(dash.pid))
            if seen[-1] is None or len(seen) > 150:
                break
            time.sleep(0.02)
    finally:
        dash.kill()
        dash.wait(timeout=60)
    assert set(x for x in seen if x is not None) == {here}, seen[-5:]


def test_an_out_of_memory_retry_waits_for_memory_and_runs_smaller(tmp_path, monkeypatch):
    """Replay 6: the movie chain killed for memory was started again 10 s later, the same run killed again, three
    times, then given up. Replay 10: started again whenever another job ended, the chain was killed 17 times, its wait
    grew to 65,535 min and its card read "retry 17 of 3". Now its retry waits for its sampled peak to be free (another
    job's end alone is no reason) or 1 / 2 / 4 min at most, runs smaller (oom_shrink: one movie worker, one movie
    decoded ahead), and the card counts kills; kills OOM_RESET_S apart count afresh."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._make_live(p, "motion", p.job(mc.id))
    err = ("out of memory: the kernel's out-of-memory killer ended the job's process (an out-of-memory kill on this "
           "machine while it ran) - fewer jobs beside it, more memory, or a smaller job (exit code -9): ...")
    _fail(p, mc, err)
    p.update_params(p.job(mc.id), oom_peak_gb=8.0)
    monkeypatch.setattr(hostmem, "available", lambda: 2e9)
    L.tick(p)
    assert p.job(mc.id).status == "failed"
    stall = {s["stage"]: s for s in L.status(p)["stages"]}["motion"]["stall"]
    assert "killed for lack of memory:" in stall and "8.0 GB are free (2.0 GB now" in stall and "in 1.0 min" in stall, \
        stall
    other = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=2))
    p.set_status(p.job(other.id), "finished", {})
    p.update_params(p.job(other.id), run_finished=time.time() + 1, run_pid=1)   # (its own process, ended since)
    L.tick(p)
    assert p.job(mc.id).status == "failed"                      # (another job's end frees nothing measurable)
    monkeypatch.setattr(hostmem, "available", lambda: 8.5e9)
    did = L.tick(p)
    j = p.job(mc.id)
    assert j.status == "queued" and j.params.get("oom_shrink") == 1, did
    assert any("started again after an out-of-memory kill (8.5 GB free, its peak was 8.0 GB)" in e
               and "one movie worker and one movie decoded ahead" in e for e in did), did
    assert not {s["stage"]: s for s in L.status(p)["stages"]}["motion"]["stall"]
    for n in range(2, 5):                                       # killed again and again, sooner: a lower sample never
        _fail(p, mc, err)                                       # relaxes the wait - the largest peak stands (8 GB)
        p.update_params(p.job(mc.id), oom_peak_gb=1.0)
        monkeypatch.setattr(hostmem, "available", lambda: 4e9)
        L.tick(p)
        st = L.load(p)["stages"]["motion"]
        assert p.job(mc.id).status == "failed" and st["oom"]["n"] == n and st["oom"]["peak"] == 8.0, st
        assert f"({n} times)" in st["gave_up"] and " of 3" not in st["gave_up"], st["gave_up"]
        assert f"in {min(2 ** (n - 1), 4):.1f} min" in st["gave_up"], st["gave_up"]   # (at most 4 min)
        if n == 4:
            break                                               # (a 3rd start without progress: _idle_brake's)
        _back(p, mc, 300)                                       # (waited: started again)
        did = L.tick(p)
        assert p.job(mc.id).status == "queued" and any("waited" in e for e in did), did
        p.set_status(p.job(mc.id), "running", {})               # (it runs: not failures "in a row" - kills counted)
        L.tick(p)
    _back(p, mc, 2 * L.OOM_RESET_S, stage_only=True)            # a kill long after the last: counted afresh
    _fail(p, mc, err)
    L.tick(p)
    assert L.load(p)["stages"]["motion"]["oom"]["n"] == 1


def test_a_downstream_job_killed_for_memory_waits_for_the_chain_and_its_room(tmp_path, monkeypatch):
    """Replay 10: the refinement and the movie chain, both killed for memory, were started again in the same tick
    ("9.5 GB free" each) and killed together again. A job other than the chain's waits for the chain to run again,
    then for LIVE_NEED_GB of its type free - no timer: started short, the kernel takes it again."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._make_live(p, "motion", p.job(mc.id))
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    err = "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9)"
    _fail(p, mc, err)
    _fail(p, c2, err)
    p.update_params(p.job(mc.id), oom_peak_gb=4.0)
    p.update_params(p.job(c2.id), oom_peak_gb=3.0)
    monkeypatch.setattr(hostmem, "available", lambda: 9.5e9)
    did = L.tick(p)
    assert p.job(mc.id).status == "queued", did                 # the chain first
    t = L._Tick(p, lambda *a: None)
    assert L._oom_wait(t, "class2d", p.job(c2.id))              # 2D not yet: the chain is not running yet
    assert p.job(mc.id).name in t.st["class2d"]["gave_up"] and "after the movie chain" in t.st["class2d"]["gave_up"]
    _chain_runs(p, mc, pk, ex)                                  # the chain runs (its memory held); little is left
    monkeypatch.setattr(hostmem, "available", lambda: 1.5e9)
    _back(p, c2, 3600)                                          # (an hour since: no timer starts it)
    t = L._Tick(p, lambda *a: None)
    assert L._oom_wait(t, "class2d", p.job(c2.id))
    assert "once 3.5 GB are free (1.5 GB now)" in t.st["class2d"]["gave_up"], t.st["class2d"]["gave_up"]
    monkeypatch.setattr(hostmem, "available", lambda: 3e9)                # (2.5 GB and 1 GB to spare: not yet)
    t = L._Tick(p, lambda *a: None)
    assert L._oom_wait(t, "class2d", p.job(c2.id))
    monkeypatch.setattr(hostmem, "available", lambda: 4e9)
    t = L._Tick(p, lambda *a: None)
    assert not L._oom_wait(t, "class2d", p.job(c2.id))
    assert p.job(c2.id).params.get("oom_shrink") == 1 and any("started again" in e for e in t.did), t.did


def test_a_new_downstream_process_waits_for_its_memory(tmp_path, monkeypatch):
    """Replay 10: ab initio and refinements started beside the movie chain and continuous 2D in a 10 GB limit (2.0 /
    3.8 GB processes beside 6.3 + 2.2 + 1.1 GB): each start was a kill. A new 2D / ab initio / refinement process is
    started only with LIVE_NEED_GB of its type free; the card says how much is free and what it needs."""
    from celeris import hostmem
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1, res=(8.0, 9.0, 10.0))
    sel = _choice(p, c2, [1, 2, 3], 1)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", job=sel.id, state="running", options=dict(rule="hand"))
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=50, settings=dict(sym="C1")))
    for k in ("motion", "pick", "extract"):                      # (the collection over: no movie chain to start)
        L.set_stage(p, k, state="paused")
    p.update_params(p.job(c2.id), run_started=time.time() - 600)  # (2D running for minutes: its memory held)
    monkeypatch.setattr(hostmem, "available", lambda: 2.0e9)
    L.tick(p)
    assert not len(p.jobs("InitialModel"))
    why = {s["stage"]: s for s in L.status(p)["stages"]}["abinitio"]["why"]
    assert why.startswith("waits for memory: 2.0 GB of host memory free") and "ab initio" in why, why
    monkeypatch.setattr(hostmem, "available", lambda: 3.6e9)     # (2.5 GB and LIVE_MARGIN_GB to spare)
    L.tick(p)
    assert len(p.jobs("InitialModel")) == 1


def _turns(tmp_path, monkeypatch):
    """A session at ab initio: continuous 2D between rounds (round 1 on every particle), a choice, host memory short."""
    from celeris import hostmem
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1, res=(8.0, 9.0, 10.0))
    sel = _choice(p, c2, [1, 2, 3], 1)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", job=sel.id, state="running", options=dict(rule="hand"))
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=50, settings=dict(sym="C1")))
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="paused")
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda prj, j: stopped.append(j.id) or prj.set_status(
        prj.job(j.id), "cancelled", prj.summary_of(j)))         # (the summary kept, as the queue's stop does)
    monkeypatch.setattr(L.jobs, "_holds_gb", lambda j: 3.0, raising=False)     # (2D's process: 3 GB)
    monkeypatch.setattr(L.jobs, "_starting_gb", lambda *a, **k: 0.0)
    monkeypatch.setattr(hostmem, "available", lambda: 2.0e9)
    return p, c2, ex, stopped


def test_2d_between_rounds_takes_turns_in_memory_with_a_waiting_3d_process(tmp_path, monkeypatch):
    """A 24-movie replay in a 12 GB limit: the refinement waited 24 min for host memory while continuous 2D idled
    between rounds, and ran only after the collection. A new ab initio / refinement process waiting for memory: 2D
    waiting between rounds, after MEM_TURN_S of its run, stops for it (live_yield_mem) and is not started again
    before that process has started - also while it is queued (its tick comes first: the freed memory went back
    to it); a 2D that started less than MEM_TURN_S ago keeps its turn; it goes on when its next round is due."""
    from celeris import hostmem
    p, c2, ex, stopped = _turns(tmp_path, monkeypatch)
    p.update_params(p.job(c2.id), run_started=time.time() - 30)  # (2D's turn: started 30 s ago)
    L.tick(p)
    assert stopped == [] and not len(p.jobs("InitialModel"))
    p.update_params(p.job(c2.id), run_started=time.time() - 600)
    did = L.tick(p)
    assert stopped == [c2.id], did
    j = p.job(c2.id)
    assert j.params.get("live_yield") and j.params.get("live_yield_mem"), j.params
    assert any("makes room in host memory for the ab initio" in e for e in did), did
    why = {s["stage"]: s for s in L.status(p)["stages"]}["abinitio"]["why"]
    assert why.startswith("waits for memory") and "makes room" in why, why
    n = len(p.table(ex, "particles").read(["uid"])["uid"])      # its next round due by time, on the particles it
    p.write_summary(p.job(c2.id), dict(p.summary_of(p.job(c2.id)), live=dict(   # had: as the worker leaves it
        state="waiting", round=1, particles=n - 10, extracted=n, next_at=n + 1000, next_t=time.time() - 1),
        rounds=[dict(round=1, particles=n - 10, extracted=n - 10)]))
    monkeypatch.setattr(hostmem, "available", lambda: 3.6e9)     # (2D's memory free)
    L.tick(p)
    ab = p.jobs("InitialModel")
    assert len(ab) == 1, ab
    for _ in range(2):                                           # held while the ab initio is queued
        assert p.job(c2.id).status == "cancelled"
        why = {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]["why"]
        assert "made room in host memory" in why, why
        L.tick(p)
    a = p.job(int(ab["id"].iloc[0]))
    p.update_params(a, run_started=time.time())
    p.set_status(p.job(a.id), "running", {})
    L.tick(p)                                                    # it started: 2D goes on (its round is due)
    assert p.job(c2.id).status == "queued", p.job(c2.id).status


def test_memory_turns_spare_a_2d_that_is_ending_paused_or_too_small(tmp_path, monkeypatch):
    """No stop that cannot help or would cost the collection its end: 2D ending (live_end), waiting on a paused
    particle filter, or holding less than the missing memory keeps running."""
    p, c2, ex, stopped = _turns(tmp_path, monkeypatch)
    p.update_params(p.job(c2.id), run_started=time.time() - 600)
    lv = dict(p.summary_of(p.job(c2.id)))
    p.write_summary(p.job(c2.id), dict(lv, live=dict(lv["live"], state="paused")))
    L.tick(p)
    p.write_summary(p.job(c2.id), lv)
    monkeypatch.setattr(L.jobs, "_holds_gb", lambda j: 1.0, raising=False)     # (2.0 + 1.0 GB < 2.5 + 1 GB)
    L.tick(p)
    assert stopped == [] and p.job(c2.id).status == "running"
    from celeris.livesession import jobs as J, ticker
    monkeypatch.setattr(L.jobs, "_holds_gb", lambda j: 3.0, raising=False)
    p.update_params(p.job(c2.id), live_end=True)                 # (ending: it must finish)
    assert J._mem_room(ticker._Tick(p, lambda *a: None), "abinitio", "InitialModel", "short") == ""
    p.update_params(p.job(c2.id), live_end=False)
    assert stopped == []
    monkeypatch.setattr(L.jobs, "_holds_gb", lambda j: 3.0, raising=False)
    L.tick(p)
    assert stopped == [c2.id]


def test_a_refinement_with_a_round_handed_over_is_not_stopped_for_memory(tmp_path, monkeypatch):
    """A 2D that made room and waits to go on asks the continuous refinement waiting between rounds for its
    memory in turn - not while a round handed over to it is not done (it would be lost)."""
    p, c2, ex, stopped = _turns(tmp_path, monkeypatch)
    rf = p.new_job("Refine3D", dict(particles=ex.id, live=True), [ex], "rf")
    p.update_params(rf, run_started=time.time() - 600, run_gpus=[0],
                    live_round=dict(select=ex.id, particles=ex.id, n=100))      # (round 2 handed over, on a
    p.set_status(rf, "running", dict(live=dict(state="waiting",                 # finished particle job)
                                               history=[dict(round=1, select=ex.id + 99, source=ex.id + 99)])))
    L.set_stage(p, "refine", job=rf.id, state="running")
    p.update_params(p.job(c2.id), run_started=time.time() - 600, live_yield=True, live_yield_mem=True)
    p.set_status(p.job(c2.id), "cancelled", {})
    n = len(p.table(ex, "particles").read(["uid"])["uid"])
    p.write_summary(p.job(c2.id), dict(p.summary_of(p.job(c2.id)), live=dict(
        state="waiting", round=1, particles=n - 10, extracted=n, next_at=n + 1000, next_t=time.time() - 1),
        rounds=[dict(round=1, particles=n - 10, extracted=n - 10)]))
    from celeris.livesession import jobs as J, ticker
    t = ticker._Tick(p, lambda *a: None)
    assert J._mem_room(t, "class2d", "Class2D", "short", holders=("refine",)) == ""
    assert stopped == []
    p.write_summary(p.job(rf.id), dict(live=dict(state="waiting", history=[dict(round=2, select=ex.id, source=ex.id)])))
    t = ticker._Tick(p, lambda *a: None)
    assert "makes room" in J._mem_room(t, "class2d", "Class2D", "short", holders=("refine",))
    assert stopped == [rf.id]


def test_a_job_that_made_room_takes_its_memory_back_from_a_target_that_never_started(tmp_path, monkeypatch):
    """The hold runs out with the job given the memory still queued (no GPU for it, say): its queued charge stops
    counting against the job that made room - every tick until that one has started again, not once (the chain
    down for a tick used the permission up) - and the memory must really be free."""
    from celeris import hostmem
    from celeris.livesession import jobs as J, ticker
    p, c2, ex, stopped = _turns(tmp_path, monkeypatch)
    monkeypatch.undo()
    rf = p.new_job("Refine3D", dict(particles=ex.id, live=True), [ex], "rf")
    p.set_status(rf, "queued", {})
    L.set_stage(p, "refine", job=rf.id, state="running")
    t = ticker._Tick(p, lambda *a: None)
    t.st["class2d"]["mem_gave"] = dict(to="refine", t=time.time() - J.MEM_HOLD_S - 1)
    assert J._mem_held(t, "class2d") == (None, ("refine",))
    t.st["class2d"]["mem_gave"]["t"] = time.time()              # (a later tick: the permission kept)
    assert J._mem_held(t, "class2d") == (None, ("refine",))
    J._mem_back_done(t, "class2d")                               # (queued again: over)
    assert J._mem_held(t, "class2d") == (None, ())
    monkeypatch.setattr(hostmem, "available", lambda: 5.0e9)
    monkeypatch.setattr(hostmem, "folder", lambda: None)
    assert J._mem_down(t, "Class2D") is not None                 # (5.0 - the queued refinement's 3.5 < 3.5)
    assert J._mem_down(t, "Class2D", ("refine",)) is None        # (its charge left out: 5.0 >= 2.5 + 1)
    monkeypatch.setattr(hostmem, "available", lambda: 2.0e9)
    assert J._mem_down(t, "Class2D", ("refine",)) is not None    # (memory really short: no start)


def test_2d_between_rounds_makes_room_in_memory_for_the_chain(tmp_path, monkeypatch):
    """The movie chain killed for memory waits for its peak to be free: continuous 2D waiting between rounds stops
    for it (live_yield, as for a GPU slot), its card says it made room in host memory; it goes on when particles come
    and memory is free."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.configure(p, gpu_yield=True)
    L._make_live(p, "motion", p.job(mc.id))
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True, live_extracted=10), [ex], "live")
    p.update_params(c2, run_gpus=[0])
    p.set_status(c2, "running", dict(live=dict(state="waiting", round=1)))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    _fail(p, mc, "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9)")
    p.update_params(p.job(mc.id), oom_peak_gb=4.0)
    monkeypatch.setattr(hostmem, "available", lambda: 2e9)
    stopped = []
    monkeypatch.setattr(scheduler, "stop", lambda prj, j: stopped.append(j.id) or prj.set_status(prj.job(j.id),
                                                                                                    "cancelled", {}))
    did = L.tick(p)
    assert stopped == [c2.id], did
    j = p.job(c2.id)
    assert j.params.get("live_yield") and j.params.get("live_yield_mem"), j.params
    assert any("makes room for" in e and "waiting for host memory" in e for e in did), did
    assert {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]["key"].startswith("made room in host memory")


def test_the_movie_chain_is_the_kernels_last_choice_among_jobs():
    """oom_score_adj: the movie chain's process below every other job's (all above the dashboard's 0) - the kernel
    takes 2D or a refinement first, which go on from their last round, not the chain that must keep up."""
    from celeris import oomguard
    assert scheduler.MOVIE_JOBS == oomguard.MOVIE_TYPES
    assert 0 < oomguard.adj_for("MotionCtf") == oomguard.adj_for("Extract") < oomguard.adj_for("Refine3D")
    assert oomguard.adj_for("Class2D") == oomguard.JOB_OOM_SCORE_ADJ
    limit, chain, other = 10.7, 5.0, 2.2                         # GB: the replay's limit, the chain, 2D's process
    assert chain + oomguard.adj_for("MotionCtf") / 1000 * limit < other + oomguard.adj_for("Class2D") / 1000 * limit


def test_counting_tiff_movies_decode_to_one_byte_a_pixel(tmp_path):
    """A TIFF movie of 16-bit counts that fit 0 - 255 is decoded into uint8 (half the memory of each movie the
    reader holds); the same numbers. One count above 255: decoded again in its stored dtype into a second block."""
    import numpy as np
    tifffile = pytest.importorskip("tifffile")
    from celeris import movieio
    rng = np.random.default_rng(1)
    small = rng.integers(0, 81, (6, 64, 48)).astype(np.uint16)
    big = small.copy()
    big[4, 3, 2] = 300
    for arr, want in ((small, np.uint8), (big, np.uint16)):
        f = str(tmp_path / f"m{want.__name__}.tif")
        tifffile.imwrite(f, arr, compression="zlib")
        made = []

        def alloc(shape, dt):
            made.append(np.dtype(dt))
            return np.zeros(shape, dt)
        with tifffile.TiffFile(f) as tf:
            out = movieio.tiff_into(tf, alloc, 3)
        assert out.dtype == want and np.array_equal(out, arr), (out.dtype, want)
        assert made == ([np.dtype(np.uint8)] if want is np.uint8 else [np.dtype(np.uint8), np.dtype(np.uint16)])
        with open(f, "rb") as fh:                                # (from the file's bytes too: the disk reader's)
            out = movieio.decode(f, fh.read(), alloc=lambda s, d: np.zeros(s, d))
        assert out.dtype == want and np.array_equal(out, arr)


def test_the_chain_reads_one_movie_ahead_in_a_small_memory_limit(tmp_path, monkeypatch):
    """Five decoded movies at once (2 ahead, one per worker, the GPU loop's) are the rule; when they would take more
    than CHAIN_TIGHT_SHARE of the host memory (a 10 GB limit), or after an out-of-memory kill, the chain decodes one
    ahead with one worker - and its reservation counts what it will hold."""
    from celeris import gpu
    from celeris import pipeline as pl
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setitem(pl._movie_size, mc.path, 570_000_000)
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (60e9, 122e9))
    assert pl._read_depth(p, [p.job(mc.id)])[:2] == (2, 2)
    assert pl.chain_peak_bytes(p, [p.job(mc.id)]) == pytest.approx((pl.CHAIN_BASE_GB + 2 * pl.CHAIN_WORKER_GB) * 1e9
                                                                   + 5 * 0.57e9)
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (8e9, 10.45e9))
    w, a, why = pl._read_depth(p, [p.job(mc.id)])
    assert (w, a) == (1, 1) and "10.4 GB" in why, why
    assert pl.chain_peak_bytes(p, [p.job(mc.id)]) == pytest.approx((pl.CHAIN_BASE_GB + pl.CHAIN_WORKER_GB) * 1e9
                                                                   + 3 * 0.57e9)
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (60e9, 122e9))
    p.update_params(p.job(mc.id), oom_shrink=2)
    assert pl._read_depth(p, [p.job(mc.id)])[:2] == (1, 1)


@pytest.mark.skipif(not __import__("os").path.isdir("/dev/shm"), reason="POSIX shared memory")
def test_decoded_movies_a_killed_job_left_in_shared_memory_are_removed():
    """Replay 7: each kill of the movie chain left its decoded movies in /dev/shm (1.1 GB each, K2 TIFF), charged to the
    memory limit - 8.0 of its 10 GB were shared memory after three kills, so every retry was killed again. Blocks are now
    named for the job process that owns them (movieio.new_shared) and removed once that process is gone (sweep_shared:
    at a movie run's start, after the queue's job ends, by the reaper)."""
    import os
    import subprocess
    import sys
    from celeris import movieio
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    gone = movieio.new_shared(4096, owner=dead.pid)
    mine = movieio.new_shared(4096)
    try:
        assert gone.name.startswith(f"{movieio.SHM_PREFIX}{dead.pid}_") and mine.name.startswith(
            f"{movieio.SHM_PREFIX}{os.getpid()}_")
        freed = movieio.sweep_shared()
        assert freed >= 4096 and not os.path.exists(f"/dev/shm/{gone.name.lstrip('/')}")
        assert os.path.exists(f"/dev/shm/{mine.name.lstrip('/')}")             # (its owner runs)
        assert movieio.sweep_shared(pids=[os.getpid()]) >= 4096                 # (the queue's sweep of one process)
        assert not os.path.exists(f"/dev/shm/{mine.name.lstrip('/')}")
    finally:
        for b in (gone, mine):
            b.close()
            try:
                b.unlink()
            except FileNotFoundError:
                pass


def test_a_chain_killed_for_memory_comes_back_as_one_process(tmp_path, monkeypatch):
    """Replay 8: the movie chain (MotionCtf -> Pick -> Extract in one process) killed for memory was started again one
    process per stage - three copies of the runtime (3.7 + 2.1 + 1.4 GB beside 2D's 1.1 GB, a 10 GB limit: killed
    again, 9 kills). A stage killed together with the others of its process is now resumed with them: one chain."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for k, j in (("motion", mc), ("pick", pk), ("extract", ex)):
        L._make_live(p, k, p.job(j.id))
    err = "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9): ..."
    for j in (mc, pk, ex):
        _fail(p, j, err)
        p.update_params(p.job(j.id), run_pid=4242, run_started=time.time() - 30)      # (one process)
    other = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=2))
    p.set_status(p.job(other.id), "finished", {})
    p.update_params(p.job(other.id), run_finished=time.time() + 1, run_pid=1)          # (memory freed since
    for j in (pk, ex):                                     # MotionCtf's kill; Pick's and Extract's own waits not over:
        p.update_params(p.job(j.id), run_finished=time.time() + 5)      # one process per stage, at different ticks)
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)
    monkeypatch.setattr(scheduler, "_process_ending", lambda project, j: False)
    L.tick(p)
    assert [p.job(j.id).status for j in (mc, pk, ex)] == ["queued"] * 3
    assert [j.id for j in scheduler.movie_chain(p, p.job(mc.id))] == [mc.id, pk.id, ex.id]    # one process


def _killed_chain(p, mc, pk, ex, err):
    for k, j in (("motion", mc), ("pick", pk), ("extract", ex)):
        L._make_live(p, k, p.job(j.id))
    for j in (mc, pk, ex):
        _fail(p, j, err)
        p.update_params(p.job(j.id), run_pid=4243, run_started=time.time() - 30)


def test_a_chain_found_dead_after_a_dashboard_restart_comes_back_as_one_process(tmp_path, monkeypatch):
    """The dashboard restarted while the chain's process died: the reaper marks its jobs failed ("the process ended
    without finishing"); Live's retry brings them back together - one chain process."""
    import socket
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for k, j in (("motion", mc), ("pick", pk), ("extract", ex)):
        L._make_live(p, k, p.job(j.id))
    for j in (mc, pk, ex):
        p.set_status(p.job(j.id), "running", {})
        p.update_params(p.job(j.id), run_pid=2 ** 22 + 4321, run_host=socket.gethostname(),
                        run_started=time.time() - 60)
    p.reap_stale()
    assert all(p.job(j.id).status == "failed" for j in (mc, pk, ex))
    monkeypatch.setattr(scheduler, "_process_ending", lambda project, j: False)
    L.tick(p)
    assert [p.job(j.id).status for j in (mc, pk, ex)] == ["queued"] * 3
    assert [j.id for j in scheduler.movie_chain(p, p.job(mc.id))] == [mc.id, pk.id, ex.id]


def test_a_killed_chain_resumed_by_hand_comes_back_as_one_process(tmp_path, monkeypatch):
    """▶ on the stage, or Resume on its card (scheduler.resume_job), after a memory kill: one chain again."""
    from celeris import hostmem
    err = "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9): ..."
    monkeypatch.setattr(scheduler, "_process_ending", lambda project, j: False)
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)
    for how in ("button", "play"):
        (tmp_path / how).mkdir()
        p, imp, mc, pk, ex, folder = _session(tmp_path / how)
        _killed_chain(p, mc, pk, ex, err)
        if how == "button":                               # (the card's Resume: /api/project/resume)
            scheduler.resume_job(p, p.job(pk.id))
        else:                                             # (▶ on the motion stage: the user's go, no waiting)
            L.set_stage(p, "motion", state="running")
            L.tick(p)
        assert [p.job(j.id).status for j in (mc, pk, ex)] == ["queued"] * 3, how
        assert [j.id for j in scheduler.movie_chain(p, p.job(mc.id))] == [mc.id, pk.id, ex.id], how


@pytest.mark.parametrize("yielding", [False, True])
def test_a_downstream_card_says_what_its_upstream_retry_waits_for(tmp_path, monkeypatch, yielding):
    """Replay 8: 2D's card read "waiting for 004: the process ended without finishing (crashed or killed)" while
    Extract only waited for memory to retry - the card must say what it waits for, never the kill's text."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L.configure(p, gpu_yield=yielding)
    for k, j in (("motion", mc), ("pick", pk), ("extract", ex)):
        L._make_live(p, k, p.job(j.id))
    for j in (mc, pk):                                          # (the chain before it runs on)
        p.set_status(p.job(j.id), "running", {})
    _fail(p, ex, "the process ended without finishing (crashed or killed) - out of memory: the kernel's "
                 "out-of-memory killer ended the job's process")
    p.update_params(p.job(ex.id), oom_peak_gb=6.0)
    with open(p.job(ex.id).log_path, "a", encoding="utf-8") as f:                # (it ran: its log written since it started)
        f.write("extracting\n")
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", dict(live=dict(state="waiting", round=1)))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.tick(p)
    rows = {s["stage"]: s for s in L.status(p)["stages"]}
    assert "killed for lack of memory" in rows["extract"]["stall"], rows["extract"]
    why = rows["class2d"]["why"]                                # (between rounds it makes room for the chain)
    assert why.startswith(f"{p.job(c2.id).name} made room for {p.job(ex.id).name}") and "host memory" in why, why
    assert "ended without finishing" not in why, why
    p.set_status(p.job(c2.id), "running", dict(live=dict(state="classifying", round=2)))   # (in a round: it stays)
    L.tick(p)
    why = {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]["why"]
    assert why.startswith(f"waiting for {p.job(ex.id).name}:") and "killed for lack of memory" in why, why
    assert "ended without finishing" not in why and "starts again once" in why, why


def test_the_movie_chain_holds_its_peak_in_the_host_ledger(tmp_path, monkeypatch):
    """Replay 9: the chain held nothing in the host ledger, so 2D / ab initio / refine sized their memory from all
    that was free and the kernel killed the chain beside them (7 kills). Now the chain reserves its expected peak
    (its last measured peak x 1.1, else an estimate from its movies) for its whole run: another process plans with
    that much less (hostmem.available), and it is released when the chain ends."""
    import os
    import subprocess
    import sys
    from celeris import hostmem
    from celeris import pipeline as pl
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path / "ledger"))
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    p.update_params(p.job(mc.id), mem_peak_gb=30.0)
    assert pl.chain_peak_bytes(p, [p.job(mc.id), p.job(pk.id)]) == pytest.approx(33e9)
    assert pl.chain_peak_bytes(p, [p.job(pk.id)]) > pl.CHAIN_BASE_GB * 1e9          # (no peak yet: an estimate)
    code = ("import sys, os; os.environ['CELERIS_HOST_LEDGER'] = sys.argv[1]; "
            "from celeris import hostmem; print(round(hostmem.others()['hold'] / 1e9, 1))")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    other = lambda: float(subprocess.run([sys.executable, "-c", code, str(tmp_path / "ledger")], env=env,
                                         capture_output=True, text=True).stdout.strip() or 0)
    with pl._chain_reserved(p, [p.job(mc.id), p.job(pk.id), p.job(ex.id)], log=lambda *a: None):
        # 33 GB less what this process holds already (hostmem.others: a reservation's part not resident yet). The
        # bound was 2.0 of a 3.3 GB peak: a long pytest process (the CI's one for many test files) holds ~2 GB itself
        mine = hostmem._resident(os.getpid()) / 1e9
        assert other() >= 33.0 - mine - 1.0 and other() > 20.0
    assert other() == 0.0                              # (released with the chain)


def test_downstream_waits_while_the_chain_is_down_after_a_memory_kill(tmp_path, monkeypatch):
    """After the chain was killed for memory, Live starts no new heavy job downstream (ab initio here) until the chain
    runs again - the chain goes first; the card says it waits for memory. Running jobs are not touched."""
    from celeris import hostmem
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1, res=(8.0, 9.0, 10.0))
    sel = _choice(p, c2, [1, 2, 3], 1)
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "select", job=sel.id, state="running", options=dict(rule="hand"))
    L.set_stage(p, "abinitio", state="running", options=dict(min_particles=50, settings=dict(sym="C1")))
    L._make_live(p, "motion", p.job(mc.id))
    _fail(p, mc, "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9)")
    with open(p.job(mc.id).log_path, "a", encoding="utf-8") as f:
        f.write("ran\n")
    p.update_params(p.job(mc.id), oom_peak_gb=6.0)
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)
    sm = p.summary_of(p.job(c2.id))                              # (2D in a round: it stays - between rounds it would
    p.write_summary(p.job(c2.id), dict(sm, live=dict(sm.get("live") or {}, state="classifying")))   # make room)
    L.tick(p)
    assert not len(p.jobs("InitialModel"))                       # held
    why = {s["stage"]: s for s in L.status(p)["stages"]}["abinitio"]["why"]
    assert why.startswith("waits for memory:") and p.job(mc.id).name in why, why
    assert p.job(c2.id).status == "running"                      # (running downstream jobs left alone)
    p.update_params(p.job(c2.id), run_started=time.time() - 600)
    _chain_runs(p, mc, pk, ex)                                   # the chain runs again: ab initio may start (with
    monkeypatch.setattr(hostmem, "available", lambda: 4e9)       # its LIVE_NEED_GB + margin free, the chain's memory)
    L.tick(p)
    assert len(p.jobs("InitialModel")) == 1


def test_a_downstream_store_sizes_around_the_chains_reservation(tmp_path, monkeypatch):
    """With the movie chain's 6 GB held in the host ledger (another process), a refinement / 2D sizing its packed
    store from engine._host_available plans with that much less: a smaller in-memory budget, the rest of its store on
    disk - never a refusal, never memory the chain needs next."""
    import os
    import subprocess
    import sys
    from celeris import engine, gpu
    led = tmp_path / "ledger"
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(led))
    monkeypatch.setattr(gpu, "_ram", lambda: (10e9, 16e9))             # (10 GB free: the replay's limit)
    before = engine._host_available()
    code = ("import os, sys, time; os.environ['CELERIS_HOST_LEDGER'] = sys.argv[1]; "
            "from celeris import hostmem; hostmem.reserve(6e9, 'movie chain'); print('held', flush=True); time.sleep(60)")
    env = dict(os.environ, PYTHONPATH=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    chain = subprocess.Popen([sys.executable, "-c", code, str(led)], env=env, stdout=subprocess.PIPE, text=True)
    try:
        assert chain.stdout.readline().strip() == "held"
        after = engine._host_available()
        assert before - after > 5.5e9, (before, after)                  # (6 GB less what it holds already)
        n, reserve, store = 50_000, engine.HOST_OWN_2D_B, 3e9
        b0 = engine.packed_host_budget(n, before, reserve)
        b1 = engine.packed_host_budget(n, after, reserve)
        assert b1 < b0 and b1 < store <= b0                              # (the store fitted, now it does not)
        assert engine.square_store_place(store, 0.6 * before, pin=False) == "pageable"
        assert engine.square_store_place(store, 0.6 * after, pin=False) == "disk"   # (spilled to disk, not refused)
    finally:
        chain.kill()
        chain.wait()


def test_jobs_let_start_or_just_started_count_against_the_free_memory(tmp_path, monkeypatch):
    """Replay 11: 2D and ab initio, both killed for memory, were started again in one tick on the same "4.9 GB free"
    and killed together; an ab initio started 10 s after the chain, before it had loaded. What a tick lets start, and
    what a job queued or started less than SETTLE_S ago will still take, count against the free memory."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="paused")
    monkeypatch.setattr(hostmem, "available", lambda: 5e9)
    t = L._Tick(p, lambda *a: None)
    assert L._mem_down(t, "Class2D") is None                      # 5 GB free: 2D may start ...
    why = L._mem_down(t, "InitialModel")                          # ... and ab initio not beside it in the same tick
    assert why and "2.5 GB of host memory free" in why and "1 GB to spare" in why, why
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "queued", {})                                # 2D queued (a tick later): its need still counts
    L.set_stage(p, "class2d", job=c2.id, state="running")
    t = L._Tick(p, lambda *a: None)
    assert L._mem_down(t, "InitialModel") and L._mem_down(t, "Class2D") is None   # (not against itself)
    _chain_runs(p, c2)                                            # minutes in: what it holds is in the usage
    t = L._Tick(p, lambda *a: None)
    assert L._mem_down(t, "InitialModel") is None
    _chain_runs(p, mc, pk, ex)
    p.update_params(p.job(mc.id), run_started=time.time() - 10)   # the chain started 10 s ago: its need counts
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="running")
    t = L._Tick(p, lambda *a: None)
    assert L._mem_down(t, "InitialModel"), L._starting_gb(t)


# ------------------------------------------------------------------------- memory, restarts, decoding
def test_a_2d_killed_for_memory_after_the_last_particles_is_started_again(tmp_path, monkeypatch):
    """Continuous 2D killed (out of memory) once every particle had come read "has classified all ...:
    again when more come" for ever - none would come; its last round, and the refinement's after it, never came. Once
    the collection is over and its input done, it is started again (memory permitting) to end."""
    from celeris import hostmem
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(hostmem, "available", lambda: 50e9)
    n = int(p.summary_of(ex).get("particles") or 0) or 120
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True, live_extracted=n), [ex], "live")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    p.write_summary(p.job(c2.id), dict(live=dict(state="classifying", round=2, extracted=10 ** 6)))
    _fail(p, c2, "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9)")
    with open(p.job(c2.id).log_path, "a", encoding="utf-8") as f:
        f.write("ran\n")
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="paused")
    L.tick(p)                                                     # the collection goes on: it waits for particles
    assert p.job(c2.id).status == "failed"
    assert "again when more come" in {s["stage"]: s for s in L.status(p)["stages"]}["class2d"]["why"]
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)   # over, its input done: none will come
    L.tick(p)
    assert p.job(c2.id).status == "queued", L.status(p)


def test_a_chain_given_up_holds_back_nothing(tmp_path, monkeypatch):
    """A movie chain killed for memory and then given up (failures in a row, or the stage paused) still read
    as "runs again first": every new 2D / ab initio / refinement waited for ever and the dashboard held its memory in
    the ledger. Now only a chain that will be started again holds anything back."""
    from celeris import hostmem
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path / "ledger"))
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._make_live(p, "motion", p.job(mc.id))
    _fail(p, mc, "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9)")
    p.update_params(p.job(mc.id), oom_peak_gb=6.0)
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)
    L.tick(p)
    t = L._Tick(p, lambda *a: None)
    assert L._chain_down(t) and L._mem_down(t, "Class2D")
    assert p.root in L._chain_held                                # (its peak held for it)
    d = L.load(p)
    d["stages"]["motion"]["gave_up"] = f"{p.job(mc.id).name} failed 4 times in a row, not started again: ..."
    L.save(p, d)
    t = L._Tick(p, lambda *a: None)
    assert L._chain_down(t) is None
    L._hold_chain(t)
    assert p.root not in L._chain_held                            # (released)
    d["stages"]["motion"]["gave_up"] = None
    d["stages"]["motion"]["state"] = "paused"                     # paused by the user: the same
    L.save(p, d)
    assert L._chain_down(L._Tick(p, lambda *a: None)) is None


def test_a_job_with_a_ledger_reservation_is_not_counted_twice(tmp_path, monkeypatch):
    """A job started less than SETTLE_S ago counted its need in _starting_gb although its own reservation
    was in the host ledger already (hostmem.available subtracts it): the chain's 6 GB twice for two minutes."""
    import os
    from celeris import hostmem
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path / "ledger"))
    # the job's process is this one (its reservation below must be the job's): what it holds is set to nothing, not
    # read - after the other tests of a list it held more than the 2D's 2.5 GB, and "just started" counted 0
    monkeypatch.setattr(hostmem, "_resident", lambda pid: 0)
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    p.set_status(p.job(c2.id), "running", {})
    p.update_params(p.job(c2.id), run_started=time.time() - 10, run_pid=os.getpid())
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="paused")
    t = L._Tick(p, lambda *a: None)
    before = L._starting_gb(t)
    assert before > 0                                             # (just started, nothing reserved yet: counted)
    tok = hostmem.reserve(3e9, "2D store")
    try:
        assert L._starting_gb(L._Tick(p, lambda *a: None)) == 0   # (its reservation stands for it)
    finally:
        hostmem.release(tok)


def test_the_host_ledger_without_proc(tmp_path, monkeypatch):
    """On macOS (the GPU ledger, and so this one, is on; there is no /proc) every record's start was None, so
    a dead process's reservation was never removed and counted whole against every other job - Live's memory gate
    would wait for ever. Without /proc a record lives while its process does (signal 0), resident memory from ps."""
    import os
    import subprocess
    import sys
    from celeris import hostmem
    if os.name != "posix":
        pytest.skip("POSIX")
    d = tmp_path / "ledger"
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(d))
    monkeypatch.setattr(hostmem, "_PROC", False)
    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    tok = hostmem.reserve(2e9, "mine")
    hostmem._write(str(d), dict(pid=dead.pid, start="alive", token="x", bytes=int(5e9), what="gone", t=time.time()))
    try:
        recs = hostmem._records(str(d))
        assert [r["what"] for r in recs] == ["mine"], recs        # (the dead one's record removed)
        assert hostmem._resident(os.getpid()) > 1e6                # (ps)
    finally:
        hostmem.release(tok)


def test_a_movie_whose_later_frames_do_not_fit_a_byte_is_estimated_wide(tmp_path):
    """The decoded size of a movie was judged on its first frame only; a movie whose later counts pass 255
    decodes in its stored dtype (twice the memory) under a reservation for uint8."""
    import numpy as np
    tifffile = pytest.importorskip("tifffile")
    from celeris import pipeline as pl
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    path = str(p.movies(imp)["path"].iloc[0])
    a = np.zeros((6, 32, 48), np.uint16)
    a[0] = 7
    a[-1, 3, 3] = 300
    tifffile.imwrite(path, a)
    pl._movie_size.pop(mc.path, None)
    assert pl._movie_bytes(p, p.job(mc.id)) == a.nbytes
    a[-1, 3, 3] = 200
    tifffile.imwrite(path, a)
    pl._movie_size.pop(mc.path, None)
    assert pl._movie_bytes(p, p.job(mc.id)) == a.size


def test_the_gain_estimate_reads_two_movies_on_a_16_gb_machine(monkeypatch):
    """One movie at a time below 32 GB of host memory slowed 16 - 32 GB workstations with room for two; now
    below 16 GB (a 10 GB limit), with < 4 GB free, or after an out-of-memory kill."""
    from celeris import gainest, gpu, hostmem
    monkeypatch.setattr(hostmem, "available", lambda: 20e9)
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (20e9, 24e9))
    assert gainest.read_workers({}) == 2
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (8e9, 10.45e9))
    assert gainest.read_workers({}) == 1
    monkeypatch.setattr(gpu, "_ram", lambda cgroup=True: (20e9, 24e9))
    assert gainest.read_workers(dict(oom_shrink=1)) == 1


def test_compact_tiff_decoding_without_a_file_handle_lock(tmp_path, monkeypatch):
    """Pages are decoded on threads under the file handle's lock (FileHandle.set_lock, as tifffile's own
    maxworkers); a tifffile without set_lock decodes them one at a time - the same frames either way."""
    import numpy as np
    tifffile = pytest.importorskip("tifffile")
    from celeris import movieio
    a = np.random.default_rng(3).integers(0, 90, (8, 40, 56)).astype(np.uint16)
    f = str(tmp_path / "m.tif")
    tifffile.imwrite(f, a, compression="zlib")
    monkeypatch.delattr(tifffile.FileHandle, "set_lock")
    with tifffile.TiffFile(f) as tf:
        out = movieio.tiff_into(tf, lambda s, d: np.zeros(s, d), 4)
    assert out.dtype == np.uint8 and np.array_equal(out, a)


@pytest.mark.parametrize("pick_status,error", [("cancelled", "database is locked"),
                                               ("finished", "database is locked"), ("finished", "bad settings")])
def test_failed_extract_beyond_gap_keeps_output_without_restart(tmp_path, pick_status, error):
    from celeris import pipeline
    from test_live_swaps import _chain, _mic, _project

    p, _, mc, _, rng = _project(tmp_path)
    for mid in p.movies()["id"]:
        _mic(p, mc, mid)
    pk, ex = _chain(p, mc, rng)
    p.set_status(mc, "finished")
    L.set_stage(p, "extract", job=ex.id, state="running")
    batch = scheduler.queue_job(p, "Class2D", dict(particles=ex.id), dict(n_classes=2))
    _fail(p, ex, error)
    p.set_status(pk, pick_status)
    assert pipeline.input_done(p.job(pk.id)) == (pick_status == "finished")
    for _ in range(3):
        L.tick(p)
    assert p.job(pk.id).status == pick_status
    assert p.job(ex.id).status == "failed"  # no worker waiting for an external Pick to finish
    assert scheduler.input_status(p)[ex.id] == "finished"
    assert scheduler.next_job(p).id == batch.id


def test_a_gear_refinement_that_cannot_be_made_queues_no_reextraction(tmp_path, monkeypatch):
    """The ⚙ refinement becoming the continuous one with a re-extraction box, but the new Refine3D refused (the lane
    removed): no full-size Extract is queued before the refusal - one more was queued at every tick."""
    from test_live_gate import _round
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True), [ex], "live")
    p.set_status(c2, "running", {})
    _round(p, c2, 1)
    s1 = _choice(p, c2, [1, 2], 1)
    ab = p.new_job("InitialModel", dict(class2d=s1.id, sym="C1"), [s1], "ab")
    p.set_status(ab, "finished", {})
    old = p.new_job("Refine3D", dict(sym="C1", live=True, live_select=s1.id, particles=s1.id, poses=ab.id,
                                     reference=ab.id, live_round=dict(select=s1.id, particles=s1.id, n=120)),
                    [s1, ab], "live")
    p.set_status(old, "running", dict(resolution_a=6.0))
    L.set_stage(p, "class2d", job=c2.id, state="running")
    L.set_stage(p, "abinitio", job=ab.id, state="running")
    L.set_stage(p, "refine", job=old.id, state="running", options=dict(min_particles=10))
    _round(p, c2, 2)                                          # (no `best`: a continuous job never finishes while
    s2 = _choice(p, c2, [1, 2], 2, carried_from=s1.id)         # the session runs - the replaced one is the start)
    L.set_stage(p, "select", job=s2.id, state="running", options=dict(rule="hand"))
    mine = scheduler.queue_job(p, "Refine3D", dict(particles=s1.id, poses=ab.id, reference=ab.id), dict(sym="D2"))
    monkeypatch.setattr(scheduler, "stop", lambda project, j, **kw: project.set_status(   # (its results kept)
        project.job(j.id), "cancelled", dict(project.summary_of(project.job(j.id)), error="stopped by the session")))
    L.set_stage(p, "refine", job=mine.id, options=dict(reextract_box_a=300.0))
    made = []
    monkeypatch.setattr(L.refine, "_reextract", lambda t, sel, box: made.append(sel.id) or sel)

    def refuse(*a, **k):
        raise ValueError("lane 'gone' is not configured")
    monkeypatch.setattr(L.jobs, "_can_make", refuse)
    monkeypatch.setattr(L.jobs, "_make", refuse)
    for _ in range(3):
        try:
            L.tick(p)
        except ValueError:
            pass
    assert made == [], made


def test_the_memory_held_for_a_killed_chain_goes_back_where_its_wait_ends(tmp_path, monkeypatch):
    """The dashboard holds a killed movie chain's peak in the host ledger until the chain runs again. It was given back
    only by a later tick of that project: started again, the chain's process sized itself around a hold kept for it;
    the stage stopped, the memory stayed held until the next tick; the project closed (no tick any more), for as long
    as the dashboard ran. It goes back when the chain's process is started, when its stage is stopped or paused, and
    for every project a pass of the ticks does not tick."""
    import subprocess
    import sys
    import threading
    from celeris import hostmem, webapp
    from celeris.project import Project
    monkeypatch.setenv("CELERIS_HOST_LEDGER", str(tmp_path / "ledger"))
    # The dashboard whose start of the chain is checked at the end (launch_served): made on the project while it is
    # still empty, its loops ended at once - they act on the project otherwise. Its queue started the killed chain
    # (queued again by the ticks below) with the real scheduler.start: on a loaded machine its first pass (3 s after it
    # was made) came before stop_background, whose 10 s do not wait for a pass to end, and the next tick held nothing
    # for a chain that ran. scheduler.start refuses until the test's own: its loops start nothing.
    refused = []

    from pathlib import Path
    start = scheduler.start
    def no_start(prj, j, hold=None, **kw):
        if Path(prj.root) != tmp_path / "prj":                    # (an earlier test's dashboard, its own project)
            return start(prj, j, hold=hold, **kw)
        refused.append(j.name)
        if hold is not None:                                      # (the GPU slots the queue took for it)
            hold.release()
        raise RuntimeError("this test starts no job from the dashboard's loops")
    monkeypatch.setattr(scheduler, "start", no_start)
    Project(str(tmp_path / "prj"))
    app = webapp.create(str(tmp_path / "web"), project_dir=str(tmp_path / "prj"))
    webapp.stop_background()
    app.state.stop_loops(60)                                      # (every loop of it ended, not only within 10 s)
    for th in [x for x in threading.enumerate() if x.name in ("live-session", "project-queue")]:
        th.join(60)                                               # (an earlier test's dashboard too: a pass of its
    assert not refused, refused                                   # ticks gives back every hold of a project it did
    left = [x.name for x in threading.enumerate() if x.name in ("live-session", "project-queue")]   # not tick)
    assert not left, f"a dashboard's loops still run (an earlier test's?): {left}"

    p, imp, mc, pk, ex, folder = _session(tmp_path)
    L._make_live(p, "motion", p.job(mc.id))
    _fail(p, mc, "out of memory: the kernel's out-of-memory killer ended the job's process (exit code -9)")
    p.update_params(p.job(mc.id), oom_peak_gb=6.0)
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)

    def held():
        L.tick(p)
        assert p.root in L._chain_held
        return L._chain_held[p.root]
    tok = held()
    assert tok in hostmem._mine
    L.set_stage(p, "motion", state="paused")                      # the stage paused: nothing comes back by itself
    assert p.root not in L._chain_held and tok not in hostmem._mine
    L.set_stage(p, "motion", state="running")
    tok = held()
    L.chain_holds_only({"/another/project"})                      # a pass of the ticks without this project
    assert p.root not in L._chain_held and tok not in hostmem._mine
    tok = held()
    procs = []

    def start(prj, j, **kw):
        assert p.root in L._chain_held                            # (held until its process exists)
        procs.append(subprocess.Popen([sys.executable, "-c", "pass"]))
        prj.set_status(prj.job(j.id), "running", pid=procs[-1].pid)
        return procs[-1]
    monkeypatch.setattr(scheduler, "start", start)
    p.set_status(p.job(mc.id), "queued")
    th = app.state.launch_served(p, p.job(mc.id), device="cpu", kind="cpu")
    assert procs and p.root not in L._chain_held and tok not in hostmem._mine
    th.join(60)


def test_a_failure_stamped_before_the_play_by_a_clock_stepped_back_is_after_it(tmp_path, monkeypatch):
    """WSL steps the wall clock back 1.4 - 2.1 s about every 30 s. A movie job that failed a moment after its stage's
    ▶ could carry an end stamp below the ▶'s: the failure read as one the user had seen - not counted, not started
    again, the chain not "down" after an out-of-memory kill (the file's flaky tests). The stage records the end its job
    had at the ▶ (seen_end) and a failure is "since the ▶" when the job's end is another one, whatever the clock did."""
    from celeris import hostmem
    monkeypatch.setattr(hostmem, "available", lambda: 1e9)
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    s = L.load(p)["stages"]["motion"]
    t_play = float(s["resumed"])
    p.update_params(p.job(mc.id), run_started=t_play - 5)
    p.set_status(p.job(mc.id), "failed", {"error": "out of memory: the kernel's out-of-memory killer ended the job's "
                                                   "process (exit code -9)"})
    p.update_params(p.job(mc.id), run_finished=t_play - 1.5)      # its end after the ▶, by a clock stepped back since
    t = L._Tick(p, lambda *a: None)
    L._retry(t, "motion", p.job(mc.id))                           # a kill after the ▶: its wait for memory starts
    assert (t.st["motion"].get("oom") or {}).get("job") == mc.id
    assert s["seen_end"][0] == mc.id and L._ended_since(p, p.job(mc.id), s)
    L.set_stage(p, "motion", state="running")                     # ▶ again: that failure is seen now
    s = L.load(p)["stages"]["motion"]
    assert s["seen_end"] == [mc.id, t_play - 1.5] and not L._ended_since(p, p.job(mc.id), s)
    other = p.job(pk.id)                                          # a job the stage did not have at its ▶: by the times
    assert L._ended_since(p, other, dict(s, seen_end=[mc.id, None], resumed=0.0))


def test_a_failure_without_an_end_stamp_is_judged_by_the_times(tmp_path):
    """A cluster run's end read from its node is written straight into the catalog, with no run_finished: the stage's
    recorded end (seen_end) cannot tell it, and it was read as seen by the user (not counted, retried for ever).
    Without a stamp the times decide, as before seen_end."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    s = L.load(p)["stages"]["motion"]
    assert s["seen_end"][0] == mc.id and not (mc.params.get("run_finished") or mc.params.get("ended_at"))
    with p._db() as c:                                               # (as cluster ingestion writes a node's failure)
        c.execute("UPDATE jobs SET status='failed', updated=? WHERE id=?", (time.time() + 5, mc.id))
    assert L._ended_since(p, p.job(mc.id), s)


def test_a_tick_does_not_write_over_a_play_pressed_meanwhile(tmp_path):
    """A tick that read the stage before a ▶ decided a pause (and its fails / seen_end) on that read. It knew a ▶
    since only by a later ▶ stamp - two ▶ after a clock step can carry the same stamp, and the pause stood. The
    presses are counted; with a job made by the tick, its recorded end is set as well (a failure after a clock step
    is told by the end, not the times)."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    t = L._Tick(p, lambda *a: None)
    L.set_stage(p, "motion", state="running")                       # ▶ while the tick runs
    with L._locked(p):                                               # (its stamp as the one the tick read: a tie)
        d = L.load(p)
        d["stages"]["motion"]["resumed"] = t.resumed0["motion"]
        L.save(p, d)
    t.set("motion", state="paused", auto_paused=True, fails=2, seen_end=[mc.id, 123.0])
    t.flush()
    s = L.load(p)["stages"]["motion"]
    assert s["state"] == "running" and not s.get("fails") and s["seen_end"] != [mc.id, 123.0], s
    t = L._Tick(p, lambda *a: None)                                  # a job the tick makes for the stage
    new = p.new_job("MotionCtf", dict(mc.params), [], "again")
    t.use("motion", new)
    assert L.load(p)["stages"]["motion"]["seen_end"] == [new.id, None]


def test_the_chain_hold_is_not_made_again_after_a_pause(tmp_path, monkeypatch):
    """The tick found the movie chain down (killed for memory) and held its memory; a Pause pressed after the tick read
    the stages released the hold, and the tick then made it again from its older read - held until a later tick."""
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    t = L._Tick(p, lambda *a: None)
    t.st["motion"]["oom"] = dict(job=mc.id, at=1.0, n=1, peak=0.5)
    monkeypatch.setattr(L.jobs, "_chain_down", lambda t: "the movie chain was killed for memory")
    for k in L.MOVIE_STAGES:
        L.set_stage(p, k, state="paused")                           # (pressed after the tick read the stages)
    try:
        L._hold_chain(t)
        assert p.root not in L._chain_held
    finally:
        L.release_chain_hold(p.root)


def test_a_kill_without_out_of_memory_evidence_is_said_as_a_signal(tmp_path, monkeypatch):
    """A 2D job stopped by kill -9 with 475 GB free is not reported "started again after an out-of-memory kill
    (475.0 GB free)" - not every SIGKILL is the kernel's. The error says out of memory only when
    the out-of-memory kill count went up while it ran (oomguard.explain); else "ended by a signal", and the session
    starts it again as a failure in a row, with no out-of-memory record or wait."""
    from celeris import hostmem, oomguard
    monkeypatch.setattr(oomguard, "kills", lambda: 5)
    none, some = oomguard.explain(-9, 5), oomguard.explain(-9, 4)            # (count the same / up while it ran)
    sig, oom = oomguard.process_end(-9, none, 5), oomguard.process_end(-9, some, 4)
    assert "ended by a signal" in sig and "from outside" in sig, sig
    assert not oomguard.killed_for_memory(sig) and oomguard.killed_by_signal(sig)
    assert "out-of-memory killer" in oom and oomguard.killed_for_memory(oom)
    assert "cannot be read" in oomguard.process_end(-9, None, None)          # (no count before it: not "from outside")
    s137 = oomguard.process_end(137, None, 5)
    assert s137.startswith("the job's process was ended by a signal") and L._transient(s137)
    assert oomguard.process_end(1, None) == "the job's process ended (exit code 1)"
    assert L._transient(sig)
    assert not oomguard.killed_for_memory("lost: its process stopped writing its heartbeat (killed, out of memory, "
                                          "out of time or the node restarted)")   # (memory named as a possibility)
    p, imp, mc, pk, ex, folder = _session(tmp_path)
    monkeypatch.setattr(hostmem, "available", lambda: 475e9)
    n = int(p.summary_of(ex).get("particles") or 0) or 120
    c2 = p.new_job("Class2D", dict(particles=ex.id, live=True, stream=True, live_extracted=n), [ex], "live")
    L.set_stage(p, "class2d", job=c2.id, state="running")
    p.write_summary(p.job(c2.id), dict(live=dict(state="classifying", round=2, extracted=10 ** 6)))
    _fail(p, c2, sig + ": [2d] round 2")
    with open(p.job(c2.id).log_path, "a", encoding="utf-8") as f:
        f.write("ran\n")
    for k in ("motion", "pick", "extract"):
        L.set_stage(p, k, state="paused")
    monkeypatch.setattr(L.select, "_collection_over", lambda t: True)
    did = L.tick(p)
    assert p.job(c2.id).status == "queued", did
    assert not [e for e in did if "out-of-memory" in e or "lack of memory" in e], did
    st = L.load(p)["stages"]["class2d"]
    assert not st.get("oom") and st.get("fails") == 1, st
