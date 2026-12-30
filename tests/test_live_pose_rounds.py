# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Live nodes that need particles with their poses from the Refine stage (3D classes, a local refinement) and the
switch "Run during collection" (livebranch.py: trigger during_collection, _pose_round). Off - the default - they wait
for the finished refinement, as before. On, they run on the continuous refinement's best round so far, kept as a job
of its own that the refinement never rewrites (a pose round: an ImportParticles job holding the round's particle
table, no images), under the node's conditions and the one-GPU-round chain, and once on the finished refinement
(not when a round already took the round that ended as its best). CPU, a replayed collection.

    pytest -q tests/test_live_pose_rounds.py
"""
import os

import numpy as np
import pytest

from celeris import jobgraph, livebranch as B, livesession as L
from celeris.tables import ShardedTable
from test_livebranch import _live_refine, _rounds, _session, _set_round


def _poses(p, rf, sel, b, n=None, **rec):
    """Round b's particle table in the refinement's kept best round (data/NNN/live/best/particles) with the round's
    record, as jobs_refine3d._keep_round leaves them: every pose angle is the round number. rec: more of the record
    (began: when the round started - as the refinement writes it, the newest stack's time in the catalog then,
    unless given)."""
    import json
    from celeris.importparticles import images_time
    rec = dict(dict(began=images_time(p, sel)), **rec)
    from celeris.jobs_refine3d import ROUND_MARK
    ex = p.table(p.job(int(sel.params["source"])), "particles").read(["uid"])
    o = np.argsort(ex["uid"])
    uid = np.sort(np.asarray(p.selected_uids(sel), np.int64))[:n]
    mov = np.asarray(ex["movie"], np.int64)[o][np.searchsorted(np.asarray(ex["uid"], np.int64)[o], uid)]
    best = os.path.join(rf.data_path, "live", "best")
    cols = dict(uid=uid, half=(np.arange(len(uid)) % 2).astype(np.uint8), used=np.ones(len(uid), bool),
                **{k: np.full(len(uid), float(b), np.float32) for k in ("rot", "tilt", "psi", "shift_x_a", "shift_y_a")})
    ShardedTable(os.path.join(best, "particles")).write(cols, mov)
    with open(os.path.join(best, ROUND_MARK + ".json"), "w") as fh:
        json.dump(dict(rec=dict(round=b, source=sel.id, select=sel.id, **rec), summ={}), fh)
    return uid


def _refine(p, s, b=1, res=7.0):
    """A running continuous refinement (round b its best) on a selection of the extraction: (refinement, selection)."""
    sel = p.select(s["ex"], p.table(s["ex"], "particles").read(["uid"])["uid"], label="sel")
    rf = _live_refine(p, s, b, res)
    p.update_params(p.job(rf.id), particles=sel.id)
    _poses(p, rf, sel, b)
    return p.job(rf.id), sel


def _round(p, rf, sel, b, res):
    _set_round(p, rf, b, res)
    _poses(p, rf, sel, b)


def _class3d(p, rf, trigger=None, label=""):
    d = jobgraph.add_draft(p, "Class3D", {"particles": str(rf.id), "poses": str(rf.id)}, {"n_classes": 2}, label=label)
    return B.add(p, d["id"], trigger)["id"]


def _pose_jobs(p):
    return sorted(int(i) for i in p.jobs("ImportParticles")["id"])


def _finish(p, jid):
    p.set_status(p.job(jid), "finished", {})


def test_the_switch_is_a_trigger_setting_off_by_default():
    assert B.TRIGGER["during_collection"] is False
    for t in ("Class3D", "LocalRefine", "CtfRefine", "HeteroRefine", "DensityModify"):
        assert B.default_trigger(t)["during_collection"] is False, t
    tr = B.coerce_trigger(dict(mode="after", during_collection=True))
    assert tr["during_collection"] is True and B.trigger_text(tr).endswith("· during the collection too")
    assert "during" not in B.trigger_text(B.coerce_trigger(dict(mode="after")))
    with pytest.raises(ValueError):
        B.coerce_trigger(dict(during_collection="yes"))


def test_which_nodes_take_the_switch():
    on = {"stage": "refine"}
    for t in ("Class3D", "LocalRefine", "HeteroRefine"):
        assert B.pose_refusal(t, dict(particles=on, poses=on)) is None, t
        assert B.pose_refusal(t, dict(particles=on)) is None, t
    assert "half maps as one job" in B.pose_refusal("CtfRefine", dict(refine=on))
    assert "half maps as one job" in B.pose_refusal("Polish", dict(refine=on))
    assert "takes no particles with poses" in B.pose_refusal("DensityModify", dict(maps=on))
    assert "takes no particles with poses" in B.pose_refusal("Class3D", dict(particles={"stage": "extract"},
                                                                              poses={"job": "7"}))
    # particles that hold poses are the job's poses too: a job whose poses input takes no kept round is refused
    # although that input is wired elsewhere (the job's make would refuse every round)
    assert "its poses are not ones it works on" in B.pose_refusal("Subtract", dict(particles=on, poses={"job": "7"}))
    assert B.pose_refusal("Subtract", dict(particles=on, poses=on)) is not None


def test_off_the_node_waits_for_the_finished_refinement_as_before(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after"))
    assert B.branches(p)[a]["inputs"] == {"particles": {"stage": "refine"}, "poses": {"stage": "refine"}}
    assert B.branches(p)[a]["trigger"]["during_collection"] is False
    dm = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]   # (a map node beside it)
    for b, res in ((1, 7.0), (2, 6.0), (3, 5.0)):
        _round(p, rf, sel, b, res)
        L.tick(p)
        assert _rounds(p, a, "Class3D") == [] and "waiting for a finished Refine" in B.branches(p)[a]["why"]
        for r in _rounds(p, dm, "DensityModify"):
            _finish(p, r)
    assert len(_rounds(p, dm, "DensityModify")) == 3                # (map rounds: as before)
    assert _pose_jobs(p) == [] and "pose_rounds" not in L.load(p)   # no pose round kept when no node asks for one
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    (r,) = _rounds(p, a, "Class3D")
    assert int(p.job(r).params["poses"]) == rf.id                   # (stored: its images' job and the poses job)
    assert int(p.job(r).params["particles"]) == sel.id
    assert p.job(r).params.get("reference") in (None, "", 0, rf.id)   # (the finished refinement's own map)
    _finish(p, r)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r] and _pose_jobs(p) == []


def test_on_the_node_runs_on_the_best_round_and_again_on_the_finished_refinement(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    uid = np.sort(np.asarray(p.selected_uids(sel), np.int64))
    a = _class3d(p, rf, dict(mode="after", during_collection=True, min_gain_a=0.5, max_rounds=3))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    j1 = p.job(r1)
    q1 = p.job(int(j1.params["poses"]))
    assert int(j1.params["particles"]) == sel.id                    # (stored: the images' job; the poses: the round)
    assert q1.type == "ImportParticles" and q1.status == "finished" and q1.params["live_pose_round"] == f"{rf.id}:1"
    assert int(q1.params["particles"]) == sel.id                    # the images: the round's particle job
    assert L.load(p)["pose_rounds"] == {f"{rf.id}:1": q1.id}
    sm = p.summary_of(q1)
    assert sm["particles"] == len(uid) and sm["poses"] is True and sm["half_sets"] is True
    assert not os.path.isdir(os.path.join(rf.data_path, "live", "pose_r01"))   # (no staging copy left)
    assert not os.path.isdir(os.path.join(q1.data_path, "Particles"))          # the table only: no images
    from celeris.jobinputs import holds, images_of, poses_of
    assert "poses" in holds(p, q1) and poses_of(p, q1).id == q1.id and images_of(p, q1).id == sel.id
    from celeris import importinfo
    info = importinfo.of(p, q1)                                     # its page says what it is (not "from a file")
    assert info["kind"] == "pose_round" and "round 1 of" in info["lead"] and info["made"][0]["name"] == sel.name
    m1 = p.job(int(j1.params["reference"]))                         # the same round's map, as a map job
    assert m1.type == "ImportMap" and m1.params["live_map_round"] == f"{rf.id}:1"
    assert j1.params["live_pose"] == f"{rf.id}:r1" and int(j1.params["live_pose_job"]) == q1.id
    # the refinement moves on: the node's input stays the round it took
    _finish(p, r1)
    _round(p, rf, sel, 2, 6.0)
    t1 = p.table(q1, "particles").read()
    assert np.array_equal(np.sort(t1["uid"]), uid) and set(np.unique(t1["rot"])) == {1.0}
    L.tick(p)
    r1_, r2 = _rounds(p, a, "Class3D")
    q2 = p.job(int(p.job(r2).params["poses"]))
    assert r1_ == r1 and q2.id != q1.id and q2.params["live_pose_round"] == f"{rf.id}:2"
    assert set(np.unique(p.table(q2, "particles").read()["rot"])) == {2.0}
    assert set(np.unique(p.table(q1, "particles").read()["rot"])) == {1.0}
    assert int(p.job(r1).params["poses"]) == q1.id
    # its conditions hold: a round that gained too little is skipped, and no pose round is kept for it
    _finish(p, r2)
    _round(p, rf, sel, 3, 5.9)
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 2 and "skipped round 3" in B.branches(p)[a]["why"]
    assert _pose_jobs(p) == [q1.id, q2.id]
    _round(p, rf, sel, 4, 5.0)
    L.tick(p)
    r3 = _rounds(p, a, "Class3D")[-1]
    assert len(_rounds(p, a, "Class3D")) == 3 and len(_pose_jobs(p)) == 3
    _finish(p, r3)
    _round(p, rf, sel, 5, 4.0)                                      # max_rounds 3: no more during the collection
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 3 and "has run its 3 rounds" in B.branches(p)[a]["why"]
    assert len(_pose_jobs(p)) == 3
    # the refinement finished: once more on it, whatever the trigger says - the final answer comes from it
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    rounds = _rounds(p, a, "Class3D")
    assert len(rounds) == 4
    last = p.job(rounds[-1])
    assert int(last.params["particles"]) == sel.id and int(last.params["poses"]) == rf.id
    assert last.params.get("reference") in (None, "", 0, rf.id)     # (its own map: no map round)
    assert last.params["live_final"] == f"{rf.id}:r5" and "live_pose" not in last.params and len(_pose_jobs(p)) == 3
    _finish(p, rounds[-1])
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 4                        # (once)


def test_the_finished_refinement_is_not_run_when_a_round_took_the_round_that_ended_as_its_best(tmp_path):
    """The round a node took during the collection stays the refinement's best to its end: the same poses, so no
    second classification of them. When that round was stopped before it ran, the finished refinement is run."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    b2 = _class3d(p, rf, dict(mode="after", during_collection=True), label="second")
    L.configure(p, rounds="parallel")
    L.tick(p)
    (r1,), (q1,) = _rounds(p, a, "Class3D"), _rounds(p, b2, "Class3D")
    _finish(p, r1)
    B.set_state(p, b2, "stopped")                                   # (its round on round 1 cancelled before it ran)
    assert p.job(q1).status == "cancelled"
    B.set_state(p, b2, "running")
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))        # round 1 ended as the best
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1]
    q = _rounds(p, b2, "Class3D")
    assert len(q) == 2 and int(p.job(q[1]).params["poses"]) == rf.id and p.job(q[1]).params["live_final"] == f"{rf.id}:r1"
    _finish(p, q[1])
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1] and _rounds(p, b2, "Class3D") == q


def _to_the_final_round(tmp_path, trigger=None):
    """A node that ran on round 1 during the collection, the refinement finished with round 2 its best, the round on
    the finished refinement queued: (project, session, refinement, node, [round 1's job, the final one])."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(dict(mode="after", during_collection=True, max_rounds=1), **(trigger or {})))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    _finish(p, r1)
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1]
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    before = L.load(p)
    L.tick(p)
    r = _rounds(p, a, "Class3D")
    assert len(r) == 2 and p.job(r[1]).params["live_final"] == f"{rf.id}:r2"
    return p, s, rf, a, r, before


def test_the_final_round_stopped_with_the_node_is_made_again_when_it_starts(tmp_path):
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    B.set_all(p, "stopped")                                         # Stop all: the queued final round cancelled
    assert p.job(r[1]).status == "cancelled"
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r
    B.set_all(p, "running")
    L.tick(p)
    r3 = _rounds(p, a, "Class3D")
    assert len(r3) == 3 and int(p.job(r3[2]).params["poses"]) == rf.id
    _finish(p, r3[2])
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r3                            # (once)


def test_the_final_round_deleted_is_made_again_and_one_the_user_stops_is_not(tmp_path):
    """Stopped on its page: the node pauses and says so (not queued again at once); ▶ makes that round again. A
    final round deleted is made again."""
    from celeris import scheduler
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    scheduler.cancel(p, r[1])                                       # the user stops the job itself
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r and B.branches(p)[a]["state"] == "paused"
    B.set_state(p, a, "running")                                    # ▶: that round again
    L.tick(p)
    r3 = _rounds(p, a, "Class3D")
    assert len(r3) == 3 and r3[:2] == r and int(p.job(r3[2]).params["poses"]) == rf.id
    p.delete_job(r3[2], force=True)                                 # the job gone: made again
    L.tick(p)
    r4 = _rounds(p, a, "Class3D")
    assert len(r4) == 3 and r4[2] not in r3 and int(p.job(r4[2]).params["poses"]) == rf.id


def test_the_final_round_is_not_made_twice_after_a_crash_before_the_record(tmp_path):
    p, s, rf, a, r, before = _to_the_final_round(tmp_path)
    L.save(p, before)                                               # the crash: the job queued, live.json not written
    assert B.branches(p)[a]["jobs"] == r[:1]
    L.tick(p)                                                       # taken back, with what it took
    assert B.branches(p)[a]["jobs"] == r and _rounds(p, a, "Class3D") == r
    assert B.branches(p)[a]["last_ver"] == p.job(r[1]).params["live_base"]["last_ver"]
    _finish(p, r[1])
    L.tick(p)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r


def test_a_finished_refinement_is_counted_as_its_file_says_now(tmp_path):
    """Inside the tick's batch a summary read while the refinement ran is kept: the round on the finished refinement
    was recorded with the round before's particle count, and the right count looked like new particles."""
    import json
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    with p.batch():
        assert p.summary_of(rf)["particles"] == 1000
        sm = dict(p.summary_of(rf), particles=2500)                 # (written by the refinement's process meanwhile)
        with open(os.path.join(rf.path, "summary.json"), "w") as fh:
            json.dump(sm, fh)
        assert B._count(p, p.job(rf.id)) == (2500, True)


def test_every_input_of_a_node_is_of_one_round(tmp_path, monkeypatch):
    """The refinement moves on between the reads of a node's inputs: the node takes one round on all of them, not
    the poses of one and the map of the next. Without the switch a node with particles from the Refine stage takes
    the finished job's map too, not the running refinement's round beside an older job's poses."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    d = jobgraph.add_draft(p, "Class3D", {"particles": str(rf.id), "poses": str(rf.id), "reference": str(rf.id)},
                           {"n_classes": 2})
    a = B.add(p, d["id"], dict(mode="after", during_collection=True))["id"]
    real, calls = B._live_round, []

    def moving(t, j):                                               # each read a round later
        calls.append(1)
        r = real(t, j)
        return dict(r, map_round=len(calls), ver=f"{j.id}:r{len(calls)}")
    monkeypatch.setattr(B, "_live_round", moving)
    now_ = B._inputs_now(L._Tick(p, print), B.branches(p)[a])
    got = {k: (v[0].get("pose_round"), v[0].get("map_round")) for k, v in now_["srcs"].items()}
    assert got == {"particles": (1, None), "poses": (1, None), "reference": (None, 1)}, got
    monkeypatch.setattr(B, "_live_round", real)
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    j1 = p.job(r1)
    assert p.job(int(j1.params["poses"])).params["live_pose_round"] == f"{rf.id}:1"
    assert p.job(int(j1.params["reference"])).params["live_map_round"] == f"{rf.id}:1"
    # without the switch: an older finished refinement and the running one
    B.set_trigger(p, a, dict(during_collection=False))
    old = p.new_job("Refine3D", dict(sym="C1", particles=sel.id), [sel], "older")
    p.set_status(old, "finished", dict(resolution_a=9.0, particles=10))
    st = L.load(p)
    st["stages"]["refine"]["prev"] = old.id
    L.save(p, st)
    now_ = B._inputs_now(L._Tick(p, print), B.branches(p)[a])
    assert {k: int(v[0]["job"].id) for k, v in now_["srcs"].items()} == dict(particles=old.id, poses=old.id,
                                                                            reference=old.id)
    assert not any(v[0].get("map_round") or v[0].get("pose_round") for v in now_["srcs"].values())


def test_a_kept_round_without_its_number_is_not_taken(tmp_path):
    """The round's folder read while it is replaced (or kept before rounds were numbered): no number to check the
    copy against, so nothing is taken - looked at again at the next tick."""
    from celeris.jobs_refine3d import ROUND_MARK
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    dm = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    os.remove(os.path.join(rf.data_path, "live", "best", ROUND_MARK))
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [] and _rounds(p, dm, "DensityModify") == []
    assert "no round number" in B.branches(p)[a]["why"] and "no round number" in B.branches(p)[dm]["why"]
    assert _pose_jobs(p) == [] and p.jobs("ImportMap").empty
    _round(p, rf, sel, 1, 7.0)
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 1


def test_a_round_starts_each_half_from_its_own_half_map(tmp_path):
    """The round kept as two jobs - its poses and its map with the half maps: a refinement on them starts each half
    set from its own half map (jobs.half_maps_start), as on the refinement itself; not with another round's map."""
    from celeris.importmap import run_import_map
    from celeris.jobs import half_maps_start
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    d = jobgraph.add_draft(p, "Refine3D", {"particles": str(rf.id), "poses": str(rf.id)}, {})
    a = B.add(p, d["id"], dict(mode="after", during_collection=True, better_than_a=0))["id"]
    L.tick(p)
    (r1,) = _rounds(p, a, "Refine3D")
    q1, m1 = (p.job(int(p.job(r1).params[k])) for k in ("poses", "reference"))
    run_import_map(p, m1, log=lambda *x, **k: None)
    got = half_maps_start(p, p.job(m1.id), q1, True, load=False)
    assert got is not None and all(os.path.isfile(x) for x in got) and got[0] != got[1]
    _finish(p, r1)
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    r2 = _rounds(p, a, "Refine3D")[-1]
    m2 = p.job(int(p.job(r2).params["reference"]))
    run_import_map(p, m2, log=lambda *x, **k: None)
    assert half_maps_start(p, p.job(m2.id), q1, True, load=False) is None      # (round 1's poses, round 2's map)
    assert half_maps_start(p, p.job(m1.id), q1, None, load=False) is None      # (no half sets asked for)


def test_a_round_of_a_refinement_without_a_helix_is_not_helical(tmp_path):
    """A kept round is an ImportParticles job, and imported poses count as found with a screw (another program's
    helical refinement): a round's poses are the refinement's - helical only when it was."""
    from celeris.jobs_refine3d import helical_origin, helical_poses
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    q1 = p.job(int(p.job(_rounds(p, a, "Class3D")[0]).params["poses"]))
    assert helical_origin(p, q1) is None and helical_poses(p, q1) is False


def test_a_round_whose_particle_images_were_made_again_is_not_run_on(tmp_path):
    """Micrographs made again during the collection (a new gain estimate) get new particle stacks: a round kept before
    holds poses of the old images. The job that would run on it is refused, a queued one is taken back, and the node
    runs on the refinement's next round; a round during which they were made again is not kept."""
    import time
    from celeris.importparticles import pose_round_refusal
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    q1 = p.job(int(p.job(r1).params["poses"]))
    assert q1.params["live_images"]["job"] == s["ex"].id and pose_round_refusal(p, q1) is None
    m = int(p.movies()["id"].iloc[0])
    tab = p.table(s["ex"], "particles").read(movies=[m])
    xy = np.stack([tab["x_a"], tab["y_a"]], 1)
    p.add_particles(p.job(s["ex"].id), m, xy, np.zeros((len(xy), 8, 8), np.float32), 4.0)   # its stack written again
    assert "made again" in pose_round_refusal(p, p.job(q1.id))
    from celeris.jobs import _posed_particles
    from celeris.importparticles import StaleRound
    with pytest.raises(StaleRound, match="made again"):
        _posed_particles(p, p.job(r1), sel, p.job(q1.id))
    L.tick(p)
    assert p.job(r1).status == "cancelled" and p.job(r1).params.get("live_replaced") is True
    assert "made again" in B.branches(p)[a]["why"] and _pose_jobs(p) == [q1.id]
    # the next round, ended before the stack was written: made again while it ran - not kept
    _set_round(p, rf, 2, 6.0)
    _poses(p, rf, sel, 2, began=time.time() - 3600.0)
    L.tick(p)
    assert _pose_jobs(p) == [q1.id] and "while it ran" in B.branches(p)[a]["why"]
    _set_round(p, rf, 3, 5.0)
    _poses(p, rf, sel, 3)                                           # (begun after it)
    L.tick(p)
    r = _rounds(p, a, "Class3D")
    assert len(r) == 2 and p.job(int(p.job(r[1]).params["poses"])).params["live_pose_round"] == f"{rf.id}:3"


def test_switching_off_takes_back_a_round_that_has_not_started(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    assert p.job(r1).status == "queued"
    B.set_trigger(p, a, dict(during_collection=False))
    assert p.job(r1).status == "cancelled" and "last_ver" not in B.branches(p)[a]
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1] and "waiting for a finished Refine" in B.branches(p)[a]["why"]
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    r = _rounds(p, a, "Class3D")
    assert len(r) == 2 and int(p.job(r[1]).params["poses"]) == rf.id


def test_a_node_with_a_reference_map_file_gets_no_map_job_beside_it(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    ref = str(tmp_path / "ref.mrc")
    p.write_mrc(ref, np.ones((16, 16, 16), np.float32), 2.0)
    d = jobgraph.add_draft(p, "Refine3D", {"particles": str(rf.id), "poses": str(rf.id)}, {"reference_map": ref})
    a = B.add(p, d["id"], dict(mode="after", during_collection=True))["id"]
    L.tick(p)
    (r1,) = _rounds(p, a, "Refine3D")
    assert p.jobs("ImportMap").empty and p.job(r1).params["reference_map"] == ref
    assert p.job(int(p.job(r1).params["poses"])).type == "ImportParticles"


def test_node_rounds_on_pose_rounds_take_one_gpu_round_at_a_time(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    b2 = _class3d(p, rf, dict(mode="after", during_collection=True), label="second")
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    assert _rounds(p, b2, "Class3D") == [] and "waits its turn" in B.branches(p)[b2]["why"]
    assert len(_pose_jobs(p)) == 1
    assert [j.id for j in B.round_waiters(L._Tick(p, print))] == [r1]   # (the refinement may give it its GPU)
    _finish(p, r1)
    L.tick(p)
    (q1,) = _rounds(p, b2, "Class3D")
    assert p.job(q1).params["poses"] == p.job(r1).params["poses"] and len(_pose_jobs(p)) == 1   # one job for both
    L.configure(p, rounds="parallel")
    _finish(p, q1)
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 2 and len(_rounds(p, b2, "Class3D")) == 2 and len(_pose_jobs(p)) == 2


def test_a_best_round_being_replaced_is_not_taken(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    _set_round(p, rf, 2, 6.0, mark=1)                               # the summary names round 2, the folder holds 1
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [] and "no longer its best" in B.branches(p)[a]["why"]
    assert _pose_jobs(p) == [] and p.jobs("ImportMap").empty
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    (r,) = _rounds(p, a, "Class3D")
    assert p.job(int(p.job(r).params["poses"])).params["live_pose_round"] == f"{rf.id}:2"


def test_a_pose_round_is_found_again_after_a_crash(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    q1 = int(p.job(r1).params["poses"])
    d = L.load(p)
    d.pop("pose_rounds")                                            # (live.json written before the crash)
    L.save(p, d)
    b2 = _class3d(p, rf, dict(mode="after", during_collection=True), label="second")
    _finish(p, r1)
    L.tick(p)
    (q,) = _rounds(p, b2, "Class3D")
    assert int(p.job(q).params["poses"]) == q1 and _pose_jobs(p) == [q1]


def test_the_switch_is_refused_where_it_cannot_apply_and_audited(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import audit, webapp
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf)
    dm = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    with pytest.raises(ValueError, match="takes no particles with poses"):
        B.set_trigger(p, dm, dict(during_collection=True))
    with pytest.raises(ValueError, match="takes no particles with poses"):
        B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"], dict(during_collection=True))
    assert B.set_trigger(p, dm, dict(during_collection=False))["trigger"]["during_collection"] is False
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=p.root))
    r = c.post("/api/project/session/branch", json={"action": "trigger", "id": dm, "trigger": {"during_collection": True}})
    assert r.status_code == 400 and "takes no particles with poses" in r.json()["detail"]
    r = c.post("/api/project/session/branch", json={"action": "trigger", "id": a, "trigger": {"during_collection": True}})
    assert r.status_code == 200, r.text
    assert B.branches(p)[a]["trigger"]["during_collection"] is True
    rows = audit.entries(p, action="live.node_changed")
    assert rows and rows[-1]["details"]["node"] == a and rows[-1]["details"]["trigger"]["during_collection"] is True


def test_the_graph_folds_pose_rounds_and_the_pages_show_the_switch(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    dm = B.add(p, jobgraph.add_draft(p, "DensityModify", {"maps": str(rf.id)})["id"])["id"]
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    stages, branches = B.graph_info(p)
    g = jobgraph.build(p.jobs(), stages=stages, branches=branches)
    assert not any(n.get("type") in ("ImportParticles", "ImportMap") for n in g["nodes"])
    assert any(e["source"] == rf.id and e["target"] == a for e in g["edges"])
    by = {n["id"]: n for n in g["nodes"]}
    assert "during_collection" in by[a]["fields"] and "during_collection" not in by[dm]["fields"]
    assert by[a]["trigger"]["during_collection"] is True and "during_types" not in g
    # a draft is offered the switch as it is wired: on the Refine stage's job yes, on the extraction and a fixed
    # poses job no (adding it with the switch on would be refused)
    d1 = jobgraph.add_draft(p, "Class3D", {"particles": str(rf.id), "poses": str(rf.id)}, {"n_classes": 2})
    d2 = jobgraph.add_draft(p, "Class3D", {"particles": str(s["ex"].id), "poses": str(int(p.job(r1).params["poses"]))},
                            {"n_classes": 2})
    gd = {n["id"]: n for n in jobgraph.build(p.jobs(), stages=stages, branches=branches,
                                             drafts=jobgraph.drafts(p))["nodes"]}
    assert gd[d1["id"]]["during_ok"] is True and gd[d2["id"]]["during_ok"] is False
    with pytest.raises(ValueError, match="takes no particles with poses"):
        B.add(p, d2["id"], dict(during_collection=True))
    for x in (d1, d2):
        jobgraph.drop_draft(p, x["id"])
    rows = {n["id"]: n for n in L.status(p)["nodes"]}
    assert rows[a]["during"] is True and rows[dm]["during"] is None
    B.set_trigger(p, a, dict(during_collection=False))
    assert {n["id"]: n for n in L.status(p)["nodes"]}[a]["during"] is False
    # a job of the user's on a pose round: the pose round stays in the graph
    q1 = int(p.job(r1).params["poses"])
    from celeris import scheduler
    scheduler.queue_job(p, "Reconstruct", dict(particles=q1, poses=q1), {})
    g = jobgraph.build(p.jobs(), stages=stages, branches=B.graph_info(p)[1])
    assert any(n["id"] == q1 for n in g["nodes"])


def test_the_pages_draw_the_switch_with_its_line():
    """web/live.js: a node's line on its stage's card has the switch (only where it applies) and says what it does;
    web/jobgraph.js: the node panel's field, off until set."""
    import shutil
    import subprocess
    from pathlib import Path
    node = shutil.which("node")
    if not node:
        pytest.skip("needs node")
    web = Path(__file__).parents[1] / "celeris" / "web"
    src = (web / "live.js").read_text(encoding="utf-8")
    fn = src[src.index("function nodesRow("):src.index("// a stream given new settings")]
    subprocess.run([node, "-e", "const esc = String; let liveData;\n" + fn + r"""
const assert = require('node:assert/strict');
liveData = {nodes: [{id: 'b1', stage: 'refine', title: '3D classification (b1)', state: 'running', during: false},
                    {id: 'b2', stage: 'refine', title: 'Density modification (b2)', state: 'running', during: null},
                    {id: 'b3', stage: 'refine', title: 'Local refinement (b3)', state: 'running', during: true}]};
const h = nodesRow({stage: 'refine'});
assert.match(h, /data-during="b1"> Run during collection/);
assert.match(h, /data-during="b3" checked> Run during collection/);
assert.ok(!h.includes('data-during="b2"'));
assert.ok(h.includes('Runs on the best refinement round so far while movies come in, and again on the final refinement, unless the round it took ended as the best. Uses GPU time beside the streams.'));
assert.equal(nodesRow({stage: 'class2d'}), '');
"""], check=True, capture_output=True, text=True, timeout=15, encoding="utf-8")
    js = (web / "jobgraph.js").read_text(encoding="utf-8")
    fields = js[js.index("const JG_FIELD ="):js.index("const JG_HINT =")]
    subprocess.run([node, "-e", fields + r"""
const assert = require('node:assert/strict');
assert.deepEqual(JG_FIELD.during_collection.slice(0, 2), ['Run during collection', 'checkbox']);
assert.ok(JG_OFF.includes('during_collection') && !JG_OFF.includes('last_at_end'));
assert.match(JG_NOTE.during_collection, /^Runs on the best refinement round so far/);
"""], check=True, capture_output=True, text=True, timeout=15, encoding="utf-8")
    assert B.DURING_TEXT in src and B.DURING_TEXT in js             # (one sentence, the same on both pages)


# ------------------------------------------------------------------ a real run on a pose round
from test_class3d_hetero_jobs import _APIX, _posed_project, _truth_rows, two_objects  # noqa: E402,F401  (the fixture)


def test_a_3d_classification_runs_on_a_pose_round(tmp_path, two_objects):
    """Simulated particles of two objects with known poses: a continuous refinement's kept best round (the true poses,
    two half sets, one object's map), a 3D classification node with the switch on. The round the tick makes runs - on
    the round's particle images, the pose round's poses and half sets and the round's map job - and separates the two
    objects. Then the refinement's own table is rewritten with wrong poses: the pose round keeps the ones it took."""
    import time
    from celeris.class3d import run_class3d
    from celeris.importmap import run_import_map
    from celeris.jobs_refine3d import ROUND_MARK
    from celeris.maputil import read_mrc
    from celeris.project import _subdir
    import json
    p, imp, ex, refs = _posed_project(tmp_path, two_objects, "pose_round")
    _, _, maps, labels, t, A = two_objects
    sel = p.select(ex, p.table(ex, "particles").read(["uid"])["uid"], label="sel")
    rf = p.new_job("Refine3D", dict(live=True, sym="C1", particles=sel.id), [sel], "live")
    best = os.path.join(rf.data_path, "live", "best")
    tab = p.table(imp, "particles").read()
    uid = np.asarray(tab["uid"], np.int64)
    cols = dict(uid=uid, half=(np.arange(len(uid)) % 2).astype(np.uint8), used=np.ones(len(uid), bool),
                **{k: np.asarray(tab[k], np.float32) for k in ("rot", "tilt", "psi", "shift_x_a", "shift_y_a")})
    ShardedTable(os.path.join(best, "particles")).write(cols, np.asarray(tab["movie"], np.int64))
    vol = read_mrc(maps[0])[0]
    for n in ("map_nomask.mrc", "half1_unfil.mrc", "half2_unfil.mrc"):
        q = os.path.join(best, _subdir(n) or "", rf.prefix + n)
        os.makedirs(os.path.dirname(q), exist_ok=True)
        p.write_mrc(q, vol, _APIX)
    with open(os.path.join(best, ROUND_MARK), "w") as fh:
        fh.write("1")
    with open(os.path.join(best, ROUND_MARK + ".json"), "w") as fh:
        json.dump(dict(rec=dict(round=1, source=sel.id, select=sel.id, began=time.time() + 60), summ={}), fh)
    p.set_status(p.job(rf.id), "running", dict(resolution_a=8.0, particles=len(uid),
                                                live=dict(best_round=1, rounds=1, history=[dict(round=1)])))
    d = L.load(p)
    d["stages"]["refine"].update(job=rf.id, state="paused")
    L.save(p, d)
    dr = jobgraph.add_draft(p, "Class3D", {"particles": str(rf.id), "poses": str(rf.id)},
                            dict(n_classes=2, res_a=12.0, n_iter=8, scratch="off"))
    a = B.add(p, dr["id"], dict(mode="after", during_collection=True))["id"]
    B.tick(L._Tick(p, print))
    (r,) = _rounds(p, a, "Class3D")
    job = p.job(r)
    q = p.job(int(job.params["poses"]))
    assert q.type == "ImportParticles" and q.params["live_pose_round"] == f"{rf.id}:1"
    assert int(job.params["particles"]) == sel.id
    # the refinement goes on: its own table now holds other poses
    wrong = dict(cols, **{k: np.zeros(len(uid), np.float32) for k in ("rot", "tilt", "psi")})
    ShardedTable(os.path.join(best, "particles")).write(wrong, np.asarray(tab["movie"], np.int64))
    p.table(rf, "particles").write(wrong, np.asarray(tab["movie"], np.int64))
    silent = (lambda *x, **k: None)
    run_import_map(p, p.job(int(job.params["reference"])), log=silent)
    run_class3d(p, job, log=silent)
    sm = p.summary_of(r)
    assert p.job(r).status == "finished" and sm["particles"] == len(uid)
    out, truth, _, _ = _truth_rows(p, p.job(r), ex, labels, t, A)
    cls = np.asarray(out["cls"], np.int64)
    agree = max(float((cls == truth).mean()), float((cls == 1 - truth).mean()))
    assert agree > 0.8, agree                                       # (with the zeroed poses nothing separates)
    got = p.table(q, "particles").read()
    o1, o2 = np.argsort(got["uid"]), np.argsort(uid)
    assert np.allclose(np.asarray(got["rot"])[o1], cols["rot"][o2]) and np.array_equal(
        np.asarray(got["half"])[o1], cols["half"][o2])


# --------------------------------------------------------------------------------- contents, races, recovery
def _halves_node(p, rf):
    d = jobgraph.add_draft(p, "Refine3D", {"particles": str(rf.id), "poses": str(rf.id)}, {})
    return B.add(p, d["id"], dict(mode="after", during_collection=True, better_than_a=0))["id"]


def test_a_round_job_is_not_edited_and_its_contents_are_checked(tmp_path):
    """The round's name alone is not the round: a map job whose half maps were exchanged, or a pose table written
    again, no longer starts the halves from "their own" half maps; and the two round jobs take no new settings or
    inputs."""
    from celeris import scheduler
    from celeris.importmap import run_import_map
    from celeris.jobs import half_maps_start
    from celeris.jobs_refine3d import half_map_files
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _halves_node(p, rf)
    L.tick(p)
    (r1,) = _rounds(p, a, "Refine3D")
    q1, m1 = (p.job(int(p.job(r1).params[k])) for k in ("poses", "reference"))
    assert len(m1.params["live_halves"]) == 2 and q1.params["live_table"]
    for j in (m1, q1):
        with pytest.raises(ValueError, match="refinement round kept for the Live nodes"):
            scheduler.change_settings(p, j, dict(sym="C2"))
        with pytest.raises(ValueError, match="refinement round kept for the Live nodes"):
            scheduler.change_inputs(p, j, dict(particles=str(s["ex"].id)))
    run_import_map(p, m1, log=lambda *x, **k: None)
    m1 = p.job(m1.id)
    assert half_maps_start(p, m1, q1, True, load=False) is not None
    h1, h2 = half_map_files(m1)
    p.write_mrc(h1, np.full((16, 16, 16), 9.0, np.float32), 2.0)    # another map under the round's name
    assert half_maps_start(p, m1, q1, True, load=False) is None
    p.write_mrc(h1, np.full((16, 16, 16), 1.0, np.float32), 2.0)    # (round 1's again)
    assert half_maps_start(p, m1, q1, True, load=False) is not None
    t = p.table(q1, "particles").read()
    cols = {k: v for k, v in t.items() if k != "movie"}
    cols["rot"] = np.asarray(cols["rot"]) + 5.0                     # the pose table written again
    p.table(q1, "particles").write(cols, np.asarray(t["movie"], np.int64))
    assert half_maps_start(p, m1, p.job(q1.id), True, load=False) is None


def test_a_round_with_particles_forgotten_is_not_kept_and_a_kept_one_is_refused(tmp_path):
    """A micrograph forgotten (to be made again) before the round is kept: its stack is missing, not "unchanged" -
    the round is not kept. Forgotten after: the kept round is refused."""
    from celeris.importparticles import pose_round_refusal
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    b2 = _class3d(p, rf, dict(mode="by_hand", during_collection=True), label="later")
    L.configure(p, rounds="parallel")
    L.tick(p)
    q1 = p.job(int(p.job(_rounds(p, a, "Class3D")[0]).params["poses"]))
    _round(p, rf, sel, 2, 6.0)                                      # round 2 was refined with that micrograph too
    m = int(p.movies()["id"].iloc[0])
    p.forget(p.job(s["ex"].id), [m])
    assert "made again" in pose_round_refusal(p, p.job(q1.id))
    B.set_state(p, b2, "running", now=True)
    L.tick(p)
    assert _pose_jobs(p) == [q1.id] and _rounds(p, b2, "Class3D") == []
    assert "being made again" in B.branches(p)[b2]["why"]


def test_a_stack_written_again_while_the_job_reads_its_particles_is_refused(tmp_path, monkeypatch):
    """The stack is replaced after the job looked at the round and before it read the particle rows: the rows and the
    new stack agree with each other, the poses are of the old one. The check comes after the rows are read."""
    from celeris import jobs_refine3d as J
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    q1 = p.job(int(p.job(r1).params["poses"]))
    real = J.particle_source

    def replaced_first(project, pj, *a_, **k):                      # (the gain estimate's remake, just before the read)
        m = int(p.movies()["id"].iloc[0])
        tab = p.table(s["ex"], "particles").read(movies=[m])
        xy = np.stack([tab["x_a"], tab["y_a"]], 1)
        p.add_particles(p.job(s["ex"].id), m, xy, np.zeros((len(xy), 8, 8), np.float32), 4.0)
        return real(project, pj, *a_, **k)
    monkeypatch.setattr(J, "particle_source", replaced_first)
    with pytest.raises(ValueError, match="made again"):
        J._posed_particles(p, p.job(r1), sel, q1)


def _rewrite_a_stack(p, s):
    m = int(p.movies()["id"].iloc[0])
    tab = p.table(s["ex"], "particles").read(movies=[m])
    xy = np.stack([tab["x_a"], tab["y_a"]], 1)
    p.add_particles(p.job(s["ex"].id), m, xy, np.zeros((len(xy), 8, 8), np.float32), 4.0)


def test_a_round_that_failed_on_remade_images_does_not_stall_the_node(tmp_path):
    """The queue started the round before the tick took it back: the job refuses the round and fails. That is a
    stale round, not a failure of the node: newer rounds and the finished refinement are run without ▶."""
    from celeris.importparticles import pose_round_refusal
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    q1 = int(p.job(r1).params["poses"])
    _rewrite_a_stack(p, s)
    assert "made again" in pose_round_refusal(p, p.job(q1))
    p.set_status(p.job(r1), "failed", dict(error="StaleRound: not this round", error_kind="stale_images"))
    L.tick(p)
    b = B.branches(p)[a]
    assert "▶" not in b["why"] and not b.get("stall") and "last_ver" not in b, b
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    r = _rounds(p, a, "Class3D")
    assert len(r) == 2 and p.job(int(p.job(r[1]).params["poses"])).params["live_pose_round"] == f"{rf.id}:2"
    # ... and straight to the finished refinement
    (tmp_path / "second").mkdir()
    p2, s2 = _session(tmp_path / "second")
    rf2, sel2 = _refine(p2, s2)
    a2 = _class3d(p2, rf2, dict(mode="after", during_collection=True))
    L.tick(p2)
    (x1,) = _rounds(p2, a2, "Class3D")
    _rewrite_a_stack(p2, s2)
    p2.set_status(p2.job(x1), "failed", dict(error="StaleRound: not this round", error_kind="stale_images"))
    p2.set_status(p2.job(rf2.id), "finished", p2.summary_of(rf2))
    L.tick(p2)
    x = _rounds(p2, a2, "Class3D")
    assert len(x) == 2 and int(p2.job(x[1]).params["poses"]) == rf2.id


def test_a_failed_final_round_is_tried_once_more_then_waits(tmp_path):
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    p.set_status(p.job(r[1]), "failed", dict(error="ValueError: no such thing"))     # (not a transient error)
    L.tick(p)
    r3 = _rounds(p, a, "Class3D")
    assert len(r3) == 3 and p.job(r3[2]).params["live_final"] == f"{rf.id}:r2"
    p.set_status(p.job(r3[2]), "failed", dict(error="ValueError: no such thing"))
    L.tick(p)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r3
    assert "failed again: ▶ to try again" in B.branches(p)[a]["why"]
    B.set_state(p, a, "running")                                    # ▶
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 4


def test_a_round_asked_for_by_hand_is_not_made_twice_after_a_crash(tmp_path):
    """▶ asks for a round; the crash comes after it was queued and before live.json: the round is taken back and the
    ▶ is answered - no second round once it has finished. A node without the switch."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    a = _class3d(p, rf, dict(mode="by_hand"))
    B.set_state(p, a, "running", now=True)
    before = L.load(p)
    assert before["branches"][a]["run_now"] is True
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    L.save(p, before)                                               # the crash
    L.tick(p)
    assert B.branches(p)[a]["jobs"] == [r1] and B.branches(p)[a]["run_now"] is False
    _finish(p, r1)
    L.tick(p)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1]


def test_switching_off_and_on_again_does_not_run_the_finished_refinement_twice(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    _finish(p, r1)
    _round(p, rf, sel, 2, 6.0)
    B.set_trigger(p, a, dict(during_collection=False))
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1]
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)                                                       # its ordinary trigger: the finished refinement
    r = _rounds(p, a, "Class3D")
    assert len(r) == 2 and p.job(r[1]).params["live_final"] == f"{rf.id}:r2"
    _finish(p, r[1])
    B.set_trigger(p, a, dict(during_collection=True))
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r


def test_a_final_round_given_other_inputs_no_longer_counts_as_the_final_round(tmp_path):
    from celeris import scheduler
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    q1 = int(p.job(r[0]).params["poses"])                           # round 1's poses instead of the refinement's
    new = scheduler.change_inputs(p, r[1], dict(poses=str(q1)))
    assert new.id != r[1] and int(new.params["poses"]) == q1 and new.params["live_branch"] == a
    assert not {"live_final", "live_base", "live_pose", "live_pose_job"} & set(new.params)
    _finish(p, new.id)
    L.tick(p)
    L.tick(p)
    last = p.job(_rounds(p, a, "Class3D")[-1])
    assert last.id != new.id and int(last.params["poses"]) == rf.id and last.params["live_final"] == f"{rf.id}:r2"


def test_the_final_run_is_not_made_on_an_older_refinement_the_stage_fell_back_to(tmp_path):
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    _finish(p, r[1])
    newer = p.new_job("Refine3D", dict(live=True, sym="C1", particles=int(p.job(rf.id).params["particles"])), [], "newer")
    p.set_status(newer, "finished", dict(resolution_a=5.0, particles=2000, live=dict(best_round=1)))
    d = L.load(p)
    d["stages"]["refine"].update(job=newer.id, prev=rf.id)
    L.save(p, d)
    L.tick(p)                                                       # the newer refinement: its own final run
    r3 = _rounds(p, a, "Class3D")
    assert len(r3) == 3 and int(p.job(r3[2]).params["poses"]) == newer.id
    p.set_status(p.job(r3[2]), "cancelled", {})
    p.set_params(p.job(r3[2]), live_replaced=True)
    p.set_status(p.job(newer.id), "failed", dict(error="gone"))    # the stage falls back to the older finished job
    p.delete_job(r[1], force=True)                                  # (its own final run no longer there)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r3[0], r3[2]]


def test_switching_off_cancels_and_restores_under_the_records_lock(tmp_path, monkeypatch):
    """The cancel and the node's numbers going back are one step under live.json's lock: the tick cannot record a
    round between them."""
    import threading
    from celeris import scheduler
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    real, seen = scheduler.cancel, []

    def cancel(project, ref, *x, **k):
        def other():                                                # (the tick, wanting the record)
            with L._locked(p):
                seen.append("in")
        th = threading.Thread(target=other, daemon=True)
        th.start()
        th.join(0.5)
        seen.append("locked" if th.is_alive() else "open")
        return real(project, ref, *x, **k)
    monkeypatch.setattr(scheduler, "cancel", cancel)
    B.set_trigger(p, a, dict(during_collection=False))
    assert seen[0] == "locked" and p.job(r1).status == "cancelled" and "last_ver" not in B.branches(p)[a]


def test_the_rounds_own_start_decides_whether_a_stack_was_written_during_it(tmp_path):
    """The round's start is its record's own: a stack written a moment before the round began was there for it (the
    round is kept), one written after it began may not have been (not kept). A record without its start is not kept."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    with p._db() as c:
        newest = max(float(x[0]) for x in c.execute("SELECT created FROM chunks WHERE job_id=?", (s["ex"].id,)))
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    _set_round(p, rf, 1, 7.0)
    _poses(p, rf, sel, 1, began=newest - 0.02)
    L.tick(p)
    assert _pose_jobs(p) == [] and "while it ran" in B.branches(p)[a]["why"]
    _set_round(p, rf, 2, 6.5)
    _poses(p, rf, sel, 2, began=None, t=round(newest + 60, 1), seconds=1.0)
    L.tick(p)
    assert _pose_jobs(p) == [] and "record is not written yet" in B.branches(p)[a]["why"]
    _set_round(p, rf, 3, 6.0)
    _poses(p, rf, sel, 3, began=newest + 0.02)                      # (stack at 100.04, the round from 100.06)
    L.tick(p)
    assert len(_pose_jobs(p)) == 1 and len(_rounds(p, a, "Class3D")) == 1


def test_a_draft_on_the_stages_previous_job_is_offered_the_switch(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    old = p.new_job("Refine3D", dict(sym="C1", particles=sel.id), [sel], "older")
    p.set_status(old, "finished", dict(resolution_a=9.0, particles=10))
    ShardedTable(os.path.join(old.path, "particles")).write(
        dict(uid=np.arange(3, dtype=np.int64), rot=np.zeros(3, np.float32)), np.zeros(3, np.int64))
    st = L.load(p)
    st["stages"]["refine"]["prev"] = old.id
    L.save(p, st)
    d = jobgraph.add_draft(p, "Class3D", {"particles": str(old.id), "poses": str(old.id)}, {"n_classes": 2})
    stages, branches = B.graph_info(p)
    g = {n["id"]: n for n in jobgraph.build(p.jobs(), stages=stages, branches=branches,
                                            drafts=jobgraph.drafts(p))["nodes"]}
    assert g[d["id"]]["during_ok"] is True
    b = B.add(p, d["id"], dict(mode="after", during_collection=True))
    assert b["inputs"] == {"particles": {"stage": "refine"}, "poses": {"stage": "refine"}}


# ------------------------------------------------------------------ the node's rounds are read from the catalog
def _other_map(p):
    m = p.new_job("ImportMap", dict(path="x"), [], "other")
    p.set_status(m, "finished", dict(resolution_a=5.0))
    return m


def _fail(p, jid, error="ValueError: no such thing", **summ):
    p.set_status(p.job(jid), "failed", dict(error=error, **summ))


def test_a_field_in_the_nodes_record_asks_for_no_run(tmp_path):
    """Whether the finished refinement is owed a run is read from the node's jobs: a field in its record (one an
    earlier draft of this feature wrote) asks for none."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="by_hand", during_collection=True))
    B._change(p, lambda d, bs: bs[a].update(pose_last=True))
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    assert _rounds(p, a, "Class3D") == []


def test_failures_in_a_row_are_counted_from_the_jobs(tmp_path):
    """An error that may pass is tried again MAX_RETRIES times, counted from the node's failed jobs: a record that
    lost its fields (written back from before a crash) starts no further run. ▶ starts the count again."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    for k in range(L.MAX_RETRIES):
        r = _rounds(p, a, "Class3D")
        assert len(r) == k + 1
        _fail(p, r[-1], "RuntimeError: CUDA out of memory")
        L.tick(p)
    r = _rounds(p, a, "Class3D")
    assert len(r) == L.MAX_RETRIES + 1
    _fail(p, r[-1], "RuntimeError: CUDA out of memory")
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r and "▶ to try again" in B.branches(p)[a]["why"]
    B._change(p, lambda d, bs: [bs[a].pop(f, None) for f in ("fails", "failed_seen", "stall", "why")])
    L.tick(p)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == r and B.branches(p)[a].get("stall")
    B.set_state(p, a, "running")                                    # ▶: one more, and the count from there
    L.tick(p)
    r2 = _rounds(p, a, "Class3D")
    assert len(r2) == len(r) + 1
    _fail(p, r2[-1], "RuntimeError: CUDA out of memory")
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == len(r) + 2


def test_another_reference_keeps_what_the_round_took(tmp_path):
    """A queued round given another reference map still ran on the same particles and poses: it stays the node's run
    on that refinement round / on the finished refinement (no second one is made, the final run is still owed)."""
    from celeris import scheduler
    (tmp_path / "final").mkdir()
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path / "final")
    new = scheduler.change_inputs(p, r[1], dict(reference=str(_other_map(p).id)))
    assert new.id != r[1] and new.params["live_final"] == f"{rf.id}:r2" and new.params["live_base"]
    _finish(p, new.id)
    L.tick(p)
    L.tick(p)
    assert _rounds(p, a, "Class3D")[-1] == new.id
    # a round during the collection: the run on the finished refinement is still made after it
    (tmp_path / "round").mkdir()
    p, s = _session(tmp_path / "round")
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True, max_rounds=1))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    new = scheduler.change_inputs(p, r1, dict(reference=str(_other_map(p).id)))
    assert new.params["live_pose"] == f"{rf.id}:r1" and new.params["live_pose_job"] == int(new.params["poses"])
    _finish(p, new.id)
    _round(p, rf, sel, 2, 6.0)
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    L.tick(p)
    last = p.job(_rounds(p, a, "Class3D")[-1])
    assert last.id != new.id and last.params.get("live_final") == f"{rf.id}:r2"


def test_a_failed_round_run_again_keeps_or_drops_its_marks_by_the_same_rule(tmp_path):
    """A failed round edited and run again: other poses - no longer the run on the finished refinement; another
    reference only - still that run."""
    from celeris import scheduler
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    q1 = int(p.job(r[0]).params["poses"])
    _fail(p, r[1])
    kept = scheduler.edit_job(p, r[1], inputs=dict(reference=str(_other_map(p).id)))
    assert kept.params.get("live_final") == f"{rf.id}:r2" and kept.params["live_branch"] == a
    _fail(p, kept.id)
    moved = scheduler.edit_job(p, kept.id, inputs=dict(poses=str(q1)))
    assert int(moved.params["poses"]) == q1 and moved.params["live_branch"] == a
    assert not {"live_final", "live_base", "live_pose", "live_pose_job"} & set(moved.params)


def test_a_stale_round_is_known_by_the_errors_class_not_its_words(tmp_path, monkeypatch):
    """The job's failure is recorded with its kind (the exception's class): a stack written again under the job
    (StackChanged, whose words name no "round") is passed over like a refused round, and an unrelated failure whose
    text happens to hold the refusal's words stalls the node as any failure does."""
    import dataclasses
    from celeris import errorhelp, jobs, scheduler
    from celeris.sources import StackChanged
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    reg = jobs.registry()

    def run(project, job, log=print):
        raise StackChanged("stack_000.mrcs was written again (as another file) after its particle table was read")
    monkeypatch.setattr(jobs, "registry", lambda: dict(reg, Class3D=dataclasses.replace(reg["Class3D"], run=run)))
    with pytest.raises(StackChanged):
        scheduler.run_job(p, r1, log=lambda *x, **k: None)
    monkeypatch.undo()
    assert p.job(r1).status == "failed" and p.summary_of(p.job(r1))["error_kind"] == "stale_images"
    L.tick(p)
    b = B.branches(p)[a]
    assert "▶" not in b["why"] and not b.get("stall") and p.job(r1).params.get("live_skipped") is True, b
    r = _rounds(p, a, "Class3D")                                    # (the round's images are as they were kept here:
    assert len(r) == 2 and p.job(r[1]).params["live_pose"] == f"{rf.id}:r1"     # it is taken again, read anew)
    _fail(p, r[1], "FileNotFoundError: '/data/its particle images were made again/half1.mrc'")
    L.tick(p)                                                       # (an ordinary error: once more, as any round)
    r = _rounds(p, a, "Class3D")
    assert len(r) == 3 and not B.branches(p)[a].get("stall")
    _fail(p, r[2], "FileNotFoundError: '/data/its particle images were made again/half1.mrc'")
    L.tick(p)
    b = B.branches(p)[a]
    assert "▶ to try again" in b["why"] and b.get("stall") and _rounds(p, a, "Class3D") == r, b
    from celeris.importparticles import StaleRound                  # the kinds, and one raised from the other
    assert errorhelp.error_kind(StaleRound("x")) == errorhelp.error_kind(StackChanged("x")) == "stale_images"
    assert errorhelp.error_kind(ValueError("x")) is None
    try:
        try:
            raise StackChanged("x")
        except StackChanged as e:
            raise RuntimeError("the particles could not be read") from e
    except RuntimeError as e:
        assert errorhelp.error_kind(e) == "stale_images"


def test_a_round_passed_over_does_not_use_up_the_nodes_rounds(tmp_path):
    for k, tr in enumerate((dict(mode="after", max_rounds=1), dict(mode="once_at", n=1))):
        (tmp_path / str(k)).mkdir()
        p, s = _session(tmp_path / str(k))
        rf, sel = _refine(p, s)
        a = _class3d(p, rf, dict(tr, during_collection=True))
        L.tick(p)
        (r1,) = _rounds(p, a, "Class3D")
        _rewrite_a_stack(p, s)
        _fail(p, r1, "StaleRound: its particle images were made again after this refinement round was kept",
              error_kind="stale_images")
        L.tick(p)
        _round(p, rf, sel, 2, 6.0)
        L.tick(p)
        r = _rounds(p, a, "Class3D")
        assert len(r) == 2 and p.job(int(p.job(r[1]).params["poses"])).params["live_pose_round"] == f"{rf.id}:2", tr


def test_the_final_run_has_the_retries_of_any_round(tmp_path):
    """One retry rule everywhere: an error that may pass (out of memory, a lost or busy GPU) is tried again
    MAX_RETRIES times on the finished refinement as on any round, another error once."""
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    for k in range(L.MAX_RETRIES):
        _fail(p, _rounds(p, a, "Class3D")[-1], "RuntimeError: CUDA out of memory")
        L.tick(p)
        r3 = _rounds(p, a, "Class3D")
        assert len(r3) == 3 + k and p.job(r3[-1]).params["live_final"] == f"{rf.id}:r2"
    _fail(p, r3[-1], "RuntimeError: CUDA out of memory")
    for _ in range(3):
        L.tick(p)
    assert _rounds(p, a, "Class3D") == r3 and "▶ to try again" in B.branches(p)[a]["why"]


def test_a_node_without_the_switch_shows_a_failure_on_the_finished_refinement(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after"))
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    assert p.job(r1).params["live_final"] == f"{rf.id}:r1"
    _fail(p, r1)
    L.tick(p)                                                       # (an ordinary error: once more)
    (r1, r2) = _rounds(p, a, "Class3D")
    _fail(p, r2)
    L.tick(p)
    b = B.branches(p)[a]
    assert "failed again: ▶ to try again" in b["why"] and b.get("stall") and _rounds(p, a, "Class3D") == [r1, r2], b
    B.set_state(p, a, "running")
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 3


def test_where_a_round_job_runs_may_change(tmp_path):
    """The dashboard's edit form sends the job's settings with the lane: a kept round's contents stay, its lane goes
    through; a changed setting is refused as before."""
    from celeris import scheduler
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _halves_node(p, rf)
    L.tick(p)
    (r1,) = _rounds(p, a, "Refine3D")
    m1 = p.job(int(p.job(r1).params["reference"]))
    st = scheduler.effective_settings(p, m1)
    j = scheduler.edit_job(p, m1.id, settings=st, lane=None)
    assert j.id == m1.id and j.status == "queued" and j.params["live_halves"] == m1.params["live_halves"]
    with pytest.raises(ValueError, match="refinement round kept for the Live nodes"):
        scheduler.edit_job(p, m1.id, settings=dict(st, sym="C2"), lane=None)


def test_half_maps_are_read_before_the_lock_and_once_a_round(tmp_path, monkeypatch):
    from celeris import jobs_refine3d
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _halves_node(p, rf)
    inside, calls = [0], []
    real_round, real_digest = B._map_round, jobs_refine3d.map_digest

    def map_round(*x, **k):
        inside[0] += 1
        try:
            return real_round(*x, **k)
        finally:
            inside[0] -= 1

    def digest(path):
        assert not inside[0], "a map hashed under live.json's lock"
        calls.append(path)
        return real_digest(path)
    monkeypatch.setattr(B, "_map_round", map_round)
    monkeypatch.setattr(jobs_refine3d, "map_digest", digest)
    L.tick(p)
    (r1,) = _rounds(p, a, "Refine3D")
    m1 = p.job(int(p.job(r1).params["reference"]))
    assert len(calls) == 2 and len(m1.params["live_halves"]) == 2
    L.configure(p, rounds="parallel")
    p.set_status(p.job(m1.id), "failed", dict(error="gone"))        # the round's map job is made again: not read again
    b2 = _halves_node(p, rf)
    L.tick(p)
    (x1,) = _rounds(p, b2, "Refine3D")
    m2 = p.job(int(p.job(x1).params["reference"]))
    assert m2.id != m1.id and m2.params["live_halves"] == m1.params["live_halves"] and len(calls) == 2


def test_a_maps_digest_holds_its_pixel_size(tmp_path):
    from celeris.jobs_refine3d import map_digest
    from celeris.maputil import write_mrc
    v = np.random.default_rng(0).standard_normal((16, 16, 16)).astype(np.float32)
    a, b, c = (str(tmp_path / f"{n}.mrc") for n in "abc")
    write_mrc(a, v, 2.0)
    write_mrc(b, v, 2.0)
    write_mrc(c, v, 2.5)                                            # the same voxels at another pixel size
    assert map_digest(a) == map_digest(b) != map_digest(c)


def test_a_map_is_hashed_a_slab_at_a_time(tmp_path):
    import tracemalloc
    from celeris.jobs_refine3d import map_digest
    from celeris.maputil import write_mrc
    v = np.random.default_rng(0).standard_normal((96, 96, 96)).astype(np.float32)
    a = str(tmp_path / "a.mrc")
    write_mrc(a, v, 2.0)
    tracemalloc.start()
    map_digest(a)
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < v.nbytes // 2, peak                               # (no copy of the map, no bytes copy of it)


def test_a_rounds_particles_are_looked_up_once_not_at_every_tick(tmp_path, monkeypatch):
    from celeris import importparticles
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    looked, real = [], importparticles.images_stamp

    def stamp(project, job, movies=None, uids=None):
        if uids is not None:
            looked.append(int(project.job(job).id))
        return real(project, job, movies, uids)
    monkeypatch.setattr(importparticles, "images_stamp", stamp)
    for _ in range(3):
        L.tick(p)
    assert p.job(r1).status == "queued" and len(looked) <= 1, looked
    L.configure(p, rounds="parallel")
    _class3d(p, rf, dict(mode="after", during_collection=True), label="second")    # on the same kept round
    for _ in range(2):
        L.tick(p)
    assert len(looked) <= 1 and len(_pose_jobs(p)) == 1, looked
    _rewrite_a_stack(p, s)                                          # ... and a stack written again is still seen
    L.tick(p)
    assert p.job(r1).status == "cancelled"


def test_a_stage_with_only_its_previous_job_is_in_the_graph(tmp_path):
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    old = p.new_job("Refine3D", dict(sym="C1", particles=sel.id), [sel], "older")
    p.set_status(old, "finished", dict(resolution_a=9.0, particles=10))
    ShardedTable(os.path.join(old.path, "particles")).write(
        dict(uid=np.arange(3, dtype=np.int64), rot=np.zeros(3, np.float32)), np.zeros(3, np.int64))
    st = L.load(p)
    st["stages"]["refine"].update(job=None, prev=old.id)            # (its job cleared: yielded, to be made again)
    L.save(p, st)
    d = jobgraph.add_draft(p, "Class3D", {"particles": str(old.id), "poses": str(old.id)}, {"n_classes": 2})
    stages, branches = B.graph_info(p)
    assert stages[old.id]["stage"] == "refine"
    g = {n["id"]: n for n in jobgraph.build(p.jobs(), stages=stages, branches=branches,
                                            drafts=jobgraph.drafts(p))["nodes"]}
    assert g[d["id"]]["during_ok"] is True


def test_a_deleted_stage_job_gives_its_place_in_the_graph_to_the_one_before(tmp_path):
    """The stage's job deleted, its previous job usable: the graph shows the previous job as the stage and as the
    node's source - what the node's input takes (_stage_look passes over a deleted job) - not the deleted
    one."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    bid = _class3d(p, rf)
    old = p.new_job("Refine3D", dict(sym="C1", particles=sel.id), [sel], "older")
    p.set_status(old, "finished", dict(resolution_a=9.0, particles=10))
    st = L.load(p)
    st["stages"]["refine"].update(job=rf.id, prev=old.id)
    L.save(p, st)
    p.set_status(p.job(rf.id), "deleted", {})
    stages, branches = B.graph_info(p)
    assert rf.id not in stages and stages[old.id]["stage"] == "refine"
    (b,) = [x for x in branches if x["id"] == bid]
    assert {r["node"] for v in b["sources"].values() for r in v} == {old.id}
    p.set_status(p.job(old.id), "deleted", {})                      # both gone: the stage has no job in the graph
    stages, branches = B.graph_info(p)
    assert "refine" not in {v["stage"] for v in stages.values()}
    (b,) = [x for x in branches if x["id"] == bid]
    assert {r["node"] for v in b["sources"].values() for r in v} == {None}


def test_a_rounds_start_is_on_the_clock_of_the_stacks(tmp_path, monkeypatch):
    """The record's began is the newest stack's time in the catalog when the round started (importparticles.
    images_time), not the refinement host's clock: a host whose clock stepped back neither passes over a round whose
    images were all there, nor admits one whose images were written again after it began (a round begun at 1000
    on a clock stepped back to 990 does not admit a stack written at 990)."""
    import time
    from celeris.importparticles import images_time
    p, s = _session(tmp_path)
    with p._db() as c:
        newest = max(float(x[0]) for x in c.execute("SELECT created FROM chunks WHERE job_id=?", (s["ex"].id,)))
    real = time.time
    monkeypatch.setattr(time, "time", lambda: 1.0)                  # (the round host's clock, far back)
    assert images_time(p, s["ex"]) == newest
    monkeypatch.setattr(time, "time", real)
    rf, sel = _refine(p, s)                                          # (began: the catalog's newest stack time)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 1                       # (all its images were there: taken)
    _set_round(p, rf, 2, 6.0)
    _poses(p, rf, sel, 2)                                            # round 2 begins ...
    monkeypatch.setattr(time, "time", lambda: newest + 0.5)         # ... and a stack is written again on a writer
    _rewrite_a_stack(p, s)                                           # clock stepped back below the round's wall time
    monkeypatch.setattr(time, "time", real)
    L.tick(p)
    assert len(_rounds(p, a, "Class3D")) == 1 and "while it ran" in B.branches(p)[a]["why"]


def test_a_check_that_cannot_be_made_is_an_error_not_a_stale_round(tmp_path, monkeypatch):
    """pose_round_refusal: a table that cannot be read raises (an ordinary failure, retried as any), never the "made
    again" verdict that passes the round over (an OSError is not StaleRound)."""
    from celeris import importparticles
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    q1 = p.job(int(p.job(r1).params["poses"]))
    assert importparticles.pose_round_refusal(p, q1) is None

    def denied(*a, **k):
        raise PermissionError("permission denied")
    monkeypatch.setattr(importparticles, "images_stamp", denied)
    with pytest.raises(ValueError, match="cannot be checked") as e:
        importparticles.pose_round_refusal(p, q1)
    assert not isinstance(e.value, importparticles.StaleRound)
    L.tick(p)                                                        # (the node waits; the round is not taken back)
    assert p.job(r1).status == "queued"


def test_a_half_map_replaced_while_checked_is_refused(tmp_path, monkeypatch):
    """The digest is read through a memory map: a half map replaced between that check and the load would start a
    half set from an unchecked map. The files' identity is compared before and after: refused."""
    from celeris import jobs_refine3d
    from celeris.importmap import run_import_map
    from celeris.jobs import half_maps_start
    from celeris.jobs_refine3d import half_map_files
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _halves_node(p, rf)
    L.tick(p)
    (r1,) = _rounds(p, a, "Refine3D")
    q1, m1 = (p.job(int(p.job(r1).params[k])) for k in ("poses", "reference"))
    run_import_map(p, m1, log=lambda *x, **k: None)
    m1 = p.job(m1.id)
    assert half_maps_start(p, m1, q1, True, load=False) is not None
    half_maps_start(p, m1, q1, True)                                 # (loaded as checked: no refusal)
    real = jobs_refine3d.refinement_halves

    def swapped(rj, cls=0, start=False):
        h1 = half_map_files(rj)[0]
        p.write_mrc(h1 + ".new.mrc", np.full((16, 16, 16), 9.0, np.float32), 2.0)
        os.replace(h1 + ".new.mrc", h1)
        return real(rj, cls, start=start)
    monkeypatch.setattr(jobs_refine3d, "refinement_halves", swapped)
    with pytest.raises(ValueError, match="replaced while they were checked"):
        half_maps_start(p, m1, q1, True)


def test_a_retry_marks_the_attempt_it_answered(tmp_path):
    """▶ on a failed round marks that attempt (its run's start): the same job run again on its page and failing again
    counts as a failure, not "answered" for good with every later failure retried."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    p.update_params(p.job(r1), run_started=100.0)
    _fail(p, r1)
    L.tick(p)
    (r1, r2) = _rounds(p, a, "Class3D")                              # (an ordinary error: once more)
    p.update_params(p.job(r2), run_started=200.0)
    _fail(p, r2)
    L.tick(p)
    assert "▶ to try again" in B.branches(p)[a]["why"]
    B.set_state(p, a, "running")                                     # ▶ answers attempt 200 of r2 ...
    assert p.job(r2).params["live_retry"] == 200.0
    B._change(p, lambda d, bs: bs[a].update(run_now=False))         # (... and before the tick, r2 is run again on its
    p.set_status(p.job(r2), "queued")                                # page and fails)
    p.update_params(p.job(r2), run_started=300.0)
    _fail(p, r2)
    L.tick(p)
    assert _rounds(p, a, "Class3D") == [r1, r2] and "▶ to try again" in B.branches(p)[a]["why"]


def test_a_retry_taken_back_for_a_newer_round_does_not_use_up_max_rounds(tmp_path):
    """max_rounds 1: the round fails with an error that may pass, its retry is queued and taken back for the
    refinement's newer round - the node makes that round (no stall from the failed round using up max_rounds while the
    cancelled retry hides the failure)."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True, max_rounds=1))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    _fail(p, r1, "RuntimeError: CUDA out of memory")
    L.tick(p)
    (r1, r2) = _rounds(p, a, "Class3D")
    assert p.job(r2).status == "queued"
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    r = _rounds(p, a, "Class3D")
    assert p.job(r2).status == "cancelled" and len(r) == 3 and p.job(r[2]).params["live_pose"] == f"{rf.id}:r2"


def test_a_deleted_collection_round_still_owes_the_final_run(tmp_path):
    """The node's collection round deleted before the refinement finished: the run on the finished refinement is
    still made (the deleted round's history does not go with it); the refinement it took still bars an
    older job the stage falls back to."""
    p, s = _session(tmp_path)
    rf, sel = _refine(p, s)
    a = _class3d(p, rf, dict(mode="after", during_collection=True, max_rounds=1))
    L.tick(p)
    (r1,) = _rounds(p, a, "Class3D")
    _finish(p, r1)
    _round(p, rf, sel, 2, 6.0)
    L.tick(p)
    p.delete_job(p.job(r1), force=True)
    p.set_status(p.job(rf.id), "finished", p.summary_of(rf))
    L.tick(p)
    r = [j for j in _rounds(p, a, "Class3D") if p.job(j).status != "deleted"]
    assert len(r) == 1 and p.job(r[0]).params["live_final"] == f"{rf.id}:r2"


def test_a_final_job_replaced_by_an_edit_is_owed_again(tmp_path):
    """A final job made again by an edit whose followers could not be repointed stays cancelled with replaced_by
    (and its old live_final): that is no stop by the user - the final run is due."""
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    p.set_status(p.job(r[1]), "cancelled", dict(error="replaced by 999 (new inputs)"))
    p.update_params(p.job(r[1]), replaced_by=999)
    L.tick(p)
    r2 = _rounds(p, a, "Class3D")
    assert len(r2) == 3 and p.job(r2[2]).params["live_final"] == f"{rf.id}:r2"


def test_the_rounds_are_read_from_the_catalog_now_and_bad_rows_are_passed_over(tmp_path):
    """node_rounds reads the catalog itself, not a tick's earlier copy (a round made again on its page meanwhile is
    found); a job of the node's record that lost its mark is still its own; a row whose parameters do not parse and a
    round mark that does not read as one stop nothing."""
    import pandas as pd
    from types import SimpleNamespace
    p, s, rf, a, r, _ = _to_the_final_round(tmp_path)
    b = B.branches(p)[a]
    t = SimpleNamespace(p=p, jobs=pd.DataFrame(columns=["id", "status", "params"]))    # (an empty earlier copy)
    assert [j.id for j in B.node_rounds(t, a, dict(b, jobs=[]))] == r
    p.set_params(p.job(r[1]), _remove=("live_branch",))
    assert [j.id for j in B.node_rounds(t, a, b)] == r
    p.set_params(p.job(r[1]), live_branch=a)
    with p._db() as c:
        c.execute("UPDATE jobs SET params=? WHERE id=?", ('{"live_branch": "b1", ', s["ex"].id))
    p.update_params(p.job(r[0]), live_pose="broken")
    L.tick(p)
    assert not B.branches(p)[a].get("error") and _rounds(p, a, "Class3D") == r
