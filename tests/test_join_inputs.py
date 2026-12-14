# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Several particle jobs as one particles input (jobinputs.make_join, docs/job-inputs.md "Several jobs as one input"),
on a small synthetic project, on the CPU: two Select jobs of one refinement -> a Refine3D on their union (each particle
once, the refinement's poses carried), the same join again -> the same ParticleSets job, two selections of one 2D
classification -> InitialModel on that Class2D with their classes, two extractions -> a joined extraction, different
box sizes / a job not finished / a 2D classification itself -> refused at make (no job left behind), a job that cannot
be made -> its join removed again, the form's cards and the input line (/api/project/resolve), the Python API
(particles=[a, b]) and a queued job's inputs changed to a join (scheduler.change_inputs).

    pytest -q tests/test_join_inputs.py
"""
import numpy as np
import pytest

from celeris import jobinputs, jobs, jobspec
from celeris.project import Project
from test_particle_sets import APIX, BOX, PER, _extract, _movies, _poses



def _extract_box(prj, mc, mids, label, rng, box):
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=box, out_apix=APIX, box_a_used=box * APIX,
                                     particle_a=20.0, dark=False, picks=0), [mc], label)
    for k, mid in enumerate(mids):
        xy = np.stack([200.0 + 60 * np.arange(4), np.full(4, 1500.0 + 10 * k)], 1)
        prj.add_particles(ex, mid, xy, rng.normal(size=(4, box, box)).astype(np.float32), APIX,
                          columns=dict(score=np.arange(4.0)))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=4 * len(mids), box=box))
    return ex


def _select(prj, src, ex, u, label, classes=None):
    s = prj.new_job("Select", dict(source=src.id, **({"classes": classes} if classes else {})), [src], label)
    t = prj.table(ex, "particles").read(["uid"])
    o = np.argsort(t["uid"])
    mv = t["movie"][o][np.searchsorted(t["uid"][o], u)]
    prj.table(s, "particles").write(dict(uid=u), mv)
    prj.consolidate(s)
    prj.set_status(s, "finished", dict(particles=len(u)))
    return s


@pytest.fixture(scope="module")
def P(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("join")
    prj = Project(str(tmp / "prj"))
    rng = np.random.default_rng(3)
    mc, mids = _movies(prj, tmp, "a", 3)
    xs = 200.0 + 60 * np.arange(PER)
    ex, uid, _ = _extract(prj, mc, mids, "a", xs, rng)
    movie = np.repeat(mids, PER)
    ex2, uid2, _ = _extract(prj, mc, mids, "b", np.concatenate([xs[:6], 900.0 + 60 * np.arange(4)]), rng)
    big = _extract_box(prj, mc, mids, "big", rng, 2 * BOX)
    r3 = _poses(prj, ex, uid, movie, "Refine3D", "r", rng)
    sa = _select(prj, r3, ex, uid[:12], "ra")
    sb = _select(prj, r3, ex, uid[8:20], "rb")
    # a 2D classification of ex and two selections of its classes
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id, n_classes=4), [ex],
                     "c2")
    prj.table(c2, "particles").write(dict(uid=uid, cls=(np.arange(len(uid)) % 4).astype(np.int16)), movie)
    prj.consolidate(c2)
    prj.set_status(c2, "finished", dict(particles=len(uid), classes=4, class_table=[
        dict(cls=k + 1, particles=int((np.arange(len(uid)) % 4 == k).sum())) for k in range(4)]))
    s2a = _select(prj, c2, ex, uid[np.arange(len(uid)) % 4 == 0], "c1", classes=[1])
    s2b = _select(prj, c2, ex, uid[np.isin(np.arange(len(uid)) % 4, (2, 3))], "c34", classes=[3, 4])
    return dict(prj=prj, mc=mc, ex=ex, ex2=ex2, big=big, uid=uid, uid2=uid2, r3=r3, sa=sa, sb=sb, c2=c2, s2a=s2a,
                s2b=s2b)


def _uids(prj, j):
    return np.sort(np.asarray(prj.table(j, "particles").read(["uid"])["uid"], np.int64))


def _n_jobs(prj, t):
    return len(prj.jobs(t))


def test_two_selections_of_one_refinement(P):
    prj, sa, sb, r3 = P["prj"], P["sa"], P["sb"], P["r3"]
    before = _n_jobs(prj, "ParticleSets")
    j = jobs.new_job(prj, "Refine3D", {"particles": [sa.id, sb.id]}, {"sym": "C1"})
    assert _n_jobs(prj, "ParticleSets") == before + 1
    ps = prj.job(j.params["particles"])
    assert ps.type == "ParticleSets" and ps.status == "finished" and ps.label == f"join_{sa.id:03d}_{sb.id:03d}"
    assert ps.params["joined_for"] == "Refine3D"
    np.testing.assert_array_equal(_uids(prj, ps), np.unique(np.r_[_uids(prj, sa), _uids(prj, sb)]))
    assert len(_uids(prj, ps)) == 20                             # 12 + 12, 4 in both: each particle once
    assert j.params["poses"] == r3.id                            # both take their poses from Refine3D r3
    assert prj.summary_of(ps)["overlap"] == 4
    # the same join again (text, other order of nothing new): the same ParticleSets job
    j2 = jobs.new_job(prj, "Class3D", {"particles": f"{sa.id}, {sb.id}"}, {"n_classes": 2})
    assert j2.params["particles"] == ps.id and _n_jobs(prj, "ParticleSets") == before + 1


def test_poses_of_different_jobs_dropped(P):
    prj, sa, ex2 = P["prj"], P["sa"], P["ex2"]
    j = jobs.new_job(prj, "Class2D", {"particles": [sa.id, ex2.id]}, {"n_classes": 2})
    ps = prj.job(j.params["particles"])
    assert ps.type == "ParticleSets" and not ps.params.get("poses")
    assert "dropped" in prj.summary_of(ps)["poses"]
    assert prj.job(ps.params["source"]).type == "Extract"        # two extractions: an Extract of its own
    assert prj.job(ps.params["source"]).params.get("joined") == ps.id
    np.testing.assert_array_equal(_uids(prj, ps), np.unique(np.r_[_uids(prj, sa), P["uid2"]]))


def test_initial_model_selections_of_one_class2d(P):
    prj, c2, s2a, s2b = P["prj"], P["c2"], P["s2a"], P["s2b"]
    before = _n_jobs(prj, "ParticleSets")
    j = jobs.new_job(prj, "InitialModel", {"class2d": [s2a.id, s2b.id]}, {"sym": "C1"})
    assert j.params["class2d"] == c2.id and list(j.params["classes"]) == [1, 3, 4]
    assert _n_jobs(prj, "ParticleSets") == before                # no join: the classification itself
    with pytest.raises(ValueError, match="leave it empty"):
        jobs.new_job(prj, "InitialModel", {"class2d": [s2a.id, s2b.id]}, {"sym": "C1", "classes": "2"})
    # from the particles (a random start): their union, joined
    j = jobs.new_job(prj, "InitialModel", {"class2d": [s2a.id, s2b.id]}, {"sym": "C1", "start": "particles"})
    ps = prj.job(j.params["class2d"])
    assert ps.type == "ParticleSets" and j.params["start"] == "particles"
    assert len(_uids(prj, ps)) == len(_uids(prj, s2a)) + len(_uids(prj, s2b))


def test_refused_at_make(P):
    prj, ex, big, sa, c2 = P["prj"], P["ex"], P["big"], P["sa"], P["c2"]
    n = len(prj.jobs())
    with pytest.raises(ValueError, match="differ in box or pixel size"):
        jobs.new_job(prj, "Class2D", {"particles": [ex.id, big.id]}, {})
    with pytest.raises(ValueError, match="2D classification"):
        jobs.new_job(prj, "InitialModel", {"class2d": [c2.id, sa.id]}, {"sym": "C1"})
    q = prj.new_job("Select", dict(source=P["r3"].id), [P["r3"]], "later")
    prj.set_status(q, "queued")
    with pytest.raises(ValueError, match="has finished"):
        jobs.new_job(prj, "Refine3D", {"particles": [sa.id, q.id]}, {})
    with pytest.raises(ValueError, match="takes one job"):       # (a refinement's particles: one job)
        jobs.new_job(prj, "CtfRefine", {"refine": [P["r3"].id, sa.id]}, {})
    assert len(prj.jobs()) == n + 1                              # (the queued Select only: nothing else was made)


def test_join_removed_when_the_job_cannot_be_made(P):
    prj, ex, ex2 = P["prj"], P["ex"], P["ex2"]
    n = len(prj.jobs())
    with pytest.raises(ValueError, match="without poses needs a reference"):   # helical, no poses, no map: refused
        jobs.new_job(prj, "Refine3D", {"particles": [ex.id, ex2.id]}, dict(helical_rise_a=4.7, helical_twist_deg=-1.2))
    assert len(prj.jobs()) == n                                  # the ParticleSets job and its extraction went too


def test_form_cards_and_line(P):
    prj, ex, big, sa, sb, r3 = P["prj"], P["ex"], P["big"], P["sa"], P["sb"], P["r3"]
    cards = {c["id"]: c for c in jobinputs.candidates(prj, "Refine3D", "particles")}
    assert cards[ex.id]["box"] == BOX and cards[big.id]["box"] == 2 * BOX and cards[sa.id]["box"] == BOX
    assert cards[sa.id]["apix"] == APIX
    r = jobinputs.resolve_text(prj, "Refine3D", {"particles": [str(sa.id), str(sb.id)]})
    jn = r["__join"]["particles"]
    assert jn["ok"] and jn["particles"] == 20 and jn["poses"]["id"] == r3.id and r["__pose_classes"] is False
    assert "20 particles joined" in r["particles"] and f"poses from Refine3D {r3.id:03d}" in r["particles"]
    r = jobinputs.resolve_text(prj, "Refine3D", {"particles": f"{ex.id}, {big.id}"})
    assert not r["__join"]["particles"]["ok"] and "differ in box" in r["particles"]
    r = jobinputs.resolve_text(prj, "InitialModel", {"class2d": [P["s2a"].id, P["s2b"].id]})
    assert r["__join"]["class2d"]["kind"] == "classes" and r["__join"]["class2d"]["classes"] == [1, 3, 4]
    # the job types' inputs say which take several jobs
    reg = jobs.registry()
    d = {i.name: jobspec.describe_input(reg["Refine3D"], i)["join"] for i in reg["Refine3D"].inputs}
    assert d["particles"] and not d["poses"]
    assert jobspec.describe_input(reg["InitialModel"], reg["InitialModel"].inputs[0])["join"]
    assert not any(jobspec.describe_input(reg["CtfRefine"], i)["join"] for i in reg["CtfRefine"].inputs)
    # prefill keeps a join as it is (no refinement's poses put in for it)
    pf = jobinputs.prefill(prj, "Refine3D", {"particles": [str(sa.id), str(sb.id)]})
    assert pf["inputs"]["particles"] == [str(sa.id), str(sb.id)] and "poses" not in pf["inputs"]


def test_python_api(P):
    import celeris as cel
    prj, sa, sb = P["prj"], P["sa"], P["sb"]
    p = cel.open(prj.root)
    r = p.run("Class3D", particles=[sa.id, sb.id], n_classes=2, wait=False)
    j = prj.job(r.id)
    assert j.status == "queued" and prj.job(j.params["particles"]).type == "ParticleSets"
    assert j.params["poses"] == P["r3"].id


def test_change_inputs_of_a_queued_job_to_a_join(P):
    from celeris.scheduler import change_inputs, queue_job
    prj, sa, sb = P["prj"], P["sa"], P["sb"]
    q = queue_job(prj, "Class3D", {"particles": sa.id}, {"n_classes": 2})
    new = change_inputs(prj, q, {"particles": [str(sa.id), str(sb.id)]})
    assert new.id != q.id and prj.job(new.params["particles"]).type == "ParticleSets"
    assert len(_uids(prj, prj.job(new.params["particles"]))) == 20


def test_a_failed_job_edited_to_a_join_that_then_fails_leaves_no_join(P, monkeypatch):
    """_remake_in_place (a failed job made again under its number with new
    inputs) could leave the ParticleSets join it made when a step after new_job failed. Checked: the undo removes
    the jobs made for it (its inputs numbered above the catalog's top before the make) - a join made here goes."""
    from celeris import scheduler
    prj, sa, sb, ex2 = P["prj"], P["prj"].job(P["sa"].id), P["sb"], P["ex2"]
    q = jobs.new_job(prj, "Class3D", {"particles": sa.id}, {"n_classes": 2}, "edit_join")
    prj.set_status(q, "failed", dict(error="x"))
    live = lambda: {int(r.id) for r in prj.jobs("ParticleSets").itertuples()             # noqa: E731
                    if prj.job(int(r.id)).status != "deleted"}
    before = live()

    def boom(*a, **k):
        raise RuntimeError("refused after the make")
    monkeypatch.setattr(scheduler, "_carry_run_params", boom)
    undone, real = [], jobinputs.undo_join
    monkeypatch.setattr(jobinputs, "undo_join", lambda project, made: (undone.extend(made), real(project, made)))
    with pytest.raises(ValueError, match="was not changed"):
        scheduler.edit_job(prj, q, inputs={"particles": [str(sa.id), str(sb.id), str(ex2.id)]})
    assert undone and all(prj.job(i).type == "ParticleSets" for i in undone)       # (a join was made, then undone)
    assert live() == before
    assert prj.job(q.id).status == "failed" and prj.job(q.id).params["particles"] == sa.id
