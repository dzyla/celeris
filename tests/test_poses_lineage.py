# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D poses found upstream of a particle job (jobinputs.poses_lineage): a Select of 2D classes of template-matched or
refined particles goes on to Reconstruct / Refine3D at those poses, joined by uid to the selected particles only; a
re-centred extraction in between passes them; a lineage with 2D poses alone is refused, naming the poses input; the
same rule makes a Live node's rounds. CPU only.

    pytest -q tests/test_poses_lineage.py
"""
import os

import numpy as np
import pytest

from celeris import jobinputs as ji
from celeris import jobs, jobspec
from celeris import pipeline as pl

from test_job_inputs import P, _maps, _poses              # noqa: F401 - the fixture
from test_templatematch_consumers import tm_project      # noqa: F401 - the fixture

Q = lambda *a, **k: None                                  # noqa: E731


def _class2d(prj, ex, uid, label="c"):
    c = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | dict(particles=ex.id), [ex], label)
    prj.table(c, "particles").write(dict(uid=np.asarray(uid, np.int64), cls=np.zeros(len(uid), np.int16)),
                                    np.ones(len(uid), np.uint32))
    prj.set_status(c, "finished", dict(particles=len(uid), classes=5))
    return prj.job(c.id)


@pytest.fixture(scope="module")
def tm_chain(tm_project):
    """TemplateMatch -> Extract (run) -> Class2D -> Select of 5 of the 9 particles."""
    prj, tj = tm_project["prj"], tm_project["tj"]
    ex = pl.extract_job(prj, tj, pl.ExtractSettings(raw_box=32))
    pl.run(prj, [ex])
    ex = prj.job(ex.id)
    uid = np.sort(np.asarray(prj.table(ex, "particles").read(["uid"])["uid"], np.int64))
    c2 = _class2d(prj, ex, uid)
    sel = prj.select(c2, uid[:5], "kept")
    return dict(tm_project, ex=ex, c2=c2, sel=prj.job(sel.id), uid=uid)


def test_select_of_2d_classes_finds_the_templatematch_poses(tm_chain):
    """The reported case: TemplateMatch -> Extract -> Class2D -> Select -> Reconstruct said "needs poses: the Select
    has none", though every selected particle has a pose in the TemplateMatch job."""
    from celeris.jobs_refine3d import _posed_particles
    prj, tj, sel, c2, ex = (tm_chain[k] for k in ("prj", "tj", "sel", "c2", "ex"))
    q, path, why = ji.poses_lineage(prj, sel)
    assert q.id == tj.id and [j.id for j in path] == [sel.id, c2.id, ex.id] and not why
    assert ji.poses_of(prj, c2).id == tj.id and ji.poses_of(prj, ex).id == tj.id
    assert "poses" not in ji.holds(prj, sel)                 # (found upstream, not held: 2D poses are no 3D poses)
    j = jobs.new_job(prj, "Reconstruct", {"particles": sel.id}, {"sharpen": False})
    assert j.params["poses"] == tj.id and j.params["particles"] == sel.id and j.params["poses_type"] == "TemplateMatch"
    # the explicit route gives the same job inputs and the same joined rows: only the selected particles
    e = jobs.new_job(prj, "Reconstruct", {"particles": sel.id, "poses": tj.id}, {"sharpen": False})
    assert (e.params["particles"], e.params["poses"]) == (j.params["particles"], j.params["poses"])
    a = _posed_particles(prj, j, prj.job(j.params["particles"]), tj, (), Q)
    b = _posed_particles(prj, e, prj.job(e.params["particles"]), tj, (), Q)
    assert sorted(a[1]["uid"]) == sorted(tm_chain["uid"][:5]) and a[0].N == 5
    assert np.array_equal(a[1]["uid"], b[1]["uid"]) and np.allclose(a[2], b[2]) and np.allclose(a[2], 0, atol=0.06)
    for k in ("rot", "tilt", "psi"):
        assert np.array_equal(a[1][k], b[1][k])
    # the form says where the poses come from; the chooser lists the Select
    cards = {c["id"]: c for c in ji.candidates(prj, "Reconstruct", "particles")}
    assert cards[sel.id]["poses"]["id"] == tj.id
    assert f"3D poses from TemplateMatch {tj.id:03d} via Class2D {c2.id:03d}, Extract {ex.id:03d}" in cards[sel.id]["text"]
    note = ji.resolve_text(prj, "Reconstruct", {"particles": sel.id})["particles"]
    assert f"3D poses from TemplateMatch {tj.id:03d} via Class2D {c2.id:03d}" in note and "5 particles" in note
    assert "poses from" not in ji.resolve_text(prj, "Class2D", {"particles": sel.id})["particles"]   # (2D takes none)
    # Refine3D starts from them; with another job's reference map the map alone starts it, as before
    r = jobs.new_job(prj, "Refine3D", {"particles": sel.id}, {})
    assert r.params["poses"] == tj.id
    assert jobs.check_job(prj, "Reconstruct", {"particles": sel.id})["inputs"]["poses"] == tj.id
    x = jobs.check_job(prj, "ExportParticles", {"particles": sel.id})         # an export: the 2D selection as it was
    assert x["inputs"].get("poses") in (None, "", 0), x


def test_one_rule_for_card_make_next_live_and_graph(tm_chain):
    """The default poses of a particle job are one answer everywhere (jobinputs.poses_of): the chooser's card, the
    job made (Reconstruct, ParticleCurve, BestMicrographs through reconstruct.default_poses; RebalanceViews), the Next
    steps, the Live template route's Reconstruct stage and the Jobs graph's draft note. Before, Reconstruct ran an
    Extract of template matches at the template poses while its card said "no 3D poses" and RebalanceViews refused."""
    from celeris import jobgraph, livesession as L, rebalance
    from celeris.reconstruct import default_poses
    prj, tj = tm_chain["prj"], tm_chain["tj"]
    for j in (tm_chain["ex"], tm_chain["sel"]):
        j = prj.job(j.id)
        want = ji.poses_of(prj, j).id
        assert want == tj.id
        assert default_poses(prj, j).id == want
        assert ji.resolve_particles(prj, j.id)["poses"].id == want
        for typ in ("Reconstruct", "ParticleCurve", "BestMicrographs", "Refine3D"):
            card = {c["id"]: c for c in ji.candidates(prj, typ, "particles")}[j.id]
            assert card["poses"]["id"] == want and f"TemplateMatch {tj.id:03d}" in card["text"], (typ, card)
            made = jobs.check_job(prj, typ, {"particles": j.id})
            assert made["ok"] and made["inputs"]["poses"] == want, (typ, made)
            assert f"3D poses from TemplateMatch {tj.id:03d}" in ji.resolve_text(prj, typ, {"particles": j.id})["particles"]
        assert rebalance._poses_input(prj, j.id)[2].id == want
        nxt = [x for x in ji.suggest_next(prj, j.id, limit=30) if x["type"] in ("Reconstruct", "Refine3D")]
        assert {x["type"] for x in nxt} == {"Reconstruct", "Refine3D"}, nxt
        assert all(x["inputs"] == {"particles": j.id, "poses": want} for x in nxt), nxt
        d = jobgraph.add_draft(prj, "Reconstruct", {"particles": str(j.id)})
        assert f"TemplateMatch {tj.id:03d}" in jobgraph.poses_note(prj, d["id"])
        assert jobgraph.run_draft(prj, d["id"]).params["poses"] == want
    # the Live template route: its Reconstruct stage asks the same rule about the Extract stage's job
    ex = prj.job(tm_chain["ex"].id)
    L.configure(prj, route="template")
    L.set_stage(prj, "pick", job=tj.id)
    L.set_stage(prj, "extract", job=ex.id)
    L.set_stage(prj, "reconstruct", state="running", options=dict(step=1))
    t = L._Tick(prj, Q)
    L._t_reconstruct(t)
    rec = t.job("reconstruct")
    assert rec is not None and rec.params["poses"] == ji.poses_of(prj, ex).id == tj.id
    # the extraction re-centred on a later refinement is still an extraction of the picker's matches: no waiting
    rf = _refinement(prj, ex, tm_chain["uid"], "later")
    prj.update_params(ex, recenter=rf.id)
    try:
        assert ji.poses_of(prj, prj.job(ex.id)).id == rf.id
        t = L._Tick(prj, Q)
        L._t_reconstruct(t)
        assert "waiting for TemplateMatch" not in str(t.st["reconstruct"].get("why"))
    finally:
        prj.update_params(prj.job(ex.id), recenter=None)
        prj.set_status(rf, "cancelled", {})
    ex = prj.job(ex.id)
    prj.update_params(ex, picks=None)                # no longer an extraction of its picks: the stage waits
    try:
        t = L._Tick(prj, Q)
        L._t_reconstruct(t)
        assert "waiting for TemplateMatch" in str(t.st["reconstruct"].get("why"))
    finally:
        prj.update_params(ex, picks=tj.id)
        L.set_stage(prj, "reconstruct", state="paused")
        prj.set_status(prj.job(rec.id), "cancelled", {})
        L.configure(prj, route="classical")          # (the module's project goes on to the node tests)


def test_refine3d_then_2d_then_select(P):
    prj, r3, ex = P["prj"], P["r3"], P["ex"]
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})                 # the refinement chosen as the particles
    assert c.params["particles"] == P["sel"].id and c.params[ji.POSES_FROM] == r3.id
    prj.table(c, "particles").write(dict(uid=np.arange(50, dtype=np.int64), cls=np.zeros(50, np.int16)),
                                    np.ones(50, np.uint32))
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    s = prj.select(c, np.arange(0, 50, 2), "views")
    q, path, _ = ji.poses_lineage(prj, s)
    assert q.id == r3.id and [j.id for j in path] == [s.id, c.id]
    j = jobs.new_job(prj, "Reconstruct", {"particles": s.id}, {"sharpen": False})
    assert j.params["poses"] == r3.id and j.params["particles"] == s.id
    # a Class2D of a Select of the refinement (its particles with their poses): through the Select
    s3 = prj.select(r3, np.arange(40), "of_r3")
    c3 = _class2d(prj, prj.job(s3.id), np.arange(40), "c_of_sel")
    assert ji.poses_of(prj, prj.select(c3, np.arange(10), "v")).id == r3.id
    # another reference map than the poses' own: the poses found upstream are no default (global search, as before);
    # the poses input says otherwise, and poses a Select holds itself stay
    assert jobs.check_job(prj, "Refine3D", {"particles": s.id})["inputs"].get("poses") == r3.id
    assert jobs.check_job(prj, "Refine3D", {"particles": s.id, "reference": r3.id})["inputs"].get("poses") == r3.id
    other = jobs.check_job(prj, "Refine3D", {"particles": s.id, "reference": P["im"].id})
    assert other["ok"] and other["inputs"].get("poses") in (None, "", 0)
    assert "no 3D poses" in ji.resolve_text(prj, "Refine3D", {"particles": s.id, "reference": P["im"].id})["particles"]
    kept = jobs.check_job(prj, "Refine3D", {"particles": s3.id, "reference": P["im"].id})
    assert kept["inputs"].get("poses") == r3.id
    # a map made at those poses (a local refinement from them) is in their frame: the poses stay the start
    same = jobs.check_job(prj, "Refine3D", {"particles": s.id, "reference": P["lr"].id})
    assert same["inputs"].get("poses") == r3.id and ji.same_frame(prj, P["lr"], r3) and not ji.same_frame(prj, P["im"], r3)


def test_a_recentred_extraction_passes_the_poses(P):
    """Re-extraction keeps the uids and the join takes each shift from the two box centres (jobs._posed_particles),
    so the poses the extraction was re-centred on go with a 2D selection of it."""
    prj, r3 = P["prj"], P["r3"]
    ex2 = prj.new_job("Extract", dict(picks=99, micrographs=98, recenter=r3.id, box=24, out_apix=2.0, box_a_used=48.0,
                                      particle_a=30.0, dark=True), [r3], "recentred")
    n = 50
    prj.table(ex2, "particles").write(dict(uid=np.arange(n, dtype=np.int64),
                                           x_a=np.arange(n, dtype=np.float32) * 100 + 3.0,       # centres moved
                                           y_a=np.full(n, -2.0, np.float32)), np.ones(n, np.uint32))
    prj.set_status(ex2, "finished", dict(particles=n, box=24))
    c = _class2d(prj, prj.job(ex2.id), np.arange(n), "c_re")
    s = prj.select(c, np.arange(20), "v_re")
    q, path, _ = ji.poses_lineage(prj, s)
    assert q.id == r3.id and [j.type for j in path] == ["Select", "Class2D", "Extract"]
    # a Class2D the extraction was re-centred on is walked through to the poses behind it
    ex3 = prj.new_job("Extract", dict(picks=99, micrographs=98, recenter=c.id, box=24, out_apix=2.0), [c], "re2")
    assert ji.poses_of(prj, prj.job(ex3.id)).id == r3.id
    # the shifts: aligned centre (the first extraction's + shift 0) - the new centre
    j = jobs.new_job(prj, "Reconstruct", {"particles": s.id}, {"sharpen": False})
    assert j.params["poses"] == r3.id
    from celeris.jobs_refine3d import pose_particles
    from celeris.jobs_sources import _centres
    u = np.arange(20)                                # (as _posed_particles: where the poses were found - here)
    t0 = _centres(prj, pose_particles(prj, r3), u) - _centres(prj, prj.job(j.params["particles"]), u)
    assert np.allclose(t0, [[-3.0, 2.0]] * 20, atol=1e-4)


def test_2d_only_lineage_is_refused_naming_the_poses_input(P):
    prj, sel = P["prj"], P["sel"]                    # Select of a Class2D of a plain extraction
    assert ji.poses_lineage(prj, sel)[0] is None and ji.poses_of(prj, P["c2"]) is None
    with pytest.raises(ValueError) as e:
        jobs.new_job(prj, "Reconstruct", {"particles": sel.id})
    msg = str(e.value)
    assert "Reconstruct needs 3D poses" in msg and sel.name in msg and "no job its particles came from has any" in msg
    assert "Give the poses input" in msg and "2D class poses are not 3D poses" in msg
    card = {c["id"]: c for c in ji.candidates(prj, "Reconstruct", "particles")}[sel.id]
    assert card["poses"] is None and "no 3D poses" in card["text"]
    assert jobs.new_job(prj, "Reconstruct", {"particles": sel.id, "poses": P["r3"].id}).params["poses"] == P["r3"].id


def test_joined_sets_pass_poses_only_when_they_agree(P):
    prj, r3 = P["prj"], P["r3"]
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    prj.table(c, "particles").write(dict(uid=np.arange(50, dtype=np.int64), cls=np.zeros(50, np.int16)),
                                    np.ones(50, np.uint32))
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    a, b = prj.select(c, np.arange(10), "a"), prj.select(c, np.arange(10, 20), "b")
    ps = prj.new_job("ParticleSets", dict(particles=[str(a.id), str(b.id)], source=P["ex"].id), [a, b], "join")
    assert ji.poses_of(prj, ps).id == r3.id
    mixed = prj.new_job("ParticleSets", dict(particles=[str(a.id), str(P["sel"].id)], source=P["ex"].id), [a], "mix")
    q, _, why = ji.poses_lineage(prj, mixed)
    assert q is None and "do not all have 3D poses" in why
    two = prj.new_job("ParticleSets", dict(particles=[str(a.id), str(P["lr"].id)], source=P["ex"].id), [a], "two")
    assert ji.poses_lineage(prj, two)[0] is None and "different jobs" in ji.poses_lineage(prj, two)[2]


# ------------------------------------------------------------------------------------------------ Live nodes
def _rounds(p, bid, typ):
    return sorted(int(i) for i in p.jobs(typ)["id"] if p.job(int(i)).params.get("live_branch") == bid)


def _live_chain(p, ex, particles_ref, monkeypatch):
    """Live nodes Class2D (on particles_ref) -> Select -> Reconstruct, each round finished by hand; returns the
    Reconstruct round's job, the Select round and the Class2D round."""
    from celeris import jobgraph, livebranch as B, livesession as L
    L._sizes.clear()
    L._folder.clear()
    for bid in list(B.branches(p)):                   # (the module's project: an earlier test's nodes and rounds go)
        B.drop(p, bid)
    for i in p.jobs()["id"]:
        if p.job(int(i)).status == "queued":
            p.set_status(p.job(int(i)), "cancelled", {})
    d = jobgraph.add_draft(p, "Class2D", {"particles": str(particles_ref)}, {"n_classes": 4}, label="views")
    a = B.add(p, d["id"], dict(mode="every_n", n=1))["id"]
    L.tick(p)
    assert _rounds(p, a, "Class2D"), B.branches(p)[a]
    (c,) = _rounds(p, a, "Class2D")
    c = p.job(c)
    im = p.job(int(c.params["particles"]))
    uid = np.sort(np.asarray(p.selected_uids(im) if im.type == "Select" else
                             p.table(im, "particles").read(["uid"])["uid"], np.int64))
    p.table(c, "particles").write(dict(uid=uid, cls=(np.arange(len(uid)) % 4).astype(np.int16)),
                                  np.ones(len(uid), np.uint32))
    p.set_status(c, "finished", dict(particles=len(uid), classes=4))
    d = jobgraph.add_draft(p, "Select", {"source": str(c.id)})
    b = B.add(p, d["id"], dict(mode="after"))["id"]
    L.tick(p)
    (s,) = _rounds(p, b, "Select")
    p.select(c, uid[:5], job=s)                       # (the round's choice, written as its run does)
    s = p.job(s)
    assert s.status == "finished" and len(p.selected_uids(s)) == 5
    # the Reconstruct draft on the Select round: its particles socket alone is wired
    d = jobgraph.add_draft(p, "Reconstruct", {"particles": str(s.id)}, {"sharpen": False})
    note = jobgraph.poses_note(p, d["id"])
    r = B.add(p, d["id"], dict(mode="after"))["id"]
    assert B.branches(p)[r]["inputs"] == {"particles": {"branch": b}}
    L.tick(p)
    (j,) = _rounds(p, r, "Reconstruct")
    return p.job(j), s, c, note, uid


def test_live_nodes_take_the_templatematch_poses_through_2d(tm_project, monkeypatch):
    """A Live graph TemplateMatch -> Extract -> Class2D node -> Select node -> Reconstruct node: the Reconstruct
    round is made at the TemplateMatch poses of the selected particles (the nodes are made by jobs.new_job and wired
    by jobinputs.input_refusal: the one rule)."""
    from celeris import livesession as L
    from celeris.jobs_refine3d import _posed_particles
    p, tj, mc = tm_project["prj"], tm_project["tj"], tm_project["mc"]
    ex = pl.extract_job(p, tj, pl.ExtractSettings(raw_box=32))
    pl.run(p, [ex])
    ex = p.job(ex.id)
    for k, j in (("import", p.job(mc.params["movies"])), ("motion", mc), ("pick", tj), ("extract", ex)):
        L.set_stage(p, k, job=j.id, state="running")
    j, s, c, note, uid = _live_chain(p, ex, ex.id, monkeypatch)
    assert j.params["poses"] == tj.id and j.params["poses_type"] == "TemplateMatch" and j.params["particles"] == s.id
    assert note.startswith(f"3D poses from TemplateMatch {tj.id:03d} via Class2D {c.id:03d}")
    src, poses = _posed_particles(p, j, s, tj, (), Q)[:2]
    assert src.N == 5 and sorted(poses["uid"]) == sorted(uid[:5])
    # wiring the Select's particles into a Refine3D draft is accepted, and says where its poses come from
    from celeris import jobgraph
    d = jobgraph.add_draft(p, "Refine3D", {})
    out = jobgraph.wire(p, d["id"], "particles", s.id)
    assert out["action"] == "draft" and out["note"].startswith(f"3D poses from TemplateMatch {tj.id:03d}")


def test_live_nodes_take_a_refinement_poses_through_2d(tm_project, monkeypatch):
    """The same with a refinement upstream: the Class2D node classifies the refine stage's particles, the Reconstruct
    node on a selection of its classes is made at the refinement's poses."""
    from celeris import livesession as L
    p, tj, mc, mid = tm_project["prj"], tm_project["tj"], tm_project["mc"], tm_project["mid"]
    ex = pl.extract_job(p, tm_project["tj"], pl.ExtractSettings(raw_box=32))
    pl.run(p, [ex])
    ex = p.job(ex.id)
    uid = np.sort(np.asarray(p.table(ex, "particles").read(["uid"])["uid"], np.int64))
    rf = p.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=ex.id), [ex], "r")
    cols = _poses(len(uid), np.random.default_rng(2))
    cols["uid"] = uid
    p.table(rf, "particles").write(cols, np.full(len(uid), mid, np.uint32))
    _maps(rf)
    p.set_status(rf, "finished", dict(resolution_a=8.0, sym="C1", particles=len(uid), box=32, apix=4.0))
    for k, j in (("import", p.job(mc.params["movies"])), ("motion", mc), ("pick", tj), ("extract", ex), ("refine", rf)):
        L.set_stage(p, k, job=j.id, state="running" if k != "refine" else "paused")
    j, s, c, note, _ = _live_chain(p, ex, rf.id, monkeypatch)
    assert c.params[ji.POSES_FROM] == rf.id and c.params["particles"] == ex.id
    assert j.params["poses"] == rf.id and j.params["particles"] == s.id
    assert note.startswith(f"3D poses from Refine3D {rf.id:03d} via Class2D {c.id:03d}")



def test_poses_from_survives_a_rerun_and_a_copy(P):
    """poses_from is a stored setting of the Class2D job (hidden from the form, filled when the job is made): a rerun
    and a copy keep it, other particles reset it."""
    prj, r3 = P["prj"], P["r3"]
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    assert c.params["poses_from"] == r3.id and jobs.settings_of(c, jobs.Class2DSettings).poses_from == r3.id
    again, _ = jobs.rerun(prj, c.id)                                        # the stored parameters, as they are
    assert again.id != c.id and again.params["poses_from"] == r3.id and again.params["particles"] == P["sel"].id
    import dataclasses
    st = dataclasses.asdict(jobs.settings_as_stored(prj.job(c.id), jobs.Class2DSettings))   # a copy: the form's values
    dup = jobs.new_job(prj, "Class2D", {"particles": c.params["particles"]}, st)
    assert dup.params["poses_from"] == r3.id
    prj.table(dup, "particles").write(dict(uid=np.arange(50, dtype=np.int64), cls=np.zeros(50, np.int16)),
                                      np.ones(50, np.uint32))
    prj.set_status(dup, "finished", dict(particles=50, classes=5))
    assert ji.poses_of(prj, prj.select(dup, np.arange(10), "v")).id == r3.id
    other = jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, st)     # other particles: not that job's poses
    assert other.params["poses_from"] == 0
    assert jobs.new_job(prj, "Class2D", {"particles": P["sel"].id}).params["poses_from"] == 0
    from celeris import uimeta
    assert "poses_from" in uimeta.HIDDEN_SETTINGS["Class2D"]


def test_any_other_start_map_leaves_upstream_poses_out(P, tmp_path):
    """One rule (jobinputs.start_maps): a reference job, HeteroRefine's references and a reference map file all
    start the job from that map; poses found upstream in another frame are then no default."""
    from celeris.maputil import write_mrc
    prj, r3, lr = P["prj"], P["r3"], P["im"]      # (lr: an ab initio map, a frame of its own)
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    prj.table(c, "particles").write(dict(uid=np.arange(50, dtype=np.int64), cls=np.zeros(50, np.int16)),
                                    np.ones(50, np.uint32))
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    s = prj.select(c, np.arange(0, 50, 2), "views")
    reg = jobs.registry()
    assert ji.start_maps(reg["Refine3D"], {"reference": lr.id}, {}) == [("job", str(lr.id), 0)]
    assert ji.start_maps(reg["HeteroRefine"], {}, {"references": [str(lr.id), str(r3.id)]}) == [
        ("job", str(lr.id), 0), ("job", str(r3.id), 0)]
    f = str(tmp_path / "ref.mrc")
    write_mrc(f, np.zeros((24, 24, 24), np.float32), 2.0)
    assert ji.start_maps(reg["Refine3D"], {}, {"reference_map": f}) == [("file", f, 0)]
    left = lambda t, ins, st=None: ji.inherited_start_left(prj, reg[t], prj.job(s.id), r3, ins, reg, st or {})   # noqa: E731
    assert not left("Refine3D", {}) and not left("Refine3D", {"reference": r3.id})
    assert left("Refine3D", {"reference": lr.id}) and left("Refine3D", {}, {"reference_map": f})
    assert left("LocalRefine", {"reference": lr.id}) and left("Class3D", {"reference": lr.id})
    assert left("HeteroRefine", {"references": [str(lr.id), str(lr.id)]})
    assert left("HeteroRefine", {}, {"references": [str(r3.id), str(lr.id)]})
    assert not left("HeteroRefine", {"references": [str(r3.id), str(r3.id)]})
    made = jobs.check_job(prj, "Refine3D", {"particles": s.id}, {"reference_map": f})
    assert made["ok"] and made["inputs"].get("poses") in (None, "", 0), made
    het = jobs.check_job(prj, "HeteroRefine", {"particles": s.id, "references": [str(lr.id), str(lr.id)]})
    assert het["inputs"].get("poses") in (None, "", 0), het          # (refused or made: never at r3's poses unasked)
    assert "poses from" not in ji.resolve_text(prj, "Refine3D", {"particles": s.id}, {"reference_map": f})["particles"]


def test_a_run_says_where_its_poses_come_from(tm_chain):
    """Never silent: a job running at poses found upstream of its particles says so in its log and its summary."""
    from celeris.project import logged, upstream_poses_text
    prj, tj, sel, c2, ex = (tm_chain[k] for k in ("prj", "tj", "sel", "c2", "ex"))
    j = jobs.new_job(prj, "Reconstruct", {"particles": sel.id}, {"sharpen": False})
    want = f"TemplateMatch {tj.id:03d} via Select {sel.id:03d}, Class2D {c2.id:03d}, Extract {ex.id:03d}"
    assert upstream_poses_text(prj, j) == want
    lines = []

    @logged
    def run(project, job, log=print):
        project.set_status(job, "finished", dict(particles=5))
        return dict(particles=5)
    out = run(prj, j, log=lines.append)
    assert any(f"starting from the 3D poses of {want}" in str(x) for x in lines), lines
    assert out["poses_upstream"] == want and prj.summary_of(prj.job(j.id))["poses_upstream"] == want
    e = jobs.new_job(prj, "Reconstruct", {"particles": tj.id and sel.id, "poses": tj.id}, {"sharpen": False})
    assert upstream_poses_text(prj, e) == want                   # (the same poses given by hand: the same line)
    own = jobs.new_job(prj, "Refine3D", {"particles": ex.id, "reference": tj.id, "poses": "none"}, {})
    assert upstream_poses_text(prj, own) == ""


# ------------------------------------------------------------------------------------- review of the first version
def _refinement(prj, ex, uid, label, rng=None):
    r = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=ex.id), [ex], label)
    cols = _poses(len(uid), rng or np.random.default_rng(3))
    cols["uid"] = np.asarray(uid, np.int64)
    prj.table(r, "particles").write(cols, np.ones(len(uid), np.uint32))
    _maps(r)
    prj.set_status(r, "finished", dict(resolution_a=4.0, sym="C1", particles=len(uid), box=24, apix=2.0))
    return prj.job(r.id)


def _extract(prj, uid, label, **params):
    ex = prj.new_job("Extract", dict(picks=99, micrographs=98, box=24, out_apix=2.0, box_a_used=48.0,
                                     particle_a=30.0, dark=True, **params), [], label)
    prj.table(ex, "particles").write(dict(uid=np.asarray(uid, np.int64), x_a=np.asarray(uid, np.float32) * 100,
                                          y_a=np.zeros(len(uid), np.float32)), np.ones(len(uid), np.uint32))
    prj.set_status(ex, "finished", dict(particles=len(uid), box=24))
    return prj.job(ex.id)


def test_the_nearest_poses_job_that_covers_the_particles(P):
    """A Class2D keeps the refinement chosen as its particles but classifies every image behind it: an extraction
    re-centred on it with a selection from another alignment took the first one, which has poses for part of the
    selection only. The nearest poses job covering every particle is taken; partial coverage is counted on the card."""
    prj, lr = P["prj"], P["lr"]                                           # lr: poses of all 60
    A = _refinement(prj, P["sel"], np.arange(46), "A")                    # poses of 46 of the 50
    c = jobs.new_job(prj, "Class2D", {"particles": A.id})
    assert c.params["poses_from"] == A.id
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    sel_b = prj.select(lr, np.arange(50), "of_lr")
    ex2 = _extract(prj, np.arange(50), "re", recenter=c.id, select=sel_b.id)
    cand = [q.id for q, _ in ji.poses_candidates(prj, ex2)[0]]
    assert cand == [A.id, lr.id]
    assert ji.poses_coverage(prj, ex2, A) == (46, 50) and ji.poses_coverage(prj, ex2, lr) == (50, 50)
    assert ji.poses_of(prj, ex2).id == lr.id
    ex3 = _extract(prj, np.arange(50), "re_only", recenter=c.id)          # only A upstream: taken, the count said
    assert ji.poses_of(prj, ex3).id == A.id
    note = ji.resolve_text(prj, "Reconstruct", {"particles": ex3.id})["particles"]
    assert f"46 of 50 particles have poses in Refine3D {A.id:03d}" in note, note
    # a default that would drop most of the particles is no default: 10 and 11 of 100 (the larger one was taken)
    few = [_refinement(prj, P["sel"], np.arange(n), f"few{n}") for n in (10, 11)]
    c10 = jobs.new_job(prj, "Class2D", {"particles": few[0].id})
    prj.set_status(c10, "finished", dict(particles=50, classes=5))
    s11 = prj.select(few[1], np.arange(11), "of_11")
    ex5 = _extract(prj, np.arange(50), "re_few", recenter=c10.id, select=s11.id)
    q, path, why = ji.poses_lineage(prj, ex5)
    assert q is None and "has 3D poses for 10 of its 50 particles only" in why, (q, why)
    assert jobs.check_job(prj, "Reconstruct", {"particles": ex5.id})["inputs"].get("poses") is None
    with pytest.raises(ValueError, match="for 10 of its 50 particles only"):
        jobs.new_job(prj, "Reconstruct", {"particles": ex5.id}, {"sharpen": False})
    assert jobs.check_job(prj, "Reconstruct", {"particles": ex5.id, "poses": few[1].id})["ok"]     # asked: used


def test_a_selection_of_a_selection_names_the_job_with_the_poses(P):
    prj, het = P["prj"], P["het"]
    sub = prj.select(P["sel3"], np.arange(0, 50, 6), "sub_of_sel3")       # a Select of a Select of 3D classes
    assert ji.poses_of(prj, sub).id == het.id and ji.poses_lineage(prj, sub)[1] == []
    assert jobs.check_job(prj, "Reconstruct", {"particles": sub.id})["inputs"]["poses"] == het.id


def test_a_looping_source_chain_and_a_deep_one(P):
    prj, r3 = P["prj"], P["r3"]
    a = prj.select(P["c2"], np.arange(5), "loop_a")
    b = prj.select(a, np.arange(5), "loop_b")
    prj.update_params(prj.job(a.id), source=b.id)                         # a -> b -> a
    a, b = prj.job(a.id), prj.job(b.id)
    assert "poses" not in ji.holds(prj, a) and ji.poses_of(prj, a) is None and ji.poses_of(prj, b) is None
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    s = prj.select(c, np.arange(40), "deep_0")
    for k in range(30):                                                    # 30 selections of selections
        s = prj.select(s, np.arange(40 - k), f"deep_{k + 1}")
    q, path, _ = ji.poses_lineage(prj, s)
    assert q.id == r3.id and len(path) == 32


def test_shared_ancestry_is_walked_once(P):
    """Re-extractions re-centred on a Class2D with a selection of that same Class2D, level after level: every job on
    the way is looked up a few times, not once per path (1,531 lookups for 25 jobs before)."""
    prj, r3 = P["prj"], P["r3"]
    seen = []
    real = prj.job

    class Counting:
        def __getattr__(self, k):
            return getattr(prj, k)

        def job(self, ref):
            seen.append(ref)
            return real(ref)
    for root in ({}, dict(recenter=r3.id)):          # no poses at the root (every way up is tried), then some
        ex = _extract(prj, np.arange(20), "l0", **root)
        for k in range(8):
            c = _class2d(prj, ex, np.arange(20), f"c{k}")
            s = prj.select(c, np.arange(20), f"s{k}")
            ex = _extract(prj, np.arange(20), f"l{k + 1}", recenter=c.id, select=s.id)
        del seen[:]
        q = ji.poses_of(Counting(), ex)
        assert (q.id if q else None) == root.get("recenter") and len(seen) < 150, len(seen)
    cp = ji.Cached(prj)                                                    # one catalog read: the walk is kept
    assert ji.poses_of(cp, ex).id == r3.id and ex.id in vars(cp)["_poses_memo"]


def test_class2d_poses_from_is_an_input(P):
    prj, r3 = P["prj"], P["r3"]
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    assert r3.id in c.inputs and c.name in prj.dependents(r3.id)           # (not deleted from under it)
    again, _ = jobs.rerun(prj, c.id)
    assert r3.id in again.inputs and again.params["poses_from"] == r3.id


def test_a_join_of_two_pose_sources_is_checked_as_the_join(P):
    prj, r3 = P["prj"], P["r3"]
    B = _refinement(prj, P["sel"], np.arange(50), "B")
    sels = []
    for q, lo in ((r3, 0), (B, 25)):
        c = jobs.new_job(prj, "Class2D", {"particles": q.id})
        prj.table(c, "particles").write(dict(uid=np.arange(50, dtype=np.int64), cls=np.zeros(50, np.int16)),
                                        np.ones(50, np.uint32))
        prj.set_status(c, "finished", dict(particles=50, classes=5))
        sels.append(prj.select(c, np.arange(lo, lo + 25), f"half_{q.id}"))
    assert [ji.poses_of(prj, s).id for s in sels] == [r3.id, B.id]
    out = jobs.check_job(prj, "Reconstruct", {"particles": [str(s.id) for s in sels]})
    assert out["inputs"].get("poses") in (None, "", 0), out               # (was the first selection's: r3)


def test_a_join_keeps_upstream_poses_as_upstream(tm_chain):
    """ParticleSets joined two 2D selections of template matches as "the poses it kept": the set then held poses of
    its own and the start-map and export guards no longer applied."""
    from celeris import particlesets as ps
    prj, tj, c2, uid = tm_chain["prj"], tm_chain["tj"], tm_chain["c2"], tm_chain["uid"]
    a, b = prj.select(c2, uid[:3], "j_a"), prj.select(c2, uid[3:7], "j_b")
    j = jobs.new_job(prj, "ParticleSets", {"particles": [str(a.id), str(b.id)]}, {})
    ps.run_particlesets(prj, j, log=Q)
    j = prj.job(j.id)
    assert j.params.get("poses") in (None, "", 0) and j.params[ji.POSES_INHERITED] == tj.id
    assert "poses" not in ji.holds(prj, j)
    q, path, _ = ji.poses_lineage(prj, j)
    assert q.id == tj.id and path and path[0].id == j.id                   # found upstream, said so
    assert jobs.check_job(prj, "Reconstruct", {"particles": j.id})["inputs"]["poses"] == tj.id
    x = jobs.check_job(prj, "ExportParticles", {"particles": j.id})
    assert x["inputs"].get("poses") in (None, "", 0), x


def test_an_export_keeps_its_class_filter(tm_chain):
    """check_made found the upstream poses again through default_poses and dropped "classes" (a TemplateMatch has
    none): an export of class 1 of a 2D selection exported every selected particle."""
    prj, sel = tm_chain["prj"], tm_chain["sel"]
    x = jobs.check_job(prj, "ExportParticles", {"particles": sel.id}, {"classes": [1]})
    assert x["inputs"].get("poses") in (None, "", 0)
    assert list(x["settings"].get("classes") or []) == [1] or not x["ok"], x


# ------------------------------------------------------------------------------------------------------ frames
def _left(prj, s, q, typ, ins=None, st=None):
    reg = jobs.registry()
    return ji.inherited_start_left(prj, reg[typ], prj.job(s.id), q, ins or {}, reg, st or {})


def _sel_2d_of(prj, q, n=50):
    """A selection of 2D classes of the particles of alignment job q."""
    c = jobs.new_job(prj, "Class2D", {"particles": q.id})
    prj.table(c, "particles").write(dict(uid=np.arange(n, dtype=np.int64), cls=np.zeros(n, np.int16)),
                                    np.ones(n, np.uint32))
    prj.set_status(c, "finished", dict(particles=n, classes=5))
    return prj.select(c, np.arange(0, n, 2), f"views_of_{q.id}")


def test_a_file_is_never_read_as_a_job(P, tmp_path):
    """A map file from elsewhere whose name starts with the poses job's number was taken for that job's map."""
    from celeris import mapframe
    from celeris.maputil import write_mrc
    prj, r3 = P["prj"], P["r3"]
    s = _sel_2d_of(prj, r3)
    f = str(tmp_path / f"{r3.id:03d}_rotated.mrc")
    write_mrc(f, np.zeros((24, 24, 24), np.float32), 2.0)
    assert mapframe.frame_of_file(prj, f) is None and mapframe.job_of_file(prj, f) is None
    assert _left(prj, s, r3, "Refine3D", st={"reference_map": f})
    assert jobs.check_job(prj, "Refine3D", {"particles": s.id}, {"reference_map": f})["inputs"].get("poses") is None
    own = r3.find("map.mrc")                              # the poses job's own map file: its frame, once recorded
    assert mapframe.frame_of_file(prj, own) is None       # (no record: a file of unknown frame)
    mapframe.record(prj, r3)
    assert mapframe.job_of_file(prj, own).id == r3.id and mapframe.frame_of_file(prj, own) == mapframe.frame(prj, r3)
    assert not _left(prj, s, r3, "Refine3D", st={"reference_map": own})
    copy = os.path.join(os.path.dirname(prj.job(P["im"].id).path), f"{r3.id:03d}_copy.mrc")      # in no job's folder
    write_mrc(copy, np.zeros((24, 24, 24), np.float32), 2.0)
    assert mapframe.frame_of_file(prj, copy) is None


def test_a_job_records_the_frame_of_its_maps(P):
    from celeris import mapframe
    from celeris.project import logged
    prj, r3, het = P["prj"], P["r3"], P["het"]
    assert mapframe.frame(prj, r3) == f"j{r3.id}" and mapframe.recorded(r3) is None
    rec = mapframe.record(prj, r3)
    assert rec["frames"]["0"] == f"j{r3.id}" and rec["files"][mapframe._rel(r3, os.path.realpath(r3.find("map.mrc")))] == f"j{r3.id}"
    assert mapframe.recorded(prj.job(r3.id))["files"][mapframe._rel(r3, os.path.realpath(r3.find("half1_unfil.mrc")))] == f"j{r3.id}"
    rec = mapframe.record(prj, het)                       # made at r3's poses: every class in r3's frame
    assert set(rec["frames"].values()) == {f"j{r3.id}"} and rec["files"][mapframe._rel(het, os.path.realpath(het.find("class02_map.mrc")))] == f"j{r3.id}"
    j = jobs.new_job(prj, "Reconstruct", {"particles": P["sel"].id, "poses": r3.id}, {"sharpen": False})

    @logged
    def run(project, job, log=print):
        _maps(job)
        project.set_status(job, "finished", dict(particles=5))
        return dict(particles=5)
    run(prj, j, log=Q)                                    # every run writes its record
    assert mapframe.recorded(prj.job(j.id))["files"][mapframe._rel(j, os.path.realpath(prj.job(j.id).find("map.mrc")))] == f"j{r3.id}"


def test_a_turned_or_separate_frame_leaves_the_poses_out(P):
    """Decided by the frame ids, not by which job a reference names: a refinement that turned its start into a
    symmetry frame, a HeteroRefine that searched each reference anew and another ab initio model are other frames."""
    from celeris import mapframe
    prj, r3, im = P["prj"], P["r3"], P["im"]
    s = _sel_2d_of(prj, r3)
    turned = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="D2")) | dict(
        particles=P["sel"].id, poses=r3.id), [P["sel"], r3], "d2")
    prj.table(turned, "particles").write(_poses(50, np.random.default_rng(5)), np.ones(50, np.uint32))
    _maps(turned)
    prj.set_status(turned, "finished", dict(resolution_a=3.0, sym="D2", particles=50, symmetry_frame=dict(
        kept_frame=False, rotation_deg=31.0, rotation=[[0, 1, 0], [1, 0, 0], [0, 0, -1]])))
    turned = prj.job(turned.id)
    assert mapframe.frame(prj, turned) == f"j{turned.id}" != mapframe.frame(prj, r3)
    rec = mapframe.record(prj, turned)
    assert rec["turned"]["from"] == f"j{r3.id}" and rec["turned"]["rotation_deg"] == 31.0
    assert _left(prj, s, r3, "Refine3D", {"reference": turned.id})
    kept = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="D2")) | dict(
        particles=P["sel"].id, poses=r3.id), [P["sel"], r3], "d2_kept")
    _maps(kept)
    prj.set_status(kept, "finished", dict(resolution_a=3.0, sym="D2", symmetry_frame=dict(kept_frame=True)))
    assert not _left(prj, s, r3, "Refine3D", {"reference": kept.id})
    # HeteroRefine searching all orientations against two references: class k is in reference k's frame
    hg = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True,
                                          references=[str(im.id), str(r3.id)]), [P["sel"], r3, im], "het_global")
    for k in (1, 2):
        _maps(hg, f"class{k:02d}_")
    prj.set_status(hg, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=30, share=0.6), dict(cls=2, particles=20, share=0.4)]))
    hg = prj.job(hg.id)
    assert mapframe.frame(prj, hg, 1) == mapframe.frame(prj, im) and mapframe.frame(prj, hg, 2) == f"j{r3.id}"
    assert mapframe.frame(prj, hg, 0) is None
    assert _left(prj, s, r3, "Refine3D", {"reference": f"{hg.id}:1"})
    assert not _left(prj, s, r3, "Refine3D", {"reference": f"{hg.id}:2"})
    assert _left(prj, s, r3, "HeteroRefine", st={"references": [f"{hg.id}:1", f"{hg.id}:2"]})
    # two ab initio models: each its own frame; the poses of a 2D selection of both are in no single one
    im2 = prj.new_job("InitialModel", dict(class2d=P["c2"].id, n_models=2), [P["c2"]], "two")
    prj.table(im2, "particles").write(_poses(50, np.random.default_rng(6), cls=(np.arange(50) % 2).astype(np.int16)),
                                      np.ones(50, np.uint32))
    for k in (1, 2):
        _maps(im2, f"class{k:02d}_")
    prj.set_status(im2, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=25, share=0.5), dict(cls=2, particles=25, share=0.5)]))
    im2 = prj.job(im2.id)
    assert mapframe.frame(prj, im2, 1) != mapframe.frame(prj, im2, 2) and mapframe.frame(prj, im2) is None
    s2 = _sel_2d_of(prj, im2)                              # particles of both models (uids 0, 2, 4 ... of 0..49)
    assert ji.poses_of(prj, s2).id == im2.id and ji.poses_classes(prj, s2, im2) == (1,)
    # (every second uid: all of model 1) - their class is traced by uid: model 1's map keeps the poses, model 2's
    # does not
    assert not _left(prj, s2, im2, "Refine3D", {"reference": f"{im2.id}:1"})
    assert _left(prj, s2, im2, "Refine3D", {"reference": f"{im2.id}:2"})
    assert jobs.check_job(prj, "Refine3D", {"particles": s2.id, "reference": f"{im2.id}:1"})["inputs"]["poses"] == im2.id
    assert jobs.check_job(prj, "Refine3D", {"particles": s2.id, "reference": f"{im2.id}:2"})["inputs"].get("poses") is None
    c = prj.job(int(prj.job(s2.id).params["source"]))
    mixed = prj.select(c, np.arange(0, 12), "both_models")                 # particles of both: no single frame
    assert ji.poses_classes(prj, mixed, im2) == (1, 2)
    assert _left(prj, mixed, im2, "Refine3D", {"reference": f"{im2.id}:1"})
    late = prj.new_job("Select", dict(source=c.id), [c], "not_yet")        # no table yet: not traced, unknown
    assert ji.poses_classes(prj, prj.job(late.id), im2) == () and _left(prj, late, im2, "Refine3D",
                                                                        {"reference": f"{im2.id}:1"})
    # the same for a HeteroRefine that searched every orientation per reference: class 2 particles and its class 2 map
    c_h = jobs.new_job(prj, "Class2D", {"particles": hg.id})
    prj.table(hg, "particles").write(_poses(50, np.random.default_rng(7), cls=(np.arange(50) % 2).astype(np.int16)),
                                     np.ones(50, np.uint32))
    prj.table(c_h, "particles").write(dict(uid=np.arange(50, dtype=np.int64), cls=np.zeros(50, np.int16)),
                                      np.ones(50, np.uint32))
    prj.set_status(c_h, "finished", dict(particles=50, classes=5))
    odd = prj.select(c_h, np.arange(1, 50, 2), "class2_particles")
    assert ji.poses_of(prj, odd).id == hg.id and ji.poses_classes(prj, odd, hg) == (2,)
    assert not _left(prj, odd, hg, "Refine3D", {"reference": f"{hg.id}:2"})
    assert not _left(prj, odd, hg, "Refine3D", {"reference": r3.id})        # (class 2 is in r3's frame)
    assert _left(prj, odd, hg, "Refine3D", {"reference": f"{hg.id}:1"})


def test_maps_made_at_the_poses_keep_them(P):
    """Frame-preserving jobs carry the id: a resampled or sharpened map, the template the picks were matched with,
    a 3D classification at those poses."""
    from celeris import mapframe
    prj, r3 = P["prj"], P["r3"]
    s = _sel_2d_of(prj, r3)
    f3 = mapframe.frame(prj, r3)

    def job(typ, params, ins, label):
        j = prj.new_job(typ, params, ins, label)
        _maps(j)
        prj.set_status(j, "finished", dict(particles=50))
        return prj.job(j.id)
    same = [job("VolumeTools", dict(map=r3.id, operation="resample", apix=4.0), [r3], "resampled"),
            job("VolumeTools", dict(map=r3.id, operation="filter"), [r3], "filtered"),
            job("VolumeTools", dict(map=r3.id, operation="crop_pad", centre_on="none", box=32), [r3], "padded"),
            job("Sharpen", dict(refine=r3.id), [r3], "sharp"),
            job("DensityModify", dict(maps=r3.id), [r3], "dm"),
            job("Reconstruct", dict(particles=P["sel"].id, poses=r3.id), [P["sel"], r3], "rec"),
            P["lr"], P["het"]]
    for j in same:
        assert mapframe.frame(prj, j, 1 if j.type == "HeteroRefine" else 0) == f3, j.name
        if j.type != "HeteroRefine":
            assert not _left(prj, s, r3, "Refine3D", {"reference": j.id}), j.name
    moved = [job("VolumeTools", dict(map=r3.id, operation="flip_hand"), [r3], "mirrored"),
             job("VolumeTools", dict(map=r3.id, operation="shift", centre_on="com"), [r3], "shifted"),
             job("ImportMap", dict(), [], "imported"), P["im"]]
    for j in moved:
        assert mapframe.frame(prj, j) == f"j{j.id}" != f3 and _left(prj, s, r3, "Refine3D", {"reference": j.id}), j.name
    onto = job("VolumeTools", dict(map=P["im"].id, operation="align", reference=r3.id), [P["im"], r3], "aligned")
    assert mapframe.frame(prj, onto) == f3                       # aligned onto r3's map: r3's frame
    # template matches against r3's map: the picks' poses are in r3's frame, so r3 itself as the reference keeps them
    tm = prj.new_job("TemplateMatch", dict(micrographs=98, template=r3.id), [r3], "tm")
    assert mapframe.frame(prj, tm) == f3
    # a 3D classification at r3's poses, then 2D on its particles: r3 as the reference is in the poses' frame
    c3 = prj.new_job("Class3D", dict(particles=P["sel"].id, poses=r3.id, n_classes=2), [P["sel"], r3], "c3")
    prj.table(c3, "particles").write(_poses(50, np.random.default_rng(8), cls=(np.arange(50) % 2).astype(np.int16)),
                                     np.ones(50, np.uint32))
    prj.set_status(c3, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=25, share=0.5), dict(cls=2, particles=25, share=0.5)]))
    c3 = prj.job(c3.id)
    s3 = _sel_2d_of(prj, c3)
    assert ji.poses_of(prj, s3).id == c3.id and not _left(prj, s3, c3, "Refine3D", {"reference": r3.id})
    assert jobs.check_job(prj, "Refine3D", {"particles": s3.id, "reference": r3.id})["inputs"]["poses"] == c3.id


def test_the_poses_in_the_frame_of_the_reference_are_taken(P):
    """Two poses jobs upstream, both with every particle: the reference is the second one's map - the first was
    chosen, found in another frame, and no poses were taken at all."""
    prj, r3, im = P["prj"], P["r3"], P["im"]
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    sel_im = prj.select(im, np.arange(40), "of_im")
    ex = _extract(prj, np.arange(40), "both", recenter=c.id, select=sel_im.id)
    assert [q.id for q, _ in ji.poses_ranked(prj, ex)] == [r3.id, im.id]
    assert jobs.check_job(prj, "Refine3D", {"particles": ex.id})["inputs"]["poses"] == r3.id
    made = jobs.check_job(prj, "Refine3D", {"particles": ex.id, "reference": im.id})
    assert made["ok"] and made["inputs"]["poses"] == im.id, made
    note = ji.resolve_text(prj, "Refine3D", {"particles": ex.id, "reference": im.id})["particles"]
    assert f"3D poses from InitialModel {im.id:03d}" in note, note


def test_a_join_checks_as_it_is_made(P):
    prj, r3, im = P["prj"], P["r3"], P["im"]
    a, b = _sel_2d_of(prj, r3), _sel_2d_of(prj, r3)
    two = [str(a.id), str(b.id)]
    assert jobs.check_job(prj, "Refine3D", {"particles": two})["inputs"]["poses"] == r3.id
    out = jobs.check_job(prj, "Refine3D", {"particles": two, "reference": im.id})     # (the check gave r3 back)
    assert out["ok"] and out["inputs"].get("poses") is None, out
    out = jobs.check_job(prj, "Refine3D", {"particles": two, "poses": "none"})
    assert out["inputs"].get("poses") is None, out
    # a job that must have poses, on two sets whose poses come from different jobs: refused as when it is made
    reg = jobs.registry()
    need = [t for t, sp in reg.items() if any(i.kind == "particles" and not i.many for i in sp.inputs)
            and any(i.kind == "poses" and not i.optional for i in sp.inputs)]
    assert "Class3D" in need or need, need
    other = _refinement(prj, P["sel"], np.arange(50), "other")
    mixed = [str(a.id), str(_sel_2d_of(prj, other).id)]
    t = "Class3D" if "Class3D" in need else need[0]
    out = jobs.check_job(prj, t, {"particles": mixed})
    assert not out["ok"] and "no common" in out["error"], (t, out)


def test_a_join_does_not_bring_back_poses_its_sets_did_not_choose(P):
    """Two sets that each pass poses job A on the way up but take B and C (which have their particles): the join has
    no common poses; the walk compared each set's first candidate and found A in both."""
    prj = P["prj"]
    A = _refinement(prj, P["sel"], np.arange(10), "A10")
    B = _refinement(prj, P["ex"], np.arange(30), "B30")
    C = _refinement(prj, P["ex"], np.arange(30, 60), "C30")
    c = jobs.new_job(prj, "Class2D", {"particles": A.id})
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    e1 = _extract(prj, np.arange(30), "set1", recenter=c.id, select=prj.select(B, np.arange(30), "b").id)
    e2 = _extract(prj, np.arange(30, 60), "set2", recenter=c.id, select=prj.select(C, np.arange(30), "c").id)
    assert ji.poses_of(prj, e1).id == B.id and ji.poses_of(prj, e2).id == C.id
    join = prj.new_job("ParticleSets", dict(particles=[str(e1.id), str(e2.id)]), [e1, e2], "join")
    q, _, why = ji.poses_lineage(prj, prj.job(join.id))
    assert q is None and "different jobs" in why, (q, why)


def test_poses_from_takes_only_a_job_with_3d_poses(P):
    prj, c2 = P["prj"], P["c2"]
    reg = jobs.registry()
    assert ji.pose_source(prj, P["ex"], P["ex"], c2.id, reg) == 0          # another 2D classification of the images
    j = jobs.new_job(prj, "Class2D", {"particles": P["ex"].id}, {"poses_from": c2.id})
    assert j.params["poses_from"] == 0 and c2.id not in j.inputs
    assert ji.pose_source(prj, P["sel"], P["sel"], P["r3"].id, reg) == P["r3"].id


def test_the_walk_kept_for_a_catalog_read_follows_a_write(P):
    prj, r3 = P["prj"], P["r3"]
    a, b = _sel_2d_of(prj, r3), _sel_2d_of(prj, r3)
    join = prj.new_job("ParticleSets", dict(particles=[]), [], "later")
    cp = ji.Cached(prj)
    assert ji.poses_candidates(cp, cp.job(join.id))[0] == []
    prj.update_params(prj.job(join.id), **{ji.POSES_INHERITED: r3.id})
    assert [q.id for q, _ in ji.poses_candidates(cp, prj.job(join.id))[0]] == [r3.id]


def test_the_log_names_upstream_poses_that_are_not_the_default(P):
    """A job given the second poses job upstream (the Live template stage names the picker's) still says so."""
    from celeris.project import upstream_poses_text
    prj, r3, im = P["prj"], P["r3"], P["im"]
    c = jobs.new_job(prj, "Class2D", {"particles": r3.id})
    prj.set_status(c, "finished", dict(particles=50, classes=5))
    ex = _extract(prj, np.arange(40), "both", recenter=c.id, select=prj.select(im, np.arange(40), "of_im").id)
    assert ji.poses_of(prj, ex).id == r3.id
    j = jobs.new_job(prj, "Reconstruct", {"particles": ex.id, "poses": im.id}, {"sharpen": False})
    assert upstream_poses_text(prj, j).startswith(f"InitialModel {im.id:03d} via Extract {ex.id:03d}")


def test_the_frame_follows_a_refinement_of_one_class(P):
    """A HeteroRefine with one reference and decoys searches every orientation: class 1 is in the reference's frame,
    each decoy in its own. A refinement of class 1 (its `classes` name the poses' class; else its particles do, by
    uid) is in that frame - the chain read as an unknown frame from there on."""
    from celeris import mapframe
    prj, r3 = P["prj"], P["r3"]
    f3 = mapframe.frame(prj, r3)
    h = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True,
                                         references=[str(r3.id), "decoy", "decoy"]), [P["sel"], r3], "decoys")
    prj.table(h, "particles").write(_poses(50, np.random.default_rng(9), cls=(np.arange(50) % 3).astype(np.int16)),
                                    np.ones(50, np.uint32))
    prj.set_status(h, "finished", dict(particles=50, classes=3, class_table=[
        dict(cls=k, particles=17, share=0.33) for k in (1, 2, 3)]))
    h = prj.job(h.id)
    assert mapframe.frame(prj, h, 1) == f3 and mapframe.frame(prj, h, 2) == f"j{h.id}.2" and mapframe.frame(prj, h) is None
    named = prj.new_job("Refine3D", dict(particles=P["sel"].id, poses=h.id, classes=[1], reference=h.id), [h], "cls1")
    assert mapframe.frame(prj, named) == f3
    one = prj.select(h, np.arange(0, 50, 3), "class1")                       # uids of class 1 only
    traced = prj.new_job("Refine3D", dict(particles=one.id, poses=h.id), [one, h], "by_uid")
    assert mapframe.frame(prj, traced) == f3
    both = prj.new_job("Refine3D", dict(particles=P["sel"].id, poses=h.id), [h], "all_classes")
    assert mapframe.frame(prj, both) is None
    no_refs = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True, references=[]),
                          [r3], "from_poses")
    assert mapframe.frame(prj, no_refs) == f3


# ------------------------------------------------------------------------------------- review of the third version
def _vt(prj, src, label, **params):
    j = prj.new_job("VolumeTools", dict(map=src.id, **params), [src], label)
    _maps(j)
    return prj.job(j.id)


def test_frames_of_maps_that_moved_and_maps_that_did_not(P):
    """Codex round 3: an off-centre crop_pad, a Refine3D that moved its start onto the symmetry centre (also in an
    earlier Live round), a helical start put on its axis, a re-centring Subtract's images, a revert, align_classes:
    frames of their own. VolumeTools stats / amplify, consensus-seeded ab initio models, HeteroRefine classes started
    at the poses: the frame they were made in."""
    from celeris import mapframe
    prj, r3, im = P["prj"], P["r3"], P["im"]
    f3 = mapframe.frame(prj, r3)
    off = _vt(prj, r3, "off", operation="crop_pad", box=20, centre_on="none", shift_x=20.0)
    assert mapframe.frame(prj, off) == f"j{off.id}"
    on = _vt(prj, r3, "on", operation="crop_pad", box=20, centre_on="none")
    assert mapframe.frame(prj, on) == f3
    prj.set_status(on, "finished", dict(crop_centre_px=[0.0, 0.0, 1.5]))     # (as it ran: not about the centre)
    assert mapframe.frame(prj, prj.job(on.id)) == f"j{on.id}"
    for op in ("stats", "amplify", "attenuate"):
        assert mapframe.frame(prj, _vt(prj, r3, op, operation=op)) == f3, op
    # a symmetry refinement that kept the rotation but moved the map onto the symmetry centre
    mv = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="C3")) | dict(
        particles=P["sel"].id, poses=r3.id), [P["sel"], r3], "moved")
    _maps(mv)
    prj.set_status(mv, "finished", dict(sym="C3", symmetry_frame=dict(kept_frame=True, centre=dict(
        moved=True, applied_a=[0.0, 0.0, 8.0]))))
    mv = prj.job(mv.id)
    assert mapframe.frame(prj, mv) == f"j{mv.id}" and mapframe.record(prj, mv)["turned"]["centre_moved_a"]
    prj.set_status(mv, "finished", dict(sym="C3", symmetry_frame=dict(kept_frame=True, centre=dict(moved=False))))
    assert mapframe.record(prj, prj.job(mv.id))["frames"]["0"] == mapframe.frame(prj, prj.job(mv.id)) == f3
    prj.set_status(mv, "finished", dict(sym="C3", frame_turned=1))          # (Live: round 1 turned, the best went on)
    assert mapframe.record(prj, prj.job(mv.id))["frames"]["0"] == f"j{mv.id}"
    # helical: a frame of its own, whatever a round recorded (codex round 4: a Live round 1 moved the start, the best
    # round 2 went on from it and recorded in_frame)
    hx = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(helical_rise_a=4.75, helical_twist_deg=-1.0))
                     | dict(particles=P["sel"].id, poses=r3.id), [P["sel"], r3], "helix")
    _maps(hx)
    assert mapframe.frame(prj, hx) == f"j{hx.id}"
    prj.set_status(hx, "finished", dict(helical=dict(in_frame=True, same_frame=True)))
    assert mapframe.frame(prj, prj.job(hx.id)) == f"j{hx.id}"
    # a re-centring Subtract: a reconstruction of its images is in the region's frame, whatever poses it was given
    sub = prj.new_job("Subtract", dict(particles=P["sel"].id, poses=r3.id, mask=P["mask"].id, recentre=True),
                      [P["sel"], r3, P["mask"]], "recentred")
    rec = prj.new_job("Reconstruct", dict(particles=sub.id, poses=r3.id), [sub, r3], "region")
    assert mapframe.frame(prj, sub) == f"j{sub.id}"
    assert mapframe.frame(prj, rec).startswith(f"j{rec.id}@") and mapframe.frame(prj, rec) != f3
    lr = prj.new_job("LocalRefine", dict(particles=sub.id, poses=sub.id), [sub], "region_lr")
    assert mapframe.frame(prj, lr).startswith(f"j{lr.id}@")
    plain = prj.new_job("Subtract", dict(particles=P["sel"].id, poses=r3.id, mask=P["mask"].id, recentre=False),
                        [P["sel"], r3, P["mask"]], "in_place")
    assert mapframe.frame(prj, plain) == f3
    assert mapframe.frame(prj, prj.new_job("Reconstruct", dict(particles=plain.id, poses=plain.id), [plain],
                                           "in_place_rec")) == f3
    rv = prj.new_job("Subtract", dict(particles=lr.id, poses=lr.id, revert=True, recentre=False), [lr], "revert")
    assert mapframe.frame(prj, rv) == f"j{rv.id}"
    al = prj.new_job("Reconstruct", dict(particles=P["sel"].id, poses=P["het"].id, align_classes="C3"),
                     [P["het"]], "aligned")
    assert mapframe.frame(prj, al) == f"j{al.id}"
    # ab initio models from one consensus: one frame
    cons = prj.new_job("InitialModel", dict(class2d=P["c2"].id, n_models=2, seeds="consensus"), [P["c2"]], "cons")
    assert mapframe.frame(prj, cons, 1) == mapframe.frame(prj, cons, 2) == mapframe.frame(prj, cons) == f"j{cons.id}"
    assert ji.separate_frames(prj, cons) == (0, None)
    # HeteroRefine whose classes start from a classification at the poses: every class in the poses' frame, even
    # with global_search on (jobs_hetero.hetero_start); from the references it is the references'
    for st, want in (("classes", f3), ("references", mapframe.frame(prj, im))):
        h = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True, start=st,
                                             references=[str(im.id)] * 2), [P["sel"], r3, im], f"start_{st}")
        assert mapframe.frame(prj, h, 1) == mapframe.frame(prj, h, 2) == want, st
        prj.set_status(h, "finished", dict(particles=50, classes=2, start="references"))     # (as it ran)
        assert mapframe.frame(prj, prj.job(h.id), 1) == mapframe.frame(prj, im), st
    hh = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, global_search=True, helical_rise_a=[4.75, 4.75],
                                          references=[str(r3.id)] * 2), [P["sel"], r3], "helical_unposed")
    assert mapframe.frame(prj, hh, 1) == f"j{hh.id}.1" and mapframe.frame(prj, hh) is None


def test_files_by_what_they_are(P, tmp_path):
    """A link is judged by the file it points to; a file its job's record does not name, or one of a job that has
    not finished, has no known frame."""
    from celeris import mapframe
    prj, r3, im = P["prj"], P["r3"], P["im"]
    hg = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True,
                                          references=[str(im.id), str(r3.id)]), [P["sel"], r3, im], "two_refs")
    for k in (1, 2):
        _maps(hg, f"class{k:02d}_")
    prj.set_status(hg, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=30, share=0.6), dict(cls=2, particles=20, share=0.4)]))
    hg = prj.job(hg.id)
    mapframe.record(prj, hg)
    link = os.path.join(hg.path, "copy", "class02_map.mrc")
    os.makedirs(os.path.dirname(link))
    os.symlink(hg.find("class01_map.mrc"), link)
    assert mapframe.frame_of_file(prj, link) == mapframe.frame(prj, hg, 1) != mapframe.frame(prj, hg, 2)
    r3 = prj.job(r3.id)
    mapframe.record(prj, r3)
    from celeris import abinitio as ab
    import torch
    ab._save_mrc(r3.out("start_abinitio.mrc"), torch.zeros(24, 24, 24), 2.0)
    assert mapframe.frame_of_file(prj, r3.out("start_abinitio.mrc")) is None
    assert mapframe.frame_of_file(prj, r3.find("map.mrc")) == f"j{r3.id}"
    sub = os.path.join(r3.path, "other", os.path.basename(r3.find("map.mrc")))     # (the same name, another map)
    os.makedirs(os.path.dirname(sub))
    ab._save_mrc(sub, torch.zeros(24, 24, 24), 2.0)
    assert mapframe.frame_of_file(prj, sub) is None
    q = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(particles=P["sel"].id, poses=r3.id),
                    [P["sel"], r3], "partial")
    _maps(q)
    prj.set_status(q, "failed", {})
    assert mapframe.frame_of_file(prj, prj.job(q.id).find("map.mrc")) is None


def test_classes_in_different_frames_are_never_pooled(P):
    """A HeteroRefine that searched every orientation against references in different frames: its classes' poses
    describe no one map - a reconstruction of particles of both is refused, of one class it is made."""
    prj, r3, im = P["prj"], P["r3"], P["im"]
    hg = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True,
                                          references=[str(im.id), str(r3.id)]), [P["sel"], r3, im], "pool")
    prj.table(hg, "particles").write(_poses(50, np.random.default_rng(4), cls=(np.arange(50) % 2).astype(np.int16)),
                                     np.ones(50, np.uint32))
    for k in (1, 2):
        _maps(hg, f"class{k:02d}_")
    prj.set_status(hg, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=25, share=0.5), dict(cls=2, particles=25, share=0.5)]))
    hg = prj.job(hg.id)
    assert ji.separate_frames(prj, hg) == (2, hg)
    both = jobs.check_job(prj, "Reconstruct", {"particles": hg.id})
    assert not both["ok"] and "different frames" in both["error"], both
    assert jobs.check_job(prj, "Reconstruct", {"particles": f"{hg.id}:2"})["ok"]
    s = _sel_2d_of(prj, hg)                                # (every second uid: class 1 only)
    assert jobs.check_job(prj, "Reconstruct", {"particles": s.id})["ok"]
    same = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=True,
                                            references=[str(r3.id), f"{P['het'].id}:2"]), [P["sel"], r3], "one_frame")
    assert ji.separate_frames(prj, same) == (0, None)


def test_upstream_poses_are_checked_again_when_the_job_runs(P):
    """A job made with poses found upstream as its default, on frames predicted for jobs still to run: checked
    again at its run - a start map turned after all, a coverage under the minimum once the table is there. A poses
    input the user named is checked only for a start map in a known other frame (poses_named, carried by a rerun,
    dropped when the queue points the poses elsewhere); a job without the mark (a rerun of a default, a script) is
    checked."""
    from celeris import mapframe, scheduler
    from celeris.jobinputs_apply import POSES_NAMED, upstream_poses_refusal
    prj, r3 = P["prj"], P["r3"]
    s = _sel_2d_of(prj, r3)
    b = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings(sym="C1")) | dict(
        particles=P["sel"].id, poses=r3.id), [P["sel"], r3], "queued")
    prj.set_status(b, "queued", {})
    assert mapframe.frame(prj, prj.job(b.id)) == mapframe.frame(prj, r3)  # (predicted: C1 keeps the frame)
    j = jobs.new_job(prj, "Refine3D", {"particles": s.id, "reference": b.id}, {})
    e = jobs.new_job(prj, "Refine3D", {"particles": s.id, "reference": b.id, "poses": r3.id}, {})
    assert j.params["poses"] == r3.id and POSES_NAMED not in j.params and e.params[POSES_NAMED] is True
    pj = prj.job(j.params["particles"])
    assert upstream_poses_refusal(prj, j, pj, r3, 25, 25) == ""
    assert "of its 100 particles" in upstream_poses_refusal(prj, j, pj, r3, 10, 100)
    prj.update_params(j, search_new=True)                    # (the others search first, as asked)
    assert upstream_poses_refusal(prj, prj.job(j.id), pj, r3, 10, 100) == ""
    assert upstream_poses_refusal(prj, prj.job(j.id), pj, r3, 10, 100, classes=(1,))      # (a class choice, copies:
    assert upstream_poses_refusal(prj, prj.job(j.id), pj, r3, 10, 100, expanded=True)    # newcomers do not join)
    prj.update_params(j, search_new=False)
    _maps(b)
    prj.set_status(b, "finished", dict(sym="C1", symmetry_frame=dict(kept_frame=False, rotation_deg=20.0)))
    assert "not in the frame" in upstream_poses_refusal(prj, prj.job(j.id), pj, r3, 25, 25)
    assert "another frame" in upstream_poses_refusal(prj, prj.job(e.id), pj, r3, 25, 25)   # (named: a known mismatch)
    e2 = jobs.new_job(prj, "Refine3D", {"particles": s.id, "poses": r3.id}, {})
    assert upstream_poses_refusal(prj, prj.job(e2.id), pj, r3, 10, 100) == ""   # (named: no coverage check)
    own = jobs.new_job(prj, "Reconstruct", {"particles": r3.id}, {"sharpen": False})     # (its own poses: never)
    assert upstream_poses_refusal(prj, own, prj.job(own.params["particles"]), r3, 10, 100) == ""
    # a rerun keeps the user's naming; the queue pointing the poses at another job drops it
    jr, _ = jobs.rerun(prj, e.id, log=Q)
    assert prj.job(jr.id).params.get(POSES_NAMED) is True and prj.job(jr.id).params["poses"] == r3.id
    other = _refinement(prj, P["sel"], np.arange(50), "replacement")
    _, _, params = scheduler._repoint_plan(prj, prj.job(e.id), r3.id, other.id)
    assert params["poses"] == other.id and POSES_NAMED not in params
    # the coverage of the run counts particles, not the rows a class choice or copies keep
    from celeris.jobs_refine3d import upstream_check
    k = jobs.new_job(prj, "Refine3D", {"particles": s.id}, {})               # (no start map of another frame)
    upstream_check(prj, prj.job(k.id), pj, r3, np.arange(100), np.arange(100), classes=(1,))
    with pytest.raises(ValueError, match="of its 100 particles"):
        upstream_check(prj, prj.job(k.id), pj, r3, np.arange(100), np.arange(20))


def test_a_reference_by_its_folder_name_is_the_job(P):
    """A start map named by the job's folder name is that job (start_maps), as its number is; a map file stays a
    file whatever its name."""
    prj, r3 = P["prj"], P["r3"]
    s = _sel_2d_of(prj, r3)
    reg = jobs.registry()
    assert ji.start_maps(reg["Refine3D"], {"reference": r3.name}) == [("job", r3.name, 0)]
    assert ji.start_maps(reg["Refine3D"], {"reference": f"{r3.name}.mrc"})[0][0] == "file"
    assert not _left(prj, s, r3, "Refine3D", {"reference": r3.name})
    assert _left(prj, s, r3, "Refine3D", {"reference": P["im"].name})


# ------------------------------------------------------------------------------------- review of the fourth version
def _hetero(prj, P, refs, label, **params):
    h = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=P["r3"].id, global_search=True,
                                         references=refs, **params), [P["sel"], P["r3"]], label)
    prj.table(h, "particles").write(_poses(50, np.random.default_rng(8), cls=(np.arange(50) % 2).astype(np.int16)),
                                    np.ones(50, np.uint32))
    for k in (1, 2):
        _maps(h, f"class{k:02d}_")
    prj.set_status(h, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=25, share=0.5), dict(cls=2, particles=25, share=0.5)]))
    return prj.job(h.id)


def test_frames_not_tracked_for_certain_are_never_reused(P):
    """Codex round 4: a refinement given poses of one frame and a start map of another, helical classes, a Subtract
    of classes in different frames - frames of their own or refused, never a silent reuse."""
    from celeris import mapframe
    prj, r3, im = P["prj"], P["r3"], P["im"]
    f3 = mapframe.frame(prj, r3)
    x = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(
        particles=P["sel"].id, poses=r3.id, reference=im.id), [P["sel"], r3, im], "cross")
    assert mapframe.frame(prj, x) == f"j{x.id}"
    same = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(
        particles=P["sel"].id, poses=r3.id, reference=r3.id), [P["sel"], r3], "same")
    assert mapframe.frame(prj, same) == f3
    lr = prj.new_job("LocalRefine", dict(particles=P["sel"].id, poses=r3.id, reference=im.id), [r3, im], "lr_cross")
    assert mapframe.frame(prj, lr) == f"j{lr.id}"
    # helical classes: a frame per class, never pooled into one map
    hh = _hetero(prj, P, [str(r3.id)] * 2, "helical", helical_rise_a=[4.75, 4.75])
    assert mapframe.frame(prj, hh, 1) != mapframe.frame(prj, hh, 2) and ji.separate_frames(prj, hh) == (2, hh)
    r = jobs.check_job(prj, "Reconstruct", {"particles": hh.id})
    assert not r["ok"] and "different frames" in r["error"], r
    # a Subtract of classes in different frames carries each row's class: what is made of it is not pooled either
    hg = _hetero(prj, P, [str(im.id), str(r3.id)], "two_frames")
    sub = prj.new_job("Subtract", dict(particles=P["sel"].id, poses=hg.id, mask=P["mask"].id, recentre=False),
                      [P["sel"], hg, P["mask"]], "of_two")
    prj.table(sub, "particles").write(_poses(50, np.random.default_rng(2)), np.ones(50, np.uint32))
    prj.set_status(sub, "finished", dict(particles=50))
    assert ji.separate_frames(prj, prj.job(sub.id)) == (2, hg)
    r = jobs.check_job(prj, "Reconstruct", {"particles": sub.id})
    assert not r["ok"] and "different frames" in r["error"], r


def test_the_class_taken_decides_the_frame(P):
    """A refinement of model 1's particles whose make stored the poses job itself as the reference (its loader takes
    the particles' model) passes at its run; a mixed selection with classes [1] and model 1's map keeps the poses."""
    from celeris.jobinputs_apply import upstream_poses_refusal
    prj = P["prj"]
    im2 = prj.new_job("InitialModel", dict(class2d=P["c2"].id, n_models=2), [P["c2"]], "two_models")
    prj.table(im2, "particles").write(_poses(50, np.random.default_rng(6), cls=(np.arange(50) % 2).astype(np.int16)),
                                      np.ones(50, np.uint32))
    for k in (1, 2):
        _maps(im2, f"class{k:02d}_")
    prj.set_status(im2, "finished", dict(particles=50, classes=2, class_table=[
        dict(cls=1, particles=25, share=0.5), dict(cls=2, particles=25, share=0.5)]))
    im2 = prj.job(im2.id)
    s1 = _sel_2d_of(prj, im2)                              # (uids 0, 2, 4 ...: model 1 only)
    j = jobs.new_job(prj, "Refine3D", {"particles": s1.id}, {})
    assert j.params["poses"] == im2.id, j.params
    assert upstream_poses_refusal(prj, prj.job(j.id), prj.job(j.params["particles"]), im2, 25, 25) == "", j.params
    c = prj.job(int(prj.job(s1.id).params["source"]))
    mixed = prj.select(c, np.arange(0, 12), "mixed")
    both = jobs.check_job(prj, "Refine3D", {"particles": mixed.id, "reference": f"{im2.id}:1"}, {})
    assert both["inputs"].get("poses") in (None, "", 0), both
    one = jobs.check_job(prj, "Refine3D", {"particles": mixed.id, "reference": f"{im2.id}:1"}, {"classes": [1]})
    assert one["inputs"].get("poses") == im2.id, one


def test_subtract_checks_upstream_poses_at_its_run(P, monkeypatch):
    """Subtract matches particles to poses its own way: the same run-time check is made there."""
    from celeris import jobs_refine3d, subtract

    def stop(*a, **k):
        raise RuntimeError("checked")
    monkeypatch.setattr(jobs_refine3d, "upstream_check", stop)
    with pytest.raises(RuntimeError, match="checked"):
        subtract._rows(P["prj"], P["prj"].job(P["sub"].id))


def _job(prj, typ, params, ins, label, n=50, cls=None, maps=(), summ=None):
    """A finished job of type typ with poses for uids 0 .. n-1 (classes cls) and maps of these prefixes."""
    j = prj.new_job(typ, params, ins, label)
    prj.table(j, "particles").write(_poses(n, np.random.default_rng(11), **({} if cls is None else dict(cls=cls))),
                                    np.ones(n, np.uint32))
    for m in maps:
        _maps(j, m)
    prj.set_status(j, "finished", dict(particles=n, **(summ or {})))
    return prj.job(j.id)


def test_codex_round5_frames_of_maps_turned_or_read_elsewhere(P, tmp_path):
    """A symmetry relaxation to a Cn turns maps and poses; a reference_map file replaces the reference job's map even
    when that job is the poses job; HeteroRefine classes on poses of no one frame, and helical classes on poses, are
    frames of their own; a re-centred Subtract of classes in frames of their own keeps them apart."""
    from celeris import mapframe
    from celeris.maputil import write_mrc
    prj, r3, im = P["prj"], P["r3"], P["im"]
    f3 = mapframe.frame(prj, r3)
    rp = jobspec.params_of(jobs.Refine3DSettings())
    relax = prj.new_job("Refine3D", rp | dict(particles=P["sel"].id, poses=r3.id, reference=r3.id, sym="I",
                                              sym_relax=True, relax_to="C5"), [P["sel"], r3], "relax")
    assert mapframe.frame(prj, relax) == f"j{relax.id}"
    done = _job(prj, "Refine3D", rp | dict(particles=P["sel"].id, poses=r3.id, reference=r3.id), [P["sel"], r3],
                "relaxed", maps=("",), summ=dict(sym_relax=dict(sym_from="I", sym="C5", frame=dict(
                    axis=[0.0, 0.5, 0.85], rotation=[[1, 0, 0], [0, 0.85, -0.5], [0, 0.5, 0.85]]))))
    assert mapframe.frame(prj, done) == f"j{done.id}"
    c1 = prj.new_job("Refine3D", rp | dict(particles=P["sel"].id, poses=r3.id, reference=r3.id, sym="C1",
                                           sym_relax=True, relax_to="C1"), [P["sel"], r3], "relax_c1")
    assert mapframe.frame(prj, c1) == f3                          # (no axis kept: nothing turned)
    f = str(tmp_path / "turned.mrc")
    write_mrc(f, np.zeros((24, 24, 24), np.float32), 2.0)
    rm = prj.new_job("Refine3D", rp | dict(particles=P["sel"].id, poses=r3.id, reference=r3.id, reference_map=f),
                     [P["sel"], r3], "file_start")
    assert mapframe.frame(prj, rm) == f"j{rm.id}"
    # HeteroRefine on poses of classes in different frames, global search off: a frame per class, never pooled
    hg = _hetero(prj, P, [str(im.id), str(r3.id)], "two_frames")
    loc = _job(prj, "HeteroRefine", dict(particles=P["sel"].id, poses=hg.id, global_search=False,
                                         references=[f"{hg.id}:1", f"{hg.id}:2"]), [P["sel"], hg], "local",
               cls=(np.arange(50) % 2).astype(np.int16), maps=("class01_", "class02_"),
               summ=dict(classes=2, class_table=[dict(cls=1, particles=25), dict(cls=2, particles=25)]))
    ids = [mapframe.frame(prj, loc, k) for k in (1, 2)]
    assert None not in ids and ids[0] != ids[1], ids
    assert ji.separate_frames(prj, loc) == (2, loc)
    r = jobs.check_job(prj, "Reconstruct", {"particles": loc.id})
    assert not r["ok"] and "different frames" in r["error"], r
    # helical classes started at the poses of one refinement: a frame per class all the same
    hx = prj.new_job("HeteroRefine", dict(particles=P["sel"].id, poses=r3.id, global_search=False,
                                          references=[str(r3.id)] * 2, helical_rise_a=[4.75, 4.75]),
                     [P["sel"], r3], "helical_local")
    assert mapframe.frame(prj, hx, 1) != mapframe.frame(prj, hx, 2) and mapframe.frame(prj, hx) is None
    # a re-centred Subtract of classes in frames of their own: a frame per class, not one shared by both
    sub = prj.new_job("Subtract", dict(particles=P["sel"].id, poses=hg.id, mask=P["mask"].id, source=P["ex"].id),
                      [P["sel"], hg, P["mask"]], "recentred_two")
    assert mapframe.frame(prj, sub) is None and mapframe.frame(prj, sub, 1) != mapframe.frame(prj, sub, 2)


def test_codex_round5_the_map_a_reference_job_starts_from(P):
    """The poses job's own map is checked as the map its loader reads: not known with search_new on classes of no one
    frame; the whole particle's map behind a LocalRefine of one class (Class3D's consensus); the subtraction's map
    behind a revert."""
    from celeris.class3d import Class3DSettings
    from celeris.jobinputs_apply import upstream_poses_refusal
    prj, r3, im = P["prj"], P["r3"], P["im"]
    im2 = _job(prj, "InitialModel", dict(class2d=P["c2"].id, n_models=2), [P["c2"]], "two_models",
               cls=(np.arange(50) % 2).astype(np.int16), maps=("class01_", "class02_"),
               summ=dict(classes=2, class_table=[dict(cls=1, particles=25), dict(cls=2, particles=25)]))
    s1 = _sel_2d_of(prj, im2)                                     # (model 1 only)
    rp = jobspec.params_of(jobs.Refine3DSettings())
    for sn, ok in ((False, True), (True, False)):
        j = prj.new_job("Refine3D", rp | dict(particles=s1.id, poses=im2.id, reference=im2.id, search_new=sn),
                        [s1, im2], f"own_{sn}")
        why = upstream_poses_refusal(prj, j, s1, im2, 25, 25)
        assert (why == "") == ok, (sn, why)
    # LocalRefine of class 2 of a classification in two frames -> 2D -> Select -> Class3D (its consensus: the whole map)
    hg = _hetero(prj, P, [str(im.id), str(r3.id)], "two_frames")
    lr2 = _job(prj, "LocalRefine", dict(particles=prj.select(hg, np.arange(1, 50, 2), "hg_class2").id, poses=hg.id,
                                        mask=P["mask"].id), [P["sel"], hg, P["mask"]], "lr_class2", maps=("",))
    s2 = _sel_2d_of(prj, lr2)
    c3 = prj.new_job("Class3D", jobspec.params_of(Class3DSettings()) | dict(
        particles=s2.id, poses=lr2.id, reference=lr2.id), [s2, lr2], "consensus")
    assert upstream_poses_refusal(prj, c3, s2, lr2, 25, 25) != ""
    # a revert: its poses with the subtraction's map
    rv = _job(prj, "Subtract", dict(particles=P["sub"].id, poses=P["lrs"].id, revert=True, subtracted=P["sub"].id,
                                    source=P["ex"].id, mask=P["mask"].id), [P["sub"], P["lrs"]], "revert")
    sr = _sel_2d_of(prj, rv)
    x = prj.new_job("Refine3D", rp | dict(particles=sr.id, poses=rv.id, reference=rv.id), [sr, rv], "after_revert")
    assert upstream_poses_refusal(prj, x, sr, rv, 25, 25) != ""
    # the ordinary route stays: a refinement -> 2D -> Select -> Refine3D from that refinement's map
    s3 = _sel_2d_of(prj, r3)
    y = prj.new_job("Refine3D", rp | dict(particles=s3.id, poses=r3.id, reference=r3.id), [s3, r3], "ordinary")
    assert upstream_poses_refusal(prj, y, s3, r3, 25, 25) == ""


def test_codex_round5_named_poses_follow_the_user(P):
    """An edit of another input keeps upstream poses unnamed (carried, checked at the run; a start map in a known
    other frame refused at once); a queue rerun keeps named ones."""
    from celeris import scheduler
    from celeris.jobinputs_apply import POSES_CARRIED, POSES_NAMED, upstream_poses_refusal
    prj, r3, im = P["prj"], P["r3"], P["im"]
    s = _sel_2d_of(prj, r3)
    old = jobs.new_job(prj, "Refine3D", {"particles": s.id}, {})
    assert old.params["poses"] == r3.id and not old.params.get(POSES_NAMED)
    plan = dict(j=old, now=dict(particles=s.id, poses=r3.id, reference=None),
                want=dict(particles=s.id, poses=r3.id, reference=r3.id))
    nj = prj.job(scheduler._make_edited_job(prj, plan, {}, "", scheduler._KEEP).id)
    assert not nj.params.get(POSES_NAMED) and nj.params.get(POSES_CARRIED), nj.params
    assert upstream_poses_refusal(prj, nj, s, r3, 25, 25) == ""
    plan_im = dict(plan, want=dict(particles=s.id, poses=r3.id, reference=im.id))   # (a known other frame: refused)
    with pytest.raises(ValueError, match="another frame"):
        scheduler._make_edited_job(prj, plan_im, {}, "", scheduler._KEEP)
    # new particles of another lineage and a reference in another frame: the carried poses are checked all the same
    si = _sel_2d_of(prj, im)
    plan2 = dict(j=old, now=dict(particles=s.id, poses=r3.id, reference=r3.id),
                 want=dict(particles=si.id, poses=r3.id, reference=im.id))
    nj2 = prj.job(scheduler._make_edited_job(prj, plan2, {}, "", scheduler._KEEP).id)
    assert nj2.params.get(POSES_CARRIED) and upstream_poses_refusal(prj, nj2, si, r3, 20, 20) != "", nj2.params
    # a graph copy run from its draft: carried, not named
    from celeris import jobgraph
    d = jobgraph.add_draft(prj, "Refine3D", dict(particles=s.id, poses=r3.id, reference=r3.id), {}, "",
                           from_job=old.id)
    cj = prj.job(jobgraph.run_draft(prj, d["id"]).id)
    assert cj.params.get(POSES_CARRIED) and not cj.params.get(POSES_NAMED), cj.params
    named = jobs.new_job(prj, "Refine3D", {"particles": s.id, "poses": r3.id}, {})
    assert named.params.get(POSES_NAMED)
    prj.set_status(named, "finished", dict(particles=25))
    again = scheduler.queue_rerun(prj, named.id, queue=False)
    assert again.id != named.id and prj.job(again.id).params.get(POSES_NAMED), prj.job(again.id).params


def test_codex_round6_the_map_each_job_reads(P, tmp_path):
    """HeteroRefine without global search refuses classes in frames of their own (any references); a Subtract
    checks the map it reads behind a revert; Refine3D reads a LocalRefine's own map (not the whole map behind it); a
    TemplateMatch template file wins over its template job."""
    from celeris import mapframe
    from celeris.jobinputs_apply import upstream_poses_refusal
    from celeris.maputil import write_mrc
    prj, r3, im = P["prj"], P["r3"], P["im"]
    hg = _hetero(prj, P, [str(im.id), str(r3.id)], "two_frames")
    r = jobs.check_job(prj, "HeteroRefine", {"particles": hg.id}, {
        "global_search": False, "references": [f"{hg.id}:1", f"{hg.id}:2"]})
    assert not r["ok"] and "global_search" in r["error"], r
    # a revert -> 2D -> Select -> Subtract: the map behind the revert is the subtraction's, not the revert's frame
    rv = _job(prj, "Subtract", dict(particles=P["sub"].id, poses=P["lrs"].id, revert=True, subtracted=P["sub"].id,
                                    source=P["ex"].id, mask=P["mask"].id), [P["sub"], P["lrs"]], "revert")
    sr = _sel_2d_of(prj, rv)
    sb = prj.new_job("Subtract", dict(particles=sr.id, poses=rv.id, mask=P["mask"].id, source=P["ex"].id),
                     [sr, rv, P["mask"]], "again")
    assert upstream_poses_refusal(prj, sb, sr, rv, 25, 25) != ""
    # a LocalRefine of class 2 (one frame) -> 2D -> Select -> Refine3D from its map: kept
    lr2 = _job(prj, "LocalRefine", dict(particles=prj.select(hg, np.arange(1, 50, 2), "hg_class2").id, poses=hg.id,
                                        mask=P["mask"].id), [P["sel"], hg, P["mask"]], "lr_class2", maps=("",))
    s2 = _sel_2d_of(prj, lr2)
    y = prj.new_job("Refine3D", jobspec.params_of(jobs.Refine3DSettings()) | dict(
        particles=s2.id, poses=lr2.id, reference=lr2.id), [s2, lr2], "from_lr")
    assert upstream_poses_refusal(prj, y, s2, lr2, 25, 25) == ""
    f = str(tmp_path / "other.mrc")
    write_mrc(f, np.zeros((24, 24, 24), np.float32), 2.0)
    tm = prj.new_job("TemplateMatch", dict(micrographs=98, template=r3.id, template_file=f), [r3], "tm_file")
    assert mapframe.frame(prj, tm) == f"j{tm.id}"
    # a map aligned onto the poses' frame: its own map is, the half maps a subtraction reads behind it are not
    v = _vt(prj, im, "aligned", operation="align", reference=r3.id)
    f3 = mapframe.frame(prj, r3)
    assert mapframe.reference_frames(prj, v.id, whole=False) == [f3]
    assert mapframe.frame(prj, im) in mapframe.reference_frames(prj, v.id, whole=True)


def test_codex_round7_maps_read_beside_the_reference(P):
    """HeteroRefine without global search on one class of a job with a frame per class is refused when a reference
    is in another frame; a SubParticles map in another frame leaves upstream poses out; a draft copy keeping the poses
    its job found is carried; a LocalRefine without subtraction reads no whole map."""
    prj, r3, im = P["prj"], P["r3"], P["im"]
    hg = _hetero(prj, P, [str(im.id), str(r3.id)], "two_frames")
    c1 = prj.select(hg, np.arange(0, 50, 2), "hg_class1")
    r = jobs.check_job(prj, "HeteroRefine", {"particles": c1.id}, {
        "global_search": False, "references": [f"{hg.id}:1", f"{hg.id}:2"]})
    assert not r["ok"] and "global_search" in r["error"], r
    s = _sel_2d_of(prj, r3)
    sp = jobs.check_job(prj, "SubParticles", {"particles": s.id, "map": im.id}, {})
    assert not (sp["ok"] and str(sp["inputs"].get("poses")) == str(r3.id)), sp
    from celeris import jobgraph
    from celeris.jobinputs_apply import local_frames_differ, reads_whole
    assert local_frames_differ(prj, hg, [1], [f"{hg.id}:1", f"{hg.id}:2"])
    assert not local_frames_differ(prj, hg, [2], [str(r3.id), f"{hg.id}:2"])
    old = jobs.new_job(prj, "Refine3D", {"particles": s.id}, {})
    assert jobgraph.carries_found_poses(prj, {"from": old.id}, {"poses": r3.id})
    assert not jobgraph.carries_found_poses(prj, {"from": old.id}, {"poses": im.id})
    assert not reads_whole("LocalRefine", {"subtract": False}) and reads_whole("LocalRefine", {})


def test_codex_round8_named_poses_and_class_maps(P):
    """Poses named by the user (a copy form refilled, a draft) are refused with a start map in a known other frame;
    a SubParticles map of a job with a frame per class, read without its class, is not taken for the particles'
    class; HeteroRefine without global search takes several classes of one frame."""
    prj, r3, im = P["prj"], P["r3"], P["im"]
    s = _sel_2d_of(prj, r3)
    r = jobs.check_job(prj, "Refine3D", {"particles": s.id, "poses": r3.id, "reference": im.id}, {})
    assert not r["ok"] and "another frame" in r["error"], r
    assert jobs.check_job(prj, "Refine3D", {"particles": s.id, "poses": r3.id, "reference": r3.id}, {})["ok"]
    hg = _hetero(prj, P, [str(im.id), str(r3.id)], "two_frames")
    c2 = prj.select(hg, np.arange(1, 50, 2), "hg_class2")
    s2 = _sel_2d_of(prj, c2)
    sp = jobs.check_job(prj, "SubParticles", {"particles": s2.id, "map": hg.id}, {})
    assert not (sp["ok"] and str(sp["inputs"].get("poses")) == str(hg.id)), sp
    from celeris import mapframe
    from celeris.jobinputs_apply import local_frames_differ
    h3 = _hetero(prj, P, [str(r3.id), str(r3.id)], "one_frame")
    assert mapframe.frame(prj, h3, 1) == mapframe.frame(prj, h3, 2)
    assert not local_frames_differ(prj, h3, [1, 2], [f"{h3.id}:1", f"{h3.id}:2"])


def test_a_queue_repoint_of_the_particles_carries_found_poses(P):
    """The queue pointing a job's particles at another job (a remade Select) keeps the poses the job found upstream
    as carried - checked at its run also when they are no longer upstream of the new particles - never as named."""
    from celeris import scheduler
    from celeris.jobinputs_apply import POSES_CARRIED, POSES_NAMED
    prj, r3 = P["prj"], P["r3"]
    s = _sel_2d_of(prj, r3)
    j = jobs.new_job(prj, "Refine3D", {"particles": s.id}, {})
    assert j.params["poses"] == r3.id and j.params["particles"] == s.id and not j.params.get(POSES_NAMED)
    s2 = _sel_2d_of(prj, P["im"])
    _, _, params = scheduler._repoint_plan(prj, prj.job(j.id), s.id, s2.id)
    assert params["particles"] == s2.id and params["poses"] == r3.id, params
    assert params.get(POSES_CARRIED) and not params.get(POSES_NAMED), params
    named = jobs.new_job(prj, "Refine3D", {"particles": s.id, "poses": r3.id}, {})
    _, _, params = scheduler._repoint_plan(prj, prj.job(named.id), s.id, s2.id)
    assert params.get(POSES_NAMED) and not params.get(POSES_CARRIED), params        # (named: stays named)
