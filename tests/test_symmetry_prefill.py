# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A new job on a refinement starts with that refinement's symmetry (jobinputs.input_symmetry): the
form, Next rows, the Python API, MCP new_job, job-graph drafts and Live nodes. An explicit value is never changed;
SymExpand's poses give C1, a helical refinement none, an import is never filled. CPU only."""
import numpy as np
import pytest

from celeris import jobgraph, jobs, jobspec
from celeris import jobinputs as ji
from test_job_inputs import P, _maps, _poses  # noqa: F401 - the fixture


def _d2(P, sym="D2", label="d2", typ="Refine3D", settings_cls=None):
    """A finished refinement (or another 3D job) of the 2D selection in `sym`."""
    prj, sel = P["prj"], P["sel"]
    rng = np.random.default_rng(3)
    cls = settings_cls or jobs.Refine3DSettings
    r = prj.new_job(typ, jobspec.params_of(cls(sym=sym)) | dict(particles=sel.id), [sel], label)
    prj.table(r, "particles").write(_poses(50, rng), np.ones(50, np.uint32))
    _maps(r)
    prj.set_status(r, "finished", dict(resolution_a=3.2, sym=sym, particles=50, box=24, apix=2.0,
                                       fsc_solvent=[1.0] * 13))
    return prj.job(r.id)


def test_a_job_on_a_refinement_starts_with_its_symmetry(P):
    prj = P["prj"]
    r4 = _d2(P)
    got = ji.input_symmetry(prj, "Class3D", {"particles": r4.id})
    assert got["sym"] == "D2" and got["job"] == r4.id
    assert ji.input_symmetry(prj, "LocalRefine", {"particles": P["ex"].id, "poses": r4.id})["sym"] == "D2"
    st, note = ji.with_input_symmetry(prj, "Class3D", {"particles": r4.id}, {"n_classes": 3})
    assert st == {"n_classes": 3, "sym": "D2"} and f"from job {r4.id:03d}" in note
    st, note = ji.with_input_symmetry(prj, "Class3D", {"particles": r4.id}, {"sym": "C3"})   # stated: kept
    assert st == {"sym": "C3"} and note == ""
    assert ji.input_symmetry(prj, "Class3D", {"particles": P["r3"].id})["sym"] == "C1"      # (a C1 refinement: C1)


def test_the_deliberate_rules(P):
    """SymExpand's poses are already expanded: C1 with a note; a helical refinement gives none (its helical
    parameters are its own); an import states its data's symmetry: never filled; inputs that disagree: none."""
    prj = P["prj"]
    r4 = _d2(P)
    e = prj.new_job("SymExpand", dict(poses=r4.id, particles=P["sel"].id, sym="D2"), [P["sel"], r4], "e")
    prj.set_status(e, "finished", dict(particles=50, rows=200, copies=4))
    got = ji.input_symmetry(prj, "LocalRefine", {"particles": e.id})
    assert got["sym"] == "C1" and "expanded" in got["why"] and "D2" in got["why"]
    hx = _d2(P, sym="C1", label="hx")
    prj.update_params(hx, helical_rise_a=4.75, helical_twist_deg=-1.2)
    assert ji.input_symmetry(prj, "Refine3D", {"particles": hx.id}) is None
    assert ji.input_symmetry(prj, "ImportParticles", {"particles": r4.id}) is None
    assert ji.input_symmetry(prj, "HeteroRefine", {"particles": P["sel"].id,
                                                   "references": [str(r4.id), str(P["r3"].id)]}) is None
    assert ji.input_symmetry(prj, "HeteroRefine", {"particles": P["sel"].id,
                                                   "references": [str(r4.id), str(r4.id)]})["sym"] == "D2"


def test_a_selection_of_a_classification_leads_to_it(P):
    prj = P["prj"]
    from celeris.class3d import Class3DSettings
    c3 = _d2(P, sym="D3", label="c3", typ="Class3D", settings_cls=Class3DSettings)
    prj.table(c3, "particles").write(_poses(50, np.random.default_rng(4), cls=(np.arange(50) % 2).astype(np.int16)),
                                     np.ones(50, np.uint32))
    sel = prj.select(c3, np.arange(0, 50, 2), "c3_class1")
    assert ji.input_symmetry(prj, "Refine3D", {"particles": sel.id})["sym"] == "D3"


def test_the_form_is_told_where_the_symmetry_comes_from(P):
    from celeris.jobworkflows import context
    prj = P["prj"]
    r4 = _d2(P)
    c = context(prj, "Class3D", {"particles": r4.id})
    assert c["settings"]["sym"] == "D2" and c["from_sym"] == ["sym"] and c["sym_source"] == f"{r4.id:03d}"
    assert "D2" in c["why"]["sym"]
    c = context(prj, "Class3D", {"particles": P["r3"].id})
    assert c["settings"]["sym"] == "C1" and c["sym_source"] == f"{P['r3'].id:03d}"


def test_next_rows_carry_it(P):
    prj = P["prj"]
    r4 = _d2(P)
    rows = [x for x in ji.suggest_next(prj, r4.id, limit=40) if x["type"] in ("Class3D", "LocalRefine")]
    assert rows and all(x["settings"].get("sym") == "D2" for x in rows), rows


def test_the_python_api_takes_it_when_not_given(P):
    import celeris as cel
    from celeris.api import _spec_of
    prj = P["prj"]
    r4 = _d2(P)
    pr = cel.open(prj.root)
    lines = []
    _, st, _ = pr._run_args(_spec_of("Class3D"), {"particles": r4.id}, {}, {}, None, None, lines.append)
    assert st["sym"] == "D2" and any(f"from job {r4.id:03d}" in x for x in lines)
    _, st, _ = pr._run_args(_spec_of("Class3D"), {"particles": r4.id}, {"sym": "C1"}, {}, None, None, False)
    assert st["sym"] == "C1"


def test_mcp_new_job_takes_it_and_says_so(P, monkeypatch):
    from celeris import cluster, mcp_server
    from celeris.livesession import movies
    prj = P["prj"]
    r4 = _d2(P)
    monkeypatch.setattr(mcp_server, "_p", lambda: prj)
    seen = {}

    def fake(project, job_type, inputs, settings, label="", lane=None):
        seen.clear()
        seen.update(settings)
        return r4                                  # (a job to answer with: the lane path's answer is built from it)
    monkeypatch.setattr(movies, "queue_user_job", fake)
    monkeypatch.setattr(cluster, "submit_ready", lambda project: None)
    import json
    ans = json.loads(mcp_server.new_job("Class3D", {"particles": str(r4.id)}, {"n_classes": 2}, lane="x"))
    assert seen == {"n_classes": 2, "sym": "D2"}
    assert f"from job {r4.id:03d}" in ans["symmetry"] and "D2" in ans["symmetry"]
    ans = json.loads(mcp_server.new_job("Class3D", {"particles": str(r4.id)}, {"sym": "C2"}, lane="x"))
    assert seen == {"sym": "C2"} and "symmetry" not in ans


def test_a_draft_follows_its_input_until_the_user_sets_it(P, monkeypatch):
    prj = P["prj"]
    r4 = _d2(P)
    d = jobgraph.add_draft(prj, "Class3D", {"particles": str(r4.id)}, {"n_classes": 2})
    assert d["settings"]["sym"] == "D2" and d.get("sym_from")
    jobgraph.wire(prj, d["id"], "particles", P["r3"].id)                  # another input: its symmetry
    assert jobgraph.draft(prj, d["id"])["settings"]["sym"] == "C1"
    jobgraph.set_draft_settings(prj, d["id"], {"sym": "C3"})             # the user's own: kept from now on
    jobgraph.wire(prj, d["id"], "particles", r4.id)
    x = jobgraph.draft(prj, d["id"])
    assert x["settings"]["sym"] == "C3" and not x.get("sym_from")
    d2 = jobgraph.add_draft(prj, "Class3D", {"particles": str(r4.id)}, {"sym": "O"})          # stated at once
    assert jobgraph.draft(prj, d2["id"])["settings"]["sym"] == "O"
    seen = {}
    monkeypatch.setattr("celeris.livesession.movies.queue_user_job", lambda p, t, i, st, label="", lane=None:
                        seen.update(st) or type("J", (), dict(name="x", status="queued"))())
    old = jobgraph.add_draft(prj, "Class3D", {"particles": str(r4.id)}, {"n_classes": 2})
    jobgraph.run_draft(prj, old["id"])
    assert seen["sym"] == "D2"


def test_a_live_node_on_the_refine_stage_takes_its_symmetry(tmp_path):
    from celeris import livebranch as B
    from test_livebranch import _live_refine, _session
    p, s = _session(tmp_path)
    rf = _live_refine(p, s, 1, 7.0)
    uid = p.table(s["ex"], "particles").read(["uid"])["uid"]
    sel = p.select(s["ex"], uid, label="sel")
    z = np.zeros(len(uid), np.float32)
    p.table(p.job(rf.id), "particles").write(
        dict(uid=uid, rot=z, tilt=z, psi=z, shift_x_a=z, shift_y_a=z, half=(np.arange(len(uid)) % 2).astype(np.int8)),
        np.ones(len(uid), np.uint32))
    p.update_params(p.job(rf.id), sym="D2", particles=sel.id)
    d = jobgraph.add_draft(p, "Class3D", {"particles": str(rf.id), "poses": str(rf.id)}, {"n_classes": 2})
    b = B.add(p, d["id"], dict(mode="after"))
    assert b["settings"]["sym"] == "D2" and b.get("sym_from")            # (read again for each round)
    assert not B.set_settings(p, b["id"], {"sym": "C4"}).get("sym_from")   # (the user's own from now on)
    d = jobgraph.add_draft(p, "Class3D", {"particles": str(rf.id), "poses": str(rf.id)}, {"n_classes": 2, "sym": "C2"})
    assert B.add(p, d["id"], dict(mode="after"))["settings"]["sym"] == "C2"


def _job(P, typ, params, ins, label, summary=None):
    prj = P["prj"]
    j = prj.new_job(typ, params, ins, label)
    prj.set_status(j, "finished", summary or {})
    return prj.job(j.id)


def test_expanded_poses_win_over_a_reference(P):
    """Poses first: particles of a SymExpand with the D2 refinement as the reference are C1 (already expanded), as
    are those of a Subtract that expanded them; a reference alone gives its own."""
    prj = P["prj"]
    r4 = _d2(P)
    e = _job(P, "SymExpand", dict(poses=r4.id, particles=P["sel"].id, sym="D2"), [P["sel"], r4], "e",
             dict(particles=50, rows=200, copies=4))
    assert ji.input_symmetry(prj, "LocalRefine", {"particles": e.id, "reference": r4.id})["sym"] == "C1"
    sx = _job(P, "Subtract", dict(particles=P["ex"].id, poses=r4.id, sym_expand="D2"), [P["ex"], r4], "sx")
    assert ji.input_symmetry(prj, "Refine3D", {"particles": sx.id})["sym"] == "C1"
    assert ji.input_symmetry(prj, "Refine3D", {"particles": P["ex"].id, "reference": r4.id})["sym"] == "D2"


def test_jobs_between_are_followed_to_the_refinement_or_stop_at_their_own_group(P):
    """A Subtract leads to its poses' refinement (its particles come first in its inputs); SubParticles records the
    sub-particle's own group; a VolumeTools that symmetrized gives that group, one that only filtered passes on."""
    prj = P["prj"]
    r4 = _d2(P)
    sb = _job(P, "Subtract", dict(particles=P["ex"].id, poses=r4.id, sym_expand="C1"), [P["ex"], r4], "sb")
    assert ji.input_symmetry(prj, "Refine3D", {"particles": sb.id})["sym"] == "D2"
    sp = _job(P, "SubParticles", dict(poses=r4.id, particles=P["sel"].id, group="D2", sym="C1"), [P["sel"], r4], "sp")
    assert ji.input_symmetry(prj, "Refine3D", {"particles": sp.id})["sym"] == "C1"
    vs = _job(P, "VolumeTools", dict(map=r4.id, operation="symmetrize", sym="D4"), [r4], "vs")
    vf = _job(P, "VolumeTools", dict(map=r4.id, operation="filter", sym="C1"), [r4], "vf")
    assert ji.input_symmetry(prj, "Refine3D", {"particles": P["ex"].id, "reference": vs.id})["sym"] == "D4"
    assert ji.input_symmetry(prj, "Refine3D", {"particles": P["ex"].id, "reference": vf.id})["sym"] == "D2"


def test_helical_jobs_take_no_point_group(P):
    prj = P["prj"]
    r4 = _d2(P)
    hx = _d2(P, sym="C1", label="hx")
    prj.update_params(hx, helical_rise_a=4.75, helical_twist_deg=-1.2)
    assert ji.input_symmetry(prj, "Refine3D", {"particles": hx.id, "reference": r4.id}) is None
    assert ji.input_symmetry(prj, "Refine3D", {"poses": hx.id, "particles": r4.id}) is None
    st, note = ji.with_input_symmetry(prj, "Refine3D", {"particles": r4.id}, {"helical_rise_a": 4.75})
    assert "sym" not in st and note == ""
    assert ji.input_symmetry(prj, "Refine3D", {"particles": r4.id, "helix": "77"}) is None
    st, note = ji.with_input_symmetry(prj, "HeteroRefine", {"particles": r4.id}, {"helical_rise_a": [4.75, 0.0]})
    assert "sym" not in st and note == ""                                # (one rise per class: a helical job too)
    st, _ = ji.with_input_symmetry(prj, "Refine3D", {"particles": r4.id}, {"helix": "77"})
    assert "sym" not in st


def test_next_rows_say_the_symmetry_is_from_the_inputs_and_run_next_reads_it_again(P, monkeypatch):
    import celeris as cel
    from celeris import api
    prj = P["prj"]
    r4 = _d2(P)
    rows = [x for x in ji.suggest_next(prj, r4.id, limit=40) if x["type"] == "Class3D"]
    assert rows and rows[0]["auto_keys"] == ["sym"]
    seen = {}
    monkeypatch.setattr(api.Project, "run", lambda self, t, ins, st, **kw: seen.update(st=st, kw=kw))
    pr = cel.open(prj.root)
    pr.job(r4.id).run_next("Class3D", preset="x")
    assert "sym" not in seen["st"] and seen["kw"] == {"preset": "x"}   # (run fills it under the preset)


def test_a_draft_and_a_live_node_read_it_again_when_they_run(P, monkeypatch):
    """A symmetry filled from the inputs is read again when the draft runs and for each round of a Live node (the
    refinement a stage's newest job ran in); one set by the user is kept."""
    from celeris import livebranch as B
    prj = P["prj"]
    r4 = _d2(P)
    d = jobgraph.add_draft(prj, "Class3D", {"particles": str(r4.id)}, {"n_classes": 2})
    prj.set_status(prj.job(r4.id), "finished", dict(resolution_a=3.2, sym="D4", particles=50, box=24, apix=2.0,
                                                    fsc_solvent=[1.0] * 13))
    seen = {}
    monkeypatch.setattr("celeris.livesession.movies.queue_user_job", lambda p, t, i, st, label="", lane=None:
                        seen.update(st) or type("J", (), dict(name="x", status="queued"))())
    jobgraph.run_draft(prj, d["id"])
    assert seen["sym"] == "D4"
    r5 = _d2(P, sym="O", label="o")
    b = dict(type="Class3D", settings={"n_classes": 2, "sym": "D4"}, sym_auto=True, sym_from="symmetry D4 from job")
    assert B._round_settings(prj, b, {"particles": r5.id})["sym"] == "O"
    assert B._round_settings(prj, dict(b, sym_auto=None), {"particles": r5.id})["sym"] == "D4"   # (the user's)
    hx = _d2(P, sym="C1", label="hx")
    prj.update_params(hx, helical_rise_a=4.75)
    assert "sym" not in B._round_settings(prj, b, {"particles": hx.id})   # (none says: the default, not D4)
    b0 = dict(type="Class3D", settings={"n_classes": 2, "sym": "C1"}, sym_auto=True)      # (none said when made)
    assert B._round_settings(prj, b0, {"particles": r5.id})["sym"] == "O"


def test_one_job_per_class_gets_each_its_own_symmetry(P):
    from celeris import jobeach
    prj = P["prj"]
    r4 = _d2(P)
    r2 = _d2(P, sym="C2", label="c2")
    p = jobeach.plan(prj, "Class3D", {"particles": f"{r4.id}, {r2.id}"}, {"n_classes": 2})
    assert [x["settings"].get("sym") for x in p] == ["D2", "C2"]
    p = jobeach.plan(prj, "Class3D", {"particles": f"{r4.id}, {r2.id}"}, {"sym": "C1"})
    assert [x["settings"]["sym"] for x in p] == ["C1", "C1"]


def test_sieve_rows_and_batches_leave_the_symmetry_to_the_inputs(P, monkeypatch):
    """A Sieve's Refine3D row marks its symmetry as filled from the inputs; run_each and MCP each=true leave it to
    each job (jobeach.plan): a C2 refinement and particles with a D2 reference are C2 and D2, not C2 for both."""
    import celeris as cel
    from celeris import jobeach, mcp_server
    prj = P["prj"]
    r4 = _d2(P)
    sv = _job(P, "Sieve", dict(refine=r4.id, poses=r4.id, particles=P["sel"].id, sym="D2"), [r4], "sv",
              dict(particles=40, resolution_a=3.1))
    rows = [x for x in ji.suggest_next(prj, sv.id, limit=40) if x["type"] == "Refine3D"]
    assert rows and rows[0]["settings"]["sym"] == "D2" and rows[0]["auto_keys"] == ["sym"]
    r2 = _d2(P, sym="C2", label="c2")
    ins = {"particles": f"{r2.id}, {P['ex'].id}", "reference": str(r4.id)}
    assert [x["settings"].get("sym") for x in jobeach.plan(prj, "Refine3D", ins)] == ["C2", "D2"]
    seen = []
    monkeypatch.setattr(jobeach, "queue_each", lambda project, t, i, st, label="", lane=None, params=None:
                        seen.append(dict(st)) or [])
    cel.open(prj.root).run_each("Refine3D", dict(ins), log=False)
    monkeypatch.setattr(mcp_server, "_p", lambda: prj)
    mcp_server.new_job("Refine3D", dict(ins), {}, each=True)
    assert seen and all("sym" not in st for st in seen), seen
