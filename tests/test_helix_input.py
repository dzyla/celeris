# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The helix input beyond Refine3D (tests/test_helindex_job.py has Refine3D's): HeteroRefine (one value for every class)
and Class3D filled from what a HelicalSearch holds; the holder as an input of the job; Change inputs of a queued job
made with it (another holder refills, a cleared one leaves the values typed, a particle class kept); a choice of the
values a search already holds is no change; a captured workflow keeps an in-set helix edge as values; then_refine
passes the search itself as the helix input when the plan's values are what it holds; the api methods take helix=.
On the synthetic project of tests/fidelity_project.py; nothing runs on a GPU.

    pytest -q tests/test_helix_input.py
"""
import json

import pytest

from celeris import helindexjob as hj
from celeris import helsearch, jobinputs, jobs
from fidelity_project import build

ROWS = [dict(family=1, role="generator", rise_a=1.3998, twist_deg=-22.036, sym="C1"),
        dict(family=2, role="generator", rise_a=1.5957, twist_deg=-25.11, sym="C1")]


@pytest.fixture()
def P(tmp_path):
    d = build(tmp_path / "prj")
    prj = d["prj"]
    hs = prj.new_job("HelicalSearch", dict(map=d["r3"].id), [d["r3"]], "map")
    prj.set_status(hs, "finished", dict(rise_a=1.3998, twist_deg=-22.036, helical_sym="C1", candidates=ROWS))
    hs2 = prj.new_job("HelicalSearch", dict(map=d["r3"].id), [d["r3"]], "other")
    prj.set_status(hs2, "finished", dict(rise_a=4.75, twist_deg=-1.2, helical_sym="C2", candidates=[]))
    d.update(hs=hs, hs2=hs2)
    return d


def _inputs(prj, jid):
    return json.loads(prj.jobs().set_index("id").loc[jid, "inputs"])


def test_heterorefine_and_class3d(P):
    prj = P["prj"]
    h = jobs.new_job(prj, "HeteroRefine", {"particles": P["sel"].id, "poses": P["r3"].id,
                                           "references": [str(P["r3"].id)] * 2, "helix": P["hs"].id}, {})
    p = prj.job(h.id).params
    assert list(p["helical_rise_a"]) == [1.3998] and list(p["helical_twist_deg"]) == [-22.036]
    assert list(p["helical_sym"]) == ["C1"] and p["helix"] == P["hs"].id
    assert P["hs"].id in _inputs(prj, h.id)                          # the holder is an input (lineage, Delete)
    # a list typed with the held value (a copy of such a job) passes; another value is refused
    jobs.new_job(prj, "HeteroRefine", {"particles": P["sel"].id, "poses": P["r3"].id,
                                       "references": [str(P["r3"].id)] * 2, "helix": P["hs"].id},
                 {"helical_rise_a": (1.3998, 1.3998)})
    with pytest.raises(ValueError, match="several values|holds"):
        jobs.new_job(prj, "HeteroRefine", {"particles": P["sel"].id, "poses": P["r3"].id,
                                           "references": [str(P["r3"].id)] * 2, "helix": P["hs"].id},
                     {"helical_rise_a": (1.3998, 4.75)})
    c = jobs.new_job(prj, "Class3D", {"particles": P["sel"].id, "poses": P["r3"].id, "helix": P["hs2"].id},
                     {"n_classes": 2})
    pc = prj.job(c.id).params
    assert (pc["helical_rise_a"], pc["helical_twist_deg"], pc["helical_sym"]) == (4.75, -1.2, "C2")
    assert P["hs2"].id in _inputs(prj, c.id)
    with pytest.raises(ValueError, match="holds"):
        jobs.new_job(prj, "Class3D", {"particles": P["sel"].id, "poses": P["r3"].id, "helix": P["hs2"].id},
                     {"n_classes": 2, "helical_sym": "C3"})


def test_change_inputs_of_a_queued_job(P):
    from celeris import scheduler
    prj = P["prj"]
    j = jobs.new_job(prj, "Refine3D", {"particles": f"{P['c3'].id}:2", "helix": P["hs"].id}, {})
    prj.set_status(prj.job(j.id), "queued")
    before = dict(prj.job(j.id).params)
    n = scheduler.change_inputs(prj, j.id, {"helix": P["hs2"].id})        # another holder: its values
    nj = prj.job(n.id)
    assert (nj.params["helical_rise_a"], nj.params["helical_sym"]) == (4.75, "C2")
    assert list(nj.params.get("classes") or []) == list(before.get("classes") or [])      # (was cleared)
    prj.set_status(nj, "queued")
    n2 = scheduler.change_inputs(prj, nj.id, {"particles": P["r3"].id})   # the helix as it was
    assert prj.job(n2.id).params["helical_rise_a"] == 4.75 and prj.job(n2.id).params["helix"] == P["hs2"].id
    prj.set_status(prj.job(n2.id), "queued")
    n3 = scheduler.change_inputs(prj, n2.id, {"helix": None})           # cleared: the values stay, no source
    p3 = prj.job(n3.id).params
    assert not p3.get("helix") and p3["helical_rise_a"] == 4.75


def test_choosing_what_a_search_holds_is_no_change(P):
    prj = P["prj"]
    jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id, "helix": P["hs"].id}, {})     # a user of its best family
    out = hj.choose(prj, P["hs"].id, 1.3998, -22.036, "C1", source="family 1")
    assert not out.get("needs_choice") and not out["copied"]
    again = hj.choose(prj, P["hs"].id, 1.5957, -25.11, "C1")                              # another one: asked
    assert again.get("needs_choice")


def test_captured_workflow_keeps_an_in_set_helix_as_values(P):
    from celeris import jobworkflows as jw
    prj = P["prj"]
    j = jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id, "helix": P["hs"].id}, {})
    w = jw.capture(prj, [P["hs"].id, j.id], name="t")["workflow"]
    row = next(x for x in w["jobs"] if x["type"] == "Refine3D")
    assert "helix" not in row["inputs"] and "helix" not in row["values"]
    assert row["values"]["helical_rise_a"] == 1.3998


def test_then_refine_takes_the_held_helix(P):
    prj = P["prj"]
    plan = dict(kind="fine", rise_a=1.3998, twist_deg=22.036, sym="C1")       # (either sign of the twist)
    assert helsearch._held_by(prj, P["hs"], plan) == P["hs"].id
    assert helsearch._held_by(prj, P["hs"], dict(plan, rise_a=22.39)) is None   # a coarse operator: typed values
    w = next(x for x in __import__("celeris.jobworkflows", fromlist=["x"]).BUILTIN
             if x["name"] == "Filament segments to helical symmetry")
    keys = {x["key"]: x for x in w["jobs"]}
    assert keys["index"]["type"] == "HelicalSymmetry" and keys["search"]["inputs"]["index"] == {"job": "index"}


def test_api_methods_take_helix(P):
    import inspect

    import celeris as cel
    p = cel.open(P["prj"].root)
    for m in ("refine3d", "hetero_refine", "class3d"):
        assert "helix" in inspect.signature(getattr(p, m)).parameters, m


def test_then_refine_on_a_map_without_poses_starts_from_the_lattice(P, monkeypatch):
    """A search of a map that holds no poses (a Sharpen here) with then_refine auto and an index: the follow-up is the
    lattice start on the index's segments - a plan fine / coarse first queued a Refine3D on a job without particles
    (refused)."""
    import numpy as np

    from celeris import scheduler
    prj = P["prj"]
    made = []
    monkeypatch.setattr(scheduler, "queue_job", lambda project, t, ins, sett=None, label="", **k: made.append(
        (t, ins, sett)) or prj.job(P["r3"].id))
    j = prj.new_job("HelicalSearch", dict(map=P["sh"].id, index=P["c2"].id), [P["sh"], P["c2"]], "nop")
    s = helsearch.HelicalSearchSettings(then_refine="auto")
    r = dict(index_info=dict(top=[dict(rank=1, rise_a=1.3985, twist_deg=22.04, sym="C1")]), warnings=[],
             landscape={}, aligned=np.zeros((8, 8, 8)), apix=1.0, n=1, coarse=None)
    plan = helsearch.queue_then(prj, j, s, dict(rise_a=1.3985, twist_deg=22.04, sym="C1"), r, log=lambda *a: None)
    assert plan["kind"] == "lattice" and made and made[0][1]["poses"] == "none"
    assert made[0][2]["helical_start"] == "lattice"


def test_then_refine_of_a_map_only_symmetry_job_refines_at_the_poses(P, monkeypatch):
    """A Helical symmetry job on a map alone (no segments, no index input) whose plan is a lattice start (then_refine
    auto, a map coarser than 10 A, an index's best): with no segments to start a lattice from, the follow-up refines
    the index's best at the map's poses, as a HelicalSearch with a map-only HelicalIndex did - not nothing; then_refine lattice with neither segments nor an index input is refused."""
    import numpy as np

    from celeris import scheduler
    prj = P["prj"]
    made = []
    monkeypatch.setattr(scheduler, "queue_job", lambda project, t, ins, sett=None, label="", **k: made.append(
        (t, ins, sett)) or prj.job(P["r3"].id))
    monkeypatch.setattr(helsearch, "map_resolution", lambda project, mj: 12.0)
    j = prj.new_job("HelicalSymmetry", dict(map=P["r3"].id), [P["r3"]], "maponly")
    top = dict(rank=1, rise_a=4.75, twist_deg=-1.2, sym="C1")
    r = dict(index_info=dict(top=[top]), warnings=[], landscape={}, aligned=np.zeros((8, 8, 8)), apix=1.0, n=1,
             coarse=None)
    plan = helsearch.queue_then(prj, j, helsearch.HelicalSearchSettings(then_refine="auto"),
                                dict(rise_a=1.3985, twist_deg=22.04, sym="C1"), r, log=lambda *a: None)
    assert plan["kind"] == "fine" and plan["rise_a"] == 4.75 and "no segments" in plan["why"], plan
    t, ins, sett = made[0]
    assert t == "Refine3D" and ins["particles"] == P["r3"].id and "poses" not in ins
    assert sett["helical_rise_a"] == 4.75 and "helical_start" not in sett
    with pytest.raises(ValueError, match="then_refine lattice starts from filament segments"):
        jobs.new_job(prj, "HelicalSymmetry", {"map": P["r3"].id}, dict(then_refine="lattice"))


def test_coarse_first_follow_up_keeps_the_seeds(P, monkeypatch):
    """then_refine's coarse-first follow-up of a Helical symmetry job searches the coarse map with the seeds the first
    search had: this job as its index when it indexed segments itself; with an index input too, that input and the
    same segments (indexed again); with neither, no index."""
    import numpy as np

    from celeris import helsymjob as hy
    from celeris import scheduler
    prj = P["prj"]
    made = []
    monkeypatch.setattr(scheduler, "queue_job", lambda project, t, ins, sett=None, label="", **k: made.append(
        (t, ins, sett)) or prj.job(P["r3"].id))
    monkeypatch.setattr(helsearch, "map_resolution", lambda project, mj: 8.0)
    s = hy.HelicalSymmetrySettings(then_refine="coarse_first")
    r = dict(index_info=None, warnings=[], landscape={}, aligned=np.zeros((8, 8, 8)), apix=1.0, n=1, coarse=None)
    best = dict(rise_a=1.4, twist_deg=22.04, sym="C1")
    old = prj.new_job("HelicalIndex", {}, [], "old")
    prj.set_status(old, "finished", {})
    follow = {}
    for name, params in (("own", dict(segments=P["c2"].id)), ("both", dict(segments=P["c2"].id, index=old.id)),
                         ("map", {})):
        j = prj.new_job("HelicalSymmetry", dict(params, map=P["r3"].id), [P["r3"]], name)
        if "segments" in params:
            with open(j.out("helical_index_segments.json"), "w", encoding="utf-8") as fh:
                fh.write("{}")
        made.clear()
        plan = helsearch.queue_then(prj, j, s, best, r, log=lambda *a: None)
        assert plan["kind"] == "coarse_first" and [m[0] for m in made] == ["Refine3D", "HelicalSymmetry"], plan
        follow[name] = (j.id, made[1][1], made[1][2])
    jid, ins, sett = follow["own"]
    assert ins == {"map": P["r3"].id, "index": jid}
    _, ins, _ = follow["both"]
    assert ins == {"map": P["r3"].id, "index": old.id, "segments": P["c2"].id}
    _, ins, _ = follow["map"]
    assert ins == {"map": P["r3"].id}
    assert sett["scan"] == "off" and sett["map_layer_lines"] is False and sett["then_refine"] == "fine"


def test_lattice_start_refines_the_classified_particles(P):
    """A lattice start from a 2D classification refines the particles it classified (a Select of an extraction
    here), not the extraction above them (otherwise a ParticleSets subset / join or a Select is lost)."""
    prj = P["prj"]
    c2 = prj.new_job("Class2D", dict(particles=P["sel"].id), [P["sel"]], "onsel")
    assert helsearch.segment_particles_of(prj, c2).id == P["sel"].id
    assert helsearch.segment_particles_of(prj, P["sel"]).id == P["sel"].id
    assert helsearch.segment_particles_of(prj, P["ex"]).id == P["ex"].id


def test_review_of_the_helix_diff(P, monkeypatch):
    """Per-class hands and ";" lists through HeteroRefine's helix input; a deleted holder; an explicit coarse_first
    keeps the map's peak; the chosen symmetry counts as an index lattice; the follow-up through the helix input gets
    the held values (fill_settings is stricter than _held_by)."""
    import numpy as np

    from celeris import scheduler
    prj = P["prj"]
    ins = {"particles": P["sel"].id, "poses": P["r3"].id, "references": [str(P["r3"].id)] * 2, "helix": P["hs"].id}
    h = jobs.new_job(prj, "HeteroRefine", ins, {"helical_twist_deg": (22.036, -22.036)})
    assert list(prj.job(h.id).params["helical_twist_deg"]) == [22.036, -22.036]
    h2 = jobs.new_job(prj, "HeteroRefine", ins, {"helical_rise_a": "1.3998;1.3998"})
    assert list(prj.job(h2.id).params["helical_rise_a"]) == [1.3998]
    # a deleted holder: no input edge, a clear refusal
    gone = prj.new_job("HelicalSearch", dict(map=P["r3"].id), [P["r3"]], "gone")
    prj.set_status(gone, "finished", dict(rise_a=2.0, twist_deg=10.0, helical_sym="C1"))
    prj.set_status(gone, "deleted")
    assert jobs.helix_jobs(prj, gone.id) == []
    with pytest.raises(ValueError, match="was deleted"):
        jobs.new_job(prj, "Refine3D", {"particles": P["r3"].id, "helix": gone.id}, {})
    # plan_then: explicit coarse_first keeps the map's screw peak; auto drops a peak on no index lattice; a peak with
    # no twist (23.39 A / 0.72 deg: a translation along the axis) is never the coarse operator
    idx = [dict(rise_a=1.3985, twist_deg=22.04)]
    bad = dict(z_a=[23.39], phi_deg=[0.72], c=[0.9])
    best = dict(rise_a=1.856, twist_deg=29.18, sym="C1")
    off = dict(z_a=[23.39, 21.0], phi_deg=[0.72, 30.0], c=[0.9, 0.5])
    p = helsearch.plan_then(helsearch.HelicalSearchSettings(then_refine="coarse_first"), best, 7.5, [], off, 99.0,
                            index_top=dict(idx[0], sym="C1"), index_cands=idx)
    assert p["kind"] == "coarse_first" and abs(p["rise_a"] - 21.0) < 1e-6
    p = helsearch.plan_then(helsearch.HelicalSearchSettings(then_refine="coarse_first"), best, 7.5, [], bad, 99.0,
                            index_top=dict(idx[0], sym="C1"), index_cands=idx)
    assert p["kind"] == "lattice"
    p = helsearch.plan_then(helsearch.HelicalSearchSettings(then_refine="auto"), best, 7.5, [], bad, 99.0,
                            index_top=dict(idx[0], sym="C1"), index_cands=idx)
    assert p["kind"] == "lattice"
    # the follow-up of a search holding 1.3998 / -22.036, planned at 1.4006: made through the input with the held values
    made = []
    real = scheduler.queue_job
    monkeypatch.setattr(scheduler, "queue_job", lambda project, t, i, sett=None, label="", **k: made.append(
        (t, i, sett)) or real(project, t, i, sett, label, **k))
    j = prj.job(P["hs"].id)
    r = dict(index_info={}, warnings=[], landscape={}, aligned=np.zeros((8, 8, 8)), apix=1.0, n=1, coarse=None)
    plan = helsearch.queue_then(prj, j, helsearch.HelicalSearchSettings(then_refine="fine"),
                                dict(rise_a=1.4006, twist_deg=-22.0365, sym="C1"), r, log=lambda *a: None)
    t, i, sett = made[0]
    assert i.get("helix") == P["hs"].id and sett["helical_rise_a"] == 1.3998 and plan["refine"]


def test_refined_symmetry_of_a_helical_refine3d(P):
    """A finished helical Refine3D that refined its rise and twist (helical_search) holds the symmetry it ended with:
    the helix input of the next refinement takes it (values filled, other values refused), the chooser lists it, its
    page suggests refining again with it; one that kept the given values holds none."""
    prj = P["prj"]
    hel = dict(rise_a=1.39971, twist_deg=22.03612, sym="C1", search=True, given=dict(rise_a=1.408, twist_deg=22.03))
    r = prj.new_job("Refine3D", dict(particles=P["sel"].id, helical_rise_a=1.408, helical_twist_deg=22.03,
                                     helical_search=True), [P["sel"]], "helical")
    prj.set_status(r, "finished", dict(resolution_a=3.1, helical=hel))
    fixed = prj.new_job("Refine3D", dict(particles=P["sel"].id, helical_rise_a=1.408, helical_twist_deg=22.03),
                        [P["sel"]], "fixed")
    prj.set_status(fixed, "finished", dict(resolution_a=3.2, helical=dict(hel, search=False)))
    r, fixed = prj.job(r.id), prj.job(fixed.id)
    assert hj.chosen_of(r) == dict(rise_a=1.39971, twist_deg=22.03612, sym="C1", source="refined")
    assert hj.chosen_of(fixed) is None and hj.chosen_of(prj.job(P["r3"].id)) is None
    assert "helix" in jobinputs.holds(prj, r) and "helix" not in jobinputs.holds(prj, fixed)
    ids = [c["id"] for c in jobinputs.candidates(prj, "Refine3D", "helix")]
    assert r.id in ids and fixed.id not in ids and P["hs"].id in ids
    j = jobs.new_job(prj, "Refine3D", {"particles": r.id, "helix": r.id}, {})
    p = prj.job(j.id).params
    assert (p["helical_rise_a"], p["helical_twist_deg"], p["helical_sym"], p["helix"]) == (1.39971, 22.03612, "C1", r.id)
    with pytest.raises(ValueError, match="holds"):
        jobs.new_job(prj, "Refine3D", {"particles": r.id, "helix": r.id}, {"helical_rise_a": 1.5})
    with pytest.raises(ValueError, match="did not refine"):
        jobs.new_job(prj, "Refine3D", {"particles": r.id, "helix": fixed.id}, {})
    nxt = [x for x in jobinputs.suggest_next(prj, r.id, limit=20) if x["type"] == "Refine3D"
           and (x.get("inputs") or {}).get("helix") == r.id]
    assert nxt and "1.3997" in nxt[0]["why"]
    from celeris.jobworkflows import helix_context
    vals, src = helix_context(prj, {"helix": r.id})
    assert vals["helical_rise_a"] == 1.39971 and src == f"Refine3D {r.id:03d}"
