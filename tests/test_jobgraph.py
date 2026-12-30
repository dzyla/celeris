# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The project's jobs as a node graph (celeris/jobgraph.py): sockets from the registry, wires from the stored inputs,
read from the catalog alone. CPU, no job runs: catalog rows only."""
import json

from celeris import jobgraph
from celeris.project import Project


def _chain(tmp_path):
    """Import -> MotionCtf -> Pick + DeepPick -> MergePicks -> Extract -> Class2D -> Select -> InitialModel -> Refine3D
    (the Refine3D also takes the ab initio's map as its reference), as rows in a catalog."""
    prj = Project(str(tmp_path / "prj"))
    imp = prj.new_job("Import", dict(movies="synthetic"), [], "syn")
    mc = prj.new_job("MotionCtf", dict(apix=1.0, movies=imp.id), [imp], "mc")
    pk = prj.new_job("Pick", dict(micrographs=mc.id, diameter_a=150.0), [mc], "blob")
    dp = prj.new_job("DeepPick", dict(micrographs=mc.id, diameter_a=150.0), [mc], "net")
    mg = prj.new_job("MergePicks", dict(picks=[pk.id, dp.id], rule="rank", min_sources=1), [pk, dp], "merge")
    ex = prj.new_job("Extract", dict(picks=mg.id), [mg], "ex")
    c2 = prj.new_job("Class2D", dict(particles=ex.id), [ex], "c2")
    se = prj.new_job("Select", dict(source=c2.id, classes=[1, 2]), [c2], "sel")
    ab = prj.new_job("InitialModel", dict(class2d=se.id), [se], "ab")
    rf = prj.new_job("Refine3D", dict(particles=se.id, poses=ab.id, reference=ab.id), [se, ab], "rf")
    return prj, dict(imp=imp, mc=mc, pk=pk, dp=dp, mg=mg, ex=ex, c2=c2, se=se, ab=ab, rf=rf)


def test_sockets_follow_the_registry():
    assert jobgraph.outputs("Import") == ["movies"]
    assert jobgraph.outputs("MotionCtf") == ["micrographs"]
    assert jobgraph.outputs("MergePicks") == ["locations"]
    assert jobgraph.outputs("Extract") == ["particles"]
    # 2D classes: the class images and their particles (owner, 12-18); ab initio: poses and maps; refinement: + masks
    assert jobgraph.outputs("Class2D") == ["particles", "classes"]
    assert set(jobgraph.outputs("InitialModel")) >= {"poses", "maps"}
    assert set(jobgraph.outputs("Refine3D")) >= {"poses", "maps", "masks"}
    # a Select carries poses only when its source has them
    assert jobgraph.outputs("Select", src_type="Class2D") == ["particles"]
    assert jobgraph.outputs("Select", src_type="Refine3D") == ["particles", "poses"]


def test_the_project_as_nodes_and_wires(tmp_path):
    prj, j = _chain(tmp_path)
    g = jobgraph.build(prj.jobs(), live_ids=[j["pk"].id, j["mg"].id])
    by = {n["id"]: n for n in g["nodes"]}
    assert set(by) == {x.id for x in j.values()}
    wires = {(e["source"], e["target"], e["socket"], e["kind"]) for e in g["edges"]}
    assert wires == {
        (j["imp"].id, j["mc"].id, "movies", "movies"),
        (j["mc"].id, j["pk"].id, "micrographs", "micrographs"),
        (j["mc"].id, j["dp"].id, "micrographs", "micrographs"),
        (j["pk"].id, j["mg"].id, "picks", "locations"),            # a many input: two wires into one socket
        (j["dp"].id, j["mg"].id, "picks", "locations"),
        (j["mg"].id, j["ex"].id, "picks", "locations"),
        (j["ex"].id, j["c2"].id, "particles", "particles"),
        (j["c2"].id, j["se"].id, "source", "classes"),
        (j["se"].id, j["ab"].id, "class2d", "particles"),
        (j["se"].id, j["rf"].id, "particles", "particles"),
        (j["ab"].id, j["rf"].id, "poses", "poses"),
        (j["ab"].id, j["rf"].id, "reference", "maps"),
    }
    mg = by[j["mg"].id]
    assert [(i["name"], i["many"]) for i in mg["inputs"]] == [("picks", True)]
    assert mg["outputs"] == ["locations"] and mg["session"] and not by[j["ex"].id]["session"]
    rf = by[j["rf"].id]
    assert [i["name"] for i in rf["inputs"]][:3] == ["particles", "poses", "reference"]
    # the layout runs left to right with the data: every wire goes to a later column
    assert all(by[e["source"]]["x"] < by[e["target"]]["x"] for e in g["edges"])
    # settings on a node: the form's basic fields that are set
    assert {s["key"] for s in by[j["pk"].id]["settings"]} <= set(prj.job(j["pk"].id).params)


def test_an_input_no_declared_input_names_is_still_a_wire(tmp_path):
    prj, j = _chain(tmp_path)
    # a job made from another one outside its declared inputs (older jobs, a template source)
    x = prj.new_job("Pick", dict(micrographs=j["mc"].id, diameter_a=150.0), [j["mc"], j["c2"]], "tmpl")
    g = jobgraph.build(prj.jobs())
    other = [e for e in g["edges"] if e["target"] == x.id and e["socket"] == jobgraph.OTHER]
    assert [(e["source"], e["kind"]) for e in other] == [(j["c2"].id, "particles")]
    node = next(n for n in g["nodes"] if n["id"] == x.id)
    assert node["inputs"][-1]["name"] == jobgraph.OTHER


def test_rows_as_dicts_and_bad_values(tmp_path):
    rows = [dict(id=1, type="Import", name="001_Import", label="", status="finished", params="{}", inputs="[]"),
            dict(id=2, type="MotionCtf", name="002_MotionCtf", label="", status="queued",
                 params=json.dumps(dict(movies="1")), inputs="not json"),
            dict(id=3, type="NoSuchType", name="003_X", label="", status="finished",
                 params=json.dumps(dict(source=99)), inputs=json.dumps([2, 99]))]
    g = jobgraph.build(rows)
    assert [(e["source"], e["target"], e["plan"]) for e in g["edges"]] == [(1, 2, True), (2, 3, False)]
    assert next(n for n in g["nodes"] if n["id"] == 3)["outputs"] == []


# ------------------------------------------------------------------------------------------- wiring and drafts (phase 5)
def _finished(prj, *jobs):
    for x in jobs:
        prj.set_status(prj.job(x.id), "finished")


def test_targets_say_where_a_wire_can_go(tmp_path):
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    t = jobgraph.targets(prj, j["ex"].id)
    assert t["kinds"] == ["particles"]
    at = {(x["node"], x["input"]): x for x in t["targets"]}
    # the 2D classification already takes it; a refinement's particles can, as a draft copy (it has finished)
    assert not at[(j["c2"].id, "particles")]["ok"] and "already" in at[(j["c2"].id, "particles")]["why"]
    rf = at[(j["rf"].id, "particles")]
    assert rf["ok"] and rf["action"] == "copy"
    # inputs of another kind are not targets at all (the page greys them by kind)
    assert (j["rf"].id, "reference") not in at and (j["mc"].id, "movies") not in at
    # a job it was made from: a loop
    assert not at.get((j["mg"].id, "picks"), {"ok": False})["ok"]
    # a new job dropped on empty space: Class2D takes particles
    assert any(x["type"] == "Class2D" and [i["name"] for i in x["inputs"]] == ["particles"] for x in t["types"])


def test_a_live_job_is_not_rewired(tmp_path):
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    t = jobgraph.targets(prj, j["ex"].id, live_ids=[j["rf"].id])
    rf = next(x for x in t["targets"] if x["node"] == j["rf"].id and x["input"] == "particles")
    assert not rf["ok"] and "Live session" in rf["why"]
    try:
        jobgraph.wire(prj, j["rf"].id, "particles", j["ex"].id, live_ids=[j["rf"].id])
        raise AssertionError("a Live session's job was rewired")
    except ValueError as e:
        assert "Live session" in str(e)


def test_a_finished_job_gets_a_draft_copy(tmp_path):
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    before = prj.job(j["rf"].id).params
    out = jobgraph.wire(prj, j["rf"].id, "particles", j["ex"].id)
    assert out["action"] == "copy" and jobgraph.is_draft(out["draft"])
    assert prj.job(j["rf"].id).params == before                  # never changed in place
    d = jobgraph.draft(prj, out["draft"])
    assert d["type"] == "Refine3D" and d["from"] == j["rf"].id
    assert str(d["inputs"]["particles"]) == str(j["ex"].id)
    assert str(d["inputs"]["poses"]) == str(j["ab"].id)          # the other inputs stay
    assert "particles" not in d["settings"]                       # inputs are not settings
    # drawn as a node of its own, its wires dashed (plan), to the right of its inputs
    g = jobgraph.build(prj.jobs(), drafts=jobgraph.drafts(prj))
    by = {n["id"]: n for n in g["nodes"]}
    node = by[out["draft"]]
    assert node["draft"] and node["status"] == "draft" and node["copy_of"] == j["rf"].id
    into = [e for e in g["edges"] if e["target"] == out["draft"]]
    assert {(e["source"], e["socket"]) for e in into} >= {(j["ex"].id, "particles"), (j["ab"].id, "poses")}
    assert all(e["plan"] for e in into) and all(by[e["source"]]["x"] < node["x"] for e in into)


def test_a_draft_takes_wires_and_many_inputs_add(tmp_path):
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    d = jobgraph.add_draft(prj, "MergePicks", {"picks": [j["pk"].id]})
    jobgraph.wire(prj, d["id"], "picks", j["dp"].id)
    assert [str(x) for x in jobgraph.draft(prj, d["id"])["inputs"]["picks"]] == [str(j["pk"].id), str(j["dp"].id)]
    jobgraph.wire(prj, d["id"], "picks", j["pk"].id, remove=True)
    assert jobgraph.draft(prj, d["id"])["inputs"]["picks"] == [str(j["dp"].id)]
    # a wire its input refuses changes nothing
    try:
        jobgraph.wire(prj, d["id"], "picks", j["ab"].id)
        raise AssertionError("an ab initio was wired as picks")
    except ValueError:
        pass
    assert jobgraph.draft(prj, d["id"])["inputs"]["picks"] == [str(j["dp"].id)]
    # an unknown setting is refused when the draft is made, not at Run
    try:
        jobgraph.add_draft(prj, "Class2D", {"particles": j["ex"].id}, {"no_such_setting": 1})
        raise AssertionError("an unknown setting was kept")
    except ValueError:
        pass
    jobgraph.drop_draft(prj, d["id"])
    assert jobgraph.drafts(prj) == []


def test_a_queued_job_is_made_again_with_the_wire(tmp_path, monkeypatch):
    prj, j = _chain(tmp_path)
    _finished(prj, *[x for k, x in j.items() if k != "rf"])
    prj.set_status(prj.job(j["rf"].id), "queued")
    seen = {}
    from celeris import scheduler

    def edit_job(project, job, inputs=None, notes=None, **kw):
        seen.update(job=job, inputs=inputs)
        return project.job(job)
    monkeypatch.setattr(scheduler, "edit_job", edit_job)
    out = jobgraph.wire(prj, j["rf"].id, "particles", j["ex"].id)
    assert out["action"] == "remake" and seen == dict(job=j["rf"].id, inputs={"particles": str(j["ex"].id)})
    # taking an optional input out sends it empty (the job runs without it)
    jobgraph.wire(prj, j["rf"].id, "reference", j["ab"].id, remove=True)
    assert seen["inputs"] == {"reference": ""}


def test_running_a_draft_makes_one_job(tmp_path, monkeypatch):
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    d = jobgraph.add_draft(prj, "Class2D", {"particles": j["ex"].id}, {}, "again")
    from celeris import livesession
    made = []

    def queue_user_job(project, t, inputs, settings, label, lane=None, params=None):
        made.append((t, inputs, label))
        if label == "refuse":
            raise ValueError("refused")
        return project.new_job(t, dict(inputs), [], label)
    monkeypatch.setattr(livesession.movies, "queue_user_job", queue_user_job)
    jn = jobgraph.run_draft(prj, d["id"])
    assert made == [("Class2D", {"particles": str(j["ex"].id)}, "again")] and jobgraph.drafts(prj) == []
    assert prj.job(jn.id).type == "Class2D"
    try:
        jobgraph.run_draft(prj, d["id"])                          # (a second click: no second job)
        raise AssertionError("a draft ran twice")
    except KeyError:
        pass
    # a refused job leaves the draft as it was
    d2 = jobgraph.add_draft(prj, "Class2D", {"particles": j["ex"].id}, {}, "refuse")
    try:
        jobgraph.run_draft(prj, d2["id"])
        raise AssertionError("not refused")
    except ValueError:
        pass
    assert [x["id"] for x in jobgraph.drafts(prj)] == [d2["id"]]


def test_an_unchanged_graph_is_built_once_and_answered_304(tmp_path, monkeypatch):
    """The page asks for the graph at every refresh: while the catalog, the drafts and the session are the same it is
    built and encoded once and a page that has it gets a 304; a new draft or a changed job is in the next answer."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    built = [0]
    orig = jobgraph.build
    monkeypatch.setattr(jobgraph, "build", lambda *a, **k: (built.__setitem__(0, built[0] + 1), orig(*a, **k))[1])
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    first = c.get("/api/project/jobgraph")
    assert first.status_code == 200 and first.headers["etag"] and built[0] == 1
    assert first.json() == json.loads(json.dumps(orig(prj.jobs(), drafts=jobgraph.drafts(prj))))
    again = c.get("/api/project/jobgraph", headers={"if-none-match": first.headers["etag"]})
    assert again.status_code == 304 and not again.content and built[0] == 1
    assert c.get("/api/project/jobgraph").json() == first.json() and built[0] == 1
    d = jobgraph.add_draft(prj, "Class2D", {"particles": j["ex"].id}, {}, "more")       # a draft: no catalog change
    r = c.get("/api/project/jobgraph", headers={"if-none-match": first.headers["etag"]})
    assert r.status_code == 200 and built[0] == 2 and r.headers["etag"] != first.headers["etag"]
    assert any(n["id"] == d["id"] for n in r.json()["nodes"])
    prj.set_status(j["rf"], "failed")                                                      # a catalog change
    r2 = c.get("/api/project/jobgraph", headers={"if-none-match": r.headers["etag"]})
    assert r2.status_code == 200 and built[0] == 3
    assert [n["status"] for n in r2.json()["nodes"] if n["id"] == j["rf"].id] == ["failed"]


def test_the_dashboard_routes(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    t = c.get("/api/project/jobgraph/targets", params={"source": j["ex"].id})
    assert t.status_code == 200 and t.json()["kinds"] == ["particles"]
    r = c.post("/api/project/jobgraph/wire", json={"target": j["rf"].id, "input": "particles", "source": j["ex"].id})
    assert r.status_code == 200 and r.json()["action"] == "copy"
    did = r.json()["draft"]
    g = c.get("/api/project/jobgraph").json()
    assert any(n["id"] == did and n["draft"] for n in g["nodes"])
    # a refusal is a 400 with its words; nothing changes
    r = c.post("/api/project/jobgraph/wire", json={"target": did, "input": "particles", "source": j["mc"].id})
    assert r.status_code == 400 and r.json()["detail"]
    assert str(jobgraph.draft(prj, did)["inputs"]["particles"]) == str(j["ex"].id)
    r = c.post("/api/project/jobgraph/draft", json={"type": "Class2D", "inputs": {"particles": str(j["ex"].id)}})
    assert r.status_code == 200
    assert c.post("/api/project/jobgraph/draft/delete", json={"id": did}).status_code == 200
    assert c.post("/api/project/jobgraph/draft/delete", json={"id": did}).status_code == 400
    assert [d["type"] for d in jobgraph.drafts(prj)] == ["Class2D"]


def test_review_cases_of_the_wiring(tmp_path):
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    # "none" is an input switched off on purpose, not left out (InitialModel / Refine3D poses)
    d = jobgraph.add_draft(prj, "Refine3D", {"particles": j["se"].id, "poses": "none"})
    assert jobgraph.draft(prj, d["id"])["inputs"]["poses"] == "none"
    # a job made again under a new number: the drafts on it read the new one
    jobgraph.repoint_drafts(prj, j["se"].id, 77)
    assert str(jobgraph.draft(prj, d["id"])["inputs"]["particles"]) == "77"
    jobgraph.drop_draft(prj, d["id"])
    # Disconnect takes out the one reference it names (one class of a job given twice stays)
    m = jobgraph.add_draft(prj, "MergePicks", {"picks": [j["pk"].id, j["dp"].id]})
    jobgraph.wire(prj, m["id"], "picks", j["pk"].id, remove=True, ref=str(j["pk"].id))
    assert jobgraph.draft(prj, m["id"])["inputs"]["picks"] == [str(j["dp"].id)]
    from celeris import jobgraph as G
    inp = type("I", (), {"many": True})()
    assert G._with(inp, ["25:1", "25:3"], 25, True, "25:1") == ["25:3"]
    # a failed job is no input
    prj.set_status(prj.job(j["dp"].id), "failed")
    try:
        jobgraph.wire(prj, m["id"], "picks", j["dp"].id)
        raise AssertionError("a failed job was wired")
    except ValueError as e:
        assert "failed" in str(e)
    t = jobgraph.targets(prj, j["dp"].id)
    assert t["targets"] and not any(x["ok"] for x in t["targets"]) and not t["types"]
    # a copy is a new job: it may read a job made from the one it copies (classify the selection again)
    out = jobgraph.wire(prj, j["c2"].id, "particles", j["se"].id)
    assert out["action"] == "copy" and str(jobgraph.draft(prj, out["draft"])["inputs"]["particles"]) == str(j["se"].id)


def test_the_form_takes_a_draft_once(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    d = jobgraph.add_draft(prj, "Class2D", {"particles": j["ex"].id})
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    # a job the make refuses (catalog rows only: no particles): the draft is put back
    r = c.post("/api/project/new", json={"type": "Class2D", "inputs": {"particles": str(j["ex"].id)},
                                         "settings": {"n_classes": "not a number"}, "graph_draft": d["id"]})
    assert r.status_code == 400 and [x["id"] for x in jobgraph.drafts(prj)] == [d["id"]]
    jobgraph.drop_draft(prj, d["id"])                    # (run meanwhile: Run, another form)
    r = c.post("/api/project/new", json={"type": "Class2D", "inputs": {"particles": str(j["ex"].id)},
                                         "graph_draft": d["id"]})
    assert r.status_code == 400 and "no draft" in r.json()["detail"]
    assert len(prj.jobs()) == len(j)                     # nothing made


def test_second_review_cases(tmp_path):
    from celeris import jobgraph as G
    prj, j = _chain(tmp_path)
    _finished(prj, *j.values())
    many = type("I", (), {"many": True})()
    # the same map given twice (HeteroRefine): Disconnect takes out one
    assert G._with(many, ["9", "9", "4"], 9, True, "9") == ["9", "4"]
    # references in one spelling
    d = jobgraph.add_draft(prj, "Refine3D", {"particles": f"{j['se'].id:03d}", "reference": f"{j['ab'].id:03d}"})
    got = jobgraph.draft(prj, d["id"])["inputs"]
    assert got["particles"] == str(j["se"].id) and got["reference"] == str(j["ab"].id)
    jobgraph.repoint_drafts(prj, j["ab"].id, 99)
    assert jobgraph.draft(prj, d["id"])["inputs"]["reference"] == "99"
    # a CTF refit: refused here (its form has other inputs)
    rf = prj.new_job("MotionCtf", dict(movies=j["imp"].id, refit_from=j["mc"].id), [j["mc"]], "refit")
    prj.set_status(prj.job(rf.id), "finished")
    try:
        jobgraph.wire(prj, rf.id, "movies", j["imp"].id)
        raise AssertionError("a CTF refit was rewired")
    except ValueError as e:
        assert "CTF refit" in str(e)


def test_an_input_made_again_turns_its_wires_stale_and_run_to_here(tmp_path, monkeypatch):
    from celeris import inputver, scheduler
    prj, j = _chain(tmp_path)
    for k in ("c2", "se", "ab", "rf"):                   # each starts (its inputs' revisions recorded), then finishes
        prj.set_status(prj.job(j[k].id), "running")
        prj.set_status(prj.job(j[k].id), "finished", {})
    assert prj.job(j["se"].id).params["input_seen"] == {str(j["c2"].id): 0}
    g = jobgraph.build(prj.jobs())
    assert not any(e.get("stale") for e in g["edges"]) and not any(n.get("stale") for n in g["nodes"])
    inputver.remade(prj, prj.job(j["c2"].id))           # 2D classes made again (in place)
    g = jobgraph.build(prj.jobs())
    by = {n["id"]: n for n in g["nodes"]}
    assert [(e["source"], e["target"]) for e in g["edges"] if e.get("stale")] == [(j["c2"].id, j["se"].id)]
    assert "was made again since it ran" in by[j["se"].id]["stale"]
    assert "out of date" in by[j["rf"].id]["stale"] and not by[j["c2"].id].get("stale")
    assert [x.id for x in jobgraph.stale_chain(prj, j["rf"].id)] == [j["se"].id, j["ab"].id, j["rf"].id]
    assert jobgraph.stale_chain(prj, j["c2"].id) == []
    made = []

    def fake(project, typ, inputs, settings=None, label="", lane=None, params=None, **kw):
        n = project.new_job(typ, dict(inputs, **(params or {})), [], label)
        made.append((typ, dict(inputs)))
        return n
    monkeypatch.setattr(scheduler, "queue_job", fake)
    out = jobgraph.run_to_here(prj, j["rf"].id)
    assert [t for t, _ in made] == ["Select", "InitialModel", "Refine3D"] and len(out["queued"]) == 3
    se2, ab2 = (prj.job(n) for n in out["queued"][:2])
    assert made[0][1]["source"] == j["c2"].id                                   # on the 2D classes made again
    assert made[1][1]["class2d"] == se2.id and made[2][1] == dict(particles=se2.id, poses=ab2.id, reference=ab2.id)
    import pytest
    with pytest.raises(ValueError, match="up to date"):
        jobgraph.run_to_here(prj, j["c2"].id)
    # pressed again: one chain - the jobs made again are taken, none made a second time
    with pytest.raises(ValueError, match="already made again"):
        jobgraph.run_to_here(prj, j["rf"].id)
    assert len(made) == 3
    prj.set_status(prj.job(se2.id), "running")           # the chain half way: still one
    prj.set_status(prj.job(se2.id), "finished", {})
    with pytest.raises(ValueError, match="already made again"):
        jobgraph.run_to_here(prj, j["rf"].id)
    assert len(made) == 3
    prj.set_status(prj.job(out["queued"][2]), "cancelled", {})    # its last link stopped: that one alone is made again
    again = jobgraph.run_to_here(prj, j["rf"].id)
    assert [t for t, _ in made[3:]] == ["Refine3D"] and made[3][1] == dict(particles=se2.id, poses=ab2.id, reference=ab2.id)
    assert len(again["queued"]) == 1 and set(again["already"]) == {se2.name, ab2.name}


def test_run_to_here_from_two_dashboards_makes_one_chain(tmp_path, monkeypatch):
    """Two dashboard processes on one project press Run to here at once: scheduler.HOLD is one process's, so each
    looked for the jobs made again before the other had made one - two chains. The project's own lock (a file) lets
    one in at a time: the second finds the first's jobs and is refused. Two threads stand in for the processes (HOLD
    taken away); the second is let go while the first is making its chain."""
    import contextlib
    import threading
    import pytest
    from celeris import inputver, scheduler
    prj, j = _chain(tmp_path)
    for k in ("c2", "se", "ab", "rf"):
        prj.set_status(prj.job(j[k].id), "running")
        prj.set_status(prj.job(j[k].id), "finished", {})
    inputver.remade(prj, prj.job(j["c2"].id))
    monkeypatch.setattr(scheduler, "HOLD", contextlib.nullcontext())
    made, second_in, out = [], threading.Event(), {}
    real_lock = jobgraph._one_at_a_time

    @contextlib.contextmanager
    def lock(project):
        if threading.current_thread().name == "second":
            second_in.set()                           # (about to ask for the lock)
        with real_lock(project):
            yield
    monkeypatch.setattr(jobgraph, "_one_at_a_time", lock)

    def fake(project, typ, inputs, settings=None, label="", lane=None, params=None, **kw):
        if not made:                                  # the first chain is being made: the second press arrives
            t = threading.Thread(target=second, name="second")
            out["t"] = t
            t.start()
            assert second_in.wait(10)
        n = project.new_job(typ, dict(inputs, **(params or {})), [], label)
        made.append(typ)
        return n

    def second():
        try:
            out["second"] = jobgraph.run_to_here(Project(prj.root), j["rf"].id)
        except ValueError as e:
            out["second"] = str(e)
    monkeypatch.setattr(scheduler, "queue_job", fake)
    first = jobgraph.run_to_here(prj, j["rf"].id)
    out["t"].join(20)
    assert len(first["queued"]) == 3 and made == ["Select", "InitialModel", "Refine3D"], (made, out.get("second"))
    assert "already made again" in str(out["second"])


def test_run_to_here_moves_the_poses_a_class2d_keeps(tmp_path, monkeypatch):
    """A Class2D made on an alignment job keeps it as poses_from (a hidden setting): made again in a stale chain, it
    names the alignment made again, not the old one."""
    from celeris import inputver, scheduler
    from celeris import jobs
    from celeris.jobspec import params_of
    prj, j = _chain(tmp_path)
    c = prj.new_job("Class2D", params_of(jobs.Class2DSettings(poses_from=j["ab"].id)) | dict(particles=j["se"].id),
                    [j["se"], j["ab"]], "views")
    for x in (j["c2"], j["se"], j["ab"], c):
        prj.set_status(prj.job(x.id), "running")
        prj.set_status(prj.job(x.id), "finished", {})
    inputver.remade(prj, prj.job(j["c2"].id))
    made = []

    def fake(project, typ, inputs, settings=None, label="", lane=None, params=None, **kw):
        n = project.new_job(typ, dict(inputs, **(params or {})), [], label)
        made.append((typ, dict(inputs), dict(settings or {})))
        return n
    monkeypatch.setattr(scheduler, "queue_job", fake)
    out = jobgraph.run_to_here(prj, c.id)
    names = dict(zip([t for t, _, _ in made], out["queued"]))
    assert [t for t, _, _ in made] == ["Select", "InitialModel", "Class2D"], made
    assert made[2][2]["poses_from"] == prj.job(names["InitialModel"]).id != j["ab"].id


def test_an_initial_model_from_a_select_is_wired_as_a_rerun_reads_it(tmp_path):
    """Wires are drawn as wiring acts, on jobspec.input_refs, not from the raw params. An InitialModel made from a
    Select (class2d = the Select's Class2D, select = the Select) is not drawn with the Class2D on class2d and the
    Select on a grey "other" socket (whose disconnect answers "nothing changed"). It is drawn as wiring reads it: the
    Select on class2d, no "other" socket."""
    prj, j = _chain(tmp_path)
    ab = prj.new_job("InitialModel", dict(class2d=j["c2"].id, select=j["se"].id), [j["se"]], "ab2")
    g = jobgraph.build(prj.jobs())
    into = [(e["source"], e["socket"]) for e in g["edges"] if e["target"] == ab.id]
    assert into == [(j["se"].id, "class2d")], into
    node = next(n for n in g["nodes"] if n["id"] == ab.id)
    assert jobgraph.OTHER not in [i["name"] for i in node["inputs"]]
