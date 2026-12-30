# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Workflows (jobworkflows.py, docs/workflows.md), copy / paste of settings (web/presetmerge.js) and deleting a job with
every job made from it (Project.delete_tree): a workflow saved from a project's jobs holds their types, settings
(preset-like partial values: nothing naming a job, a class or a file of the project, no GPU choice, nothing the
project's context gave) and edges, the inputs from outside as slots; applied, it queues ordinary jobs on ordinary
inputs, none when one cannot be made. CPU only, no data (the tutorial's chain on fake movies), a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_workflows.py
"""
import json
import os
import shutil
import subprocess

import numpy as np
import pytest
import yaml

from celeris import jobpresets as jp, jobs, jobworkflows as wf, scheduler
from celeris.project import Project


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """A temporary HOME: the user's files are tmp/.config/celeris/{presets,workflows}.yaml."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))          # (~ on Windows)
    monkeypatch.setenv("USERPROFILE", str(h))           # Windows: expanduser reads USERPROFILE, not HOME
    for k in ("CELERIS_PRESETS", "CELERIS_WORKFLOWS", "CELERIS_CONFIG_DIR"):
        monkeypatch.delenv(k, raising=False)
    return h


def _tutorial_project(tmp_path):
    """The tutorial's chain (Import -> ... -> Sharpen) on three fake movies: every job made, none run."""
    import tifffile
    import celeris.tutorial as tut
    root, data = str(tmp_path / "p"), tmp_path / "data"
    folder = data / os.path.dirname(tut._MOVIES["betagal"])
    folder.mkdir(parents=True)
    Project(root)
    tut.write_state(root, dict(dataset="betagal", data_dir=str(data), chain={}))
    for i in range(3):
        tifffile.imwrite(str(folder / f"m{i}{os.path.splitext(tut._MOVIES['betagal'])[1]}"),
                         np.zeros((4, 16, 16), np.uint8))
    st = tut.build_chain(root, "betagal")
    return Project(root), st["chain"]


def _motion(prj, **kw):
    mc = prj.new_job("MotionCtf", dict(dict(apix=1.0, bin=1.0, dose_total=30.0, kv=300.0, cs_mm=2.7,
                                            amp_contrast=0.1), **kw))
    prj.set_status(mc, "waiting", dict(waiting="a test"))                 # never started by a queue
    return mc


# --------------------------------------------------------------------------------------------- built-in
@pytest.mark.parametrize("w", wf.BUILTIN, ids=lambda w: w["name"])
def test_builtin_workflows_are_valid(w):
    c = wf.check(w)
    assert not c["broken"] and c["problems"] == [] and all(j["problems"] == [] for j in c["jobs"]), c
    for j in c["jobs"]:                                       # presets named exist, asked settings are settings
        assert not w["jobs"][[x["key"] for x in w["jobs"]].index(j["key"])].get("preset") or j["preset"]


def test_the_tutorial_chain_is_the_builtin_workflow(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    w = wf.builtin("2D classes to a sharpened map")
    assert [j["key"] for j in w["jobs"]] == ["select", "initial", "refine", "sharpen"]
    assert [prj.job(chain[j["key"]]).type for j in w["jobs"]] == [j["type"] for j in w["jobs"]]
    assert w["slots"][0]["name"] == "class2d" and "Class2D" in w["slots"][0]["types"] and not w["slots"][0]["optional"]
    assert prj.job(chain["select"]).params["mode"] == "wait"


# --------------------------------------------------------------------------------------------- capture
def test_capture_keeps_types_values_and_edges_not_the_project(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    c = wf.capture(prj, chain["pick"])                        # Pick and everything made from it
    w = c["workflow"]
    keys = [j["key"] for j in w["jobs"]]
    assert keys == ["pick", "extract", "class2d", "select", "initialmodel", "refine3d", "sharpen"]
    assert [s["name"] for s in w["slots"]] == ["micrographs"] and w["slots"][0]["from"] == chain["motion"]
    by = {j["key"]: j for j in w["jobs"]}
    assert by["pick"]["inputs"] == {"micrographs": {"slot": "micrographs"}}
    assert by["select"]["inputs"] == {"source": {"job": "class2d"}}
    assert by["initialmodel"]["inputs"] == {"class2d": {"job": "select"}}          # the Select, as chosen
    assert by["refine3d"]["inputs"]["particles"] == {"job": "initialmodel"}       # particles + poses: one choice
    assert by["pick"]["values"]["diameter_a"] == 150.0 and by["initialmodel"]["values"]["sym"] == "D2"
    assert "start" not in by["initialmodel"]["values"] and "dark" not in by["extract"]["values"]   # make()'s
    assert all("gpus" not in j["values"] for j in w["jobs"])
    for j in w["jobs"]:                                       # nothing naming a job / file / class of the project
        spec = wf._spec(j["type"])
        assert not [k for k, v in j["values"].items() if jp.excluded(spec, k, v)], j
    # the whole chain: Import's movie folder is the user's to give (ask), not a value
    w2 = wf.capture(prj, list(chain.values()))["workflow"]
    imp = w2["jobs"][0]
    assert imp["type"] == "Import" and "movies" in imp["ask"] and "movies" not in imp["values"] and w2["slots"] == []
    ck = wf.check(w2)
    assert not ck["broken"] and ck["problems"] == []


def test_a_voted_blob_shape_is_not_a_workflow_value(tmp_path):
    """A Pick with blob_shape auto stores the shape its first micrographs voted for over "auto" (pipeline._vote_shape:
    blob_shape "disk 0.6" + shape_votes). A workflow made from it lets the next data set's micrographs vote; a shape the
    user chose (no votes) stays a value."""
    prj = Project(str(tmp_path / "p"))
    mc = _motion(prj)
    pk = jobs.new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": 150.0})
    assert pk.params["blob_shape"] == "auto"
    prj.update_params(pk, shape_votes={"disk 0.6": 91.2, "disk 0.4": 89.8}, shape_voted=8, blob_shape="disk 0.6")
    vals = wf.capture(prj, [pk.id])["workflow"]["jobs"][0]["values"]
    assert vals == {"diameter_a": 150.0}, vals
    asked = jobs.new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": 150.0, "blob_shape": "ring 0.75"})
    vals = wf.capture(prj, [asked.id])["workflow"]["jobs"][0]["values"]
    assert vals == {"diameter_a": 150.0, "blob_shape": "ring 0.75"}, vals


def test_an_input_job_that_is_gone_is_left_out_with_a_note(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    pk = prj.job(chain["pick"])
    prj.update_params(pk, micrographs="999")                  # (its input purged: the edge was a KeyError)
    c = wf.capture(prj, [pk.id])
    assert c["workflow"]["jobs"][0]["inputs"] == {} and any("999" in n and "gone" in n for n in c["notes"])


def test_stain_and_sample_values_stay_with_the_project(tmp_path):
    prj = Project(str(tmp_path / "p"))
    st = _motion(prj, stain=True)
    pk = jobs.new_job(prj, "Pick", {"micrographs": st.id}, {"diameter_a": 120.0, "min_dist_frac": 0.4})
    assert pk.params["dark"] is False                          # the stain default
    c = wf.capture(prj, [pk.id])
    vals = c["workflow"]["jobs"][0]["values"]
    assert vals == {"diameter_a": 120.0, "min_dist_frac": 0.4}, vals   # dark came from the project, not the user
    assert any("dark" in n for n in c["notes"])
    wf.save(c, "pick it", scope="project", project=prj)
    cryo = _motion(prj)
    r = wf.apply(prj, "pick it", {"micrographs": cryo.id})
    assert prj.job(r["jobs"][0]["name"]).params["dark"] is True        # this project's context: cryo-EM
    r = wf.apply(prj, "pick it", {"micrographs": st.id})
    assert prj.job(r["jobs"][0]["name"]).params["dark"] is False       # stain again


# --------------------------------------------------------------------------------------------- the files
def test_save_load_rename_delete(tmp_path, home):
    prj, chain = _tutorial_project(tmp_path)
    c = wf.capture(prj, chain["class2d"])
    w = wf.save(c, "after 2D", "mine", scope="user")
    assert w["scope"] == "user" and [s["name"] for s in w["slots"]] == ["particles"]
    f = home / ".config" / "celeris" / "workflows.yaml"
    assert f.exists() and yaml.safe_load(f.read_text(encoding="utf-8"))["workflows"][0]["name"] == "after 2D"
    assert wf.user_path() == os.path.join(os.path.dirname(jp.user_path()), "workflows.yaml")   # beside presets.yaml
    wf.save(c, "after 2D, here", scope="project", project=prj)
    names = {(x["name"], x["scope"]) for x in wf.load(prj)}
    assert {("after 2D", "user"), ("after 2D, here", "project"), ("2D classes to a sharpened map", "builtin")} <= names
    raw = wf.raw("after 2D", prj)
    wf.save(raw, "renamed", old_name="after 2D", scope="user")
    assert [x["name"] for x in wf.load() if x["scope"] == "user"] == ["renamed"]
    with pytest.raises(ValueError):
        wf.save(raw, "2D classes to a sharpened map")              # a built-in name
    bad = json.loads(json.dumps(raw))
    bad["jobs"][0]["values"]["no_such_setting"] = 1
    with pytest.raises(ValueError):
        wf.save(bad, "bad")
    bad = json.loads(json.dumps(raw))
    bad["jobs"][1]["values"]["classes"] = [1]                     # names classes of one project
    with pytest.raises(ValueError):
        wf.save(bad, "bad")
    wf.delete("renamed", "user")
    wf.delete("after 2D, here", "project", prj)
    with pytest.raises(ValueError):
        wf.delete("2D classes to a sharpened map", "builtin")
    assert not [x for x in wf.load(prj) if x["scope"] != "builtin"]


def test_workflows_file_from_the_environment(tmp_path, monkeypatch):
    f = tmp_path / "lab" / "wf.yaml"
    monkeypatch.setenv("CELERIS_WORKFLOWS", str(f))
    prj, chain = _tutorial_project(tmp_path)
    wf.save(wf.capture(prj, chain["sharpen"]), "s")
    assert f.exists()


def test_a_stale_saved_workflow_is_reported_not_fatal(tmp_path, home):
    prj, chain = _tutorial_project(tmp_path)
    c = wf.capture(prj, chain["class2d"])["workflow"]
    c["name"] = "old"
    c["jobs"][0]["values"]["n_clases_typo"] = 3                   # a setting renamed since
    c["jobs"][0]["values"]["n_classes"] = "many"                  # a value that no longer converts
    c["jobs"][-1]["preset"] = "a preset deleted since"
    f = home / ".config" / "celeris" / "workflows.yaml"
    f.parent.mkdir(parents=True)
    f.write_text(yaml.safe_dump(dict(workflows=[c, dict(name="future", jobs=[dict(key="x", type="Hologram")])])), encoding="utf-8")
    ws = {w["name"]: w for w in wf.load()}
    old, fut = ws["old"], ws["future"]
    probs = " ".join(old["jobs"][0]["problems"] + old["jobs"][-1]["problems"])
    assert "n_clases_typo" in probs and "n_classes" in probs and "preset" in probs and not old["broken"]
    assert fut["broken"] and "Hologram" in " ".join(fut["jobs"][0]["problems"])
    with pytest.raises(ValueError):
        wf.apply(prj, "future")
    p = wf.plan(prj, "old", {"particles": chain["extract"]})       # the rest still applies
    assert p["ok"], p["errors"]


# --------------------------------------------------------------------------------------------- apply
def test_apply_queues_ordinary_jobs_on_each_other(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    wf.save(wf.capture(prj, chain["class2d"]), "after 2D", scope="project", project=prj)
    n0 = len(prj.jobs())
    with pytest.raises(ValueError, match="particles"):
        wf.apply(prj, "after 2D", {})                             # the slot is needed
    with pytest.raises(ValueError):
        wf.apply(prj, "after 2D", {"particles": chain["motion"]})  # not a particles job
    assert len(prj.jobs()) == n0
    p = wf.plan(prj, "after 2D", {"particles": chain["extract"]}, {"*": {"sym": "C4"}, "Class2D": {"n_classes": 20}},
                label="try")
    assert p["ok"] and [j["key"] for j in p["jobs"]] == ["class2d", "select", "initialmodel", "refine3d", "sharpen"]
    src = {j["key"]: {s["name"]: s for s in j["settings"]} for j in p["jobs"]}
    assert src["class2d"]["n_classes"]["src"] == "given" and src["initialmodel"]["sym"]["value"] == "C4"
    assert {"src": "select", "dst": "initialmodel", "input": "class2d"} in p["edges"]
    r = wf.apply(prj, "after 2D", {"particles": chain["extract"]}, {"*": {"sym": "C4"}, "Class2D": {"n_classes": 20}},
                 label="try")
    made = {j["key"]: prj.job(j["name"]) for j in r["jobs"]}
    assert all(j.status == "queued" for j in made.values()) and len(prj.jobs()) == n0 + 5
    assert made["class2d"].params["n_classes"] == 20 and made["class2d"].inputs == [prj.job(chain["extract"]).id]
    assert made["select"].params["source"] == made["class2d"].id and made["select"].params["mode"] == "wait"
    assert made["initialmodel"].params["select"] == made["select"].id and made["initialmodel"].params["sym"] == "C4"
    assert made["refine3d"].params["sym"] == "C4" and made["sharpen"].inputs == [made["refine3d"].id]
    assert all(j.label.startswith("try") for j in made.values())
    assert made["sharpen"].params["workflow"] == "after 2D" and "gpus" not in {k for k, v in made["class2d"].params.items()
                                                                              if k == "gpus" and v != "auto"}


def test_nothing_is_queued_when_one_job_cannot_be_made(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    wf.save(wf.capture(prj, chain["class2d"]), "after 2D", scope="project", project=prj)
    before = set(prj.jobs()["name"])
    with pytest.raises(ValueError, match="nothing was queued"):
        wf.apply(prj, "after 2D", {"particles": chain["extract"]}, {"refine3d": {"n_iter": "lots"}})
    assert set(prj.jobs()["name"]) == before                      # the four made before it are in the Trash
    assert os.path.isdir(os.path.join(prj.root, "Trash"))


def test_presets_in_a_workflow_and_the_builtin_one(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    jp.save("Refine3D", "fast here", dict(max_res_a=8.0), scope="project", project=prj)
    raw = wf.raw("2D classes to a sharpened map")
    raw["jobs"][2]["preset"] = "fast here"
    raw["jobs"][2]["values"] = dict(n_iter=6)
    wf.save(raw, "mine", scope="project", project=prj)
    r = wf.apply(prj, "mine", {"class2d": chain["class2d"]}, {"*": {"sym": "D2"}, "refine": {"n_iter": 7}})
    ref = prj.job([j for j in r["jobs"] if j["key"] == "refine"][0]["name"])
    assert ref.params["max_res_a"] == 8.0 and ref.params["n_iter"] == 7 and ref.params["sym"] == "D2"
    p = wf.plan(prj, "2D classes to a sharpened map", {"class2d": chain["class2d"]})
    assert p["ok"] and {j["key"]: j["unset"] for j in p["jobs"]}["initial"] == ["sym"]   # the symmetry: asked


# --------------------------------------------------------------------------------------------- delete with what came after
def test_delete_tree(tmp_path):
    prj, chain = _tutorial_project(tmp_path)
    ext = prj.job(chain["extract"])
    tree = prj.descendants(ext)
    assert tree == [chain[k] for k in ("class2d", "select", "initial", "refine", "sharpen")]
    with pytest.raises(ValueError, match="input of"):
        prj.delete_job(ext)
    with pytest.raises(ValueError, match="not 3"):
        prj.delete_tree(ext, confirm=3)
    r = prj.job(chain["refine"])
    prj.set_status(r, "running")                                  # this process: alive
    with pytest.raises(ValueError, match="running"):
        prj.delete_tree(ext)
    assert prj.job(chain["select"]).status == "queued"           # nothing moved or cancelled
    prj.set_status(prj.job(r.id), "failed")
    out = prj.delete_tree(ext, confirm=6)
    assert len(out) == 6 and all(os.path.isdir(p) for p in out)
    gone = {prj.job(n).status for n in [chain["extract"], *tree]}
    assert gone == {"deleted"} and prj.job(chain["pick"]).status == "queued"


def test_restart_refusal_names_the_jobs_that_used_it(tmp_path):
    prj = Project(str(tmp_path / "p"))
    a = prj.new_job("Class2D", dict(particles=1), [], "a")
    prj.set_status(a, "failed")
    b = prj.new_job("Select", dict(source=a.id), [a], "b")
    prj.set_status(b, "finished")
    why = scheduler.replace_refusal(prj, prj.job(a.id))
    assert b.name in why and "new job" in why and "finished" in why


# --------------------------------------------------------------------------------------------- front ends
def test_python_api(tmp_path):
    import celeris as cel
    prj0, chain = _tutorial_project(tmp_path)
    prj = cel.open(prj0.root)
    assert "2D classes to a sharpened map" in list(cel.workflows()["name"])
    w = prj.job(chain["class2d"]).save_workflow("from 2D", scope="project")
    assert [s["name"] for s in w["slots"]] == ["particles"] and "from 2D" in list(prj.workflows()["name"])
    pv = prj.apply_workflow("from 2D", particles=prj.job(chain["extract"]), preview=True)
    assert pv["ok"]
    made = prj.apply_workflow("from 2D", particles=prj.job(chain["extract"]), settings={"*": {"sym": "C2"}}, log=False)
    assert list(made) == ["class2d", "select", "initialmodel", "refine3d", "sharpen"]
    assert made["refine3d"].params["sym"] == "C2" and made["sharpen"].status == "queued"
    assert prj.job(made["class2d"].id).downstream() == [made[k].name for k in ("select", "initialmodel", "refine3d",
                                                                                "sharpen")]
    out = made["class2d"].delete(downstream=True)
    assert len(out) == 5 and all(x.startswith("Trash") for x in out)
    cel.delete_workflow("from 2D", scope="project", project=prj)


def test_mcp_tools(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from celeris import mcp_server as ms
    prj, chain = _tutorial_project(tmp_path)
    monkeypatch.setattr(ms, "_project", prj)
    assert "2D classes to a sharpened map" in [w["name"] for w in json.loads(ms.workflows())]
    s = json.loads(ms.save_workflow("m", job=chain["class2d"], scope="project"))
    assert s["name"] == "m"
    p = json.loads(ms.apply_workflow("m", {"particles": chain["extract"]}, {"*": {"sym": "C3"}}, preview=True))
    assert p["ok"]
    d = json.loads(ms.downstream_jobs(chain["initial"]))
    assert d["count"] == 3
    out = json.loads(ms.delete_job(chain["initial"], downstream=True, confirm=3))
    assert len(out["trash"]) == 3


def test_dashboard_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = Project(str(tmp_path / "p"))
    mc = _motion(prj)
    pk = jobs.new_job(prj, "Pick", {"micrographs": mc.id}, {"diameter_a": 140.0})
    ex = jobs.new_job(prj, "Extract", {"picks": pk.id}, {})
    for j in (pk, ex):
        prj.set_status(prj.job(j.id), "cancelled")              # never started by the test dashboard's queue
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    d = c.get("/api/project/workflows", headers=H).json()
    assert "2D classes to a sharpened map" in [w["name"] for w in d["workflows"]]
    cap = c.post("/api/project/workflows/capture", headers=H, json=dict(job=pk.name)).json()
    assert [j["key"] for j in cap["workflow"]["jobs"]] == ["pick", "extract"] and cap["checked"]["slots"][0]["name"] == "micrographs"
    r = c.post("/api/project/workflows/save", headers=H, json=dict(workflow=cap["workflow"], name="pk", scope="project"))
    assert r.status_code == 200, r.text
    assert c.get("/api/project/workflows/raw?name=pk", headers=H).json()["scope"] == "project"
    p = c.post("/api/project/workflows/plan", headers=H, json=dict(name="pk", inputs={"micrographs": mc.id})).json()
    assert p["ok"] and len(p["edges"]) == 2
    bad = c.post("/api/project/workflows/apply", headers=H, json=dict(name="pk", inputs={}))
    assert bad.status_code == 400
    t = c.get(f"/api/project/tree?job={pk.name}", headers=H).json()
    assert [x["name"] for x in t["jobs"]] == [pk.name, ex.name] and t["refusal"] == []
    r = c.post("/api/project/delete_tree", headers=H, json=dict(job=pk.name, confirm=2))
    assert r.status_code == 200 and len(r.json()["trash"]) == 2
    assert c.post("/api/project/workflows/delete", headers=H, json=dict(name="pk", scope="project")).json()["ok"]
    ctx = c.post("/api/project/context", headers=H, json=dict(type="Pick", inputs={"micrographs": mc.id})).json()
    assert ctx["settings"] == {} and "filament" in ctx
    assert c.get("/web/workflows.js").status_code == 200


# --------------------------------------------------------------------------------------------- paste settings (JS)
JS = os.path.join(os.path.dirname(__file__), os.pardir, "celeris", "web", "presetmerge.js")
NODE = shutil.which("node")


def _node(body, data):
    src = ("const M = require(process.argv[1]); const D = JSON.parse(require('fs').readFileSync(0, 'utf8'));\n"
           f"const out = (() => {{ {body} }})(); process.stdout.write(JSON.stringify(out));")
    r = subprocess.run([NODE, "-e", src, os.path.abspath(JS)], input=json.dumps(data), capture_output=True, text=True,
                       timeout=60, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


FIELDS = [dict(name="sym", kind="str", default="C1", choices=[["C1", "C1"], ["D2", "D2"]], free=True),
          dict(name="n_iter", kind="int", default=10), dict(name="max_res_a", kind="float", default=0.0),
          dict(name="ref_denmod", kind="bool", default=False),
          dict(name="mask", kind="str", default="auto", choices=[["auto", "a"], ["none", "n"]], free=True,
               job_types=["MaskCreate"]),
          dict(name="noise_model", kind="str", default="residual", choices=[["residual", "r"], ["white", "w"]]),
          dict(name="gpus", kind="str", default="auto"), dict(name="classes", kind="list", default=[])]


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_paste_same_type_takes_every_setting_but_inputs_and_jobs():
    clip = dict(type="Refine3D", job="012_refine3d", settings=dict(sym="D2", n_iter=6, max_res_a=4.5, ref_denmod=True,
                                                                     mask="17", noise_model="white", gpus="0,1",
                                                                     classes=[2], particles=4))
    r = _node("return M.pasteValues(D.clip, 'Refine3D', D.fields, ['classes']);", dict(clip=clip, fields=FIELDS))
    assert r["values"] == dict(sym="D2", n_iter=6, max_res_a=4.5, ref_denmod=True, noise_model="white")
    why = {x["name"]: x["why"] for x in r["skipped"]}
    assert set(why) == {"mask", "gpus", "classes"}             # a job's number, where it runs, an input's class


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_paste_another_type_takes_same_named_valid_settings():
    clip = dict(type="HeteroRefine", job="020", settings=dict(sym="C7", n_iter=3.5, max_res_a="6", ref_denmod="yes",
                                                                noise_model="pink", mask="none", other=1))
    r = _node("return M.pasteValues(D.clip, 'Refine3D', D.fields, []);", dict(clip=clip, fields=FIELDS))
    assert r["values"] == dict(sym="C7", max_res_a=6, mask="none")   # free choice; "6" a number; "none" a choice
    why = {x["name"]: x["why"] for x in r["skipped"]}
    assert set(why) == {"n_iter", "ref_denmod", "noise_model"} and "other" not in why


@pytest.mark.skipif(NODE is None, reason="needs node")
def test_paste_never_takes_class_numbers():
    """A class number counts in the copied job's inputs: pasted into a form with other inputs it would name another
    class, or one the input does not have (jobinputs.check_made refuses or drops it; the paste leaves it out)."""
    fields = FIELDS + [dict(name="template_classes", kind="list", default=[]),
                       dict(name="map_class", kind="int", default=0), dict(name="cls", kind="int", default=0)]
    clip = dict(type="Refine3D", job="012", settings=dict(n_iter=6, classes=[2], template_classes=[1, 3], map_class=2,
                                                            cls=1))
    r = _node("return M.pasteValues(D.clip, 'Refine3D', D.fields, []);", dict(clip=clip, fields=fields))
    assert r["values"] == dict(n_iter=6)
    assert {x["name"] for x in r["skipped"]} == {"classes", "template_classes", "map_class", "cls"}


def test_rounds_write_out_the_repeated_block():
    """Symmetry expansion and focused classification: classify -> select -> local repeats `rounds` times, each round's
    classification on the previous round's refinement, every refinement from the expansion's poses."""
    w = wf.builtin("Symmetry expansion and focused classification")
    assert w["repeat"]["keys"] == ["classify", "select", "local"] and w["repeat"]["rounds"] == 1
    one = wf.with_rounds(w, 1)
    assert [j["key"] for j in one["jobs"]] == ["expand", "local0", "classify", "select", "local"]
    w3 = wf.with_rounds(w, 3)
    keys = [j["key"] for j in w3["jobs"]]
    assert keys == ["expand", "local0", "classify", "select", "local", "classify_2", "select_2", "local_2",
                    "classify_3", "select_3", "local_3"]
    ins = {j["key"]: j["inputs"] for j in w3["jobs"]}
    assert ins["classify"]["particles"] == {"job": "local0"} and ins["classify_2"]["particles"] == {"job": "local"}
    assert ins["classify_3"]["particles"] == {"job": "local_2"} and ins["select_3"]["source"] == {"job": "classify_3"}
    assert ins["local_3"]["particles"] == {"job": "select_3"} and ins["local_3"]["poses"] == {"job": "expand"}
    assert ins["classify_2"]["mask"] == {"slot": "mask"}
    assert wf.with_rounds(w)["rounds_applied"] == 1
    with pytest.raises(ValueError, match="1 to 6"):
        wf.with_rounds(w, 7)
    with pytest.raises(ValueError, match="no repeated block"):
        wf.with_rounds(wf.builtin("2D classes to a sharpened map"), 2)
    assert wf._split_rounds({"rounds": 3, "*": {"sym": "C3"}}) == ({"*": {"sym": "C3"}}, 3)
    bad = dict(wf.BUILTIN[-1], repeat=dict(keys=["classify", "local"]))       # not consecutive
    assert wf.check(bad)["broken"]


@pytest.mark.parametrize("name", ["Picks to a refined map", "Tilt series to a refined map"])
def test_sta_routes_repeat_the_tilt_fits_against_the_last_map(name):
    """The subtomogram routes run their last block (tilt CTF, polish, re-extraction, refinement with local motion) once
    by default; rounds 2 - 4 are opt-in: the second round's tilt fits use the first round's final map, its extraction
    cuts at that map's poses and its refinement starts from it."""
    w = wf.builtin(name)
    assert w["repeat"]["keys"] == ["ctf2", "polish2", "extract1b", "final"] and w["repeat"]["rounds"] == 1
    assert w["repeat"]["max"] == 4
    one = [j["key"] for j in wf.with_rounds(w, 1)["jobs"]]
    assert one[-6:] == ["extract1", "refine1", "ctf2", "polish2", "extract1b", "final"]
    assert [j["key"] for j in wf.with_rounds(w)["jobs"]] == one
    two = wf.with_rounds(w, 2)
    assert [j["key"] for j in two["jobs"]] == one + ["ctf2_2", "polish2_2", "extract1b_2", "final_2"]
    ins = {j["key"]: j["inputs"] for j in two["jobs"]}
    assert ins["ctf2"]["stacks"] == {"job": "refine1"} and ins["ctf2_2"]["stacks"] == {"job": "final"}
    assert ins["polish2_2"] == dict(stacks={"job": "final"}, tilts={"job": "ctf2_2"})
    assert ins["extract1b_2"] == dict(picks={"job": "final"}, tilts={"job": "polish2_2"})
    assert ins["final_2"] == dict(stacks={"job": "extract1b_2"}, reference={"job": "final"})
    jobs = {j["key"]: j for j in two["jobs"]}
    assert jobs["polish2_2"]["values"] == dict(max_grid=2) and jobs["extract1b_2"]["values"] == dict(crop=224)
    assert jobs["final_2"]["preset"] == jobs["final"]["preset"] == "Bin 1 with local motion"


def test_settings_of_a_repeated_job_reach_every_round():
    """A setting given for a job of the repeated block (as the dashboard's workflow page sends the asked diameter, by
    the key it shows) reaches that job in every round; a round's own key only that round; a type that only the block's
    job has means every round of it; an unknown key is still an error."""
    two = wf.with_rounds(wf.builtin("Picks to a refined map"), 2)
    ov = wf._overrides(two, {"final": {"diameter_a": 230.0}, "polish2_2": {"max_grid": 3}})
    assert ov["final"] == ov["final_2"] == {"diameter_a": 230.0} and ov["refine1"] == {}
    assert ov["polish2_2"] == {"max_grid": 3} and ov["polish2"] == {}
    with pytest.raises(ValueError, match="names 4 jobs"):
        wf._overrides(two, {"TomoExtract": {"crop": 200}})
    with pytest.raises(ValueError, match="no job"):
        wf._overrides(two, {"final_3": {"diameter_a": 1.0}})
    three = wf.with_rounds(wf.builtin("Symmetry expansion and focused classification"), 3)
    ov = wf._overrides(three, {"Class3D": {"n_classes": 4}})
    assert all(ov[k] == {"n_classes": 4} for k in ("classify", "classify_2", "classify_3"))


def test_workflow_page_asks_the_rounds_and_counts_the_planned_jobs():
    """web/workflows.js: a workflow with a repeated block has a Rounds field sent as settings.rounds (plan and apply
    write the rounds out), and the queue button counts the planned jobs, not the block once."""
    src = open(os.path.join(os.path.dirname(__file__), os.pardir, "celeris", "web", "workflows.js"),
               encoding="utf-8").read()
    assert 'id="wf_rounds"' in src and "max=\"${w.repeat.max}\"" in src
    assert "settings.rounds = Math.round(+$('#wf_rounds').value)" in src
    assert "$('#wfgo').textContent = `Queue ${p.jobs.length} jobs`" in src
    assert "$('#wf_rounds').oninput = schedule" in src


# --------------------------------------------------------------------------------------------- movies to a map, two parts
def _movies(tmp_path, n=3):
    import tifffile
    d = tmp_path / "movies"
    d.mkdir(parents=True)
    for i in range(n):
        tifffile.imwrite(str(d / f"m{i}.tiff"), np.zeros((4, 16, 16), np.uint8), photometric="minisblack")
    return str(d / "*.tiff")


def _unattended_settings(movies):
    return {"import": {"movies": movies}, "motion": {"apix": 1.0, "dose_total": 30.0, "kv": 300.0, "cs_mm": 2.7},
            "pick": {"diameter_a": 150.0}, "*": {"sym": "D2"}}


def _finished(prj, j, **summary):
    prj.set_status(prj.job(getattr(j, "id", j)), "finished", dict(summary))
    return prj.job(getattr(j, "id", j))


def _live(prj):
    """The project's jobs not deleted: {name: status}."""
    return {r.name: r.status for r in prj.jobs().itertuples() if r.status != "deleted"}


def test_unattended_workflows_route():
    """Route B2 of the unattended-chain study (scripts/autochain_run.py) in two workflows with no job made later: the
    first ends at the Sieve (InitialModel on the Class2D itself, no Select anywhere; the first refinement on every
    classified particle from the InitialModel's map with no poses - kept as "none" by check, _special_ok), the second
    takes a finished Sieve as its one input (only a Sieve) and refines its particles at its poses, then sharpens. The
    symmetry, the diameter, the movies and the acquisition values are asked, never given."""
    w = wf.builtin(wf.UNATTENDED)
    by = {j["key"]: j for j in w["jobs"]}
    assert [j["type"] for j in w["jobs"]] == ["Import", "MotionCtf", "Pick", "Extract", "Class2D", "InitialModel",
                                             "Refine3D", "Sieve"]
    assert w["slots"] == []
    assert by["initial"]["inputs"] == {"class2d": {"job": "class2d"}}
    assert by["refine"]["inputs"] == {"particles": {"job": "extract"}, "poses": {"special": "none"},
                                      "reference": {"job": "initial"}}
    assert wf.get(wf.UNATTENDED)["jobs"][6]["inputs"]["poses"] == {"special": "none"}      # kept by check
    for k in ("initial", "refine"):
        assert "sym" in by[k]["ask"] and "sym" not in by[k]["values"]
    assert "diameter_a" in by["pick"]["ask"] and "movies" in by["import"]["ask"]
    assert all(not j["values"] and not j["preset"] for j in w["jobs"])        # every other setting: its default
    t = wf.get(wf.SIEVE_TAIL)
    assert not t["broken"]
    assert [(s["name"], s["types"], s["optional"]) for s in t["slots"]] == [("sieve", ["Sieve"], False)]
    assert [(j["key"], j["type"], j["inputs"]) for j in t["jobs"]] == [
        ("refine", "Refine3D", {"particles": {"slot": "sieve"}, "poses": {"slot": "sieve"}}),
        ("sharpen", "Sharpen", {"refine": {"job": "refine"}})]
    assert t["jobs"][0]["ask"] == ["sym"]
    # a copy keeps the slot's types (Copy and edit... of the built-in)
    c = wf.save(wf.raw(wf.SIEVE_TAIL), "my tail")
    assert c["slots"][0]["types"] == ["Sieve"] and wf.raw("my tail")["slots"][0]["types"] == ["Sieve"]


def test_unattended_two_parts_from_movies_to_a_sharpened_map(tmp_path):
    """Part 1 is made and queued at apply as any workflow (Import finished, the rest queued; the first refinement
    from the InitialModel's map, every classified particle, no poses, queued on both). Part 2 is refused while the
    Sieve has not finished, or on a job that is not a Sieve; once it has, the Sieve's page offers it (first, as the
    unattended workflow made the Sieve; the symmetry the refinement had filled in), and that row applied queues the
    refinement of the Sieve's particles at its poses and the Sharpen on it. An empty symmetry is C1 (the usual rule)."""
    from celeris import jobinputs as ji
    prj = Project(str(tmp_path / "p"))
    st = _unattended_settings(_movies(tmp_path))
    p = wf.plan(prj, wf.UNATTENDED, {}, st, label="u")
    assert p["ok"], p["errors"]
    r = wf.apply(prj, wf.UNATTENDED, {}, st, label="u")
    made = {j["key"]: prj.job(j["name"]) for j in r["jobs"]}
    assert list(made) == ["import", "motion", "pick", "extract", "class2d", "initial", "refine", "sieve"]
    assert made["import"].status == "finished" and {j.status for k, j in made.items() if k != "import"} == {"queued"}
    assert made["initial"].params["class2d"] == made["class2d"].id and made["initial"].params["sym"] == "D2"
    rf = made["refine"]
    assert rf.params["poses"] in (None, "", 0, "none") and int(rf.params["reference"]) == made["initial"].id
    assert int(rf.params["particles"]) == made["extract"].id       # every particle the Class2D classified
    assert not rf.params.get("search_new") and rf.params["sym"] == "D2"
    assert made["extract"].id in rf.inputs and made["initial"].id in rf.inputs     # queued on both
    sv = made["sieve"]
    assert sv.inputs[0] == rf.id and sv.params["workflow"] == wf.UNATTENDED
    # part 2: a Sieve not finished, or a job of another type, is refused before anything is made
    n0 = len(prj.jobs())
    p = wf.plan(prj, wf.SIEVE_TAIL, {"sieve": sv.id}, {"*": {"sym": "D2"}})
    assert not p["ok"] and any("has not finished" in e for e in p["errors"])
    with pytest.raises(ValueError, match="has not finished"):
        wf.apply(prj, wf.SIEVE_TAIL, {"sieve": sv.id}, {"*": {"sym": "D2"}})
    p = wf.plan(prj, wf.SIEVE_TAIL, {"sieve": rf.id}, {"*": {"sym": "D2"}})
    assert not p["ok"] and any("takes a Sieve job" in e for e in p["errors"])
    assert len(prj.jobs()) == n0
    assert all(x["type"] != "workflow" for x in ji.suggest_next(prj, sv.id))       # not before it has finished
    for k in ("motion", "pick", "extract", "class2d", "initial", "refine"):
        _finished(prj, made[k])
    sv = _finished(prj, sv, particles=1000, kept=800)
    row = ji.suggest_next(prj, sv.id)[0]
    assert row["type"] == "workflow" and row["workflow"] == wf.SIEVE_TAIL and row["inputs"] == {"sieve": sv.id}
    assert row["settings"] == {"refine": {"sym": "D2"}} and row["why"]
    out = wf.apply(prj, row["workflow"], row["inputs"], row["settings"], label="u")
    rs, sh = (prj.job(j["name"]) for j in out["jobs"])
    assert rs.type == "Refine3D" and sh.type == "Sharpen" and rs.status == sh.status == "queued"
    assert rs.params["sym"] == "D2" and rs.params["poses"] == sv.id and sv.id in rs.inputs
    assert sh.inputs == [rs.id] and rs.params["workflow"] == wf.SIEVE_TAIL and rs.label.startswith("u")
    # no symmetry given: the sieved refinement's, as in the job's form (jobinputs.input_symmetry); one given wins;
    # a Sieve made by hand: the workflow after the Refine3D proposal
    out = wf.apply(prj, wf.SIEVE_TAIL, {"sieve": sv.id}, {})
    assert prj.job(out["jobs"][0]["name"]).params["sym"] == "D2"
    out = wf.apply(prj, wf.SIEVE_TAIL, {"sieve": sv.id}, {"*": {"sym": "C1"}})
    assert prj.job(out["jobs"][0]["name"]).params["sym"] == "C1"
    hand = _finished(prj, jobs.new_job(prj, "Sieve", {"refine": rf.id}, {}), particles=1000, kept=800)
    kinds = [x["type"] for x in ji.suggest_next(prj, hand.id)]
    assert "workflow" in kinds and kinds[0] != "workflow"


def _finished_sieve(tmp_path):
    """Part 1 applied, every job of it marked finished: (project, the Sieve, the first refinement)."""
    prj = Project(str(tmp_path / "p"))
    r = wf.apply(prj, wf.UNATTENDED, {}, _unattended_settings(_movies(tmp_path)))
    made = {j["key"]: prj.job(j["name"]) for j in r["jobs"]}
    for k in ("motion", "pick", "extract", "class2d", "initial", "refine"):
        _finished(prj, made[k])
    return prj, _finished(prj, made["sieve"], particles=1000, kept=800), made["refine"]


def test_run_next_of_a_workflow_row_waits_and_refuses_what_it_cannot_take(tmp_path, monkeypatch):
    """JobResult.run_next on a workflow row (a finished Sieve of part 1): run control is not taken as settings - wait
    (the default) waits for the last job with the timeout and log given, wait=False returns it queued; inline=True and
    a setting no job of the workflow has are refused with nothing made; settings go to the jobs that have them."""
    import celeris as cel
    from celeris import api
    prj, sv, _ = _finished_sieve(tmp_path)
    p = cel.open(prj.root)
    r = p.job(sv.id)
    assert r.next()[0]["type"] == "workflow"
    before = _live(prj)
    with pytest.raises(ValueError, match="inline"):
        r.run_next(inline=True)
    with pytest.raises(TypeError, match="no_such_setting"):
        r.run_next(no_such_setting=1, wait=False)
    assert _live(prj) == before
    waited = []
    monkeypatch.setattr(api.JobResult, "wait", lambda self, timeout=None, log=True, **kw: waited.append(
        (self.type, timeout, log)) or self)
    sh = r.run_next(timeout=5.0, log=False, b_factor=-40.0)
    assert sh.type == "Sharpen" and waited == [("Sharpen", 5.0, False)]
    assert prj.job(sh.id).params["b_factor"] == -40.0
    rs = prj.job(prj.job(sh.id).inputs[0])
    assert rs.type == "Refine3D" and rs.params["sym"] == "D2"          # the row's own symmetry kept
    sh2 = r.run_next(wait=False, sym="C2")
    assert sh2.status == "queued" and len(waited) == 1
    assert prj.job(prj.job(sh2.id).inputs[0]).params["sym"] == "C2"     # given here: over the row's


def test_run_next_picks_a_workflow_row_by_word_or_name(tmp_path):
    """On a Sieve made by hand the workflow row is not first: run_next("workflow") or the workflow's name picks it;
    a job type still picks its row, and "workflow" where no workflow row is offered is a LookupError."""
    import celeris as cel
    prj, _, rf = _finished_sieve(tmp_path)
    p = cel.open(prj.root)
    hand = p.job(_finished(prj, jobs.new_job(prj, "Sieve", {"refine": rf.id}, {}), particles=1000, kept=800).id)
    nx = hand.next(limit=12)
    assert nx[0]["type"] != "workflow" and any(s["type"] == "workflow" for s in nx)
    for which in ("workflow", wf.SIEVE_TAIL):
        sh = hand.run_next(which, wait=False, sym="C2")
        assert sh.type == "Sharpen" and prj.job(prj.job(sh.id).inputs[0]).params["poses"] == hand.id
    with pytest.raises(LookupError):
        p.job(rf.id).run_next("workflow", wait=False)
    with pytest.raises(LookupError):
        hand.run_next("Import", wait=False)


def test_unfinished_sieve_refused_when_a_later_job_takes_its_particles(tmp_path):
    """A user's workflow whose Sieve slot feeds a map input first (Sharpen refine) and particles later (Refine3D):
    the plan refuses an unfinished Sieve as the built-in does (every consumer's kind is kept on the slot)."""
    prj = Project(str(tmp_path / "p"))
    r = wf.apply(prj, wf.UNATTENDED, {}, _unattended_settings(_movies(tmp_path)))
    sv = prj.job(r["jobs"][-1]["name"])
    assert sv.type == "Sieve" and sv.status == "queued"
    w = dict(name="map first", version=wf.FORMAT, slots=[dict(name="sieve", types=["Sieve"])],
             jobs=[dict(key="sharpen", type="Sharpen", inputs=dict(refine={"slot": "sieve"})),
                   dict(key="refine", type="Refine3D", ask=["sym"],
                        inputs=dict(particles={"slot": "sieve"}, poses={"slot": "sieve"}))])
    wf.save(w, "map first")
    s = wf.get("map first")["slots"][0]
    assert s["kind"] not in ("particles", "poses") and "particles" in s["kinds"]
    p = wf.plan(prj, "map first", {"sieve": sv.id}, {"*": {"sym": "D2"}})
    assert not p["ok"] and any("has not finished" in e for e in p["errors"]), p["errors"]


def test_sharpen_settings_refused_at_make_and_on_change(tmp_path):
    """Sharpen settings only its run used to refuse (an inverted Guinier range fit_from_a 8 / fit_to_a 12, an edge
    of 0 shells): refused when the workflow is applied - nothing queued - and on a change of a queued Sharpen's
    settings (scheduler._settings_checks), not after the jobs before it have run."""
    prj = Project(str(tmp_path / "p"))
    r = wf.apply(prj, wf.UNATTENDED, {}, _unattended_settings(_movies(tmp_path)))
    sv = _finished(prj, prj.job(r["jobs"][-1]["name"]), particles=1000, kept=800)
    before = _live(prj)
    bad = {"*": {"sym": "D2"}, "sharpen": {"fit_from_a": 8.0, "fit_to_a": 12.0}}
    with pytest.raises(ValueError, match="nothing was queued") as e:
        wf.apply(prj, wf.SIEVE_TAIL, {"sieve": sv.id}, bad)
    assert "fit_to_a" in str(e.value)
    assert _live(prj) == before
    out = wf.apply(prj, wf.SIEVE_TAIL, {"sieve": sv.id}, {"*": {"sym": "D2"}})
    sh = prj.job(out["jobs"][-1]["name"])
    assert sh.type == "Sharpen" and sh.status == "queued"
    for change in ({"fit_from_a": 8.0, "fit_to_a": 12.0}, {"edge_shells": 0}):
        with pytest.raises(ValueError):
            scheduler.change_settings(prj, sh, change)
    assert prj.job(sh.id).params["fit_to_a"] == 0.0 and prj.job(sh.id).params["edge_shells"] == 2
    scheduler.change_settings(prj, sh, {"fit_from_a": 12.0, "fit_to_a": 8.0})      # the right order: taken
    assert prj.job(sh.id).params["fit_to_a"] == 8.0


def test_an_unreadable_user_workflow_file_is_never_replaced(home):
    f = home / ".config" / "celeris" / "workflows.yaml"
    f.parent.mkdir(parents=True)
    broken = "workflows:\n- name: kept\n  jobs: [unclosed\n"
    f.write_text(broken)
    with pytest.raises(ValueError, match="cannot be read"):
        wf.delete("kept", "user")
    assert f.read_text() == broken
