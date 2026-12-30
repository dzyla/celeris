# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Settings presets (jobpresets.py, docs/presets.md): every built-in preset is valid for its job type's current
settings (a renamed setting fails here, not for a user), user / project presets are saved, renamed, deleted and read
back in a temporary HOME, a stale setting in a saved preset is reported and left out, and the Python API, MCP new_job
and the dashboard endpoints apply them. CPU only, a few seconds.

    pytest -q tests/test_presets.py
"""
import dataclasses
import json
import os

import pytest
import yaml

from celeris import jobpresets as jp, jobs, jobspec, moviejobs, pipeline as pl, uimeta
from celeris.project import Project

SPECS = {**moviejobs.movie_registry(), **jobs.registry()}


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """A temporary HOME: the user's presets file is tmp/.config/celeris/presets.yaml."""
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setenv("USERPROFILE", str(h))          # (~ on Windows)
    monkeypatch.setenv("USERPROFILE", str(h))           # Windows: expanduser reads USERPROFILE, not HOME
    monkeypatch.delenv("CELERIS_CONFIG_DIR", raising=False)
    monkeypatch.delenv("CELERIS_PRESETS", raising=False)
    return h


# --------------------------------------------------------------------------------------------- built-in presets
@pytest.mark.parametrize("p", jp.BUILTIN, ids=lambda p: f"{p['type']}:{p['name']}")
def test_builtin_preset_is_valid(p):
    assert p["type"] in SPECS, p["type"]
    spec = SPECS[p["type"]]
    cls = spec.settings
    names = {f.name for f in dataclasses.fields(cls)}
    assert p["name"].strip() and len(p["description"]) > 20
    assert int(p.get("version", 1)) == jobspec.version_of(cls), "settings version changed: review this preset"
    assert set(p["values"]) <= names, sorted(set(p["values"]) - names)
    assert set(p.get("ask", ())) <= names
    jobspec.coerce(cls, p["values"])                                    # converts as a job's settings would
    chk = jp.check(p, spec)
    assert chk["problems"] == [], chk["problems"]
    assert chk["values"] == {k: jp._plain(v) for k, v in jobspec.coerce(cls, p["values"]).items()}
    assert not [k for k, v in p["values"].items() if jp.excluded(spec, k, v)]
    fm = uimeta.TYPES[p["type"]]["fields"]
    for k, v in p["values"].items():                                    # a value among a setting's fixed choices
        e = fm[k]
        if "choices" in e and not e.get("free"):
            assert str(v) in [str(c[0]) for c in e["choices"]] or isinstance(v, bool), (k, v)
    for k, extra in p.get("special", {}).items():
        inp = next(i for i in spec.inputs if i.name == k)
        assert set(extra) <= set(inp.special)
    cls(**{**{f.name: 1.0 for f in dataclasses.fields(cls) if f.default is dataclasses.MISSING
              and f.default_factory is dataclasses.MISSING}, **jobspec.coerce(cls, p["values"])})


def test_builtin_presets_cover_the_main_jobs():
    have = {}
    for p in jp.BUILTIN:
        have.setdefault(p["type"], []).append(p["name"])
    for t, ns in have.items():
        assert len(ns) == len({n.lower() for n in ns}), f"{t}: a name twice"
    need = dict(Class2D=4, Refine3D=4, Class3D=3, HeteroRefine=2, InitialModel=1, Extract=3, Curate=1, MotionCtf=1,
                CtfRefine=1, Polish=1, Sharpen=1, LocalRefine=1, MaskCreate=1)
    for t, n in need.items():
        assert len(have.get(t, [])) >= n, (t, have.get(t))
    # a preset changes something: a value away from its default, or what it asks for / adds / resolves (the Default
    # card is "no preset"); a retired name is no longer built in, and resolves to a preset that is
    for p in jp.BUILTIN:
        cls = SPECS[p["type"]].settings
        d = {f.name: f.default for f in dataclasses.fields(cls)}
        c = jobspec.coerce(cls, p["values"])
        moved = [k for k in c if jp._plain(c[k]) != jp._plain(d[k])]
        assert moved or p.get("ask") or p.get("special") or p.get("saved_apix"), (p["type"], p["name"], "sets nothing")
        assert jp._key(p["name"]) != jp._key(jp.DEFAULT)
    for (t, n), (new, why) in jp.RETIRED.items():
        assert n not in have.get(t, []) and why, (t, n)
        assert jp.get(t, n)["name"] == (new or jp.DEFAULT)
    assert "High resolution" in have["Refine3D"] and "64 px for 2D cleanup" in have["Extract"]
    hi = jp.get("Refine3D", "high resolution")
    assert hi["values"]["marginalize"] == 4 and hi["values"]["ref_denmod"]
    # every type's form shows its built-in presets (uimeta.annotate)
    d = {x["type"]: x for x in uimeta.annotate([jobspec.describe(sp) for sp in SPECS.values()])}
    assert [x["name"] for x in d["Class3D"]["presets"]] == have["Class3D"]


# --------------------------------------------------------------------------------------------- user presets
def test_tomoclass3d_default_and_saved_start():
    job_type = "TomoClass3D"
    cls = SPECS[job_type].settings
    jp.save(job_type, "Covariance", dict(init="variability"))
    for preset, explicit, expected in [(jp.DEFAULT, {}, "random"), ("Covariance", {}, "variability"),
                                       ("Covariance", dict(init="random"), "random")]:
        _, settings, _ = jp.apply(None, job_type, preset, {}, explicit)
        assert cls(**settings).init == expected


def test_save_load_rename_delete_user_presets(home):
    p = jp.save("Refine3D", "My C8", dict(sym="C8", local_reg=True, n_iter="12"), "INX-6 like")
    path = home / ".config" / "celeris" / "presets.yaml"
    assert jp.user_path() == str(path) and path.exists()
    assert p["values"] == dict(sym="C8", local_reg=True, n_iter=12) and p["scope"] == "user"
    mine = [x for x in jp.load("Refine3D") if x["scope"] == "user"]
    assert [x["name"] for x in mine] == ["My C8"] and mine[0]["problems"] == []
    jp.save("Refine3D", "My C8", dict(sym="C4"), "replaced")                 # same name: replaced
    assert jp.get("Refine3D", "my c8")["values"] == dict(sym="C4")
    jp.set_last_used("Refine3D", "My C8")
    jp.save("Refine3D", "C4 runs", dict(sym="C4"), old_name="My C8")        # renamed (last used follows)
    assert [x["name"] for x in jp.load("Refine3D") if x["scope"] == "user"] == ["C4 runs"]
    assert jp.last_used("Refine3D") == "C4 runs"
    with pytest.raises(ValueError):                                          # a built-in's name
        jp.save("Refine3D", "High resolution", dict(local_reg=True))
    with pytest.raises(ValueError):                                          # a typo is an error when saving
        jp.save("Refine3D", "typo", dict(n_itr=3))
    with pytest.raises(ValueError):                                          # a job reference: never in a preset
        jp.save("Extract", "re-centred", dict(recenter=12))
    with pytest.raises(ValueError):
        jp.save("Refine3D", "with a mask job", dict(mask="14"))
    jp.save("Refine3D", "static mask", dict(mask="static"))                  # a mask mode is fine
    jp.delete("Refine3D", "C4 runs")
    assert jp.last_used("Refine3D") is None
    with pytest.raises(ValueError):
        jp.delete("Refine3D", "C4 runs")
    with pytest.raises(ValueError):
        jp.delete("Refine3D", "High resolution", scope="builtin")
    assert {x["name"] for x in jp.load("Refine3D") if x["scope"] == "user"} == {"static mask"}


def test_presets_file_from_the_environment(tmp_path, monkeypatch):
    f = tmp_path / "lab" / "presets.yaml"
    monkeypatch.setenv("CELERIS_PRESETS", str(f))
    jp.save("Class2D", "K150", dict(n_classes=150))
    assert f.exists() and jp.get("Class2D", "K150")["values"] == dict(n_classes=150)


def test_non_default_keeps_only_changed_settings():
    form = {f["name"]: ("" if f["default"] is None else f["default"]) for f in jobspec.schema(jobs.Refine3DSettings)}
    form = {k: (", ".join(map(str, v)) if isinstance(v, list) else str(v) if not isinstance(v, bool) else v)
            for k, v in form.items()}
    form.update(sym="D2", marginalize="4", reference_class="2", mask="7")
    vals, dropped = jp.non_default("Refine3D", form)
    assert vals == dict(sym="D2", marginalize=4)
    assert sorted(dropped) == ["mask", "reference_class"]


def test_structor_start_file_is_left_out_of_portable_presets(tmp_path):
    start = str(tmp_path / "start.cif")
    assert jp.non_default("Structor", {"start_file": start}) == ({}, ["start_file"])
    with pytest.raises(ValueError, match="start_file"):
        jp.save("Structor", "My model", {"start_file": start})
    old = jp.check(dict(type="Structor", name="My model", values={"start_file": start, "iters": 2}))
    assert old["values"] == {"iters": 2}


def test_stale_settings_in_a_saved_preset_are_reported_not_fatal(home):
    path = home / ".config" / "celeris" / "presets.yaml"
    path.parent.mkdir(parents=True)
    path.write_text(yaml.safe_dump(dict(presets=[
        dict(type="Class2D", name="old one", version=1,
             values=dict(n_classes=80, n_iterations=40, max_res_a="fine", select=3, seeds=2)),
        dict(type="NoSuchJob", name="gone", values=dict(x=1)),
        dict(type="Sharpen", name="v1", version=1, values=dict(mask="", b_factor=-50)),     # settings version 1
    ])), encoding="utf-8")
    p = jp.get("Class2D", "old one")
    assert p["values"] == dict(n_classes=80, seeds=2)
    text = " ".join(p["problems"])
    assert "n_iterations" in text and "max_res_a" in text and "select" in text
    assert any(x["type"] == "NoSuchJob" and x["problems"] for x in jp.load())
    s = jp.get("Sharpen", "v1")                                            # upgraded: "" meant the refinement's mask
    assert s["values"] == dict(mask="refine", b_factor=-50.0) and not s["problems"]
    ins, settings, used = jp.apply(None, "Class2D", "old one", {"particles": 5}, {"seeds": 1})
    assert settings == dict(n_classes=80, seeds=1) and ins == {"particles": 5} and used["problems"]
    jobspec.coerce(jobs.Class2DSettings, settings)


def test_project_presets_win_over_user_ones(tmp_path):
    prj = Project(str(tmp_path / "p"))
    jp.save("Class3D", "lab K6", dict(n_classes=6))
    jp.save("Class3D", "lab K6", dict(n_classes=8), scope="project", project=prj)
    with open(os.path.join(prj.root, "project.json"), encoding="utf-8") as f:
        assert json.load(f)["presets"][0]["values"] == dict(n_classes=8)
    assert jp.get("Class3D", "lab K6", prj)["values"] == dict(n_classes=8)
    assert jp.get("Class3D", "lab K6")["values"] == dict(n_classes=6)        # without the project: the user's
    assert [x["scope"] for x in jp.load("Class3D", prj)][-2:] == ["user", "project"]
    jp.delete("Class3D", "lab K6", scope="project", project=prj)
    assert jp.get("Class3D", "lab K6", prj)["scope"] == "user"


# --------------------------------------------------------------------------------------------- applying
def test_decoy_references_are_added_to_the_chosen_maps():
    ins, settings, used = jp.apply(None, "HeteroRefine", "Clean with decoys (junk removal)",
                                   {"particles": 3, "references": ["12"]}, {})
    assert ins["references"] == ["12", "decoy", "decoy"] and settings["global_search"] is True
    ins, _, _ = jp.apply(None, "HeteroRefine", "clean with decoys (junk removal)",
                         {"references": ["12", "decoy"]}, {})
    assert ins["references"] == ["12", "decoy", "decoy"]                   # not more decoys than the preset's


def test_a_preset_sets_only_what_it_names_and_never_over_given_settings():
    """The rule: choosing a preset changes only the settings it names. Inputs, symmetry, mask and every
    setting given explicitly (also one given at its default value) are the caller's."""
    ins = {"particles": 24, "poses": 25, "reference": 25}
    given = dict(sym="D2", mask="static", n_iter=14, marginalize=0, subpixel=True)
    ins2, s, used = jp.apply(None, "Refine3D", "High resolution", ins, given)
    hr = jp.get("Refine3D", "High resolution")["values"]
    assert ins2 == ins
    assert {k: s[k] for k in given} == given                                  # marginalize 0 (default) kept
    assert set(s) == set(given) | set(hr)                                     # nothing else filled in
    assert all(s[k] == v for k, v in hr.items() if k not in given)            # the preset's own (ref_denmod, ...)
    assert hr["marginalize"] != 0                                             # (the test means something)
    _, s, _ = jp.apply(None, "Refine3D", "Fast look", ins, dict(local_res=None))
    assert s["local_res"] is None                                             # None given: its default, not the preset's
    _, s, _ = jp.apply(None, "Refine3D", "Default", ins, given)
    assert s == given                                                         # a preset of nothing changes nothing


def test_an_extract_box_given_keeps_the_presets_box_out():
    prj = _Stub(150.0)
    _, s, _ = jp.apply(prj, "Extract", "64 px for 2D cleanup", {"picks": 2}, {"raw_box": 400})
    assert s["raw_box"] == 400 and "box_px" not in s                          # not the 64 px made for its own raw box
    _, s, _ = jp.apply(prj, "Extract", "Nyquist ~4–5 Å", {"picks": 2}, {"box_px": 128, "dtype": "float32"})
    assert s == {"box_px": 128, "dtype": "float32"}


class _Stub:
    """Just what pipeline.box_inputs reads: a Pick job's diameter, its MotionCtf job's pixel size and optics."""

    def __init__(self, diameter):
        from celeris.project import Job
        self.mc = Job.__new__(Job)
        self.pk = Job.__new__(Job)
        self.mc.__dict__.update(id=1, type="MotionCtf", params=dict(apix=0.885, bin=1.0, kv=200.0, cs_mm=1.4,
                                                                      amp_contrast=0.1))
        self.pk.__dict__.update(id=2, type="Pick", params=dict(micrographs=1, diameter_a=diameter))

    def job(self, ref):
        return self.mc if int(ref) == 1 else self.pk

    def ancestor(self, job, types):
        return self.mc


def test_extract_64px_is_a_box_around_the_particle():
    prj = _Stub(150.0)
    ins, settings, used = jp.apply(prj, "Extract", "64 px for 2D cleanup", {"picks": 2}, {})
    assert settings["box_px"] == 64 and settings["raw_box"] * 0.885 > 1.5 * 150 * 1.3 - 1
    s = pl.ExtractSettings(**jobspec.coerce(pl.ExtractSettings, settings))
    n = pl.box_numbers(s, **pl.box_inputs(prj, prj.pk))
    assert n["box"] == 64 and n["src_box"] == settings["raw_box"] and n["box_a_used"] >= 1.5 * 195 - 1
    assert n["out_apix"] > 0.885
    _, s2, u2 = jp.apply(prj, "Extract", "64 px for 2D cleanup", {"picks": 2}, {"particle_a": 300})
    assert s2["raw_box"] * 0.885 >= 450 and s2["particle_a"] == 300
    _, s3, u3 = jp.apply(_Stub(0.0), "Extract", "64 px for 2D cleanup", {"picks": 2}, {})
    assert "box_px" not in s3 and "particle size" in " ".join(u3["notes"])   # never 64 micrograph pixels


def test_extract_64px_from_an_aligned_input_is_the_box_of_its_picks():
    """Extract's Aligned particles input (a Class2D of particles extracted from Pick 2): the preset's 64 px box comes
    from the picks behind it, as the preview and the job do. box_inputs was given the Class2D (no micrographs param),
    failed, and box_px was dropped: the extraction was left unbinned."""
    from celeris.project import Job

    class Aligned(_Stub):
        def __init__(self, diameter):
            super().__init__(diameter)
            self.ex, self.c2 = Job.__new__(Job), Job.__new__(Job)
            self.ex.__dict__.update(id=3, type="Extract", params=dict(picks=2, micrographs=1))
            self.c2.__dict__.update(id=4, type="Class2D", params=dict(particles=3))

        def job(self, ref):
            return {3: self.ex, 4: self.c2}.get(int(ref)) or super().job(ref)

        def aligned_particles(self, ref):
            return self.ex

    _, plain, _ = jp.apply(_Stub(150.0), "Extract", "64 px for 2D cleanup", {"picks": 2}, {})
    _, st, used = jp.apply(Aligned(150.0), "Extract", "64 px for 2D cleanup", {"picks": 4}, {})
    assert st.get("box_px") == 64 and st.get("raw_box") == plain["raw_box"], (st, used)


def test_extract_pixel_size_presets_are_pixel_boxes():
    """A preset's pixel size (Nyquist ~4-5 A) and a version-1 preset in A become raw / saved boxes in pixels."""
    prj = _Stub(150.0)
    _, st, used = jp.apply(prj, "Extract", "Nyquist ~4–5 Å", {"picks": 2}, {})
    assert "particle_apix" not in st and "box_a" not in st
    n = pl.box_numbers(pl.ExtractSettings(**jobspec.coerce(pl.ExtractSettings, st)), **pl.box_inputs(prj, prj.pk))
    assert abs(n["out_apix"] - 2.25) < 0.1 and n["src_box"] == st["raw_box"]
    old = jp.check(dict(type="Extract", name="old", version=1, values=dict(box_a=300.0, particle_apix=2.0)))
    assert old["values"] == {} and old["saved_apix"] == 2.0 and old["raw_box_a"] == 300.0 and not old["problems"]
    _, s1, _ = jp.apply(prj, "Extract", old, {"picks": 2}, {})
    n1 = pl.box_numbers(pl.ExtractSettings(**jobspec.coerce(pl.ExtractSettings, s1)), **pl.box_inputs(prj, prj.pk))
    assert n1["box_a_used"] >= 300 and abs(n1["out_apix"] - 2.0) < 0.1


# --------------------------------------------------------------------------------------------- front ends
def _project_with_motion(tmp_path):
    prj = Project(str(tmp_path / "p"))
    mc = prj.new_job("MotionCtf", dict(apix=1.0, bin=1.0, dose_total=30.0, kv=300.0, cs_mm=2.7, amp_contrast=0.1))
    prj.set_status(mc, "waiting", dict(waiting="a test"))                 # never started by a queue
    return prj, mc


def test_python_api_presets(tmp_path):
    try:
        import celeris as cel
    except ImportError:
        import celeris as cel
    df = cel.presets("refine3d")
    assert "High resolution" in list(df["name"]) and set(df["scope"]) == {"builtin"}
    cel.save_preset("Curate", "strict", max_ctf_fit_a=4.5, description="best micrographs only")
    assert "strict" in list(cel.presets("Curate")["name"])
    store, mc = _project_with_motion(tmp_path)
    prj = cel.open(store.root)
    r = prj.curate(mc.id, preset="CTF better than 6 Å", wait=False, log=False)
    assert r.params["max_ctf_fit_a"] == 6.0 and r.params["mode"] == "auto" and r.status == "queued"
    r2 = prj.curate(mc.id, preset="strict", max_ctf_fit_a=5.0, wait=False, log=False)   # given settings win
    assert r2.params["max_ctf_fit_a"] == 5.0
    with pytest.raises(ValueError):
        prj.curate(mc.id, preset="no such preset", wait=False)
    p = r2.save_preset("from a job", scope="project")                      # a job's own non-default settings
    assert p["values"] == dict(max_ctf_fit_a=5.0) and p["scope"] == "project"
    assert "from a job" in list(prj.presets("Curate")["name"])
    prj.delete_preset("Curate", "from a job")
    cel.delete_preset("Curate", "strict")
    assert "Built-in presets" in type(prj).curate.__doc__


def test_python_api_given_gpus_and_settings_win_over_a_preset(tmp_path):
    import celeris as cel
    cel.save_preset("Pick", "everywhere", min_dist_frac=0.4, gpus="all", dark=False)
    store, mc = _project_with_motion(tmp_path)
    prj = cel.open(store.root)
    r = prj.pick(mc.id, preset="everywhere", gpus="1", dark=True, wait=False, log=False)
    assert r.params["gpus"] == "1" and r.params["dark"] is True and r.params["min_dist_frac"] == 0.4
    r = prj.run("Pick", {"micrographs": mc.id}, preset="everywhere", gpus=[0, 2], wait=False, log=False)
    assert r.params["gpus"] == "0,2" and r.params["dark"] is False          # run's gpus= argument, not the preset's
    r = prj.pick(mc.id, preset="everywhere", wait=False, log=False)
    assert r.params["gpus"] == "all" and r.params["dark"] is False


def test_mcp_new_job_with_a_preset(tmp_path, monkeypatch):
    pytest.importorskip("mcp")
    from celeris import mcp_server as ms
    store, mc = _project_with_motion(tmp_path)
    monkeypatch.setattr(ms, "_project", store)
    monkeypatch.setattr(ms, "_background_job", lambda job, fn, prj: job.name)    # the job is made, not run
    out = json.loads(ms.new_job("Curate", {"micrographs": mc.id}, {"max_defocus_a": 30000}, preset="CTF better than 6 Å"))
    assert out["params"]["max_ctf_fit_a"] == 6.0 and out["params"]["max_defocus_a"] == 30000.0
    assert out["preset_notes"] == []
    out = json.loads(ms.new_job("Curate", {"micrographs": mc.id}, {"mode": "review"}, preset="CTF better than 6 Å"))
    assert out["params"]["mode"] == "review" and out["params"]["max_ctf_fit_a"] == 6.0   # the given mode, not the preset's
    lst = json.loads(ms.job_presets("Curate"))
    assert {"CTF better than 6 Å", "CTF better than 6 Å, review"} <= {p["name"] for p in lst}
    json.loads(ms.save_preset("Curate", "mine", {"max_ctf_fit_a": 5}, "x"))
    assert jp.get("Curate", "mine")["values"] == dict(max_ctf_fit_a=5.0)


def test_dashboard_preset_endpoints(tmp_path):
    from fastapi.testclient import TestClient
    from celeris import webapp
    store, mc = _project_with_motion(tmp_path)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=store.root))
    H = {"x-celeris-project": store.root}
    d = c.get("/api/project/presets?type=Curate", headers=H).json()
    assert d["last"] is None and "CTF better than 6 Å" in [p["name"] for p in d["presets"]]
    v = c.post("/api/project/presets/values", headers=H, json=dict(type="Curate", name="CTF better than 6 Å")).json()
    assert v["values"] == dict(max_ctf_fit_a=6.0, mode="auto")
    # Empty optional numeric limits are blank in the form, not the literal text "None".
    form = {f["name"]: "" if f["default"] is None else str(f["default"])
            for f in jobspec.schema(SPECS["Curate"].settings)}
    form.update(max_ctf_fit_a="5", motion_outliers=True)
    r = c.post("/api/project/presets/save", headers=H, json=dict(type="Curate", name="tight", description="d",
                                                                    settings=form, scope="user"))
    assert r.status_code == 200, r.text
    assert r.json()["preset"]["values"] == dict(max_ctf_fit_a=5.0, motion_outliers=True)
    r = c.post("/api/project/new", headers=H, json=dict(type="Curate", inputs={"micrographs": mc.id},
                                                         settings=dict(max_ctf_fit_a="5"), preset="tight"))
    assert r.status_code == 200, r.text
    assert c.get("/api/project/presets?type=Curate", headers=H).json()["last"] == "tight"
    r = c.post("/api/project/presets/save", headers=H, json=dict(type="Curate", name="tighter", old_name="tight",
                                                                    values=dict(max_ctf_fit_a=5.0), scope="user"))
    assert r.status_code == 200 and jp.last_used("Curate") == "tighter"
    assert c.post("/api/project/presets/delete", headers=H, json=dict(type="Curate", name="tighter")).json()["ok"]
    assert c.post("/api/project/presets/delete", headers=H, json=dict(type="Curate", name="tighter")).status_code == 400
    assert c.post("/api/project/presets/values", headers=H, json=dict(type="Curate", name="nope")).status_code == 400
    assert c.get("/web/presets.js").status_code == 200
    # the form sends what it shows (the preset already applied in the browser, then the user's changes): the server
    # does not apply the preset again over it
    form.update(max_ctf_fit_a="7", mode="review", motion_outliers=False)
    r = c.post("/api/project/new", headers=H, json=dict(type="Curate", inputs={"micrographs": mc.id},
                                                         settings=form, preset="CTF better than 6 Å"))
    assert r.status_code == 200, r.text
    made = store.job(int(r.json()["job"][:3]))
    assert made.params["max_ctf_fit_a"] == 7.0 and made.params["mode"] == "review"
    assert made.params["motion_outliers"] is False
    assert c.get("/web/presetmerge.js").status_code == 200


def test_helical_preset_without_a_rise_is_refused():
    """The helical presets ask for the rise and twist; left at 0, Refine3D refuses to make the job (it would run an
    ordinary C1 refinement), and with them it gets as far as its inputs."""
    for name in ("Helical refinement from C1 poses", "Helical refinement from a lattice start"):
        p = jp.get("Refine3D", name)
        s = jobspec.coerce(jobs.Refine3DSettings, p["values"])
        with pytest.raises(ValueError, match="helical rise is 0"):
            jobs.refine3d_job(None, 1, 2, None, jobs.Refine3DSettings(**s))
        ok = jobs.Refine3DSettings(**{**s, "helical_rise_a": 1.4, "helical_twist_deg": 22.0})
        with pytest.raises(AttributeError):                 # past the check: project None has no jobs
            jobs.refine3d_job(None, 1, 2, None, ok)
    with pytest.raises(AttributeError):                     # an ordinary refinement is not affected
        jobs.refine3d_job(None, 1, 2, None, jobs.Refine3DSettings())


@pytest.mark.parametrize("refs", [12, "12", [12], ["12"], "12, 15:2", (12, "15:2")])
def test_special_values_join_one_or_several_references(refs):
    """A preset's special input values (HeteroRefine's decoys) go after the caller's references however those are given:
    one job number (the Python API's references=12 failed "'int' object is not iterable"), text, or a list."""
    ins, _s, _r = jp.apply(None, "HeteroRefine", "Clean with decoys (junk removal)", {"references": refs}, {})
    got = [str(x) for x in ins["references"]]
    assert got[-2:] == ["decoy", "decoy"] and got[0] == "12"
    assert len(got) == (4 if "15" in str(refs) else 3)


# --------------------------------------------------------------------------------------------- one pattern, every type
def test_default_and_retired_names_and_the_one_line_of_every_preset(monkeypatch):
    d = jp.get("Refine3D", "Default")
    assert d["name"] == jp.DEFAULT and d["values"] == {} and jp.get("Refine3D", "")["values"] == {}
    with pytest.raises(ValueError):
        jp.save("Curate", "default", {"max_ctf_fit_a": 5})                  # "Default" is the defaults, never saved
    monkeypatch.setitem(jp.RETIRED, ("Refine3D", "Old one"), ("High resolution", "merged"))
    monkeypatch.setitem(jp.RETIRED, ("Polish", "Gone"), ("", "the defaults"))
    p = jp.get("Refine3D", "old one")
    assert p["name"] == "High resolution" and "retired" in p["notes"][0]
    assert jp.resolve(p)["notes"] == p["notes"]
    assert jp.get("Polish", "Gone")["values"] == {}
    for p in jp.BUILTIN:                                                    # every card has one short line
        w = jp.when_of(p)
        assert w and len(w) <= 120, (p["type"], p["name"], w)
    df = __import__("celeris").presets("Refine3D")
    assert "when" in df.columns and "level" in df.columns


def test_a_remembered_retired_preset_resolves_to_its_replacement(tmp_path):
    """The last-used name is resolved through RETIRED before the form looks it up, so a remembered
    "Laptop / low-power (fast super-res)" keeps its bin 2 through its replacement; one retired to the defaults
    applies nothing."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    jp.set_last_used("MotionCtf", "Laptop / low-power (fast super-res)")
    assert jp.current("MotionCtf", jp.last_used("MotionCtf")) == "Super-resolution movies (bin 2)"
    assert jp.get("MotionCtf", "Super-resolution movies (bin 2)")["values"] == dict(bin=2.0)
    jp.set_last_used("Refine3D", "Standard")
    assert jp.current("Refine3D", "Standard") is None and jp.current("Refine3D", "nope") is None
    assert jp.current("Refine3D", "high resolution") == "High resolution"
    store, _ = _project_with_motion(tmp_path)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=store.root))
    H = {"x-celeris-project": store.root}
    d = c.get("/api/project/presets?type=MotionCtf", headers=H).json()
    assert d["last"] == "Super-resolution movies (bin 2)" and d["last_was"] == "Laptop / low-power (fast super-res)"
    assert d["last"] in [p["name"] for p in d["presets"]]
    d = c.get("/api/project/presets?type=Refine3D", headers=H).json()
    assert d["last"] is None and d["last_was"] == "Standard"


def test_a_preset_saved_as_default_before_stays_reachable(home):
    """A user's preset saved under the name "Default" (before "Default" meant the defaults) is listed
    as "Default (mine)", and preset="Default" still finds it; deleting it makes "Default" the defaults again."""
    p = jp.user_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(dict(presets=[dict(type="Pick", name="Default", description="ours", version=5,
                                          values=dict(min_dist_frac=0.4))], last_used=dict(Pick="Default")), f)
    names = [x["name"] for x in jp.load("Pick")]
    assert jp.MINE in names and "Default" not in names
    for n in ("Default", "default", jp.MINE):
        assert jp.get("Pick", n)["values"] == dict(min_dist_frac=0.4), n
    assert jp.current("Pick", jp.last_used("Pick")) == jp.MINE
    jp.save("Pick", "Closer", dict(min_dist_frac=0.4), scope="user", old_name=jp.MINE)     # rename
    assert jp.last_used("Pick") == "Closer" and jp.get("Pick", "Default")["values"] == {}
    jp.save("Pick", "x", dict(min_dist_frac=0.3), scope="user")
    with open(p, encoding="utf-8") as f:
        d = yaml.safe_load(f)
    d["presets"].append(dict(type="Pick", name="Default", version=5, values=dict(min_dist_frac=0.45)))
    with open(p, "w", encoding="utf-8") as f:
        yaml.safe_dump(d, f)
    jp.delete("Pick", jp.MINE)
    assert jp.get("Pick", "Default")["values"] == {} and "x" in [x["name"] for x in jp.load("Pick")]


def test_the_15_degree_template_matching_line_claims_only_the_equal_voxel_speed_up():
    """TS_027's 87 s default ran at 13.48 A, the 15 deg run at 20 A; only the HIV tutorial compares the
    two at equal voxels (87-94 s vs 228 s: 2.4x)."""
    p = jp.get("TomoPick", "Template matching (15°)")
    assert "5.8" not in p["when"] and "2.4x" in p["when"] and "HIV" in p["when"]


def test_fit_everything_is_retired_to_the_measured_terms():
    """The CtfRefine preset drops the per-particle astigmatism (refused on both
    measured sets); the B-factor fit is a default, not one of its values; the old name resolves to it."""
    p = jp.get("CtfRefine", "Fit everything")
    assert p["name"] == "Fit every measured term" and "retired" in p["notes"][0]
    assert p["values"]["astigmatism"] == "micrograph" and "bfactor" not in p["values"]
    assert p["values"]["ewald"] == "auto" and p["values"]["fit_spherical"]


def test_a_preset_card_chosen_by_scope_gives_that_scopes_values(tmp_path):
    """A user preset and a project preset of the same name are two cards on the form; choosing the user's card asked
    /api/project/presets/values by name alone and got the project's values (project > user), so the form showed the
    user's card as applied with the project preset's settings. The scope chosen is asked for."""
    from fastapi.testclient import TestClient
    from celeris import webapp
    prj = Project(str(tmp_path / "p"))
    jp.save("Class3D", "lab K", dict(n_classes=6))
    jp.save("Class3D", "lab K", dict(n_classes=8), scope="project", project=prj)
    assert jp.get("Class3D", "lab K", prj, scope="user")["values"] == dict(n_classes=6)
    assert jp.get("Class3D", "lab K", prj)["values"] == dict(n_classes=8)                # (no scope: as before)
    c = TestClient(webapp.create(str(tmp_path / "web"), project_dir=prj.root))
    H = {"x-celeris-project": prj.root}
    v = c.post("/api/project/presets/values", headers=H, json=dict(type="Class3D", name="lab K", scope="user")).json()
    assert v["values"] == dict(n_classes=6), v
    v = c.post("/api/project/presets/values", headers=H, json=dict(type="Class3D", name="lab K", scope="project"))
    assert v.json()["values"] == dict(n_classes=8)


def test_an_unreadable_user_file_is_never_replaced(home):
    """A presets.yaml that does not parse was read as empty, so the next change (the last-used preset of every job
    made from the form) replaced it and every stored preset was gone."""
    jp.save("Refine3D", "My C8", dict(sym="C8"))
    path = home / ".config" / "celeris" / "presets.yaml"
    broken = path.read_text() + "presets: [unclosed\n"
    path.write_text(broken)
    jp.set_last_used("Refine3D", "Standard")                                 # (quiet: the job is still made)
    assert path.read_text() == broken
    with pytest.raises(ValueError, match="cannot be read"):
        jp.save("Refine3D", "Another", dict(sym="C2"))
    with pytest.raises(ValueError, match="cannot be read"):
        jp.delete("Refine3D", "My C8")
    assert path.read_text() == broken
    assert not [f for f in os.listdir(path.parent) if ".tmp" in f]


def test_a_user_file_naming_a_key_twice_is_never_replaced(home):
    """A hand-edited presets.yaml with two `presets:` lists: PyYAML keeps the last, and the next change wrote only
    that list - the first list's presets were gone. A key given twice is refused like an unreadable file."""
    jp.save("Refine3D", "My C8", dict(sym="C8"))
    path = home / ".config" / "celeris" / "presets.yaml"
    twice = path.read_text() + "presets:\n- type: Refine3D\n  name: Mine D7\n  values:\n    sym: D7\n"
    path.write_text(twice)
    with pytest.raises(ValueError, match="cannot be read"):
        jp.save("Refine3D", "Another", dict(sym="C2"))
    jp.set_last_used("Refine3D", "Standard")                                 # (quiet: the job is still made)
    assert path.read_text() == twice


def test_changes_from_threads_are_all_kept_without_a_file_lock(home, monkeypatch):
    """Where no file lock is to be had (a file system without them) two threads read the same file and the second
    replace lost the first change: this process's threads now take turns on a lock of their own."""
    import threading
    import time
    from celeris import flocks

    def no_lock(*a, **k):
        raise OSError("no locks here")
    monkeypatch.setattr(flocks, "flock", no_lock)
    real = jp._load_user

    def slow(p):
        d = real(p)
        time.sleep(0.05)
        return d
    monkeypatch.setattr(jp, "_load_user", slow)
    ts = [threading.Thread(target=jp.save, args=("Refine3D", f"P{i}", dict(sym=f"C{i + 2}"))) for i in range(4)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sorted(x["name"] for x in jp.load("Refine3D") if x["scope"] == "user") == ["P0", "P1", "P2", "P3"]
