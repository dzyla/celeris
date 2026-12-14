# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every registered job type (jobs.registry()) is checked the same way, so a new type is tested by being registered:
its settings build from defaults and from form values, every field has help for the forms, stored parameters
survive unknown and missing keys and older settings versions, inputs are type-checked, the key numbers never fail,
and the dashboard / generic endpoints serve it. No GPU work: jobs are made, not run."""
import dataclasses
import inspect
import json

import pytest

from celeris import jobs, jobspec
from celeris.project import Job, Project

REG = jobs.registry()


@pytest.mark.parametrize("t", sorted(REG))
def test_spec(t):
    sp = REG[t]
    s = sp.settings()
    d = jobspec.describe(sp)
    names = [f["name"] for f in d["settings"]]
    assert names == [f.name for f in dataclasses.fields(sp.settings)]
    assert all(f["help"] for f in d["settings"]), [f["name"] for f in d["settings"] if not f["help"]]
    # form values (strings, as a page sends them) give back the defaults
    form = {f["name"]: (f["default"] if f["kind"] == "bool" else
                        ", ".join(map(str, f["default"])) if f["kind"] == "list" else
                        "" if f["default"] is None else str(f["default"]))           # an empty field: None
            for f in d["settings"]}
    assert sp.settings(**jobspec.coerce(sp.settings, form)) == s
    with pytest.raises(ValueError):
        jobspec.coerce(sp.settings, {"no_such_setting": 1})
    # stored parameters: version recorded, unknown keys ignored, missing ones defaulted
    p = jobspec.params_of(s)
    assert p["settings_version"] == jobspec.version_of(sp.settings)
    job = Job(1, t, "001_x", "x", dict(json.loads(json.dumps(p)), retired_setting=3), [], "finished", "/tmp")
    assert jobspec.settings_of(job, sp.settings) == s
    cur = {"settings_version": jobspec.version_of(sp.settings)}         # no version stored = version 1 (migrated)
    assert jobspec.settings_of(Job(1, t, "001_x", "x", cur, [], "finished", "/tmp"), sp.settings) == s
    # inputs are make()'s positional parameters after the project, in order (those kept as settings are fields)
    mi = jobspec.make_inputs(sp)
    params = list(inspect.signature(sp.make).parameters)[1:]
    assert len(params) >= len(mi) + 1 and params[len(mi)] in ("s", "settings"), (params, [i.name for i in mi])
    fields = {f.name for f in dataclasses.fields(sp.settings)}
    assert all(i.name in fields for i in sp.inputs if i.setting)
    assert all(i["kind"] in jobspec.INPUT_KINDS for i in d["inputs"])
    # key numbers: never an exception, also on an empty or odd summary
    for summ in ({}, {"resolution_a": 3.1, "particles": 1000, "classes": [{"resolution_a": 4.0}]},
                 {"classes": 50, "particles": "?"}):
        assert isinstance(jobspec.key_of(t, summ, REG), str)
    # the run function is @logged: a run log for the dashboard's log tail, and the job's scratch setting applied
    # (CtfRefine ran without either). TomoImport is finished when made: its run only re-reads the source.
    if t not in ("TomoImport",):
        assert hasattr(sp.run, "__wrapped__"), f"{t}: {sp.run.__module__}.{sp.run.__name__} is not @logged"


@dataclasses.dataclass
class _WithDocstring:
    policy: int = 2                 # the policy's help
                                    # (continued)
    other: float = 0.0              # another field

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Version 1 had no
        policy: a docstring line that starts like a field declaration."""
        return params


def test_help_is_read_from_field_lines_only():
    """A line of a method's docstring that starts with a field's name and a colon is not that field's declaration:
    Refine3DSettings.migrate's "anneal_policy: without annealing ..." gave anneal_policy an empty help."""
    jobspec._HELP.pop(_WithDocstring, None)
    hp = jobspec._help(_WithDocstring)
    assert hp == {"policy": "the policy's help (continued)", "other": "another field"}



@dataclasses.dataclass
class _Base:
    policy: int = 2                 # the base's help


@dataclasses.dataclass
class _DocMentionsInherited(_Base):
    """A subclass whose docstring has a line at the body's indentation that starts like a declaration:
    policy: inherited from _Base, not declared here."""
    extra: int = 1                  # the subclass's own field


@dataclasses.dataclass
class _ShallowDocLine:
    """A docstring with a line indented less than the class body but not at column 0:
  policy: this line is two spaces in."""
    policy: int = 2                 # the policy's help
    other: float = 0.0              # another field


def test_help_ignores_class_docstring_lines():
    """Field lines are the class body's annotated assignments (ast), not lines that look like them: a docstring
    line "policy: ..." at the body's indentation took over an inherited field's help, and a docstring line indented
    between column 0 and the body was taken as the body's indentation, so no real field had help."""
    for c in (_DocMentionsInherited, _ShallowDocLine):
        jobspec._HELP.pop(c, None)
    assert jobspec._help(_DocMentionsInherited) == {"policy": "the base's help", "extra": "the subclass's own field"}
    assert jobspec._help(_ShallowDocLine) == {"policy": "the policy's help", "other": "another field"}


def test_help_of_a_class_defined_in_a_function():
    """Guards the ast path for indented classes (no bug of the old reader: it passed before as well): a class defined
    inside a function is parsed as the body of an "if", also with a docstring line at column 0, which would make
    dedenting impossible."""
    @dataclasses.dataclass
    class Local:
        """Docstring with a line at column 0:
policy: not a field."""
        policy: int = 2             # local help
                                    # (continued)
    assert jobspec._help(Local) == {"policy": "local help (continued)"}


def test_help_when_the_source_does_not_parse(tmp_path, monkeypatch, caplog):
    """str.splitlines() also splits at a form feed (and other separators) inside a string literal, so the joined lines
    do not parse; the ast reader then found no field lines and the class lost all its help. It falls back to the
    indentation rule (the body's indentation from field-like lines) and says so once."""
    import importlib
    import logging
    import sys
    mod = "_help_formfeed_mod"
    (tmp_path / f"{mod}.py").write_text(
        "import dataclasses\n\n\n@dataclasses.dataclass\nclass WithFormFeed:\n"
        "    policy: int = 2                 # the policy's help\n"
        "                                    # (continued)\n"
        "    other: float = 0.0              # another field\n"
        "    sep: str = 'a\x0cb'\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    cls = importlib.import_module(mod).WithFormFeed
    try:
        assert cls().sep == "a\x0cb"
        assert jobspec._field_lines(inspect.getsource(cls).splitlines()) is None
        with caplog.at_level(logging.WARNING, logger="celeris.jobspec"):
            for _ in range(2):
                jobspec._HELP.pop(cls, None)
                hp = jobspec._help(cls)
                assert hp["policy"] == "the policy's help (continued)" and hp["other"] == "another field"
        said = [r for r in caplog.records if "WithFormFeed" in r.getMessage()]
        assert len(said) == 1, [r.getMessage() for r in caplog.records]
    finally:
        jobspec._HELP.pop(cls, None)
        sys.modules.pop(mod, None)

def test_sharpen_settings_migration():
    from celeris.sharpen import SharpenSettings
    old = Job(1, "Sharpen", "001_s", "s", {"mask": "", "b_factor": -50}, [], "finished", "/tmp")   # version 1
    assert jobspec.settings_of(old, SharpenSettings).mask == "refine"
    new = Job(1, "Sharpen", "001_s", "s", jobspec.params_of(SharpenSettings()), [], "finished", "/tmp")
    assert jobspec.settings_of(new, SharpenSettings).mask == "auto"


def _project(tmp_path):
    prj = Project(str(tmp_path / "prj"))
    ex = prj.new_job("Extract", {}, [], "fake")
    prj.set_status(ex, "finished", dict(particles=10, box=64))
    c2 = prj.new_job("Class2D", jobspec.params_of(jobs.Class2DSettings()) | {"particles": ex.id}, [ex], "fake")
    prj.set_status(c2, "finished", dict(particles=10, classes=50))
    return prj, ex, c2


def test_new_job_checks(tmp_path):
    prj, ex, c2 = _project(tmp_path)
    j = jobs.new_job(prj, "Class2D", {"particles": ex.id}, {"n_classes": "20", "seeds": 2})
    assert j.params["n_classes"] == 20 and j.params["seeds"] == 2 and j.params["settings_version"] == 1
    with pytest.raises(ValueError, match="holds 2D classes: choose a Select"):
        jobs.new_job(prj, "Class2D", {"particles": c2.id})              # a Class2D is no particle input
    with pytest.raises(ValueError, match="required"):
        jobs.new_job(prj, "Class2D", {})
    with pytest.raises(ValueError, match="unknown settings"):
        jobs.new_job(prj, "Class2D", {"particles": ex.id}, {"n_clases": 20})
    with pytest.raises(ValueError, match="unknown job type"):
        jobs.new_job(prj, "Refine2D", {})
    prj.write_index()
    assert "50" in open(tmp_path / "prj" / "JOBS.md", encoding="utf-8").read()


def test_project_api(tmp_path):
    from fastapi.testclient import TestClient
    from celeris.webapp import create
    prj, ex, c2 = _project(tmp_path)
    c = TestClient(create(str(tmp_path / "web"), project_dir=prj.root))
    t = {x["type"]: x for x in c.get("/api/project/jobtypes").json()}
    assert set(t) == set(REG) | {"Import", "MotionCtf", "Pick", "ManualPick", "Extract", "RefitCtf"}
    assert t["Refine3D"]["inputs"][2]["optional"]
    lst = c.get("/api/project").json()["jobs"]
    assert [x["key"] for x in lst] == ["10 ptcls · 64 px", "10 ptcls · K50"]
    r = c.post("/api/project/new", json={"type": "Class2D", "inputs": {"particles": c2.id}})
    assert r.status_code == 400 and "holds 2D classes" in r.json()["detail"]
    r = c.post("/api/project/new", json={"type": "InitialModel", "inputs": {"class2d": ex.id}})     # no 2D classes: particles
    assert r.status_code == 200
    assert [j for j in prj.jobs().itertuples() if j.type == "InitialModel"]
    r = c.post("/api/project/new", json={"type": "Nope", "inputs": {}})
    assert r.status_code == 400
    assert c.get("/api/project/log", params={"job": ex.id}).json()["text"] == ""


def test_key_numbers_of_a_queued_job_are_empty():
    """A queued job has no summary yet: its key numbers are empty, not a template ("of  mics", " ptcls ·  px")."""
    from celeris.jobspec import key_of
    for t in ("Curate", "Extract", "Pick", "MotionCtf", "Class2D", "Refine3D"):
        assert key_of(t, {}) == "", t
    assert key_of("Curate", {"accepted": 5, "micrographs": 7}) == "5 of 7 mics pass"


def test_refinement_key_is_the_pages_resolution():
    """The job list shows a refinement's corrected solvent-masked resolution (its page's headline), not the
    refinement's own resolution_a, which is never finer than 2.2 pixels (4.42 vs 4.01 A at 2.0 A/px)."""
    from celeris.jobspec import key_of
    assert key_of("Refine3D", {"resolution_a": 4.42, "resolution_solvent_mask_a": 4.01, "sym": "C3"}) == "4.01 Å C3"
    assert key_of("Refine3D", {"resolution_a": 6.5, "sym": "C1"}) == "6.50 Å C1"
