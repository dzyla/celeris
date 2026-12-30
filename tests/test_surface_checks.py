# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The Python API's and the MCP server's answers on wrong or unusual arguments: a check that passes is a job that is
made, a refusal is data with its reason, and a generated job method takes what Project.run takes. A synthetic
project, CPU only, a few seconds.

    CELERIS_DEVICE=cpu pytest -q tests/test_surface_checks.py
"""
import inspect
import json
import os

import pytest

import celeris as cel
from celeris import api
from test_api_data import _refinement


@pytest.fixture()
def prj(tmp_path):
    p = cel.open(str(tmp_path / "prj"), create=True)
    return p, p.job(_refinement(p.store).id)


@pytest.fixture()
def mcp(prj, monkeypatch):
    m = pytest.importorskip("celeris.mcp_server")
    monkeypatch.setattr(m, "_project", prj[0].store)
    m._VALUES.clear()
    return m, prj[1]


def test_check_refuses_what_make_refuses_from_the_settings(prj):
    """A Sharpen with a negative resolution_a passed check and was refused by run (sharpen.check_sharpen runs in
    make, which check_job stops before): check gives the refusal, in the same words."""
    p, r = prj
    c = p.check("Sharpen", refine=r, resolution_a=-3)
    assert not c["ok"] and "cannot be negative" in c["error"], c
    with pytest.raises(ValueError) as e:
        p.run("Sharpen", refine=r, resolution_a=-3, wait=False)
    assert str(e.value) == c["error"]
    assert len(p.jobs()) == 1                                         # nothing made by either
    assert p.check("Sharpen", refine=r)["ok"]


def test_settings_refusal_of_a_new_job_passes_every_types_defaults(prj):
    from celeris import scheduler
    for t, spec in api._registry().items():
        try:
            s = spec.settings()
        except TypeError:                                             # a setting without a default (a pixel size)
            continue
        scheduler.make_settings_refusal(prj[0].store, t, s)


def test_check_says_a_missing_job_without_extra_quotes(prj):
    from celeris.jobs import check_job
    c = check_job(prj[0].store, "Sharpen", {"refine": "99"})
    assert c["error"] == "no job 99", c


def test_generated_methods_take_follow_where_the_queue_does(prj):
    """prj.template_match(follow=True) was a TypeError while prj.run("TemplateMatch", follow=True) ran, and the
    docstrings of DeepPick / FilamentNet / Denoise / MergePicks / RefitCtf did not name the option they take."""
    from celeris.scheduler import follow_types
    p, _ = prj
    for t, spec in api._registry().items():
        m = getattr(p, api.method_name(t))
        if getattr(m, "_job_type", None) != t:
            m = getattr(p, api.method_name(t) + "_job")
        beside = set(follow_types(t))
        want = any(beside & set(i.types or ()) for i in spec.inputs)
        assert ("follow" in inspect.signature(m).parameters) == want, t
        assert ("follow=False" in m.__doc__) == want, t
    assert "follow" in inspect.signature(p.template_match).parameters
    assert "follow" not in inspect.signature(p.refine3d).parameters


def test_mcp_job_data_names_a_figure_inside_the_project(mcp):
    m, r = mcp
    txt = m.job_data(str(r.id), "figure:fsc")
    assert r.project.root not in txt, "a reply names the project's place on the disk"
    assert not os.path.isabs(json.loads(txt)["value"]["png"])


def test_mcp_job_help_takes_the_api_names(mcp):
    m, _ = mcp
    for name in ("Refine3D", "refine3d", "motion_ctf", "import_movies"):
        d = json.loads(m.job_help(name))
        assert "error" not in d and d["when"], name
    assert json.loads(m.job_help("refine3d"))["type"] == "Refine3D"
    assert "error" in json.loads(m.job_help("nothing")) and "error" in json.loads(m.job_help(""))


def test_a_switch_value_is_not_a_number(prj):
    """n_iter true (JSON from an agent) was float(True) = 1: a refinement of one iteration, made without a word."""
    import numpy as np
    from celeris.jobspec import coerce
    spec = api._registry()["Refine3D"].settings
    for v in (True, False, np.bool_(True)):
        with pytest.raises(ValueError, match="n_iter.*not a number"):
            coerce(spec, {"n_iter": v})
        with pytest.raises(ValueError, match="max_res_a.*not a number"):
            coerce(spec, {"max_res_a": v})
    assert coerce(spec, {"n_iter": np.int64(4), "max_res_a": "3.5", "local_reg": True}) == \
        dict(n_iter=4, max_res_a=3.5, local_reg=True)


def test_gpus_the_queue_cannot_place_are_refused_when_the_job_is_made(prj):
    """gpus "banana" / "-1" / "1.5" made a queued job that failed when its turn came (gpu.named in the queue)."""
    from celeris.jobspec import coerce
    spec = api._registry()["Refine3D"].settings
    for bad in ("banana", "-1", "1.5", [0, "x"], ","):
        with pytest.raises(ValueError, match="gpus"):
            coerce(spec, {"gpus": bad})
    for ok in ("auto", "all", "any:2", "0", "0,2", "0;2", [0, 2], 1, "cpu", "none", ""):
        coerce(spec, {"gpus": ok})
    p, r = prj
    with pytest.raises(ValueError, match="gpus"):               # a type without the setting: the queue's parameter
        p.run("MaskCreate", map=r, gpus="banana", wait=False)
    assert len(p.jobs()) == 1


def test_check_takes_the_options_run_takes(prj):
    """check(..., gpus=, label=, wait=) answered "no input or setting 'gpus'" for a call run() accepts."""
    p, r = prj
    c = p.check("MaskCreate", map=r, gpus="0", label="x", wait=False, log=False)
    assert c["ok"], c
    assert not p.check("MaskCreate", map=r, gpus="banana")["ok"]
    assert not p.check("MaskCreate", map=r, nonsense=1)["ok"]


def test_mcp_job_types_fits_a_reply_and_gives_one_type_in_full(mcp):
    """job_types() was one reply of 790,000 characters (every setting of 93 types with the code comment of each as
    its help): the list is short, one type comes in full with the forms' help."""
    m, _ = mcp
    txt = m.job_types()
    rows = json.loads(txt)
    assert len(txt) < m.MCP_MAX_CHARS, len(txt)
    types = {r["type"] for r in rows}
    assert {"Import", "MotionCtf", "Class2D", "Refine3D", "Sharpen"} <= types and len(types) == len(api._registry())
    r3 = next(r for r in rows if r["type"] == "Refine3D")
    assert r3["settings"] > 20 and r3["use_when"] and {i["name"] for i in r3["inputs"]} >= {"particles", "poses"}
    for name in ("Refine3D", "refine3d"):
        one = json.loads(m.job_types(name))
        assert one["type"] == "Refine3D" and one["when"]["use_when"]
        sym = next(f for f in one["settings"] if f["name"] == "sym")
        assert sym["help"] and sym["default"] == "C1" and "code_help" not in sym
    for t in types:
        assert len(m.job_types(t)) < m.MCP_MAX_CHARS, t
    assert "error" in json.loads(m.job_types("nothing"))


def test_generated_docstrings_give_the_forms_help(prj):
    from celeris import uimeta
    p, _ = prj
    e = uimeta.TYPES["Sharpen"]["fields"]["mask"]
    assert e["help"] in p.sharpen.__doc__
    assert "    mask (str, default 'auto'): " in p.sharpen.__doc__


def test_select_and_export_say_what_is_wrong(prj):
    """select() on a job without classes was KeyError 'cls', export("x") was ValueError "x"."""
    p, r = prj
    with pytest.raises(cel.NotAvailable, match="no classes"):
        r.select([1])
    from celeris.export import export
    with pytest.raises(ValueError, match="relion or cryosparc"):
        export(p.store, r._job, "x")
    assert len(p.jobs()) == 1
