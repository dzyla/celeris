# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Checks of Refine3D / RefineChain / Reconstruct / Sharpen / MaskCreate / DensityModify: each
test fails on the code before its fix, for the reason in its docstring. CPU.

    CELERIS_DEVICE=cpu pytest -q tests/test_refine_maps_review.py
"""
import pytest

from celeris.importparticles import ImportParticlesSettings, import_job, run_import
from celeris.project import Project
from celeris.star import read_star, write_star
from test_wpe_interop import _relion_set

QUIET = dict(log=lambda *a, **k: None)


def _imported(tmp_path, name, edit=None):
    star, _ = _relion_set(str(tmp_path / (name + "_r")), poses=True, groups=1, phase=False)
    if edit is not None:
        b = read_star(star)
        edit(b)
        write_star(star, b)
    prj = Project(str(tmp_path / name))
    j = import_job(prj, ImportParticlesSettings(path=star, particle_a=50, sym="C1"))
    run_import(prj, j, **QUIET)
    j = prj.job(j.id)
    return prj, j, prj.job(j.params["particles"])


# a refinement's own sharpening failure / warnings stayed in summary["sharpened"], which Checks never read
SHARP_ONE = dict(sharpened=dict(error="MTF file mtf_k3.star not found"), warnings=["a refinement warning"])
SHARP_CLASSES = dict(sharpened={"1": dict(resolution_a=4.0, warnings=["12.0 % of the low-passed density lies outside "
                                                                      "the mask: it cuts the particle."]),
                                "2": dict(error="out of memory")})


def test_checks_show_a_refinements_own_sharpening_failure_and_warnings():
    from types import SimpleNamespace
    from celeris import jobdata as jd
    job = SimpleNamespace(type="Refine3D", params={})
    texts = [c["text"] for c in jd.checks(job, SHARP_ONE) if c["source"] == "warning"]
    # (not "no sharpened map": a figure or local resolution failing after sharpened.mrc was written lands here too)
    assert texts == ["a refinement warning", "sharpening did not finish (see the run log for what was written): "
                                             "MTF file mtf_k3.star not found"]
    texts = [c["text"] for c in jd.checks(SimpleNamespace(type="Class3D", params={}), SHARP_CLASSES)
             if c["source"] == "warning"]
    assert any(t.startswith("sharpened map of class 1: 12.0 %") for t in texts)
    assert "sharpening of class 2 did not finish (see the run log for what was written): out of memory" in texts


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="needs node")
def test_dashboard_checks_say_the_same_sharpening_words():
    import json, os, re, subprocess
    from celeris import jobdata as jd
    src = open(os.path.join(os.path.dirname(__file__), "..", "celeris", "web", "dash.js"), encoding="utf-8").read()
    fn = re.search(r"^function sharpenWarns\(s\) \{.*?^\}", src, re.S | re.M).group(0)
    assert "...sharpenWarns(s)" in src                              # (the job page's warnings take them)
    for summ in (SHARP_ONE, SHARP_CLASSES, {}, dict(sharpened={})):
        out = subprocess.run(["node", "-e", fn + f"\nconsole.log(JSON.stringify(sharpenWarns({json.dumps(summ)})))"],
                             capture_output=True, text=True, check=True, encoding="utf-8").stdout
        assert json.loads(out) == jd.sharpening_warnings(summ)


# the methods called every Refine3D "gold-standard" while its record said unknown (imported poses)
def test_methods_do_not_claim_gold_standard_beside_an_unknown_record(tmp_path):
    from celeris.report import project_report
    p = Project(str(tmp_path / "prj"))
    r1 = p.new_job("Refine3D", dict(sym="C1"), [], "r")
    rec = dict(status="unknown", summary="the half sets of imported poses cannot be checked here", reasons=[])
    p.set_status(r1, "finished", dict(particles=1000, resolution_solvent_mask_a=3.6, validation=rec))
    p.mark_final(r1)
    text = open(p.abs(project_report(p)["methods"]), encoding="utf-8").read()
    para = [ln for ln in text.splitlines() if "(Refine3D, job" in ln][0]
    assert "gold-standard" not in para.split("Result:")[0] and "refined in 3D in two half sets" in para


# a Refine3D from particles alone with sym T / O / I built its start map with the group imposed, then asked
# symalign for the group's frame (Cn / Dn only) and failed
@pytest.mark.parametrize("sym", ["I"])
def test_particle_only_start_in_a_polyhedral_group_reaches_the_refinement(tmp_path, monkeypatch, sym):
    import torch
    from celeris import abinitio as ab
    from celeris import jobs, symalign
    prj, ij, ex = _imported(tmp_path, "poly")
    b = 24
    g = torch.arange(b, dtype=torch.float32) - b // 2
    rad = torch.sqrt(g[:, None, None] ** 2 + g[None, :, None] ** 2 + g[None, None, :] ** 2)
    from celeris import jobs_refine3d as jr          # (the ab initio start stubbed: a blob, as made with the group)
    monkeypatch.setattr(jr, "_abinitio_start", lambda project, job, clf, s, log, warnings: (torch.exp(-(rad / 5) ** 2), 4.0))

    class Reached(Exception):
        pass

    def stop(*a, **k):
        raise Reached
    monkeypatch.setattr(ab, "refine_particles", stop)
    asked = []
    monkeypatch.setattr(symalign, "parse", lambda s: asked.append(s) or (_ for _ in ()).throw(ValueError("parse")))
    s = jobs.Refine3DSettings(sym=sym, n_iter=1, diameter_a=40.0, max_res_a=16.0, start_particles=8, sharpen=False,
                              local_res=False, scratch="off")
    r = jobs.refine3d_job(prj, ex, "none", None, s, label="poly")
    with pytest.raises(Reached):
        jobs.run_refine3d(prj, r, **QUIET)
    assert not asked                     # no frame searched for a group symalign cannot find
