# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelValidate takes FSC_work / FSC_free from a RefineModel input's use_half only on the half maps that refinement
used. Before, any map job's half maps were graded: a model refined against half map 1 of one refinement and validated
on another refinement's half maps (another split of the particles) read work - free ~ 0, "tested" - no overfitting
shown by a test that was never made.

    CELERIS_DEVICE=cpu pytest -q tests/test_model_work_half.py
"""
import numpy as np
import torch

from celeris import jobs
from celeris import modelval as mv
from celeris.maputil import write_mrc

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def _halves_job(p, v, seed, label):
    g = np.random.default_rng(seed)
    hj = p.new_job("Refine3D", dict(sym="C1"), [], label)
    h1 = (v + 0.3 * v.std() * g.normal(size=v.shape)).astype(np.float32)
    h2 = (v + 0.3 * v.std() * g.normal(size=v.shape)).astype(np.float32)
    for nm, a in (("map.mrc", v), ("map_nomask.mrc", v), ("half1_unfil.mrc", h1), ("half2_unfil.mrc", h2)):
        write_mrc(hj.out(nm), a, APIX)
    p.set_status(hj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    return hj


def test_work_half_only_on_the_refinements_own_half_maps(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(p.abs("start.cif"), y)
    a, b = _halves_job(p, v, 5, "a"), _halves_job(p, v, 6, "b")       # two refinements: other half maps
    sh = p.new_job("Sharpen", dict(refine=a.id), [a], "sharp")          # a Sharpen of a: a's half maps
    write_mrc(sh.out("map.mrc"), v, APIX)
    p.set_status(sh, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    j = jobs.new_job(p, "RefineModel", {"map": a.id}, dict(model="start.cif", rotamers=False, adp=False, use_half=1,
                                                           validate=False))
    jobs.registry()["RefineModel"].run(p, j, log=SILENT)
    j = p.job(j.id)
    full = jobs.new_job(p, "RefineModel", {"map": a.id}, dict(model="start.cif", rotamers=False, adp=False,
                                                              validate=False))
    assert mv.inherited_work_half(p, j, a.id) == (1, None)
    assert mv.inherited_work_half(p, j, sh.id) == (1, None)
    half, note = mv.inherited_work_half(p, j, b.id)
    assert half == 0 and "not tested" in note and "half map 1" in note
    assert mv.inherited_work_half(p, p.job(full.id), a.id) == (0, None) and mv.inherited_work_half(p, None, a.id) == (0, None)
    # the jobs: graded on a's half maps, said "not tested" on b's - and graded there when the user states the half
    out = {}
    for name, mj, kw in (("own", a, {}), ("other", b, {}), ("stated", b, dict(work_half=1))):
        vj = jobs.new_job(p, "ModelValidate", {"map": mj.id, "model_job": j.id}, dict(q_scores=False, geometry=False, **kw))
        out[name] = jobs.registry()["ModelValidate"].run(p, vj, log=SILENT)
    assert out["own"]["work_free_test"] == "tested" and out["own"]["work_half"] == 1
    assert out["other"]["work_free_test"] == "not tested" and "work_minus_free_mean" not in out["other"]
    assert any("other files" in w for w in out["other"]["warnings"])
    assert out["stated"]["work_free_test"] == "tested"
