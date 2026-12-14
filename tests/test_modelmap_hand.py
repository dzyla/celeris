# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ModelMap of a model that a fit placed in the mirrored map, on the grid of the map it was fitted into: the model's
coordinates are in the mirrored frame (FitModel's hand_flipped; ModelValidate and RefineModel mirror the map for such
a model), so its map came out as the grid map's mirror image - a mask or comparison made from it lay on the wrong
side. It is mirrored back onto the grid map.

    CELERIS_DEVICE=cpu pytest -q tests/test_modelmap_hand.py
"""
import numpy as np
import torch

from celeris import jobs
from celeris import modelval as mv
from celeris.maputil import read_mrc, write_mrc
from celeris.voltools import flip_hand

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def test_model_map_of_a_mirrored_fit_lies_on_its_grid_map(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)                                        # the model's own (true) hand
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    wrong = np.ascontiguousarray(flip_hand(v))             # the refinement's map: the mirror image
    assert cc(v, wrong) < 0.5
    rj = p.new_job("Refine3D", dict(sym="C1"), [], "map")
    for nm in ("map.mrc", "map_nomask.mrc"):
        write_mrc(rj.out(nm), wrong, APIX)
    p.set_status(rj, "finished", dict(resolution_a=RES, box=v.shape[0], apix=APIX))
    fit = p.new_job("FitModel", dict(map=rj.id, model="start.cif"), [rj], "fit")       # a finished fit, as FitModel
    mv.write_cif(fit.out("fitted.cif"), y)                                              # leaves it: the model in the
    write_mrc(fit.out("map_fitted_into.mrc"), v, APIX)                                  # mirrored map, which it wrote
    p.set_status(fit, "finished", dict(hand_flipped=True, cc=0.9))
    fit = p.job(fit.id)
    assert mv.mirrored_fit(p, fit) is not None
    n = v.shape[0]
    run = jobs.registry()["ModelMap"].run
    j = jobs.new_job(p, "ModelMap", {"model_job": fit.id, "grid": rj.id}, dict(resolution_a=RES, filter="none"))
    s = run(p, j, log=SILENT)
    got = read_mrc(p.job(j.id).find("map.mrc"))[0]
    assert cc(got, wrong) > 0.9 and cc(got, v) < 0.5, (cc(got, wrong), cc(got, v))
    assert s["mirrored_to_grid"]["fit"] == fit.name and any("mirrored" in w for w in s["warnings"])
    # another box on the same frame (the centre voxel kept): still on the grid map
    j = jobs.new_job(p, "ModelMap", {"model_job": fit.id, "grid": rj.id}, dict(resolution_a=RES, filter="none", box=n + 8))
    run(p, j, log=SILENT)
    big = read_mrc(p.job(j.id).find("map.mrc"))[0]
    assert cc(big[4:4 + n, 4:4 + n, 4:4 + n], wrong) > 0.9
    # the model named as a file, or no grid: the model's own frame, nothing mirrored
    j = jobs.new_job(p, "ModelMap", {"model_job": fit.id}, dict(resolution_a=RES, filter="none"))
    s = run(p, j, log=SILENT)
    assert "mirrored_to_grid" not in s
    # a fit in the map as it is: unchanged
    fit2 = p.new_job("FitModel", dict(map=rj.id, model="start.cif"), [rj], "fit2")
    mv.write_cif(fit2.out("fitted.cif"), y)
    p.set_status(fit2, "finished", dict(hand_flipped=False, cc=0.9))
    j = jobs.new_job(p, "ModelMap", {"model_job": fit2.id, "grid": rj.id}, dict(resolution_a=RES, filter="none"))
    s = run(p, j, log=SILENT)
    assert "mirrored_to_grid" not in s and cc(read_mrc(p.job(j.id).find("map.mrc"))[0], v) > 0.9
