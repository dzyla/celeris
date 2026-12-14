# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A FitModel job whose map has no resolution (an .mrc given by map_path, an imported map without one) and none in
its settings: the fit itself assumes 4 A, but the report must not grade the model on that guess. It was handed to the
report as the map's given resolution - resolution_source "given", an expected Q-score at 4 A, CCs with the model map
cut at 4 A - whatever the map was (modelval.report: no resolution, nothing graded).

    CELERIS_DEVICE=cpu pytest -q tests/test_fit_ungraded.py
"""
import numpy as np
import torch

from celeris import jobs
from celeris import modelval as mv
from celeris.maputil import write_mrc

from test_modelrefine import APIX, RES, SILENT, frag, synth

torch.set_num_threads(2)


def test_fit_without_a_resolution_is_not_graded(tmp_path):
    from celeris.project import Project
    p = Project(str(tmp_path / "prj"))
    m = frag("protein")
    m = mv.subset(m, ~np.isin(m.element.astype(str), ("H", "D")))
    v, o = synth(m)
    y = mv.subset(m, np.arange(len(m)))
    y.xyz = m.xyz - o
    mv.write_cif(p.abs("start.cif"), y)
    write_mrc(p.abs("map.mrc"), v, APIX)
    run = jobs.registry()["FitModel"].run
    j = jobs.new_job(p, "FitModel", {}, dict(model="start.cif", map_path="map.mrc", search="local", check_hand=False,
                                              q_scores=True))
    s = run(p, j, log=SILENT)
    assert s["fit_resolution_a"] == 4.0                       # the fit's own assumption, said as such
    assert s["resolution_source"] == "none" and s["resolution_a"] is None and "q_expected" not in s
    assert "not graded" in s["grading"] and any("not graded" in w for w in s["warnings"])
    j = jobs.new_job(p, "FitModel", {}, dict(model="start.cif", map_path="map.mrc", search="local", check_hand=False,
                                              resolution_a=RES))
    s = run(p, j, log=SILENT)                                 # a stated resolution: graded on it, as before
    assert s["resolution_source"] == "given" and s["resolution_a"] == RES and "grading" not in s
