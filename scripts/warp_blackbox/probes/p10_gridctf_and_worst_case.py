# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p10_gridctf_and_worst_case); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p10_gridctf_and_worst_case.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, json, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
import forward_model as fm
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
P = np.array([[300., -200., 150.], [-400, 350, -100]])
b = s.run("b", s.edit(), P)
x = s.edit(); x.set_grid("GridCTF", np.full((1, 1, 1), 1.5)); o = s.run("g", x, P)
print("GridCTF 1.5: defocusU - baseline defocusU at tilts 0,17,-1:", (o - b)[:, [0, 17, -1], 5], " baseline:", b[:, [0, 17, -1], 5])
raw = json.load(open(f"{WORK}/raw_eval.json"))
for r in raw["records"]:
    if r["case"] == "random_7x5x6" and r["series"] == "g1":
        xml = dict(r["base"]); xml.update(r["edits"])
        pts = np.array(r["points_a"])
        pos = fm.project(pts, xml, r["image_dims_a"], r["volume_dims_a"])
        xml0 = {k: v for k, v in xml.items() if not k.startswith("movement")}
        pos0 = fm.project(pts, xml0, r["image_dims_a"], r["volume_dims_a"])
        meas = np.array([[[np.nan if v is None else v for v in t] for t in p] for p in r["measured"]], float)
        res = np.abs(meas[..., :2] - pos); sh = np.abs(pos - pos0)
        k = np.unravel_index(np.nanargmax(res), res.shape)
        print("7x5x6: worst residual", res[k], "at |shift|", sh[k], "max |shift| overall", np.nanmax(sh), "max res for |shift|<200:", np.nanmax(np.where(sh < 200, res, 0)))
