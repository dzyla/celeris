# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p11_movement_1d_large_grids); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p11_movement_1d_large_grids.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
import forward_model as fm
np.set_printoptions(precision=5, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
T = s.ntilts
rng = np.random.default_rng(3)
P = np.array([[0., 0., 0.]])
for n, axis in ((7, 0), (7, 2), (12, 2), (6, 2)):
    shape = [1, 1, 1]; shape[axis] = n
    g = rng.normal(0, 40, n).reshape(shape)
    x = s.edit(); x.set_grid("GridMovementX", g)
    pts = P if axis == 0 else np.array([[xx, 0, 0] for xx in np.linspace(-1100, 1100, 12)])
    o = s.run("g", x, pts if axis == 2 else P)
    pr = fm.project(pts if axis == 2 else P, {"angles": s.base.tilts("Angles"), "movement_x": g}, (2048, 1536), (3000, 2400, 600))
    print("n", n, "axis", "depth" if axis == 0 else "x", "max res", np.nanmax(np.abs(o[..., :2] - pr)), " per-sample res (tilt 17):", (o[..., 0] - pr[..., 0])[:, 17][:12] if axis == 2 else (o[0, :, 0] - pr[0, :, 0])[:12])
