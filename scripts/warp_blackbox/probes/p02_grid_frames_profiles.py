# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p02_grid_frames_profiles); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p02_grid_frames_profiles.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=180)
s = Series(f"{WORK}/g0", "g0")
ang = np.array(s.base.tilts("Angles")); T = s.ntilts
P = np.array([[300., -200., 150.], [-400, 350, -100]])
base = s.run("b", s.edit(), P)
ti = [0, 20, 40]
x = s.edit(); x.set_tilts("AxisAngle", [30]*T); x.set_attr("LevelAngleX", 10); x.set_attr("LevelAngleY", 15)
b2 = s.run("b2", x, P)
x.set_grid("GridMovementX", np.full((1,1,1), 50.)); o = s.run("g", x, P)
print("movX50 with axis30/levels:", (o - b2)[:, ti, :2].reshape(2, -1))
x = s.edit(); x.set_tilts("AxisAngle", [30]*T); x.set_attr("LevelAngleX", 10); x.set_attr("LevelAngleY", 15)
x.set_grid("GridVolumeWarpX", np.full((1,1,1,1), 50.)); o = s.run("g", x, P)
print("volwarpX50 with axis30/levels:", (o - b2)[:, ti, :2].reshape(2, -1))
# spatial profile, 2 nodes along x
xs = np.linspace(-1600, 1600, 33)
L = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], 1)
for vals in ([0., 100.], [0., 100., 0.], [0, 0, 100, 0, 0]):
    x = s.edit(); x.set_grid("GridMovementX", np.array(vals)[None, None, :])
    o = s.run("g", x, L)
    print("GridMovementX nodes", vals, "tilt0 dx at x=", xs[::2])
    print(-(o[:, 20, 0] - xs)[::2])
for vals in ([0., 100.], [0., 100., 0.]):
    x = s.edit(); x.set_grid("GridVolumeWarpX", np.array(vals)[None, None, None, :])
    o = s.run("g", x, L)
    print("GridVolumeWarpX nodes", vals, "tilt0 dx at x=", xs[::2])
    print((o[:, 20, 0] - xs)[::2])
