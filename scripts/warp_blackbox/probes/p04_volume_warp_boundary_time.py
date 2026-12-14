# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p04_volume_warp_boundary_time); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p04_volume_warp_boundary_time.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); T = s.ntilts
k0 = int(np.argmin(np.abs(ang)))
def lin(n, lo, hi, axis):
    a = np.zeros((n, 3)); a[:, axis] = np.linspace(lo, hi, n); return a
for axis, ext in ((0, 2200), (1, 1800), (2, 600)):
    shape = [1, 1, 1, 1]; shape[3 - axis] = 2
    x = s.edit(); x.set_grid("GridVolumeWarpX", np.array([0., 100.]).reshape(shape))
    L = lin(23, -ext, ext, axis); o = s.run("g", x, L); b = s.run("b", s.edit(), L)
    d = (o - b)[:, k0, 0]
    print("volwarpX ramp along axis", axis, "coords", L[:, axis]); print("  dX", d)
# duration
L = np.zeros((1, 3))
x = s.edit(); x.set_grid("GridVolumeWarpX", np.arange(T, dtype=float)[:, None, None, None]); o = s.run("g", x, L)
print("volwarpX duration=T value=k: dx/cos(tilt)", o[0, :, 0] / np.cos(np.radians(ang)))
x = s.edit(); x.set_grid("GridVolumeWarpX", np.array([0., 100.])[:, None, None, None]); o = s.run("g", x, L)
print("volwarpX duration=2: dx/cos", o[0, :, 0] / np.cos(np.radians(ang)))
x = s.edit(); x.set_grid("GridVolumeWarpX", np.array([0., 100., 0.])[:, None, None, None]); o = s.run("g", x, L)
print("volwarpX duration=3: dx/cos", o[0, :, 0] / np.cos(np.radians(ang)))
# movement grid position: axis angle 90 and offsets
P = np.array([[300., 100., 0.]])
for psi, ox, oy in ((90, 0, 0), (0, 400, 0), (90, 400, 300)):
    x = s.edit(); x.set_tilts("AxisAngle", [psi]*T); x.set_tilts("AxisOffsetX", [ox]*T); x.set_tilts("AxisOffsetY", [oy]*T)
    b = s.run("b", x, P)
    x.set_grid("GridMovementX", np.array([0., 100.])[None, None, :]); o = s.run("g", x, P)
    print(f"psi {psi} off {ox},{oy}: final x,y {b[0, k0, :2]}, -dx {-(o-b)[0, k0, 0]:.4f}; pred final pos {50 + b[0,k0,0]*100/2048:.4f}, pred before offset {50 + (b[0,k0,0]-ox)*100/2048:.4f}")
