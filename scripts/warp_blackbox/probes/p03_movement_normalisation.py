# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p03_movement_normalisation); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p03_movement_normalisation.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=180)
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); dose = np.array(s.base.tilts("Dose")); T = s.ntilts
print("angles", ang); print("dose", dose)
k0 = int(np.argmin(np.abs(ang)))
def lin(n, lo, hi, axis):
    a = np.zeros((n, 3)); a[:, axis] = np.linspace(lo, hi, n); return a
# movement grid x ramp [0,100] -> slope tells width used; y ramp
x = s.edit(); x.set_grid("GridMovementX", np.array([0., 100.])[None, None, :])
L = lin(9, -800, 800, 0); o = s.run("g", x, L)
print("movX ramp along x, tilt0: -dx", -(o[:, k0, 0] - L[:, 0]), " slope per A", np.polyfit(L[:, 0], -(o[:, k0, 0]-L[:, 0]), 1))
x = s.edit(); x.set_grid("GridMovementX", np.array([0., 100.])[None, :, None])
L = lin(9, -600, 600, 1); o = s.run("g", x, L)
print("movX ramp along y, tilt0: -dx", -(o[:, k0, 0]), " fit", np.polyfit(L[:, 1], -(o[:, k0, 0]), 1))
# at high tilt: do points with different Z (same X) see different grid values? (projected position vs 3D X)
x = s.edit(); x.set_grid("GridMovementX", np.array([0., 100.])[None, None, :])
L = np.array([[200., 0, z] for z in (-300, 0, 300)]); o = s.run("g", x, L); b = s.run("b", s.edit(), L)
kt = int(np.argmax(ang))
print("tilt", ang[kt], "proj x", b[:, kt, 0], "-dx", -(o - b)[:, kt, 0], "pred from proj x (W=2048):", 50 + b[:, kt, 0] * 100 / 2048)
# depth axis: 1x1xT, value = index
x = s.edit(); x.set_grid("GridMovementX", np.arange(T, dtype=float)[:, None, None])
L = np.zeros((1, 3)); o = s.run("g", x, L)
print("movX depth=T, value=k: -dx per tilt", -o[0, :, 0])
for D in (2, 3, 5):
    x = s.edit(); x.set_grid("GridMovementX", (np.arange(D, dtype=float) * 0 + np.eye(D)[-1] * 100)[:, None, None] if D==2 else np.eye(D)[D//2][:, None, None]*100)
    o = s.run("g", x, L)
    print(f"movX depth={D}: -dx per tilt", -o[0, :, 0])
