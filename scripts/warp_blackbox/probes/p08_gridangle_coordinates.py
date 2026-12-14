# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p08_gridangle_coordinates); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p08_gridangle_coordinates.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); T = s.ntilts; dose = np.array(s.base.tilts("Dose"))
kt = 0  # tilt 51
P = np.array([[x, 0., z] for x in (-800., 0., 800.) for z in (-250., 250.)])
b = s.run("b", s.edit(), P)
x = s.edit(); x.set_grid("GridAngleZ", np.array([0., 100.])[None, None, :]); o = s.run("g", x, P)
dpsi = -(o[:, kt, 4] - b[:, kt, 4])   # psi change (sign per output convention)
print("GridAngleZ x-ramp: point X,Z; projected x; psi change at tilt 51")
for p in range(len(P)):
    print(P[p, [0, 2]], round(b[p, kt, 0], 2), round(o[p, kt, 4] - b[p, kt, 4], 4), " pred image-x:", round(50 + b[p, kt, 0] / 2048 * 100, 4), " pred vol-X:", round(50 + P[p, 0] / 3000 * 100, 4))
x = s.edit(); x.set_grid("GridAngleZ", np.array([0., 100.])[:, None, None]); o = s.run("g", x, P[:1])
print("depth ramp psi change per tilt:", (o[0, :, 4] - b[0, :, 4]))
print("  100k/(T-1):", 100 * np.arange(T) / (T - 1))
