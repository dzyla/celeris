# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p09_gridangle_y_and_shape); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p09_gridangle_y_and_shape.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
T = s.ntilts
P = np.array([[0., y, 0.] for y in np.linspace(-1600, 1600, 9)])
b = s.run("b", s.edit(), P)
x = s.edit(); x.set_grid("GridAngleZ", np.array([0., 100.])[None, :, None]); o = s.run("g", x, P)
print("y:", P[:, 1]); print("psi change (tilt 0):", o[:, 17, 4] - b[:, 17, 4])
print("pred /2400:", -(50 + P[:, 1] / 2400 * 100)); print("pred /1536:", -(50 + P[:, 1] / 1536 * 100))
x = s.edit(); x.set_grid("GridAngleZ", np.array([0., 100., 0.])[None, None, :]); 
P2 = np.array([[xx, 0., 0.] for xx in np.linspace(-2000, 2000, 11)]); b2 = s.run("b", s.edit(), P2); o = s.run("g", x, P2)
print("x:", P2[:, 0]); print("3-node x psi change:", o[:, 17, 4] - b2[:, 17, 4])
