# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p01_level_order); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p01_level_order.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, itertools, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=160)
s = Series(f"{WORK}/g0", "g0")
ang = np.array(s.base.tilts("Angles"))
rng = np.random.default_rng(0)
P = rng.uniform(-500, 500, (20, 3)); P[:, 2] *= 0.4
def Rx(a):
    a = np.radians(a); c, s_ = np.cos(a), np.sin(a); return np.array([[1,0,0],[0,c,-s_],[0,s_,c]])
def Ry(a):   # sense of the tilt: x' = X c - Z s, z' = X s + Z c
    a = np.radians(a); c, s_ = np.cos(a), np.sin(a); return np.array([[c,0,-s_],[0,1,0],[s_,0,c]])
def Rz(a):
    a = np.radians(a); c, s_ = np.cos(a), np.sin(a); return np.array([[c,-s_,0],[s_,c,0],[0,0,1]])
def predict(order, th, psi, lx, ly):
    out = np.zeros((len(P), len(th), 2))
    for i, t in enumerate(th):
        mats = {"T": Ry(t), "X": Rx(lx), "Y": Ry(ly), "Z": Rz(psi)}
        M = np.eye(3)
        for k in order:            # leftmost applied last
            M = M @ mats[k]
        out[:, i] = (P @ M.T)[:, :2]
    return out
for (lx, ly, psi) in [(10, 15, 0), (10, 15, 30), (-7, 12, -40), (10, 0, 30), (0, 15, 30)]:
    x = s.edit(); x.set_attr("LevelAngleX", lx); x.set_attr("LevelAngleY", ly); x.set_tilts("AxisAngle", [psi]*s.ntilts)
    o = s.run("lev", x, P)[..., :2]
    errs = {"".join(p): np.abs(predict(p, ang, psi, lx, ly) - o).max() for p in itertools.permutations("ZTXY")}
    best = sorted(errs.items(), key=lambda kv: kv[1])[:4]
    print(lx, ly, psi, best)
