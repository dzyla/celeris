# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p07_gridangle_orders); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p07_gridangle_orders.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, itertools, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
from forward_model import rot_x, rot_y, rot_z
np.set_printoptions(precision=4, suppress=True, linewidth=200)
def euler(rot, tilt, psi):
    a, b, g = np.radians([rot, tilt, psi]); ca, sa, cb, sb, cg, sg = np.cos(a), np.sin(a), np.cos(b), np.sin(b), np.cos(g), np.sin(g)
    cc, cs, sc, ss = cb*ca, cb*sa, sb*ca, sb*sa
    return np.array([[cg*cc - sg*sa, cg*cs + sg*ca, -cg*sb], [-sg*cc - cg*sa, -sg*cs + cg*ca, sg*sb], [sc, ss, cb]])
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); T = s.ntilts
rng = np.random.default_rng(5)
P = np.c_[rng.uniform(-900, 900, 6), rng.uniform(-700, 700, 6), rng.uniform(-200, 200, 6)]
psi = rng.uniform(-90, 90, T)
lx, ly = 7.0, -11.0
x = s.edit(); x.set_tilts("AxisAngle", psi); x.set_attr("LevelAngleX", lx); x.set_attr("LevelAngleY", ly)
o = s.run("o", x, P)
err = max(np.abs(euler(*o[p, i, 2:5]) - rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx)).max() for p in range(len(P)) for i in range(T))
print("orientation (no GridAngle) vs M:", err)
# GridAngle constant values: find composition
gx, gy, gz = 6.0, -9.0, 13.0
for name, val in (("GridAngleX", gx), ("GridAngleY", gy), ("GridAngleZ", gz)):
    xx = s.edit(); xx.set_tilts("AxisAngle", psi); xx.set_attr("LevelAngleX", lx); xx.set_attr("LevelAngleY", ly)
    xx.set_grid(name, np.full((1, 1, 1), val)); o = s.run("o", xx, P)
    R = {"X": rot_x, "Y": rot_y, "Z": rot_z}[name[-1]]
    cands = {
      "M@G": lambda i: rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx) @ R(val),
      "G@M": lambda i: R(val) @ rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx),
      "Z G T L": lambda i: rot_z(psi[i]) @ R(val) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx),
      "Z T G L": lambda i: rot_z(psi[i]) @ rot_y(ang[i]) @ R(val) @ rot_y(ly) @ rot_x(lx),
      "M@G-": lambda i: rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx) @ R(-val),
      "G-@M": lambda i: R(-val) @ rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx),
      "Z G- T L": lambda i: rot_z(psi[i]) @ R(-val) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx),
      "Z T G- L": lambda i: rot_z(psi[i]) @ rot_y(ang[i]) @ R(-val) @ rot_y(ly) @ rot_x(lx),
    }
    res = {k: max(np.abs(euler(*o[p, i, 2:5]) - f(i)).max() for p in range(len(P)) for i in range(T)) for k, f in cands.items()}
    print(name, sorted(res.items(), key=lambda kv: kv[1])[:3])
# all three together
xx = s.edit(); xx.set_tilts("AxisAngle", psi); xx.set_attr("LevelAngleX", lx); xx.set_attr("LevelAngleY", ly)
for name, val in (("GridAngleX", gx), ("GridAngleY", gy), ("GridAngleZ", gz)):
    xx.set_grid(name, np.full((1, 1, 1), val))
o = s.run("o", xx, P)
best = []
for order in itertools.permutations("XYZ"):
    def G(order=order):
        m = np.eye(3)
        for k in order:
            m = m @ {"X": rot_x(gx), "Y": rot_y(gy), "Z": rot_z(gz)}[k]
        return m
    for where in ("right", "left", "afterZ"):
        def f(i, where=where):
            M = rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx)
            if where == "right": return M @ G()
            if where == "left": return G() @ M
            return rot_z(psi[i]) @ G() @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx)
        best.append(("".join(order), where, max(np.abs(euler(*o[p, i, 2:5]) - f(i)).max() for p in range(len(P)) for i in range(T))))
print("all three:", sorted(best, key=lambda t: t[2])[:4])
from scipy.spatial.transform import Rotation as Rot
def sty(a): return rot_y(-a)
cands = {}
for order in itertools.permutations("XYZ"):
    def G(order=order):
        m = np.eye(3)
        for k in order:
            m = m @ {"X": rot_x(gx), "Y": sty(gy), "Z": rot_z(gz)}[k]
        return m
    cands["std " + "".join(order)] = G()
cands["rotvec"] = Rot.from_rotvec(np.radians([gx, gy, gz])).as_matrix()
cands["rotvec-"] = Rot.from_rotvec(-np.radians([gx, gy, gz])).as_matrix()
for k, Gm in cands.items():
    for where in ("left", "right"):
        e = max(np.abs(euler(*o[p, i, 2:5]) - (Gm @ (rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx)) if where == "left" else (rot_z(psi[i]) @ rot_y(ang[i]) @ rot_y(ly) @ rot_x(lx)) @ Gm)).max() for p in range(len(P)) for i in range(T))
        print(k, where, round(e, 7))
