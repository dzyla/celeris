# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p12_flags_and_random_grids): random grids of several sizes, constant GridAngle, and the
attributes MagnificationCorrection / AreAnglesInverted / PlaneNormal on ts_eval_model; quoted in
records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p12_flags_and_random_grids.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, itertools, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
import forward_model as fm
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); dose = np.array(s.base.tilts("Dose")); T = s.ntilts
IMG, VOL = (2048., 1536.), (3000., 2400., 600.)
rng = np.random.default_rng(1)
P = np.c_[rng.uniform(-1300, 1300, 40), rng.uniform(-1000, 1000, 40), rng.uniform(-300, 300, 40)]
xd = {"angles": ang, "dose": dose}
b = s.run("b", s.edit(), P)
print("baseline vs fm", np.nanmax(np.abs(b[..., :2] - fm.project(P, xd, IMG, VOL))))
# random movement grids, several dims
for dims in ((1, 1, 1), (2, 2, 2), (3, 3, 3), (5, 4, 3), (T, 3, 4), (10, 5, 7)):
    gx = rng.normal(0, 30, dims); gy = rng.normal(0, 30, dims)
    x = s.edit(); x.set_grid("GridMovementX", gx); x.set_grid("GridMovementY", gy)
    o = s.run("g", x, P)
    pr = fm.project(P, dict(xd, movement_x=gx, movement_y=gy), IMG, VOL)
    print("movement dims", dims, "max |meas - fm|", np.nanmax(np.abs(o[..., :2] - pr)))
for dims in ((1, 1, 1, 1), (2, 2, 2, 2), (3, 3, 3, 3), (4, 3, 2, 5), (5, 4, 4, 4)):
    g = [rng.normal(0, 30, dims) for _ in range(3)]
    x = s.edit(); x.set_grid("GridVolumeWarpX", g[0]); x.set_grid("GridVolumeWarpY", g[1]); x.set_grid("GridVolumeWarpZ", g[2])
    o = s.run("g", x, P)
    tdose = (dose - dose.min()) / (dose.max() - dose.min())
    fm.time_of_dose = lambda d: (d - d.min()) / (d.max() - d.min())
    pr = fm.project(P, dict(xd, volume_x=g[0], volume_y=g[1], volume_z=g[2]), IMG, VOL)
    print("volwarp dims", dims, "max |meas - fm|", np.nanmax(np.abs(o[..., :2] - pr)))
# GridAngle: constant values
P2 = np.array([[300., -200., 150.], [-400, 350, -100], [0, 0, 0]])
b2 = s.run("b", s.edit(), P2)
for key in ("GridAngleX", "GridAngleY", "GridAngleZ"):
    x = s.edit(); x.set_grid(key, np.full((1, 1, 1), 10.)); o = s.run("g", x, P2)
    d = o - b2
    print(key, "=10: delta x,y at tilts 0, k0, -1:", d[:2, [0, 17, -1], :2].reshape(2, -1), " angles out:", o[0, [0, 17, -1], 2:5])
for key, attr in (("MagnificationCorrection", "1.02, 0, 0, 1"), ("MagnificationCorrection", "1, 0.03, 0, 1"),
                  ("AreAnglesInverted", "True"), ("PlaneNormal", "0.1, 0.2, 0.97")):
    x = s.edit(); x.set_attr(key, attr); o = s.run("g", x, P2)
    print(key, attr, "delta at tilts 0,k0:", (o - b2)[:2, [0, 17], :2].reshape(2, -1))
