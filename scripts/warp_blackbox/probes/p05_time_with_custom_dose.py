# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p05_time_with_custom_dose); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p05_time_with_custom_dose.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
import forward_model as fm
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); dose0 = np.array(s.base.tilts("Dose")); T = s.ntilts
k0 = int(np.argmin(np.abs(ang)))
L = np.zeros((1, 3))
# nonuniform dose: dose' = 10 + (dose/2.5)^1.5  (rank unchanged, values nonlinear, min 10)
rank = dose0 / 2.5
dose = 10 + rank ** 1.5
x = s.edit(); x.set_tilts("Dose", dose); x.set_grid("GridVolumeWarpX", np.array([0., 100.])[:, None, None, None]); o = s.run("g", x, L)
v = o[0, :, 0] / np.cos(np.radians(ang))
print("volwarp dur=2 with dose'=10+r^1.5:")
print(" measured", v)
print(" rank/(T-1)", 100 * rank / (T - 1))
print(" dose/max", 100 * dose / dose.max())
print(" (dose-min)/(max-min)", 100 * (dose - dose.min()) / (dose.max() - dose.min()))
x = s.edit(); x.set_tilts("Dose", dose); x.set_grid("GridMovementX", np.array([0., 100.])[:, None, None]); o = s.run("g", x, L)
print("movement depth=2 with modified dose: -dx", -o[0, :, 0])
# UseTilt false for some tilts
use = [True] * T; use[0] = use[5] = use[T - 1] = False
x = s.edit(); x.set_tilts("UseTilt", use); x.set_grid("GridMovementX", np.array([0., 100.])[:, None, None]); o = s.run("g", x, L)
print("movement depth=2 with UseTilt false at 0,5,T-1: -dx", -o[0, :, 0])
x = s.edit(); x.set_tilts("UseTilt", use); x.set_grid("GridVolumeWarpX", np.array([0., 100.])[:, None, None, None]); o = s.run("g", x, L)
print("volwarp dur=2 with UseTilt false: dx/cos", o[0, :, 0] / np.cos(np.radians(ang)))
