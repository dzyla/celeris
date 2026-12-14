# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Exploration probe (p06_unused_tilts); quoted in records/benchmarks/warp-blackbox-spec.md.
Usage: WARPBB_WORK=WORK python p06_unused_tilts.py   (WarpTools on PATH; series imported by prepare.sh)."""
import sys, numpy as np
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))
WORK = __import__("os").environ["WARPBB_WORK"]   # folder holding the imported series g0, g1
from evalmodel import Series
np.set_printoptions(precision=4, suppress=True, linewidth=200)
s = Series(f"{WORK}/g1", "g1")
ang = np.array(s.base.tilts("Angles")); dose = np.array(s.base.tilts("Dose")); T = s.ntilts
L = np.zeros((1, 3))
use = np.ones(T, bool); use[[0, 5, T - 1, 18]] = False     # 18 = the lowest nonzero dose
x = s.edit(); x.set_tilts("UseTilt", list(use)); x.set_grid("GridMovementX", np.array([0., 100.])[:, None, None]); o = s.run("g", x, L)
print("movement depth=2, UseTilt off at 0,5,18,T-1: -dx", -o[0, :, 0]); print("  100k/(T-1)", 100*np.arange(T)/(T-1))
x = s.edit(); x.set_tilts("UseTilt", list(use)); x.set_grid("GridVolumeWarpX", np.array([0., 100.])[:, None, None, None]); o = s.run("g", x, L)
m = o[0, :, 0] / np.cos(np.radians(ang))
print("volwarp dur=2 UseTilt off: dx/cos", m)
du = dose[use]
print("  (d-min_used)/(max_used-min_used)", 100*(dose-du.min())/(du.max()-du.min()))
print("  (d-min_all)/(max_all-min_all)", 100*(dose-dose.min())/(dose.max()-dose.min()))
