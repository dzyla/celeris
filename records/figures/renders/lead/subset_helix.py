# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""subset_helix.py IN.cif OUT.cif CENTRE_A [--phi LO HI] [--z LO HI] [--chains A] [--rmin R]: copies of a helix model
(chain ids <chain><k>) whose protein centre lies in an azimuth range (deg, about z through CENTRE_A) and z range (A
from the centre); --chains keeps only those source chains (first letter). Display selection only."""
import argparse, sys
import numpy as np
from celeris import modelval
import dataclasses
ap = argparse.ArgumentParser()
ap.add_argument("inp"); ap.add_argument("out"); ap.add_argument("c", type=float)
ap.add_argument("--phi", nargs=2, type=float); ap.add_argument("--z", nargs=2, type=float)
ap.add_argument("--chains", default="")
a = ap.parse_args()
m = modelval.read_model(a.inp)
ch = np.asarray(m.chain).astype(str)
k = np.array([c[1:] for c in ch])
keep = np.zeros(len(ch), bool)
for kk in np.unique(k):
    sel = k == kk
    prot = sel & np.char.startswith(ch, "A")
    p = m.xyz[prot if prot.any() else sel].mean(0) - a.c
    phi = np.degrees(np.arctan2(p[1], p[0])) % 360
    ok = True
    if a.phi:
        lo, hi = a.phi[0] % 360, a.phi[1] % 360
        ok &= (lo <= phi <= hi) if lo <= hi else (phi >= lo or phi <= hi)
    if a.z:
        ok &= a.z[0] <= p[2] <= a.z[1]
    if ok:
        keep |= sel
if a.chains:
    keep &= np.isin(np.array([c[0] for c in ch]), list(a.chains.replace(",", "")))
f = {}
for fld in dataclasses.fields(modelval.Model):
    v = getattr(m, fld.name)
    f[fld.name] = v[keep] if isinstance(v, np.ndarray) and len(v) == len(ch) else v
modelval.write_cif(a.out, modelval.Model(**f))
print("kept", keep.sum(), "atoms of", len(ch), "copies", len(np.unique(k[keep])))
