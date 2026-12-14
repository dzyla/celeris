# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Copies of a fitted TMV subunit (FitModel's placed model, in the frame of the map it was fitted into) about the
helical axis (z through the box centre n // 2), to colour a helical map by the model in the viewer.

    python tmv_helix_model.py MODEL.cif MAP.mrc OUT.cif --rise 1.3988 --twist 22.036 [--chains B] [--zmin -80 --zmax 80]

The twist's sign that fits the map (model map vs map correlation over the copies) is chosen and printed; copies whose
centre lies within [zmin, zmax] A of the box centre are written, chain ids <chain><k>."""
import argparse
import dataclasses

import numpy as np
import torch

from celeris import gpu, modelval
from celeris.maputil import read_mrc

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("map"); ap.add_argument("out")
ap.add_argument("--rise", type=float, required=True)
ap.add_argument("--twist", type=float, required=True)
ap.add_argument("--chains", default="")
ap.add_argument("--zmin", type=float, default=-1e9)
ap.add_argument("--zmax", type=float, default=1e9)
a = ap.parse_args()

m = modelval.read_model(a.model)
vol, apix = read_mrc(a.map)
vol = np.asarray(vol, np.float32)
n = vol.shape[0]
c = (n // 2) * apix                                   # axis through the centre voxel (x, y), z centre
dev = gpu.default()
V = torch.as_tensor(vol, device=dev)


def copies(sign, zmin, zmax, src):
    out, k0 = [], src.xyz.mean(0)[2] - c
    kmin, kmax = int(np.floor((zmin - k0) / a.rise)) - 1, int(np.ceil((zmax - k0) / a.rise)) + 1
    for k in range(max(kmin, -400), min(kmax, 400) + 1):
        zc = k0 + k * a.rise
        if zc < zmin or zc > zmax:
            continue
        t = np.deg2rad(sign * a.twist * k)
        R = np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1]])
        xyz = (src.xyz - [c, c, c]) @ R.T + [c, c, c + k * a.rise]
        out.append(dataclasses.replace(src, xyz=xyz, chain=np.array([f"{ch}{k + 500}" for ch in src.chain])))
    return out


def merge(parts):
    f = {}
    for fld in dataclasses.fields(modelval.Model):
        vals = [getattr(p, fld.name) for p in parts]
        if isinstance(vals[0], np.ndarray):
            f[fld.name] = np.concatenate(vals)
        else:
            f[fld.name] = None
    return modelval.Model(**f)


# the twist's sign: a few copies either way, model map vs the map
best = None
for s in (+1, -1):
    mm = modelval.model_map(merge(copies(s, -15, 15, m)), n, apix, dev=dev)
    cc = float(torch.corrcoef(torch.stack([mm.flatten(), V.flatten()]))[0, 1])
    print(f"twist sign {s:+d}: cc {cc:.4f}")
    if best is None or cc > best[1]:
        best = (s, cc)
src = modelval.select_chains(m, a.chains) if a.chains else m
parts = copies(best[0], a.zmin, a.zmax, src)
modelval.write_cif(a.out, merge(parts))
print(f"sign {best[0]:+d}: {len(parts)} copies, {sum(len(p) for p in parts)} atoms -> {a.out}")
