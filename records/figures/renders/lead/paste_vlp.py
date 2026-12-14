# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""paste_vlp.py PROJECT JOB MAP.mrc OUT.mrc APIX [VLP_RANK]: the map pasted at the refined poses of one virus-like particle
(the largest cluster of particles, single linkage 160 A or argv 7) of the tilt series with most particles - placemol.paste_volume's
math (placemol.sta_instances poses) on a grid around that cluster. Prints counts. Display only."""
import sys, math, json
import numpy as np
from scipy import ndimage
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import mrcfile
from celeris.project import Project
from celeris import placemol as pm
prj = Project(sys.argv[1]); job = int(sys.argv[2]); mp = sys.argv[3]; out = sys.argv[4]; ap = float(sys.argv[5])
rank = int(sys.argv[6]) if len(sys.argv) > 6 else 0
s = pm.PlaceMoleculesSettings(series="all")
ins = pm.sta_instances(prj, {"source": job, "job": job, "cls": 0}, s, np.random.default_rng(0))
info = {k: len(v["xyz"]) for k, v in ins.items()}
print("per series", info)
best = []
for nm, d in ins.items():
    t = cKDTree(d["xyz"]); pairs = t.query_pairs(float(sys.argv[7]) if len(sys.argv) > 7 else 160.0, output_type="ndarray")
    import scipy.sparse as sp
    n = len(d["xyz"]); g = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    k, lab = connected_components(g, directed=False)
    for c in range(k):
        idx = np.flatnonzero(lab == c)
        best.append((len(idx), nm, idx))
best.sort(key=lambda b: -b[0])
print("largest clusters", [(b[0], b[1]) for b in best[:8]])
cnt, nm, idx = best[rank]
d = ins[nm]; X = d["xyz"][idx]; M = d["M"][idx]
if len(sys.argv) > 8:                                   # argv 8 = cap fraction f: only copies with z above the
    zc = X[:, 2].mean(); r = np.linalg.norm(X - X.mean(0), axis=1).mean()   # centre - f r (a dome of whole hexamers)
    k = X[:, 2] >= zc - float(sys.argv[8]) * r; X, M = X[k], M[k]; cnt = int(k.sum())
m = mrcfile.open(mp, permissive=True); v = m.data.astype(np.float32); apm = float(m.voxel_size.x)
v = pm._lowpassed(v, apm, ap)
lo, hi = X.min(0) - 160, X.max(0) + 160
shape = np.ceil((hi - lo) / ap).astype(int)[::-1]          # z y x
nz, ny, nx = shape; o = lo
vol = np.zeros((nz, ny, nx), np.float32)
R = 0.5 * v.shape[0] * apm; h = int(math.ceil(R / ap)) + 1
axv = np.arange(-h, h + 1, dtype=np.float64)
gz, gy, gx = np.meshgrid(axv, axv, axv, indexing="ij")
dd = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
c_m = np.array([n // 2 for n in v.shape], np.float64)
for Xi, Mi in zip(X, M):
    cv = (Xi - o) / ap; ci = np.round(cv).astype(int)
    r_m = ((dd + (ci - cv)) * ap) @ Mi
    q = r_m[:, ::-1] / apm + c_m
    mv = ndimage.map_coordinates(v, q.T, order=1, mode="constant", cval=0.0).reshape(gz.shape)
    z0, y0, x0 = ci[2] - h, ci[1] - h, ci[0] - h
    sl = (slice(max(z0, 0), min(z0 + 2 * h + 1, nz)), slice(max(y0, 0), min(y0 + 2 * h + 1, ny)), slice(max(x0, 0), min(x0 + 2 * h + 1, nx)))
    sub = mv[sl[0].start - z0:sl[0].stop - z0, sl[1].start - y0:sl[1].stop - y0, sl[2].start - x0:sl[2].stop - x0]
    vol[sl] += sub
# a cube box (Studio loads cubes)
nmax = max(vol.shape); cube = np.zeros((nmax,) * 3, np.float32)
off = [(nmax - n) // 2 for n in vol.shape]
cube[off[0]:off[0] + nz, off[1]:off[1] + ny, off[2]:off[2] + nx] = vol
with mrcfile.new(out, overwrite=True) as f:
    f.set_data(cube); f.voxel_size = ap
print(json.dumps({"series": nm, "copies": int(cnt), "extent_a": [round(float(x)) for x in (hi - lo)], "box": int(nmax), "apix": ap}))
