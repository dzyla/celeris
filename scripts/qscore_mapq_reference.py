# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Q-scores by MapQ's own sampling, as a reference for modelval.q_scores (which samples differently on purpose).

    python scripts/qscore_mapq_reference.py MAP MODEL SIGMA OUT.npz [MAX_ATOMS]

The algorithm of MapQ 1.9.12 (Pintilie et al. 2020; qscores.py: CalcQ, QscorePt3, SpherePts, with numPts 8, toRAD 2.0,
dRAD 0.1) written out in numpy: trilinear map values, the atom's own value eight times, then shells at 0.1 .. 2.0 A;
on each shell Saff-Kuijlaars spirals of 8, 10, ... 106 points until at least 8 have no non-hydrogen atom within 0.9
of the radius, every free point of that spiral kept, a shell that never reaches 8 left out; Q = the correlation about
the mean of the map values with exp(-r^2 / 2 sigma^2). It shares no code with modelval.q_scores; only the model file
is read with modelval.read_model (first model, every conformer, as MapQ takes the atoms). The map is read with
mrcfile in its own axis order and origin. Slow (a Python loop per atom: about 1,000 atoms a minute); MAX_ATOMS takes
every k-th atom. OUT.npz: q (NaN for atoms not scored), xyz, keys (chain|number|residue|atom|altloc), sel.

Measured on ten deposited map / model pairs at 1.9 - 5.9 A (sigma 0.4): its mean Q equals the wwPDB validation
report's (MapQ) to 0.001 on the eight without waters; modelval.q_scores reads 0.007 - 0.008 higher (per atom r 0.97
- 0.99, mean absolute difference 0.02 - 0.04).
"""
import sys
from math import acos, cos, pi, sin, sqrt

import mrcfile
import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree

sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
from celeris import modelval as mv  # noqa: E402


def main():
    mp, model, sigma, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
    max_atoms = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
    with mrcfile.open(mp, permissive=True) as f:
        h = f.header; d = np.asarray(f.data, np.float32)
        order = (int(h.mapc), int(h.mapr), int(h.maps))          # file axes (fast..slow) -> x/y/z
        # data is [s, r, c]; bring to [z, y, x]
        ax = {order[0]: 2, order[1]: 1, order[2]: 0}             # crystal axis -> numpy axis
        d = np.transpose(d, (ax[3], ax[2], ax[1]))
        cell = np.array([h.cella.x, h.cella.y, h.cella.z], float); mxyz = np.array([h.mx, h.my, h.mz], float)
        step = cell / mxyz                                       # A per voxel along x, y, z
        start = {order[0]: int(h.nxstart), order[1]: int(h.nystart), order[2]: int(h.nzstart)}
        org = np.array([h.origin.x, h.origin.y, h.origin.z], float)
        if not np.any(org):
            org = np.array([start[1], start[2], start[3]], float) * step
    def spts(N):
        th, ph = [], []
        for k in range(1, N + 1):
            hh = -1.0 + 2.0 * (k - 1) / (N - 1)
            ph.append(acos(hh))
            th.append(0 if k in (1, N) else (th[k - 2] + 3.6 / sqrt(N * (1.0 - hh * hh))) % (2 * pi))
        return np.array([[sin(p) * cos(t), sin(p) * sin(t), cos(p)] for t, p in zip(th, ph)])
    SP = {N: spts(N) for N in range(8, 108, 2)}
    m = mv.read_model(model)
    hv = ~np.isin(np.char.upper(np.asarray(m.element).astype(str)), ("H", "D"))
    xyz = np.asarray(m.xyz, np.float64)[hv]
    alt = np.asarray(m.altloc).astype(str)[hv] if m.altloc is not None else np.full(int(hv.sum()), "")
    keys = list(zip(np.asarray(m.chain).astype(str)[hv], np.asarray(m.resseq).astype(str)[hv],
                    np.asarray(m.resname).astype(str)[hv], np.asarray(m.name).astype(str)[hv], alt))
    tree = cKDTree(xyz)
    def val(p):
        c = ((p - org) / step)
        return map_coordinates(d, [c[:, 2], c[:, 1], c[:, 0]], order=1, mode="constant", cval=0.0)
    sel = np.arange(len(xyz))
    if len(sel) > max_atoms:
        sel = sel[::int(np.ceil(len(sel) / max_atoms))]
    q = np.full(len(xyz), np.nan)
    for a in sel:
        c = xyz[a]
        dv = [np.repeat(val(c[None]), 8)]; gv = [np.ones(8)]
        RAD = 0.1
        while RAD < 2.0 + 0.001:
            for i in range(50):
                p = c[None] + RAD * SP[8 + 2 * i]
                dn, _ = tree.query(p, k=1, distance_upper_bound=0.9 * RAD)
                ok = ~np.isfinite(dn)
                if ok.sum() >= 8:
                    dv.append(val(p[ok])); gv.append(np.full(int(ok.sum()), np.exp(-0.5 * (RAD / sigma) ** 2)))
                    break
            RAD += 0.1
        x = np.concatenate(dv).astype(np.float64); y = np.concatenate(gv)
        x = x - x.mean(); y = y - y.mean()
        den = sqrt((x * x).sum()) * sqrt((y * y).sum())
        q[a] = (x * y).sum() / den if den > 0 else 0.0
    np.savez(out, q=q, xyz=xyz, keys=np.array(["|".join(k) for k in keys]), sel=sel)
    print(mp, model, "atoms", len(xyz), "scored", len(sel), "mean Q", np.nanmean(q))


if __name__ == "__main__":
    main()
