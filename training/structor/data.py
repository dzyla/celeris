# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor training: training crops and their targets for the detector (net.py), from fetch.py's npz files.

A crop is CROP^3 voxels around a random C-alpha / P (P_ATOM) or anywhere in the box, turned by one of the 24 proper
rotations of the cube (never a mirror: the hand stays the model's), padded with 0 (= the map's median).
Targets: heat maps (C-alpha, P) with 1 at the voxel nearest each atom and exp(-d^2 / 2 SIGMA^2) around it; regression
voxels (within REG_R voxels of a C-alpha, each assigned to its nearest C-alpha) with vectors to the C-alpha, N, C,
next and previous C-alpha (masked where there is no bonded neighbour, and N / C where the residue has none) and the
residue type; `ign` marks density the
deposited model does not explain (map > IGN_LEVEL and farther than IGN_DIST voxels from every modelled heavy atom),
the zero padding past the map's edge and the shoulders of atoms whose centre voxel the crop cuts off, left out of the
heat maps' negatives. Vector and type labels only on voxels inside the map, of C-alphas whose centre voxel is in the
crop; next / previous vectors only to neighbours inside the map.
Weak-density sampling (Crops weak > 0): a share of C-alpha-centred crops draws its C-alpha with weight u^2 + 0.02, u =
weak_score (low density at the C-alpha, high deposited B). Whole-box negatives (Crops outside > 0): crops of the full
map outside the prep box (fetch.py aux; the prep box itself is the model's box + 10 A, a median 10 % of the full map).
"""
from __future__ import annotations

import itertools
import os

import numpy as np
from scipy import ndimage

CROP = 64
SIGMA = 1.0
REG_R = 1.5
IGN_LEVEL = 0.15            # in NORM_Q units (density at C-alphas: median 0.66, IQR 0.56-0.74 over 200 maps)
NORM_Q = 99.99              # x = (raw - median) / (p99.99 - median): the least spread of the density at C-alphas
                            # among the percentiles tried (sd of log 0.25; 99.5: 0.97, std: 1.87)
IGN_DIST = 3.0
P_ATOM = 0.85

_ROT = []
for perm in itertools.permutations(range(3)):
    par = 1 if sum(1 for i in range(3) for j in range(i + 1, 3) if perm[i] > perm[j]) % 2 == 0 else -1
    for s in itertools.product((1, -1), repeat=3):
        if par * s[0] * s[1] * s[2] == 1:
            _ROT.append((perm, np.array(s)))
assert len(_ROT) == 24


def set_ign_level(level):
    """Another IGN_LEVEL for this process (an arm setting of the low-resolution runs; the shipped value stays the default).
    The ignore masks' cache files carry the level in their names, so the arms do not mix them."""
    global IGN_LEVEL
    IGN_LEVEL = float(level)


def pct(e, q):
    """The stored percentile value for q: pct_q is float32 (99.99 is 99.98999786), so the key is the nearest stored one
    within 1e-3 (an exact match against a Python float fails on NumPy 1.x, which compares the two in float64)."""
    qs = np.asarray(e["pct_q"], np.float64)
    i = int(np.argmin(np.abs(qs - q)))
    if abs(qs[i] - q) > 1e-3:
        raise KeyError(f"percentile {q} not stored (pct_q {qs.tolist()})")
    return float(e["pct_v"][i])


F16_MAX = 65504.0


def weak_score(e):
    """Per C-alpha weakness in [0, 1]: the mean of two within-map percentile ranks - low density (mean of the 3^3
    voxels at the C-alpha, network units) and high deposited B (when the aux file gave `b`; density alone otherwise)."""
    ca = e["ca"]
    if not len(ca):
        return np.zeros(0, np.float32)
    v = e["vol"]
    q = np.clip(np.rint(ca).astype(int), 1, np.array(v.shape) - 2)
    dens = np.mean([v[q[:, 0] + i, q[:, 1] + j, q[:, 2] + k].astype(np.float32)
                    for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1)], 0)

    def prank(a):
        r = np.empty(len(a), np.float64)
        r[np.argsort(a, kind="stable")] = np.arange(len(a))
        return r / max(len(a) - 1, 1)
    u = 1 - prank(dens)
    if "b" in e and len(e["b"]) == len(ca):
        u = 0.5 * u + 0.5 * prank(e["b"])
    return u.astype(np.float32)


WEAK_POW = 2.0              # weak-weighted C-alpha crops: weight u^WEAK_POW + WEAK_FLOOR
WEAK_FLOOR = 0.02


def load_aux(e, path, outside=True):
    """fetch.py aux's sidecar: `b` per C-alpha and (outside) the whole-box negative crops `out` (K, 64^3, float16), and
    the weak-sampling cumulative weights `w_cdf`. Without a sidecar: density-only weights, no crops."""
    ap = path[:-4] + ".aux.npz"
    if os.path.exists(ap):
        z = np.load(ap)
        if len(z["b"]) == len(e["ca"]):
            e["b"] = z["b"]
        if outside and len(z["out"]):
            e["out"] = z["out"]
    w = weak_score(e).astype(np.float64) ** WEAK_POW + WEAK_FLOOR
    e["w_cdf"] = np.cumsum(w)
    return e


def outside_targets(e, rng, crop=CROP):
    """One whole-box negative: a stored crop of the map outside the prep box (no atom within fetch.MARGIN), turned as a
    training crop; no positives, its density above IGN_LEVEL left out of the negatives as data.targets does for density
    the model does not explain."""
    x = e["out"][rng.integers(len(e["out"]))]
    assert x.shape == (crop,) * 3, x.shape
    z3 = np.zeros((0, 3), np.float32)
    z1 = np.zeros(0, np.int32)
    mini = dict(vol=x, ign=x.astype(np.float32) > IGN_LEVEL, ca=z3, n=z3, c=z3, p=z3, nxt=z1, prv=z1,
                aa=np.zeros(0, np.int8))
    return targets(mini, np.full(3, crop / 2), _ROT[rng.integers(24)], crop)


def load_entry(path, cache=True):
    z = np.load(path)
    e = {k: z[k] for k in z.files}
    # vol to the network's (raw - med) / (p_NORM_Q - med), floor 1e-9 as predict.normalise. Files with vol_q were
    # stored in those units (fetch.py since the float16 fix); older ones in (raw - med) / max(p99.5 - med, 1e-6)
    med, pn = pct(e, 50), pct(e, NORM_Q)
    q_from = float(e["vol_q"]) if "vol_q" in e else 99.5
    floor = 1e-9 if "vol_q" in e else 1e-6
    v = e["vol"].astype(np.float32)
    if abs(q_from - NORM_Q) > 1e-3:
        v = v * (max(pct(e, q_from) - med, floor) / max(pn - med, 1e-9))
    if not np.isfinite(v).all() or float(np.abs(v).max(initial=0)) >= F16_MAX:
        # a low-amplitude map stored with the p99.5 scale (no vol_q) overflows float16 (p99.5 = median: x / 1e-6), where
        # prediction (float32, p99.99) stays finite: training would see other values than prediction
        raise ValueError(f"{os.path.basename(path)}: stored map not finite in float16 (max |x| "
                         f"{float(np.nanmax(np.abs(v)))}); preprocess it again with fetch.py")
    e["vol"] = v.astype(np.float16)
    # the sidecar's name holds every setting the mask depends on; one older than the entry is made again; written to a
    # temporary name and renamed (several ranks / loaders may make it at once: a reader never sees a partial file)
    ign_path = path[:-4] + f".ign_q{NORM_Q:g}_l{IGN_LEVEL:g}_d{IGN_DIST:g}.npy"
    if cache and os.path.exists(ign_path) and os.path.getmtime(ign_path) >= os.path.getmtime(path):
        e["ign"] = np.unpackbits(np.load(ign_path))[: e["vol"].size].reshape(e["vol"].shape).astype(bool)
    else:
        occ = np.zeros(e["vol"].shape, dtype=bool)
        q = np.rint(e["heavy"]).astype(int)
        ok = np.all((q >= 0) & (q < np.array(occ.shape)), axis=1)
        occ[q[ok, 0], q[ok, 1], q[ok, 2]] = True
        dist = ndimage.distance_transform_edt(~occ)
        e["ign"] = (e["vol"].astype(np.float32) > IGN_LEVEL) & (dist > IGN_DIST)
        if cache:
            tmp = ign_path[:-4] + f".tmp{os.getpid()}.npy"
            np.save(tmp, np.packbits(e["ign"].ravel()))
            os.replace(tmp, ign_path)
    del e["heavy"]
    return e


def _neigh(r):
    k = int(np.ceil(r)) + 1
    g = np.stack(np.meshgrid(*[np.arange(-k, k + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    return g


_G3 = _neigh(2 * SIGMA)                     # offsets -3..3 around the nearest voxel


def _heat(pts, shape):
    """The largest of the atoms' Gaussians at each voxel, 1 at the voxel nearest each atom. (A clipped sum made 1
    between two atoms closer than ~3 A - P atoms, crowded C-alphas of models with errors: positives between atoms.)
    Sorted np.maximum.reduceat: np.maximum.at was 80 % of a crop's time."""
    n = int(np.prod(shape))
    if len(pts) == 0:
        return np.zeros(shape, dtype=np.float32)
    base = np.rint(pts).astype(int)
    vox = base[:, None, :] + _G3[None]                                   # (N, G, 3)
    d2 = ((vox - pts[:, None, :]) ** 2).sum(-1)
    ok = np.all((vox >= 0) & (vox < np.array(shape)), -1) & (d2 <= (3 * SIGMA) ** 2)
    flat = np.ravel_multi_index(tuple(vox[ok].T), shape)
    w = np.exp(-d2[ok] / (2 * SIGMA ** 2)).astype(np.float32)
    h = np.zeros(n, dtype=np.float32)
    if len(flat):
        o = np.argsort(flat, kind="stable")
        flat, w = flat[o], w[o]
        first = np.flatnonzero(np.r_[True, flat[1:] != flat[:-1]])
        h[flat[first]] = np.maximum.reduceat(w, first)
    h = h.reshape(shape)
    okn = np.all((base >= 0) & (base < np.array(shape)), -1)
    h[tuple(base[okn].T)] = 1.0
    return h


def targets(e, centre, rot, crop=CROP):
    """x (crop^3), heat (2, crop^3), ign (crop^3), reg_idx (K,), reg (K, 15), reg_m (K, 5), aa (K,)."""
    vol = e["vol"]
    lo = np.round(centre).astype(int) - crop // 2
    x = np.zeros((crop,) * 3, dtype=np.float32)
    ign = np.zeros((crop,) * 3, dtype=bool)
    valid = np.zeros((crop,) * 3, dtype=bool)       # voxels inside the map (the rest is zero padding)
    s0 = np.maximum(lo, 0)
    s1 = np.minimum(lo + crop, np.array(vol.shape))
    if np.all(s1 > s0):
        d0 = s0 - lo
        d1 = d0 + (s1 - s0)
        x[d0[0]:d1[0], d0[1]:d1[1], d0[2]:d1[2]] = vol[s0[0]:s1[0], s0[1]:s1[1], s0[2]:s1[2]]
        ign[d0[0]:d1[0], d0[1]:d1[1], d0[2]:d1[2]] = e["ign"][s0[0]:s1[0], s0[1]:s1[1], s0[2]:s1[2]]
        valid[d0[0]:d1[0], d0[1]:d1[1], d0[2]:d1[2]] = True
    perm, sg = rot

    def rp(p):                                   # points (in crop coordinates) under the rotation
        p = p[:, perm]
        return np.where(sg < 0, crop - 1 - p, p)

    def rv(v):                                   # vectors
        return v[:, perm] * sg
    x = np.transpose(x, perm)
    ign = np.transpose(ign, perm)
    valid = np.transpose(valid, perm)
    for a in range(3):
        if sg[a] < 0:
            x = np.flip(x, a)
            ign = np.flip(ign, a)
            valid = np.flip(valid, a)
    x = np.ascontiguousarray(x)
    valid = np.ascontiguousarray(valid)
    ign = np.ascontiguousarray(ign) | ~valid        # zero padding: in no loss (no negatives; no positive lies there)
    shape = x.shape
    in_map = np.all((e["ca"] > -0.5) & (e["ca"] < np.array(vol.shape) - 0.5), 1)     # (atoms of the model outside
    ca = rp(e["ca"] - lo)                                                              # the map: no targets in the
    near = np.all((ca > -3) & (ca < crop + 2), 1) & in_map                             # zero padding)
    # an atom whose nearest voxel is outside the crop has no positive here: its Gaussian shoulder inside the crop is
    # left out of the negatives and it gives no vector / type labels (they would point at a centre the crop lacks)
    cen = np.all((np.rint(ca) >= 0) & (np.rint(ca) < crop), 1)
    keep, cut = near & cen, near & ~cen
    p = rp(e["p"] - lo) if len(e["p"]) else e["p"]
    if len(p):
        p = p[np.all((p > -3) & (p < crop + 2), 1) & np.all((e["p"] > -0.5) & (e["p"] < np.array(vol.shape) - 0.5), 1)]
    pc = np.all((np.rint(p) >= 0) & (np.rint(p) < crop), 1) if len(p) else np.zeros(0, bool)
    heat = np.stack([_heat(ca[keep], shape), _heat(p[pc], shape)])
    if cut.any() or (~pc).any():
        ign |= (_heat(ca[cut], shape) > 0) | (_heat(p[~pc], shape) > 0)
    # regression voxels
    idx = np.where(keep)[0]
    if len(idx):
        g = _neigh(REG_R)
        vox = np.rint(ca[idx])[:, None, :].astype(int) + g[None]
        d2 = ((vox - ca[idx][:, None, :]) ** 2).sum(-1)
        ok = (d2 <= REG_R ** 2) & np.all((vox >= 0) & (vox < crop), -1)
        ok[ok] = valid[tuple(vox[ok].T)]                                   # not in the padding past the map's edge
        a_i = np.broadcast_to(idx[:, None], d2.shape)[ok]
        vv = vox[ok]
        dd = d2[ok]
        flat = np.ravel_multi_index(tuple(vv.T), shape)
        o = np.lexsort((dd, flat))
        flat, a_i, vv = flat[o], a_i[o], vv[o]
        _, first = np.unique(flat, return_index=True)
        flat, a_i, vv = flat[first], a_i[first], vv[first].astype(np.float32)
        n = rp(e["n"] - lo)
        c = rp(e["c"] - lo)
        nxt, prv = e["nxt"][a_i], e["prv"][a_i]
        has_n, has_c = np.isfinite(n[a_i]).all(1), np.isfinite(c[a_i]).all(1)     # (a residue without N / C keeps
        reg = np.zeros((len(a_i), 15), dtype=np.float32)                          # its C-alpha: those vectors masked)
        reg[:, 0:3] = ca[a_i] - vv
        reg[:, 3:6] = np.where(has_n[:, None], np.nan_to_num(n[a_i]) - vv, 0)
        reg[:, 6:9] = np.where(has_c[:, None], np.nan_to_num(c[a_i]) - vv, 0)
        reg[:, 9:12] = np.where(nxt[:, None] >= 0, ca[np.maximum(nxt, 0)] - vv, 0)
        reg[:, 12:15] = np.where(prv[:, None] >= 0, ca[np.maximum(prv, 0)] - vv, 0)
        reg_m = np.ones((len(a_i), 5), dtype=np.float32)
        reg_m[:, 1] = has_n
        reg_m[:, 2] = has_c
        reg_m[:, 3] = (nxt >= 0) & in_map[np.maximum(nxt, 0)]     # a neighbour outside the map: not a target
        reg_m[:, 4] = (prv >= 0) & in_map[np.maximum(prv, 0)]
        aa = e["aa"][a_i].astype(np.int64)
    else:
        flat = np.zeros(0, dtype=np.int64)
        reg = np.zeros((0, 15), np.float32)
        reg_m = np.zeros((0, 5), np.float32)
        aa = np.zeros(0, np.int64)
    return x, heat, ign, flat.astype(np.int64), reg, reg_m, aa


class Crops:
    """An endless stream of training crops (a torch IterableDataset without the import at module level)."""

    def __init__(self, entries, crop=CROP, seed=0, weak=0.0, outside=0.0, lowres=0.0):
        """weak: share of C-alpha-centred crops whose C-alpha is drawn by weakness (load_aux's w_cdf) instead of
        uniformly; outside: share of crops that are whole-box negatives (entries with load_aux's `out`). With both 0
        the random draws are those of the plain stream. lowres: share of crops drawn from the entries flagged
        e["lowres"] (the 4.5-8 A maps of the low-resolution arms; the rest from the others); 0 = every entry equally
        likely, as before."""
        self.entries = entries
        self.lowres = lowres
        self.last_lowres = False
        self.last_res = 6.0                  # the drawn map's resolution (A): the input of the resolution-conditioned detector
        self._lr = [e for e in entries if e.get("lowres")]
        self._hi = [e for e in entries if not e.get("lowres")]
        self.crop = crop
        self.seed = seed
        self.weak, self.outside = weak, outside

    def sample(self, rng):
        if self.lowres and self._lr and self._hi:
            pool = self._lr if rng.random() < self.lowres else self._hi
            e = pool[rng.integers(len(pool))]
        else:
            e = self.entries[rng.integers(len(self.entries))]
        self.last_lowres = bool(e.get("lowres"))
        self.last_res = float(e.get("res", 6.0))
        if self.outside and "out" in e and rng.random() < self.outside:
            return outside_targets(e, rng, self.crop)
        pts = e["ca"] if len(e["ca"]) else e["p"]
        if len(e["p"]) and rng.random() < 0.3:
            pts = e["p"]
        if rng.random() < P_ATOM and len(pts):
            i = None
            if self.weak and pts is e["ca"] and "w_cdf" in e and rng.random() < self.weak:
                i = min(int(np.searchsorted(e["w_cdf"], rng.random() * e["w_cdf"][-1], side="right")), len(pts) - 1)
            centre = pts[rng.integers(len(pts)) if i is None else i] + rng.uniform(-self.crop / 4, self.crop / 4, 3)
        else:
            centre = rng.uniform(0, 1, 3) * np.array(e["vol"].shape)
        return targets(e, centre, _ROT[rng.integers(24)], self.crop)


def collate(batch):
    import torch
    x = torch.from_numpy(np.stack([b[0] for b in batch]))[:, None]
    heat = torch.from_numpy(np.stack([b[1] for b in batch]))
    ign = torch.from_numpy(np.stack([b[2] for b in batch]))
    n = batch[0][0].size
    idx = torch.from_numpy(np.concatenate([b[3] + i * n for i, b in enumerate(batch)]))
    reg = torch.from_numpy(np.concatenate([b[4] for b in batch]))
    reg_m = torch.from_numpy(np.concatenate([b[5] for b in batch]))
    aa = torch.from_numpy(np.concatenate([b[6] for b in batch]))
    return x, heat, ign, idx, reg, reg_m, aa
