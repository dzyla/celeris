# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Structor's nucleic-acid step: phosphorus peaks of the detector's channel 1, traced into strands, nucleotides placed
on the trace, merged with the protein model before the refinement.

The detector (structor_nets.UNet3D) has a P heat-map channel trained beside the C-alpha one (training/structor:
focal loss on Gaussians at the deposited P atoms; 111 of the 650 training entries hold nucleic acid). The protein
pipeline reads channel 0 only; this module reads channel 1 and has no trained parameters of its own:

  probs       the detector's tiles again, keeping both heat maps
  p_peaks     3^3 local maxima of the P heat map above P_THR, moved to the probability-weighted centroid
  fit_steps   every pair of P peaks 4.5 - 8 A apart, both directions: a nucleotide of the conformer library
              (structor_data/nucleotides.npz: residue i + the P of residue i + 1 from X-ray structures, RNA and DNA,
              each conformer cluster with each base) put on the pair - its P on the first peak, its next P toward the
              second - and turned about the P - P axis; score = sum over its atoms (P left out) of
              min(rho / ref, 1.5) - 0.5 (rho the normalised map, ref the map's median at the P peaks), less a penalty
              for the P - P distance the conformer does not have. Best per direction, kind (RNA / DNA) and base.
  assemble    directed steps joined greedily by score (each P at most one successor and one predecessor, no rings):
              strands 5' -> 3'; the direction is the one whose nucleotides fit the density better
  kind / base each strand RNA or DNA by the summed scores; each nucleotide's base from its four scores (purine /
              pyrimidine from the base's size is what the density shows best at 3 - 4 A)
  bases       each nucleotide with each of the four bases, the base turned about its glycosidic bond to the best density
              (chi_refine); paired bases (C1' - C1' 9.6 - 11.4 A, bases facing) made complementary (pair_posteriors)
  register    with sequences (the sample's RNA / DNA components): each strand slid along each sequence without gaps,
              log-likelihood of the bases against uniform; placed when it is high enough and clear of the next best
  build       the chosen conformers' atoms; the 3' nucleotide after a strand's last P by the same fit with the next
              P's direction sampled; protein residues whose C-alpha sits on the built nucleic acid are removed

`add_to(r, ...)` runs all of it on a Structor result (structor.build's hook) and merges the nucleotides into r["built"],
so the refinement (modelrefine: phosphodiester links, sugar puckers) refines protein and nucleic acid together.
"""
from __future__ import annotations

import os
import time

import numpy as np
import torch
import torch.nn.functional as F

P_THR = 0.3                 # P heat-map threshold (chosen on the validation maps)
P_MERGE_A = 3.0             # peaks closer than this to a stronger one are dropped (P - P in a strand >= 5.2 A)
STEP_MIN_A, STEP_MAX_A = 4.5, 8.0   # P - P distances searched for consecutive nucleotides
N_SPIN = 48                 # turns about the P - P axis (7.5 deg)
PP_PENALTY = 0.5            # score per A^2 of P - P distance off the conformer's own
RHO_CAP = 1.0               # rho / ref above this counts as this (a metal, a stacked base: one atom cannot win alone)
RHO_LEVEL = 0.3             # rho / ref at which an atom adds nothing (5 validation maps, level / cap 0.3 / 1.0 vs
                            # 0.5 / 1.5: P recall 0.657 vs 0.586, base right 0.415 vs 0.396 of 164 nt)
W_MIN = 2.0                 # a step is used when its best nucleotide scores at least this
TAU = 0.75                  # base probabilities: softmax of the four base scores / TAU (calibrated on the validation maps)
PUR_BIAS = 0.7              # subtracted from the purine scores (a purine has more atoms to find density)
SINGLES = True              # P peaks in no strand: one nucleotide each when its fit reaches SINGLE_MIN
SINGLE_MIN = 4.0
END_MIN_FRAC = 0.5          # a 3' nucleotide is kept when it scores this share of its strand's median step
N_END_DIRS = 160            # directions sampled for the 3' nucleotide's virtual next P
REG_T_MIN = 3.0             # register: llr against uniform bases above ln(places) + this (registered())
REG_M_MIN = 3.0             # ... and its log odds against all other places together (posterior >= 0.95)
REG_MIN_LEN = 4             # strands shorter than this are not registered
CA_ON_NA_A = 2.0            # protein residues with the C-alpha this close to a built nucleic-acid atom are removed
BASES = {"rna": ("A", "G", "C", "U"), "dna": ("DA", "DG", "DC", "DT")}
LETTER = {"A": 0, "G": 1, "C": 2, "U": 3, "T": 3}
PURINE = np.array([True, True, False, False])
LIB_FILE = os.path.join(os.path.dirname(__file__), "structor_data", "nucleotides.npz")
_LIB: dict = {}


# ------------------------------------------------------------------------------------------------- detector
@torch.no_grad()
def probs(vol, model, dev, halo, skip=None, on_tile=None, keep=None):
    """The detector's two heat maps (C-alpha, P) of a whole normalised map (z, y, x on the detector's grid) as
    float32 (2, z, y, x); the tiling of structor_nets.dense (each voxel from the one tile whose central part holds it;
    keep: tiles whose central part holds no True voxel of it are not run, as there)."""
    from . import structor_nets as sn
    T = sn.TILE
    shp = np.array(vol.shape)
    step = T - 2 * halo
    ext = [n + (-n) % step for n in vol.shape]
    v = np.pad(vol, [(halo, halo + e - n) for n, e in zip(vol.shape, ext)])
    prob = np.zeros((2,) + tuple(ext), dtype=np.float32)
    c = slice(halo, T - halo)
    kind = torch.device(dev).type
    tiles = [(z, y, x) for z in range(0, ext[0], step) for y in range(0, ext[1], step) for x in range(0, ext[2], step)]
    for k, (z, y, x) in enumerate(tiles):
        if keep is not None and not keep[z:z + step, y:y + step, x:x + step].any():
            continue
        t = v[z:z + T, y:y + T, x:x + T]
        if skip is not None and t.max() < skip:
            continue
        xt = torch.from_numpy(np.ascontiguousarray(t))[None, None].to(dev)
        if kind == "cpu":
            o = model(xt)
        else:
            with torch.autocast(kind, dtype=torch.bfloat16):
                o = model(xt)
        prob[:, z:z + step, y:y + step, x:x + step] = torch.sigmoid(o[0, :2, c, c, c].float()).cpu().numpy()
        if on_tile is not None:
            on_tile(k + 1, len(tiles))
    return np.ascontiguousarray(prob[:, :shp[0], :shp[1], :shp[2]])


def p_peaks(pp, sp, thr=None, merge_a=P_MERGE_A):
    """P candidates from the P heat map pp (z, y, x) with grid spacing sp (z, y, x A): positions (N, 3) in A (x y z,
    voxel 0 at 0) and scores, strongest first. A peak = a 3^3 local maximum >= thr, moved to the centroid of its 3^3
    neighbourhood weighted by the probabilities (3 mean-shift steps); peaks within merge_a of a stronger one are
    dropped."""
    from . import structor_nets as sn
    thr = P_THR if thr is None else thr
    t = torch.from_numpy(np.ascontiguousarray(pp, np.float32))[None, None]
    mx = F.max_pool3d(t, 3, 1, 1)[0, 0].numpy()
    idx = np.argwhere((pp == mx) & (pp >= thr))
    if not len(idx):
        return np.zeros((0, 3)), np.zeros(0)
    pad = np.pad(pp, 1)
    off = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)])
    hi = np.array(pp.shape) - 1
    cen = idx.astype(float)
    for _ in range(3):              # mean shift: a saturated (flat) top is left from its centre, not its first voxel
        at = np.clip(np.rint(cen).astype(int), 0, hi)
        w = pad[tuple((at[:, None, :] + 1 + off[None]).transpose(2, 0, 1))]         # (N, 27)
        cen = at + (w[..., None] * off[None]).sum(1) / np.maximum(w.sum(1, keepdims=True), 1e-9)
    pos = (cen * np.asarray(sp))[:, ::-1]
    score = pp[tuple(idx.T)]
    keep = sn.nms_merge(pos, score, merge_a)
    return pos[keep], score[keep]


# ------------------------------------------------------------------------------------------------- library
def load_library(path: str = "") -> dict:
    """{kind: dict(xyz (T, A, 3) local frame, names [T lists], base (T,) index 0-3, pp (T,), score_w (T, A),
    next_p (T,) row of "+P")} from the conformer file."""
    path = path or LIB_FILE
    key = (os.path.abspath(path), os.path.getmtime(path))
    if key in _LIB:
        return _LIB[key]
    z = np.load(path)
    out = {}
    for kind in ("rna", "dna"):
        xyz = z[f"{kind}_xyz"].astype(np.float32)
        names = [str(s).split() for s in z[f"{kind}_names"]]
        base = np.array([BASES[kind].index(str(b)) for b in z[f"{kind}_base"]])
        w = np.zeros(xyz.shape[:2], np.float32)
        nxt = np.zeros(len(names), int)
        for t, ns in enumerate(names):
            for a, nm in enumerate(ns):
                w[t, a] = 0.0 if nm in ("P", "+P") else 1.0
            nxt[t] = ns.index("+P")
        out[kind] = dict(xyz=np.nan_to_num(xyz), names=names, base=base, pp=z[f"{kind}_pp"].astype(np.float32),
                         score_w=w, next_p=nxt, share=z[f"{kind}_share"])
    _LIB.clear()
    _LIB[key] = out
    return out


# ------------------------------------------------------------------------------------------------- fitting
class Density:
    """The normalised map on the detector's grid, sampled trilinearly at points in A (x y z, voxel 0 at 0)."""

    def __init__(self, v, sp, dev, ref: float = 1.0):
        self.t = torch.as_tensor(np.ascontiguousarray(v), dtype=torch.float32, device=dev)[None, None]
        self.sp = torch.as_tensor(np.asarray(sp, np.float32)[::-1].copy(), device=dev)     # x y z
        self.n = torch.as_tensor(np.array(v.shape[::-1], np.float32), device=dev)
        self.dev = dev
        self.ref = float(ref)

    def __call__(self, x):
        """x (..., 3) torch on dev -> (...)"""
        sh = x.shape[:-1]
        g = 2.0 * (x.reshape(1, -1, 1, 1, 3) / self.sp) / (self.n - 1).clamp_min(1) - 1.0
        return F.grid_sample(self.t, g, mode="bilinear", padding_mode="zeros", align_corners=True).reshape(sh)

    def atom_score(self, x):
        return (self(x) / self.ref).clamp(max=RHO_CAP) - RHO_LEVEL


def _axes(u):
    """Two unit vectors perpendicular to u (E, 3) and each other."""
    a = torch.where(u[:, :1].abs() < 0.9, torch.tensor([1.0, 0.0, 0.0], device=u.device, dtype=u.dtype),
                    torch.tensor([0.0, 1.0, 0.0], device=u.device, dtype=u.dtype))
    e1 = torch.cross(u, a.expand_as(u), dim=1)
    e1 = e1 / e1.norm(dim=1, keepdim=True).clamp_min(1e-9)
    return e1, torch.cross(u, e1, dim=1)


def _place(L, pp, a, u, e1, e2, phi):
    """Template atoms L (T, A, 3) (P at 0, next P on +x) on steps starting at a (E, 3) along u: (E, T, F, A, 3) for
    spins phi (F,): the template's own P on a, its x axis along u."""
    c, s = torch.cos(phi), torch.sin(phi)
    Lx, Ly, Lz = L[..., 0], L[..., 1], L[..., 2]                      # (T, A)
    p = Ly[None] * c[:, None, None] - Lz[None] * s[:, None, None]      # (F, T, A)
    q = Ly[None] * s[:, None, None] + Lz[None] * c[:, None, None]
    p, q = p.transpose(0, 1), q.transpose(0, 1)                       # (T, F, A)
    return (a[:, None, None, None, :] + Lx[None, :, None, :, None] * u[:, None, None, None, :]
            + p[None, ..., None] * e1[:, None, None, None, :] + q[None, ..., None] * e2[:, None, None, None, :])


@torch.no_grad()
def fit_steps(dens: Density, a_pos, b_pos, lib, pp_penalty=None, chunk=48, fixed_len=False):
    """Best nucleotide per step a -> b (residue i's P on a, residue i + 1's P toward b): for each kind and base the
    score (E, 2, 4), the conformer (E, 2, 4) and spin (E, 2, 4) reaching it. fixed_len: no P - P distance penalty
    (the 3' nucleotide's sampled next P)."""
    dev = dens.dev
    pp_penalty = PP_PENALTY if pp_penalty is None else pp_penalty
    E = len(a_pos)
    out_s = np.full((E, 2, 4), -1e9, np.float32)
    out_t = np.zeros((E, 2, 4), int)
    out_f = np.zeros((E, 2, 4), int)
    phi = torch.arange(N_SPIN, device=dev, dtype=torch.float32) * (2 * np.pi / N_SPIN)
    A = torch.as_tensor(np.asarray(a_pos, np.float32), device=dev)
    B = torch.as_tensor(np.asarray(b_pos, np.float32), device=dev)
    for k, kind in enumerate(("rna", "dna")):
        Lb = lib[kind]
        L = torch.as_tensor(Lb["xyz"], device=dev)
        W = torch.as_tensor(Lb["score_w"], device=dev)
        pp = torch.as_tensor(Lb["pp"], device=dev)
        base = Lb["base"]
        for i in range(0, E, chunk):
            a, b = A[i:i + chunk], B[i:i + chunk]
            d = (b - a).norm(dim=1)
            u = (b - a) / d[:, None].clamp_min(1e-6)
            e1, e2 = _axes(u)
            X = _place(L, pp, a, u, e1, e2, phi)                       # (e, T, F, A, 3)
            S = (dens.atom_score(X) * W[None, :, None, :]).sum(-1)     # (e, T, F)
            if not fixed_len:
                S = S - pp_penalty * (d[:, None, None] - pp[None, :, None]) ** 2
            best, arg = S.max(2)                                       # (e, T)
            best, arg = best.cpu().numpy(), arg.cpu().numpy()
            for bi in range(4):
                ts = np.flatnonzero(base == bi)
                if not len(ts):
                    continue
                j = best[:, ts].argmax(1)
                out_s[i:i + len(a), k, bi] = best[np.arange(len(a)), ts[j]]
                out_t[i:i + len(a), k, bi] = ts[j]
                out_f[i:i + len(a), k, bi] = arg[np.arange(len(a)), ts[j]]
    return out_s, out_t, out_f


def candidate_steps(pos):
    """Directed pairs (a, b) of P peaks STEP_MIN_A - STEP_MAX_A apart, both directions."""
    from scipy.spatial import cKDTree
    if len(pos) < 2:
        return np.zeros((0, 2), int)
    pr = cKDTree(pos).query_pairs(STEP_MAX_A, output_type="ndarray")
    if not len(pr):
        return np.zeros((0, 2), int)
    d = np.linalg.norm(pos[pr[:, 0]] - pos[pr[:, 1]], axis=1)
    pr = pr[d >= STEP_MIN_A]
    return np.concatenate([pr, pr[:, ::-1]])


def assemble(n, steps, w, w_min=None):
    """Greedy by score: succ / pred per node (-1 none); a step joins two strands' 3' and 5' ends, never a ring."""
    w_min = W_MIN if w_min is None else w_min
    succ = -np.ones(n, int)
    pred = -np.ones(n, int)
    root = np.arange(n)

    def find(x):
        while root[x] != x:
            root[x] = root[root[x]]
            x = root[x]
        return x
    used = -np.ones(n, int)                 # the step index of each node's successor link
    for e in np.argsort(-w):
        if w[e] < w_min:
            break
        a, b = steps[e]
        if succ[a] >= 0 or pred[b] >= 0:
            continue
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        succ[a], pred[b] = b, a
        used[a] = e
        root[rb] = ra
    return succ, pred, used


def strands(succ, pred):
    out = []
    for s in np.flatnonzero((pred < 0) & (succ >= 0)):
        ch = [int(s)]
        while succ[ch[-1]] >= 0:
            ch.append(int(succ[ch[-1]]))
        out.append(ch)
    return out


def _fib_dirs(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1 - 2 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def fit_ends(dens, pos, chains, lib, max_turn_deg=100.0):
    """The 3' nucleotide after each strand's last P: the step fit with the next P sampled on a sphere (within
    max_turn_deg of the strand's last step; every direction for a strand of one P): score (C, 2, 4), conformer, spin
    (C, 2, 4) and the virtual next P (C, 2, 4, 3) per kind and base."""
    C = len(chains)
    dirs = _fib_dirs(N_END_DIRS)
    out = (np.full((C, 2, 4), -1e9, np.float32), np.zeros((C, 2, 4), int), np.zeros((C, 2, 4), int),
           np.zeros((C, 2, 4, 3)))
    for c, ch in enumerate(chains):
        last = pos[ch[-1]]
        ok = np.ones(len(dirs), bool)
        if len(ch) > 1:
            v = (last - pos[ch[-2]]) / max(np.linalg.norm(last - pos[ch[-2]]), 1e-6)
            ok = dirs @ v >= np.cos(np.radians(max_turn_deg))
        for k, kind in enumerate(("rna", "dna")):
            b = last[None] + float(np.median(lib[kind]["pp"])) * dirs[ok]
            s, t, f = fit_steps(dens, np.repeat(last[None], len(b), 0), b, lib, fixed_len=True)
            for bi in range(4):
                j = int(np.argmax(s[:, k, bi]))
                out[0][c, k, bi], out[1][c, k, bi], out[2][c, k, bi] = s[j, k, bi], t[j, k, bi], f[j, k, bi]
                out[3][c, k, bi] = b[j]
    return out


CHI_DEG = 60.0              # each base turned about its glycosidic bond by up to this, in CHI_STEP steps
CHI_STEP = 10.0


@torch.no_grad()
def chi_refine(dens, items):
    """Bases turned about the C1' - N9 / N1 bond to their best density: items = [(names, xyz)] -> new xyz list and the
    score gain of each (base atoms after the glycosidic N)."""
    th = torch.as_tensor(np.radians(np.arange(-CHI_DEG, CHI_DEG + 1e-6, CHI_STEP)), dtype=torch.float32, device=dens.dev)
    M = 12
    n = len(items)
    V = np.zeros((n, M, 3), np.float32)
    msk = np.zeros((n, M), np.float32)
    O = np.zeros((n, 3), np.float32)
    K = np.zeros((n, 3), np.float32)
    sl = []
    for j, (nm, X) in enumerate(items):
        c1 = nm.index("C1'")
        g = nm.index("N9") if "N9" in nm else nm.index("N1")
        b = list(range(g + 1, len(nm)))[:M]
        O[j], K[j] = X[c1], (X[g] - X[c1]) / max(np.linalg.norm(X[g] - X[c1]), 1e-6)
        V[j, :len(b)] = X[b] - X[c1]
        msk[j, :len(b)] = 1.0
        sl.append(b)
    t = lambda a: torch.as_tensor(a, device=dens.dev)                    # noqa: E731
    Vt, Kt, Ot, Mt = t(V), t(K), t(O), t(msk)
    c, s_ = torch.cos(th)[None, :, None, None], torch.sin(th)[None, :, None, None]
    k = Kt[:, None, None, :]
    v = Vt[:, None]
    R = v * c + torch.cross(k.expand_as(v), v, dim=-1) * s_ + k * (v * k).sum(-1, keepdim=True) * (1 - c)
    P = Ot[:, None, None, :] + R                                         # (n, T, M, 3)
    S = (dens.atom_score(P) * Mt[:, None, :]).sum(-1)                    # (n, T)
    j0 = int(np.argmin(np.abs(np.arange(-CHI_DEG, CHI_DEG + 1e-6, CHI_STEP))))
    best, arg = S.max(1)
    gain = (best - S[:, j0]).cpu().numpy()
    Pn = P[torch.arange(n, device=dens.dev), arg].cpu().numpy()
    out = []
    for j, (nm, X) in enumerate(items):
        Y = X.copy()
        Y[sl[j]] = Pn[j, :len(sl[j])]
        out.append(Y)
    return out, gain


PAIR_EPS = 0.1              # base pairs: weight of a pair other than A-U / A-T, G-C, G-U (1: pairs not used)
PAIR_C1_A = (9.6, 11.4)     # C1' - C1' distance of a Watson-Crick / wobble pair
PAIR_CEN_A = 6.5            # ... and base centroids at most this far apart (bases facing each other)
COMPLEMENT = np.array([[0, 0, 0, 1], [0, 0, 1, 1], [0, 1, 0, 0], [1, 1, 0, 0]], float)   # A G C U x A G C U


def base_pairs(placed_atoms, lp):
    """Mutually nearest nucleotides whose C1' atoms are PAIR_C1_A apart and base centroids within PAIR_CEN_A, both of
    the most likely base: [((c, i), (c', i'))]."""
    from scipy.spatial import cKDTree
    keys, c1, cen = [], [], []
    for c, per in enumerate(placed_atoms):
        for i, res4 in enumerate(per):
            nm, X = res4[int(np.argmax(lp[c][i]))][0]
            j = nm.index("C1'")
            keys.append((c, i))
            c1.append(X[j])
            cen.append(X[j + 1:].mean(0))
    if len(keys) < 2:
        return []
    c1, cen = np.array(c1), np.array(cen)
    d, nb = cKDTree(cen).query(cen, k=2)
    out = []
    for a in range(len(keys)):
        b = int(nb[a, 1])
        if b < a or int(nb[b, 1]) != a or d[a, 1] > PAIR_CEN_A or keys[a][0] == keys[b][0] and abs(keys[a][1] - keys[b][1]) < 3:
            continue
        dc = np.linalg.norm(c1[a] - c1[b])
        if PAIR_C1_A[0] <= dc <= PAIR_C1_A[1]:
            out.append((keys[a], keys[b]))
    return out


def pair_posteriors(lp, pairs):
    """Each paired nucleotide's base log-probabilities given its partner's: p(a) ~ p(a) sum_b p'(b) M(a, b), M = 1 for
    A-U, G-C, G-U and PAIR_EPS otherwise."""
    M = COMPLEMENT + PAIR_EPS * (1 - COMPLEMENT)
    out = [x.copy() for x in lp]
    for (c, i), (c2, i2) in pairs:
        pa, pb = np.exp(lp[c][i]), np.exp(lp[c2][i2])
        qa, qb = pa * (M @ pb), pb * (M.T @ pa)
        out[c][i] = np.log(qa / qa.sum())
        out[c2][i2] = np.log(qb / qb.sum())
    return out


def _atoms(lib, kind, t, a, b, spin):
    """The atoms of conformer t placed on a -> b at spin index: names, (A, 3)."""
    L = lib[kind]
    names = L["names"][t]
    n = len(names)
    xyz = torch.as_tensor(L["xyz"][t:t + 1, :n], dtype=torch.float64)
    a_t = torch.as_tensor(np.asarray(a, np.float64)[None])
    d = torch.as_tensor(np.asarray(b, np.float64) - np.asarray(a, np.float64))[None]
    u = d / d.norm(dim=1, keepdim=True)
    e1, e2 = _axes(u)
    phi = torch.tensor([spin * 2 * np.pi / N_SPIN], dtype=torch.float64)
    X = _place(xyz, None, a_t, u, e1, e2, phi)[0, 0, 0].numpy()
    keep = [i for i, nm in enumerate(names) if nm != "+P"]
    return [names[i] for i in keep], X[keep]


# ------------------------------------------------------------------------------------------------- register
def na_sequences(seqs: dict | None) -> dict:
    """{name: (kind, sequence)} of the given {name: sequence} or {name: (kind, sequence)} holding nucleic acid."""
    from .sample import guess_kind
    out = {}
    for k, v in (seqs or {}).items():
        kind, s = v if isinstance(v, tuple) else (None, v)
        s = "".join(str(s).split()).upper()
        kind = kind or guess_kind(s)
        if kind in ("rna", "dna") and s:
            out[k] = (kind, s)
    return out


def register(lp, kind_of_chain, seqs, kind_bias):
    """Each strand (lp: (n, 4) log base probabilities) slid along each sequence: (name, offset, llr, margin) or None.
    kind_bias[c]: log-odds of the strand being its fitted kind (a sequence of the other kind pays it)."""
    out = []
    enc = {k: (kd, np.array([LETTER.get(ch, -1) for ch in s])) for k, (kd, s) in seqs.items()}
    for c, L in enumerate(lp):
        n = len(L)
        if n < REG_MIN_LEN:
            out.append(None)
            continue
        hits = []
        for name, (kd, idx) in enc.items():
            if len(idx) < n:
                continue
            Lu = np.concatenate([L, np.full((n, 1), np.log(0.25))], 1)          # unknown letters: uniform
            win = np.lib.stride_tricks.sliding_window_view(np.where(idx < 0, 4, idx), n)   # (O, n)
            llr = Lu[np.arange(n)[None], win].sum(1) - n * np.log(0.25)
            if kd != kind_of_chain[c]:
                llr = llr - kind_bias[c]
            hits += [(float(x), name, o) for o, x in enumerate(llr)]
        if not hits:
            out.append(None)
            continue
        hits.sort(reverse=True)
        best = hits[0]
        rest = np.array([h[0] for h in hits[1:]])
        # margin = log odds of this place against every other place together (a register one off is wrong too)
        margin = best[0] - (float(np.logaddexp.reduce(rest)) if len(rest) else best[0] - 99)
        out.append(dict(name=best[1], offset=best[2], llr=best[0], margin=margin, places=len(hits)))
    return out


def registered(rg) -> bool:
    """A strand's best place is used when it beats a strand from none of the sequences (llr against uniform bases
    above ln(number of places) + REG_T_MIN: chance's best of that many places) and every other place (REG_M_MIN)."""
    return rg["llr"] >= np.log(max(rg.get("places", 1), 1)) + REG_T_MIN and rg["margin"] >= REG_M_MIN


# ------------------------------------------------------------------------------------------------- the whole step
def build_na(v, sp, pp, dev, seqs=None, chain_start=0, used_chains=(), log=print, p_thr=None, keep=None):
    """Nucleic acid from the detector's normalised map v and P heat map pp (both on its grid, spacing sp): dict(model
    (modelval.Model, A, voxel 0 at 0, or None), rows, stats, p (the P peaks used), strands). keep: positions (N, 3) A
    -> bool, the P peaks used (structor.Region.inside: the others are counted in stats p_masked_out)."""
    from .structor_trace import chain_label
    t0 = time.perf_counter()
    p_thr = P_THR if p_thr is None else p_thr
    lib = load_library()
    pos, psc = p_peaks(pp, sp, thr=p_thr)
    stats = {}
    if keep is not None:
        k = np.asarray(keep(pos), bool) if len(pos) else np.zeros(0, bool)
        stats["p_masked_out"] = int((~k).sum())
        pos, psc = pos[k], psc[k]
    stats["p_peaks"] = int(len(pos))
    if len(pos) < 2:
        return dict(model=None, rows=[], stats=dict(stats, nucleotides=0), p=pos, strands=[])
    dens0 = Density(v, sp, dev)
    ref = float(np.median(dens0(torch.as_tensor(pos, dtype=torch.float32, device=dev)).cpu().numpy()))
    dens = Density(v, sp, dev, ref=max(ref, 1e-3))
    steps = candidate_steps(pos)
    s, t, f = fit_steps(dens, pos[steps[:, 0]], pos[steps[:, 1]], lib)
    w = s.max((1, 2))
    succ, pred, used = assemble(len(pos), steps, w)
    chains = strands(succ, pred)
    n_long = len(chains)
    if SINGLES:                             # P peaks in no strand: a nucleotide each, every direction tried
        inside = {i for ch in chains for i in ch}
        chains += [[i] for i in range(len(pos)) if i not in inside]
    if not chains:
        return dict(model=None, rows=[], stats=dict(stats, nucleotides=0), p=pos, strands=[])
    s = s - PUR_BIAS * PURINE[None, None, :]                            # (calibrated on the validation maps)
    es, et, ef, eb = fit_ends(dens, pos, chains, lib)
    es = es - PUR_BIAS * PURINE[None, None, :]
    # each strand: kind (steps + its 3' nucleotide), base log-probabilities
    ksum = np.array([[s[used[ch[:-1]], k].max(1).sum() + es[c, k].max() for k in (0, 1)] for c, ch in enumerate(chains)])
    kinds = ["rna" if ks[0] >= ks[1] else "dna" for ks in ksum]
    nseq = na_sequences(seqs)
    given = {kd for kd, _ in nseq.values()}
    if len(given) == 1:                     # the sample holds one kind: every strand is it (the fit alone called a
        kinds = [next(iter(given))] * len(chains)       # nucleosome's DNA RNA: the RNA conformers have one atom more)
    kidx = [0 if kd == "rna" else 1 for kd in kinds]
    med = [float(np.median(s[used[ch[:-1]], kidx[c]].max(1))) if len(ch) > 1 else 0.0 for c, ch in enumerate(chains)]
    has_end = [bool(es[c, kidx[c]].max() >= (END_MIN_FRAC * med[c] if len(ch) > 1 else SINGLE_MIN))
               for c, ch in enumerate(chains)]
    keep = [c for c, ch in enumerate(chains) if len(ch) > 1 or has_end[c]]
    chains, kinds, kidx, has_end, ksum = ([chains[c] for c in keep], [kinds[c] for c in keep], [kidx[c] for c in keep],
                                          [has_end[c] for c in keep], ksum[keep])
    es, et, ef, eb = es[keep], et[keep], ef[keep], eb[keep]
    stats.update(steps_tried=int(len(steps)), strands=n_long, single_nucleotides=len(chains) - n_long, p_ref=round(ref, 4))
    # every nucleotide with each of the four bases (its own conformer and spin), the base turned about the glycosidic
    # bond to its best place (CHI_DEG): atoms and scores
    placed_atoms, lp = [], []
    for c, ch in enumerate(chains):
        kk = kidx[c]
        per = []
        for i in range(len(ch) - 1 + int(has_end[c])):
            if i < len(ch) - 1:
                e = used[ch[i]]
                sc, tt, ff = s[e, kk], t[e, kk], f[e, kk]
                per.append([(_atoms(lib, kinds[c], int(tt[bi]), pos[ch[i]], pos[ch[i + 1]], int(ff[bi])), sc[bi])
                            for bi in range(4)])
            else:
                sc, tt, ff = es[c, kk], et[c, kk], ef[c, kk]
                per.append([(_atoms(lib, kinds[c], int(tt[bi]), pos[ch[-1]], eb[c, kk, bi], int(ff[bi])), sc[bi])
                            for bi in range(4)])
        placed_atoms.append(per)
    flat = [x for per in placed_atoms for res4 in per for x in res4]
    if CHI_DEG > 0 and flat:
        newX, gain = chi_refine(dens, [x[0] for x in flat])
        k = 0
        for per in placed_atoms:
            for res4 in per:
                for bi in range(4):
                    (nm, _), sc0 = res4[bi]
                    res4[bi] = ((nm, newX[k]), sc0 + gain[k])
                    k += 1
    for c, per in enumerate(placed_atoms):
        sc = np.array([[x[1] for x in res4] for res4 in per]).reshape(-1, 4)
        z = sc / TAU
        lp.append(z - z.max(1, keepdims=True) - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)))
    pairs = base_pairs(placed_atoms, lp)
    if PAIR_EPS < 1 and pairs:
        lp = pair_posteriors(lp, pairs)
    stats["base_pairs"] = len(pairs)
    regs = register(lp, kinds, nseq, np.abs(ksum[:, 0] - ksum[:, 1]) / TAU) if nseq else [None] * len(chains)
    names, xyz, resn, chn, num, bf, rows = [], [], [], [], [], [], []
    used_ch = set(map(str, used_chains))
    k_lab = chain_start
    placed = 0
    for c, ch in enumerate(chains):
        rg = regs[c]
        if rg is not None and not registered(rg):
            rg = None
        kind = nseq[rg["name"]][0] if rg is not None else kinds[c]
        kk = 0 if kind == "rna" else 1
        while chain_label(k_lab) in used_ch:
            k_lab += 1
        lab = chain_label(k_lab)
        used_ch.add(lab)
        n_res = len(ch) - 1 + int(has_end[c])
        for i in range(n_res):
            sc = np.array([x[1] for x in placed_atoms[c][i]])
            if rg is not None:
                letter = nseq[rg["name"]][1][rg["offset"] + i]
                bi = LETTER.get(letter, int(np.argmax(lp[c][i])))
                rn_seq = ("U" if letter == "T" else letter) if kind == "rna" else "D" + ("T" if letter == "U" else letter)
                named_by = "sequence"
            else:
                bi = int(np.argmax(lp[c][i]))
                named_by = "base fit guess"
            if kind == kinds[c]:
                nm, X = placed_atoms[c][i][bi][0]
            elif i < len(ch) - 1:                  # (a sequence of the other kind: that kind's conformer, base not turned)
                e = used[ch[i]]
                nm, X = _atoms(lib, kind, int(t[e, kk, bi]), pos[ch[i]], pos[ch[i + 1]], int(f[e, kk, bi]))
            else:
                nm, X = _atoms(lib, kind, int(et[c, kk, bi]), pos[ch[-1]], eb[c, kk, bi], int(ef[c, kk, bi]))
            rn = BASES[kind][bi] if rg is None else rn_seq
            if rg is not None and rn not in BASES[kind]:
                rn = BASES[kind][bi]
            resnum = (rg["offset"] + i + 1) if rg is not None else i + 1
            pr = np.exp(lp[c][i])
            names += nm
            xyz.append(X)
            resn += [rn] * len(nm)
            chn += [lab] * len(nm)
            num += [str(resnum)] * len(nm)
            bf += [100.0 * float(psc[ch[i]])] * len(nm)
            rows.append(dict(chain=lab, number=int(resnum), residue=rn, kind=kind, named_by=named_by,
                             entity=rg["name"] if rg is not None else "", detector_score=round(float(psc[ch[i]]), 4),
                             fit_score=round(float(sc[bi]), 3), purine_probability=round(float(pr[PURINE].sum()), 4),
                             type_probability=round(float(pr[bi]), 4)))
            placed += int(rg is not None)
        k_lab += 1
    from . import modelval as mv
    X = np.concatenate(xyz) if xyz else np.zeros((0, 3))
    m = mv.Model(xyz=X, element=np.array([nm[0] for nm in names], str), b=np.array(bf), occ=np.ones(len(names)),
                 name=np.array(names, str), resname=np.array(resn, str), chain=np.array(chn, str),
                 resseq=np.array(num, str), het=np.zeros(len(names), bool))
    seq_len = sum(len(sq) for _, sq in nseq.values())
    stats.update(nucleotides=len(rows), rna=int(sum(r["kind"] == "rna" for r in rows)),
                 dna=int(sum(r["kind"] == "dna" for r in rows)), strands_registered=int(sum(1 for rg in regs if rg is not None and registered(rg))),
                 nucleotides_placed=placed, sequence_nucleotides=seq_len or None,
                 three_prime_ends=int(sum(has_end)), seconds=round(time.perf_counter() - t0, 2))
    return dict(model=m, rows=rows, stats=stats, p=pos, p_score=psc, strands=chains, kinds=kinds, regs=regs)


def drop_protein_on_na(m, na_model, d=CA_ON_NA_A):
    """The protein model without residues whose C-alpha lies within d A of a nucleic-acid atom: (model, residue keys
    dropped)."""
    from scipy.spatial import cKDTree
    from . import modelval as mv
    if m is None or not len(m) or na_model is None or not len(na_model):
        return m, set()
    ca = np.flatnonzero(np.asarray(m.name) == "CA")
    hit = np.isfinite(cKDTree(na_model.xyz).query(m.xyz[ca], distance_upper_bound=d)[0])
    bad = {(str(m.chain[i]), str(m.resseq[i])) for i in ca[hit]}
    if not bad:
        return m, bad
    key = np.array([(str(c), str(r)) in bad for c, r in zip(m.chain, m.resseq)])
    return mv.subset(m, np.flatnonzero(~key)), bad


def add_to(r: dict, vol, apix: float, W, dev, seqs=None, log=print, on_stage=None, p_thr=None, region=None) -> dict:
    """structor.build's hook, after the protein trace and before the refinement: the nucleic acid built from the same
    map, protein residues on it removed, merged into r["built"]; r["nucleic"] = its stats, r["rows"] extended.
    region: structor.Region - P peaks outside it dropped, detector tiles outside it not run (as for the C-alphas)."""
    from . import structor_nets as sn
    from .modelzone import cat_models
    t0 = time.perf_counter()
    p_thr = P_THR if p_thr is None else p_thr
    v, sp = sn.prepare(np.asarray(vol, np.float32), (apix, apix, apix), dev)
    pr = probs(v, W.detector, dev, W.settings["halo"], skip=sn.SKIP,
               keep=region.tiles(v.shape, sp) if region is not None else None)
    t_det = time.perf_counter() - t0
    built = r.get("built")
    used = set(map(str, np.asarray(built.chain))) if built is not None and len(built) else set()
    na = build_na(v, sp, pr[1], dev, seqs=seqs, used_chains=used, log=log, p_thr=p_thr,
                  keep=region.inside if region is not None else None)
    del v, pr
    st = dict(na["stats"])
    st["detector_seconds"] = round(t_det, 2)
    if na["model"] is not None and len(na["model"]):
        prot, bad = drop_protein_on_na(built, na["model"])
        st["protein_residues_removed"] = len(bad)
        if bad:
            r["rows"] = [x for x in r["rows"] if (str(x["chain"]), str(x["number"])) not in bad]
        r["built"] = cat_models([prot, na["model"]]) if prot is not None and len(prot) else na["model"]
        r["rows"] = list(r["rows"]) + [dict(x, kind=x["kind"]) for x in na["rows"]]
        if on_stage is not None:
            on_stage("built", r["built"], None)
    log(f"[structor] nucleic acid: {st['p_peaks']:,} P peaks (>= {p_thr}"
        + (f"; {st['p_masked_out']:,} outside the mask removed" if "p_masked_out" in st else "") + "), "
        f"{st.get('nucleotides', 0):,} nucleotides in "
        f"{st.get('strands', 0)} strands ({st.get('rna', 0)} RNA, {st.get('dna', 0)} DNA)"
        + (f", {st['nucleotides_placed']:,} placed in the sequences" if st.get("sequence_nucleotides") else "")
        + (f"; {st['protein_residues_removed']} protein residues on it removed" if st.get("protein_residues_removed") else "")
        + f" ({time.perf_counter() - t0:.1f} s)")
    r["nucleic"] = st
    r["nucleic_detail"] = na
    return r


def sample_na_sequences(project, components: str = "", comps: list | None = None) -> dict:
    """{name: (kind, sequence)} of the sample's RNA / DNA components with a sequence (the names given, else all);
    comps: such components given instead (structor.sample_sequences' rule)."""
    from . import sample as sm
    if comps is None:
        smp = sm.read(project)
        comps = list(smp.get("components") or [])
        if str(components).strip():
            comps = sm.components_of(smp, str(components))
    out = {}
    for k, c in enumerate(comps):
        if not c or not c.get("sequence"):
            continue
        q = "".join(str(c["sequence"]).split()).upper()
        kind = c.get("kind") if c.get("kind") in ("rna", "dna", "protein", "other") else sm.guess_kind(q)
        if kind not in ("rna", "dna"):
            continue
        name = str(c.get("name") or c.get("chains") or f"component {k + 1}")
        while name in out:
            name += "'"
        out[name] = (kind, q)
    return out
