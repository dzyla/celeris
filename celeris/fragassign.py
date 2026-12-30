# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EXPERIMENTAL - order "assign" of fragfit (Model from sequence): every fragment's candidate placements scored by how
well the density follows its sequence residue by residue, then one set of placements chosen for all fragments at once.
On the six EMDB pairs and the two maps of docs/model-from-sequence.md it places no more fragments right than order
joint (the default); see "Sequence-aware assignment" there.

    fa.assign(pool, frs, z_min, gap_min, log)          # pool: fragfit.Pool after the first searches
    reg = fa.registration(tg, f, c)                    # one candidate's registration features (cached on c)

A shape search cannot tell two subunits of the same fold apart: paralogous helix bundles fit each other's density at
the search resolution about equally (a 26-subunit complex at 3.6 A: 8 of 27 fragments placed on other subunits). What
differs is the sequence. Three parts, one choice:

1. Registration (`registration`). The candidate is refined at the map's resolution (rigid, correlation in the model
   map's envelope: modelfit.Level), then each run of WINDOW residues on its own with small moves (a prediction that
   differs from the complex sits 2 - 5 A off as a whole); windows of fewer than WINDOW_MIN residues are joined to their
   neighbour. Per residue, the density along the side chain (the model's atoms beyond CB with their bond midpoints;
   for Gly / Ala, which have none, two probe points 2.5 and 3.5 A from CA along the ideal CB direction) is divided by
   the fragment's median backbone density (N, CA, C) and compared with the residue's size (heavy atoms beyond CB: Gly /
   Ala 0, Ser 1, ..., Trp 9; `SIDE_ATOMS`). A same-fold placement on another subunit also puts the fragment's buried,
   large residues into density, so the density and the size are each regressed on the residue's burial in the
   fragment itself (C-alphas within 10 A of the side chain's start) and on its backbone density, and r is the partial
   correlation of the residuals. Neighbouring residues share a window's fit and their density, and the burial is only
   taken out linearly, so atanh(r) sqrt(n - 5) is not N(0, 1) away from the right place; the registration z is
   measured against the candidate's own null (`shift_null`): the same densities with the sizes permuted NULL_SHIFTS
   times among residues of the same burial quantile (NULL_STRATA), so the fold's burial-size association stays and only
   the register goes; z = (atanh r - mean) / sd of the permuted values (fragments of NULL_MIN residues or more). Also
   kept (diagnostics): the Fisher z, the rigid fit's registration, the correlation at the map's resolution (cc_hi) and,
   for the placements only, the side-chain Q minus the Q expected at the map's resolution.
2. Score. S = z + W_REG x z_reg (z the search's: refined correlation above the per-rotation scores' median, in their
   MAD) where the map resolves side chains (res <= REG_RES_A) and the fragment has REG_MIN_RES residues; else S = z.
   A candidate is eligible at z >= z_min, S >= z_min and in density (fragfit.IN_DENSITY_SHARE); no hard registration
   limit (REG_MIN, REG_AMBIG off: they lost right placements).
3. Assignment (`Choice`, `confident`). Binary x_c over eligible candidates; maximise sum (S_c - z_min) x_c - a
   placement at the threshold adds nothing (W_EPS), so placing more fragments is not rewarded beyond their evidence -
   subject to: at most `copies` placements per fragment; no two overlapping placements (C-alphas within
   CLASH_A, share > MAX_OVERLAP); chain connectivity - for a component of one copy, two placed fragments with no
   placed fragment between them in the sequence must be joinable by the residues between (their ends within
   `reach(n)`: 3.8 A per residue + LINK_SLACK_A); for components of several copies, pairing variables between the
   candidates of two sequence-neighbour fragments within reach, each candidate paired at most once and every placed
   one paired once the neighbour is placed in all its copies (a matching: two copies cannot lean on one neighbour).
   Solved by scipy.optimize.milp (HiGHS); its status is checked, and a greedy fallback (by weight, the same
   constraints with the pairing checked by a bipartite matching) runs only on a solver error, said in the log.
   Confidence of a pick = the drop of the optimum when it is forbidden; where that changes other picks too and the drop
   is under gap_min, the least confident pick is forbidden and the set solved again (a swap - fragment A moved to its
   weaker site so that B takes A's best - shows a small drop for both). Each pick also needs gap_min over its
   fragment's best rival site (`_gap`: sites no other placement holds, eligible or not).

Then fragments whose candidates are all taken (and whose best reached z_min - AGAIN_Z) are searched again in the map
with the placements taken out (Pool.top) and the choice repeated with the earlier placements fixed (at most `rounds`);
small fragments are searched next to placed neighbours (fragfit.link_rescue, a candidate needing S >= z_link +
LINK_REG_MARGIN where registered) and every placement refined together (fragfit.joint_refine), as in order joint.
Known gaps: components of several copies are linked only between consecutive fragments (an unplaced middle fragment
leaves the two outer ones unlinked); the candidates of later rounds are refined in the full map, not the masked one.
"""
from __future__ import annotations

import math
import re

import numpy as np
import torch

from . import fragfit as ff
from . import modelfit as mf

# side-chain heavy atoms beyond CB (the residue's size for the registration test)
SIDE_ATOMS = dict(G=0, A=0, S=1, C=1, P=2, T=2, V=2, D=3, N=3, I=3, L=3, M=3, E=4, Q=4, K=4, H=5, F=6, R=6, Y=7, W=9)
PROBES_A = (2.5, 3.5)    # Gly / Ala: density probed this far from CA along the ideal CB direction
BURIAL_A = 10.0          # burial: the fragment's own C-alphas within this of the side chain's start
KEEP = 24                # candidates kept per search (fragfit.search's refined distinct peaks)
W_REG = 1.0              # S = z + W_REG x z_reg
REG_MIN = None           # eligible only at this registration z (where measured); None: no limit of its own
LINK_REG_MARGIN = 0.0    # a link search's candidate needs z + W_REG z_reg >= z_link + this (2 was tried with other
                         # changes; wrong link placements on the 26-subunit complex read z 3.4 - 4.5, z_reg -1.0 to 0)
REG_RES_A = 4.6          # registration measured in maps at least this fine (side chains resolved)
REG_MIN_RES = 20         # ... and for fragments of at least this many residues with a full backbone
REG_Z_FLOOR = 3.0        # registration computed for candidates (and rivals in the gap) from this z
LINK_SLACK_A = 10.0      # connectivity: two fragments' ends within 3.8 A per residue between + this (both ends'
                         # placement errors; fragfit's own links pair at + 4 A)
REFINE_STEPS = 40        # the candidate's refinement at the map's resolution
WINDOW = 15              # ... then each run of this many residues refined on its own (rigid, small moves) before the
                         # side chains are read: a right placement 2 - 5 A off as a whole (a prediction that differs
                         # from the complex) put its side chains next to their density (0: off)
WINDOW_MIN = 8           # a window of fewer residues is joined to its neighbour
NULL_SHIFTS = 40         # the registration's null: this many permutations of the sizes within burial strata ...
NULL_STRATA = 4          # ... of this many burial quantiles (shift_null)
NULL_MIN = 20            # ... for fragments of at least this many residues
WINDOW_STEPS = 30
WINDOW_LR = 0.03         # x the resolution: the windows' first step (A at their surface)
MILP_SECONDS = 60.0
W_EPS = 1e-3             # the weight of a placement at exactly z_min (S - z_min + this)
GAP_ALL = False          # the gap against every other site of the fragment, also those other fragments hold (off: on
                         # the 26-subunit complex: 16 placements within 10 A and 8 elsewhere vs 17 and 6 without)
AMBIG_DZ = 1.0           # a candidate is ambiguous by shape when AMBIG_N other sites of its fragment (beyond its other
AMBIG_N = 2              # copies) score within AMBIG_DZ of its search z; it then needs z_reg >= REG_AMBIG where the
REG_AMBIG = None         # registration is measurable; None: off (2.0 on the 26-subunit complex: 16 within 10 A and 7
                         # elsewhere, a right one lost, the wrong ones mostly unambiguous by this test)
AGAIN_ALL = False        # search again every fragment with copies left whose best reached z_min - AGAIN_Z, not only
                         # those whose candidates are all taken (on: 17 within 10 A, 8 elsewhere, 18 more searches)
AGAIN_Z = 1.0            # a fragment whose candidates are all taken is searched again only when its best one reached
                         # z_min - this (fewer searches again: the 26-subunit complex's assignment 1200 s, not 3970)


def _quiet(*a, **k):
    pass


# ------------------------------------------------------------------------------------------------- residue tables
def residue_table(f: dict) -> dict:
    """Per residue of a prepared fragment (fragfit.prepare): N / CA / C rows, side-chain points beyond CB (atoms and
    bond midpoints, else probes along the ideal CB direction) in the fragment's frame (about its centroid), the size and
    the burial. Cached on f."""
    if "rtab" in f:
        return f["rtab"]
    from . import fragments as fg
    from .restraints import COV
    m = f["model"]
    y = np.asarray(f["y"], np.float64)
    an = np.asarray(m.name).astype(str)
    el = np.asarray(m.element).astype(str)
    rows = fg.residues(m)
    bb, pts, owner, kind, size, num, letters, cb0, rrows = [], [], [], [], [], [], [], [], []
    for r in rows:
        idx = np.asarray(r["rows"])
        names = an[idx]
        got = {a: idx[names == a][0] for a in ("N", "CA", "C") if (names == a).any()}
        if len(got) < 3 or r["letter"] not in SIDE_ATOMS:
            continue
        k = len(bb)
        n_, ca, c_ = (y[got[a]] for a in ("N", "CA", "C"))
        b, c = ca - n_, c_ - ca
        a = np.cross(b, c)
        cb = -0.58273431 * a + 0.56802827 * b - 0.54067466 * c + ca          # the ideal CB (Engh & Huber)
        u = (cb - ca) / max(np.linalg.norm(cb - ca), 1e-6)
        side = idx[~np.isin(names, ("N", "CA", "C", "O", "OXT", "CB")) & ~np.isin(el[idx], ("H", "D"))]
        if r["letter"] in ("G", "A") or not len(side):
            P = np.stack([ca + d * u for d in PROBES_A])
            kd = 0
        else:
            cbr = idx[names == "CB"]
            chain_atoms = np.r_[cbr, side]
            Q = y[chain_atoms]
            d = np.linalg.norm(Q[:, None] - Q[None], axis=2)
            cov = np.array([COV.get(e, 0.76) for e in el[chain_atoms]])
            i, j = np.nonzero(np.triu((d < cov[:, None] + cov[None] + 0.45) & (d > 0.4), 1))
            P = np.concatenate([y[side], (Q[i] + Q[j]) / 2]) if len(i) else y[side]
            kd = 1
        pts.append(P)
        owner.append(np.full(len(P), k))
        kind.append(kd)
        bb.append([got["N"], got["CA"], got["C"]])
        rrows.append(idx)
        size.append(SIDE_ATOMS[r["letter"]])
        num.append(int(re.match(r"-?\d+", str(r["num"]).strip()).group(0)))
        letters.append(r["letter"])
        cb0.append(ca + 1.53 * u)
    out = dict(n=len(bb))
    if not bb:
        f["rtab"] = out
        return out
    cb0 = np.asarray(cb0)
    ca_all = np.asarray(f["ca"])
    from scipy.spatial import cKDTree
    burial = np.array([len(x) for x in cKDTree(ca_all).query_ball_point(cb0, BURIAL_A)], np.float64)
    num = np.asarray(num)
    win, w, start = np.zeros(len(num), int), 0, 0             # windows: WINDOW residues, cut at sequence gaps
    for i in range(1, len(num)):
        if num[i] - num[i - 1] > 1 or (WINDOW and i - start >= WINDOW):
            w, start = w + 1, i
        win[i] = w
    win = _merge_small(win, WINDOW_MIN, np.r_[0, np.cumsum(np.diff(num) > 1)])
    out.update(bb=np.asarray(bb, int), pts=np.concatenate(pts), owner=np.concatenate(owner), kind=np.asarray(kind),
               size=np.asarray(size, np.float64), num=num, letters="".join(letters), burial=burial, win=win,
               rows=rrows)
    f["rtab"] = out
    return out


def _merge_small(win: np.ndarray, least: int, run=None) -> np.ndarray:
    """Windows of fewer than `least` residues joined to a neighbouring window - of the same contiguous run (run: the run
    of each residue) where there is one, else the one before (the first: after) - renumbered: a 1 - 3-residue remainder
    refined on its own would fit its side chains to whatever density is there."""
    win = np.asarray(win).copy()
    run = np.zeros(len(win), int) if run is None else np.asarray(run)
    while True:
        ids, counts = np.unique(win, return_counts=True)
        small = [w for w, c in zip(ids, counts) if c < least]
        if not small or len(ids) == 1:
            break
        w = small[0]
        k = int(np.flatnonzero(ids == w)[0])
        r = run[win == w][0]
        near = [ids[j] for j in (k - 1, k + 1) if 0 <= j < len(ids)]
        same = [x for x in near if (run[win == x] == r).any()]
        win[win == w] = (same or near)[0]
    return np.unique(win, return_inverse=True)[1]


# ------------------------------------------------------------------------------------------------- registration
def _sample(L: mf.Level, pts_a: torch.Tensor) -> torch.Tensor:
    """The level's map at points (A about the centre voxel)."""
    g = ((pts_a / L.a + L.N // 2 + 0.5) / L.N * 2 - 1).reshape(1, 1, 1, -1, 3)
    return torch.nn.functional.grid_sample(L.V5, g.float(), align_corners=False).reshape(-1)


def _partial_z(o: np.ndarray, e: np.ndarray, X: np.ndarray) -> tuple:
    """(partial correlation of o and e given the columns of X (with a constant), its Fisher z)."""
    ok = np.isfinite(o) & np.isfinite(e) & np.all(np.isfinite(X), axis=1)
    o, e, X = o[ok], e[ok], X[ok]
    n = len(o)
    A = np.column_stack([np.ones(n), X])
    if n < A.shape[1] + 5 or np.std(e) < 1e-9 or np.std(o) < 1e-12:
        return float("nan"), float("nan")
    ro = o - A @ np.linalg.lstsq(A, o, rcond=None)[0]
    re = e - A @ np.linalg.lstsq(A, e, rcond=None)[0]
    den = float(np.sqrt((ro ** 2).sum()) * np.sqrt((re ** 2).sum()))
    if den <= 0:
        return float("nan"), float("nan")
    r = float(np.clip((ro * re).sum() / den, -0.999, 0.999))
    return r, float(math.atanh(r) * math.sqrt(max(1, n - X.shape[1] - 3)))     # (k controls: n - k - 3)


def shift_null(o: np.ndarray, e: np.ndarray, X: np.ndarray, n_null: int = 0, seed: int = 0) -> tuple:
    """The registration against its own empirical null: the partial correlation of o with the sizes e permuted among
    residues of the same burial stratum (NULL_STRATA quantiles of X[:, 0], the fragment's own burial), the same
    densities and controls - the sequence out of register while the fold's burial-size association (also its non-linear
    part) stays. Returns (z = (atanh r0 - mean) / sd of the n_null permuted atanh r, r0, null mean r, null sd); NaN
    under NULL_MIN residues."""
    n_null = n_null or NULL_SHIFTS
    n = len(e)
    r0, _ = _partial_z(o, e, X)
    if n < NULL_MIN or not np.isfinite(r0):
        return float("nan"), r0, float("nan"), float("nan")
    q = np.quantile(X[:, 0], np.linspace(0, 1, NULL_STRATA + 1)[1:-1]) if X.shape[1] else []
    strata = np.searchsorted(q, X[:, 0], side="right") if X.shape[1] else np.zeros(n, int)
    rng = np.random.default_rng(seed + n)
    a = []
    for _ in range(n_null):
        e2 = e.copy()
        for s_ in np.unique(strata):
            idx = np.flatnonzero(strata == s_)
            e2[idx] = e[rng.permutation(idx)]
        r = _partial_z(o, e2, X)[0]
        if np.isfinite(r):
            a.append(math.atanh(r))
    a = np.asarray(a)
    if len(a) < n_null // 2 or a.std() < 1e-9:
        return float("nan"), r0, float("nan"), float("nan")
    return float((math.atanh(r0) - a.mean()) / a.std(ddof=1)), r0, float(np.tanh(a.mean())), float(a.std(ddof=1))


def measurable(tg, f) -> bool:
    """Is a registration z meaningful here: a map resolving side chains and enough residues with a backbone?"""
    return tg.res <= REG_RES_A and residue_table(f)["n"] >= REG_MIN_RES


def _level_hi(tg, f, fl) -> mf.Level:
    """The fragment's level at the map's resolution (cached on the target)."""
    cache = tg.__dict__.setdefault("_hi_levels", {})
    key = (f["idx"], bool(fl))
    if key not in cache:
        pix = max(tg.apix, min(tg.res / 3.0, 1.5 * tg.apix))
        cache[key] = tg.level(f, fl, masked=False, res=tg.res, pixel=pix)
    return cache[key]


def registration(tg, f, c: dict, q: bool = True) -> dict:
    """The candidate's registration features (module docstring), cached on c["reg"]: z_reg, r, cc_hi, q_side - q
    expected, side / backbone density of large and small residues, and the pose refined at the map's resolution
    (R_hi, T_hi, ca_hi)."""
    if "reg" in c:
        if q and "q_side" not in c["reg"] and c["reg"].get("q_asked") is not True:
            c["reg"].update(_q_features(tg, f, c["flipped"], c["reg"]["R_hi"], c["reg"]["T_hi"]), q_asked=True)
        return c["reg"]
    rt = residue_table(f)
    fl = c["flipped"]
    L = _level_hi(tg, f, fl)
    R, T, cc, _ = mf.refine(L, c["R"][None], c["T"][None], steps=REFINE_STEPS, lr0=0.05 * tg.res, lr1=0.004 * tg.res)
    R, T = np.asarray(R[0], np.float64), np.asarray(T[0], np.float64)
    out = dict(cc_hi=float(cc[0]), R_hi=R, T_hi=T, ca_hi=mf.placed(f["ca"], R, T), z_reg=float("nan"), r=float("nan"),
               n=int(rt["n"]))
    if rt["n"] >= 8:
        poses = _window_poses(tg, f, fl, R, T) if WINDOW else None
        for tag, ps in (("", poses), ("_rigid", None)) if poses is not None else (("", None),):
            out.update({k + tag: v for k, v in _read_side_chains(L, f, rt, R, T, ps).items()})
    if q:
        out.update(_q_features(tg, f, fl, R, T), q_asked=True)
    c["reg"] = out
    return out


def _window_poses(tg, f, fl, R, T) -> list:
    """Each residue window (residue_table's win) refined rigidly at the map's resolution from the candidate's pose:
    [(R_w, T_w, c_w)] (c_w the window's centroid in the fragment's frame; x -> R_w (x - c_w) + T_w)."""
    from . import modelval as mv
    rt = residue_table(f)
    cache = tg.__dict__.setdefault("_win_levels", {})
    y = np.asarray(f["y"], np.float64)
    heavy = mf._heavy(f["model"])
    out = []
    pix = max(tg.apix, min(tg.res / 3.0, 1.5 * tg.apix))
    for w in range(int(rt["win"].max()) + 1):
        key = (f["idx"], bool(fl), w)
        if key not in cache:
            rows = np.sort(np.concatenate([rt["rows"][i] for i in np.flatnonzero(rt["win"] == w)]))
            cw = y[rows[heavy[rows]]].mean(0) if heavy[rows].any() else y[rows].mean(0)
            sub = mv.subset(f["model"], rows)
            cache[key] = (mf.Level(tg.V[bool(fl)], tg.apix, sub, y[rows] - cw, tg.res, pixel_a=pix,
                                   cache=tg.caches[bool(fl)]), cw)
        Lw, cw = cache[key]
        Rw, Tw, _cc, _ = mf.refine(Lw, R[None], (R @ cw + T)[None], steps=WINDOW_STEPS, lr0=WINDOW_LR * tg.res,
                                   lr1=0.004 * tg.res)
        out.append((np.asarray(Rw[0], np.float64), np.asarray(Tw[0], np.float64), cw))
    return out


def _read_side_chains(L, f, rt, R, T, poses) -> dict:
    """Per residue side-chain / backbone density at the pose (or each window's pose), and their partial correlation
    with the residues' sizes (module docstring)."""
    y = np.asarray(f["y"], np.float64)
    bbp = y[rt["bb"]]                                   # (n, 3, 3)
    pts = rt["pts"]
    if poses is None:
        Pb, Ps = mf.placed(bbp.reshape(-1, 3), R, T), mf.placed(pts, R, T)
    else:
        Pb = np.zeros((rt["n"], 3, 3))
        Ps = np.zeros_like(pts)
        own_w = rt["win"][rt["owner"]]
        for w, (Rw, Tw, cw) in enumerate(poses):
            ri, pi = rt["win"] == w, own_w == w
            Pb[ri] = (bbp[ri] - cw) @ Rw.T + Tw
            Ps[pi] = (pts[pi] - cw) @ Rw.T + Tw
        Pb = Pb.reshape(-1, 3)
    with torch.no_grad():
        v = _sample(L, torch.as_tensor(np.concatenate([Pb, Ps]), dtype=torch.float32, device=L.V.device))
        v = v.cpu().double().numpy()
    nb = len(Pb)
    b = v[:nb].reshape(-1, 3).mean(1)
    cnt = np.maximum(np.bincount(rt["owner"], minlength=rt["n"]), 1)
    s = np.bincount(rt["owner"], v[nb:], minlength=rt["n"]) / cnt
    B = float(np.median(b))
    if B <= 1e-9:
        return {}
    o, bn = s / B, b / B
    e = np.sqrt(rt["size"])
    X = np.column_stack([rt["burial"], bn])
    r, z = _partial_z(o, e, X)
    r0, z0 = _partial_z(o, e, np.zeros((len(o), 0)))
    zs, _r, null_r, null_sd = shift_null(o, e, X)
    big, small = rt["size"] >= 4, rt["size"] == 0
    return dict(r=r, z_reg=zs, z_fisher=z, null_r=null_r, null_sd=null_sd, r_plain=r0, z_plain=z0, backbone=B,
                ratio_big=float(np.mean(o[big])) if big.any() else float("nan"),
                ratio_small=float(np.mean(o[small])) if small.any() else float("nan"))


def _q_features(tg, f, fl, R, T) -> dict:
    """Side-chain Q (atoms beyond CB) minus the Q expected at the map's resolution, and backbone Q, of the fragment
    alone at this pose (Q-score, Pintilie et al. 2020: modelval.q_scores on the hand's map)."""
    from dataclasses import replace

    from . import modelval as mv
    m = f["model"]
    try:
        xyz = mf.placed(np.asarray(f["y"], np.float64), R, T) + (tg.n // 2) * tg.apix
        q = mv.q_scores(tg.V[bool(fl)], replace(m, xyz=xyz), tg.apix, (0.0, 0.0, 0.0))
    except Exception:                                   # noqa: BLE001 - Q is a diagnostic here
        return {}
    an = np.asarray(m.name).astype(str)
    el = np.asarray(m.element).astype(str)
    heavy = ~np.isin(el, ("H", "D"))
    side = heavy & ~np.isin(an, ("N", "CA", "C", "O", "OXT", "CB"))
    bb = heavy & np.isin(an, ("N", "CA", "C", "O"))
    qs = float(np.nanmean(q[side])) if np.isfinite(q[side]).any() else float("nan")
    qb = float(np.nanmean(q[bb])) if np.isfinite(q[bb]).any() else float("nan")
    return dict(q_side=qs, q_backbone=qb, q_side_excess=qs - mv.expected_q(tg.res))


# ------------------------------------------------------------------------------------------------- scores
def score(tg, f, c: dict) -> float:
    """S = z + W_REG x z_reg (z_reg 0 where not measurable or not computed)."""
    reg = c.get("reg") or {}
    zr = reg.get("z_reg", float("nan"))
    use = measurable(tg, f) and np.isfinite(zr)
    return float(c["z"] + (W_REG * zr if use else 0.0))


def rivals_within(tg, f, c: dict, cands: list, dz: float) -> int:
    """How many other sites of the fragment (candidates in density overlapping neither c nor each other) have a search
    z within dz of c's."""
    sites = []
    for d in sorted(cands, key=lambda d: -d["z"]):
        if d is c or d["z"] < c["z"] - dz:
            continue
        if ff._overlaps(d["ca"], c["ca"]) or any(ff._overlaps(d["ca"], e) for e in sites):
            continue
        if tg.inside(f, d) >= ff.IN_DENSITY_SHARE:
            sites.append(d["ca"])
    return len(sites)


def eligible(tg, f, c: dict, z_min: float, cands=None) -> bool:
    """z >= z_min, in density, S >= z_min (a registration below zero can take a marginal candidate out); where the
    registration is measurable and the fragment's other candidates make c ambiguous by shape (rivals_within: AMBIG_N
    sites beyond its other copies within AMBIG_DZ), z_reg >= REG_AMBIG; with REG_MIN set, z_reg >= REG_MIN."""
    if c["z"] < z_min or tg.inside(f, c) < ff.IN_DENSITY_SHARE:
        return False
    if not measurable(tg, f):
        return True
    reg = registration(tg, f, c, q=False)
    if not reg.get("backbone", 0.0) > 0:                # (no density at the backbone: nothing to register against)
        return False
    zr = reg.get("z_reg", float("nan"))
    if REG_MIN is not None and not (np.isfinite(zr) and zr >= REG_MIN):
        return False
    if cands is not None and REG_AMBIG is not None and not (np.isfinite(zr) and zr >= REG_AMBIG):
        if rivals_within(tg, f, c, cands, AMBIG_DZ) >= f["copies"] - 1 + AMBIG_N:
            c["ambiguous"] = True
            return False
    return score(tg, f, c) >= z_min


def reg_ok(tg, f, c: dict, z_link: float = ff.Z_LINK) -> bool:
    """A link search's candidate (fragfit.link_rescue's check): z + W_REG x z_reg >= z_link + LINK_REG_MARGIN where
    the registration is measurable."""
    if not measurable(tg, f):
        return True
    registration(tg, f, c, q=False)
    return score(tg, f, c) >= z_link + LINK_REG_MARGIN


# ------------------------------------------------------------------------------------------------- constraints
def _junctions(frs: list) -> list:
    """Per component, the fragments' runs in sequence order: [(comp, [(start, end, frag idx)])]."""
    by = {}
    for f in frs:
        for s, e in ff._segments(f):
            by.setdefault(f["comp"], []).append((s, e, f["idx"]))
    return [(k, sorted(v)) for k, v in by.items()]


def reach(gap: int) -> float:
    """The most two fragment ends `gap` residues apart in the sequence may lie apart in a chosen set (A)."""
    return ff.LINK_A * max(1, int(gap)) + LINK_SLACK_A


def _end_xyz(f, c, num) -> np.ndarray:
    return mf.placed(ff._ca_of(f, num)[None], c["R"], c["T"])[0]


def link_constraints(frs: list, cands: list) -> tuple:
    """Connectivity (module docstring) over cands [(frag idx, cand)]:
    pairs [(i, j, between)]: x_i + x_j - sum(x of the candidates of the fragments between) <= 1, for one-copy
        components (any two placed fragments with none placed between them must be joinable);
    links [dict(a, b, near)]: for components of several copies, each pair of sequence-neighbour fragments (a's run
        ending where b's starts) with near = the candidate pairs (i of a, j of b) within reach - the pairing
        variables of the integer programme (Choice)."""
    by_frag = {}
    for k, (fi, c) in enumerate(cands):
        by_frag.setdefault(fi, []).append(k)
    ends = {}

    def end(fi, k, num):
        if (k, num) not in ends:
            ends[(k, num)] = _end_xyz(frs[fi], cands[k][1], num)
        return ends[(k, num)]
    pairs, links = [], []
    for comp, runs in _junctions(frs):
        copies = max(frs[r[2]]["copies"] for r in runs)
        if copies == 1:
            # every ordered pair of runs of different fragments; between = fragments with a run strictly between
            for a in range(len(runs)):
                for b in range(a + 1, len(runs)):
                    sa, ea, fa_ = runs[a]
                    sb, eb, fb_ = runs[b]
                    if fa_ == fb_:
                        continue
                    mid = {runs[k][2] for k in range(a + 1, b)}
                    if fa_ in mid or fb_ in mid:
                        continue                     # a run of a or b lies between: that junction is the binding one
                    lim = reach(sb - ea)
                    btw = [k for m in mid for k in by_frag.get(m, [])]
                    for i in by_frag.get(fa_, []):
                        pi = end(fa_, i, ea)
                        for j in by_frag.get(fb_, []):
                            if np.linalg.norm(pi - end(fb_, j, sb)) > lim:
                                pairs.append((i, j, btw))
        else:
            for a in range(len(runs) - 1):
                sa, ea, fa_ = runs[a]
                sb, eb, fb_ = runs[a + 1]
                if fa_ == fb_ or not by_frag.get(fa_) or not by_frag.get(fb_):
                    continue
                lim = reach(sb - ea)
                near = [(i, j) for i in by_frag[fa_] for j in by_frag[fb_]
                        if np.linalg.norm(end(fa_, i, ea) - end(fb_, j, sb)) <= lim]
                links.append(dict(a=fa_, b=fb_, near=near))
    return pairs, links


def overlap_pairs(cands: list) -> list:
    """Candidate pairs that overlap (fragfit._overlaps), from a C-alpha neighbour search."""
    from scipy.spatial import cKDTree
    if len(cands) < 2:
        return []
    cen = np.stack([c["ca"].mean(0) for _, c in cands])
    rad = np.array([np.linalg.norm(c["ca"] - c["ca"].mean(0), axis=1).max() for _, c in cands])
    tree = cKDTree(cen)
    out = []
    for i, j in sorted(tree.query_pairs(2 * float(rad.max()) + ff.CLASH_A)):
        if np.linalg.norm(cen[i] - cen[j]) > rad[i] + rad[j] + ff.CLASH_A:
            continue
        if ff._overlaps(cands[i][1]["ca"], cands[j][1]["ca"]):
            out.append((i, j))
    return out


# ------------------------------------------------------------------------------------------------- the choice
class Choice:
    """The integer programme over cands [(frag idx, cand)] with weights W (module docstring), its constraints built
    once: solve(forbid) gives (chosen indices, objective) with the candidates in forbid left out and those in fixed
    always in. Variables: x per candidate; for components of several copies one pairing variable y per candidate pair
    of two sequence-neighbour fragments within reach, y <= x_i, y <= x_j, each candidate paired at most once per
    neighbour, and every placed candidate paired once the neighbour is placed in all its copies (x_i - sum y <= copies_b
    - sum x_b): the placed copies of the two fragments can then be joined chain by chain."""

    def __init__(self, frs: list, cands: list, W, copies: dict, fixed=(), log=_quiet):
        self.frs, self.cands, self.W, self.copies, self.fixed = frs, cands, np.asarray(W, np.float64), copies, set(fixed)
        self.log, self.solver, self.note = log, "milp", ""
        self.over = overlap_pairs(cands)
        self.pairs, self.links = link_constraints(frs, cands)
        self.by_frag = {}
        for k, (fi, _c) in enumerate(cands):
            self.by_frag.setdefault(fi, []).append(k)
        self.ny = sum(len(L["near"]) for L in self.links)
        self._rows()

    def _rows(self):
        n = len(self.cands)
        rows = []                                       # (coefficients {var: a}, upper bound)
        for fi, ks in self.by_frag.items():
            rows.append(({k: 1.0 for k in ks}, float(self.copies[fi])))
        for i, j in self.over:
            rows.append(({i: 1.0, j: 1.0}, 1.0))
        for i, j, btw in self.pairs:
            if i in self.fixed and j in self.fixed:
                continue
            d = {i: 1.0, j: 1.0}
            for k in btw:
                d[k] = d.get(k, 0.0) - 1.0
            rows.append((d, 1.0))
        y = n
        for L in self.links:
            per_i, per_j = {}, {}
            for i, j in L["near"]:
                rows.append(({y: 1.0, i: -1.0}, 0.0))
                rows.append(({y: 1.0, j: -1.0}, 0.0))
                per_i.setdefault(i, []).append(y)
                per_j.setdefault(j, []).append(y)
                y += 1
            for side, other, per in ((L["a"], L["b"], per_i), (L["b"], L["a"], per_j)):
                for i in self.by_frag[side]:
                    ys = per.get(i, [])
                    if ys:
                        rows.append(({v: 1.0 for v in ys}, 1.0))           # paired at most once
                    d = {i: 1.0}                                            # ... and once the other is complete
                    for v in ys:
                        d[v] = d.get(v, 0.0) - 1.0
                    for k in self.by_frag[other]:
                        d[k] = d.get(k, 0.0) + 1.0
                    rows.append((d, float(self.copies[other])))
        self.rows = rows

    def solve(self, forbid=frozenset()) -> tuple:
        try:
            ch = self._milp(forbid)
        except (RuntimeError, ValueError, ImportError) as e:
            if self.solver == "milp":
                self.log(f"[fragments] assignment: integer programme failed ({e}); greedy choice instead")
            self.solver, self.note = "greedy", str(e)
            ch = self._greedy(forbid)
        return ch, float(self.W[ch].sum()) if ch else 0.0

    def _milp(self, forbid) -> list:
        from scipy.optimize import Bounds, LinearConstraint, milp
        from scipy.sparse import coo_matrix
        n, nv = len(self.cands), len(self.cands) + self.ny
        if getattr(self, "_A", None) is None:
            ri, ci, va = [], [], []
            ub = np.zeros(max(1, len(self.rows)))
            for r, (d, u) in enumerate(self.rows):
                ri += [r] * len(d)
                ci += list(d.keys())
                va += list(d.values())
                ub[r] = u
            self._A = (coo_matrix((va, (ri, ci)), shape=(max(1, len(self.rows)), nv)).tocsr(), ub)
        A, ub = self._A
        lo, hi = np.zeros(nv), np.ones(nv)
        for k in self.fixed:
            lo[k] = 1.0
        for k in forbid:
            if k not in self.fixed:
                hi[k] = 0.0
        c = np.zeros(nv)
        c[:n] = -self.W
        res = milp(c, integrality=np.ones(nv), bounds=Bounds(lo, hi),
                   constraints=[LinearConstraint(A, -np.inf, ub)], options=dict(time_limit=MILP_SECONDS))
        if res.x is None:
            raise RuntimeError(f"status {res.status}: {res.message}")
        if res.status != 0:                             # (time limit: the best set found so far)
            self.note = f"status {res.status}: {res.message}"
            self.log(f"[fragments] assignment: integer programme stopped early ({self.note}); best set found used")
        return [k for k in range(n) if res.x[k] > 0.5]

    def feasible(self, chosen) -> bool:
        """Do these candidates break no constraint (the pairing rows checked by a bipartite matching)?"""
        from scipy.optimize import linear_sum_assignment
        ch = set(chosen)
        if any(sum(1 for k in ks if k in ch) > self.copies[fi] for fi, ks in self.by_frag.items()):
            return False
        if any(i in ch and j in ch for i, j in self.over):
            return False
        if any(i in ch and j in ch and not (set(btw) & ch) and not (i in self.fixed and j in self.fixed)
               for i, j, btw in self.pairs):
            return False
        for L in self.links:
            A = [i for i in self.by_frag[L["a"]] if i in ch]
            B = [j for j in self.by_frag[L["b"]] if j in ch]
            if not A or not B:
                continue
            near = set(L["near"])
            M = np.array([[0.0 if (i, j) in near else 1.0 for j in B] for i in A])
            r_, c_ = linear_sum_assignment(M)
            matched = int(sum(M[r, c] == 0 for r, c in zip(r_, c_)))
            if (len(B) >= self.copies[L["b"]] and matched < len(A)) or \
                    (len(A) >= self.copies[L["a"]] and matched < len(B)):
                return False
        return True

    def _greedy(self, forbid) -> list:
        """Candidates by weight, each taken when the set stays feasible (fixed ones first)."""
        chosen = list(self.fixed)
        for k in np.argsort(-self.W):
            k = int(k)
            if k in chosen or k in forbid:
                continue
            if self.feasible(chosen + [k]):
                chosen.append(k)
        return chosen


def solve(frs: list, cands: list, S, copies: dict, fixed=(), forbid=(), log=_quiet) -> list:
    """The candidate indices maximising sum S subject to the constraints (Choice)."""
    if not len(cands):
        return []
    return Choice(frs, cands, S, copies, fixed, log).solve(set(forbid))[0]


def confident(choice: Choice, gap_min: float, forbid=(), fixed=(), max_steps: int = 50, mate=None) -> tuple:
    """The chosen set in which every pick is confident: when leaving it out (forbidding it and solving again) brings
    in other candidates, the optimum must drop by at least gap_min. A swap - fragment A on its own weaker site so that
    B can take A's best one - is then caught when its gain is under gap_min: forbid B's pick and A takes its best site
    at nearly the same optimum; such a pick (its own fragment's better site comes in without it) is forbidden alone.
    Two fragments contesting one site within gap_min are an ambiguous choice: the least confident pick and the
    candidates that replace it are all forbidden (placing neither, not the weaker one). A pick
    whose removal brings nothing in needs no drop (its own threshold, z_min, applies; a chain whose middle it holds
    only loses its ends). mate(j, k): j is k's symmetry mate (a copy: not a rival that comes in). Returns (chosen,
    {pick: drop}, forbidden)."""
    forbid = set(forbid)
    fixed = set(fixed)
    for _ in range(max_steps):
        chosen, opt = choice.solve(forbid)
        drops, low, repl = {}, [], {}
        for k in chosen:
            if k in fixed:
                continue
            ch2, o2 = choice.solve(forbid | {k})
            drops[k] = max(0.0, opt - o2)               # (a time-limited solve can read below the optimum)
            repl[k] = {j for j in set(ch2) - set(chosen) if mate is None or not mate(j, k)}   # its rivals
            if repl[k] and drops[k] < gap_min:
                low.append(k)
        if not low:
            return chosen, drops, forbid
        frag = {j: choice.cands[j][0] for j in range(len(choice.cands))}
        own = [k for k in low if any(frag[j] == frag[k] for j in repl[k])]
        if own:                                         # a swap: k is its fragment's weaker site, its better one free
            forbid.add(min(own, key=lambda k: (drops[k], choice.W[k])))
        else:                                           # a contested site: an ambiguous choice, none of them
            k = min(low, key=lambda k: (drops[k], choice.W[k]))
            forbid |= {k} | repl[k]
    chosen, _opt = choice.solve(forbid)
    return chosen, {}, forbid


def _gap(pool, frs, cands, S, chosen: list, k: int, left: dict) -> float | None:
    """The chosen candidate k's gap: its S above the fragment's need-th best rival site, a candidate of the same
    fragment in density overlapping neither it nor a better rival, eligible or not. GAP_ALL: every other site counts,
    also one another fragment holds (need = the fragment's copies); else only sites no chosen or earlier placement holds
    (need = the copies not placed + 1)."""
    tg = pool.tg
    fi, c = cands[k]
    f = frs[fi]
    if GAP_ALL:
        taken, need = [], f["copies"]
        mine = {id(c.get("_orig", c))}
    else:
        taken = [cands[j][1]["ca"] for j in chosen if j != k] + [p["ca"] for p in pool.accepted]
        need = left[fi] - sum(1 for j in chosen if cands[j][0] == fi) + 1
        mine = {id(cands[j][1].get("_orig", cands[j][1])) for j in chosen}
    pool_c = [d for d in pool.s[fi]["cands"] if id(d) not in mine and not ff._overlaps(d["ca"], c["ca"])
              and not any(ff._overlaps(d["ca"], t) for t in taken) and tg.inside(f, d) >= ff.IN_DENSITY_SHARE
              and not tg.mate(c, d)]                    # (symmetry mates are copies, not rival sites)
    scored = sorted(((_rival_score(tg, f, d), i) for i, d in enumerate(pool_c)), reverse=True)
    rivals = []
    for sr, i in scored:
        ca = _hi_pose(pool_c[i])["ca"]
        if ff._overlaps(ca, c["ca"]) or any(ff._overlaps(ca, t) for t in taken) or \
                any(ff._overlaps(ca, r) for r in rivals):
            continue
        rivals.append(ca)
        if len(rivals) == need:
            return float(S[k] - sr)
    return None


def _rival_score(tg, f, d) -> float:
    if measurable(tg, f) and "reg" not in d and d["z"] >= REG_Z_FLOOR:
        registration(tg, f, d, q=False)
    return score(tg, f, d)


def assign(pool, frs: list, z_min: float, gap_min: float, log=print, rounds: int = 3) -> dict:
    """The choice over the pool's candidates (module docstring), accepted into the pool; then fragments whose
    candidates are all taken searched again with the placements taken out, at most `rounds` times. Returns stats
    (`seen`: every registered candidate as (fragment, candidate), for calibration)."""
    import time
    tg = pool.tg
    stats = dict(candidates=0, registered=0, rounds=0, dropped_gap=0, dropped_confidence=0, not_registered=0,
                 solver="milp", seen=[])
    for rnd in range(rounds):
        t0 = time.perf_counter()
        cands, S = [], []
        for f in frs:
            k = f["idx"]
            if pool.left[k] <= 0 or not pool.free[k]:
                continue
            for c in pool.s[k]["cands"]:
                if c["z"] < min(z_min, REG_Z_FLOOR) or any(ff._overlaps(c["ca"], p["ca"]) for p in pool.accepted):
                    continue
                if measurable(tg, f) and "reg" not in c and c["z"] >= z_min:
                    registration(tg, f, c, q=False)
                    stats["registered"] += 1
                    if not c.get("_seen"):
                        c["_seen"] = True
                        stats["seen"].append((k, dict(c, reg=dict(c["reg"]))))
                if not eligible(tg, f, c, z_min, pool.s[k]["cands"]):
                    if c["z"] >= z_min and measurable(tg, f) and tg.inside(f, c) >= ff.IN_DENSITY_SHARE:
                        stats["not_registered"] += 1
                    continue
                cands.append((k, dict(_hi_pose(c), _orig=c)))     # overlaps and links at the refined pose
                S.append(score(tg, f, c))
        stats["candidates"] += len(cands)
        S = np.asarray(S, np.float64)
        t1 = time.perf_counter()
        left = dict(pool.left)
        # earlier placements fixed (their links and overlaps bind the new ones); weights: S above the threshold, so a
        # placement just at z_min adds nothing and placing more fragments is not rewarded beyond their evidence
        fixed_c = [(p["frag"], p) for p in pool.accepted]
        allc = cands + fixed_c
        W = np.r_[S - z_min + W_EPS, np.zeros(len(fixed_c))]
        cop = dict(left)
        for fi, _p in fixed_c:
            cop[fi] = cop.get(fi, 0) + 1
        fixed = set(range(len(cands), len(allc)))
        choice = Choice(frs, allc, W, cop, fixed, log)
        forbid, chosen, drops, by_gap = set(), [], {}, 0

        def mate(j, k):
            return allc[j][0] == allc[k][0] and tg.mate(allc[k][1], allc[j][1])
        for _ in range(8):                              # confidence (drop of the optimum) and the gap per fragment
            chosen, drops, forbid = confident(choice, gap_min, forbid, fixed, mate=mate)
            chosen = [k for k in chosen if k < len(cands)]
            low = [k for k in chosen if (g := _gap(pool, frs, cands, S, chosen, k, left)) is not None and g < gap_min]
            if not low:
                break
            forbid |= set(low)
            by_gap += len(low)
        else:                                           # (still low after the last pass: solved once more without them)
            chosen = [k for k in choice.solve(forbid)[0] if k < len(cands)]
        stats["dropped_gap"] += by_gap
        stats["dropped_confidence"] += len([k for k in forbid if k < len(cands)]) - by_gap
        stats["solver"] = choice.solver if choice.solver != "milp" else stats["solver"]
        stats["rounds"] = rnd + 1
        picks = []
        for k in sorted(chosen, key=lambda k: -S[k]):
            fi, c = cands[k]
            pick = {x: v for x, v in c.items() if x != "_orig"}
            if measurable(tg, frs[fi]):                 # Q (a diagnostic) for the picks only
                registration(tg, frs[fi], c["_orig"], q=True)
            picks.append((fi, pick, float(S[k]), _gap(pool, frs, cands, S, chosen, k, left), drops.get(k),
                          dict(c["_orig"].get("reg") or {})))
        for fi, c, sk, g, dr, reg in picks:             # poses taken before any accept (accept re-scores neighbours)
            p = pool.accept(fi, c, source="assignment" if rnd == 0 else f"assignment, round {rnd + 1}")
            zr = reg.get("z_reg", float("nan"))
            p.update(gap=g, confidence=dr, score=sk, z_reg=zr, cc_hi=reg.get("cc_hi"),
                     q_side_excess=reg.get("q_side_excess"))
            log(f"[fragments] {frs[fi]['key']}: z {c['z']:.1f}, registration z "
                + ("-" if zr is None or not np.isfinite(zr) else f"{zr:.1f}")
                + f", score {sk:.1f}, gap " + ("-" if g is None else f"{g:.1f}")
                + ("" if dr is None else f", confidence {dr:.1f}"))
        t2 = time.perf_counter()
        again = 0
        for f in frs:                                   # copies left, no candidate left: searched again (Pool.top)
            k = f["idx"]
            best = max((c["z"] for c in pool.s[k]["cands"]), default=-1e9)
            if not (rnd + 1 < rounds and picks and pool.left[k] > 0 and pool.free[k] and best >= z_min - AGAIN_Z):
                continue
            if AGAIN_ALL:                               # the masked map can show a site the full map hid
                pool.s[k] = ff.search(tg, f, pool.fl, keep=pool.keep, source=f"search after {len(pool.accepted)}")
                again += 1
            elif not pool.valid(k):
                pool.top(k)
                again += 1
        log(f"[fragments] assignment round {rnd + 1}: {len(picks)} placed of {len(cands)} eligible candidates "
            f"(registration {t1 - t0:.0f} s, choice {t2 - t1:.0f} s"
            + (f" by the greedy fallback: {choice.note}" if choice.solver != "milp" else "")
            + (f", {again} fragments searched again in the map without the placements, {time.perf_counter() - t2:.0f} s"
               if again else "") + ")")
        if not picks or not again:
            break
    return stats


def _hi_pose(c: dict) -> dict:
    """The candidate at its pose refined at the map's resolution (when registered), its search z kept."""
    reg = c.get("reg")
    if not reg or "R_hi" not in reg:
        return dict(c)
    return dict(c, R=reg["R_hi"], T=reg["T_hi"], ca=reg["ca_hi"])
