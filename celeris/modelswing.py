# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Swing (Exemplar Tools > Move into density): a chain end that runs out of its density - an N- or C-terminal helix or
strand on another hinge angle in the map - turned as a rigid body about its anchor's C-alpha over all orientations,
the best distinct placements offered one after another, each mended by a flexible fit of the segment and its hinge.

    candidates(eng, seg, hinge=0)            # placements of segment seg (segment()), scored, distinct, best first
    swing_start(eng, r, residues, index)     # (zone, start coordinates, note) of candidate `index` (cached per segment)

Rigid body and Flexible fit start from where the segment is and stay in its basin (a turn of 30 deg moves a helix 20 A
from its anchor 10 A or more); Extend / Add residue rebuild one residue at a time. Swing searches globally:
  1. the segment: residues from the chosen one (or the strip's range) to the chain end (a terminus, or a break in the
     chain by peptide bonds); its anchor = the residue that joins it to the rest. The moving atoms = the segment's and
     the anchor's N (N-side segment) or C, O (C-side): turned about the anchor's CA, so the bond into the rest keeps its
     length; the anchor's angle (N-CA-C) is what the hinge mend restores. `hinge` k > 0: anchors 1..k residues further
     in tried too (the segment longer by that many), each searched, all ranked together.
  2. coarse: every orientation of SO(3) at SWING_DEG (super-Fibonacci quaternions, ~4k at 12 deg) x shifts of
     SHIFT_STEP_A in 6 directions + none, scored by the mean z of the segment's backbone + CB atoms in the map blurred to
     BLUR_X x the resolution minus CLASH_W x the mean clash penalty (max(0, CLASH_D - d)^2, d = the distance to the
     nearest heavy atom of the rest of the model: a distance grid around the anchor, one lookup per atom). The same
     residues of NCS copies (modelncs) are left out of the rest (they are out of place too: a copy's misplaced end must not
     block where this one belongs) and enter instead through the copy's operator: the placement put on each copy clashes
     with the placement itself (a pairwise term in the local search and the ranking - copies meeting at an axis).
  3. SEEDS distinct coarse placements (C-alpha rmsd >= DISTINCT_A) refined locally all at once (Adam on rotation x radius
     and shift, shift <= SHIFT_MAX_A) against the blurred level, then the map at FINE_X x the resolution; ranked by the
     score at the resolution; the best KEEP distinct ones (and the present placement's score) returned.
  4. swing_start: candidate i placed; the segment + the anchor and HINGE_MEND residues inward refined as a flexible fit
     (modelflex.FlexFit without its rigid search: blurred levels, elastic network, H-bonds, then the live refinement) -
     Accept keeps it as one edit, Reject / the next candidate drops it.
GPU through the engine's route (a GPU when one is free now, the CPU otherwise); every stage batched.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch
import torch.nn.functional as F

SWING_DEG = 12.0                # the coarse SO(3) grid's spacing (deg)
SHIFT_STEP_A = 1.5              # coarse shifts: none and SHIFT_STEP_A along +-x, +-y, +-z
SHIFT_MAX_A = 2.0               # the local search's shift limit (a soft wall beyond)
BLUR_X = 1.75                   # the coarse level: the map blurred to this x the resolution
FINE_X = 1.2                    # the local search's second level
CLASH_D, CLASH_W = 3.0, 1.0     # clash: max(0, CLASH_D - d)^2 per scored atom, CLASH_W per A^2 of mean penalty (z units)
COPY_D = 3.0                    # a placement against its NCS copies: heavy-atom pairs closer than this
SEEDS = 32                      # distinct coarse placements refined locally
LOCAL_ITERS = (80, 60)          # Adam steps at the blurred level, then at FINE_X
DISTINCT_A = 2.0                # placements closer than this (C-alpha rmsd) are one
KEEP = 5                        # candidates offered
SCORED_MAX = 600                # scored atoms at most (backbone + CB, evenly thinned)
HINGE_MEND = 2                  # residues inward of the anchor refined with the segment
MAX_HINGE = 3


def _qmat(q: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of unit quaternions (w, x, y, z), (n, 4) -> (n, 3, 3)."""
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w),
                        2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
                        2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1).reshape(-1, 3, 3)


def so3_grid(step_deg: float = SWING_DEG, dev=None) -> torch.Tensor:
    """Rotations spread evenly over SO(3) (super-Fibonacci spirals, Alexa 2022), neighbours about step_deg apart (median;
    n = 3.7 pi^2 / step^3: 12 deg: 3,976 rotations, a random rotation within 8 deg of one (median; 13 at most)); the
    identity first."""
    s = math.radians(float(step_deg))
    n = max(24, int(round(3.7 * math.pi ** 2 / s ** 3)))
    i = torch.arange(n, dtype=torch.float64) + 0.5
    phi, psi = math.sqrt(2.0), 1.533751168755204288118041
    r, R = torch.sqrt(i / n), torch.sqrt(1.0 - i / n)
    a, b = 2 * math.pi * i / phi, 2 * math.pi * i / psi
    q = torch.stack([r * torch.sin(a), r * torch.cos(a), R * torch.sin(b), R * torch.cos(b)], 1)
    q = torch.cat([torch.tensor([[1.0, 0.0, 0.0, 0.0]], dtype=torch.float64), q])
    return _qmat(q).to(dtype=torch.float32, device=dev)


def _rotvec(w: torch.Tensor) -> torch.Tensor:
    """Rotation matrices of rotation vectors (n, 3) -> (n, 3, 3), smooth through 0."""
    th = w.norm(dim=1, keepdim=True).clamp_min(1e-8)
    k = w / th
    K = torch.zeros(len(w), 3, 3, dtype=w.dtype, device=w.device)
    K[:, 0, 1], K[:, 0, 2], K[:, 1, 2] = -k[:, 2], k[:, 1], -k[:, 0]
    K = K - K.transpose(1, 2)
    s, c = torch.sin(th)[..., None], torch.cos(th)[..., None]
    return torch.eye(3, dtype=w.dtype, device=w.device) + s * K + (1 - c) * (K @ K)


def _angle_deg(R: np.ndarray) -> float:
    return float(math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(R)) - 1) / 2)))))


# ---------------------------------------------------------------------------------------------- the segment
def segment(eng, r: int | None = None, residues=None, hinge: int = 0) -> dict:
    """The segment to swing: residues (indices, along the chain), its side ("N": it ends at the chain's start, "C": at
    its end), the anchor (the residue joining it to the rest) and the anchors further in for the hinge search.
    residues (the strip's range): its min .. max, which must reach an end of its bonded piece of chain; r alone: r to the
    nearer end."""
    from .modelrebuild import _piece
    if residues:
        a, b = int(min(residues)), int(max(residues))
        c = a
    elif r is not None:
        a = b = c = int(r)
    else:
        raise ValueError("choose a residue (the segment runs from it to the chain's end) or a range at a chain end")
    lo, hi = _piece(eng, c)
    if residues:
        if b > hi or a < lo:
            raise ValueError("the range crosses a break in the chain: choose one bonded stretch")
        if a == lo and b < hi:
            side = "N"
        elif b == hi and a > lo:
            side = "C"
        elif a == lo and b == hi:
            raise ValueError("the range is the whole chain: a swing turns an end about the residue joining it to the rest "
                             "(use Rigid body > Chain)")
        else:
            raise ValueError("a swing turns a chain end: the range must reach the chain's first or last residue "
                             "(or a break in the chain)")
    else:
        side = "N" if (c - lo) <= (hi - c) else "C"
        a, b = (lo, c) if side == "N" else (c, hi)
        if (side == "N" and b >= hi) or (side == "C" and a <= lo):
            raise ValueError("the chosen residue is the chain's last residue on that side: choose one inside the chain")
    hinge = max(0, min(int(hinge or 0), MAX_HINGE))
    step = 1 if side == "N" else -1
    anchor = b + 1 if side == "N" else a - 1
    anchors = [anchor + k * step for k in range(hinge + 1) if lo < anchor + k * step < hi]
    if not anchors:                                   # (the rest is the chain's last residue alone: nothing to turn about)
        raise ValueError("the segment leaves one residue of the chain: a swing turns an end about the rest (use Rigid body > Chain)")
    T = eng.T
    for q in anchors:
        if not all(k in T.res_atoms[q] for k in ("N", "CA", "C")):
            raise ValueError(f"anchor residue {q}: backbone atoms missing")
    res = list(range(a, b + 1))
    if len(res) < 2:
        raise ValueError("a swing needs a segment of 2 residues or more")
    return dict(residues=res, side=side, anchor=int(anchor), anchors=[int(q) for q in anchors], piece=(int(lo), int(hi)))


def _moving(eng, res, anchor: int, side: str) -> np.ndarray:
    """The atoms that turn: the segment's and the anchor's N (N-side) or C, O, OXT (C-side)."""
    T = eng.T
    mov = np.flatnonzero(np.isin(T.atom_res, np.asarray(res, np.int64)))
    at = T.res_atoms[anchor]
    extra = [at[k] for k in (("N", "H") if side == "N" else ("C", "O", "OXT")) if k in at]
    return np.unique(np.concatenate([mov, np.asarray(extra, np.int64)])).astype(np.int64)


def _scored(eng, mov: np.ndarray) -> np.ndarray:
    nm = np.asarray(eng.T.names).astype(str)[mov]
    idx = mov[np.isin(nm, ("N", "CA", "C", "O", "CB", "P", "C4'", "C1'"))]
    if len(idx) > SCORED_MAX:
        idx = idx[np.linspace(0, len(idx) - 1, SCORED_MAX).astype(np.int64)]
    return idx


# ---------------------------------------------------------------------------------------------- the clash grid
class _Grid:
    """A scalar grid (z, y, x) on a cube, trilinear lookups (zero outside)."""

    def __init__(self, V: np.ndarray, origin, step: float, dev):
        self.V = torch.as_tensor(V, dtype=torch.float32, device=dev)[None, None]
        self.o = torch.as_tensor(np.asarray(origin, np.float32), device=dev)
        self.n = torch.as_tensor(np.asarray(V.shape[::-1], np.float32), device=dev)
        self.step = float(step)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        g = ((x - self.o) / self.step / (self.n - 1) * 2 - 1).reshape(1, 1, 1, -1, 3)
        return F.grid_sample(self.V, g, align_corners=True, padding_mode="zeros").reshape(x.shape[:-1])


def _clash_grid(X_rest: np.ndarray, centre: np.ndarray, radius: float, dev) -> _Grid:
    """max(0, CLASH_D - d)^2 with d the distance to the nearest of X_rest, on a cube around centre."""
    from scipy.spatial import cKDTree
    step = max(0.5, radius / 90.0)
    n = int(math.ceil(2 * radius / step)) + 1
    o = centre - radius
    if not len(X_rest):
        return _Grid(np.zeros((n, n, n), np.float32), o, step, dev)
    near = X_rest[np.abs(X_rest - centre).max(1) < radius + CLASH_D + 1]
    ax = o[None] + np.arange(n)[:, None] * step                 # (n, 3) per axis
    V = np.zeros((n, n, n), np.float32)
    if len(near):
        tree = cKDTree(near)
        gx, gy = np.meshgrid(ax[:, 0], ax[:, 1], indexing="xy")   # (y, x)
        xy = np.stack([gx.ravel(), gy.ravel()], 1)
        for k in range(n):                                      # slab by slab: bounded memory
            P = np.concatenate([xy, np.full((len(xy), 1), ax[k, 2])], 1)
            d, _ = tree.query(P, distance_upper_bound=CLASH_D)
            pen = np.where(np.isfinite(d), np.clip(CLASH_D - d, 0, None) ** 2, 0.0)
            V[k] = pen.reshape(n, n)
    return _Grid(V, o, step, dev)


# ---------------------------------------------------------------------------------------------- NCS copies
def _copies(eng, res, mov: np.ndarray):
    """The NCS copies of the segment: (atoms of the copies' same residues - left out of the rest -, operators (R, t)
    taking this chain onto each copy)."""
    try:
        from . import modelncs
        N = modelncs.ncs_of(eng)
    except Exception:                                   # noqa: BLE001 - no copies known: the rest as it is
        return np.zeros(0, np.int64), []
    ch = np.asarray(eng.model.chain).astype(str)
    c0 = ch[eng.residue_atoms(res[0])[0]]
    g = next((g for g in N["groups"] if c0 in g["chains"]), None)
    if g is None:
        return np.zeros(0, np.int64), []
    col_of = {int(r): k for k, r in enumerate(g["cols"][c0]) if r >= 0}
    cols = [col_of[r] for r in res if r in col_of]
    out, ops = [], []
    for d in g["chains"]:
        if d == c0:
            continue
        rr = [int(g["cols"][d][k]) for k in cols if g["cols"][d][k] >= 0]
        if rr:
            out.append(np.flatnonzero(np.isin(eng.T.atom_res, np.asarray(rr, np.int64))))
        op = g["ops"].get(f"{c0}>{d}")
        if op is not None:
            ops.append((np.asarray(op[0], np.float64), np.asarray(op[1], np.float64)))
    return (np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)), ops


# ---------------------------------------------------------------------------------------------- the search
def _search_one(eng, seg: dict, anchor: int, dev, lv_c, lv_f, lv_r, log) -> dict:
    """Placements of the segment (extended to this anchor) about the anchor's CA: coarse grid, local search, ranked."""
    side = seg["side"]
    a0, b0 = seg["residues"][0], seg["residues"][-1]
    res = list(range(a0, anchor)) if side == "N" else list(range(anchor + 1, b0 + 1))
    mov = _moving(eng, res, anchor, side)
    sc = _scored(eng, mov)
    T = eng.T
    piv = eng.x[T.res_atoms[anchor]["CA"]].astype(np.float64)
    X = eng.x
    nm = np.asarray(T.names).astype(str)
    copies_at, ops = _copies(eng, res, mov)
    rest = np.ones(T.n, bool)
    rest[mov] = False
    rest[T.atom_res == anchor] = False                       # the anchor itself: its atoms meet the hinge in every placement
    rest[copies_at] = False
    wat = np.isin(np.asarray(T.res_name).astype(str)[T.atom_res], ("HOH", "WAT", "DOD"))
    rest[wat] = False                                        # (waters give way)
    rest[nm == "H"] = False
    reach = float(np.linalg.norm(X[mov] - piv, axis=1).max()) + SHIFT_MAX_A + 2.0
    t0 = time.perf_counter()
    grid = _clash_grid(X[rest], piv, reach, dev)
    t_grid = time.perf_counter() - t0
    Q = torch.as_tensor(X[sc] - piv, dtype=torch.float32, device=dev)          # scored atoms about the pivot
    Qm = torch.as_tensor(X[mov] - piv, dtype=torch.float32, device=dev)        # every moving atom
    c = torch.as_tensor(piv, dtype=torch.float32, device=dev)
    ca_l = np.flatnonzero(np.isin(mov, sc) & (nm[mov] == "CA"))
    ca_l = ca_l if len(ca_l) >= 2 else np.arange(len(mov))
    Qca = Qm[torch.as_tensor(ca_l, device=dev)]
    ops_t = [(torch.as_tensor(R, dtype=torch.float32, device=dev), torch.as_tensor(t, dtype=torch.float32, device=dev))
             for R, t in ops]
    heavy = torch.as_tensor(np.flatnonzero(nm[mov] != "H"), device=dev)

    def score(lv, Y, copies=False):
        """Y (..., n, 3) placed scored atoms -> (map z mean, clash mean)."""
        m = lv.rho(Y.reshape(-1, 3)).reshape(Y.shape[:-1]).mean(-1)
        k = grid(Y).mean(-1)
        if copies and ops_t:
            k = k + copy_clash(Y)
        return m, k

    def copy_clash(Y):
        """The placement against itself put on each NCS copy: mean over the scored atoms of max(0, COPY_D - d)^2."""
        out = 0.0
        for R, t in ops_t:
            Z = Y @ R.T + t
            d = torch.cdist(Y, Z)
            out = out + (COPY_D - d).clamp_min(0).pow(2).sum(-1).mean(-1)
        return out

    # 1. coarse: SO(3) x 7 shifts, chunked
    t1 = time.perf_counter()
    Rg = so3_grid(SWING_DEG, dev)
    sh = torch.zeros(7, 3, device=dev)
    for i in range(3):
        sh[1 + 2 * i, i], sh[2 + 2 * i, i] = SHIFT_STEP_A, -SHIFT_STEP_A
    n = len(Q)
    chunk = max(16, int(4e6 // max(1, n * len(sh))))
    S = torch.empty(len(Rg), len(sh), device=dev)
    with torch.no_grad():
        for i in range(0, len(Rg), chunk):
            Y = torch.einsum("rij,nj->rni", Rg[i:i + chunk], Q)[:, None] + c + sh[None, :, None]     # (r, 7, n, 3)
            m, k = score(lv_c, Y)
            S[i:i + chunk] = m - CLASH_W * k
        flat = S.reshape(-1)
        order = torch.argsort(flat, descending=True)[:max(SEEDS * 40, 400)]
        ri, si = order // len(sh), order % len(sh)
        Rc, Tc = Rg[ri], sh[si]
        CA = torch.einsum("rij,nj->rni", Rc, Qca) + Tc[:, None]
        keep = []
        for k in range(len(order)):                         # distinct seeds, best first
            if len(keep) >= SEEDS:
                break
            if keep:
                d = ((CA[keep] - CA[k]) ** 2).sum(-1).mean(-1).sqrt()
                if bool((d < DISTINCT_A).any()):
                    continue
            keep.append(k)
        kk = torch.as_tensor(keep, device=dev)
        R0, T0 = Rc[kk], Tc[kk]
        coarse_best = float(flat[order[0]])
    t_coarse = time.perf_counter() - t1

    # 2. local: Adam on (rotation x radius, shift) for every seed at once
    t2 = time.perf_counter()
    rg = float(Q.norm(dim=1).pow(2).mean().sqrt().clamp_min(3.0))
    p = torch.zeros(len(R0), 6, device=dev, requires_grad=True)

    def place(p, P):
        R = _rotvec(p[:, :3] / rg) @ R0
        return torch.einsum("kij,nj->kni", R, P) + c + T0[:, None] + p[:, None, 3:], R

    for lv, iters in ((lv_c, LOCAL_ITERS[0]), (lv_f, LOCAL_ITERS[1])):
        opt = torch.optim.Adam([p], lr=0.3)
        for it in range(iters):
            for g_ in opt.param_groups:
                g_["lr"] = 0.03 + 0.27 * 0.5 * (1 + math.cos(math.pi * it / max(iters - 1, 1)))
            opt.zero_grad()
            Y, _R = place(p, Q)
            m, k = score(lv, Y, copies=True)
            tt = (T0 + p[:, 3:]).norm(dim=1)
            e = -(m - CLASH_W * k) + 2.0 * (tt - SHIFT_MAX_A).clamp_min(0).pow(2)
            e.sum().backward()
            opt.step()
    t_local = time.perf_counter() - t2

    # 3. ranked at the resolution
    with torch.no_grad():
        Y, Rf = place(p, Q)
        m_r, k_r = score(lv_r, Y, copies=True)
        m_b, _ = score(lv_c, Y)
        final = m_r - CLASH_W * k_r
        Ym, _ = place(p, Qm)
        tf = T0 + p[:, 3:]
        Y0 = Q[None] + c
        m0, k0 = score(lv_r, Y0, copies=True)
        present = float(m0[0] - CLASH_W * k0[0])
    out = []
    for k in torch.argsort(final, descending=True).tolist():
        out.append(dict(anchor=int(anchor), residues=[int(r) for r in res], atoms=mov, x=Ym[k].cpu().double().numpy() + 0.0,
                        score=float(final[k]), map=float(m_r[k]), map_blur=float(m_b[k]), clash=float(k_r[k]),
                        rotation_deg=round(_angle_deg(Rf[k].cpu().double().numpy()), 1), shift_a=round(float(tf[k].norm()), 2),
                        ca=[int(i) for i in ca_l]))
    log(f"[swing] anchor {anchor}: {len(res)} residues, {len(mov)} atoms ({len(sc)} scored), {len(Rg)} x {len(sh)} coarse "
        f"placements, {len(R0)} seeds; present {present:.2f}, best {out[0]['score']:.2f} (coarse {coarse_best:.2f}); "
        f"grid {t_grid:.2f} s, coarse {t_coarse:.2f} s, local {t_local:.2f} s; copies {len(ops)}")
    return dict(cands=out, present=present, anchor=int(anchor), residues=res, atoms=mov,
                seconds=dict(grid=round(t_grid, 2), coarse=round(t_coarse, 2), local=round(t_local, 2)),
                placements=int(len(Rg) * len(sh)), seeds=int(len(R0)), copies=len(ops))


def candidates(eng, seg: dict, dev=None, log=None) -> dict:
    """Every anchor's placements ranked together, the best KEEP distinct ones (C-alpha rmsd of the shortest segment's
    residues >= DISTINCT_A)."""
    from .modelflex import blurred_level
    log = log or (lambda *a, **k: None)
    dev = eng.dev if dev is None else dev
    t0 = time.perf_counter()
    T = eng.T
    far = seg["anchors"][-1]
    res_all = list(range(seg["residues"][0], far)) if seg["side"] == "N" else list(range(far + 1, seg["residues"][-1] + 1))
    mov_all = _moving(eng, res_all, far, seg["side"])
    piv = eng.x[T.res_atoms[seg["anchor"]]["CA"]]
    reach = float(np.linalg.norm(eng.x[mov_all] - piv, axis=1).max()) + SHIFT_MAX_A + 4.0
    box = torch.as_tensor(np.stack([piv - reach, piv + reach]), dtype=torch.float32, device=dev)
    lv_c = blurred_level(eng, eng.tvol, BLUR_X * eng.res, box, dev=dev)
    lv_f = blurred_level(eng, eng.tvol, FINE_X * eng.res, box, dev=dev)
    lv_r = blurred_level(eng, eng.tvol, eng.res, box, dev=dev)
    t_lv = time.perf_counter() - t0
    runs = [_search_one(eng, seg, q, dev, lv_c, lv_f, lv_r, log) for q in seg["anchors"]]
    # one ranking: compare on the C-alphas of the shortest segment (common to every anchor's)
    base = runs[0]
    # (a nucleic acid's: C4' - with a hinge the runs move different atoms, so the key is always these common atoms)
    ca_atoms = [next(T.res_atoms[r][n] for n in ("CA", "C4'") if n in T.res_atoms[r]) for r in base["residues"]
                if any(n in T.res_atoms[r] for n in ("CA", "C4'"))]
    pool = []
    for run in runs:
        pos = {int(a): i for i, a in enumerate(run["atoms"])}
        for cnd in run["cands"]:
            cnd["key"] = cnd["x"][[pos[a] for a in ca_atoms]] if ca_atoms else cnd["x"]
            pool.append(cnd)
    pool.sort(key=lambda d: -d["score"])
    keep = []
    for cnd in pool:
        if len(keep) >= KEEP:
            break
        if any(k["key"].shape == cnd["key"].shape and np.sqrt(((k["key"] - cnd["key"]) ** 2).sum(1).mean()) < DISTINCT_A for k in keep):
            continue
        keep.append(cnd)
    x0 = eng.x[ca_atoms] if ca_atoms else None
    for k in keep:
        k["moved_a"] = round(float(np.sqrt(((k["key"] - x0) ** 2).sum(1).mean())), 2) if x0 is not None else None
    secs = round(time.perf_counter() - t0, 2)
    log(f"[swing] {len(keep)} candidates in {secs} s (levels {t_lv:.2f} s) on {dev}")
    return dict(cands=keep, present=runs[0]["present"],
                seconds=secs, levels_s=round(t_lv, 2), runs=[dict(anchor=r["anchor"], present=round(r["present"], 3),
                                                                    best=round(r["cands"][0]["score"], 3), seconds=r["seconds"],
                                                                    placements=r["placements"], seeds=r["seeds"],
                                                                    copies=r["copies"]) for r in runs],
                device=str(dev))


def swing_start(eng, r: int | None = None, residues=None, index: int | str = "best", hinge: int = 0, log=None,
                dev=None) -> tuple[dict, np.ndarray, dict]:
    """(zone = the candidate's segment + its anchor and HINGE_MEND residues inward, start coordinates = candidate
    `index` placed, a note). Candidates made once per segment, hinge and coordinates (eng._swing): "next" steps
    through them."""
    seg = segment(eng, r, residues, hinge)
    key = (tuple(seg["residues"]), tuple(seg["anchors"]), hash(np.asarray(eng.x, np.float32).tobytes()), id(eng.T),
           id(getattr(eng, "level", None)))
    c = getattr(eng, "_swing", None)
    if c is None or c[0] != key:
        c = (key, candidates(eng, seg, dev=dev, log=log))
        eng._swing = c
    C = c[1]
    n = len(C["cands"])
    if not n:
        raise ValueError("no placement of the segment was found")
    i = 0 if index in ("best", None) else int(index) % n
    cnd = C["cands"][i]
    xs = eng.x.copy()
    xs[cnd["atoms"]] = cnd["x"]
    a = cnd["anchor"]
    step = 1 if seg["side"] == "N" else -1
    lo, hi = seg["piece"]
    inner = [a + k * step for k in range(0, HINGE_MEND + 1) if lo <= a + k * step <= hi]
    z = eng.zone_of(sorted(set(cnd["residues"]) | set(inner)), xs)
    z.update(chosen=[int(cnd["residues"][-1] if seg["side"] == "N" else cnd["residues"][0])], diameter_a=0.0)
    note = dict(swing=[int(min(cnd["residues"])), int(max(cnd["residues"]))], side=seg["side"], anchor=int(a),
                candidate=i, candidates=n, score=round(cnd["score"], 3), map=round(cnd["map"], 3), clash=round(cnd["clash"], 3),
                present=round(C["present"], 3), rotation_deg=cnd["rotation_deg"], shift_a=cnd["shift_a"],
                moved_a=cnd.get("moved_a"), seconds=C["seconds"], device=C["device"], runs=C["runs"])
    return z, xs, note


def start(eng, r=None, residues=None, index="best", hinge: int = 0, weight=None, mend: str = "flex",
          rotamers: bool = False) -> dict:
    """The swing as the engine's running refinement: candidate `index` placed, then (mend) "flex" a flexible fit of the
    segment and its hinge (modelflex.FlexFit without the rigid search), "refine" the plain live refinement, "none" the
    placement as a proposal (Accept keeps it as it is)."""
    from . import modelflex
    if eng.live is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    if eng.pending is not None or eng.build_open is not None:
        raise ValueError("accept or reject the open edit first")
    t0 = time.perf_counter()
    seg = segment(eng, r, residues, hinge)
    n_mov = len(_moving(eng, seg["residues"], seg["anchors"][-1], seg["side"]))
    from .modelzone import GPU_MIN_ATOMS
    rt = eng.route(max(n_mov, GPU_MIN_ATOMS), "swing search")    # the search (batched: ~10^5 placements) on a GPU when one is free
    try:
        z, xs, note = swing_start(eng, r, residues, index, hinge, log=eng.log, dev=rt.dev if rt is not None else None)
    finally:
        if rt is not None:
            rt.release()
    note["search_s"] = round(time.perf_counter() - t0, 2)
    w = eng.weight if weight is None else float(weight)
    what = "swing"
    if mend == "none":
        s = eng.sub(z)
        out = eng.propose(z, s, eng.x[s.L].copy(), xs[s.L], what)
        out.update(note=note, weight=w)
        return out
    if mend == "refine":
        out = eng.live_start(z=z, x_start=xs, weight=w, rotamers=rotamers, what=what, note=note)
        out["note"] = note
        return out
    out = modelflex.start(eng, z, w, rotamers=rotamers, rigid=False, what=what, x_start=xs, note=note)
    out["note"] = note
    return out
