# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Volume warp over a tilt series (TomoPolish `volume_warp`): a smooth deformation of the sample over the exposure,
shared by all particles of a tilt series - the volume warp of M (Tegunov et al. 2021), written here from the paper's
description on the correlation surfaces of tomo_motion.

Model. In tilt series s, the sample point X (Å, the alignment frame) is displaced at accumulated dose e by

    F(X, e) = sum_{j, k} b_j(X) c_k(e) V_jk,        V_jk in R^3 (Å)

b_j: a tensor product of natural cubic splines (tomo_warp.spline_weights) on an nx x ny x nz grid spanning the
series' particles, c_k: a natural cubic spline on nt nodes spanning the series' doses (its tilts sorted by
pre-exposure: frames f = 0 .. F-1, doses e_f). The grid is written nx x ny x nz x nt. Particle p (refined centre X_p)
then sits in frame f at X_p + D_pf, and its image in tilt t (frame f(t), matrix A_t) moves by d_pt = [A_t D_pf]_xy.

Gauge. A displacement the same for every particle of a frame moves the tilt's image as a whole (its alignment shift,
TomoPolish's per-tilt fit), a rotation of the whole sample in a frame is the tilt's angles (TomoAlign, tilt_rotation),
and a displacement constant over the frames is the particle's refined position. These are removed from F:

    D_pf = F(X_p, e_f) - (t_f + omega_f x (X_p - X_c)) - m_p

t_f, omega_f (a rigid motion per frame, X_c the centroid of the block's fitted particles) and m_p (a constant per
particle) together the least-squares fit to F over the frames each particle has an image in (tomo_motion.
gauge_weights; the rigid motions from the fitted particles only): `gauge_solver`. With every particle in every frame
this is the rigid fit per frame followed by each particle's time mean; with uneven frame sets the two are coupled and
solved together. The per-frame rotation is always removed, also when TomoPolish's tilt_rotation is off (the tilts'
angles then stay as TomoAlign left them, and the field holds no rotation of the whole sample either). The field
fitted is therefore the deformation of the sample (strain, bending, depth-dependent shear) as it grows over the
exposure; the shifts and angles of the tilts stay as they are.

Gold standard. One field per tilt series and half set (a block): its parameters are fitted to half set h's images
only (the correlation surfaces of tomo_motion: each image against its own half map), one L-BFGS run per half set, and
each block's grid is chosen by its own held-out particles: the two halves never share a field parameter or a grid
choice. Not split by half set (TomoPolish's, before the field): the correlation surfaces are centred on the per-tilt
warp fitted from all particles, and each tilt's amplitude a_t is fitted from all of them.

Likelihood. tomo_motion's: per image the correlation surface S_pt(d) about its start (the tilt's per-tilt shift /
warp), read by bicubic interpolation, log-likelihood 2 a_t S_pt(d_pt); prior V ~ N(0, sigma_a^2) per component (with the
gauge, it holds the parts the images do not see at zero). Fitted by L-BFGS over every block at once.

Model choice, block by block (`choose`). The grids of LADDER up to the requested one are fitted on 80 % of each
block's particles; the other 20 % (held out) are scored at the field evaluated at their own positions, against no
field. Each block keeps, among the grids whose held-out gain is >= MIN_Z standard errors above zero (paired per
particle: the same images under two models), the one with the largest gain, else no field; a block of fewer than
MIN_BLOCK particles gets none (a grid shared by every block gave a still 10-particle series beside a deforming one
1.1 Å rms of noise). The chosen grids are then fitted on all particles.
"""
from __future__ import annotations

import math
import time

import numpy as np
import torch

from . import _lbfgs
from . import tomo_warp as tw

LADDER = ((2, 2, 1, 2), (2, 2, 2, 2), (3, 3, 2, 2), (3, 3, 2, 3), (3, 3, 2, 4), (3, 3, 3, 4), (4, 4, 3, 5),
          (5, 5, 3, 6))                     # grids tried in this order (nx, ny, nz, nt), up to the requested one
AUTO = LADDER[-1]                          # volume_warp "auto": the whole ladder (the held-out test stops it; on the
                                           # tube-surface STA set the ten largest of its 33 blocks chose 5x5x3x6;
                                           # with one grid for all, the gain still rose at 3x3x2x4 - +2,216 nats -
                                           # and at 5x5x3x6 - +3,521 nats)
MIN_Z = 3.0                                # the chosen grid's held-out gain over no field: >= this many standard errors
SIGMA_A = 5.0                              # prior sd of the control values (Å)
WALL = 100.0                               # nats / Å^2 beyond 0.9 x the surfaces' range (as tomo_motion)
RIDGE = 1e-6                               # rigid-motion least squares: ridge relative to each diagonal entry (one
                                           # relative to the trace, as before, was ~0.5 n against the translations'
                                           # n - the rotations' r^2 ~ 1e6 Å^2 dominate it - and left a third of each
                                           # frame's translation in the field)
MIN_BLOCK = 50                             # particles of a block (a series' half set) below which it gets no field:
                                           # 5x5x3x6 is 1,350 parameters, and 20 % held out of 50 is 10 particles to
                                           # test it on (the STA benchmark had 11 of 33 blocks with 1 - 33 particles
                                           # beside blocks of up to 2,575; a pooled grid gave a still 10-particle
                                           # series 1.1 Å rms of noise)


# ------------------------------------------------------------------------------------------------ the grid
def parse_grid(spec) -> tuple | None:
    """A volume_warp setting -> its largest grid (nx, ny, nz, nt), None when off: "" / "off" / "0" / "none" off,
    "auto" AUTO, "NxNxNxN" (e.g. "3x3x2x4": x, y, z, dose nodes). Refuses anything else."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if s in ("", "off", "0", "none", "false", "no"):
        return None
    if s in ("auto", "on", "true", "yes"):
        return AUTO
    parts = s.replace("*", "x").replace(",", "x").split("x")
    try:
        g = tuple(int(p) for p in parts)
    except ValueError:
        g = ()
    if len(g) != 4 or min(g) < 1 or max(g) > 8 or g[3] < 2 or max(g[:3]) < 2:
        raise ValueError(f"volume_warp {spec!r}: 'auto', 'off' or a grid nx x ny x nz x nt such as 3x3x2x4 (each 1-8, "
                         "at least 2 dose nodes and 2 nodes along some axis)")
    return g


def ladder(maxg: tuple) -> list:
    """The grids of LADDER within maxg (each axis <= maxg's), then maxg itself when it is not among them."""
    out = [g for g in LADDER if all(a <= b for a, b in zip(g, maxg))]
    if tuple(maxg) not in out:
        out.append(tuple(maxg))
    return out


def grid_name(g) -> str:
    return "x".join(str(int(v)) for v in g) if g else "none"


def spatial_weights(X: np.ndarray, lo: np.ndarray, hi: np.ndarray, g: tuple) -> np.ndarray:
    """Weights (n, nz * ny * nx) (row-major z, y, x) of the spatial control values at positions X (n, 3) Å, the grid
    spanning lo .. hi (3,) Å."""
    X = np.asarray(X, np.float64).reshape(-1, 3)
    u = (X - lo) / np.maximum(hi - lo, 1e-6)
    wx = tw.spline_weights(u[:, 0], int(g[0]))
    wy = tw.spline_weights(u[:, 1], int(g[1]))
    wz = tw.spline_weights(u[:, 2], int(g[2]))
    return (wz[:, :, None, None] * wy[:, None, :, None] * wx[:, None, None, :]).reshape(len(X), -1)


def temporal_weights(e: np.ndarray, e0: float, e1: float, nt: int) -> np.ndarray:
    """Weights (F, nt) of the dose nodes at doses e (F,), the nodes spanning e0 .. e1."""
    e = np.asarray(e, np.float64).reshape(-1)
    return tw.spline_weights((e - e0) / max(e1 - e0, 1e-6), int(nt))


def rigid_basis(X: np.ndarray, Xc: np.ndarray) -> np.ndarray:
    """R (n, 3, 6): the displacement t + omega x (X - Xc) of each position is R @ (t, omega)."""
    r = np.asarray(X, np.float64) - Xc
    R = np.zeros((len(r), 3, 6))
    R[:, :, :3] = np.eye(3)
    R[:, 0, 4], R[:, 0, 5] = r[:, 2], -r[:, 1]           # omega x r = (wy rz - wz ry, wz rx - wx rz, wx ry - wy rx)
    R[:, 1, 3], R[:, 1, 5] = -r[:, 2], r[:, 0]
    R[:, 2, 3], R[:, 2, 4] = r[:, 1], -r[:, 0]
    return R


def rigid_projector(R: np.ndarray) -> np.ndarray:
    """Q (6, 3 n): the rigid motion (t, omega) closest (least squares, a small ridge) to displacements (n, 3) flattened
    row-major, of positions whose rigid_basis is R (n, 3, 6)."""
    A = R.reshape(-1, 6)
    N = A.T @ A
    return np.linalg.solve(N + RIDGE * np.diag(np.maximum(np.diag(N), 1e-30)), A.T)


def gauge_solver(R: np.ndarray, wr: np.ndarray, wm: np.ndarray) -> np.ndarray:
    """The gauge of a block as one least-squares problem: displacements F_pf (n, F, 3) minus R_p c_f (a rigid motion
    per frame) minus m_p (a constant per particle), sum_pf w_pf |F_pf - R_p c_f - m_p|^2 least, w_pf = 1 where
    particle p has an image in frame f. With every particle in every frame this is the rigid fit per frame followed by
    the time mean; with uneven frame sets the two are coupled (removing the time means after the rigid fit leaves a
    rigid motion in every frame, removing that again a time mean: alternating them does not settle). m eliminated:
    c = M^+ b, b_f = sum_p wr_pf R_p^T (F_pf - sum_g wm_pg F_pg), M_fg = delta_fg sum_p wr_pf R_p^T R_p -
    sum_p wr_pf wm_pg R_p^T R_p (R (n, 3, 6) rigid_basis; wr (n, F): the particles the rigid motion is fitted to, in
    the frames they are seen in; wm (n, F): each particle's time-mean weights, rows summing to 1). Returns M^+
    (6 F, 6 F): its null space - a rigid motion the same in every frame, which the m_p take up - left out."""
    k = wr.sum(1) > 0
    L = float(np.sqrt((R[k][:, 0, 4] ** 2 + R[k][:, 0, 5] ** 2 + R[k][:, 1, 3] ** 2).mean())) if k.any() else 1.0
    sc = np.r_[np.ones(3), np.full(3, 1.0 / max(L, 1e-6))]                 # rotations in radians x L: Å like t
    Rs = R * sc
    RtR = np.einsum("pdq,pdr->pqr", Rs, Rs)                                             # (n, 6, 6)
    F = wr.shape[1]
    M = -np.einsum("pf,pg,pqr->fqgr", wr, wm, RtR)
    M[np.arange(F), :, np.arange(F), :] += np.einsum("pf,pqr->fqr", wr, RtR)
    M = M.reshape(6 * F, 6 * F)
    M = 0.5 * (M + M.T)
    w, U = np.linalg.eigh(M)
    keep = w > max(float(w.max()), 1e-30) * 1e-9
    S = np.tile(sc, F)
    return S[:, None] * ((U[:, keep] / w[keep]) @ U[:, keep].T) * S[None, :]


# ------------------------------------------------------------------------------------------------ the blocks
class Block:
    """One tilt series' half set: its particles (indices into md.X), the field's grid and spans, the spline weights at
    its particles and frames, and the gauge (`gauge_solver`: the rigid motion of each frame from its fitted particles
    and the time mean of every particle, solved together)."""

    def __init__(self, md, s: int, h: int, idx: np.ndarray, g: tuple, lo: np.ndarray, hi: np.ndarray,
                 fit_p: np.ndarray, gw: torch.Tensor):
        dev = md.dev
        self.series, self.half, self.g = int(s), int(h), tuple(int(v) for v in g)
        self.idx_np = np.asarray(idx, np.int64)
        self.idx = torch.as_tensor(self.idx_np, device=dev)
        self.lo, self.hi = np.asarray(lo, np.float64), np.asarray(hi, np.float64)
        e = md.doses[int(s)]
        self.e0, self.e1, self.Fs = float(e[0]), float(e[-1]), len(e)
        X = md.X[self.idx_np]
        self.J = int(g[0] * g[1] * g[2])
        self.Ws = torch.as_tensor(spatial_weights(X, self.lo, self.hi, g), dtype=torch.float32, device=dev)
        self.Wt = torch.as_tensor(temporal_weights(e, self.e0, self.e1, g[3]), dtype=torch.float32, device=dev)
        fit_local = np.flatnonzero(np.asarray(fit_p, bool)[self.idx_np])
        if not len(fit_local):
            fit_local = np.arange(len(self.idx_np))
        self.Xc = X[fit_local].mean(0)
        R = rigid_basis(X, self.Xc)
        self.R = torch.as_tensor(R, dtype=torch.float32, device=dev)                                   # (n_b, 3, 6)
        seen = (gw[self.idx][:, :self.Fs] > 0).cpu().numpy()                                           # (n_b, F_s)
        Wr = np.zeros_like(seen, dtype=np.float64)
        Wr[fit_local] = seen[fit_local]
        self.wr = torch.as_tensor(Wr, dtype=torch.float32, device=dev)          # the rigid fit: fitted, seen
        wm = seen / np.maximum(seen.sum(1, keepdims=True), 1)
        self.gw = torch.as_tensor(wm, dtype=torch.float32, device=dev)          # the time mean: each one's frames
        self.Minv = torch.as_tensor(gauge_solver(R, Wr, wm), dtype=torch.float32, device=dev)

    def displacements(self, V: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """D (n_b, F_s, 3) of the block's particles for control values V (nt, J, 3), and the rigid motions removed
        (F_s, 6)."""
        # (time first: no particles x nodes x frames x time-nodes intermediate)
        Fv = torch.einsum("pj,fjd->pfd", self.Ws, torch.einsum("fk,kjd->fjd", self.Wt, V))
        Fc = Fv - (self.gw[:, :, None] * Fv).sum(1, keepdim=True)
        c = (self.Minv @ torch.einsum("pf,pdq,pfd->fq", self.wr, self.R, Fc).reshape(-1)).reshape(self.Fs, 6)
        G = Fv - torch.einsum("pdq,fq->pfd", self.R, c)
        return G - (self.gw[:, :, None] * G).sum(1, keepdim=True), c


def block_keys(md) -> list:
    """[(series, half set, particle indices)] of every block a field can be fitted to (particles, > 1 frame)."""
    out = []
    for s in np.unique(md.series):
        for h in np.unique(md.half):
            idx = np.flatnonzero((md.series == s) & (md.half == h))
            if len(idx) and len(md.doses[int(s)]) > 1:
                out.append((int(s), int(h), idx))
    return out


def make_blocks(md, grids, fit_p: np.ndarray | None = None) -> list:
    """Block per (series, half set) of md's particles: grids = one grid for every block or {(series, half): grid}
    (blocks not named, or None: no field); fit_p (n,) bool: the particles the field is fitted on (the rigid gauge from
    them); None: all. The grid spans the block's own particles (its half set's positions only)."""
    from . import tomo_motion as tm
    fit_p = np.ones(md.n, bool) if fit_p is None else np.asarray(fit_p, bool)
    gw = tm.gauge_weights(md)
    out = []
    for s, h, idx in block_keys(md):
        g = grids.get((s, h)) if isinstance(grids, dict) else grids
        if g is None:
            continue
        X = md.X[idx]
        lo = X.min(0)
        out.append(Block(md, s, h, idx, g, lo, lo + np.maximum(X.max(0) - lo, 1.0), fit_p, gw))
    return out


# ------------------------------------------------------------------------------------------------ the fit
def assemble(md, blocks: list, Vs: list) -> torch.Tensor:
    """D (n, F, 3) of every particle (zeros outside the blocks)."""
    D = torch.zeros((md.n, md.F, 3), device=md.dev)
    for b, V in zip(blocks, Vs):
        Db, _ = b.displacements(V)
        D = D.index_put((b.idx[:, None], torch.arange(b.Fs, device=md.dev)[None]), Db, accumulate=True)
    return D


def fit(md, grids, fit_p: np.ndarray | None = None, sigma_a: float = SIGMA_A, iters: int = 200,
        log=None, images: np.ndarray | None = None) -> dict:
    """The fields (grids: one grid for every block or {(series, half): grid}, make_blocks) maximising the
    log-likelihood of the images of the particles fit_p (n,) bool (None: all; images (N,) bool: only these images)
    plus the prior, each half set on its own (its blocks, its images: one L-BFGS run per half set, so neither half's
    images reach the other's field parameters, not even through a shared line search). Returns dict(D (n, F, 3) Å -
    every particle of a block, held-out ones too, at its own position; zero outside the blocks -, blocks, V
    [(nt, J, 3) per block], rigid [(F_s, 6) per block], loss, grids {(series, half): grid})."""
    dev = md.dev
    fit_p = np.ones(md.n, bool) if fit_p is None else np.asarray(fit_p, bool)
    blocks = make_blocks(md, grids, fit_p)
    Vs = [torch.zeros((int(b.g[3]), b.J, 3), device=dev, requires_grad=True) for b in blocks]
    use = np.ones(len(md.p_np), bool) if images is None else np.asarray(images, bool)
    from . import gpu
    wd = gpu.wide(dev)
    R = 0.9 * md.range_a
    t0 = time.time()
    loss, n_img = 0.0, 0
    for h in np.unique(md.half):
        mine = [i for i, b in enumerate(blocks) if b.half == int(h)]
        inb = np.zeros(md.n, bool)
        for i in mine:
            inb[blocks[i].idx_np] = True
        img = np.flatnonzero(fit_p[md.p_np] & inb[md.p_np] & use)
        if not mine or not len(img):
            continue
        bl, Vh = [blocks[i] for i in mine], [Vs[i] for i in mine]
        sel = torch.as_tensor(img, device=dev)
        p_img, f_img, B_img = md.p[sel], md.f[sel], md.B[sel]
        base = None if getattr(md, "base", None) is None else md.base[sel]
        scale = 1.0 / len(img)

        def objective():
            D = assemble(md, bl, Vh)
            d = torch.einsum("nij,nj->ni", B_img, D[p_img, f_img])
            dr = d if base is None else d + base
            prior = sum(((V ** 2).sum() for V in Vh), torch.zeros((), device=dev)) / (2 * sigma_a ** 2)
            f = -md.ll(d, sel).to(wd).sum() + prior.to(wd) + WALL * (torch.relu(dr.abs() - R) ** 2).to(wd).sum()
            return f * scale

        opt = torch.optim.LBFGS(Vh, lr=1.0, max_iter=iters, max_eval=int(iters * 1.5), history_size=20,
                                tolerance_grad=1e-9, tolerance_change=1e-14, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            f = objective()
            f.backward()
            return f
        _lbfgs.minimize(opt, closure)
        with torch.no_grad():
            loss += float(objective()) / scale
        n_img += len(img)
    with torch.no_grad():
        D = assemble(md, blocks, Vs)
        rig = [b.displacements(V)[1] for b, V in zip(blocks, Vs)]
    gr = {(b.series, b.half): b.g for b in blocks}
    if log is not None:
        log(f"[volume warp] {len(blocks)} blocks ({', '.join(sorted({grid_name(v) for v in gr.values()}))}) fitted on "
            f"{n_img:,} images: loss {loss:.1f} ({time.time() - t0:.1f} s)")
    return dict(D=D.detach(), blocks=blocks, V=[V.detach() for V in Vs], rigid=[c.detach() for c in rig], loss=loss,
                grids=gr)


def particle_ll(md, D: torch.Tensor, parts: np.ndarray) -> np.ndarray:
    """Log-likelihood (nats) per particle (n,) of the images of the particles parts (n,) bool at displacements D
    (n, F, 3) (zero for the others)."""
    from . import gpu
    from . import tomo_motion as tm
    sel = torch.as_tensor(np.flatnonzero(np.asarray(parts, bool)[md.p_np]), device=md.dev)
    wd = gpu.wide(md.dev)
    with torch.no_grad():
        v = md.ll(tm.image_displacements(md, D, sel), sel)
        return torch.zeros(md.n, dtype=wd, device=md.dev).index_add_(0, md.p[sel], v.to(wd)).cpu().numpy() \
            .astype(np.float64)


def choose(md, maxg: tuple, sigma_a: float = SIGMA_A, holdout: float = 0.2, seed: int = 0, iters: int = 200,
           min_block: int = None, log=print) -> dict:
    """The grid of each block (a series' half set) by its own held-out particles: holdout of every block's particles
    held out, every grid of ladder(maxg) fitted on the others, each held-out particle's log-likelihood at its block's
    field (evaluated at its own position, the gauge of the fitted ones) minus at no field. A block keeps the grid with
    the largest gain among those >= MIN_Z standard errors above zero (paired per particle), else no field; it stops
    after two grids in a row that gain less than its best so far. Blocks of fewer than min_block (MIN_BLOCK)
    particles get no field (too few to fit a field or to test one). Returns dict(grids {(series, half): grid} of the
    blocks with a field, gain, z - the held-out particles of those blocks at their grids, together -, heldout
    (particles held out), blocks [per block: series, half, particles, heldout, grid, gain, z, table [(grid, gain, z)],
    rejected (best gain below MIN_Z) or skipped (too small)])."""
    from . import tomo_motion as tm
    min_block = MIN_BLOCK if min_block is None else int(min_block)
    keys = block_keys(md)
    key_of = np.full(md.n, -1, np.int64)
    for i, (_, _, idx) in enumerate(keys):
        key_of[idx] = i
    ho = tw.holdout_split(key_of, holdout, seed)               # (each block's own share)
    tr = ~ho
    base = particle_ll(md, torch.zeros((md.n, md.F, 3), device=md.dev), ho)
    st = []
    for s_, h_, idx in keys:
        e = dict(series=s_, half=h_, particles=int(len(idx)), heldout=int(ho[idx].sum()), grid="none", gain=0.0,
                 z=0.0, table=[])
        if len(idx) < min_block:
            e["skipped"] = f"fewer than {min_block} particles"
        st.append(dict(e=e, best=None, top=-np.inf, worse=0, active=len(idx) >= min_block, gp=None))
    for g in ladder(maxg):
        act = [i for i, b in enumerate(st) if b["active"]]
        if not act:
            break
        out = fit(md, {keys[i][:2]: g for i in act}, tr, sigma_a, iters)
        gp_all = particle_ll(md, out["D"], ho) - base
        n_pass, tot = 0, 0.0
        for i in act:
            b = st[i]
            gp = gp_all[ho & (key_of == i)]
            gain, z = float(gp.sum()), tm.gain_z(gp)
            tot += gain
            b["e"]["table"].append((grid_name(g), round(gain, 2), round(z, 2)))
            if z >= MIN_Z and (b["best"] is None or gain > b["best"][1]):
                b["best"], b["gp"] = (g, gain, z), gp
            n_pass += z >= MIN_Z
            if gain > b["top"]:
                b["top"], b["worse"] = gain, 0
            else:
                b["worse"] += 1
                b["active"] = b["worse"] < 2                  # two finer grids in a row did not gain: stop
        log(f"[volume warp] grid {grid_name(g)}: {len(act)} blocks, held-out particles gain {tot:+.1f} nats; "
            f"{n_pass} of them >= {MIN_Z:g} standard errors above zero")
    grids, gps = {}, []
    for (s_, h_, _), b in zip(keys, st):
        e = b["e"]
        if b["best"] is not None:
            g, gain, z = b["best"]
            grids[(s_, h_)] = tuple(g)
            gps.append(b["gp"])
            e.update(grid=grid_name(g), gain=round(gain, 2), z=round(z, 2))
        elif e["table"]:
            k = int(np.argmax([t[1] for t in e["table"]]))
            e["rejected"] = dict(grid=e["table"][k][0], gain=e["table"][k][1], z=e["table"][k][2])
    gp = np.concatenate(gps) if gps else np.zeros(0)
    out = dict(grids=grids, gain=round(float(gp.sum()), 2), z=round(tm.gain_z(gp), 2) if len(gp) else 0.0,
               heldout=int(ho.sum()), blocks=[b["e"] for b in st])
    n_kept = sum(len(idx) for (s_, h_, idx) in keys if (s_, h_) in grids)
    log(f"[volume warp] {len(grids)} of {len(keys)} blocks (series x half set) keep a field ({n_kept:,} of "
        f"{md.n:,} particles); {sum('skipped' in b['e'] for b in st)} have fewer than {min_block} particles")
    return out


# ------------------------------------------------------------------------------------------------ evaluation, output
def field_at(block: Block, V: torch.Tensor, rigid: torch.Tensor, X: np.ndarray) -> np.ndarray:
    """The gauged field (n, F_s, 3) Å of a fitted block at positions X (n, 3) - the time mean over all the series'
    frames removed (uniform weights): for figures and files."""
    Ws = torch.as_tensor(spatial_weights(X, block.lo, block.hi, block.g), dtype=torch.float32, device=V.device)
    Fv = torch.einsum("pj,fjd->pfd", Ws, torch.einsum("fk,kjd->fjd", block.Wt, V))
    R = torch.as_tensor(rigid_basis(X, block.Xc), dtype=torch.float32, device=V.device)
    G = Fv - torch.einsum("pdq,fq->pfd", R, rigid)
    return (G - G.mean(1, keepdim=True)).cpu().numpy().astype(np.float64)


def save_fields(path: str, md, out: dict, names: dict | None = None) -> None:
    """Every block's field in one .npz: per block series, half, grid, spans (lo, hi), dose span, the centroid of the
    rigid gauge, control values V (nt, nz * ny * nx, 3) Å, the rigid motions removed (F_s, 6) and the series' doses."""
    d = {}
    for i, (b, V, c) in enumerate(zip(out["blocks"], out["V"], out["rigid"])):
        k = f"b{i:03d}_"
        d.update({k + "series": np.int64(b.series), k + "half": np.int64(b.half), k + "grid": np.asarray(b.g, np.int64),
                  k + "lo": b.lo, k + "hi": b.hi, k + "dose": np.asarray(md.doses[b.series], np.float64),
                  k + "xc": b.Xc, k + "V": V.cpu().numpy().astype(np.float32),
                  k + "rigid": c.cpu().numpy().astype(np.float32)})
        if names:
            d[k + "name"] = np.asarray(str(names.get(b.series, b.series)))
    d["blocks"] = np.int64(len(out["blocks"]))
    np.savez_compressed(path, **d)


def displacement_summary(md, D: np.ndarray, pre_img: np.ndarray) -> dict:
    """rms (Å) of the field's image displacements about each tilt's mean by pre-exposure tercile, of the 3D
    displacements by frame third and by depth tercile (z about the series' median), over the images that exist."""
    from . import tomo_motion as tm
    B = md.B.cpu().numpy().astype(np.float64)
    st = tm.displacement_stats(D, pre_img, md.p_np, md.f_np, md.t_np, B)
    seen = np.zeros(D.shape[:2], bool)
    seen[md.all_p, md.all_f] = True
    mag = np.sqrt((D ** 2).sum(-1))
    z = md.X[:, 2].copy()
    for s in np.unique(md.series):
        k = md.series == s
        z[k] -= np.median(z[k])
    depth = []
    edges = np.unique(np.r_[-np.inf, np.percentile(z, [33.3, 66.7]), np.inf])
    for lo, hi in zip(edges[:-1], edges[1:]):
        kp = (z >= lo) & (z < hi)
        v = mag[kp][seen[kp]]
        if v.size:
            depth.append(dict(z_from_a=round(float(max(lo, z.min())), 1), z_to_a=round(float(min(hi, z.max())), 1),
                              rms_a=round(float(np.sqrt((v ** 2).mean())), 3)))
    F = D.shape[1]
    thirds = []
    for a, b in ((0, F // 3), (F // 3, 2 * F // 3), (2 * F // 3, F)):
        v = mag[:, a:b][seen[:, a:b]]
        if v.size:
            thirds.append(dict(frames=f"{a + 1}-{b}", rms_a=round(float(np.sqrt((v ** 2).mean())), 3)))
    return dict(image_about_tilt_mean_rms_a=st["about_tilt_mean_rms_a"], image_by_dose=st["by_dose"],
                rms_3d_a=round(float(np.sqrt((mag[seen] ** 2).mean())), 3) if seen.any() else 0.0,
                by_frames=thirds, by_depth=depth)


# ------------------------------------------------------------------------------------------------ TomoPolish
def polish_volume_warp(md, spec, sigma_a: float = SIGMA_A, holdout: float = 0.2, min_block: int = None,
                       log=print) -> tuple:
    """TomoPolish's volume warp on its motion data: each block's grid chosen by its own held-out particles (spec: the
    volume_warp setting, the largest grid), then fitted on all its particles. Returns (D (n, F, 3) float64 Å - zeros
    where no grid gains -, the fit's dict or None, the summary)."""
    maxg = parse_grid(spec)
    t0 = time.time()
    ch = choose(md, maxg, sigma_a, holdout, min_block=min_block, log=log)
    names = [grid_name(g) for g in ch["grids"].values()]
    n_of = {(b["series"], b["half"]): b["particles"] for b in ch["blocks"]}
    by = {}
    for k, g in ch["grids"].items():
        by[grid_name(g)] = by.get(grid_name(g), 0) + n_of[k]
    summ = dict(requested=grid_name(maxg), grid=max(by, key=by.get) if by else "none",
                grids={k: names.count(k) for k in sorted(set(names))}, heldout_gain=ch["gain"], heldout_z=ch["z"],
                heldout_particles=ch["heldout"], particles_with_field=int(sum(by.values())),
                min_block=MIN_BLOCK if min_block is None else int(min_block), blocks=ch["blocks"])
    if not ch["grids"]:
        log("[volume warp] no block gains on its held-out particles: no field (positions as before)")
        summ["seconds"] = round(time.time() - t0, 1)
        return np.zeros((md.n, md.F, 3)), None, summ
    out = fit(md, ch["grids"], None, sigma_a, log=log)
    D = out["D"].cpu().numpy().astype(np.float64)
    summ["seconds"] = round(time.time() - t0, 1)
    return D, out, summ


def heldout_frames_field(md, out: dict, train: np.ndarray, sigma_a: float = SIGMA_A, log=None) -> torch.Tensor:
    """The field of a fit (its blocks' grids) fitted again on the training images train (N,) bool only - the base for
    a held-out test of motion on top (tomo_motion.choose scores the other images: a field fitted on them too would
    already hold what they show). Returns its image displacements (N, 2) Å."""
    from . import tomo_motion as tm
    o = fit(md, out["grids"], None, sigma_a, log=log, images=train)
    return tm.image_displacements(md, o["D"])


# ------------------------------------------------------------------------------------------------ figure
def _themed(fn):
    from .plotstyle import themed
    return themed(fn)


@_themed
def volume_warp_figure(path: str, md, out: dict, names: dict | None = None, title: str = "") -> None:
    """The field of the series with the most particles (its half set 1): arrows of the in-plane part on a 7 x 7 grid
    at three depths (bottom, middle, top of its particles) and three doses (first, middle, last frame), the z part as
    colour; then the rms of every block's field over its particles, frame by frame."""
    import matplotlib.pyplot as plt
    from . import plotstyle as ps
    from .plotstyle import T
    blocks = out["blocks"]
    if not blocks:
        return
    i0 = max(range(len(blocks)), key=lambda i: (len(blocks[i].idx_np), -blocks[i].half))
    b, V, c = blocks[i0], out["V"][i0], out["rigid"][i0]
    xs = np.linspace(b.lo[0], b.hi[0], 7)
    ys = np.linspace(b.lo[1], b.hi[1], 7)
    zs = (b.lo[2], 0.5 * (b.lo[2] + b.hi[2]), b.hi[2])
    frames = (0, b.Fs // 2, b.Fs - 1)
    Xg, Yg = np.meshgrid(xs, ys, indexing="xy")
    fields = []
    for z in zs:
        P = np.c_[Xg.reshape(-1), Yg.reshape(-1), np.full(Xg.size, z)]
        fields.append(field_at(b, V, c, P))                          # (49, F_s, 3)
    vmax = max(1e-3, max(float(np.abs(f[:, list(frames), 2]).max()) for f in fields))
    amax = max(1e-3, max(float(np.hypot(f[:, list(frames), 0], f[:, list(frames), 1]).max()) for f in fields))
    span = max(b.hi[0] - b.lo[0], b.hi[1] - b.lo[1], 1.0)
    sc = 0.12 * span / amax                                           # the longest arrow: 12 % of the span
    # columns: the 3 doses, the colour bar, a spacer (the bar's label and the curve's axis label), the rms curves
    fig, axs = plt.subplots(3, 6, figsize=(14.5, 9.6), gridspec_kw=dict(width_ratios=[1, 1, 1, 0.06, 0.28, 1.3]))
    fig.subplots_adjust(left=0.06, right=0.97, top=ps.top(fig, 0.86), bottom=0.07, wspace=0.3, hspace=0.38)
    from matplotlib.ticker import MaxNLocator
    e = md.doses[b.series]
    im = None
    for r, (z, f) in enumerate(zip(zs, fields)):
        for cidx, fr in enumerate(frames):
            a = axs[r][cidx]
            u, v, w = f[:, fr, 0], f[:, fr, 1], f[:, fr, 2]
            im = a.scatter(Xg.reshape(-1), Yg.reshape(-1), c=w, cmap=T.diverging_cmap, vmin=-vmax, vmax=vmax, s=36,
                           edgecolors="none")
            a.quiver(Xg.reshape(-1), Yg.reshape(-1), u * sc, v * sc, angles="xy", scale_units="xy", scale=1,
                     color=T.ink, width=0.006)
            a.set_aspect("equal")
            a.set_xlim(b.lo[0] - 0.1 * span, b.hi[0] + 0.1 * span)
            a.set_ylim(b.lo[1] - 0.1 * span, b.hi[1] + 0.1 * span)
            a.set_title(f"z {z:+.0f} Å · {e[fr]:.0f} e/Å²", fontsize=9)
            a.tick_params(labelsize=7)
            a.xaxis.set_major_locator(MaxNLocator(4))
            a.yaxis.set_major_locator(MaxNLocator(4))
            if r == 2:
                a.set_xlabel("x (Å)")
            if cidx == 0:
                a.set_ylabel("y (Å)")
    gs = axs[0][3].get_gridspec()
    for r in range(3):
        for k in (3, 4, 5):
            axs[r][k].remove()
    if im is not None:
        cb = fig.colorbar(im, cax=fig.add_subplot(gs[:, 3]))
        cb.set_label("z displacement (Å)")
    a = fig.add_subplot(gs[:, 5])
    D = out["D"].cpu().numpy() if torch.is_tensor(out["D"]) else np.asarray(out["D"])
    seen = np.zeros(D.shape[:2], bool)
    seen[md.all_p, md.all_f] = True
    for i, bb in enumerate(blocks):
        Db = D[bb.idx_np, :bb.Fs]
        sb = seen[bb.idx_np, :bb.Fs]
        mag2 = (Db ** 2).sum(-1)
        rms = np.where(sb.any(0), np.sqrt((mag2 * sb).sum(0) / np.maximum(sb.sum(0), 1)), np.nan)
        hl = i == i0
        a.plot(md.doses[bb.series], rms, "-", lw=1.6 if hl else 0.7, color=T.series[0] if hl else T.ink3,
               alpha=1.0 if hl else 0.5, zorder=3 if hl else 1)
    a.set(xlabel="pre-exposure (e/Å²)", ylabel="rms displacement (Å)", title="every series and half set")
    ps.grid_y(a)
    name = (names or {}).get(b.series, f"series {b.series}")
    ps.title(fig, title or "volume warp", f"{name}, half set {b.half + 1}, grid {grid_name(b.g)}; arrows: in-plane "
             f"(longest {amax:.2f} Å), colour: z")
    fig.savefig(path)
    plt.close(fig)
