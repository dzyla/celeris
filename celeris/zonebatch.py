# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Many small zones of one model relaxed and scored in one evaluation (the rotamer search's and the peptide flips'
per-residue comparisons, modelrefine.score_rotamer_candidates, for many residues at once).

A zone is a residue's moving atoms in a fixed shell; each candidate pose of each zone is a slot. Every slot is a
separate copy of its zone's atoms in one union system: no slot sees another, so a slot's energy, gradient and L-BFGS
path are those of the zone evaluated alone (to float rounding: the sums run in another order), while one evaluation
serves every slot. A zone of ~10 moving atoms costs ~300 tensor operations per evaluation and gradient whatever its
size; relaxing them one after another spent two thirds of a refinement there.

    ZoneIndex(T)            rows of each restraint table by atom: a zone's terms in time O(zone), not O(model)
    zone(T, zi, L, moving)  the restraints of a zone that touch a moving atom (modelzone.Sub's, as plain arrays)
    lbfgs_many(...)         torch.optim.LBFGS with the strong-Wolfe line search, every slot its own path, the vector
                            arithmetic of all slots in one tensor
    score_many(...)         score_rotamer_candidates for a list of (moving atoms, candidates) against one model

Only what moves is evaluated: the hydrogens whose position depends on a moving atom (the others are placed once), the
contacts that touch a moving atom or such a hydrogen (the others are constant: an energy here is the zone's less that
constant, the same for every candidate of a zone, so differences between candidates are unchanged).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import torch

from . import modelrefine as mr
from .restraints import Tensors, _nh, ride

TABLES = ("bonds", "angles", "tors", "chir", "omega", "cbeta")
CUT_ON_CPU = False      # score_many reads each zone's own cut of a level that is on the CPU too (as it does of one on a
                        # GPU: MapLevel.local_many), not the whole level - for tests of that path without a GPU


def _csr(idx, n_atoms):
    """(indptr, rows): the rows of an index table (R, c) that hold each atom."""
    idx = np.asarray(idx, np.int64)
    if not idx.size:                    # (a table without rows, whatever its shape: a fragment with no torsion, ...)
        return np.zeros(n_atoms + 1, np.int64), np.zeros(0, np.int64)
    idx = idx.reshape(len(idx), -1)
    a = idx.reshape(-1)
    r = np.repeat(np.arange(len(idx), dtype=np.int64), idx.shape[1])
    o = np.argsort(a, kind="stable")
    ptr = np.zeros(n_atoms + 1, np.int64)
    ptr[1:] = np.cumsum(np.bincount(a, minlength=n_atoms))
    return ptr, r[o]


def _rows(csr, atoms) -> np.ndarray:
    """The rows holding any of atoms, sorted."""
    ptr, rows = csr
    atoms = np.asarray(atoms, np.int64)
    if not len(atoms):
        return np.zeros(0, np.int64)
    cnt = ptr[atoms + 1] - ptr[atoms]
    tot = int(cnt.sum())
    if not tot:
        return np.zeros(0, np.int64)
    start = np.cumsum(cnt) - cnt
    return np.unique(rows[np.repeat(ptr[atoms] - start, cnt) + np.arange(tot)])


class ZoneIndex:
    """A topology's restraint rows by atom (made once per search)."""

    def __init__(self, T):
        n, N = T.n, T.n + T.n_h
        self.n, self.N = n, N
        self.csr = {k: _csr(getattr(T, k), n) for k in TABLES}
        self.planes = {k: _csr(g, n) for k, g in T.planes.items()}
        self.phipsi_tab = np.concatenate([T.phi, T.psi], 1) if len(T.phi) else np.zeros((0, 8), np.int64)
        self.phipsi = _csr(self.phipsi_tab, n)
        self.chi = {k: _csr(atoms, n) for k, (res, atoms) in T.chi.items()}
        self.riding = {k: (_csr(v[:, :-_nh(k) - 1], n) if len(v) else None) for k, v in T.riding.items()}
        ei, ej = T.excl // N, T.excl % N
        o = np.argsort(np.concatenate([ei, ej]), kind="stable")
        self.excl_ptr = np.zeros(N + 1, np.int64)
        self.excl_ptr[1:] = np.cumsum(np.bincount(np.concatenate([ei, ej]), minlength=N))
        self.excl_to = np.concatenate([ej, ei])[o]
        self.z = np.asarray([mr.Z.get(e, 6) for e in T.el], np.float32)
        self.occ = np.clip(np.asarray(T.model.occ if T.model is not None else T.occ, np.float32), 0, None)
        self.tether = np.zeros(n, bool)
        self.tether[np.asarray(T.tether, np.int64)] = True
        # residue -> its atoms
        o = np.argsort(np.asarray(T.atom_res, np.int64)[:n], kind="stable")
        self.res = (np.concatenate([[0], np.cumsum(np.bincount(np.asarray(T.atom_res, np.int64)[:n], minlength=int(np.max(T.atom_res)) + 1 if n else 1))]), o)
        self.scratch = np.full(N, -1, np.int64)                 # global atom -> local, -1 outside a zone (reset after use)


def zone(T, zi: ZoneIndex, L, moving, geometry=None) -> SimpleNamespace:
    """The restraints of a zone that touch a moving atom, as modelzone.Sub holds them (the same rows in the same order;
    tests/test_zonebatch.py), in local indices: heavy atom i of L is i, the zone's hydrogens follow (those whose heavy
    atoms are all in L, by global index). Besides: `dyn` the hydrogens whose position depends on a moving atom (local
    indices), `riding` only their rows, `hk` the zone's hydrogens (global), `excl` (pairs, local) the excluded pairs
    that hold a moving atom or a dyn hydrogen."""
    L = np.asarray(L, np.int64)
    moving = np.sort(np.asarray(moving, np.int64))
    n, nL = T.n, len(L)
    g2l = zi.scratch
    g2l[L] = np.arange(nL)
    hk = np.zeros(0, np.int64)
    try:
        z = SimpleNamespace(L=L, n=nL, moving=moving, mov_l=g2l[moving])
        if (z.mov_l < 0).any():
            raise ValueError("a moving atom is outside its zone")
        bond_v, ang_v = geometry if geometry is not None else (T.bond_v, T.ang_v)

        def rows(csr, table):
            r = _rows(csr, moving)
            if not len(r):
                return r
            return r[(g2l[np.asarray(table, np.int64).reshape(len(table), -1)[r]] >= 0).all(1)]
        r = rows(zi.csr["bonds"], T.bonds)
        z.bonds, z.bond_v = g2l[T.bonds[r]].reshape(-1, 2), np.asarray(bond_v)[r]
        r = rows(zi.csr["angles"], T.angles)
        z.angles, z.ang_v = g2l[T.angles[r]].reshape(-1, 3), np.asarray(ang_v)[r]
        r = rows(zi.csr["tors"], T.tors)
        z.tors, z.tor_v = g2l[T.tors[r]].reshape(-1, 4), T.tor_v[r]
        r = rows(zi.csr["chir"], T.chir)
        z.chir, z.chir_v, z.chir_abs = g2l[T.chir[r]].reshape(-1, 4), T.chir_v[r], T.chir_abs[r]
        z.planes, z.plane_s = {}, {}
        for k, g in T.planes.items():
            r = rows(zi.planes[k], g)
            if len(r):
                z.planes[k], z.plane_s[k] = g2l[g[r]], T.plane_s[k][r]
        r = rows(zi.phipsi, zi.phipsi_tab)
        z.phi, z.psi = g2l[T.phi[r]].reshape(-1, 4), g2l[T.psi[r]].reshape(-1, 4)
        z.rama_res = np.asarray(T.rama_res)[r]
        z.rama_cls = [T.rama_cls[i] for i in r]
        r = rows(zi.csr["omega"], T.omega)
        z.omega, z.omega_cis = g2l[T.omega[r]].reshape(-1, 4), np.asarray(T.omega_cis)[r]
        r = rows(zi.csr["cbeta"], T.cbeta)
        z.cbeta = g2l[T.cbeta[r]].reshape(-1, 4)
        z.tether = z.mov_l[zi.tether[moving]]
        z.chi = {}
        for k, (res, atoms) in T.chi.items():
            r = rows(zi.chi[k], atoms)
            if len(r):
                z.chi[k] = (res[r], g2l[atoms[r]])
        # the zone's hydrogens: every riding row whose heavy atoms are all in L; dyn: those with a moving one
        hks, dyn_h, rid = [], [], {}
        for k, v in T.riding.items():
            nh = _nh(k)
            if zi.riding[k] is None:
                rid[k] = (v[:0], np.zeros(0, bool))
                continue
            r = _rows(zi.riding[k], L)
            heavy = v[r, :-nh - 1].astype(np.int64)
            r, heavy = r[(g2l[heavy] >= 0).all(1)], heavy[(g2l[heavy] >= 0).all(1)]
            d = np.isin(heavy, moving).any(1) if len(r) else np.zeros(0, bool)
            rid[k] = (v[r], d)
            hks.append(v[r, -nh:].astype(np.int64).reshape(-1))
            dyn_h.append(v[r[d], -nh:].astype(np.int64).reshape(-1))
        hk = np.sort(np.concatenate(hks)) if hks else np.zeros(0, np.int64)
        g2l[hk] = nL + np.arange(len(hk))
        z.hk, z.n_h = hk, len(hk)
        z.riding = {}
        for k, (v, d) in rid.items():
            v = v[d].copy()
            if len(v):
                nh = _nh(k)
                v[:, :-nh - 1] = g2l[v[:, :-nh - 1].astype(np.int64)]
                v[:, -nh:] = g2l[v[:, -nh:].astype(np.int64)]
            z.riding[k] = v
        z.dyn = g2l[np.sort(np.concatenate(dyn_h))] if dyn_h else np.zeros(0, np.int64)
        z.h_parent = g2l[T.h_parent[hk - n]] if len(hk) else np.zeros(0, np.int64)
        z.radius = np.concatenate([T.radius[L], T.radius[hk]]).astype(np.float32)
        z.polar_h = np.concatenate([T.polar_h[L], T.polar_h[hk]])
        z.acceptor = np.concatenate([T.acceptor[L], T.acceptor[hk]])
        z.hb_role = np.concatenate([T.hb_role[L], T.hb_role[hk]]) if getattr(T, "hb_role", None) is not None else None
        z.el = T.el[L]
        z.z, z.occ, z.x0 = zi.z[L], zi.occ[L], T.x0[L]
        # excluded pairs of the atoms whose contacts are evaluated
        ex = []
        for a in np.concatenate([moving, np.sort(np.concatenate(dyn_h)) if dyn_h else np.zeros(0, np.int64)]):
            b = g2l[zi.excl_to[zi.excl_ptr[a]:zi.excl_ptr[a + 1]]]
            b = b[b >= 0]
            if len(b):
                ex.append(np.stack([np.full(len(b), g2l[a]), b], 1))
        z.excl = np.concatenate(ex) if ex else np.zeros((0, 2), np.int64)
        return z
    finally:
        g2l[L] = -1
        g2l[hk] = -1


# ------------------------------------------------------------------------------------------------- the map at many zones
class _TrilinearMany(torch.autograd.Function):
    """modelrefine._Trilinear for points that each read their own box of one buffer: point p samples the volume
    buf[off_p : off_p + D_p H_p W_p] (size_p = (W, H, D)) at origin o_p, voxel ap - the same arithmetic per point, so
    the same values as a MapLevel.local cut sampled alone."""

    @staticmethod
    def forward(ctx, x, buf, o, ap, size, off):
        with torch.no_grad():
            n1 = (size - 1).clamp_min(1)
            g = (x - o) / ap / n1 * 2 - 1
            u = (g + 1) / 2 * n1
            hi = size - 1
            ok = torch.isfinite(u).all(1, keepdim=True)
            u = torch.where(torch.isnan(u), hi, u)
            u = torch.maximum(torch.minimum(torch.nan_to_num(u, posinf=3.0e38, neginf=0.0), hi), torch.zeros_like(u))
            inside = (u > 0) & (u < hi) & ok
            i0 = torch.minimum(torch.floor(u), (size - 2).clamp_min(0))
            f = u - i0
            i0 = i0.long()
            sz = size.long()
            W, H, D = sz[:, 0], sz[:, 1], sz[:, 2]
            ix, iy, iz = i0[:, 0], i0[:, 1], i0[:, 2]
            sx = (ix + 1 < W).long()
            sy = (iy + 1 < H).long() * W
            szp = (iz + 1 < D).long() * (H * W)
            base = off + (iz * H + iy) * W + ix
            c000 = buf[base]
            c100 = buf[base + sx]
            c010 = buf[base + sy]
            c110 = buf[base + sy + sx]
            c001 = buf[base + szp]
            c101 = buf[base + szp + sx]
            c011 = buf[base + szp + sy]
            c111 = buf[base + szp + sy + sx]
            fx, fy, fz = f[:, 0], f[:, 1], f[:, 2]
            gx, gy, gz = 1 - fx, 1 - fy, 1 - fz
            a00 = c000 * gx + c100 * fx
            a10 = c010 * gx + c110 * fx
            a01 = c001 * gx + c101 * fx
            a11 = c011 * gx + c111 * fx
            b0 = a00 * gy + a10 * fy
            b1 = a01 * gy + a11 * fy
            out = b0 * gz + b1 * fz
            dx = ((c100 - c000) * gy + (c110 - c010) * fy) * gz + ((c101 - c001) * gy + (c111 - c011) * fy) * fz
            dy = (a10 - a00) * gz + (a11 - a01) * fz
            dz = b1 - b0
            grad = torch.stack([dx, dy, dz], 1) * inside / ap
        ctx.save_for_backward(grad)
        return out

    @staticmethod
    def backward(ctx, gout):
        (grad,) = ctx.saved_tensors
        return gout[:, None] * grad, None, None, None, None, None


# ------------------------------------------------------------------------------------------------- L-BFGS, many at once
def _cubic(x1, f1, g1, x2, f2, g2, bounds=None):
    """torch.optim.lbfgs._cubic_interpolate on scalars (np.float32 where torch holds a 0-dim float32 tensor)."""
    if bounds is not None:
        xmin_bound, xmax_bound = bounds
    else:
        xmin_bound, xmax_bound = (x1, x2) if x1 <= x2 else (x2, x1)
    d1 = g1 + g2 - 3 * (f1 - f2) / (x1 - x2)
    d2_square = d1 ** 2 - g1 * g2
    if d2_square >= 0:
        d2 = np.sqrt(d2_square)
        if x1 <= x2:
            min_pos = x2 - (x2 - x1) * ((g2 + d2 - d1) / (g2 - g1 + 2 * d2))
        else:
            min_pos = x1 - (x1 - x2) * ((g1 + d2 - d1) / (g1 - g2 + 2 * d2))
        return min(max(min_pos, xmin_bound), xmax_bound)
    return (xmin_bound + xmax_bound) / 2.0


def _free(*used) -> int:
    return next(r for r in range(4) if r not in used)


def _wolfe(t, f, gtd, d_norm, r_g, max_ls, c1=1e-4, c2=0.9, tolerance_change=1e-9):
    """torch.optim.lbfgs._strong_wolfe as a generator: yields ("eval", t, register) and is sent (f, g . d) of the point
    x + t d, whose gradient the driver keeps in that register (r_g: the register of the start's gradient). Returns
    (f, t, evaluations, register of the gradient there)."""
    r_new = _free(r_g)
    f_new, gtd_new = yield ("eval", t, r_new)
    ls_func_evals = 1
    t_prev, f_prev, r_prev, gtd_prev = 0, f, r_g, gtd
    done = False
    ls_iter = 0
    bracket = bracket_f = bracket_r = bracket_gtd = None
    while ls_iter < max_ls:
        if f_new > (f + c1 * t * gtd) or (ls_iter > 1 and f_new >= f_prev):
            bracket, bracket_f, bracket_r, bracket_gtd = [t_prev, t], [f_prev, f_new], [r_prev, r_new], [gtd_prev, gtd_new]
            break
        if abs(gtd_new) <= -c2 * gtd:
            bracket, bracket_f, bracket_r = [t], [f_new], [r_new]
            done = True
            break
        if gtd_new >= 0:
            bracket, bracket_f, bracket_r, bracket_gtd = [t_prev, t], [f_prev, f_new], [r_prev, r_new], [gtd_prev, gtd_new]
            break
        min_step = t + 0.01 * (t - t_prev)
        max_step = t * 10
        tmp = t
        t = _cubic(t_prev, f_prev, gtd_prev, t, f_new, gtd_new, bounds=(min_step, max_step))
        t_prev, f_prev, r_prev, gtd_prev = tmp, f_new, r_new, gtd_new
        r_new = _free(r_g, r_prev)
        f_new, gtd_new = yield ("eval", t, r_new)
        ls_func_evals += 1
        ls_iter += 1
    if ls_iter == max_ls:
        bracket, bracket_f, bracket_r = [0, t], [f, f_new], [r_g, r_new]
    insuf_progress = False
    low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[-1] or len(bracket) == 1 else (1, 0)   # (one entry, a NaN
    while not done and ls_iter < max_ls:                                                            # value: torch raises)
        if abs(bracket[1] - bracket[0]) * d_norm < tolerance_change:
            break
        t = _cubic(bracket[0], bracket_f[0], bracket_gtd[0], bracket[1], bracket_f[1], bracket_gtd[1])
        eps = 0.1 * (max(bracket) - min(bracket))
        if min(max(bracket) - t, t - min(bracket)) < eps:
            if insuf_progress or t >= max(bracket) or t <= min(bracket):
                if abs(t - max(bracket)) < abs(t - min(bracket)):
                    t = max(bracket) - eps
                else:
                    t = min(bracket) + eps
                insuf_progress = False
            else:
                insuf_progress = True
        else:
            insuf_progress = False
        r_new = _free(r_g, *bracket_r)
        f_new, gtd_new = yield ("eval", t, r_new)
        ls_func_evals += 1
        ls_iter += 1
        if f_new > (f + c1 * t * gtd) or f_new >= bracket_f[low_pos]:
            bracket[high_pos], bracket_f[high_pos], bracket_r[high_pos], bracket_gtd[high_pos] = t, f_new, r_new, gtd_new
            low_pos, high_pos = (0, 1) if bracket_f[0] <= bracket_f[1] else (1, 0)
        else:
            if abs(gtd_new) <= -c2 * gtd:
                done = True
            elif gtd_new * (bracket[high_pos] - bracket[low_pos]) >= 0:
                bracket[high_pos], bracket_f[high_pos] = bracket[low_pos], bracket_f[low_pos]
                bracket_r[high_pos], bracket_gtd[high_pos] = bracket_r[low_pos], bracket_gtd[low_pos]
            bracket[low_pos], bracket_f[low_pos], bracket_r[low_pos], bracket_gtd[low_pos] = t, f_new, r_new, gtd_new
    return bracket_f[low_pos], bracket[low_pos], ls_func_evals, bracket_r[low_pos]


def _lbfgs(f, r_g, max_iter, lr=1.0, tolerance_grad=1e-7, tolerance_change=1e-9):
    """One torch.optim.LBFGS.step (strong-Wolfe line search, max_eval = max_iter * 5 // 4) of one slot as a generator:
    f, r_g the value and the gradient's register at the start. Yields ("init", r) -> (max |g|, sum |g|); ("first",) and
    ("dir", t) -> (g . d, max |d|) after the driver made the direction; ("eval", t, r) -> (f, g . d) at x + t d;
    ("accept", t, r) -> (max |g|, max |t d|) after x += t d. Returns the value at the point it leaves x at."""
    max_eval = max_iter * 5 // 4
    gmax, gsum = yield ("init", r_g)
    if gmax <= tolerance_grad:
        return f
    current_evals, n_iter, t = 1, 0, None
    while n_iter < max_iter:
        n_iter += 1
        if n_iter == 1:
            gtd, d_norm = yield ("first",)
            t = min(1.0, 1.0 / gsum) * lr
        else:
            gtd, d_norm = yield ("dir", t)
            t = lr
        prev_loss = f
        if gtd > -tolerance_change:
            break
        f, t, ls_func_evals, r = yield from _wolfe(t, f, gtd, d_norm, r_g, max_eval - current_evals)
        gmax, dtmax = yield ("accept", t, r)
        r_g = 0                                             # (the driver keeps the present gradient in register 0)
        current_evals += ls_func_evals
        if n_iter == max_iter or current_evals >= max_eval or gmax <= tolerance_grad:
            break
        if dtmax <= tolerance_change:
            break
        if abs(f - prev_loss) < tolerance_change:
            break
    return f


class Relaxer:
    """The driver of many slot procedures (generators) over one batched evaluation.

    x0 (S, n) float32: each slot's variables, padded with zeros to n. evaluate(X, slots, fresh) -> (f (S,), G (S, n),
    aux (S,)): values, gradients (zero in the padding) and one more number per slot at X, for the slots in `slots` at
    least (a LongTensor; `fresh` those among them that asked for their lists to be made again first). A procedure is a
    generator yielding requests: _lbfgs's, and ("at", fresh) -> (f, aux, register) to evaluate at the slot's present x;
    ("moved",) -> the largest move of an atom from x0; ("reset",) -> x back at x0. Its return value is the slot's
    result. history: L-BFGS pairs kept."""

    def __init__(self, x0, evaluate, history=8):
        S, n = x0.shape
        self.x0, self.X = x0, x0.clone()
        self.evaluate, self.m = evaluate, history
        z = torch.zeros
        self.D, self.G, self.Gp = z(S, n), z(S, n), z(S, n)
        self.R = z(S, 4, n)
        self.dirs, self.stps, self.ro = z(S, history, n), z(S, history, n), z(S, history)
        self.nold, self.Hd = z(S, dtype=torch.long), torch.ones(S)
        self.evaluations = 0

    def run(self, procedures) -> list:
        S = len(procedures)
        out = [None] * S
        req = {}

        def send(s, value):
            try:
                req[s] = procedures[s].send(value)
            except StopIteration as e:
                out[s] = e.value
                req.pop(s, None)
        for s in range(S):
            send(s, None)
        f32 = np.float32
        with torch.no_grad(), np.errstate(all="ignore"):
            while req:
                todo = [s for s, r in req.items() if r[0] != "eval" and r[0] != "at"]
                while todo:                                     # the vector steps between evaluations, kind by kind
                    for kind in ("init", "accept", "first", "dir", "moved", "reset"):
                        ss = [s for s in todo if s in req and req[s][0] == kind]
                        if not ss:
                            continue
                        i = torch.as_tensor(ss)
                        if kind == "init":
                            self.G[i] = self.R[i, torch.as_tensor([req[s][1] for s in ss])]
                            self.R[i, 0] = self.G[i]
                            a, b = self.G[i].abs().max(1).values.numpy(), self.G[i].abs().sum(1).numpy()
                            vals = list(zip(a, b))
                        elif kind == "accept":
                            t = torch.as_tensor(np.asarray([req[s][1] for s in ss], np.float32))
                            self.X[i] = self.X[i] + t[:, None] * self.D[i]
                            self.G[i] = self.R[i, torch.as_tensor([req[s][2] for s in ss])]
                            self.R[i, 0] = self.G[i]
                            a = self.G[i].abs().max(1).values.numpy()
                            b = (self.D[i] * t[:, None]).abs().max(1).values.numpy()
                            vals = list(zip(a, b))
                        elif kind == "first":
                            self.D[i] = -self.G[i]
                            self.nold[i] = 0
                            self.Hd[i] = 1.0
                            self.Gp[i] = self.G[i]
                            vals = list(zip((self.G[i] * self.D[i]).sum(1).numpy(), self.D[i].abs().max(1).values.numpy()))
                        elif kind == "dir":
                            vals = self._direction(i, torch.as_tensor(np.asarray([req[s][1] for s in ss], np.float32)))
                        elif kind == "moved":
                            d = (self.X[i] - self.x0[i]).reshape(len(ss), -1, 3)
                            vals = d.norm(dim=2).max(1).values.numpy().tolist()
                        else:
                            self.X[i] = self.x0[i]
                            vals = [None] * len(ss)
                        for s, v in zip(ss, vals):
                            send(s, v)
                    todo = [s for s, r in req.items() if r[0] != "eval" and r[0] != "at"]
                if not req:
                    break
                ss = sorted(req)                                # every waiting slot wants an evaluation now
                i = torch.as_tensor(ss)
                Xt = self.X.clone()
                ev = [s for s in ss if req[s][0] == "eval"]
                if ev:
                    j = torch.as_tensor(ev)
                    t = torch.as_tensor(np.asarray([req[s][1] for s in ev], np.float32))
                    Xt[j] = self.X[j] + t[:, None] * self.D[j]
                fresh = torch.as_tensor([s for s in ss if req[s][0] == "at" and req[s][1]], dtype=torch.long)
                f, G, aux = self.evaluate(Xt, i, fresh)
                self.evaluations += 1
                reg = torch.as_tensor([req[s][2] if req[s][0] == "eval" else 0 for s in ss])
                self.R[i, reg] = G[i]
                gtd = (G[i] * self.D[i]).sum(1).numpy()
                fl, al = f[i].double().numpy().tolist(), aux[i].double().numpy().tolist()
                for k, s in enumerate(ss):
                    send(s, (fl[k], f32(gtd[k])) if req[s][0] == "eval" else (fl[k], al[k], 0))
        return out

    def _direction(self, i, t):
        """The L-BFGS direction of slots i after a step of t along their last one (torch.optim.LBFGS.step's update of the
        history and its two loops), and their present gradient kept as the previous one."""
        m = self.m
        g, d = self.G[i], self.D[i]
        y, s = g - self.Gp[i], d * t[:, None]
        ys = (y * s).sum(1)
        push = ys > 1e-10
        if bool(push.any()):
            ip = i[push]
            full = self.nold[ip] == m
            if bool(full.any()):
                jf = ip[full]
                self.dirs[jf], self.stps[jf], self.ro[jf] = self.dirs[jf].roll(-1, 1), self.stps[jf].roll(-1, 1), self.ro[jf].roll(-1, 1)
            pos = torch.where(full, torch.full_like(self.nold[ip], m - 1), self.nold[ip])
            self.dirs[ip, pos], self.stps[ip, pos] = y[push], s[push]
            self.ro[ip, pos] = 1.0 / ys[push]
            self.nold[ip] = (self.nold[ip] + 1).clamp_max(m)
            self.Hd[ip] = ys[push] / (y[push] * y[push]).sum(1)
        nold = self.nold[i]
        dirs, stps, ro = self.dirs[i], self.stps[i], self.ro[i]
        q = -g
        al = torch.zeros(len(i), m)
        top = int(nold.max())
        zero = torch.zeros(len(i))
        for k in range(top - 1, -1, -1):
            a = torch.where(k < nold, (stps[:, k] * q).sum(1) * ro[:, k], zero)
            al[:, k] = a
            q = q - a[:, None] * dirs[:, k]
        r = q * self.Hd[i][:, None]
        for k in range(top):
            be = (dirs[:, k] * r).sum(1) * ro[:, k]
            r = r + torch.where(k < nold, al[:, k] - be, zero)[:, None] * stps[:, k]
        self.D[i] = r
        self.Gp[i] = g
        return list(zip((g * r).sum(1).numpy(), r.abs().max(1).values.numpy()))


def lbfgs_many(x0, evaluate, max_iter, history=8):
    """torch.optim.LBFGS([x], max_iter=max_iter, history_size=history, line_search_fn="strong_wolfe").step for every
    row of x0 (S, n) at once: evaluate(X) -> (f (S,), G (S, n)). Returns (x (S, n), f (S,) the values there)."""
    def ev(X, slots, fresh):
        f, G = evaluate(X)
        return f, G, torch.zeros_like(f)

    def proc():
        f, _aux, r = yield ("at", False)
        return (yield from _lbfgs(f, r, max_iter))
    rx = Relaxer(torch.as_tensor(x0, dtype=torch.float32), ev, history)
    f = rx.run([proc() for _ in range(len(x0))])
    return rx.X, torch.as_tensor(f, dtype=torch.float64)


# ------------------------------------------------------------------------------------------------- the union of zones
class _Energy(mr.Energy):
    """The energy of the union: a slot's terms are its group's (Energy.terms(groups=)); the hydrogens that no moving
    atom places are constants."""

    def ride(self, x):
        if self.no_dyn:
            return torch.cat([x, self.h_const])
        return ride(self.tt, x) + self.h_add


class Union:
    """Slots (zone, candidate) as one system. zones: [(z, h_const (n_h, 3), K, cutoff)] - zone(), its hydrogens' places
    at the fixed coordinates, the number of candidates, its contact list's cutoff; base[j] (n, 3) the zone's
    coordinates. Slot order: zone by zone, a zone's candidates in a row."""

    def __init__(self, energy, zones, bases, extras=None):
        cpu = torch.device("cpu")
        K = [zz[2] for zz in zones]
        nL = [zz[0].n for zz in zones]
        nH = [zz[0].n_h for zz in zones]
        self.G = int(sum(K))
        self.slot_zone = np.repeat(np.arange(len(zones)), K)
        bn = np.concatenate([[0], np.cumsum(np.repeat(nL, K))])
        bh = np.concatenate([[0], np.cumsum(np.repeat(nH, K))])
        n, n_h = int(bn[-1]), int(bh[-1])
        N = n + n_h
        self.n, self.N = n, N
        first = np.concatenate([[0], np.cumsum(K)])[:-1]              # a zone's first slot
        U = SimpleNamespace(model=None, keep=None, n=n, n_h=n_h, links={}, self_restrained=[], protein=None)

        def M(j, A):
            """Zone j's local indices A for each of its slots: (K_j,) + A.shape."""
            A = np.asarray(A, np.int64)
            s = slice(first[j], first[j] + K[j])
            e = (slice(None),) + (None,) * A.ndim
            return np.where(A[None] < nL[j], A[None] + bn[:-1][s][e], A[None] - nL[j] + n + bh[:-1][s][e])

        def cat(parts, shape, dtype=np.int64):
            parts = [p for p in parts if len(p)]
            return np.concatenate(parts).astype(dtype) if parts else np.zeros(shape, dtype)

        def idx(name, c):
            return cat([M(j, getattr(z, name)).reshape(-1, c) for j, (z, *_r) in enumerate(zones)], (0, c))

        def val(name, shape, dtype=np.float64):
            return cat([np.tile(np.asarray(getattr(z, name)), (K[j],) + (1,) * (np.asarray(getattr(z, name)).ndim - 1))
                        for j, (z, *_r) in enumerate(zones)], shape, dtype)
        U.bonds, U.bond_v = idx("bonds", 2), val("bond_v", (0, 2))
        U.angles, U.ang_v = idx("angles", 3), val("ang_v", (0, 2))
        U.tors, U.tor_v = idx("tors", 4), val("tor_v", (0, 3))
        U.chir, U.chir_v, U.chir_abs = idx("chir", 4), val("chir_v", (0,)), val("chir_abs", (0,), bool)
        U.phi, U.psi = idx("phi", 4), idx("psi", 4)
        U.rama_cls = [c for j, (z, *_r) in enumerate(zones) for _ in range(K[j]) for c in z.rama_cls]
        U.rama_res = val("rama_res", (0,), np.int64)
        U.omega, U.omega_cis = idx("omega", 4), val("omega_cis", (0,), bool)
        U.cbeta = idx("cbeta", 4)
        U.tether = cat([M(j, z.tether).reshape(-1) for j, (z, *_r) in enumerate(zones)], (0,))
        U.planes, U.plane_s = {}, {}
        for k in sorted({k for z, *_r in zones for k in z.planes}):
            U.planes[k] = cat([M(j, z.planes[k]).reshape(-1, z.planes[k].shape[1]) for j, (z, *_r) in enumerate(zones) if k in z.planes], (0, 1))
            U.plane_s[k] = cat([np.tile(z.plane_s[k], K[j]) for j, (z, *_r) in enumerate(zones) if k in z.planes], (0,), np.float64)
        U.chi = {}
        for k in sorted({k for z, *_r in zones for k in z.chi}):
            at = [M(j, z.chi[k][1]).reshape((-1,) + z.chi[k][1].shape[1:]) for j, (z, *_r) in enumerate(zones) if k in z.chi]
            U.chi[k] = (cat([np.tile(z.chi[k][0], K[j]) for j, (z, *_r) in enumerate(zones) if k in z.chi], (0,)), np.concatenate(at))
        U.riding = {}
        for k in ("tetra", "planar", "ch2", "ch3", "nh2"):
            nh, parts = _nh(k), []
            for j, (z, *_r) in enumerate(zones):
                v = z.riding.get(k)
                if v is None or not len(v):
                    continue
                w = np.tile(v[None].astype(np.float64), (K[j], 1, 1))
                w[:, :, :-nh - 1] = M(j, v[:, :-nh - 1].astype(np.int64))
                w[:, :, -nh:] = M(j, v[:, -nh:].astype(np.int64))
                parts.append(w.reshape(-1, v.shape[1]))
            U.riding[k] = np.concatenate(parts) if parts else np.zeros((0, {"tetra": 6, "planar": 5, "ch2": 6, "ch3": 7, "nh2": 6}[k]))
        hp = cat([M(j, z.h_parent).reshape(-1) for j, (z, *_r) in enumerate(zones)], (0,))
        U.h_parent = hp
        heavy = lambda a, j, z: np.tile(np.asarray(a)[:z.n], K[j])         # noqa: E731
        hyd = lambda a, j, z: np.tile(np.asarray(a)[z.n:], K[j])           # noqa: E731
        for name, dt in (("radius", np.float32), ("polar_h", bool), ("acceptor", bool)):
            setattr(U, name, np.concatenate([cat([heavy(getattr(z, name), j, z) for j, (z, *_r) in enumerate(zones)], (0,), dt),
                                             cat([hyd(getattr(z, name), j, z) for j, (z, *_r) in enumerate(zones)], (0,), dt)]))
        # pair_r0's H-bond roles: the zones' own (a zone without them gets restraints.Tensors' every-N/O fallback)
        U.hb_role = (np.concatenate([cat([heavy(z.hb_role, j, z) for j, (z, *_r) in enumerate(zones)], (0,), np.int8),
                                     cat([hyd(z.hb_role, j, z) for j, (z, *_r) in enumerate(zones)], (0,), np.int8)])
                     if all(getattr(z, "hb_role", None) is not None for z, *_r in zones) else None)
        U.el = np.concatenate([np.tile(z.el, K[j]) for j, (z, *_r) in enumerate(zones)])
        U.x0 = np.concatenate([np.tile(z.x0, (K[j], 1)) for j, (z, *_r) in enumerate(zones)]).astype(np.float32)
        U.atom_res = np.zeros(n, np.int64)
        U.res_name, U.res_kind, U.res_atoms = energy.T.res_name, energy.T.res_kind, None
        ex = cat([M(j, z.excl).reshape(-1, 2) for j, (z, *_r) in enumerate(zones)], (0, 2))
        U.excl = np.unique(np.minimum(ex[:, 0], ex[:, 1]) * N + np.maximum(ex[:, 0], ex[:, 1]))
        U.bonded = U.bonds
        self.U = U
        E = _Energy.__new__(_Energy)
        E.T, E.dev = U, cpu
        E.tt = Tensors(U, cpu)
        E.w = dict(energy.w)
        E.pairs, E.r0, E.r0m = None, None, None
        E.contact_xh, E.contact_skin, E.contact_cutoff = torch.zeros(0), 0.0, 0.0
        E.check_contacts = False
        zmean = float(energy.z.mean())
        E.z = torch.as_tensor(np.concatenate([np.tile(z.z, K[j]) for j, (z, *_r) in enumerate(zones)]))
        E.occ = torch.as_tensor(np.concatenate([np.tile(z.occ, K[j]) for j, (z, *_r) in enumerate(zones)]))
        E.zs = E.z * E.occ / zmean
        E.x_tether = torch.as_tensor(U.x0[U.tether]) if len(U.tether) else None
        E.ref, E.ncs, E.sym, E.w_ref = None, None, None, 0.0
        E.extra = None
        if extras is not None and any(e is not None and len(e[0]) for e in extras):
            cols = []
            for j, e in enumerate(extras):
                if e is None or not len(e[0]):
                    continue
                i_, j_ = M(j, e[0]).reshape(-1), M(j, e[1]).reshape(-1)
                cols.append((i_, j_) + tuple(np.tile(np.asarray(v), K[j]) for v in e[2:]))
            E.extra = tuple(torch.as_tensor(np.concatenate([c[q] for c in cols])) for q in range(len(cols[0])))
        # the hydrogens no moving atom places, and the rows of ride()'s output they fill
        hc = np.concatenate([np.tile(h, (K[j], 1)) for j, (z, h, *_r) in enumerate(zones)]).astype(np.float32) if n_h else np.zeros((0, 3), np.float32)
        dyn = cat([M(j, z.dyn).reshape(-1) for j, (z, *_r) in enumerate(zones)], (0,))
        E.no_dyn = not len(dyn)
        if n_h:
            hc[dyn - n] = 0.0
        E.h_const = torch.as_tensor(hc)
        E.h_add = torch.cat([torch.zeros(n, 3), E.h_const])
        self.E = E
        # per slot: the moving atoms (union indices, in the zone's sorted order), every atom, the atoms whose contacts count
        self.mov = [M(j, z.mov_l) for j, (z, *_r) in enumerate(zones)]              # (K, M) each
        self.mov_t = torch.as_tensor(np.concatenate([m.reshape(-1) for m in self.mov]))
        self.slot_pt = torch.as_tensor(np.concatenate([np.repeat(first[j] + np.arange(K[j]), m.shape[1]) for j, m in enumerate(self.mov)]))
        self.zs_mov = E.zs[self.mov_t]
        self.zsum = torch.zeros(self.G).index_add(0, self.slot_pt, self.zs_mov)
        self.g = torch.as_tensor(np.repeat(np.arange(self.G), np.repeat(nL, K)))
        self.base = torch.as_tensor(np.concatenate([np.tile(np.asarray(b, np.float32), (K[j], 1)) for j, b in enumerate(bases)]))
        self.bn, self.bh, self.nL, self.nH, self.K, self.first = bn, bh, np.repeat(nL, K), np.repeat(nH, K), K, first
        self.dyn = [np.concatenate([M(j, z.mov_l), M(j, z.dyn)], 1) for j, (z, *_r) in enumerate(zones)]     # (K, A) each
        self.cut = np.repeat([zz[3] for zz in zones], K)
        self.span = max((float(np.ptp(np.asarray(b), 0).max()) for b in bases), default=0.0) + 3 * float(self.cut.max()) + 20.0
        self.p_slot = torch.zeros(0, dtype=torch.long)

    def coords(self, V):
        return self.base.index_put((self.mov_t,), V)

    def refresh(self, V, slots):
        """The contact lists of `slots` made at the moving atoms' places V: the pairs within the zone's cutoff that
        hold a moving atom or a hydrogen one places (the excluded ones out), the other slots' lists kept."""
        from scipy.spatial import cKDTree
        E, n = self.E, self.n
        slots = np.asarray(slots, np.int64)
        with torch.no_grad():
            xh = E.ride(self.coords(V)).numpy().astype(np.float64)
        a_idx, d_idx, a_s, d_s = [], [], [], []
        for r, s in enumerate(slots):
            j = self.slot_zone[s]
            a = np.concatenate([np.arange(self.bn[s], self.bn[s] + self.nL[s]), n + np.arange(self.bh[s], self.bh[s] + self.nH[s])])
            d = self.dyn[j][s - self.first[j]]
            a_idx.append(a)
            d_idx.append(d)
            a_s.append(np.full(len(a), r))
            d_s.append(np.full(len(d), r))
        a_idx, d_idx, a_s, d_s = (np.concatenate(q) for q in (a_idx, d_idx, a_s, d_s))
        pa, pd = xh[a_idx], xh[d_idx]
        if not np.isfinite(pd).all():
            raise ValueError("non-finite coordinates")
        pa[:, 0] += a_s * self.span
        pd[:, 0] += d_s * self.span
        cmax = float(self.cut[slots].max())
        rec = cKDTree(pd).sparse_distance_matrix(cKDTree(pa), cmax, output_type="ndarray")
        a, b = d_idx[rec["i"]], a_idx[rec["j"]]
        ok = (a != b) & (rec["v"] <= self.cut[slots][d_s[rec["i"]]])
        a, b, sl = a[ok], b[ok], slots[d_s[rec["i"]][ok]]
        key, ui = np.unique(np.minimum(a, b) * self.N + np.maximum(a, b), return_index=True)
        if len(key) and len(self.U.excl):
            pos = np.searchsorted(self.U.excl, key).clip(max=len(self.U.excl) - 1)
            keep = self.U.excl[pos] != key
            key, ui = key[keep], ui[keep]
        p = torch.as_tensor(np.stack([key // self.N, key % self.N], 1))
        r0, r0m = E._r0(p) if len(p) else (torch.zeros(0), torch.zeros(0))
        if E.pairs is not None and len(E.pairs):
            old = ~torch.isin(self.p_slot, torch.as_tensor(slots))
            p, r0, r0m = torch.cat([E.pairs[old], p]), torch.cat([E.r0[old], r0]), torch.cat([E.r0m[old], r0m])
            self.p_slot = torch.cat([self.p_slot[old], torch.as_tensor(sl[ui])])
        else:
            self.p_slot = torch.as_tensor(sl[ui])
        E.pairs, E.r0, E.r0m = p, r0, r0m

    def terms(self, V):
        """Each slot's geometry energy at V ((G,), differentiable)."""
        return sum(self.E.terms(self.coords(V), (self.g, self.G)).values())


# ------------------------------------------------------------------------------------------------- scoring
def zone_residues(T, kd, q, side, extra_ij=None) -> np.ndarray:
    """The residues of a zone (score_rotamer_candidates' shell): those with an atom within 7 A of the points q (the
    moving atoms now and as every candidate), and of the partners of the moving atoms' extra restraints."""
    near = kd.query_ball_point(q, mr.ZONE_REACH_A)
    atoms = np.unique(np.concatenate([np.asarray(side, np.int64)] + [np.asarray(a, np.int64) for a in near]))
    if extra_ij is not None:
        ei, ej = extra_ij
        touching = np.isin(ei, side) | np.isin(ej, side)
        atoms = np.unique(np.r_[atoms, ei[touching], ej[touching]])
    return np.unique(T.atom_res[atoms])


def zone_atoms(T, zi, kd, xn, side, cn, extra_ij=None) -> np.ndarray:
    """The atoms of a zone: its residues' (zone_residues), sorted."""
    r = zone_residues(T, kd, np.concatenate([xn[side], cn.reshape(-1, 3)]), side, extra_ij)
    return _rows(zi.res, r)


def score_many(energy, x, level, jobs, w_map=20.0, relax_iters=0, tree=None, relax_first=False, max_move=1.0,
               reject_unrelaxed=False, zi=None) -> list:
    """modelrefine.score_rotamer_candidates for many residues against one model x: jobs [(side, candidates (K, M, 3))]
    -> [(energies (K,), relaxed (K, M, 3) on the energy's device, density (K,))], each as that function returns them
    for the job alone (data=True) - the energies less the zone's constant (the contacts between atoms that do not
    move), so only differences between a job's candidates mean anything. Every candidate of every job is a slot of one
    union (Union) on the CPU, relaxed by lbfgs_many's driver. Not with a MapSelf level (the caller keeps the one-zone
    path)."""
    from scipy.spatial import cKDTree
    from .restraints import present_geometry
    cpu = torch.device("cpu")
    T = energy.T
    if getattr(level, "self_term", None) is not None:
        raise ValueError("score_many: not with the model's own density (MapSelf)")
    if tree is None:
        xn = x.detach().cpu().numpy()
        tree = (cKDTree(xn), xn)
    kd, xn = tree
    zi = zi or ZoneIndex(T)
    geometry = present_geometry(energy.tt)
    with torch.no_grad():
        xh = ride(energy.tt, x.detach()).cpu().numpy()
    extra_ij = None
    if energy.extra is not None:
        ex = [q.detach().cpu().numpy() for q in energy.extra]
        extra_ij = (ex[0], ex[1])
    m_min = min(mr.NB_MARGIN, mr.NB_MARGIN if mr.NB_MARGIN_H is None else mr.NB_MARGIN_H)
    whole = level.V.device.type == "cpu" and not CUT_ON_CPU
    zones, bases, extras, v0s, orders, boxes = [], [], [], [], [], []
    for side, cand in jobs:
        side = np.asarray(side, np.int64)
        cn = cand.detach().cpu().numpy().astype(np.float32)
        L = zone_atoms(T, zi, kd, xn, side, cn, extra_ij)
        z = zone(T, zi, L, side, geometry)
        cutoff = max(4.2, 2 * float(z.radius.max()) - m_min + 1.0) + (2 * max_move + 0.5) - 1.0
        zones.append((z, xh[z.hk], len(cn), cutoff))
        bases.append(xn[L])
        order = np.argsort(side)
        orders.append(order)
        v0s.append(cn[:, order])
        if extra_ij is not None:
            g2l = np.full(T.n, -1, np.int64)
            g2l[L] = np.arange(len(L))
            li, lj = g2l[ex[0]], g2l[ex[1]]
            mv = np.zeros(T.n, bool)
            mv[side] = True
            ok = (li >= 0) & (lj >= 0) & (mv[ex[0]] | mv[ex[1]])
            extras.append((li[ok], lj[ok]) + tuple(v[ok] for v in ex[2:]))
        if not whole:
            boxes.append((np.minimum(xn[side].min(0), cn.reshape(-1, 3).min(0)) - mr.ROTAMER_BOX_MARGIN_A,
                          np.maximum(xn[side].max(0), cn.reshape(-1, 3).max(0)) + mr.ROTAMER_BOX_MARGIN_A))
    un = Union(energy, zones, bases, extras if extra_ij is not None else None)
    S = un.G
    K = [zz[2] for zz in zones]
    Ms = [v.shape[1] for v in v0s]
    Mmax = max(Ms)
    # each moving atom's place in the padded (S, Mmax, 3) variables, and the map box it reads
    rows = torch.as_tensor(np.concatenate([((un.first[j] + np.arange(K[j]))[:, None] * Mmax + np.arange(Ms[j])[None]).reshape(-1)
                                           for j in range(len(jobs))]))
    x0 = torch.zeros(S * Mmax, 3)
    x0[rows] = torch.as_tensor(np.concatenate([v.reshape(-1, 3) for v in v0s]))
    x0 = x0.reshape(S, Mmax * 3)
    if whole:
        buf = level.V.reshape(-1)
        P = len(rows)
        o_pt, size_pt, off_pt = level.o[None].expand(P, 3), level.size[None].expand(P, 3), torch.zeros(P, dtype=torch.long)
        ap = level.ap
    else:                                   # each job's own cut of the level (MapLevel.local's box), one copy for all
        buf, offs, o_j, size_j = level.local_many(np.stack([b[0] for b in boxes]), np.stack([b[1] for b in boxes]))
        rep = torch.as_tensor([K[j] * Ms[j] for j in range(len(jobs))])
        o_pt, size_pt = o_j.repeat_interleave(rep, 0), size_j.repeat_interleave(rep, 0)
        off_pt = offs[:-1].repeat_interleave(rep)
        ap = level.ap.cpu()
    w_map = float(w_map)
    zsum = un.zsum.clamp_min(1e-6)

    def evaluate(Xt, slots, fresh):
        V = Xt.reshape(S * Mmax, 3)[rows]
        if len(fresh):
            un.refresh(V, fresh.numpy())
        Vl = V.clone().requires_grad_(True)
        with torch.enable_grad():
            rho = _TrilinearMany.apply(Vl, buf, o_pt, ap, size_pt, off_pt)
            m = torch.zeros(S).index_add(0, un.slot_pt, un.zs_mov * rho)
            f = un.terms(Vl) - w_map * m
            f.sum().backward()
        G = torch.zeros(S * Mmax, 3)
        G[rows] = Vl.grad
        return f.detach(), G.reshape(S, Mmax * 3), (m / zsum).detach()

    def proc(ci):
        f, dens, r = yield ("at", True)
        if not (relax_iters and (ci > 0 or relax_first)):       # (the first entry is the unchanged incumbent)
            return f, dens
        final = yield from _lbfgs(f, r, int(relax_iters))
        moved = yield ("moved",)
        if not math.isfinite(final) or final > f or moved > max_move:
            yield ("reset",)
            # (a library rotamer as proposed is a pose; a turned peptide unrelaxed is not)
            return (math.inf, -math.inf) if reject_unrelaxed and ci > 0 else (f, dens)
        return (yield ("at", True))[:2]                          # the score on a list made at the kept coordinates
    rx = Relaxer(x0, evaluate)
    res = rx.run([proc(ci) for j in range(len(jobs)) for ci in range(K[j])])
    X = rx.X.reshape(S, Mmax, 3)
    out = []
    for j in range(len(jobs)):
        s0 = un.first[j]
        es = np.asarray([res[s0 + c][0] for c in range(K[j])])
        dens = np.asarray([res[s0 + c][1] for c in range(K[j])])
        back = torch.as_tensor(np.argsort(orders[j]))
        out.append((es, X[s0:s0 + K[j], :Ms[j]][:, back].to(energy.dev), dens))
    return out
