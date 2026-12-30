# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Flexible fit on the Refine model page's Edit tab (interactive map-driven fitting after Croll 2018, here a rigid search and coarse-to-fine L-BFGS): a part of the model that misses its
density by several A - a shifted helix, a domain out of place, a loop elsewhere - pulled into the map while it keeps
its structure, interactively.

    start(eng, z, weight)             # eng.live = a FlexFit (a modelzone.Live): frames, pulls, accept / reject as Live's

The map's gradient at its own resolution reaches ~1-2 A (Live refinement, Refine zone and the rigid-body fit only mend
errors that small). The zone (the editor's sphere, strip range, chain or every residue) goes through
  1. a rigid search (`_search`, a grid of rigid-body trials): the moving atoms as one body, shifts within SEARCH_A, turns
     up to SEARCH_DEG, scored by the backbone + CB atoms' mean z in the second blur level less a soft penalty on the
     bonds to the fixed shell; kept when it gains SEARCH_GAIN (0.1 - 0.4 s on the CPU for 40k placements);
  2. for zones of RIGID_MIN_RES residues or more, rigid bodies (the zone, then its two structural domains,
     modelmorph.structural_domains; Adam, bonds leaving a body as soft springs) against the coarsest level, kept only
     when the fit at 1.4x the resolution gained (modelmorph's check) and no link stretched past RIGID_LINK_MAX;
  3. L-BFGS against the map blurred coarse to fine (`levels`: max(3x the resolution, 10 A) down to 1.4x, as RefineModel's
     blur cascade and ModelMorph's stages), each level up to STAGE_ITERS iterations in rounds of LIVE_ITERS (one
     coordinate update for the page each);
  4. the plain live refinement at the resolution (`Live._loop`: settles, numbers, rotamers, pulls).
Energy = the zone's restraints (modelzone.Sub: geometry, contacts, the user's restraints) - w x the map at the moving atoms,
plus an elastic network on the moving residues' C-alpha / P atoms (pairs within ELASTIC_CUTOFF_A at the start, harmonic;
never to the fixed shell, so the zone moves as a body; weaker at the last level and at the resolution) and the backbone
H-bonds of the zone's helices and strands at the start (modelrestr.ss_hbonds' terms) unless the user's are on already.
The blurred maps are MapLevel's on a box around the zone, z-scored at the model's atoms in that box, so the weight means at
every level what it means at the resolution. A grab (Ctrl-drag) pulls at any stage; the map weight slider changes the
running stage at once. Accept keeps it as one undoable edit (a coords entry: state.json replays it).

Measured (scripts/modelflex_eval.py; 6CVM chain A in EMD-7770, 1.9 A, map weight 30, CPU 4 threads; RMSD of the zone's
atoms / C-alphas to the deposited model):
  helix: 6 helices of 10 - 15 residues moved 5 A across their axis (the direction into the fewest atoms), 4-residue ramps,
  zone = helix + ramps (18 - 23 residues), start 4.40 / 4.34 A median: live refinement 3.68 / 3.28 A (0 of 6 under 1 A
  C-alpha, 23 s), flexible fit 0.60 / 0.17 A (6 of 6, worst C-alpha 0.35 A, 10 s). Without the search 4 of 6 (median
  C-alpha 0.67 A); with the first level at 3x the resolution alone (5.7 A: Gaussian sd 1.3 A) 2 of 6. The other atoms'
  density subtracted from the blurred levels (DIFFERENCE) was neutral (0.18 vs 0.17 A C-alpha) at 1.6x the time: off.
  domain: residues 737 - 1023 (domain 5, 287 residues, 2.3k atoms) turned 8 / 15 deg about the free axis through
  CA 736 (scripts/modelmorph_eval.py's rule), zone from 731, start 1.99 / 1.97 and 8.95 / 8.93 A: live 0.75 / 0.61 and
  8.84 / 8.79 A (36 / 41 s); flexible fit 0.36 / 0.17 and 0.35 / 0.17 A (30 - 32 s); without search and rigid bodies
  0.43 / 0.19 and 6.89 / 6.77 A. Control (the deposited model's own zone fitted): it moves 0.30 / 0.15 A (helices),
  0.36 / 0.17 A (domain). On an RTX 5080 (shared desktop card) slower, launch-bound as the editor's other zones: helices
  39 s (live 98 s), domain 15 deg 59 s - the worker stays on the CPU (modelzone_api).
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

from . import gpu
from . import modelrefine as mr
from . import modelzone as mz
from .modelzone import LIVE_ITERS, LIVE_RETRIES, Live, _np

COARSE_X, COARSE_A = 3.0, 10.0  # the first blur level: 3x the resolution, at least 10 A (capture range is in A: a 1.9 A
                                # map's 5.7 A level, Gaussian sd 1.3 A, held 2 of 6 helices moved 5 A where they were)
FINE_X = 1.4                    # the last blur level, x the resolution; the levels between are geometric (3 or 4 in all)
STAGE_ITERS = 200               # L-BFGS iterations per level at most
STAGE_SETTLED = 2e-4            # a level ends when three rounds in a row each gained less than this share of the energy
ELASTIC_CUTOFF_A = 10.0         # residue pairs (C-alpha / P) closer than this at the start are tied
ELASTIC_W, ELASTIC_LAST = 1.0, 0.5   # their weight (energy per A^2 of distance change) at the blur levels, the last one
ELASTIC_FINAL = 0.2             # ... and at the resolution (the live refinement): local fitting free, the shape kept
RIGID_MIN_RES = 30              # rigid bodies (the zone's structural domains) for zones of this many residues or more
RIGID_ITERS = 150
RIGID_ENM = 0.1                 # the network's weight in the rigid stage (modelmorph.RIGID_ENM)
LINK_SIGMA_A = 0.5              # bonds to the fixed shell and between bodies: soft springs in the rigid stage
RIGID_LINK_MAX = 2.0            # ... the stage undone when one ends stretched further (A)
SS_W = 1.0
SEARCH = os.environ.get("CELERIS_FLEX_SEARCH", "1") == "1"      # the rigid search first (CELERIS_FLEX_SEARCH=0: off)
SEARCH_A, SEARCH_STEP, SEARCH_DEG = 8.0, 1.5, 18.0   # the rigid search: shifts within 8 A, turns to 18 deg
SEARCH_ATOMS = 400              # scored atoms (backbone + CB) at most
SEARCH_GAIN = 0.25              # mean z the best placement must gain over the start
LINK_FREE_A, LINK_PEN = 2.0, 0.02   # bonds to the shell: free up to 2 A of stretch, then 0.02 z per A^2
DIFFERENCE = os.environ.get("CELERIS_FLEX_DIFFERENCE", "0") == "1"    # the other atoms' density out of the blurred levels: neutral (helices 0.18 vs 0.17 A CA, 1.6x the time), off


def levels(res_a: float) -> list:
    """The blur levels (A) before the live refinement at the resolution: from max(COARSE_X res, COARSE_A) down to
    FINE_X res, geometric, 4 levels when they span more than 3x, else 3."""
    hi, lo = max(COARSE_X * res_a, COARSE_A), FINE_X * res_a
    n = 4 if hi / lo > 3.0 else 3
    return [round(float(hi * (lo / hi) ** (k / (n - 1))), 2) for k in range(n)]


def _rotmat(u, deg) -> np.ndarray:
    u = np.asarray(u, np.float64) / np.linalg.norm(u)
    th = math.radians(float(deg))
    K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
    return np.eye(3) + math.sin(th) * K + (1 - math.cos(th)) * K @ K


def _fib(n: int) -> np.ndarray:
    """n axes over the sphere (Fibonacci); a turn by -a about u is a turn by a about -u, so all of them."""
    k = np.arange(n) + 0.5
    phi, z = np.pi * (1 + 5 ** 0.5) * k, 1 - 2 * k / n
    return np.stack([np.sqrt(1 - z ** 2) * np.cos(phi), np.sqrt(1 - z ** 2) * np.sin(phi), z], 1)


def _anchor_atoms(eng, residues, moving) -> np.ndarray:
    """One atom per moving residue (CA; P / C4' of nucleic acids), global indices."""
    mv_ = set(int(a) for a in moving)
    out = []
    for r in residues:
        at = eng.T.res_atoms[int(r)]
        for nm in ("CA", "P", "C4'"):
            a = at.get(nm)
            if a is not None and int(a) in mv_:
                out.append(int(a))
                break
    return np.asarray(out, np.int64)


def _cube(eng, tvol, x_box: torch.Tensor, pad_a: float):
    """A cube of the target map around x_box (+ pad_a), zero outside the map: (cube, origin of voxel 0)."""
    ap, n0 = eng.apix, np.asarray(tvol.shape[::-1])
    xb = _np(x_box).astype(np.float64)
    lo = np.floor((xb.min(0) - pad_a - eng.origin) / ap).astype(int)
    hi = np.ceil((xb.max(0) + pad_a - eng.origin) / ap).astype(int)
    n = int((hi - lo).max())
    n += n % 2
    cube = np.zeros((n, n, n), np.float32)
    a, b = np.maximum(lo, 0), np.minimum(lo + n, n0)
    if (b > a).all():
        cube[a[2] - lo[2]:b[2] - lo[2], a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]] = _np(tvol[a[2]:b[2], a[1]:b[1], a[0]:b[0]])
    return cube, eng.origin + lo * ap


def blurred_level(eng, tvol, res_a: float, x_box: torch.Tensor, moving=None, dev=None):
    """MapLevel of the target map at res_a on a box around x_box, z-scored at the model's atoms inside that box. moving
    (global atom indices; DIFFERENCE): the density the other atoms explain taken out - their model map at the map's
    resolution, blurred the same way, scaled to the map by least squares over the box - so the moving part is drawn to
    density nobody occupies, not into its neighbours' (a blurred map merges them)."""
    from . import modelval as mv
    from .modelfit import lowpass
    pad = 16.0
    dev = eng.dev if dev is None else dev            # (a FlexFit's own device: a big zone's GPU route)
    cube, o = _cube(eng, tvol, x_box, pad + 4.0)
    lv = mr.MapLevel(cube, eng.apix, o, float(res_a), x_box, dev, pad_a=pad)
    with torch.no_grad():
        X = torch.as_tensor(eng.x, device=dev, dtype=torch.float32)
        lo, hi = lv.o, lv.o + (lv.size - 1) * lv.ap
        inside = ((X > lo + 2.0) & (X < hi - 2.0)).all(1)
        if int(inside.sum()) > 20:
            sd = float(lv.rho(X[inside]).std())
            if math.isfinite(sd) and sd > 1e-6:
                lv.V = lv.V / sd
        if moving is not None and DIFFERENCE:
            keep = np.zeros(eng.T.n, bool)
            near = ((X > lo - 6.0) & (X < hi + 6.0)).all(1)
            keep[_np(near).astype(bool)] = True
            keep[np.asarray(moving, np.int64)] = False
            if keep.sum() > 20:
                from dataclasses import replace
                m = replace(mv.subset(eng.model, keep), xyz=eng.x[keep], b=eng.b[keep].astype(np.float32))
                mm = lowpass(mv.model_map(m, cube.shape[0], eng.apix, o, dev=dev), eng.apix, eng.res)
                lm = mr.MapLevel(_np(mm), eng.apix, o, float(res_a), x_box, dev, pad_a=pad)
                a, b = lv.V.reshape(-1), lm.V.reshape(-1)
                am, bm = a.mean(), b.mean()
                k = float(((a - am) * (b - bm)).sum() / ((b - bm) ** 2).sum().clamp_min(1e-9))
                if math.isfinite(k) and k > 0:
                    lv.V = lv.V - k * (lm.V - bm)
                del mm, lm
    return lv


class FlexFit(Live):
    """A Live refinement whose first rounds run against the blurred map levels (`levels`) with an elastic network and
    secondary-structure H-bonds, optionally after a rigid stage; then Live's own loop at the resolution."""

    def __init__(self, eng, z: dict, weight: float, rotamers: bool = False, rigid="auto", stages=None,
                 elastic: float = 1.0, ss: bool = True, what: str = "flexible fit", note=None, x_start=None, route=None):
        self.tvol = eng.tvol
        self.stages = tuple(float(r) for r in (levels(eng.res) if stages is None else stages))     # A
        self.elastic = float(elastic)
        self.rigid_mode = rigid
        self.use_ss = bool(ss)
        self.stage = dict(k=0, n=len(self.stages) + 1, res_a=None, what="starting")
        self.report = dict(stages=[], search=None, rigid=None, elastic_pairs=0, ss_hbonds=0)
        super().__init__(eng, z, weight, rotamers=rotamers, what=what, x_start=x_start, note=note, route=route)

    # -------------------------------------------------------------- the extra terms
    def _terms(self):
        """The elastic network (E.ref) and the zone's helix / strand H-bonds (appended to E.extra), local indices."""
        from . import modelrestr as mrs
        eng, s = self.eng, self.s
        E, L = s.E, s.L
        anc = _anchor_atoms(eng, self.z["residues"], s.moving)
        x0 = torch.as_tensor(self.base, device=self.dev)
        if len(anc) >= 2 and self.elastic > 0:
            ii = torch.as_tensor(s.g2l[anc], device=self.dev)
            c = x0[ii]
            d = torch.cdist(c, c)
            a, b = torch.nonzero((d < ELASTIC_CUTOFF_A) & (d > 0), as_tuple=True)
            k = a < b
            E.ref = (ii[a[k]], ii[b[k]], d[a, b][k])
            self.report["elastic_pairs"] = int(k.sum())
        if self.use_ss and not (eng.restr.ss["on"] and eng.restr.ss["pairs"]):
            xg = eng.x.copy()
            xg[L] = _np(self.base).astype(np.float64)
            hb = mrs.ss_hbonds(xg, eng.model)
            mov = np.zeros(eng.T.n, bool)
            mov[s.moving] = True
            rows = [(s.g2l[o], s.g2l[n]) for o, n, _d in hb if s.g2l[o] >= 0 and s.g2l[n] >= 0 and (mov[o] or mov[n])]
            if rows:
                t = lambda v, dt=torch.float32: torch.as_tensor(np.asarray(v), device=self.dev, dtype=dt)   # noqa: E731
                n = len(rows)
                add = (t([r[0] for r in rows], torch.long), t([r[1] for r in rows], torch.long), t([mrs.SS_D0] * n),
                       t([mrs.SS_SIGMA] * n), t([SS_W] * n), t([mrs.SS_ALPHA] * n))
                E.extra = add if E.extra is None else tuple(torch.cat([p, q]) for p, q in zip(E.extra, add))
                self.n_own_extra = n                  # (the last rows: modelzone.carry_terms takes them to a wider shell)
            self.report["ss_hbonds"] = len(rows)

    # -------------------------------------------------------------- the thread
    def _loop(self):
        self._terms()
        eng = self.eng
        # (self.s / self.base read at each stage: a round may widen the zone's shell - Live._reshell)
        v = self.base[self.s.mov_t].clone().requires_grad_(True)
        nres = len(self.z["residues"])
        if self.stages and self.rigid_mode is not False and SEARCH:
            r_s = self.stages[min(1, len(self.stages) - 1)]
            self._set_stage(0, r_s, "rigid search")
            lv = blurred_level(eng, self.tvol, r_s, self.base, self.s.moving, dev=self.dev)
            v = self._search(v, lv)
            del lv
            if self.stop:
                return
        if self.stages and (self.rigid_mode is True or (self.rigid_mode == "auto" and nres >= RIGID_MIN_RES)):
            self._set_stage(0, self.stages[0], "rigid bodies")
            lv = blurred_level(eng, self.tvol, self.stages[0], self.base.index_put((self.s.mov_t,), v.detach()), self.s.moving,
                               dev=self.dev)
            v = self._rigid(v, lv)
            if self.stop:
                return
        for k, f in enumerate(self.stages):
            self._set_stage(k, f, "flexible fit")
            lv = blurred_level(eng, self.tvol, f, self.base.index_put((self.s.mov_t,), v.detach()), self.s.moving, dev=self.dev)
            self.s.E.w_ref = self.elastic * (ELASTIC_LAST if k == len(self.stages) - 1 else ELASTIC_W)
            t0, r0 = time.perf_counter(), self.rounds
            v = self._rounds(v, lv)
            self.report["stages"].append(dict(res_a=round(f, 2), rounds=self.rounds - r0,
                                              seconds=round(time.perf_counter() - t0, 2), energy=self.energy))
            if self.stop:
                return
            del lv
        self._reshell(v)                           # (moves since the last round: covered before Live's rounds)
        self.s.E.w_ref = self.elastic * ELASTIC_FINAL
        self._set_stage(len(self.stages), eng.res, "refine")
        self.base = self.base.index_put((self.s.mov_t,), v.detach())
        super()._loop()                            # at the resolution: Live's rounds, settling, numbers, pulls

    def _set_stage(self, k, f, what):
        with self.cv:
            self.stage = dict(k=int(k) + 1, n=len(self.stages) + 1, res_a=round(f, 2), what=what)

    def _rounds(self, v, lv):
        """L-BFGS rounds of LIVE_ITERS against the level until STAGE_ITERS or settled; the user's spring and weight
        followed as Live's."""
        s = self.s
        E, mv_ = s.E, s.mov_t
        base = self.base
        zs = E.zs[mv_]
        ref, opt, key = None, None, -1
        last, calm, fails, iters, why = None, 0, 0, 0, None
        while iters < STAGE_ITERS:
            with self.cv:
                if self.stop:
                    return v
                spring, w, k_now = self.spring, self.weight, self.key
                self.phase = "pulling" if spring is not None else "running"
            t0 = time.perf_counter()
            if self._reshell(v):                          # (as modelzone.Live: moved past the shell's reach)
                s = self.s
                E, mv_, base = s.E, s.mov_t, self.base
                zs = E.zs[mv_]
                ref, opt = None, None
            vd = v.detach()
            if ref is None or float((vd - ref).norm(dim=1).max()) > 0.4:
                with torch.no_grad():                     # (as modelzone.Live: the moved atoms' pairs)
                    E.ensure_contacts(base.index_put((mv_,), vd))
                ref = vd.clone()
            if opt is None or k_now != key:
                opt = torch.optim.LBFGS([v], lr=1.0, max_iter=LIVE_ITERS, history_size=20, line_search_fn="strong_wolfe",
                                        tolerance_grad=1e-4, tolerance_change=1e-8)
                last, calm, key = None, 0, k_now

            seen = []

            def closure():
                opt.zero_grad()
                self.evals += 1
                x = base.index_put((mv_,), v)
                e = E.geom(x)
                if w > 0:
                    e = e - w * (zs * lv.rho(v)).sum()
                if spring is not None:
                    kk, tgt, ks = spring
                    e = e + ks * ((v[kk] - tgt) ** 2).sum()
                e.backward()
                if mz.REUSE_LAST:
                    seen.append((v.detach().clone(), e.detach(), torch.isfinite(v.grad).all()))
                return e
            try:
                opt.step(closure)
                e = mz._evaluated(seen, v)            # (as modelzone.Live: the step's own last evaluation)
                if e is None:
                    e = float(closure().detach())
                    e = (e, bool(torch.isfinite(v.grad).all()))
                e, g_ok = e
                ok = math.isfinite(e) and bool(torch.isfinite(v.detach()).all()) and g_ok
            except (RuntimeError, ValueError) as err:
                ok, why = False, err
            if not ok:
                fails += 1
                if fails > LIVE_RETRIES:
                    raise RuntimeError(f"the flexible fit failed {fails} times in a row: {why or 'a non-finite energy'}")
                with torch.no_grad():
                    v.copy_(torch.as_tensor(self.xyz, device=v.device, dtype=v.dtype))
                    v.add_(0.02 * fails * gpu.randn(v.shape, fails, v.device, v.dtype))   # (seeded, any GPU)
                ref, opt = None, None
                continue
            fails = 0
            iters += LIVE_ITERS
            if self._reshell(v):                          # (the step's result on a shell that covers it, as Live's)
                s = self.s
                E, mv_, base = s.E, s.mov_t, self.base
                zs = E.zs[mv_]
                ref, opt, last, calm = None, None, None, 0
                e = self._energy_now(v, lv, w, spring)
            self._publish(v, e, time.perf_counter() - t0)
            if spring is not None:
                last, calm = None, 0
                continue
            calm = calm + 1 if last is not None and last - e < STAGE_SETTLED * (abs(e) + 1.0) else 0
            last = e
            if calm >= 3:
                break
        return v

    def _search(self, v, lv):
        """A rigid-body search on a grid: the moving atoms as one body turned (0 - SEARCH_DEG about 20 axes) and moved
        (within SEARCH_A, SEARCH_STEP A apart) about their centre, scored by the mean z of their backbone + CB atoms in
        the blurred level (the other atoms' density taken out) less a soft penalty on the bonds to the fixed shell
        stretched beyond LINK_FREE_A; then a finer grid around the best. Kept when it gains SEARCH_GAIN z over the
        start: the flexible levels then mend the zone's ends."""
        s = self.s
        E, mv_ = s.E, s.mov_t
        dev = self.dev
        t0 = time.perf_counter()
        nm = s.T.names[s.mov_l].astype(str)
        idx = np.flatnonzero(np.isin(nm, ("N", "CA", "C", "O", "CB")))
        if len(idx) < 8:
            return v
        if len(idx) > SEARCH_ATOMS:
            idx = idx[np.linspace(0, len(idx) - 1, SEARCH_ATOMS).astype(np.int64)]
        it = torch.as_tensor(idx, device=dev)
        with torch.no_grad():
            P = v.detach()
            c = P.mean(0)
            Q = P[it] - c
            zs = E.zs[mv_][it]
            zs = zs / zs.sum()
            bd = E.tt.bonds
            movl = torch.zeros(len(s.L), dtype=torch.bool, device=dev)
            movl[mv_] = True
            one = movl[bd[:, 0]] ^ movl[bd[:, 1]]                   # bonds from a moving atom to the fixed shell
            am = torch.where(movl[bd[one, 0]], bd[one, 0], bd[one, 1])
            af = torch.where(movl[bd[one, 0]], bd[one, 1], bd[one, 0])
            g2m = torch.full((len(s.L),), -1, dtype=torch.long, device=dev)
            g2m[mv_] = torch.arange(len(mv_), device=dev)
            Pe = P[g2m[am]] - c
            Xf = self.base[af]
            l0 = E.tt.bond_d[one]

            def score(R, T):                                     # R (r, 3, 3), T (t, 3) -> (r, t)
                out = torch.empty(len(R), len(T), device=dev)
                for i in range(len(R)):
                    Y = (Q @ R[i].T + c)[None] + T[:, None]       # (t, n, 3)
                    rho = lv.rho(Y.reshape(-1, 3)).reshape(len(T), -1)
                    sc = (rho * zs).sum(1)
                    if len(Pe):
                        Ye = (Pe @ R[i].T + c)[None] + T[:, None]
                        st = ((Ye - Xf[None]).norm(dim=2) - l0[None] - LINK_FREE_A).clamp_min(0)
                        sc = sc - LINK_PEN * (st ** 2).sum(1)
                    out[i] = sc
                return out

            def grid(rad, step):
                k = torch.arange(-rad, rad + 1e-6, step, device=dev)
                T = torch.stack(torch.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3)
                return T[T.norm(dim=1) <= rad + 1e-6]

            def rots(max_deg, n_ang, axes):
                out = [torch.eye(3, device=dev)]
                for a in np.linspace(max_deg / n_ang, max_deg, n_ang):
                    for u in axes:
                        out.append(torch.as_tensor(_rotmat(u, a), device=dev, dtype=torch.float32))
                return torch.stack(out)
            axes = _fib(20)
            s0 = float(score(torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev))[0, 0])
            R1 = rots(SEARCH_DEG, 3, axes)
            T1 = grid(SEARCH_A, SEARCH_STEP)
            S1 = score(R1, T1)
            i, j = divmod(int(torch.argmax(S1)), S1.shape[1])
            Rb, Tb = R1[i], T1[j]
            R2 = torch.stack([torch.as_tensor(_rotmat(u, a), device=dev, dtype=torch.float32) for a in (0.0, SEARCH_DEG / 6)
                              for u in axes[:(1 if a == 0 else len(axes))]]) @ Rb
            T2 = grid(SEARCH_STEP, SEARCH_STEP / 3) + Tb
            S2 = score(R2, T2)
            i2, j2 = divmod(int(torch.argmax(S2)), S2.shape[1])
            best = float(S2[i2, j2])
            R, T = R2[i2], T2[j2]
            ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(torch.trace(R)) - 1) / 2))))
            info = dict(start=round(s0, 3), best=round(best, 3), rotation_deg=round(ang, 1), shift_a=round(float(T.norm()), 2),
                        candidates=int(S1.numel() + S2.numel()), seconds=round(time.perf_counter() - t0, 2), kept=False)
            if best - s0 >= SEARCH_GAIN:
                info["kept"] = True
                v.copy_((P - c) @ R.T + c + T)
        self.report["search"] = info
        self._publish(v, None, time.perf_counter() - t0)
        return v

    def _rigid(self, v, lv):
        """The moving atoms as one body, then as the zone's structural domains, against the coarsest level: rotation
        about each body's centre + shift (Adam, as modeltools.rigid_fit), the bonds leaving a body as soft springs, the
        network weak (RIGID_ENM), no clashes (they held a domain turn, modelmorph). Kept only when the moved zone fits
        the map at 1.4x the resolution better and every link is within 2 A."""
        from .modelmorph import structural_domains
        from .modeltools import _rodrigues
        eng, s = self.eng, self.s
        E, mv_ = s.E, s.mov_t
        base = self.base
        t0 = time.perf_counter()
        pieces = [np.zeros(len(s.mov_l), np.int64)]
        anc = _anchor_atoms(eng, self.z["residues"], s.moving)
        if len(anc) >= 60:
            ar = eng.T.atom_res
            ch = eng.model.chain.astype(str)[anc]
            doms = structural_domains(eng.x[anc], ch, ks=(2,), min_res=30)
            if doms:
                lab_res = {int(ar[a]): int(l) for a, l in zip(anc, doms[0])}
                lab = np.asarray([lab_res.get(int(ar[g]), 0) for g in s.moving], np.int64)
                pieces.append(lab)
        bd = E.tt.bonds
        dev = self.dev
        mov_l = torch.zeros(len(s.L), dtype=torch.long, device=dev) - 1
        zs = E.zs[mv_]
        saved = E.w_ref
        E.w_ref = RIGID_ENM
        start = v.detach().clone()
        cur = start.clone()
        with torch.no_grad():
            fine = blurred_level(eng, self.tvol, 1.4 * eng.res, base, s.moving, dev=dev)
            score0 = float((zs * fine.rho(start)).sum())
        info = dict(bodies=[], kept=False)
        for lab in pieces:
            P = int(lab.max()) + 1
            p = torch.as_tensor(lab, device=dev)
            ml = mov_l.clone()
            ml[mv_] = p
            cross = ml[bd[:, 0]] != ml[bd[:, 1]]                  # bonds leaving a body (to another, or to the shell)
            la, lb, l0 = bd[cross, 0], bd[cross, 1], E.tt.bond_d[cross]
            p0 = cur.detach()
            cnt = torch.zeros(P, device=dev).index_add_(0, p, torch.ones(len(p), device=dev)).clamp_min(1)
            c = torch.zeros(P, 3, device=dev).index_add_(0, p, p0) / cnt[:, None]
            r0 = p0 - c[p]
            rg = (torch.zeros(P, device=dev).index_add_(0, p, (r0 ** 2).sum(1)) / cnt).sqrt().clamp_min(3.0)
            q = torch.zeros(P, 6, device=dev, requires_grad=True)

            def place(q):
                R = torch.stack([_rodrigues(q[i, :3] / rg[i]) for i in range(P)])
                return torch.einsum("nij,nj->ni", R[p], r0) + c[p] + q[p, 3:]
            opt = torch.optim.Adam([q], lr=0.2)
            best = (math.inf, q.detach().clone())
            for it in range(RIGID_ITERS):
                if self.stop:
                    return v
                for g in opt.param_groups:
                    g["lr"] = 0.01 + 0.19 * 0.5 * (1 + math.cos(math.pi * it / max(RIGID_ITERS - 1, 1)))
                opt.zero_grad()
                pm = place(q)
                x = base.index_put((mv_,), pm)
                e = -self.weight * (zs * lv.rho(pm)).sum()
                e = e + ((((x[la] - x[lb]).norm(dim=1) - l0) / LINK_SIGMA_A) ** 2).sum()
                e = e + sum(E.some_terms(x, ("reference",)).values())
                e.backward()
                ev = float(e.detach())
                if ev < best[0]:
                    best = (ev, q.detach().clone())
                opt.step()
                if it % 10 == 0 and bool(torch.isfinite(pm).all()):    # (a preview: only finite coordinates shown)
                    self._publish(pm, None, 0.0)
            with torch.no_grad():
                cur = place(best[1])
                qq = best[1]
                info["bodies"].append(dict(n=P, rotation_deg=[round(math.degrees(float(qq[i, :3].norm()) / float(rg[i])), 2) for i in range(P)],
                                           shift_a=[round(float(qq[i, 3:].norm()), 2) for i in range(P)]))
        with torch.no_grad():
            x = base.index_put((mv_,), cur)
            stretch = float(((x[bd[:, 0]] - x[bd[:, 1]]).norm(dim=1) - E.tt.bond_d).abs().max()) if len(bd) else 0.0
            score1 = float((zs * fine.rho(cur)).sum())
        E.w_ref = saved
        info.update(gain=round(score1 - score0, 2), link_max_a=round(stretch, 2), seconds=round(time.perf_counter() - t0, 2))
        if score1 > score0 and stretch <= RIGID_LINK_MAX:
            info["kept"] = True
            with torch.no_grad():
                v.copy_(cur)
        self.report["rigid"] = info
        self._publish(v, None, 0.0)
        return v

    # -------------------------------------------------------------- the page's side
    def frame(self, since: int = 0, nsince: int = 0, fmt: str = "") -> dict:
        out = super().frame(since, nsince, fmt)
        with self.cv:
            out["stage"] = dict(self.stage)
            out["flex"] = dict(self.report)
        return out


def start(eng, z: dict, weight=None, rotamers: bool = False, rigid="auto", elastic: float = 1.0, ss: bool = True,
          what: str = "flexible fit", x_start=None, note=None) -> dict:
    """The flexible fit of zone z as the engine's running refinement (accept / reject / frames as live_start's); x_start:
    where the zone starts (a tool's move: modelswing's placement), else the accepted coordinates."""
    if eng.live is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    if eng.pending is not None or eng.build_open is not None:
        raise ValueError("accept or reject the open edit first")
    eng.tug = None
    w = eng.weight if weight is None else float(weight)
    if x_start is not None:                         # (a placement past the map level's box: the level built again)
        eng.cover(x_start)
    rt = eng.route(len(z["moving"]), what)          # a chain or a big range on a GPU when one is free now
    try:
        eng.live = FlexFit(eng, z, w, rotamers=rotamers, rigid=rigid, elastic=elastic, ss=ss, what=what, route=rt,
                           x_start=x_start, note=note)
    except BaseException:
        rt.release()
        raise
    s = eng.live.s
    return dict(atoms=s.moving.tolist(), residues=[int(r) for r in z["residues"]], shell=[int(r) for r in z["shell"]],
                moving_atoms=int(len(s.moving)), fixed_atoms=int(len(s.L) - len(s.moving)), weight=w, target=dict(eng.target),
                diameter_a=z.get("diameter_a", 0.0), what=what, xyz=eng._vox(eng.live.start), note=eng.live.note, live=True,
                stages=list(eng.live.stages) + [round(eng.res, 2)], **rt.answer())
