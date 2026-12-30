# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Focused model refinement on a Refine model in map page: zone refinement (real-space refinement of a zone, Emsley et al. 2010) and
tug (atoms pulled during a running refinement, Croll 2018), with the RefineModel restraints and map term (modelrefine.py), on the residues around a chosen one.

    eng = ZoneEngine(model, map, apix, origin_a, resolution, map_weight)    # once per page: topology, map level (~1-5 s)
    out = eng.refine(residues=[i], diameter_a=10)                           # a proposal: the zone's new coordinates, numbers before / after
    eng.accept() / eng.reject() / eng.undo() / eng.redo()
    eng.tug_start(atom, diameter_a); eng.tug_step(target_xyz); eng.tug_end()   # the atom pulled by a spring, the zone minimised
    out = eng.anneal(residues=[i], steps=300, temperature=3)                # shaken (Langevin on the same energy), then refined
    eng.live_start(residues=[i]); eng.live_frame(since, target=...); eng.accept()   # refinement that keeps running (Live), pulled
    modeltools.pepflip_start / rotamer_start / backrub_start / rigid_fit / Checks   # the editing tools, the list of problems

The zone: every residue with an atom within diameter / 2 of the centre (the chosen atom, or each chosen residue's centroid;
the chosen residues always) moves; residues with an atom within SHELL_A of a moving atom stay fixed but keep every restraint
that crosses to the zone (bonds, angles, torsions, Ramachandran, planes, contacts with riding hydrogens), so the zone's
edge cannot tear. The energy is restraints.build's over those atoms only (a sub-topology: terms with every atom in the zone
or its shell and at least one moving); the map term is MapLevel's at the job's resolution with the job's map weight, its z
normalisation the whole model's. Pinned atoms never move. B refinement (off by default): one B per moving residue by
correlation with the map near its atoms, the shell's B fixed.

The map refined against (`set_target`; op set_map = `target_entry`, the page's Maps panel, modelmaps.py): another map on
the job's grid or the job's map with a B. `level` / `tvol` are that target (zones, Live - each run keeps the level it
started with -, rotamers, waters' peaks); `vol` stays the job's map, so Q, CC_mask, Checks and the live numbers keep one
reference. A change of target is an edit of its own (undo / redo switch the map back and forth; refused while an edit is
open), state.json keeps it ("target", restored by open_engine), every response's state says it (`map_target`). Each
history entry carries `map` {map, b} (entries without it: the job's map, B 0), and Save writes `maps_used` (target changes
left out) and the target into the job's edits json. Measured on CB1 085 (residue 300's zone): refining against B -100 /
+200 moved it 0.11 / 0.09 A from the job's map's result; Q measured in the job's map either way.

The page's server side (modelzone_api.py) runs this in a worker process of its own per job (`serve`), which keeps the edit
history in data/NNN/model_edit/ (state.json) so a page reopened later goes on where it stopped; saving makes a new RefineModel
job whose model is the edited one (RefineModelSettings.edits), with its report and the comparison with the model it was made
from.

Measured (scripts/modelzone_eval.py; 6 sites > 30 A apart, each zone's region perturbed, RMSD of its atoms to the deposited
model; zone = the 10 A sphere, rotamers on):
  speed, beta-gal chain A in EMD-7770 (1.9 A), CPU 4 threads: 6 / 10 / 15 A sphere 9 / 55 / 123 moving atoms, 0.34 / 0.64 /
  0.92 s (rotamers on 0.69 / 1.26 / 1.67 s); open 0.2 s (2 s with the job's map read); tug 57 ms a step (17 Hz, 12 L-BFGS
  iterations), settle 0.6 s. RTX 5090 (shared, 90 % busy): 1.1 / 1.9 / 2.1 s, tug 5.7 Hz, open 5.8 s - small zones are
  launch-bound, so the worker runs on the CPU (modelzone_api: CELERIS_ZONE_DEVICE=auto tries a GPU). Zones of GPU_MIN_ATOMS
  moving atoms or more (a chain, a long range, Refine all; live refinement, flexible fit, rigid-body fit) go to a GPU when
  one is free now (ZoneEngine.route / Route: the GPU ledger's slot without waiting, GPU_MIN_FREE free; a copy of the target
  map level there, the zone's restraints built there, the slot and the tensors given back when the run ends); else the
  CPU, and the answer says why (device / device_label / device_why). The engine's coordinates and history stay where they
  are: a routed run is an ordinary live refinement or proposal. CELERIS_ZONE_BIG_DEVICE=cpu keeps big zones on the CPU.
  Measured (scripts/zone_route_eval.py: 6CVM chains A-C, 24,579 atoms, in their 3 A model map; 4 CPU threads): chain A
  (8,193 atoms) live refinement settled and accepted 11.1 -> 7.7 s (RTX PRO 4000 Blackwell), flexible fit 22.6 -> 14.7 s,
  rigid fit 3.9 -> 3.0 s (RTX 5090; half of it the CPU-side numbers); rigid fit + refine of each chain 43.1 -> 38.7 s;
  CPU and GPU results 0.01-0.04 A rmsd apart, CC_mask / Q equal to 4 decimals. A worker's first GPU work adds 3-8 s (CUDA
  start); a GPU another program keeps busy was slower than the CPU (whole-model run 114 vs 53 s), hence GPU_OTHER_GB.
  quality, 1.2 A smooth shift + chi1 turned 120 deg: beta-gal start 1.54 A -> zone 0.75, zone + rotamers 0.53 (side chains
  1.46), whole-model RefineModel from the same start 0.60 (1.54; 99 s); Q 0.369 -> 0.688 vs whole 0.666 (deposited 0.705).
  HCN1 (EMD-8511, 3.5 A): 1.34 -> 0.59 / 0.57 vs whole 0.73. No zone tore its edge (worst edge bond z <= 0.9; the start's
  12-165). Rotamer search before and after the minimisation, the lower energy kept (ROTAMER_ORDER best): beta-gal shift
  0.53 vs 0.58 (after only) / 0.63 (before only); moved loops (2.5 A) 0.58 vs 1.06 for before-only.
  anneal (heat 10, 300 steps, then kept only if lower than a plain refine): moved loops 0.53 vs 0.58, wrong rotamers 0.34 vs
  0.36, shift 0.58 vs 0.53 on beta-gal (side chains 1.20 vs 1.46, Q +0.008), HCN1 0.67 vs 0.57; flipped peptides not fixed
  by either. 2-3x the time of a refine.

Live refinement (the page's Refine: `live_start`, `Live`; scripts/modelzone_eval.py live / livespeed, beta-gal chain A in
EMD-7770, 6 sites, run until settled then accepted): a round = LIVE_ITERS L-BFGS iterations = one coordinate update.
  speed, 10 A zone (54-66 moving atoms): 45-53 rounds/s on 4 CPU threads (settled in 0.8-1.3 s), 16-18 on an idle RTX 5090
  (launch-bound); the whole chain (8,193 atoms) 4.6 rounds/s CPU, 10.2 GPU. The page shows 11-38 updates/s (one request
  per animation frame, a headless browser's renderer).
  quality: 1.2 A shift + chi1 120 deg: 1.54 -> 0.45 A, Q 0.37 -> 0.70 (deposited 0.705), problems in the regions 120 -> 1
  (5 of 6 sites clean); chi1 120 deg alone: 0.88 -> 0.66 A (side chains 2.98 -> 1.93), auto-fit rotamer (modeltools) 0.20 A
  (0.58), problems 15 -> 3 / 0; flipped peptide: 0.52 -> 0.61 A (refining does not flip it back), pepflip 0.11 A, problems
  23 -> 11 / 0. Problems re-checked after each accept in 0.04-0.14 s; undo gives the coordinates before exactly.
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import sys
import tempfile
import threading
import time
from uuid import uuid4
from weakref import WeakSet

import numpy as np
import torch

from . import gpu
from . import modelrefine as mr
from . import pathmap

SHELL_A = 7.0                   # fixed neighbours: residues with an atom this close to a moving atom
LEVEL_EDGE_A = 8.0              # the map level is built again around the model when an atom comes this close to a side
                                # where the level was cut inside the map (ZoneEngine.cover; a new level has 14 A)
LEVEL_POINT_A = 2.0             # ... or a point the build tools read the map at (modelbuild._density) this close
LEVEL_RETRY_S = 30.0            # a level that could not be built (no memory): the same voxel box and target map tried
                                # again after this long
LEVEL_FAILED_KEPT = 8           # ... of the last this many that failed
RESHELL_A = 10.0                # a live run's shell chosen again (Live._reshell) this wide: room for the next moves
TOUCH_PAD_A = 5.0               # Live's list of the atoms that could touch the zone: those within touch + this of a moving
                                # atom, made again when one moved this far (`_touching`)
ITERS = 120                     # L-BFGS iterations of a zone refine
TUG_K = 300.0                   # the tug's spring (energy per A^2; a bond 1 A off costs 2500): the atom follows a 3 A pull
                                # by 1.35 A in a synthetic map (60: 0.49 A, 1000: 1.93 A with the zone's edge at 4 sigma)
TUG_ITERS = 12                  # L-BFGS iterations per tug step
MAX_HISTORY = 200
ANNEAL_DT = 0.005               # Langevin step (unit masses, energy in the restraints' units; 0.02 was unstable: bonds heated at kT 0)
ANNEAL_GAMMA = 5.0              # friction
ANNEAL_COMPARE = os.environ.get("CELERIS_ZONE_ANNEAL_COMPARE", "1") == "1"
ANNEAL_MAX_STEP = 0.05          # A: no atom moves further in one step
ROTAMER_ORDER = os.environ.get("CELERIS_ZONE_ROTAMERS", "best")    # rotamer search before and after the minimisation (scripts/modelzone_eval.py: beta-gal side chains 1.31 / 1.64 / 1.30 A for before / after / both)
CONVERGED = 1e-4                # a minimisation stops when a round of REFRESH iterations gains less than this share
LIVE_ITERS = 4                  # L-BFGS iterations per round of a live refinement (one coordinate update for the page)
LIVE_REFRESH_A = 0.4            # its contact list made again when a moving atom went this far since the last one
TRACE_BASES = 2                 # traces kept to send the next one as a change (ZoneEngine.trace_out; + the page's own)
LIVE_SETTLED = 2e-5             # settled: three rounds in a row each gained less than this share of the energy
LIVE_CALM = 3
LIVE_RETRIES = 3                # a round that fails (non-finite energy, a linear-algebra error) restarts from the last good coordinates
GPU_MIN_ATOMS = 7000            # a zone of this many moving atoms or more runs on a GPU when one is free now (Route), smaller
                                # ones on the worker's CPU. Live rounds/s, 6CVM chains A-C in its 3 A model map, 4 CPU threads
                                # (Threadripper PRO 9955WX, other work on it) vs an idle RTX PRO 4000 Blackwell: moving atoms
                                # 91 50.5 / 18.3, 494 28.9 / 18.9, 804 33.5 / 21.5, 1,606 25.4 / 18.5, 3,197 18.5 / 19.6,
                                # 5,613 10.6 / 17.9, 8,193 (a chain) 8.4 / 20.7, 16,386 4.7 / 17.3, 24,579 3.8 / 14.5; an
                                # RTX 5090 beside the same CPU model: 91 53.9 / 20.3, 1,606 29.0 / 20.3, 3,197 18.1 / 19.4,
                                # 8,193 10.0 / 21.4. The GPU is launch-bound at ~18-21 whatever the size, the CPU falls with
                                # it: equal near 3,000 on both. With the CPU fast paths of the editor's back end
                                # (4 threads of a Threadripper PRO 9955WX vs an idle RTX PRO 4000, chains of a
                                # 46k-atom model from a perturbed start): 1,744 43.0 / 21.4, 3,302 36.7 / 24.6, 6,604 27.7 /
                                # 25.4, 13,208 19.1 / 23.2, 26,416 11.2 / 20.1 - equal near 7,000 now. An Intel laptop the
                                # same (Core Ultra 7 268V, 4 threads, Windows, torch 2.15 XPU vs its Arc 140V iGPU; the same
                                # chains of a 46k-atom model in its own map): 88 16.8 / 5.7, 1,744 12.0 / 6.4, 3,302 8.6 /
                                # 6.2, 6,604 5.7 / 5.5, 13,208 3.7 / 5.1, 26,416 2.3 / 4.2, the whole model 1.5 / 3.3:
                                # 3,000 -> 7,000 (the rigid and flexible fits follow it, their own crossovers
                                # not measured)


def _np(t) -> np.ndarray:
    return t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)


# ------------------------------------------------------------------------------------------------- the zone's topology
def mv_subset(m, keep):
    from .modelval import subset
    return subset(m, keep)


class Sub:
    """The restraints of a zone: a Topology over the zone's atoms L (moving + fixed shell) holding the terms that touch a
    moving atom, its Energy, and the index maps. Residue numbers stay the whole model's (atom_res, res_atoms by residue)."""

    def __init__(self, T, L: np.ndarray, moving: np.ndarray, dev, excl_ij, zmean: float, geometry=None):
        from types import SimpleNamespace
        from .restraints import _nh
        L = np.asarray(L, np.int64)
        n = T.n
        g2l = np.full(n, -1, np.int64)
        g2l[L] = np.arange(len(L))
        inL = g2l >= 0
        movG = np.zeros(n, bool)
        movG[moving] = True
        self.L, self.g2l = L, g2l
        self.mov_l = np.flatnonzero(movG[L])                     # local indices of the moving atoms
        self.moving = L[self.mov_l]                              # their global indices

        def rows(idx):
            idx = np.asarray(idx, np.int64)
            if idx.size == 0:
                return np.zeros(len(idx), bool)
            flat = idx.reshape(len(idx), -1)
            return inL[flat].all(1) & movG[flat].any(1)

        S = SimpleNamespace()
        S.model, S.keep, S.n = None, None, len(L)
        S.occ = np.asarray(T.model.occ if T.model is not None else T.occ)[L]
        S.x0 = T.x0[L]
        S.el, S.names, S.atom_res = T.el[L], T.names[L], T.atom_res[L]
        S.res_name, S.res_kind = T.res_name, T.res_kind
        resL = set(T.atom_res[L].tolist())
        S.res_atoms = [({a: int(g2l[k]) for a, k in at.items() if g2l[k] >= 0} if i in resL else {}) for i, at in enumerate(T.res_atoms)]
        ok = rows(T.bonds)
        # geometry: (bond_v, ang_v) of the whole topology to use instead of its own (restraints.present_geometry: the
        # conformation-dependent targets of a refinement that uses them)
        bond_v, ang_v = geometry if geometry is not None else (T.bond_v, T.ang_v)
        S.bonds, S.bond_v = g2l[T.bonds[ok]].reshape(-1, 2), np.asarray(bond_v)[ok]
        ok = rows(T.angles)
        S.angles, S.ang_v = g2l[T.angles[ok]].reshape(-1, 3), np.asarray(ang_v)[ok]
        ok = rows(T.tors)
        S.tors, S.tor_v = g2l[T.tors[ok]].reshape(-1, 4), T.tor_v[ok]
        ok = rows(T.chir)
        S.chir, S.chir_v, S.chir_abs = g2l[T.chir[ok]].reshape(-1, 4), T.chir_v[ok], T.chir_abs[ok]
        S.planes, S.plane_s = {}, {}
        for k, g in T.planes.items():
            ok = rows(g)
            if ok.any():
                S.planes[k], S.plane_s[k] = g2l[g[ok]], T.plane_s[k][ok]
        ok = rows(np.concatenate([T.phi, T.psi], 1)) if len(T.phi) else np.zeros(0, bool)
        S.phi, S.psi = g2l[T.phi[ok]].reshape(-1, 4), g2l[T.psi[ok]].reshape(-1, 4)
        S.rama_res = T.rama_res[ok]
        S.rama_cls = [c for c, k in zip(T.rama_cls, ok) if k]
        ok = rows(T.omega)
        S.omega, S.omega_cis = g2l[T.omega[ok]].reshape(-1, 4), T.omega_cis[ok]
        ok = rows(T.cbeta)
        S.cbeta = g2l[T.cbeta[ok]].reshape(-1, 4)
        tt = np.asarray(T.tether, np.int64)
        S.tether = g2l[tt[movG[tt]]] if len(tt) else np.zeros(0, np.int64)
        S.chi = {}
        for k, (res, atoms) in T.chi.items():
            ok = rows(atoms)
            if ok.any():
                S.chi[k] = (res[ok], g2l[atoms[ok]])
        S.ca = g2l[T.ca[movG[T.ca]]] if len(T.ca) else np.zeros(0, np.int64)
        S.protein, S.links, S.self_restrained = T.protein, T.links, T.self_restrained
        # riding hydrogens whose heavy atoms are all in the zone
        hk, riding = [], {}
        for k, v in T.riding.items():
            nh = _nh(k)
            if not len(v):
                riding[k] = v
                continue
            heavy = v[:, :-nh - 1].astype(np.int64)
            ok = inL[heavy].all(1)
            riding[k] = v[ok].copy()
            hk.append(v[ok, -nh:].astype(np.int64).reshape(-1))
        hk = np.sort(np.concatenate(hk)) if hk else np.zeros(0, np.int64)
        N = T.n + T.n_h
        gmap = np.full(N, -1, np.int64)
        gmap[L] = np.arange(len(L))
        gmap[hk] = len(L) + np.arange(len(hk))
        for k, v in riding.items():
            if not len(v):
                continue
            nh = _nh(k)
            v[:, :-nh - 1] = g2l[v[:, :-nh - 1].astype(np.int64)]
            v[:, -nh:] = gmap[v[:, -nh:].astype(np.int64)]
        S.riding, S.n_h = riding, len(hk)
        S.h_parent = g2l[T.h_parent[hk - T.n]] if len(hk) else np.zeros(0, np.int64)
        S.radius = np.concatenate([T.radius[L], T.radius[hk]]).astype(np.float32)
        S.polar_h = np.concatenate([T.polar_h[L], T.polar_h[hk]])
        S.acceptor = np.concatenate([T.acceptor[L], T.acceptor[hk]])
        S.hb_role = np.concatenate([T.hb_role[L], T.hb_role[hk]]) if getattr(T, "hb_role", None) is not None else None
        ei, ej = excl_ij
        li, lj = gmap[ei], gmap[ej]
        ok = (li >= 0) & (lj >= 0)
        Nl = len(L) + len(hk)
        S.excl = np.sort(li[ok] * Nl + lj[ok])
        S.bonded = S.bonds
        self.T = S
        self.E = mr.Energy(S, dev)
        self.E.zs = self.E.z * self.E.occ / zmean
        self.E.movable = movG[L]
        # moving heavy atoms and the hydrogens that ride on them (for the zone's contact count)
        mvh = np.zeros(Nl, bool)
        mvh[self.mov_l] = True
        if len(hk):
            mvh[len(L):] = movG[T.h_parent[hk - T.n]]
        self.mov_h = torch.as_tensor(mvh, device=dev)
        self.mov_t = torch.as_tensor(self.mov_l, device=dev)
        bm = movG[L][S.bonds] if len(S.bonds) else np.zeros((0, 2), bool)
        self.boundary_bonds = np.flatnonzero(bm.sum(1) == 1) if len(bm) else np.zeros(0, np.int64)
        am = movG[L][S.angles] if len(S.angles) else np.zeros((0, 3), bool)
        self.boundary_angles = np.flatnonzero((am.sum(1) > 0) & (am.sum(1) < 3)) if len(am) else np.zeros(0, np.int64)


def minimise_sub(s: "Sub", xL: torch.Tensor, level, weight: float, iters: int, spring=None) -> tuple:
    """L-BFGS over a zone's moving atoms (its shell fixed): geometry + weight x the map level at the moving atoms (+ a
    spring: (local moving index, target (3,), k)), in rounds of REFRESH iterations with the contact list made again
    between them; a round that goes non-finite starts again from its start with a fresh curvature history (at most
    twice). Returns (the zone's coordinates, function evaluations)."""
    E, lv = s.E, level
    base = xL.detach().clone()
    mv_ = s.mov_t
    v = base[mv_].clone().requires_grad_(True)
    zs = E.zs[mv_]
    opt = torch.optim.LBFGS([v], lr=1.0, max_iter=min(iters, mr.REFRESH), history_size=30, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-3, tolerance_change=1e-6)

    def closure():
        opt.zero_grad()
        x = base.index_put((mv_,), v)
        e = E.geom(x)
        if weight > 0:
            e = e - weight * (zs * lv.rho(v)).sum()
        if spring is not None:
            k, tgt, kk = spring
            e = e + kk * ((v[k] - tgt) ** 2).sum()
        e.backward()
        return e
    done, last, fails = 0, None, 0
    while done < iters:
        with torch.no_grad():
            E.refresh(base.index_put((mv_,), v.detach()))
        good = v.detach().clone()
        try:                                      # a line search can overshoot along a flat direction (a saturated
            opt.param_groups[0]["max_iter"] = min(iters - done, mr.REFRESH)
            before_iter = opt.state[v].get("n_iter", 0)
            opt.step(closure)
            e0 = float(closure().detach())
            ok = math.isfinite(e0) and bool(torch.isfinite(v).all()) and bool(torch.isfinite(v.grad).all())
        except (RuntimeError, torch.linalg.LinAlgError):
            ok = False
        if not ok:                                # back to the round's start with a fresh curvature history
            with torch.no_grad():
                v.copy_(good)
            fails += 1
            if fails > 2:
                break
            opt = torch.optim.LBFGS([v], lr=0.5 ** fails, max_iter=min(iters, mr.REFRESH), history_size=30,
                                    line_search_fn="strong_wolfe", tolerance_grad=1e-3, tolerance_change=1e-6)
            continue
        done += max(1, opt.state[v].get("n_iter", before_iter) - before_iter)
        if last is not None and last - e0 < CONVERGED * (abs(e0) + 1.0):
            break                                 # the last round gained almost nothing: converged
        last = e0
    return base.index_put((mv_,), v.detach()), opt.state[opt._params[0]].get("func_evals", 0)


# ------------------------------------------------------------------------------------------------- a refinement that keeps running
TIGHT_CONTACTS = True           # a live run's contact list: each pair within its own contact distance + the skin
                                # (modelrefine.Energy.tight_contacts; 46k atoms: 0.97 -> 0.33 M pairs, the same energy)
REUSE_LAST = True               # a round's energy taken from L-BFGS's own evaluation at the point it ended on (the line
                                # search's accepted step), not one more evaluation (1 in 6 of a round's)


def riding_h(T) -> float:
    """The longest riding X-H bond of the topology (A; 0 without riding H)."""
    from .restraints import _nh
    h = 0.0
    for k, v in (T.riding or {}).items():
        if len(v):
            h = max(h, float(np.asarray(v)[:, -_nh(k) - 1].max()))
    return h


def touch_radii(T) -> tuple[np.ndarray, float]:
    """(R per heavy atom, the margin) such that two heavy atoms i, j - or their riding H - can be inside a contact
    distance only when closer than R_i + R_j - margin: R = the atom's contact radius (the whole topology's: an iodine
    outside a zone of C / N / O counts with its own; at least the largest riding H's) + the longest riding X-H, margin =
    the smallest contact margin (modelrefine NB_MARGIN / NB_MARGIN_H). Contact distances are sums of radii less H-bond
    allowances and the margin, so this bounds every pair."""
    from .modelrefine import NB_MARGIN, NB_MARGIN_H
    rad = np.asarray(T.radius, np.float64)
    rh = float(rad[T.n:].max()) if len(rad) > T.n else 0.0
    R = np.maximum(rad[:T.n], rh) + riding_h(T)
    return R, min(NB_MARGIN, NB_MARGIN if NB_MARGIN_H is None else NB_MARGIN_H)


def touch_a(T, contact_a: float) -> float:
    """A zone's contact reach (contact_a: its Energy's cutoff less its skin) + the longest riding X-H on each side: the
    heavy-atom distance below which two of its atoms, or their riding H, can touch (3.45 + 2 x 1.1 on a protein)."""
    return float(contact_a) + 2.0 * riding_h(T)


def _riding_refs(T, atoms) -> np.ndarray:
    """The heavy atoms the riding H of these atoms are built from (their riding groups' atoms)."""
    from .restraints import _nh
    atoms = np.asarray(atoms, np.int64)
    out = []
    for k, v in (T.riding or {}).items():
        if len(v):
            v = np.asarray(v)
            g = v[:, :-_nh(k) - 1].astype(np.int64)
            out.append(g[np.isin(g[:, 0], atoms)].reshape(-1))
    return np.unique(np.concatenate(out)) if out else np.zeros(0, np.int64)


def carry_terms(s0: "Sub", s1: "Sub", n_own: int = 0):
    """A zone's extra terms onto its widened Sub (Live._reshell; s1.L holds s0.L): the reference / elastic network
    (E.ref, E.w_ref) and the last n_own rows of E.extra (FlexFit's H-bonds, after the user's restraints, which s1 has
    made again for its own atoms), their atoms by identity (s0's local index -> atom -> s1's local index)."""
    E0, E1 = s0.E, s1.E
    if E0 is None:
        return
    dev = E1.zs.device
    g = torch.as_tensor(s1.g2l[s0.L], device=dev)                 # s0's local index -> s1's

    def m(i):
        return g[i.to(dev)]
    E1.w_ref = E0.w_ref
    if E0.ref is not None:
        a, b, d = E0.ref
        E1.ref = (m(a), m(b), d.to(dev))
    if n_own and E0.extra is not None:
        own = tuple(t[-n_own:].to(dev) for t in E0.extra)
        own = (m(own[0]), m(own[1])) + own[2:]
        E1.extra = own if E1.extra is None else tuple(torch.cat([p, q]) for p, q in zip(E1.extra, own))


def _evaluated(seen: list, v: torch.Tensor):
    """(energy, gradient finite) of the evaluation at v's present coordinates (bit for bit: L-BFGS sets the accepted step
    again from the same start and direction), or None."""
    vd = v.detach()
    for xv, e, g_ok in reversed(seen):
        if torch.equal(xv, vd):
            return float(e), bool(g_ok)
    return None


class Live:
    """Live real-space refinement (Emsley et al. 2010): a thread minimises the zone round after round (LIVE_ITERS L-BFGS iterations each, the
    zone's restraints and the map at the moving atoms, as `ZoneEngine.minimise`) and publishes the coordinates after every
    round, so the page shows them at its own pace (`frame`). A grabbed atom is pulled toward the pointer by a spring
    (TUG_K x strength) while it runs (`grab` / `pull`); released (`release`) the spring goes and the zone settles. Settled
    = LIVE_CALM rounds in a row without a gain: the thread then works out the zone's numbers before / after (as a
    proposal's) and waits for the next pull. With rotamers, the library rotamers are tried once when it first settles
    (mr.rotamer_search, the side chains of the zone), then it settles again. `finish` stops the thread and gives the
    moving atoms' coordinates; the engine accepts them as an edit or goes back to the start."""

    def __init__(self, eng, z: dict, weight: float, rotamers: bool = False, what: str = "refine", x_start=None, note=None,
                 route: "Route | None" = None):
        self.eng, self.z, self.what, self.note = eng, z, what, dict(note or {})
        # where it runs (ZoneEngine.route: a big zone on a GPU, its slot held until finish) and the map it refines
        # against there, kept while it runs
        self.route = route
        self.dev = route.dev if route is not None else eng.dev
        self.level = route.level if route is not None else eng.level
        self.map_tag = eng.map_tag()
        self.s = eng.sub(z, dev=self.dev)
        self._live_energy(self.s)
        L, mv_ = self.s.L, self.s.mov_l
        self.before = eng.x[L].copy()                            # the accepted coordinates of the zone's atoms
        self.x_full = np.asarray(eng.x if x_start is None else x_start, np.float64).copy()
        x0 = self.x_full[L]
        # the atoms that could touch the zone from outside its energy (`_touching`): made when first needed
        self.touch_r, self.touch_m = touch_radii(eng.T)
        self._near = None
        self._clear = None                                       # coordinates last found clear (nothing touching)
        self.n_own_extra = 0                                     # rows a subclass appended to E.extra (FlexFit's H-bonds)
        self.start = x0[mv_].copy()
        self.base = torch.as_tensor(x0, device=self.dev, dtype=torch.float32)
        self._reshell(torch.as_tensor(self.start, device=self.dev, dtype=torch.float32))   # (a tool's start far off)
        self.weight = float(weight)
        self.rot_todo = bool(rotamers) and bool(self.s.E.tt.chi)
        self.cv = threading.Condition()
        self.spring = None                                       # (local moving index, target (3,) in A, k)
        self.key = 0                                             # bumped when the objective changes: a pull, a release, the weight
        self.xyz = x0[mv_].copy()
        self.ver = 1
        self.energy = None
        self.rounds = self.evals = 0
        self.active = 0.0                                        # seconds of computing (not waiting settled)
        self.phase = "running"
        self.numbers, self.nver, self.before_numbers = None, 0, None
        self.rotamers = None
        self.inject = None                                       # (local moving indices, (n, 3) A): a tool's coordinates
        self.tools = []                                          # tools applied inside it (labels), for its history entry
        self.error = None
        self.stop = False
        self.t0 = time.perf_counter()
        self.thread = threading.Thread(target=self._run, name="live-refine", daemon=True)
        self.thread.start()

    @staticmethod
    def _live_energy(s: Sub):
        s.E.live_contacts = True                                 # (its list checked at every evaluation: the moved
        s.E.tight_contacts = TIGHT_CONTACTS                      # atoms' pairs only, each pair within r0m + skin - exact)

    def _reshell(self, v, dev=None) -> bool:
        """The fixed shell chosen again around where the moving atoms are now (RESHELL_A; the old shell kept too) when
        an atom outside the zone's energy could touch a moving one (`_touching`): it could otherwise come into contact
        unseen (a pull of several A; two waters 8 A apart, one pulled 6 A; two alanines' methyl H facing, CB - CB
        7.05 A, one moved 3.4 A).
        Called before each round, after each step before its coordinates are published, and at Accept (dev: where the
        new energy is made). The moving atoms stay the same, the extra terms go along (`carry_terms`: FlexFit's
        elastic network and H-bonds); True when the zone's energy was made again."""
        s, eng = self.s, self.eng
        if len(s.L) >= eng.T.n:
            return False
        xm = _np(v.detach()).astype(np.float64)
        if self._clear is not None and self._clear.shape == xm.shape and np.array_equal(self._clear, xm):
            return False                                  # (checked at these coordinates already: after the last step)
        if not self._touching(xm):
            self._clear = xm
            return False
        self._clear = None
        x = self.x_full.copy()
        x[s.moving] = xm
        z = eng.zone_of(self.z["residues"], x, shell_a=RESHELL_A)
        if not np.array_equal(z["moving"], s.moving):
            return False
        L = np.union1d(z["L"], s.L)
        if len(L) == len(s.L):
            return False
        self._near = None
        z2 = dict(self.z, L=L, shell=np.union1d(np.asarray(self.z["shell"], np.int64), z["shell"]))
        dev = self.dev if dev is None else dev
        s2 = eng.sub(z2, dev=dev)
        self._live_energy(s2)
        carry_terms(s, s2, self.n_own_extra)
        self.s, self.z = s2, z2
        self.before = eng.x[L].copy()
        self.base = torch.as_tensor(x[L], device=dev, dtype=torch.float32)
        return True

    def _touching(self, xm: np.ndarray) -> bool:
        """Whether an atom the zone's energy leaves out - a heavy atom outside L, or an atom of L whose riding H the
        zone's energy lacks (its riding group reaches outside L) - is close enough to a moving atom at xm for the two,
        or their H, to touch (`touch_radii`: per pair, the whole topology's radii); or a moving atom lacks a riding H
        itself (the widened zone takes its group's atoms: ZoneEngine.zone_of). Only then can a contact be missing from
        the zone's energy (exact: the zone's own atoms and H are all in it). The atoms within reach + TOUCH_PAD_A of the
        moving ones are kept in a k-d tree, made again when one moved that far."""
        from scipy.spatial import cKDTree
        s, T = self.s, self.eng.T
        R, mg = self.touch_r, self.touch_m
        nr = self._near
        if nr is None or float(np.sqrt(((xm - nr[2]) ** 2).sum(1)).max()) > TOUCH_PAD_A:
            inL = np.zeros(T.n, bool)
            inL[s.L] = True
            cand = ~inL
            lacking = np.zeros(T.n, bool)
            if T.n_h:                                   # parents in L of riding H the zone's energy does not have
                have = np.bincount(np.asarray(s.L)[np.asarray(s.T.h_parent, np.int64)], minlength=T.n) if s.T.n_h else 0
                lacking = inL & (np.bincount(np.asarray(T.h_parent, np.int64), minlength=T.n) > have)
                cand |= lacking
            if lacking[s.moving].any():                 # (a moving atom's own H not in the energy)
                self._near = None
                return True
            cand[s.moving] = False
            idx = np.flatnonzero(cand)
            reach = float(R[s.moving].max() + (R[idx].max() if len(idx) else 0.0)) - mg
            if len(idx):
                near = cKDTree(self.x_full[idx]).query_ball_point(xm, reach + TOUCH_PAD_A)
                idx = idx[np.unique(np.concatenate([np.asarray(q, np.int64) for q in near]))] if len(near) else idx[:0]
            nr = self._near = (cKDTree(self.x_full[idx]) if len(idx) else None, idx, xm.copy(), reach)
        if nr[0] is None:
            return False
        hits = nr[0].query_ball_point(xm, nr[3])
        Rm = R[s.moving]
        for i, js in enumerate(hits):
            if js:
                j = nr[1][np.asarray(js, np.int64)]
                d = np.sqrt(((self.x_full[j] - xm[i]) ** 2).sum(1))
                if (d < Rm[i] + R[j] - mg).any():
                    return True
        return False

    def _energy_now(self, v, lv, w, spring) -> float:
        """The zone's energy at v (the present energy, its list checked): a step's result after its shell was widened."""
        s = self.s
        E, mv_ = s.E, s.mov_t
        with torch.no_grad():
            vd = v.detach()
            x = self.base.index_put((mv_,), vd)
            E.ensure_contacts(x)
            e = E.geom(x)
            if w > 0:
                e = e - w * (E.zs[mv_] * lv.rho(vd)).sum()
            if spring is not None:
                k, tgt, kk = spring
                e = e + kk * ((vd[k] - tgt) ** 2).sum()
            return float(e)

    # -------------------------------------------------------------- the thread
    def _run(self):
        from .modelstats import _NOWAIT
        _NOWAIT.on = True                         # (its numbers never wait for a whole-model list being made: NotReady)
        try:
            if gpu_device(self.dev):
                from . import gpu
                gpu.set_device(self.dev)          # (this thread's kernels on the route's GPU, not GPU 0)
            self._loop()
        except Exception as e:                    # noqa: BLE001 - said on the page
            with self.cv:
                self.error, self.phase = f"{type(e).__name__}: {e}", "failed"
                self.cv.notify_all()

    def _publish(self, v, e=None, dt=0.0):
        xm = _np(v.detach()).astype(np.float64)
        with self.cv:
            self.xyz = xm
            self.ver += 1
            if e is not None:
                self.energy = e
            self.rounds += 1
            self.active += dt

    def _loop(self):
        s, lv = self.s, self.level
        E, mv_ = s.E, s.mov_t
        base = self.base
        v = base[mv_].clone().requires_grad_(True)
        zs = E.zs[mv_]
        ref, opt, key = None, None, -1
        last, calm, fails, why = None, 0, 0, None
        while True:
            with self.cv:
                idle0 = time.monotonic()
                while not self.stop and self.phase == "settled" and self.spring is None and self.key == key:
                    self.cv.wait(0.5)
                    if time.monotonic() - idle0 > LIVE_IDLE_SLOT_S:
                        self._give_slot()              # (settled and left alone: a queued job may have the GPU)
                if self.stop:
                    return
                spring, w, k_now = self.spring, self.weight, self.key
                inject, self.inject = self.inject, None
                if self.phase == "settled":
                    self.phase = "running"
                else:
                    self.phase = "pulling" if spring is not None else self.phase
            t0 = time.perf_counter()
            if inject is not None:                        # a tool inside the running zone (rotamer, flip, backrub): its atoms
                with torch.no_grad():                     # where it put them, and the minimisation goes on from there
                    v[torch.as_tensor(inject[0], device=v.device)] = torch.as_tensor(inject[1], device=v.device, dtype=v.dtype)
                ref, opt, last, calm = None, None, None, 0
            if self._reshell(v):                          # moved far: a wider fixed shell, the zone's energy made again
                s = self.s
                E, mv_, base = s.E, s.mov_t, self.base
                zs = E.zs[mv_]
                ref, opt, last, calm = None, None, None, 0
            vd = v.detach()
            if ref is None or float((vd - ref).norm(dim=1).max()) > LIVE_REFRESH_A:
                with torch.no_grad():           # (the list is checked at every evaluation - terms(): ensure_contacts -,
                    E.ensure_contacts(base.index_put((mv_,), vd))   # so only the moved atoms' pairs; a full rebuild
                ref, opt = vd.clone(), None                         # here cost 0.2 - 0.4 s on a 46k-atom model's CPU)
            if opt is None or k_now != key:
                opt = torch.optim.LBFGS([v], lr=1.0, max_iter=LIVE_ITERS, history_size=20, line_search_fn="strong_wolfe",
                                        tolerance_grad=1e-4, tolerance_change=1e-8)
                if k_now != key:
                    last, calm = None, 0
                key = k_now

            seen = []                                     # (coordinates, energy, gradient finite) of this round's evaluations

            def closure():
                opt.zero_grad()
                self.evals += 1
                x = base.index_put((mv_,), v)
                e = E.geom(x)
                if w > 0:
                    e = e - w * (zs * lv.rho(v)).sum()
                if spring is not None:
                    k, tgt, kk = spring
                    e = e + kk * ((v[k] - tgt) ** 2).sum()
                e.backward()
                if REUSE_LAST:                        # (tensors: no host sync for the ones not taken)
                    seen.append((v.detach().clone(), e.detach(), torch.isfinite(v.grad).all()))
                return e
            try:
                opt.step(closure)
                e = _evaluated(seen, v)               # the energy where the step ended: L-BFGS evaluated it already
                if e is None:
                    e = float(closure().detach())
                    e = (e, bool(torch.isfinite(v.grad).all()))
                e, g_ok = e
                ok = math.isfinite(e) and bool(torch.isfinite(v.detach()).all()) and g_ok
            except (RuntimeError, ValueError) as err:     # a line search into a degenerate place (NaN, eigh of a flat plane)
                ok, why = False, err
            if not ok:                                    # back to the last published coordinates, a fresh L-BFGS
                fails += 1
                why = why or "a non-finite energy"
                if fails > LIVE_RETRIES:
                    raise RuntimeError(f"the minimisation failed {fails} times in a row: {why}")
                with torch.no_grad():
                    v.copy_(torch.as_tensor(self.xyz, device=v.device, dtype=v.dtype))
                    # a little off the place where it failed (seeded, the same on every GPU model)
                    v.add_(0.02 * fails * gpu.randn(v.shape, fails, v.device, v.dtype))
                ref, opt = None, None
                continue
            fails, why = 0, None
            if self._reshell(v):                          # the step went past the shell's reach: the wider zone's energy
                s = self.s                                # at these coordinates, then published (never a step's result
                E, mv_, base = s.E, s.mov_t, self.base    # on a shell that does not cover it)
                zs = E.zs[mv_]
                ref, opt, last, calm = None, None, None, 0
                e = self._energy_now(v, lv, w, spring)
            self._publish(v, e, time.perf_counter() - t0)
            if spring is not None:
                last, calm = None, 0
                continue
            calm = calm + 1 if last is not None and last - e < LIVE_SETTLED * (abs(e) + 1.0) else 0
            last = e
            if calm < LIVE_CALM:
                with self.cv:
                    if self.phase == "pulling":
                        self.phase = "running"
                continue
            if self.rot_todo:                     # settled the first time: each side chain at its best library rotamer
                self.rot_todo = False
                with self.cv:
                    self.phase = "rotamers"
                t1 = time.perf_counter()
                x_full = base.index_put((mv_,), v.detach())
                E.refresh(x_full)
                x2, r2 = mr.rotamer_search(E, x_full, lv, w_map=w)
                self.rotamers = r2
                if r2["moved"]:
                    with torch.no_grad():
                        v.copy_(x2[mv_])
                    ref = None
                if self._reshell(v):                      # (a long side chain turned past the shell's reach)
                    s = self.s
                    E, mv_, base = s.E, s.mov_t, self.base
                    zs = E.zs[mv_]
                    ref, opt = None, None
                self._publish(v, None, time.perf_counter() - t1)
                with self.cv:
                    self.phase = "running"
                last, calm = None, 0
                continue
            self._settle(base, v, e)

    def _settle(self, base, v, e):
        eng, z, s = self.eng, self.z, self.s
        with self.cv:
            self.phase = "settled"
            ver = self.ver
        xa = _np(base.index_put((s.mov_t,), v.detach())).astype(np.float64)
        from . import modelstats as ms               # one evaluation: the zone before / after and the whole model's effect
        x = eng.x.copy()
        x[s.L] = xa
        b_open = eng.build_open
        try:
            E = ms.effect(eng, dict(kind="build" if b_open is not None else "live", what=self.what, residues=z["residues"],
                                    moving=s.moving, x=x, b=None, build=b_open))
            if self.before_numbers is None:
                self.before_numbers = E["zone"]["before"]
            after = E["zone"]["after"]
        except ms.NotReady:                       # (the first whole-model numbers still being made: none yet)
            E, after = None, {}
            self.before_numbers = self.before_numbers or {}
        except Exception as err:                  # noqa: BLE001 - the numbers never fail the refinement itself
            E, after = None, {}
            self.before_numbers = self.before_numbers or {}
            eng.log(f"[zone] the zone's numbers failed: {type(err).__name__}: {err}")
        with self.cv:
            self.numbers, self.nver = dict(before=self.before_numbers, after=after, effect=E, energy=round(e, 2)), ver

    # -------------------------------------------------------------- the page's side
    def frame(self, since: int = 0, nsince: int = 0, fmt: str = "") -> dict:
        """The run's state; its coordinates (map voxels) when they changed since version `since`: "xyz" a list, or with
        fmt "f32" "xyz_f32" = base64 of float32 x y z (the page's poll: a 46k-atom model's frame was 1.2 MB of JSON
        numbers, 60 ms of encoding and decoding between the worker and the dashboard - the page's update rate's limit)."""
        with self.cv:
            out = dict(ver=self.ver, phase=self.phase, energy=None if self.energy is None else round(self.energy, 2),
                       rounds=self.rounds, evals=self.evals, pulling=self.spring is not None,
                       rounds_per_s=round(self.rounds / max(self.active, 1e-6), 1), evals_per_s=round(self.evals / max(self.active, 1e-6), 1),
                       seconds=round(time.perf_counter() - self.t0, 1), device="GPU" if gpu_device(self.dev) else "CPU")
            xyz = self.xyz if self.ver != int(since or 0) else None
            if self.numbers is not None and self.nver != int(nsince or 0):
                out.update(numbers=self.numbers, nver=self.nver)
            if self.error:
                out["error"] = self.error
            if self.rotamers is not None:
                out["rotamers"] = self.rotamers
        if xyz is not None:
            if fmt == "f32":
                import base64
                v = ((np.asarray(xyz) - self.eng.origin) / self.eng.apix).astype("<f4")
                out["xyz_f32"] = base64.b64encode(v.tobytes()).decode("ascii")
            else:
                out["xyz"] = self.eng._vox(xyz)
        return out

    def _target(self, target_vox) -> torch.Tensor:
        return torch.as_tensor(np.asarray(target_vox, np.float64) * self.eng.apix + self.eng.origin, device=self.dev, dtype=torch.float32)

    def grab(self, atom: int, target_vox=None, strength: float = 1.0):
        k = np.flatnonzero(self.s.moving == int(atom))
        if not len(k):
            raise ValueError("that atom is not in the running zone: accept or reject it, then pull there")
        k = int(k[0])
        with self.cv:
            tgt = self._target(target_vox) if target_vox is not None else torch.as_tensor(self.xyz[k], device=self.dev, dtype=torch.float32)
            self.spring = (k, tgt, TUG_K * float(strength))
            self.key += 1
            self.cv.notify_all()

    def pull(self, target_vox):
        with self.cv:
            if self.spring is None:
                return
            k, _t, kk = self.spring
            self.spring = (k, self._target(target_vox), kk)
            self.key += 1
            self.cv.notify_all()

    def release(self):
        with self.cv:
            self.spring = None
            self.key += 1
            self.cv.notify_all()

    def set_atoms(self, atoms, xyz_a, label: str = "") -> bool:
        """A tool's coordinates (A) for these atoms, applied inside the running refinement (`_loop` takes them at its next
        round); False when an atom is not one of its moving atoms (the tool is then outside the zone)."""
        pos = {int(g): k for k, g in enumerate(np.asarray(self.s.moving).tolist())}
        atoms = [int(a) for a in atoms]
        if not atoms or any(a not in pos for a in atoms):
            return False
        with self.cv:
            self.inject = ([pos[a] for a in atoms], np.asarray(xyz_a, np.float64).reshape(-1, 3))
            if label:
                self.tools.append(label)
            self.key += 1
            self.cv.notify_all()
        return True

    def current(self) -> np.ndarray:
        """The moving atoms' coordinates as last published (A)."""
        with self.cv:
            return self.xyz.copy()

    def set_weight(self, w: float):
        with self.cv:
            self.weight = float(w)
            self.key += 1
            self.cv.notify_all()

    def finish(self, timeout: float | None = 60) -> np.ndarray:
        """The thread stopped; the moving atoms' last coordinates. A GPU route's tensors dropped and its slot released
        (when the thread is still in a step after the wait: once it ends)."""
        with self.cv:
            self.stop = True
            self.cv.notify_all()
        self.thread.join(timeout=timeout)
        if self.route is not None:
            if self.thread.is_alive():
                threading.Thread(target=lambda: (self.thread.join(), self._release()), daemon=True).start()
            else:
                self._release()
        with self.cv:
            return self.xyz.copy()

    def _give_slot(self):
        """A GPU route's ledger slot given back while the refinement waits settled (its small tensors stay: a pull goes on
        on that GPU): a refinement left open for minutes never holds a GPU a queued job waits for."""
        rt = self.route
        if rt is not None and rt.hold is not None and rt.hold is not ROUTE_BASE:
            from . import gpulock
            hold, rt.hold = rt.hold, None
            try:
                gpulock.release_process_holds(hold)
            except Exception:                          # noqa: BLE001 - the slot's flock ends with the process anyway
                pass

    def _release(self):
        """The route's device given back: the zone's energy (its tensors) and the map level there dropped first, so the
        GPU's cache can go. What accept / reject read later (s.L, s.mov_l, s.moving, before, xyz) is on the host."""
        rt, self.route = self.route, None
        if rt is None:
            return
        if gpu_device(self.dev):
            self.s.E = self.s.mov_h = self.s.mov_t = None
            self.base = self.level = None
        rt.release()


# ------------------------------------------------------------------------------------------------- the engine
WHOLE_GPU_MIN = int(os.environ.get("CELERIS_ZONE_WHOLE_GPU_MIN") or 20000)   # a CPU engine's whole-model numbers (Q of
# every atom, the model map) of this many atoms or more made on a free GPU (whole_gpu): 149k atoms on 4 CPU threads 9.7 s
# (Q) + 4.6 s (model map) of a cold editor's first numbers; 0: never


@contextlib.contextmanager
def whole_gpu(eng, n_atoms: int, what: str):
    """A GPU for one whole-model calculation of a CPU engine (WHOLE_GPU_MIN atoms or more): yields the device (the GPU
    ledger's slot taken without waiting, given back after, the cache emptied) or None - then the CPU as before."""
    if not WHOLE_GPU_MIN or int(n_atoms) < WHOLE_GPU_MIN or gpu_device(getattr(eng, "dev", None)):
        yield None
        return
    kind, _why = route_choice(max(int(n_atoms), GPU_MIN_ATOMS), getattr(eng, "dev", None))
    dev = hold = None
    if kind == "gpu":
        try:
            dev, hold, _why = _gpu_slot(f"model editing ({what}, {int(n_atoms):,} atoms)")
        except Exception:                      # noqa: BLE001 - the CPU always works
            dev = hold = None
    try:
        yield dev
    finally:
        if dev is not None:
            try:
                from . import gpu
                with gpu.use(dev):
                    gpu.empty_cache()
            except Exception:                  # noqa: BLE001
                pass
        if hold is not None:
            from . import gpulock
            gpulock.release_process_holds(hold)


def q_scores(eng, m):
    """modelval.q_scores of atoms m in the engine's map. modelval.q_scores reads a cube (its size from the first axis):
    a map of another shape is cut to a cube around the atoms (r_max 2 A + 4 A each way, zeros outside the map), which
    samples the same voxels. Many atoms (a CPU engine's whole model): on a free GPU (whole_gpu), the same numbers."""
    if len(m) >= WHOLE_GPU_MIN and WHOLE_GPU_MIN:
        with whole_gpu(eng, len(m), "Q-scores of the whole model") as dev:
            if dev is not None:
                try:
                    from types import SimpleNamespace
                    q = _q_scores(SimpleNamespace(vol=eng.vol.to(dev), apix=eng.apix, origin=eng.origin, size_xyz=eng.size_xyz), m)
                    return q.cpu().numpy() if torch.is_tensor(q) else np.asarray(q)
                except Exception as e:         # noqa: BLE001 - out of memory on a shared card: the CPU
                    eng.log(f"[zone] Q-scores on {dev} failed ({type(e).__name__}): on the CPU")
    return _q_scores(eng, m)


def _q_scores(eng, m):
    from . import modelval as mv
    v = eng.vol
    if len(set(v.shape)) == 1:
        return mv.q_scores(v, m, eng.apix, eng.origin)
    x = np.asarray(m.xyz, np.float64)
    if not len(x):
        return np.zeros(0, np.float32)
    lo = np.floor((x.min(0) - 6.0 - eng.origin) / eng.apix).astype(int)
    n = int(np.ceil((x.max(0) - x.min(0)).max() / eng.apix)) + 2 * int(np.ceil(6.0 / eng.apix)) + 2
    cube = torch.zeros((n, n, n), dtype=v.dtype, device=v.device)
    a, b = np.maximum(lo, 0), np.minimum(lo + n, eng.size_xyz)
    if (b > a).all():
        cube[a[2] - lo[2]:b[2] - lo[2], a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]] = v[a[2]:b[2], a[1]:b[1], a[0]:b[0]]
    return mv.q_scores(cube, m, eng.apix, eng.origin + lo * eng.apix)


def _level_out(crop: tuple, apix: float) -> tuple:
    """Voxels per axis of the level made from a crop, before MapLevel's own limit (its 0.65 A grid when the map is
    coarser than 0.7 A)."""
    n = [crop[k + 3] - crop[k] for k in range(3)]
    return tuple(n) if apix <= 0.7 else tuple(int(math.ceil(q * apix / 0.65 / 2) * 2) for q in n)


def _level_bytes(crop: tuple, apix: float, two: bool = False, first_only: bool = False) -> float:
    """Bytes building a level from a crop takes (float32): the crop and its transform, and - unless first_only: what is
    allocated before MapLevel sizes its own grid from the free memory - the resampled grid with its work copies; two
    levels (another map as the target) keep the first while the second is built."""
    n = [crop[k + 3] - crop[k] for k in range(3)]
    first = 12.0 * n[0] * n[1] * n[2]
    out = [min(mr.LEVEL_MAX_BOX, q) for q in _level_out(crop, apix)]
    grid = 4.0 * out[0] * out[1] * out[2]
    if first_only:
        return first + (grid if two else 0.0)
    return first + 6.0 * grid + (grid if two else 0.0)


def _no_memory(e: BaseException) -> bool:
    """An error that says a level did not fit: the GPU allocator's, the host's, cuFFT / the CPU allocator failing."""
    if isinstance(e, MemoryError) or gpu.is_oom(e):                   # (gpu.is_oom: every backend's wording)
        return True
    m = str(e).lower()
    return isinstance(e, RuntimeError) and ("not enough memory" in m or "allocate memory" in m)   # (the CPU allocator)


def _bounds(P: np.ndarray) -> tuple:
    """(lowest, highest) corner of points (n, 3), a column at a time (0.2 ms for 152k atoms; min(0) / max(0): 5 ms)."""
    return (np.array([P[:, k].min() for k in range(3)]), np.array([P[:, k].max() for k in range(3)]))


class ZoneEngine:
    """A model and its map, ready for zone refinements: the topology, the map level at the resolution, the coordinates
    (accepted edits applied) and the history of edits (undo / redo)."""

    def __init__(self, model, vol, apix: float, origin_a, resolution: float, map_weight: float, device=None, log=print,
                 cdl: bool = False, b_max: float | None = None, topology_cache: str | None = None, ccd=None,
                 sigma_scale: float = 1.0):
        from . import modelval as mv
        from . import restraints as rs
        t0 = time.perf_counter()
        self.dev = torch.device(device) if device is not None else torch.device("cpu")
        self.log = log
        self.ccd = ccd                            # name -> CCD restraint entry for ligands the library lacks (open_engine:
        #                                           ligandcif.ccd_monomer of the job's project): every topology this engine
        #                                           builds uses it (_ccd_scope), so an edit never changes a ligand's terms
        self.sigma_scale = float(sigma_scale or 1.0)   # the library's sigmas at this factor in every topology this engine
        #                                                builds (_sigma_scope; open_engine: the job's restraint_sigma_scale),
        #                                                never in the process: other engines and jobs keep theirs
        # alternate conformers: the highest-occupancy one per residue is edited, the others kept aside and written back
        # moved with their residue's backbone (modelval.park_alternates / unpark) - never discarded (plan 3.3)
        m_in = mv.read_model(model) if isinstance(model, str) else model
        main, self.parked = mv.park_alternates(m_in)
        if self.parked is not None:
            model = main
            log(f"[zone] {len(self.parked['model'])} atoms of other alternate conformers kept aside (written back with "
                "the edited model)")
        elif not isinstance(model, str):
            model = m_in
        with self._ccd_scope(), self._sigma_scope():
            if isinstance(model, str) and topology_cache:
                self.T = _topology_cached(model, topology_cache, log, read=m_in)
            else:
                if isinstance(model, str):
                    model = mv.read_model(model)
                self.T = rs.build(model, log=log)
        T = self.T
        T.model.ss = list(T.ss)              # the disulfides from here on: this list (Form / Break disulfide), nothing detected
        self.model = T.model                                     # heavy atoms, the file's order
        self.x = np.asarray(T.x0, np.float64).copy()             # accepted coordinates (A)
        self.b = np.asarray(self.model.b, np.float64).copy()
        self._occ_alt_from(self.model)                           # occupancies, alternate labels (split A / B edits them)
        self.apix, self.origin, self.res = float(apix), np.asarray(origin_a, np.float64), float(resolution)
        self.weight = float(map_weight)
        self.cdl = bool(cdl)                    # zones restrained with the CDL's backbone targets (the job refined with them)
        self.b_max = float(mr.B_MAX if b_max is None else b_max)
        self._cdl_tt = None                     # (topology, its Tensors with the CDL set up)
        self.vol = torch.as_tensor(np.asarray(vol, np.float32), device=self.dev)
        if self.vol.ndim != 3:
            raise ValueError(f"the map has {self.vol.ndim} dimensions, not 3")
        self.size_xyz = np.asarray(self.vol.shape[::-1], int)      # (any box: x, y, z sizes; boxes cut from it clip to these)
        xt = torch.as_tensor(T.x0, device=self.dev)
        self.level = mr.MapLevel(vol, apix, origin_a, resolution, xt, self.dev)
        z = np.asarray([mr.Z.get(e, 6) for e in T.el], np.float32)
        self.zmean = float(z.mean())
        N = T.n + T.n_h
        self.excl_ij = (T.excl // N, T.excl % N)
        self.res_start = np.r_[0, np.flatnonzero(np.diff(T.atom_res)) + 1]
        self.nres = len(T.res_name)
        self.atom_radius = mv.atom_radius(self.res, float(np.mean(self.b)) if len(self.b) else 30.0)
        self.history, self.future, self.pending = [], [], None
        self.pins: set = set()
        self.tug = None
        self.live = None                                         # a running refinement (Live)
        self.checks = None                                       # the validation list (modeltools.Checks), made when asked
        self.T0, self.model0 = T, T.model                        # the job's model and its topology (the edits' start)
        self.topo = 0                                            # topology version: +1 whenever atoms are added / removed / renamed
        self._revision_id = uuid4().hex
        self._revision_serial = 0
        self.base_model = None                                   # the model before history[0] when older edits were folded in
        self._base_file = None
        self._committed_base = None
        self.build_open = None                                   # a building edit applied but not yet accepted (a splice)
        self.cc = None                                           # modelstats.ModelCC, made when the live numbers are first asked
        # called with (old rows, new rows) of every applied change: the live numbers' model map follows (modelstats)
        self.on_change = self._cc_change
        # where atoms were before the changes since the problems list was last brought up to date (_checked): the residues
        # near an atom's old place are checked again too (an atom moved away, a water / side chain removed)
        self.left = []
        from .modelrestr import Restraints
        self.restr = Restraints()                                # the user's restraints (modelrestr): every zone's energy
        self.ncs = None                                          # NCS copies (modelncs.find), made when first asked
        # the map the edits refine against (modelmaps.py: the page's map menu and B): `level` / `tvol`; `vol` stays the
        # job's map, so the numbers that judge the model (Q, CC_mask, the problems list, B refinement) keep one map
        self.level_job, self.tvol = self.level, self.vol
        self.target = dict(map="job", b=0.0, label="the job's map")
        self.seconds_open = round(time.perf_counter() - t0, 2)
        log(f"[zone] {T.n:,} atoms, {self.nres:,} residues, map level at {self.res:.2f} A on {self.dev}, "
            f"weight {self.weight:.3g} ({self.seconds_open} s)")

    def _cc_change(self, old, new):
        """An applied change to the model map: ModelCC.update, or kept (in order) while the model map is being made from
        a copy of the model (modelstats.build_cc puts them in)."""
        if self.cc is not None:
            self.cc.update(old, new)
        else:
            q = getattr(self, "_cc_backlog", None)
            if q is not None:
                q.append(((np.array(old[0], copy=True),) + tuple(old[1:]), (np.array(new[0], copy=True),) + tuple(new[1:])))

    # -------------------------------------------------------------- the zone
    def residue_atoms(self, r: int) -> np.ndarray:
        return np.flatnonzero(self.T.atom_res == int(r))

    def select(self, residues=(), atom: int | None = None, diameter_a: float = 10.0, x=None) -> dict:
        """The zone: moving residues (an atom within diameter / 2 of a centre; the chosen residues always), the fixed shell."""
        from scipy.spatial import cKDTree
        x = self.x if x is None else x
        T = self.T
        rad = max(0.0, float(diameter_a)) / 2
        res = sorted({int(r) for r in residues if 0 <= int(r) < self.nres})
        if atom is not None:
            centres = x[[int(atom)]]
            res = sorted(set(res) | {int(T.atom_res[int(atom)])})
        elif res:
            centres = np.stack([x[self.residue_atoms(r)].mean(0) for r in res])
        else:
            raise ValueError("choose a residue or an atom")
        tree = cKDTree(x)
        near = np.unique(np.concatenate([np.asarray(tree.query_ball_point(c, rad), np.int64) for c in centres])) if rad > 0 else np.zeros(0, np.int64)
        mres = np.unique(np.concatenate([T.atom_res[near], np.asarray(res, np.int64)])).astype(np.int64)
        z = self.zone_of(mres, x, tree)
        z.update(chosen=res, centre=centres.mean(0), diameter_a=float(diameter_a))
        return z

    def zone_of(self, mres, x=None, tree=None, shell_a: float = SHELL_A) -> dict:
        """The zone of these moving residues (pinned atoms left out): its fixed shell (residues with an atom within
        shell_a of a moving atom) and every atom (L)."""
        from scipy.spatial import cKDTree
        x = self.x if x is None else x
        T = self.T
        tree = tree or cKDTree(x)
        mres = np.unique(np.asarray(mres, np.int64))
        mov = np.flatnonzero(np.isin(T.atom_res, mres))
        if self.pins:
            mov = mov[~np.isin(mov, np.fromiter(self.pins, np.int64))]
        if not len(mov):
            raise ValueError("every atom of the zone is pinned")
        shell_at = np.unique(np.concatenate(tree.query_ball_point(x[mov], shell_a)).astype(np.int64))
        sres = np.setdiff1d(np.unique(T.atom_res[shell_at]), mres)
        fixed = np.flatnonzero(np.isin(T.atom_res, sres))
        pinned = np.setdiff1d(np.flatnonzero(np.isin(T.atom_res, mres)), mov)
        need = _riding_refs(T, mov)                 # the atoms a moving atom's riding H is built from (a zone chosen
        extra = np.setdiff1d(np.unique(T.atom_res[need]), np.concatenate([mres, sres])) if len(need) else need
        if len(extra):                              # after a long move can be far from it): their residues fixed too
            sres = np.union1d(sres, extra)
            fixed = np.flatnonzero(np.isin(T.atom_res, sres))
        L = np.unique(np.concatenate([mov, fixed, pinned]))
        return dict(moving=mov, L=L, residues=mres, shell=sres, chosen=[], centre=x[mov].mean(0), diameter_a=0.0)

    def sub(self, z: dict, dev=None) -> Sub:
        """The zone's restraints on dev (default the engine's device; a Route's for a big zone)."""
        dev = self.dev if dev is None else dev
        s = Sub(self.T, z["L"], z["moving"], dev, self.excl_ij, self.zmean, geometry=self.geometry())
        s.E.map_weight = self.weight
        s.E.w.update(getattr(self, "weights", None) or {})   # (the job's term weights: open_engine)
        if not self.restr.empty():                       # the user's restraints (distances, reference, secondary structure)
            s.E.extra = self.restr.for_sub(self, s.L, s.moving, dev)
        return s

    def geometry(self):
        """The whole topology's bond and angle targets at the present coordinates when the job used the CDL (for Sub),
        else None (geostd's, the topology's own)."""
        if not self.cdl:
            return None
        from . import restraints as rs
        if self._cdl_tt is None or self._cdl_tt[0] is not self.T:
            tt = rs.Tensors(self.T, torch.device("cpu"))
            self._cdl_tt = (self.T, tt if rs.cdl_setup(tt, self.T) else None)
        tt = self._cdl_tt[1]
        if tt is None:
            return None
        rs.cdl_update(tt, torch.as_tensor(self.x, dtype=torch.float32))
        return rs.present_geometry(tt)

    def cover(self, pts=None, edge_a: float = LEVEL_EDGE_A) -> bool:
        """The map level kept over the model: the level is a box cut around the model it was made for (14 A of padding),
        and past a cut side it reads one constant value with no gradient - atoms placed there (symmetry copies, a
        fragment, a ligand, a long extension) would refine on geometry alone. When the model's atoms (or pts, (n, 3) A:
        a tool's start, the points a build tool reads) come within edge_a of a cut side, the level (and the job's, when
        another map is the target) is built again over the model and pts with the first level's bg / sd, so the map
        weight keeps its meaning. The check is two bounding boxes; True when a level was built. A refinement already
        running keeps the level it started with. The new box also holds what the level covered before (points read
        in turn at two far places do not build it again each time) unless that union is past the level's largest
        box (mr.LEVEL_MAX_BOX voxels an axis) or half the free memory: then the present model's own box. A level
        that does not fit (asked before allocating; or the build runs out of memory) never fails the edit: the level
        before stays, the log says so, and the same voxel box and target map are tried again only after
        LEVEL_RETRY_S. Any other error of the build is raised."""
        lv, job = getattr(self, "level", None), getattr(self, "level_job", None)
        if lv is None or job is None or not hasattr(lv, "short_of"):
            return False
        P = self.x if pts is None else np.asarray(pts, np.float64).reshape(-1, 3)
        if not len(P):
            return False
        lo, hi = _bounds(P)
        if not (np.isfinite(lo).all() and np.isfinite(hi).all()):
            return False
        if not (lv.short_of(lo, hi, edge_a) or (job is not lv and job.short_of(lo, hi, edge_a))):
            return False
        t0 = time.perf_counter()
        if pts is not None and len(self.x):
            lo, hi = np.minimum(lo, _bounds(self.x)[0]), np.maximum(hi, _bounds(self.x)[1])
        own = (lo, hi)                                                # the present model's box (and the points asked)
        for old in {id(lv): lv, id(job): job}.values():               # what was covered before stays covered
            mid = 0.5 * (old.lo_a + old.hi_a)     # (its box less the padding; a side at the map's edge: the edge)
            lo = np.minimum(lo, np.where(old.cut_lo, np.minimum(old.lo_a + old.pad_a, mid), old.lo_a))
            hi = np.maximum(hi, np.where(old.cut_hi, np.maximum(old.hi_a - old.pad_a, mid), old.hi_a))
        two = lv is not job
        free = self._level_room()
        top = self.origin + (self.size_xyz - 1) * self.apix          # (atoms or points outside the map: its edge)
        lo, hi = np.clip(lo, self.origin, top), np.clip(hi, self.origin, top)
        crop = self._level_crop(lo, hi)
        if max(_level_out(crop, self.apix)) > mr.LEVEL_MAX_BOX or _level_bytes(crop, self.apix, two) > 0.5 * free:
            # the union is past the level's largest box or half the free memory: the present model's own box (a model
            # moved across a large map)
            lo, hi = np.clip(own[0], self.origin, top), np.clip(own[1], self.origin, top)
            crop = self._level_crop(lo, hi)
        if min(crop[k + 3] - crop[k] for k in range(3)) < 2:          # (no box of the map to cut: the level stays)
            return False
        key = (crop, str(self.target.get("map")), float(self.target.get("b") or 0.0))
        failed = self.__dict__.setdefault("_cover_failed", {})
        now = time.monotonic()
        for k in [k for k, t in failed.items() if now - t >= LEVEL_RETRY_S]:
            del failed[k]
        if key in failed:
            return False
        try:
            # (a GPU's level sizes its resampled grid from the free memory itself; the host's does not)
            need = _level_bytes(crop, self.apix, two, first_only=gpu.is_gpu(self.dev))
            if need > free:                       # (asked before anything is allocated)
                raise MemoryError(f"{need / 2 ** 30:.1f} GB needed, {free / 2 ** 30:.1f} GB free")
            ref = torch.as_tensor(np.stack([lo, hi]), device=self.dev, dtype=torch.float32)
            new = mr.MapLevel(self.vol, self.apix, self.origin, self.res, ref, self.dev, stats=(job.bg, job.sd))
            tgt = mr.MapLevel(self.tvol, self.apix, self.origin, self.res, ref, self.dev, stats=(lv.bg, lv.sd)) if two \
                else new
        except Exception as e:                    # noqa: BLE001 - only no memory is kept from the edit (below)
            if not _no_memory(e):
                raise
            while len(failed) >= LEVEL_FAILED_KEPT:
                del failed[min(failed, key=failed.get)]
            failed[key] = time.monotonic()        # (when it failed: a build can take longer than the wait)
            self.log(f"[zone] the map level could not be built again around the model ({type(e).__name__}: {e}): the "
                     "level before stays, and atoms past its box refine on the restraints alone")
            return False
        self.level, self.level_job = tgt, new
        size = np.round(new.hi_a - new.lo_a).astype(int)
        self.log(f"[zone] the map level was built again around the model: atoms or points read came within {edge_a:g} A "
                 f"of its edge; it now covers {size[0]} x {size[1]} x {size[2]} A ({time.perf_counter() - t0:.2f} s)")
        return True

    def _level_crop(self, lo, hi) -> tuple:
        """The voxel box (x0, y0, z0, x1, y1, z1) of the map a level over lo .. hi (A) is cut to (MapLevel's rule)."""
        f32 = lambda q: torch.as_tensor(np.asarray(q, np.float32))    # noqa: E731 - (float32, as MapLevel works)
        v0, v1 = mr.level_crop(f32(lo), f32(hi), f32(self.origin), self.apix, [int(n) for n in self.size_xyz])
        return tuple(int(q) for q in v0) + tuple(int(q) for q in v1)

    def _level_room(self) -> float:
        """Bytes a new level may take now: the engine's GPU (engine.gpu_free) or the host (engine._host_available)."""
        from . import engine
        try:
            return float(engine.gpu_free(self.dev)) if gpu.is_gpu(self.dev) else float(engine._host_available())
        except Exception:                         # noqa: BLE001 - unknown: the build itself says when it does not fit
            return float("inf")

    def route(self, n_moving: int, what: str = "") -> "Route":
        """Where work on a zone of n_moving moving atoms runs (`Route`): the engine's own device for small zones (the
        CPU: launch-bound on a GPU), a GPU for zones of GPU_MIN_ATOMS or more when one is free now (the GPU ledger's
        slot without waiting, GPU_MIN_FREE free), else the CPU with the reason. release() when the work ends."""
        self.cover()
        return make_route(self, n_moving, what)

    # -------------------------------------------------------------- minimisation
    def minimise(self, s: Sub, xL: torch.Tensor, weight: float, iters: int, spring=None, level=None) -> torch.Tensor:
        """L-BFGS over the moving atoms (the shell fixed): geometry + weight x the map at the moving atoms (+ a spring:
        (local moving index, target (3,), k)). level: the map level (default the job's resolution; weight 0: none)."""
        x, self.evals = minimise_sub(s, xL, level or self.level, weight, iters, spring)
        return x

    # -------------------------------------------------------------- numbers of a zone
    def stats(self, z: dict, s: Sub, xL: np.ndarray, bL: np.ndarray | None = None) -> dict:
        """The zone's numbers with its atoms (L) at xL (and B bL): modelstats.zone_numbers - Q, CC_mask near the moving
        atoms, Ramachandran / rotamer outliers, clashes (MolProbity's rule), the restraints' rmsd touching the moving atoms and the
        worst across the zone's edge; per residue. The same rules as the whole model's live numbers."""
        from . import modelstats as ms
        x = self.x.copy()
        x[s.L] = np.asarray(xL, np.float64)
        b = None
        if bL is not None:
            b = self.b.copy()
            b[s.L] = np.asarray(bL, np.float64)
        try:
            return ms.zone_numbers(self, z["residues"], x, s.moving, b)
        except ms.NotReady as e:                # (the first whole-model numbers still being made)
            return dict(residues=[int(r) for r in z["residues"]], pending=True, error=str(e))
        except Exception as e:                  # noqa: BLE001 - a proposal stands without its numbers
            self.log(f"[zone] the zone's numbers failed: {type(e).__name__}: {e}")
            return dict(residues=[int(r) for r in z["residues"]], error=f"{type(e).__name__}: {e}")

    # -------------------------------------------------------------- B per residue
    def refine_b(self, z: dict, s: Sub, xL: np.ndarray, iters: int = 25) -> np.ndarray:
        """One B per moving residue (B_MIN .. B_MAX), the shell's fixed, by correlation with the map (both at the
        resolution) within 2.5 A of the moving atoms, on a box around the zone. Returns B of the zone's atoms (L)."""
        from . import modelval as mv
        ap, n0, dev = self.apix, self.size_xyz, self.dev
        L = s.L
        xm = xL[s.mov_l]
        lo = np.floor((xm.min(0) - 8.0 - self.origin) / ap).astype(int)
        hi = np.ceil((xm.max(0) + 8.0 - self.origin) / ap).astype(int)
        shp = tuple(int(v) for v in (hi - lo)[::-1])
        o = self.origin + lo * ap
        V = torch.zeros(shp, device=dev)
        a, b = np.maximum(lo, 0), np.minimum(hi, n0)
        V[a[2] - lo[2]:b[2] - lo[2], a[1] - lo[1]:b[1] - lo[1], a[0] - lo[0]:b[0] - lo[0]] = self.vol[a[2]:b[2], a[1]:b[1], a[0]:b[0]]
        V, band = mr.adp_observed(V, ap, self.res)
        xd = torch.as_tensor(xL, device=dev, dtype=torch.float32)
        ot = torch.as_tensor(o, device=dev, dtype=torch.float32)
        with torch.no_grad():
            p = (xd[torch.as_tensor(s.mov_l, device=dev)] - ot) / ap
            ij = torch.round(p).long()
            size = torch.tensor([shp[2], shp[1], shp[0]], device=dev)
            ok = ((ij >= 0) & (ij < size)).all(1)
            M = torch.zeros(shp, device=dev)
            M[ij[ok, 2], ij[ok, 1], ij[ok, 0]] = 1
            r = int(math.ceil(2.5 / ap))
            M = torch.nn.functional.max_pool3d(M[None, None], 2 * r + 1, 1, r)[0, 0] > 0
            Vm = V[M] - V[M].mean()
        el = np.asarray(self.T.el[L])
        aa, bb = mv._coeffs(el)
        # float32 whatever the model's arrays hold: after an edit that changes the atom set they are float64, and the
        # splat's sums are float32 (index_add_ refused the mix: a zone's B could not be refined after a mutation)
        a_t = torch.as_tensor(aa * np.asarray(self._occ_now(), np.float64)[L, None], device=dev, dtype=torch.float32)
        b_t = torch.as_tensor(bb, device=dev, dtype=torch.float32)
        b0 = torch.as_tensor(self.b[L], device=dev, dtype=torch.float32)
        ar = self.T.atom_res[L]
        mres = np.asarray(z["residues"])
        is_m = np.isin(ar, mres) & np.isin(np.arange(len(L)), s.mov_l)
        gi = np.searchsorted(mres, ar[is_m])
        gi_t = torch.as_tensor(gi, device=dev)
        is_t = torch.as_tensor(np.flatnonzero(is_m), device=dev)
        start = torch.as_tensor([np.clip(np.mean(self.b[self.T.atom_res == r]), mr.B_MIN + 0.1, self.b_max - 0.1)
                                 for r in mres], device=dev, dtype=torch.float32)
        center = torch.log((start - mr.B_MIN) / (self.b_max - start))
        u = torch.zeros(len(mres), device=dev, requires_grad=True)

        def B_of():
            return mr.B_MIN + (self.b_max - mr.B_MIN) * torch.sigmoid(center + u)

        def cc():
            B = b0.index_put((is_t,), B_of()[gi_t])
            y = mr._splat(xd, B, a_t, b_t, shp, ap, ot)
            y = torch.fft.irfftn(torch.fft.rfftn(y) * band, s=shp)[M]
            y = y - y.mean()
            return (y * Vm).sum() / (y.norm() * Vm.norm() + 1e-9)
        opt = torch.optim.LBFGS([u], lr=1.0, max_iter=iters, history_size=10, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            e = -cc() * 1000 + 0.05 * (u ** 2).sum()
            e.backward()
            return e
        opt.step(closure)
        with torch.no_grad():
            return _np(b0.index_put((is_t,), B_of()[gi_t])).astype(np.float64)

    # -------------------------------------------------------------- zone refine
    def refine(self, residues=(), atom: int | None = None, diameter_a: float = 10.0, weight: float | None = None,
               rotamers: bool = False, adp: bool = False, iters: int = ITERS, z: dict | None = None,
               x_start: np.ndarray | None = None, what: str = "refine") -> dict:
        """A proposal (not applied until accept): the zone refined from the accepted coordinates (or x_start: the tug's)."""
        if self.live is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        t0 = time.perf_counter()
        z = z or self.select(residues, atom, diameter_a)
        self.cover()
        if x_start is not None:
            self.cover(x_start)
        s = self.sub(z)
        L = s.L
        w = self.weight if weight is None else float(weight)
        x_before = self.x[L].copy()
        x0 = (self.x if x_start is None else x_start)[L]
        xL = torch.as_tensor(x0, device=self.dev, dtype=torch.float32)
        t1 = time.perf_counter()
        rot = None
        if not rotamers or not s.E.tt.chi:
            xL = self.minimise(s, xL, w, iters)
        elif ROTAMER_ORDER == "best":
            # two routes, the lower energy kept: rotamers searched first suit a backbone that is about right (a wrong
            # rotamer), searched after a first minimisation a moved backbone (a shifted loop drags side chains into
            # wrong density first)
            xa, ra = self._rot_route(s, xL, w, iters, first=True)
            xb, rb = self._rot_route(s, xL, w, iters, first=False)
            ea, eb = self.energy(s, xa, w), self.energy(s, xb, w)
            xL, rot = (xa, ra) if ea <= eb else (xb, rb)
            rot = dict(rot, route="rotamers first" if ea <= eb else "minimised first")
        else:
            xL, rot = self._rot_route(s, xL, w, iters, first=ROTAMER_ORDER == "both")
        if gpu.is_gpu(self.dev):
            gpu.synchronize(self.dev)
        t2 = time.perf_counter()
        x_after = _np(xL).astype(np.float64)
        b_after = self.refine_b(z, s, x_after) if adp else None
        t3 = time.perf_counter()
        out = self.propose(z, s, x_before, x_after, what, b_after=b_after)
        t4 = time.perf_counter()
        out.update(energy=round(self.energy(s, xL, w), 2), weight=w, rotamers=rot,
                   seconds=dict(setup=round(t1 - t0, 3), minimise=round(t2 - t1, 3), b=round(t3 - t2, 3),
                                numbers=round(t4 - t3, 3), total=round(t4 - t0, 3)))
        return out

    def propose(self, z: dict, s: Sub, x_before: np.ndarray, x_after: np.ndarray, what: str, b_after=None,
                numbers: tuple | None = None, map_tag: dict | None = None) -> dict:
        """The zone's new coordinates (of its atoms L) as the pending proposal; its numbers before / after; map_tag: the
        map it was refined against (default: the present target)."""
        L, mv_ = s.L, s.mov_l
        before, after = numbers or (self.stats(z, s, x_before), self.stats(z, s, x_after, b_after))
        d = np.linalg.norm(x_after[mv_] - x_before[mv_], axis=1)
        self.pending = dict(atoms=L[mv_], before=x_before[mv_], after=x_after[mv_], what=what, zone=z,
                            b_before=self.b[L[mv_]].copy() if b_after is not None else None,
                            b_after=b_after[mv_] if b_after is not None else None, map=map_tag or self.map_tag())
        return dict(atoms=L[mv_].tolist(), xyz=self._vox(x_after[mv_]), moved_rms_a=round(float(np.sqrt((d ** 2).mean())), 3),
                    moved_max_a=round(float(d.max()), 3) if len(d) else 0.0, residues=[int(r) for r in z["residues"]],
                    shell=[int(r) for r in z["shell"]], moving_atoms=int(len(mv_)), fixed_atoms=int(len(L) - len(mv_)),
                    diameter_a=z["diameter_a"], what=what, before=before, after=after)

    def _rot_route(self, s: Sub, xL, w: float, iters: int, first: bool):
        """(rotamer search, if first) -> minimise -> rotamer search -> minimise when a side chain moved. The searches
        score with the zone's own map weight w (the page's slider; s.E.map_weight is the job's); w 0 (regularize): no
        rotamer search - without the map term it would choose side chains by geometry alone."""
        if w <= 0:
            return self.minimise(s, xL, w, iters), dict(moved=0, tried=0)
        rot = None
        if first:
            xL, rot = mr.rotamer_search(s.E, xL, self.level, w_map=w)
        xL = self.minimise(s, xL, w, iters)
        s.E.refresh(xL)
        xL, r2 = mr.rotamer_search(s.E, xL, self.level, w_map=w)
        rot = dict(moved=r2["moved"] + (rot or {}).get("moved", 0), tried=r2["tried"])
        if r2["moved"]:
            xL = self.minimise(s, xL, w, iters)
        return xL, rot

    def energy(self, s: Sub, xL: torch.Tensor, w: float) -> float:
        """The zone's energy (restraints - w x map at the moving atoms), the neighbour list refreshed."""
        with torch.no_grad():
            s.E.refresh(xL)
            e = s.E.geom(xL)
            if w > 0:
                e = e - w * (s.E.zs[s.mov_t] * self.level.rho(xL[s.mov_t])).sum()
            return float(e)

    def _from_vox(self, v) -> np.ndarray:
        """The page's voxel coordinates -> A."""
        return np.asarray(v, np.float64).reshape(-1, 3).squeeze(0) * self.apix + self.origin if np.asarray(v).size == 3 else \
            np.asarray(v, np.float64).reshape(-1, 3) * self.apix + self.origin

    def _vox(self, x: np.ndarray) -> list:
        """A's -> the map file's voxel coordinates (the page's trace), rounded."""
        return np.round((np.asarray(x) - self.origin) / self.apix, 3).reshape(-1).tolist()

    # -------------------------------------------------------------- accept, reject, undo, redo
    # The history: a list of entries, each applied on the topology of its time (undo goes back through them in order):
    #   coords   {atoms, before, after, b_before, b_after, what}       coordinates (and B) of some atoms
    #   splice   {kind, a0, old, new, what}                              atoms a0 .. a0 + len(old) replaced by new (Models):
    #                                                                    atoms added, removed or renamed; topology rebuilt
    #   group    {kind, parts, what}                                     several applied in order (a mutation and its refinement)
    #   restore  {kind, before, after, what}                             the whole model from a file (a version restored)
    def accept(self, *, check=None) -> dict | None:
        if self.live is not None:
            return self.live_accept(check=check)
        p, b = self.pending, self.build_open
        if p is None and b is None:
            raise ValueError("nothing to accept: refine a zone first")
        half = self._half_turned(b, p)
        if half and p is not None and p.get("zone") is not None:
            # held between the isomers by the map (it shows the old one): the zone again from the turned start on the
            # restraints alone, which carry the forced omega; kept when that gets it there
            try:
                z = p["zone"]
                s_ = self.sub(z)
                xs = self.x                       # (from the turned start, not from the half-way place: that is a
                xL = self.minimise(s_, torch.as_tensor(xs[s_.L], device=self.dev, dtype=torch.float32), 0.0, 2 * ITERS)   # minimum)
                q = dict(p, after=_np(xL).astype(np.float64)[s_.mov_l], atoms=s_.L[s_.mov_l])
                if self._half_turned(b, q) is None:
                    p, half = q, None
                    self.pending = p
                    self.log("[zone] cis / trans: finished on the restraints alone (the map held the peptide half-way)")
            except Exception as e:                # noqa: BLE001 - the edit is then refused below
                self.log(f"[zone] cis / trans: could not be finished ({type(e).__name__}: {e})")
        if half:                                  # a cis / trans edit that did not get there is not kept as if it had
            self.reject()
            raise ValueError(f"the peptide after {half[0]} did not turn: it settled at omega {half[1]:.0f} deg, neither cis "
                             "nor trans (its neighbours hold it) - the edit was taken back. Refine a wider zone around "
                             "it first, or rebuild the loop, then turn it again")
        if check is not None:
            # Check the proposed coordinates before the splice can clear Redo or fold an older entry.
            x = self.x
            if p is not None:
                self.x = x.copy()
                self.x[p["atoms"]] = p["after"]
            try:
                keep = check(self)
            finally:
                self.x = x
            if not keep:
                self.reject()
                return None
        self.pending, self.build_open = None, None
        out = dict(changed=[])
        if p is not None:
            self._apply(p, "after")
            p = {k: v for k, v in p.items() if k != "zone"}
            out["changed"] = p["atoms"].tolist()
        if b is not None and b.get("kind") == "ss":     # a disulfide edit and its refinement: one undo, the atoms unchanged
            p = dict(kind="group", parts=[b] + ([p] if p is not None else []), what=b.get("what", ""),
                     map=(p or {}).get("map") or b.get("map"))
            out["changed"] = np.flatnonzero(np.isin(self.T.atom_res, self.ss_residues([b["pair"]]))).tolist() + out["changed"]
            out.update(self.trace_out())
        elif b is not None:
            p = dict(kind="group", parts=[b] + ([p] if p is not None else []), what=b.get("what", ""),
                     map=(p or {}).get("map") or b.get("map"))
            out["changed"] = self._near_points(np.concatenate([b["new"].xyz.reshape(-1, 3), b["old"].xyz.reshape(-1, 3)])).tolist() + out["changed"]
            if self._topology_follows(b, p):                     # the restraints from the refined coordinates (redo does the same)
                self.set_model(self.edited_model(np.float64))
            out.update(self.trace_out())
        self.history.append(p)
        self._fold()
        self.future.clear()
        return dict(self.where(), **out)

    OMEGA_HALF = (45.0, 135.0)                   # |omega| in this range: neither isomer

    def _half_turned(self, b, p):
        """(residue key, omega) of a cis / trans edit's peptide (build_open with its forced omega) that the refinement
        p left between the isomers, else None."""
        if not b or not b.get("omega") or not len(self.T.omega):
            return None
        from .modeltools import residue_keys
        from .modelbuild import dihedral
        x = self.x.copy()
        if p is not None:
            x[np.asarray(p["atoms"], np.int64)] = p["after"]
        rk = residue_keys(self.T.model)
        for q in np.asarray(self.T.omega).reshape(-1, 4):
            key = str(rk[self.T.atom_res[q[1]]])
            if key in b["omega"]:
                w = abs(float(dihedral(x[q[0]], x[q[1]], x[q[2]], x[q[3]])))
                if self.OMEGA_HALF[0] < w < self.OMEGA_HALF[1]:
                    return key, w
        return None

    def _topology_follows(self, b: dict, p) -> bool:
        """Whether the restraints rebuilt from an accepted building edit's refined coordinates can differ from those made
        at its splice: when a residue it added or the refinement moved is not a library amino acid - a molecule restrained
        to its own geometry, a nucleotide (its pucker), a sugar (its links by distance). For amino acids alone the rebuild
        (2 s for 100k atoms, 4 s for 200k) changed nothing: skipped."""
        from . import restraints as rs
        mons = rs.library()["monomers"]
        names = set(np.asarray(b["new"].resname).astype(str).tolist()) if b.get("new") is not None else set()
        if p is not None and len(p.get("atoms", [])):
            names |= {str(self.T.res_name[r]) for r in np.unique(self.T.atom_res[np.asarray(p["atoms"], np.int64)])}
        kinds = {rs._kind(n, mons.get(n)) for n in names}
        return bool(kinds - {"protein", "water", "ion"})

    def reject(self) -> dict:
        if self.live is not None:
            return self.live_reject()
        p, self.pending = self.pending, None
        out = self.where()
        if p is not None:
            out.update(atoms=p["atoms"].tolist(), xyz=self._vox(p["before"]))
        if self.build_open is not None:
            out.update(self._unbuild())
        return out

    def _unbuild(self) -> dict:
        """The building edit applied but not accepted, taken back."""
        b, self.build_open = self.build_open, None
        info = self._do(b, "before")
        if b.get("kind") == "ss":
            return dict(self.where(), **self.trace_out(), changed=info["changed"])
        return dict(self.where(), **self.trace_out(), changed=info["changed"])

    def _apply(self, p: dict, side: str):
        atoms = p["atoms"]
        bk = "b_" + side
        occ = self._occ_now()[atoms]                # (the occupancies now: a split residue's are not the topology's)
        old = (self.x[atoms].copy(), self.model.element[atoms], self.b[atoms].copy(), occ)
        self._left(old[0])
        self.x[atoms] = p[side]
        self.cover(p[side])                         # (atoms moved past the map level's box: the level built again)
        if p.get(bk) is not None:
            self.b[atoms] = p[bk]
        if self.on_change is not None:
            self.on_change(old, (self.x[atoms].copy(), self.model.element[atoms], self.b[atoms].copy(), occ))

    def _occ_now(self) -> np.ndarray:
        """The atoms' occupancies as the edits left them (split / swapped / merged conformers change them; the
        topology's model keeps those it was built with)."""
        occ = getattr(self, "occ", None)
        return occ if occ is not None and len(occ) == len(self.x) else np.asarray(self.model.occ, np.float64)

    def _left(self, xyz):
        """Atoms leave these places (A): noted for the problems list's next update (while there is a list, or one is
        being made: modelrecheck)."""
        if (self.checks is not None or getattr(self, "rechecks", None) is not None) and len(xyz):
            self.left.append(np.asarray(xyz, np.float64).reshape(-1, 3).copy())

    def take_left(self) -> np.ndarray:
        """The places atoms left since the last call (A, (k, 3)), forgotten."""
        P, self.left = self.left, []
        return np.concatenate(P) if P else np.zeros((0, 3))

    def _near_points(self, P, r: float = 0.5) -> np.ndarray:
        """Atoms of the present model within r of any of these points (where an edit added, removed or moved atoms)."""
        from scipy.spatial import cKDTree
        P = np.asarray(P, np.float64).reshape(-1, 3)
        if not len(P) or not self.T.n:
            return np.zeros(0, np.int64)
        hit = cKDTree(self.x).query_ball_point(P, r)
        return np.unique(np.concatenate([np.asarray(h, np.int64) for h in hit] + [np.zeros(0, np.int64)]))

    def _do(self, p: dict, side: str) -> dict:
        """Apply a history entry forwards (side "after") or back ("before"): {changed: atoms of the present model near what
        changed, topo: whether the atom set changed}."""
        k = p.get("kind", "coords")
        if k == "coords":
            if p.get("target"):                # a change of the map refined against (target_entry): no atom moves
                try:
                    self.to_target(p["target"][side])
                except (OSError, ValueError, KeyError) as e:     # (that map's file gone since): the job's map
                    self.log(f"[zone] {p['target'][side].get('map')} could not be read ({e}): refining against the job's map")
                    self.set_target(None)
            self._apply(p, side)
            return dict(changed=np.asarray(p["atoms"], np.int64), topo=False)
        if k == "splice":
            out_, in_ = (p["old"], p["new"]) if side == "after" else (p["new"], p["old"])
            self.splice(p["a0"], len(out_), in_, omega=p.get("omega") if side == "after" else None)
            if side == "before":
                self.pins.update(p["a0"] + i for i in p.get("dropped_pins", ()))
            return dict(changed=self._near_points(self.splice_points), topo=True)
        if k == "group":
            parts = p["parts"] if side == "after" else p["parts"][::-1]
            pts, topo, retrace = [], False, False
            for q in parts:
                r = self._do(q, side)
                topo |= r["topo"]
                retrace |= bool(r.get("retrace"))
                pts.append(self.x[r["changed"]] if len(r["changed"]) else np.zeros((0, 3)))
            if topo:                           # the restraints from the final coordinates (as after Accept)
                self.set_model(self.edited_model(np.float64))
            return dict(changed=self._near_points(np.concatenate(pts)) if pts else np.zeros(0, np.int64), topo=topo, retrace=retrace)
        if k == "restore":
            from .modelrestr import atom_keys
            pinned = {str(x) for x in atom_keys(self.model)[sorted(self.pins)]} if self.pins else set()
            self.set_model(load_model(p[side]), full=True)
            if pinned:                              # (pins by atom: the restored model may have other atoms)
                self.pins = {i for i, x in enumerate(atom_keys(self.model).astype(str)) if x in pinned}
            q = p[side] + ".parked.json"            # the conformers kept aside then (older versions: none kept)
            if os.path.exists(q):
                with open(q, encoding="utf-8") as fh:
                    self.parked = parked_from_json(json.load(fh))
                self.alt_folded = True
            return dict(changed=np.arange(self.T.n), topo=True)
        if k == "ss":                          # a disulfide formed / broken: the list, the restraints (the atoms stay)
            return dict(changed=self._set_ss(p[side]), topo=False, retrace=True)
        if k == "links":                       # a bond between two atoms made / taken out (link_add / link_remove): the topology
            m = self.edited_model(np.float64)  # built again with it
            m.ss = self.ss_pairs()
            m.links = [list(q) for q in p[side]] or None
            self.set_model(m)
            return dict(changed=np.asarray(p.get("atoms", []), np.int64), topo=True)
        if k == "alt":                         # a residue split into A / B, or its conformers swapped (alt_split / alt_swap)
            a = np.asarray(p["atoms"], np.int64)
            old = (self.x[a].copy(), self.model.element[a], self.b[a].copy(), self._occ_now()[a].copy())
            self._left(old[0])
            self.x[a] = p[side]
            self.cover(p[side])
            self.occ[a] = p["occ_" + side]
            if self.on_change is not None:     # (the live numbers' model map follows the swapped side chain and its occupancy)
                self.on_change(old, (self.x[a].copy(), self.model.element[a], self.b[a].copy(), self.occ[a].copy()))
            self.alt[a] = p["alt_" + side]
            self.parked = _parked_copy(p["parked_" + side])
            return dict(changed=a, topo=False)
        raise ValueError(f"unknown edit {k}")

    def _result(self, p: dict, info: dict, side: str) -> dict:
        out = dict(self.where(), changed=np.asarray(info["changed"]).tolist())
        if info.get("retrace") and not info["topo"]:      # (a disulfide: its bond drawn / taken out, the atoms moved)
            out.update(self.trace_out())
            a = np.asarray(info["changed"], np.int64)
            out.update(atoms=a.tolist(), xyz=self._vox(self.x[a]))
        elif info["topo"]:
            out.update(self.trace_out())
        elif p.get("kind", "coords") == "coords":
            out.update(atoms=p["atoms"].tolist(), xyz=self._vox(p[side]))
        else:
            a = np.asarray(info["changed"], np.int64)
            out.update(atoms=a.tolist(), xyz=self._vox(self.x[a]))
        return out

    # ---------------------------------------------------------------- alternate conformers (plan 3.3)
    def _alt_atoms(self, r: int) -> np.ndarray:
        """Residue r's atoms that alternate conformers carry: the side chain from CB (the backbone is shared)."""
        at = self.T.res_atoms[int(r)]
        return np.asarray(sorted(int(i) for n, i in at.items() if n not in ("N", "CA", "C", "O", "OXT")), np.int64)

    def _res_key(self, r: int) -> tuple:
        a0 = int(self.res_start[int(r)])
        m = self.model
        return (str(m.chain[a0]), str(m.resseq[a0]).strip(), str(m.resname[a0]).strip())

    def _parked_of(self, key: tuple) -> np.ndarray:
        P = (self.parked or {}).get("model")
        if P is None or not len(P):
            return np.zeros(0, np.int64)
        ch, num, rn = (np.asarray(getattr(P, f)).astype(str) for f in ("chain", "resseq", "resname"))
        return np.flatnonzero((ch == key[0]) & (np.char.strip(num) == key[1]) & (np.char.strip(rn) == key[2]))

    def _alt_entry(self, r: int, a: np.ndarray, x_after, occ_after, alt_after, parked_after, what: str) -> dict:
        p = dict(kind="alt", atoms=a, before=self.x[a].copy(), after=np.asarray(x_after, np.float64).reshape(-1, 3),
                 occ_before=self.occ[a].copy(), occ_after=np.asarray(occ_after, np.float64),
                 alt_before=self.alt[a].copy(), alt_after=np.asarray(alt_after).astype("<U4"),
                 parked_before=_parked_copy(self.parked), parked_after=parked_after, what=what, residues=[int(r)],
                 map=self.map_tag())
        self._do(p, "after")
        self.history.append(p)
        self.future = []
        self._fold()
        return p

    def alt_split(self, r: int, occ_b: float = 0.5) -> dict:
        """Residue r split into two conformers: its side chain (from CB) as A (occupancy 1 - occ_b), the one edited, and a
        copy as B (occ_b) kept aside with the other alternates (written back with the model, moved with the backbone);
        alt_swap makes B the edited one. One edit."""
        from dataclasses import replace
        from . import modelval as mv
        if self.live is not None or self.pending is not None or self.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        r = int(r)
        a = self._alt_atoms(r)
        at = self.T.res_atoms[r]
        if not all(n in at for n in ("N", "CA", "C", "CB")):
            raise ValueError(f"{self.T.res_name[r]}: split works on amino-acid side chains (N, CA, C and CB present)")
        if not len(a):
            raise ValueError(f"{self.T.res_name[r]}: no side chain to split (glycine)")
        key = self._res_key(r)
        if len(self._parked_of(key)):
            raise ValueError("the residue has another conformer already (Swap A / B edits it)")
        if np.any(np.char.strip(self.alt[a]) != ""):
            raise ValueError("the residue's atoms carry alternate labels already")
        q = float(occ_b)
        if not 0.05 <= q <= 0.95:
            raise ValueError("the second conformer's occupancy: 0.05 - 0.95")
        m = self.edited_model(np.float64)
        B = mv.subset(m, a)
        B = replace(B, occ=np.round(self.occ[a] * q, 4), altloc=np.full(len(a), "B"))    # (both shares of the residue's own)
        par = _parked_copy(self.parked) or dict(model=mv.subset(m, np.zeros(0, np.int64)), frames={})
        from .modelzone import cat_models as _cat
        par["model"] = _cat([par["model"], B]) if len(par["model"]) else B
        par["frames"][key] = {n: self.x[i].copy() for n, i in self.T.res_atoms[r].items() if n in ("N", "CA", "C", "CB")}
        occ_a = np.round(self.occ[a] * (1.0 - q), 4)
        self._alt_entry(r, a, self.x[a], occ_a, np.full(len(a), "A"), par, f"split into A / B ({1 - q:.2f} / {q:.2f})")
        return dict(self.where(), residue=r, atoms=a.tolist(), xyz=self._vox(self.x[a]), what="split into A / B",
                    alternates=self.alternates(r))

    def alt_swap(self, r: int) -> dict:
        """Residue r's edited conformer and the one kept aside swapped (atoms matched by name): the other is edited now.
        One edit."""
        if self.live is not None or self.pending is not None or self.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        from . import superpose as sp
        r = int(r)
        a = self._alt_atoms(r)
        key = self._res_key(r)
        pk = self._parked_of(key)
        if not len(pk):
            raise ValueError("the residue has one conformer: Split A / B first")
        par = _parked_copy(self.parked)
        P = par["model"]
        labels = sorted(set(np.asarray(P.altloc[pk]).astype(str).tolist()))
        if len(labels) != 1:
            raise ValueError(f"the residue has {len(labels) + 1} conformers: swapping works with two")
        nm_main = {str(self.model.name[i]).strip(): i for i in a}
        nm_p = {str(P.name[i]).strip(): i for i in pk}
        if set(nm_main) != set(nm_p):
            raise ValueError("the two conformers have different atoms")
        # the parked conformer onto the backbone as it is now (as unpark places it), then the swap
        fr = par["frames"].get(key, {})
        now = {n: self.x[i] for n, i in self.T.res_atoms[r].items() if n in ("N", "CA", "C", "CB")}
        names = [n for n in ("N", "CA", "C", "CB") if n in fr and n in now]
        Xp = np.asarray(P.xyz, np.float64)[pk]
        if len(names) >= 3:
            R, t, _ = sp.kabsch(np.array([now[n] for n in names]), np.array([fr[n] for n in names]))
            Xp = Xp @ R.T + t
        order = [nm_p[str(self.model.name[i]).strip()] for i in a]
        pos = {int(j): k for k, j in enumerate(pk)}
        x_new = np.array([Xp[pos[j]] for j in order])
        occ_new = np.asarray(P.occ, np.float64)[order]
        alt_new = np.asarray(P.altloc).astype(str)[order]
        xyz = np.asarray(P.xyz, np.float64).copy()
        occ = np.asarray(P.occ, np.float64).copy()
        alt = np.asarray(P.altloc).astype(str).copy()
        for k, i in enumerate(a):                     # the edited conformer goes aside, in the parked atoms' order
            j = order[k]
            xyz[j], occ[j], alt[j] = self.x[i], self.occ[i], str(self.alt[i]).strip() or "A"
        from dataclasses import replace
        par["model"] = replace(P, xyz=xyz, occ=occ, altloc=alt)
        par["frames"][key] = {n: v.copy() for n, v in now.items()}
        self._alt_entry(r, a, x_new, occ_new, alt_new, par, f"conformer {alt_new[0]} edited (swapped)")
        return dict(self.where(), residue=r, atoms=a.tolist(), xyz=self._vox(self.x[a]), what=f"conformer {alt_new[0]} edited",
                    alternates=self.alternates(r))

    # ---------------------------------------------------------------- bonds between any two atoms (links)
    def links_now(self) -> list:
        """The user's links of the model now: [{i, a, b, kind, target, d, atoms}] (i: its place in the list)."""
        from . import modelval as mv
        m = self.model
        idx = {mv.link_key(m, k): k for k in range(self.T.n)}
        out = []
        for i, lk in enumerate(getattr(m, "links", None) or []):
            a, b = idx.get(str(lk[0])), idx.get(str(lk[1]))
            d = None if a is None or b is None else round(float(np.linalg.norm(self.x[a] - self.x[b])), 3)
            out.append(dict(i=i, a=str(lk[0]), b=str(lk[1]), kind=str(lk[2]), target=None if len(lk) < 4 or lk[3] is None else
                            round(float(lk[3]), 3), d=d, atoms=[a, b]))
        return out

    def link_add(self, a: int, b: int, kind: str = "auto") -> dict:
        """A bond between atoms a and b (an isopeptide, a group on a side chain, a metal site): covale at
        restraints.link_length, or metalc (auto: when one is an ion) held at the distance it is made at. One edit; Refine
        pulls them to it."""
        from . import modelval as mv
        from .restraints import link_length
        if self.live is not None or self.pending is not None or self.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        a, b = int(a), int(b)
        if a == b or not (0 <= a < self.T.n and 0 <= b < self.T.n):
            raise ValueError("two different atoms of the model")
        if (min(a, b), max(a, b)) in set(map(tuple, np.sort(np.asarray(self.T.bonds), 1).tolist())):
            raise ValueError("these atoms are bonded already")
        d = float(np.linalg.norm(self.x[a] - self.x[b]))
        if d > 4.0:
            raise ValueError(f"the atoms are {d:.1f} A apart: bring them within 4 A first (Move, or a restraint)")
        if kind == "auto":
            ion = {str(self.T.res_kind[self.T.atom_res[k]]) for k in (a, b)} & {"ion"}
            kind = "metalc" if ion else "covale"
        if kind not in ("covale", "metalc"):
            raise ValueError("kind: covale or metalc")
        el = np.asarray(self.model.element).astype(str)
        bonds = set(map(tuple, np.sort(np.asarray(self.T.bonds), 1).tolist()))
        d0 = round(d, 3) if kind == "metalc" else round(link_length(el, a, b, self.x, bonds), 3)
        m = self.model
        before = [list(q) for q in (getattr(m, "links", None) or [])]
        after = before + [[mv.link_key(m, a), mv.link_key(m, b), kind, d0]]
        what = f"bond {mv.link_key(m, a)} - {mv.link_key(m, b)} ({kind}, {d0:.2f} A)"
        return self._links_edit(before, after, [a, b], what)

    def link_remove(self, i: int) -> dict:
        m = self.model
        before = [list(q) for q in (getattr(m, "links", None) or [])]
        if not 0 <= int(i) < len(before):
            raise ValueError(f"no link {i}")
        L = self.links_now()[int(i)]
        after = [q for k, q in enumerate(before) if k != int(i)]
        return self._links_edit(before, after, [x for x in L["atoms"] if x is not None], f"bond {L['a']} - {L['b']} taken out")

    def links_follow(self, a0: int, new):
        """After a relabel just accepted (rows a0 .. of `new`, the same atoms renamed): the links' atom keys renamed with
        them, folded into that history entry (one undo)."""
        from . import modelval as mv
        cur = [list(q) for q in (getattr(self.model, "links", None) or [])]
        last = self.history[-1] if self.history else {}
        sp = last if last.get("kind") == "splice" else (last["parts"][0] if last.get("kind") == "group" and last["parts"]
                                                         and last["parts"][0].get("kind") == "splice" else None)
        old_m = sp["old"] if sp is not None else None
        if old_m is None or len(old_m) != len(new):
            return
        ren = {mv.link_key(old_m, k): mv.link_key(new, k) for k in range(len(new))}
        after = [[ren.get(str(q[0]), q[0]), ren.get(str(q[1]), q[1])] + list(q[2:]) for q in cur]
        if after == cur:
            return
        q = dict(kind="links", before=cur, after=after, atoms=[], what="bonds renamed with their residues")
        self._do(q, "after")
        last = self.history.pop()
        if last.get("kind") == "group":                      # (the conformers kept aside followed it already)
            last["parts"].append(q)
            self.history.append(last)
        else:
            self.history.append(dict(kind="group", parts=[last, q], what=last.get("what", ""),
                                     **({"map": last["map"]} if "map" in last else {})))

    def _links_edit(self, before, after, atoms, what) -> dict:
        p = dict(kind="links", before=before, after=after, atoms=list(atoms), what=what)
        info = self._do(p, "after")
        self.history.append(p)
        self.future = []
        self._fold()
        return dict(self.where(), **self.trace_out(), what=what, links=self.links_now(), changed=info["changed"])

    def alt_merge(self, r: int) -> dict:
        """Residue r back to one conformer: the edited one kept (occupancy: the residue's whole, its label cleared), the
        ones kept aside dropped. One edit."""
        if self.live is not None or self.pending is not None or self.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        r = int(r)
        a = self._alt_atoms(r)
        pk = self._parked_of(self._res_key(r))
        if not len(pk):
            raise ValueError("the residue has one conformer")
        from dataclasses import replace
        from . import modelval as mv
        par = _parked_copy(self.parked)
        P = par["model"]
        lab = np.asarray(P.altloc).astype(str)[pk]              # each conformer kept aside gives its share back (two or
        back = sum(float(np.mean(np.asarray(P.occ, np.float64)[pk[lab == q]])) for q in sorted(set(lab.tolist())))   # more)
        occ = np.round(self.occ[a] + back, 4).clip(0, 1)
        keep = np.setdiff1d(np.arange(len(P)), pk)
        par["model"] = mv.subset(P, keep)
        par["frames"].pop(self._res_key(r), None)
        self._alt_entry(r, a, self.x[a], occ, np.full(len(a), ""), par if len(keep) else None, "conformers merged (the edited one kept)")
        return dict(self.where(), residue=r, atoms=a.tolist(), xyz=self._vox(self.x[a]), what="conformers merged",
                    alternates=self.alternates(r))

    def parked_keys_after(self, a0: int, n_old: int, new) -> dict:
        """{old residue key: new key} for the residues of rows a0 .. a0 + n_old that a same-size relabel splice renames."""
        from . import modelgeom as mg
        old = mg.residues(mv_subset(self.edited_model(np.float64), np.arange(a0, a0 + n_old)))
        nw = mg.residues(new)
        if len(old["start"]) != len(nw["start"]):
            return {}
        out = {}
        for k in range(len(old["start"])):
            a = (str(old["chain"][k]), str(old["num"][k]).strip(), str(old["name"][k]).strip())
            b = (str(nw["chain"][k]), str(nw["num"][k]).strip(), str(nw["name"][k]).strip())
            if a != b and len(self._parked_of(a)):
                out[a] = b
        return out

    def parked_relabel(self, remap: dict):
        """The conformers kept aside follow a relabel just accepted: the history's last entry (its splice) becomes a group
        with the parked set's change, so Undo takes both back."""
        from dataclasses import replace
        par = _parked_copy(self.parked)
        P = par["model"]
        ch = np.asarray(P.chain).astype(object)
        num = np.asarray(P.resseq).astype(object)
        rn = np.asarray(P.resname).astype(object)
        for a, b in remap.items():
            for i in self._parked_of(a):
                ch[i], num[i], rn[i] = b
            if a in par["frames"]:
                par["frames"][b] = par["frames"].pop(a)
        par["model"] = replace(P, chain=ch.astype(str), resseq=num.astype(str), resname=rn.astype(str))
        e = np.zeros(0, np.int64)
        q = dict(kind="alt", atoms=e, before=np.zeros((0, 3)), after=np.zeros((0, 3)), occ_before=np.zeros(0),
                 occ_after=np.zeros(0), alt_before=np.zeros(0, "<U4"), alt_after=np.zeros(0, "<U4"),
                 parked_before=_parked_copy(self.parked), parked_after=par, what="conformers kept aside relabelled")
        self.parked = _parked_copy(par)
        last = self.history.pop()
        self.history.append(dict(kind="group", parts=[last, q], what=last.get("what", ""), **({"map": last["map"]} if "map" in last else {})))

    def split_residues(self, rows) -> list:
        """Of the atoms rows (indices of the model now), the residues that have a conformer kept aside."""
        if not getattr(self, "parked", None):
            return []
        rr = np.unique(self.T.atom_res[np.asarray(rows, np.int64)]) if len(rows) else []
        return [int(r) for r in rr if len(self._parked_of(self._res_key(int(r))))]

    def alternates(self, r: int) -> list:
        """Residue r's conformers: [{label, occupancy, edited}] (the edited one first)."""
        a = self._alt_atoms(int(r))
        out = []
        if len(a):
            lab = str(self.alt[a[0]]).strip()
            out.append(dict(label=lab or "-", occupancy=round(float(np.mean(self.occ[a])), 3), edited=True))
        pk = self._parked_of(self._res_key(int(r)))
        P = (self.parked or {}).get("model")
        for lab in sorted(set(np.asarray(P.altloc[pk]).astype(str).tolist())) if len(pk) else []:
            sel = pk[np.asarray(P.altloc[pk]).astype(str) == lab]
            out.append(dict(label=lab, occupancy=round(float(np.mean(np.asarray(P.occ, float)[sel])), 3), edited=False))
        return out

    def alt_ghost(self, r: int) -> dict:
        """Residue r's conformers kept aside, placed on its backbone as it is now (voxels) with their bonds: for drawing."""
        from . import superpose as sp
        key = self._res_key(int(r))
        pk = self._parked_of(key)
        if not len(pk):
            return dict(xyz=[], bonds=[], labels=[])
        P = self.parked["model"]
        X = np.asarray(P.xyz, np.float64)[pk]
        fr = self.parked["frames"].get(key, {})
        now = {n: self.x[i] for n, i in self.T.res_atoms[int(r)].items() if n in ("N", "CA", "C", "CB")}
        names = [n for n in ("N", "CA", "C", "CB") if n in fr and n in now]
        if len(names) >= 3:
            R, t, _ = sp.kabsch(np.array([now[n] for n in names]), np.array([fr[n] for n in names]))
            X = X @ R.T + t
        nm = [str(P.name[i]).strip() for i in pk]
        el = [str(P.element[i]).strip() for i in pk]
        bonds = [[i, j] for i in range(len(X)) for j in range(i + 1, len(X))
                 if np.linalg.norm(X[i] - X[j]) < (1.95 if "S" in (el[i], el[j]) else 1.75)]
        ca = self.T.res_atoms[int(r)].get("CB")                      # the B side chain drawn from its CB, bonded to CA
        return dict(xyz=self._vox(X), bonds=bonds, names=nm, labels=np.asarray(P.altloc[pk]).astype(str).tolist(),
                    ca=None if ca is None else self._vox(self.x[self.T.res_atoms[int(r)]["CA"]]))

    def undo(self) -> dict:
        if self.pending is not None or self.live is not None or self.build_open is not None:
            return self.reject()
        if not self.history:
            raise ValueError("nothing to undo")
        p = self.history.pop()
        info = self._do(p, "before")
        self.future.append(p)
        self.undos = getattr(self, "undos", 0) + 1     # (auto_version's change count)
        self._revision_serial += 1
        return self._result(p, info, "before")

    def redo(self) -> dict:
        if self.live is not None:
            raise ValueError("accept or reject the running refinement first")
        if not self.future:
            raise ValueError("nothing to redo")
        if self.build_open is not None:
            raise ValueError("accept or reject the open edit first")
        self.pending = None
        p = self.future.pop()
        info = self._do(p, "after")
        self.history.append(p)
        self._revision_serial += 1
        return self._result(p, info, "after")

    def _fold(self):
        """History longer than MAX_HISTORY: its oldest entries folded into base_model (what a reopened page starts from)."""
        self._revision_serial += 1
        if len(self.history) <= MAX_HISTORY or getattr(self, "_trial", False):
            return
        m = self.base_model if self.base_model is not None else self.job_model()
        for p in self.history[:-MAX_HISTORY]:
            m = apply_to_model(m, p, "after")
            if p.get("kind") == "alt" or (p.get("kind") == "group" and any(q.get("kind") == "alt" for q in p["parts"])):
                self.alt_folded = True                 # (state.json keeps the conformers aside from now on)
        self.base_model = m
        self._base_file = None
        self.folded = getattr(self, "folded", 0) + len(self.history) - MAX_HISTORY
        del self.history[:-MAX_HISTORY]

    def edit_count(self) -> int:
        """The accepted edits in the model now: the undoable ones and those folded into base_model (an older state.json
        kept no count of them: its base counts as one)."""
        f = int(getattr(self, "folded", 0) or 0)
        return len(self.history) + (f if f else int(self.base_model is not None))

    def where(self) -> dict:
        return dict(edits=len(self.history), folded=self.edit_count() - len(self.history), redo=len(self.future), pending=self.pending is not None or self.build_open is not None,
                    live=self.live is not None, pins=sorted(int(a) for a in self.pins), topo=self.topo, atoms_now=int(self.T.n),
                    map_target=dict(self.target), model_revision=self.model_revision())

    def model_revision(self) -> str:
        """The model the page saw. Undo and a replacement edit can reach the same edit count."""
        return f"{self._revision_id}:{self._revision_serial}"

    def changed_atoms(self) -> np.ndarray:
        if self.topo:
            return np.arange(self.T.n)
        # against the job's model: a disulfide edit builds the topology again at the edited coordinates (_retopo), and
        # its x0 then counted only the atoms moved since
        return np.flatnonzero(np.linalg.norm(self.x - np.asarray(self.T0.x0, np.float64), axis=1) > 1e-4)

    # -------------------------------------------------------------- the atom set: splices, a new topology
    def start_ghost(self, moved_a: float = 1.0) -> dict:
        """The job's model as the edits started from, atom by atom under the present trace (the page's Starting model
        ghost): xyz (voxels, None for an atom the job's model has not - added, or renamed by chain / number / atom), and
        the residues whose atoms moved more than moved_a since (largest move first)."""
        return self.ghost_of(self.job_model(), moved_a)

    def ghost_of(self, start, moved_a: float = 1.0) -> dict:
        """Another model (the job's, a job's refined model of these edits) atom by atom under the present trace: xyz
        (voxels, None for an atom it has not, paired by chain / number / atom name), and the residues whose atoms differ
        by more than moved_a (largest first). On the trace's atoms (edited_model: the conformers kept aside are not
        in it), so xyz pairs 1:1 with the page's atoms and the residue numbers are the editor's."""
        now = self.edited_model()
        el = np.asarray(now.element).astype(str)
        keep = ~np.isin(el, ("H", "D"))
        idx = np.flatnonzero(keep)
        key = lambda m, i: (str(m.chain[i]), str(m.resseq[i]).strip(), str(m.name[i]).strip())
        el0 = np.asarray(start.element).astype(str)
        pos = {key(start, i): i for i in range(len(start)) if el0[i] not in ("H", "D")}
        xyz, moved = [], {}
        from . import modelgeom as mg
        rr = mg.residues(mv_subset(now, keep))
        for k, i in enumerate(idx):
            j = pos.get(key(now, i))
            if j is None:
                xyz.append(None)
                continue
            p = (np.asarray(start.xyz[j], np.float64) - np.asarray(self.origin)) / self.apix
            xyz.append([round(float(v), 3) for v in p])
            d = float(np.linalg.norm(np.asarray(now.xyz[i], np.float64) - np.asarray(start.xyz[j], np.float64)))
            r = int(rr["atom_res"][k])
            if d > moved_a and d > moved.get(r, 0.0):
                moved[r] = d
        top = sorted(moved.items(), key=lambda x: -x[1])
        return dict(xyz=xyz, moved=[dict(residue=r, key=str(rr["key"][r]), d=round(d, 2)) for r, d in top], moved_a=moved_a)

    def _sigma_scope(self):
        """restraints.using_sigma_scale(self.sigma_scale) around a topology this engine builds (or updates): the factor
        applies inside, and the process's own after."""
        from . import restraints as rs
        return rs.using_sigma_scale(getattr(self, "sigma_scale", 1.0))

    def job_model(self):
        """The job's model (heavy atoms) with float64 coordinates and B, as the edits started from."""
        from dataclasses import replace
        return replace(self.model0, xyz=np.asarray(self.T0.x0, np.float64).copy(), b=np.asarray(self.model0.b, np.float64).copy())

    def _ccd_scope(self):
        """restraints.using_ccd(self.ccd) for a topology this engine builds (a no-op without a lookup)."""
        from . import restraints as rs
        return rs.using_ccd(getattr(self, "ccd", None))   # (None too: an engine never inherits another's lookup)

    def set_model(self, m, full: bool = False, omega: dict | None = None):
        with self._ccd_scope():
            return self._set_model(m, full, omega)

    def _set_model(self, m, full: bool = False, omega: dict | None = None):
        """A new atom set (heavy atoms, xyz float64): the restraints built again (restraints.build: ~0.2 s for 9k atoms, 0.7 s
        for 37k), coordinates and B taken from it, the problems list moved to the new residue numbering. full: the live
        numbers made again from scratch (a version restored), else the caller has updated them."""
        from . import restraints as rs
        from .modeltools import residue_keys
        old_keys = residue_keys(self.model) if self.checks is not None else None
        keep = set()                              # the model's peptide links stay (an edit's start may stretch one past 4 A)
        if getattr(self, "T", None) is not None and len(self.T.omega):
            rk0 = residue_keys(self.T.model)
            keep = {str(rk0[self.T.atom_res[q[1]]]) for q in self.T.omega}
        mode = "list" if m.ss is not None else "auto"
        with self._sigma_scope():
            if getattr(self, "T", None) is not None:  # (only the residues the edit changed built again: restraints_update)
                from . import restraints_update as ru
                T0, B = self.T, getattr(self, "_T_rebased", None)
                if B is not None and B[0] is T0:      # (the job's model's at the engine's coordinates: rebase_topology)
                    T0 = B[1]
                T = ru.update(T0, m, keep_links=keep, disulfides=mode, log=self.log)
                self._T_rebased = None
            else:
                T = rs.build(m, keep_links=keep, disulfides=mode)
        if m.ss is None:                          # (an older saved version: the distance rule, then its list)
            T.model.ss = list(T.ss)
        if T.n != len(m):
            raise ValueError("hydrogens in an edited model")
        if omega and len(T.omega):                # a cis / trans edit: the peptide's target forced (its start is half-way)
            rk = residue_keys(T.model)
            for k, q in enumerate(T.omega):
                key = str(rk[T.atom_res[q[1]]])
                if key in omega and bool(T.omega_cis[k]) != bool(omega[key]):
                    T.omega_cis[k] = bool(omega[key])
                    T.forced = True               # (not build's any more: the next topology is built whole)
        self.T = T
        self.model = T.model
        self.x = np.asarray(m.xyz, np.float64).copy()
        self.b = np.asarray(m.b, np.float64).copy()
        self._occ_alt_from(m)
        N = T.n + T.n_h
        self.excl_ij = (T.excl // N, T.excl % N)
        self.res_start = np.r_[0, np.flatnonzero(np.diff(T.atom_res)) + 1] if T.n else np.zeros(0, np.int64)
        self.nres = len(T.res_name)
        self.topo += 1
        self._rotamers = None
        self._tt_stats = None
        self.cover()                              # (atoms added past the map level's box: the level built again)
        if full:
            self.cc = None
            self.cc_gen = getattr(self, "cc_gen", 0) + 1   # (a model map being made from the model before: made again)
            self.left = []
            R = getattr(self, "rechecks", None)
            if R is not None and (self.checks is not None or R.building):
                self.rebuilt = R.rebuild()        # (made again on the re-check thread: the edit answers at once)
            elif self.checks is not None:
                from . import modeltools as mt
                self.checks = mt.Checks(self)
        elif self.checks is not None:
            R = getattr(self, "rechecks", None)
            with (R.mx if R is not None else contextlib.nullcontext()):    # (not while a re-check puts its result in)
                self.checks.remap(old_keys)

    def rebase_topology(self, rw=None):
        with self._ccd_scope():
            return self._rebase_topology(rw)

    def _rebase_topology(self, rw=None):
        """The opened model's restraints built again at the engine's own coordinates (the file's, as float32: every atom
        "moved" by up to 2e-5 A, so the first edit that adds or removes atoms built the whole model - 2.5 s for a
        ribosome) and kept beside it: set_model's update starts from it, and gives what build of the edited model gives.
        Made off the editing lock from a copy taken under its read lock (the warm-up); unused once the topology changed."""
        from . import restraints as rs
        from .modeltools import residue_keys
        with (rw.read() if rw is not None else contextlib.nullcontext()):
            T = self.T
            if self.topo or getattr(T, "forced", False) or getattr(T, "build_args", None) is None:
                return
            m = self.edited_model(np.float64)
            m.ss = self.ss_pairs()
            rk = residue_keys(T.model)
            keep = {str(rk[T.atom_res[q[1]]]) for q in T.omega}
        if np.array_equal(np.asarray(T.model.xyz, np.float64), m.xyz):
            return
        with self._sigma_scope():
            self._T_rebased = (T, rs.build(m, keep_links=keep, disulfides="list"))

    def _retopo(self, m):
        with self._ccd_scope():
            return self._retopo_in(m)

    def _retopo_in(self, m):
        """The restraints built again for the same atoms (a disulfide formed or broken): the atom set, its numbering, the
        coordinates and the topology version stay."""
        from . import restraints as rs
        from .modeltools import residue_keys
        keep = set()
        if len(self.T.omega):
            rk0 = residue_keys(self.T.model)
            keep = {str(rk0[self.T.atom_res[q[1]]]) for q in self.T.omega}
        omega = {}                                # (a cis / trans edit's forced targets stay as they are)
        if len(self.T.omega):
            rk0 = residue_keys(self.T.model)
            omega = {str(rk0[self.T.atom_res[q[1]]]): bool(c) for q, c in zip(self.T.omega, self.T.omega_cis)}
        with self._sigma_scope():
            T = rs.build(m, keep_links=keep, disulfides="list")
        if T.n != self.T.n:
            raise ValueError("the atoms changed under a disulfide edit")
        if len(T.omega):
            rk = residue_keys(T.model)
            for k, q in enumerate(T.omega):
                key = str(rk[T.atom_res[q[1]]])
                if key in omega and bool(T.omega_cis[k]) != bool(omega[key]):
                    T.omega_cis[k] = omega[key]
                    T.forced = True               # (not build's: restraints_update builds the next one whole)
        self.T = T
        self.model = T.model
        N = T.n + T.n_h
        self.excl_ij = (T.excl // N, T.excl % N)
        self._rotamers = None
        self._tt_stats = None
        if self.checks is not None:
            self.checks.bind()

    def ss_pairs(self) -> list:
        """The disulfides bonded now (residue-key pairs)."""
        return list(self.T.ss)

    def ss_residues(self, pairs) -> list:
        """Residue indices of the cysteines these pairs name (those the model has)."""
        from .modeltools import residue_keys
        idx = {str(k): r for r, k in enumerate(residue_keys(self.model))}
        return sorted({idx[k] for p in pairs for k in p if k in idx})

    def _set_ss(self, pairs) -> np.ndarray:
        """The model's disulfide list set (the restraints follow); the atoms of the cysteines changed."""
        from . import disulfide as ds
        old = set(self.T.ss)
        m = self.edited_model(np.float64)
        m.ss = ds.pairs_of(pairs)
        self._retopo(m)
        diff = old ^ set(self.T.ss)
        return np.flatnonzero(np.isin(self.T.atom_res, self.ss_residues(diff) or self.ss_residues(m.ss)))

    def splice(self, a0: int, n_old: int, new, omega: dict | None = None) -> object:
        """Atoms a0 .. a0 + n_old replaced by the Model `new` (its rows, float64 xyz): the topology built again; pins after
        the change move with their atoms, those inside it stay on the same atom (chain, number, residue, name) where the new
        rows have it, else are dropped. Returns the replaced rows."""
        from . import modelval as mv
        m = self.edited_model(np.float64)
        n = len(m)
        a0, n_old = int(a0), int(n_old)
        if not 0 <= a0 <= n or a0 + n_old > n:
            raise ValueError("an edit outside the model")
        old = mv.subset(m, np.arange(a0, a0 + n_old))
        m2 = cat_models([mv.subset(m, np.arange(0, a0)), new, mv.subset(m, np.arange(a0 + n_old, n))])
        if getattr(new, "ss", None) and set(map(tuple, new.ss)) != set(map(tuple, m.ss or [])):
            from dataclasses import replace as _rp    # (a renumbering edit's disulfide records: cat_models keeps the first part's)
            m2 = _rp(m2, ss=[tuple(p) for p in new.ss])
        oo, nn = _row_diff(old, new)              # rows the same on both sides (a deletion's kept rows between) left alone
        gone, came = mv.subset(old, oo), mv.subset(new, nn)
        self._left(gone.xyz)
        self.splice_points = np.concatenate([gone.xyz.reshape(-1, 3), np.asarray(came.xyz, np.float64).reshape(-1, 3)])
        if self.on_change is not None:
            self.on_change(_rows(gone), _rows(came))
        d = len(new) - n_old
        inside = [p for p in self.pins if a0 <= p < a0 + n_old]
        keep = {}
        relabel = self._relabel_maps(old, new)
        if relabel is not None:                   # the same atoms under new chain IDs / numbers: what is kept by key follows
            oc = np.char.strip(np.asarray(old.chain).astype(str))
            self._relabel_rows = {c: int((oc == c).sum()) for c in relabel[2]}
            keep = {p: p for p in inside}         # (pins by position; restraints, keep-as-is marks, NCS groups by key)
            self._follow_relabel(*relabel)
        elif inside:                              # (a block of many residues - side chains built over a chain - keeps its pins)
            key = lambda mm, i: f"{mm.chain[i]}:{mm.resseq[i]}:{mm.resname[i]}:{mm.name[i]}"   # noqa: E731
            pos = {key(new, i): i for i in range(len(new))}
            for p in inside:
                k = pos.get(key(old, p - a0))
                if k is not None:
                    keep[p] = a0 + k
        self.pins = {keep.get(p, p if p < a0 else p + d) for p in self.pins if p < a0 or p >= a0 + n_old or p in keep}
        self.set_model(m2, omega=omega)
        return old

    @staticmethod
    def _relabel_maps(old, new):
        """(atom keys old -> new, residue keys old -> new, chains old -> new) when `new` is `old` relabelled - the same
        atoms in the same order under other chain IDs / residue numbers (modelbuild.relabel; its undo) - else None."""
        if len(old) != len(new) or not len(old):
            return None
        f = lambda m, k: np.char.strip(np.asarray(getattr(m, k)).astype(str))   # noqa: E731
        if not (np.array_equal(f(old, "name"), f(new, "name")) and np.array_equal(f(old, "resname"), f(new, "resname"))):
            return None
        co, cn, no, nn = f(old, "chain"), f(new, "chain"), f(old, "resseq"), f(new, "resseq")
        diff = (co != cn) | (no != nn)
        if not diff.any():
            return None
        if np.abs(np.asarray(old.xyz, np.float64) - np.asarray(new.xyz, np.float64)).max() > 1e-6:
            return None
        from .modelrestr import atom_keys
        ko, kn = atom_keys(old).astype(str), atom_keys(new).astype(str)
        atoms = {a: b for a, b in zip(ko[diff], kn[diff])}
        res = {f"{a}:{b}": f"{c}:{e}" for a, b, c, e in zip(co[diff], no[diff], cn[diff], nn[diff])}
        chains = {}
        for a in np.unique(co[co != cn]):         # a chain all of whose rows here went to one other chain
            to = np.unique(cn[co == a])
            if len(to) == 1 and (cn[co == a] != a).all():
                chains[str(a)] = str(to[0])
        return atoms, res, chains

    def _follow_relabel(self, atoms: dict, res: dict, chains: dict):
        """A relabel's renames applied to what the session keeps by key: the user's distance restraints and the
        secondary-structure pairs (modelrestr), keep-as-is marks (fixall), the user's NCS groups (a chain renamed
        whole). Undo and redo run through here too (the splice the other way)."""
        R = self.restr
        for u in R.user:
            u["a"], u["b"] = atoms.get(str(u["a"]), u["a"]), atoms.get(str(u["b"]), u["b"])
        R.ss["pairs"] = [[atoms.get(str(q), q) if isinstance(q, str) else q for q in pr] for pr in R.ss.get("pairs") or []]
        R.temp = [[atoms.get(str(q), q) if isinstance(q, str) else q for q in pr] for pr in R.temp]
        R._idx = None
        K = getattr(self, "keep_as_is", None)
        if K:
            self.keep_as_is = {res.get(str(k), k): v for k, v in K.items()}
        if chains:
            m = self.model
            from . import modelncs as mn
            g = mn.user_groups(self)
            # only a chain that moves whole: none of its rows stay outside the relabelled rows
            n_old = {c: int((np.char.strip(np.asarray(m.chain).astype(str)) == c).sum()) for c in chains}   # (m: before the splice)
            ren = {c: t for c, t in chains.items() if n_old.get(c, 0) == self._relabel_rows.get(c, -1)}
            if g and ren and any(c in ren for x in g for c in x):
                new_g = [[ren.get(c, c) for c in x] for x in g]
                self.ncs_user = new_g
                d = getattr(self, "edit_path", None)
                if d and os.path.isdir(d):
                    pth = os.path.join(d, mn.USER_FILE)
                    tmp = pth + f".tmp{os.getpid()}"
                    with open(tmp, "w", encoding="utf-8") as fh:
                        json.dump(dict(groups=new_g), fh)
                    pathmap.replace(tmp, pth)
                self.ncs = None

    def apply_build(self, a0: int, n_old: int, new, what: str, accept: bool = False, omega: dict | None = None) -> dict:
        """A building tool's change applied now: open (taken back by Reject, kept by Accept with the refinement that follows)
        or accepted at once (a deletion)."""
        if self.live is not None or self.pending is not None or self.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        # Extending a C terminus removes OXT. Keep its pin with the removed atom so Undo can restore it.
        pinned_oxt = [a for a in self.pins if a0 <= a < a0 + n_old and str(self.model.name[a]) == "OXT"]
        dropped = []
        if pinned_oxt:
            new_oxt = {(c, n, r) for c, n, r, name in zip(new.chain, new.resseq, new.resname, new.name) if name == "OXT"}
            dropped = [a - a0 for a in sorted(pinned_oxt)
                       if (self.model.chain[a], self.model.resseq[a], self.model.resname[a]) not in new_oxt]
        old = self.splice(a0, n_old, new, omega=omega)
        p = dict(kind="splice", a0=int(a0), old=old, new=new, what=what, map=self.map_tag())
        if dropped:
            p["dropped_pins"] = dropped
        if omega:
            p["omega"] = dict(omega)
        changed = self._near_points(self.splice_points)
        if accept:
            self.history.append(p)
            self._fold()
            self.future.clear()
        else:
            self.build_open = p
        return dict(changed=changed)

    def trace(self) -> dict:
        """The page's model trace (modelval.trace_dict) of the present model, per-residue Q from the problems list: the
        edited atoms only (their indices are the page's), the conformers kept aside drawn by alt_ghost."""
        from . import modelval as mv
        model = self.edited_model()
        model.ss = self.ss_pairs()
        t = mv.trace_dict(model, self.apix, self.origin, getattr(self, "trace_map", ""))
        from . import modelgeom as mg
        # clashes per residue: the problems list's (MolProbity's rule, kept up to date residue by residue); before it
        # exists the quick heavy-atom contacts - never the whole model's hydrogens at every edit
        g = mg.geometry(model, clash="none" if self.checks is not None else "heavy")
        if self.checks is not None:
            g["clashes"] = np.array([len(self.checks.mnow.get(r, {}).get("clash", ())) for r in range(len(g["clashes"]))], int)
        for key in ("phi", "psi", "rama", "rama_class", "cis", "clashes", "bond_z", "bond_what", "water_close", "water_partner"):
            a = np.asarray(g[key])
            t["residues"][key] = [None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                                  for v in a.tolist()]
        t["residues"]["missing"] = g["missing_atoms"].tolist()
        t["residues"]["truncated"] = np.asarray(g["truncated"], int).tolist()   # side chain cut at CB / CA (missing counts 0)
        t["residues"]["kind"] = g["kind"].tolist()
        t["residues"]["b"] = (np.bincount(self.T.atom_res, weights=self.b) / np.bincount(self.T.atom_res)).tolist()
        if self.checks is not None:
            t["residues"]["q"] = [None if self.checks.qnow.get(r) is None else round(self.checks.qnow[r], 3) for r in range(self.nres)]
        t["topo"] = self.topo
        if getattr(self, "trace_deltas", False):  # (the editing worker: the next one may go as a change against this one)
            from . import tracedelta as td
            from .restraints_update import _ident
            keep = ~np.isin(np.asarray(model.element).astype(str), ("H", "D"))
            ids = [f[keep] for f in _ident(model)] if not keep.all() else _ident(model)
            with self.__dict__.setdefault("_trace_lock", threading.Lock()):
                if getattr(self, "_trace_serial", None) is None:   # (a worker's serials start at a random number: a page
                    #   that saw an earlier worker of this job - ended when idle - never matches one of this worker's)
                    self._trace_serial = int.from_bytes(os.urandom(4), "big") << 10
                self._trace_serial += 1
                t["serial"] = self._trace_serial
                B = self.__dict__.setdefault("_trace_bases", {})
                B[t["serial"]] = td.Base(t, ids)
                have = getattr(self, "page_has", None)
                for k in sorted(B)[:-TRACE_BASES]:  # (the newest kept, and the one the page said it has)
                    if k != have:
                        B.pop(k)
        return t

    def trace_out(self) -> dict:
        """The trace for an edit's answer: {"trace": the whole} or, in the editing worker (trace_deltas), {"trace_delta":
        the change from the trace the page has} (its serial: the op's `have`, page_has; tracedelta.py, web/tracedelta.js
        applies it) - a building edit on a ribosome sent 8.3 MB whole."""
        if not getattr(self, "trace_deltas", False):
            return dict(trace=self.trace())
        from . import tracedelta as td
        have = getattr(self, "page_has", None)
        b = getattr(self, "_trace_bases", {}).get(have) if have is not None else None
        t = self.trace()
        d = td.delta(b, self._trace_bases[t["serial"]]) if b is not None else None
        return dict(trace=t) if d is None else dict(trace_delta=d)

    # -------------------------------------------------------------- tug
    def tug_start(self, atom: int, diameter_a: float = 10.0, weight: float | None = None, strength: float = 1.0) -> dict:
        atom = int(atom)
        if atom in self.pins:
            raise ValueError("that atom is pinned")
        if self.live is not None:
            raise ValueError("a refinement is running: pull its atoms, or accept or reject it first")
        self.pending = None
        z = self.select((), atom, diameter_a)
        self.cover()
        s = self.sub(z)
        k = int(np.flatnonzero(s.moving == atom)[0])
        self.tug = dict(z=z, s=s, k=k, atom=atom, x=torch.as_tensor(self.x[s.L], device=self.dev, dtype=torch.float32),
                        weight=self.weight if weight is None else float(weight), steps=0, t0=time.perf_counter(), busy=0.0,
                        spring=TUG_K * float(strength))
        return dict(atoms=s.moving.tolist(), residues=[int(r) for r in z["residues"]], moving_atoms=int(len(s.moving)))

    def tug_step(self, target_vox, iters: int = TUG_ITERS) -> dict:
        """The atom pulled toward target (voxel coordinates of the map file) by a spring, the zone minimised a little."""
        g = self.tug
        if g is None:
            raise ValueError("no tug in progress")
        t0 = time.perf_counter()
        tgt = torch.as_tensor(np.asarray(target_vox, np.float64) * self.apix + self.origin, device=self.dev, dtype=torch.float32)
        g["x"] = self.minimise(g["s"], g["x"], g["weight"], iters, spring=(g["k"], tgt, g["spring"]))
        g["steps"] += 1
        xm = _np(g["x"][g["s"].mov_t]).astype(np.float64)
        dt = time.perf_counter() - t0
        g["busy"] += dt
        return dict(xyz=self._vox(xm), step_ms=round(1000 * dt, 1), steps=g["steps"])

    def tug_end(self, settle: bool = True, rotamers: bool = False) -> dict:
        """Released: a proposal like a zone refine, from where the tug left the atoms (settled by a normal zone refine)."""
        g, self.tug = self.tug, None
        if g is None:
            raise ValueError("no tug in progress")
        s = g["s"]
        xs = self.x.copy()
        xs[s.L] = _np(g["x"]).astype(np.float64)
        rate = g["steps"] / max(1e-6, time.perf_counter() - g["t0"])
        out = self.refine(z=g["z"], weight=g["weight"], x_start=xs, iters=ITERS if settle else 0, rotamers=rotamers, what="tug")
        out["tug"] = dict(steps=g["steps"], compute_ms_per_step=round(1000 * g["busy"] / max(1, g["steps"]), 1), rate_hz=round(rate, 1))
        return out

    # -------------------------------------------------------------- live refinement (real-space refinement of a zone, Emsley et al. 2010)
    def live_start(self, residues=(), atom: int | None = None, diameter_a: float = 10.0, weight: float | None = None,
                   rotamers: bool = False, z: dict | None = None, x_start: np.ndarray | None = None, what: str = "refine",
                   note: dict | None = None) -> dict:
        """A refinement of the zone that keeps running until accept / reject (Live); x_start: where the zone starts (a
        tool's move: a flipped peptide, a rotamer), else the accepted coordinates."""
        if self.live is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        if self.tug is not None:
            self.tug = None
        self.pending = None
        z = z or self.select(residues, atom, diameter_a)
        w = self.weight if weight is None else float(weight)
        try:                                    # the whole-model numbers' state made here, never on the Live thread: a
            from . import modelstats as ms      # build of minutes there could outlast finish()'s join and race Accept
            ms.ensure(self)
            ms.base(self)
        except ms.NotReady:                     # (being made on the worker's warm-up thread: the numbers follow)
            pass
        except Exception as e:                  # noqa: BLE001 - the refinement runs without its numbers
            self.log(f"[zone] the live numbers are not available: {type(e).__name__}: {e}")
        if x_start is not None:
            self.cover(x_start)
        rt = self.route(len(z["moving"]), what)
        try:
            self.live = Live(self, z, w, rotamers=rotamers, what=what, x_start=x_start, note=note, route=rt)
        except BaseException:
            rt.release()
            raise
        s = self.live.s
        return dict(atoms=s.moving.tolist(), residues=[int(r) for r in z["residues"]], shell=[int(r) for r in z["shell"]],
                    moving_atoms=int(len(s.moving)), fixed_atoms=int(len(s.L) - len(s.moving)), weight=w, target=dict(self.target),
                    diameter_a=z["diameter_a"], what=what, xyz=self._vox(self.live.start), note=self.live.note, live=True,
                    **rt.answer())

    def _live(self) -> Live:
        if self.live is None:
            raise ValueError("no refinement is running")
        return self.live

    def live_frame(self, since: int = 0, nsince: int = 0, target=None, fmt: str = "") -> dict:
        lv = self._live()
        if target is not None:
            lv.pull(target)
        return lv.frame(since, nsince, fmt)

    def live_accept(self, *, check=None) -> dict | None:
        """The running refinement's coordinates kept as an edit (undo goes back to before it)."""
        lv = self.live
        xm = lv.finish()
        self.live = None
        if lv.error:
            raise ValueError(f"the refinement failed: {lv.error}")
        if lv._reshell(torch.as_tensor(xm, dtype=torch.float32), dev=self.dev):   # (a preview kept at a stop: the
            lv.numbers = None                                                     # accepted zone always covers it)
        s, z = lv.s, lv.z
        xa = lv.before.copy()
        xa[s.mov_l] = xm
        nums = None
        if lv.numbers is not None and lv.nver == lv.ver:
            nums = (lv.numbers["before"], lv.numbers["after"])
        elif lv.before_numbers is not None:
            nums = (lv.before_numbers, self.stats(z, s, xa))
        what = lv.what + (f" + {', '.join(lv.tools)}" if lv.tools else "")     # tools applied inside it (_inside_live)
        out = self.propose(z, s, lv.before, xa, what, numbers=nums, map_tag=lv.map_tag)
        out["run"] = dict(rounds=lv.rounds, evals=lv.evals, seconds=round(time.perf_counter() - lv.t0, 2),
                          rounds_per_s=round(lv.rounds / max(lv.active, 1e-6), 1), evals_per_s=round(lv.evals / max(lv.active, 1e-6), 1),
                          rotamers=lv.rotamers, note=lv.note, device="GPU" if gpu_device(lv.dev) else "CPU")
        accepted = self.accept(check=check) if check is not None else self.accept()
        if accepted is None:
            return None
        out.update(accepted)
        return out

    def live_reject(self) -> dict:
        lv = self.live
        lv.finish()
        self.live = None
        s = lv.s
        out = dict(self.where(), atoms=s.moving.tolist(), xyz=self._vox(lv.before[s.mov_l]))
        if self.build_open is not None:                  # a building edit with its refinement: both taken back
            out = self._unbuild()
        return out

    # -------------------------------------------------------------- anneal
    def shake(self, s: Sub, xL: torch.Tensor, weight: float, steps: int, temperature: float, seed: int = 0,
              spring=None) -> torch.Tensor:
        """Langevin dynamics of the moving atoms on the same energy as minimise (restraints + weight x map; no force
        field, no solvent): unit masses, friction, the temperature ramped up over the first quarter of the steps, held
        for a third, cooled to zero over the rest. temperature = kT in the restraints' units (energy = sum of squared
        z-scores: 1 lets each restraint wander by about 0.7 of its standard deviation). Steps clipped to ANNEAL_MAX_STEP."""
        E, lv = s.E, self.level
        mv_ = s.mov_t
        base = xL.detach().clone()
        p = base[mv_].clone()
        vel = torch.zeros_like(p)
        zs = E.zs[mv_]
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        c1 = math.exp(-ANNEAL_GAMMA * ANNEAL_DT)
        n1, n2 = int(0.25 * steps), int(0.6 * steps)
        for i in range(int(steps)):
            if i % mr.REFRESH == 0:
                with torch.no_grad():
                    E.refresh(base.index_put((mv_,), p))
            kT = temperature * (i / max(1, n1) if i < n1 else 1.0 if i < n2 else (steps - i) / max(1, steps - n2))
            q = p.clone().requires_grad_(True)
            e = E.geom(base.index_put((mv_,), q))
            if weight > 0:
                e = e - weight * (zs * lv.rho(q)).sum()
            if spring is not None:
                k, tgt, kk = spring
                e = e + kk * ((q[k] - tgt) ** 2).sum()
            (gr,) = torch.autograd.grad(e, q)
            with torch.no_grad():
                noise = torch.randn(p.shape, generator=g).to(p)
                vel = c1 * vel - ANNEAL_DT * gr + math.sqrt(max(0.0, (1 - c1 * c1) * kT)) * noise
                step = ANNEAL_DT * vel
                n = step.norm(dim=1, keepdim=True)
                big = n > ANNEAL_MAX_STEP
                step = torch.where(big, step * (ANNEAL_MAX_STEP / n.clamp_min(1e-9)), step)
                vel = torch.where(big, vel * (ANNEAL_MAX_STEP / n.clamp_min(1e-9)), vel)
                p = p + step
        return base.index_put((mv_,), p.detach())

    def anneal(self, residues=(), atom: int | None = None, diameter_a: float = 10.0, weight: float | None = None,
               rotamers: bool = False, adp: bool = False, steps: int = 300, temperature: float = 3.0, seed: int = 0,
               z: dict | None = None) -> dict:
        """Anneal zone: shake (heat, hold, cool) then a normal zone refine from where it ended - a proposal as refine's."""
        t0 = time.perf_counter()
        z = z or self.select(residues, atom, diameter_a)
        self.cover()
        s = self.sub(z)
        w = self.weight if weight is None else float(weight)
        xs = self.x.copy()
        xL = torch.as_tensor(xs[s.L], device=self.dev, dtype=torch.float32)
        xs[s.L] = _np(self.shake(s, xL, w, steps, temperature, seed)).astype(np.float64)
        t1 = time.perf_counter()
        out = self.refine(z=z, weight=w, rotamers=rotamers, adp=adp, x_start=xs, what="anneal")
        kept = "annealed"
        if ANNEAL_COMPARE:                    # a plain zone refine too: the lower energy kept (annealing alone lost
            pa = self.pending                 # wrong rotamers the plain route had fixed: scripts/modelzone_eval.py)
            plain = self.refine(z=z, weight=w, rotamers=rotamers, adp=adp, what="anneal")
            if out["energy"] <= plain["energy"]:
                self.pending = pa
            else:
                out, kept = plain, "plain refinement (lower energy)"
        out["anneal"] = dict(steps=int(steps), temperature=float(temperature), seconds=round(t1 - t0, 3), kept=kept)
        out["seconds"] = dict(out["seconds"], anneal=round(t1 - t0, 3), total=round(time.perf_counter() - t0, 3))
        return out

    # -------------------------------------------------------------- the edited model
    # -------------------------------------------------------------- the map refined against
    def map_tag(self) -> dict:
        """What an edit records as the map it was refined against: {map: "job" or a project path, b (A^2)}."""
        return dict(map=self.target["map"], b=self.target["b"])

    def set_target(self, vol=None, key: str = "job", b: float = 0.0, label: str = "") -> dict:
        """Refine against another map on the job's grid (modelmaps.prepare: another job's map, a half map, sharpened
        or blurred): its map level at the job's resolution, z-scored at the atoms as the job's (so the map weight keeps
        its meaning). vol None: the job's own map again. A refinement already running keeps its map."""
        t0 = time.perf_counter()
        if vol is None:
            self.level, self.tvol = self.level_job, self.vol
            key, b, label = "job", 0.0, "the job's map"
        else:
            v = np.asarray(vol, np.float32)
            if tuple(v.shape) != tuple(self.vol.shape):
                raise ValueError(f"the map's grid {v.shape} is not the job's {tuple(self.vol.shape)}")
            xt = torch.as_tensor(self.x, device=self.dev, dtype=torch.float32)
            self.level = mr.MapLevel(v, self.apix, self.origin, self.res, xt, self.dev)
            self.tvol = torch.as_tensor(v, device=self.dev)
        self.target = dict(map=key or "job", b=float(b or 0.0), label=label or str(key))
        self._map_stats = None                                   # (modelbuild.map_peaks: the rmsd of the map it searches)
        self.log(f"[zone] refining against {self.target['label']} (b {self.target['b']:+.0f}) "
                 f"({time.perf_counter() - t0:.2f} s)")
        return dict(self.target, seconds=round(time.perf_counter() - t0, 2))

    def to_target(self, t: dict) -> dict:
        """The map a target record names ({map, b}) made the target again (undo / redo of a target_entry, a reopened
        session): through `map_loader` (open_engine: modelmaps.prepare on the job's grid); without one only the job's map."""
        key, b = str((t or {}).get("map") or "job"), float((t or {}).get("b") or 0.0)
        if key == "job" and round(b) == 0:
            return self.set_target(None)
        loader = getattr(self, "map_loader", None)
        if loader is None:
            raise ValueError(f"no map loader for {key} (B {b:+.0f})")
        vol, label, b = loader(key, b)
        return self.set_target(vol, key, b, label)

    def _occ_alt_from(self, m):
        self.occ = np.asarray(m.occ, np.float64).copy()
        self.alt = np.asarray(m.altloc).astype("<U4").copy() if len(np.asarray(m.altloc)) == len(m) else np.full(len(m), "", "<U4")

    def edited_model(self, b_dtype=np.float32):
        from dataclasses import replace
        if len(getattr(self, "occ", ())) != len(self.x):          # (an atom set changed without them: the model's own)
            self._occ_alt_from(self.model)
        return replace(self.model, xyz=self.x.copy(), b=self.b.astype(b_dtype),
                       occ=self.occ.astype(np.asarray(self.model.occ).dtype), altloc=self.alt.copy())

    def written_model(self, b_dtype=np.float32):
        """The edited model as files hold it: its disulfides the bonded ones (struct_conn / SSBOND), the alternate
        conformers kept aside put back with their residues (modelval.unpark)."""
        from . import modelval as mv
        m = self.edited_model(b_dtype)
        m.ss = self.ss_pairs()
        if getattr(self, "parked", None):
            m = mv.unpark(m, self.parked)
            m.ss = self.ss_pairs()
        return m

    def state(self) -> dict:
        d = getattr(self, "edit_path", None)
        base = None
        if self.base_model is not None:
            base = "base_model.npz"
            if d:
                if self._base_file is None or self._base_file[0] != d:
                    # The previous history can still be replayed if the worker dies before state.json is replaced.
                    base = f"base_model_{uuid4().hex}.npz"
                    save_model(os.path.join(d, base), self.base_model)
                    self._base_file = d, base
                else:
                    base = self._base_file[1]
        return dict(history=[pack_entry(p) for p in self.history], future=[pack_entry(p) for p in self.future],
                    pins=sorted(int(a) for a in self.pins), base=base,
                    folded=int(getattr(self, "folded", 0) or 0), topo=self.topo, restraints=self.restr.to_json(),
                    parked=parked_json(getattr(self, "parked", None)) if self._alt_edited() else None,
                    target=self.map_tag())

    def _alt_edited(self) -> bool:
        """Whether an edit (in the history or folded into the base) changed the conformers kept aside."""
        def has(ps):
            return any(p.get("kind") == "alt" or (p.get("kind") == "group" and has(p["parts"])) for p in ps)
        return bool(getattr(self, "alt_folded", False)) or has(self.history) or has(self.future)

    def restore(self, st: dict):
        """The saved edits replayed from the job's model (or the folded base) on plain arrays, then one topology build."""
        self._revision_serial += 1
        d = getattr(self, "edit_path", None) or "."
        self.history = [unpack_entry(p, d) for p in st.get("history", [])]
        self.future = [unpack_entry(p, d) for p in st.get("future", [])]
        self.base_model = load_model(os.path.join(d, st["base"])) if st.get("base") else None
        self._base_file = self._committed_base = (d, st["base"]) if self.base_model is not None else None
        self.folded = int(st.get("folded") or 0) if self.base_model is not None else 0
        m = self.base_model if self.base_model is not None else self.job_model()
        structural = self.base_model is not None             # (a folded base can rename atoms at the same count)
        for p in self.history:
            m = apply_to_model(m, p, "after")
            structural |= _structural(p)
        if structural:
            self.set_model(m)
        else:
            self.x = np.asarray(m.xyz, np.float64).copy()
            self.b = np.asarray(m.b, np.float64).copy()
            self._occ_alt_from(m)                     # (split conformers: occupancies, labels)
            self.cover()
        self.pins = set(int(a) for a in st.get("pins", []) if 0 <= int(a) < self.T.n)
        if st.get("parked") is not None:          # the conformers kept aside as the edits left them (split / swapped)
            self.parked = parked_from_json(st["parked"])
            self.alt_folded = True


# ------------------------------------------------------------------------------------------------- models as arrays
_FIELDS = ("xyz", "element", "b", "occ", "name", "resname", "chain", "resseq", "het", "altloc")


def _row_diff(old, new) -> tuple[np.ndarray, np.ndarray]:
    """The rows of old not in new and of new not in old (atom key, element, coordinates, B and occupancy all equal = the same
    row, matched in order): a splice's real change. A deletion over a span (a chain, a selection) keeps the rows between
    as they are, and those neither change the model map nor need checking again."""
    def keys(m):
        x = np.round(np.asarray(m.xyz, np.float64).reshape(-1, 3), 6)
        return [f"{c}|{r}|{rn}|{a}|{e}|{p[0]}|{p[1]}|{p[2]}|{b:.4f}|{o:.4f}" for c, r, rn, a, e, p, b, o in
                zip(m.chain.astype(str), m.resseq.astype(str), m.resname.astype(str), m.name.astype(str), m.element.astype(str),
                    x.tolist(), np.asarray(m.b, np.float64), np.asarray(m.occ, np.float64))]
    ko, kn = keys(old), keys(new)
    pos: dict = {}
    for i, k in enumerate(kn):
        pos.setdefault(k, []).append(i)
    used = np.zeros(len(kn), bool)
    only_old = []
    for i, k in enumerate(ko):
        q = pos.get(k)
        if q:
            used[q.pop(0)] = True
        else:
            only_old.append(i)
    return np.asarray(only_old, np.int64), np.flatnonzero(~used)


def _rows(m) -> tuple:
    return (np.asarray(m.xyz, np.float64).reshape(-1, 3), np.asarray(m.element), np.asarray(m.b, np.float64), np.asarray(m.occ, np.float64))


def cat_models(parts: list):
    """Models' atoms one after another (field by field)."""
    from . import modelval as mv
    parts = [p for p in parts if p is not None]
    for p in parts:
        p.alternate_ids()
    kw = {}
    for f in _FIELDS:
        arrs = [np.asarray(getattr(p, f)) for p in parts]
        if f == "xyz":
            arrs = [a.reshape(-1, 3).astype(np.float64) for a in arrs]
        elif f in ("b", "occ"):
            arrs = [a.astype(np.float64) for a in arrs]
        elif f == "het":
            arrs = [a.astype(bool) for a in arrs]
        else:
            arrs = [a.astype(str) for a in arrs]
        kw[f] = np.concatenate(arrs) if arrs else np.zeros((0, 3) if f == "xyz" else 0)
    # disulfides: the first part's (a splice's parts are the model before the change, the new rows, the model after it:
    # the model's list stays; only a disulfide edit changes it)
    kw["ss"] = list(parts[0].ss) if parts and parts[0].ss is not None else None
    kw["links"] = [list(q) for q in parts[0].links] if parts and getattr(parts[0], "links", None) else None
    return mv.Model(**kw)


def model_json(m) -> dict:
    m.alternate_ids()
    return {f: (np.asarray(m.xyz, np.float64).reshape(-1, 3).tolist() if f == "xyz" else np.asarray(getattr(m, f)).tolist()) for f in _FIELDS}


def model_from_json(d: dict):
    from . import modelval as mv
    return mv.Model(xyz=np.asarray(d["xyz"], np.float64).reshape(-1, 3), element=np.asarray(d["element"], str),
                    b=np.asarray(d["b"], np.float64), occ=np.asarray(d["occ"], np.float64), name=np.asarray(d["name"], str),
                    resname=np.asarray(d["resname"], str), chain=np.asarray(d["chain"], str), resseq=np.asarray(d["resseq"], str),
                    het=np.asarray(d["het"], bool), altloc=np.asarray(d.get("altloc", [""] * len(d["xyz"])), str))


def save_model(path: str, m):
    """A model's arrays, exactly (float64 coordinates and B): a version, the folded base."""
    m.alternate_ids()
    tmp = f"{path}.tmp{os.getpid()}.npz"
    extra = {} if m.ss is None else dict(ss=np.asarray([list(p) for p in m.ss], str).reshape(-1, 2))
    if getattr(m, "links", None):             # the user's bonds: [key, key, kind, target ("" = the covalent sum)]
        extra["links"] = np.asarray([[str(q[0]), str(q[1]), str(q[2]), "" if len(q) < 4 or q[3] is None else repr(float(q[3]))]
                                     for q in m.links], str).reshape(-1, 4)
    np.savez_compressed(tmp, **{f: (np.asarray(getattr(m, f)).astype(str) if f in ("element", "name", "resname", "chain", "resseq")
                                    else np.asarray(getattr(m, f))) for f in _FIELDS}, **extra)
    pathmap.replace(tmp, path)


def load_model(path: str):
    from . import modelval as mv
    with np.load(path, allow_pickle=False) as z:
        m = mv.Model(**{f: (z[f].astype(np.float64) if f in ("xyz", "b", "occ") else z[f].astype(bool) if f == "het" else z[f].astype(str))
                        for f in _FIELDS if f in z})
        if "ss" in z:                             # (older saved versions have none: the topology's rule decides)
            m.ss = [tuple(p) for p in z["ss"].astype(str).tolist()]
        if "links" in z:
            m.links = [[a, b, k, float(t) if t else None] for a, b, k, t in z["links"].astype(str).tolist()]
        return m


def _structural(p: dict) -> bool:
    k = p.get("kind", "coords")
    return k in ("splice", "restore", "ss", "links") or (k == "group" and any(_structural(q) for q in p["parts"]))


def apply_to_model(m, p: dict, side: str):
    """A history entry applied to a model's arrays (no topology): the replay of saved edits, the folding of old ones."""
    from dataclasses import replace
    from . import modelval as mv
    k = p.get("kind", "coords")
    if k == "coords":
        x = np.asarray(m.xyz, np.float64).copy()
        b = np.asarray(m.b, np.float64).copy()
        x[p["atoms"]] = p[side]
        if p.get("b_" + side) is not None:
            b[p["atoms"]] = p["b_" + side]
        return replace(m, xyz=x, b=b)
    if k == "splice":
        out_, in_ = (p["old"], p["new"]) if side == "after" else (p["new"], p["old"])
        a0, n = int(p["a0"]), len(m)
        m2 = cat_models([mv.subset(m, np.arange(0, a0)), in_, mv.subset(m, np.arange(a0 + len(out_), n))])
        if getattr(in_, "ss", None) and set(map(tuple, in_.ss)) != set(map(tuple, m.ss or [])):
            m2 = replace(m2, ss=[tuple(q) for q in in_.ss])    # (a renumbering edit's disulfide records, as ZoneEngine.splice)
        return m2
    if k == "group":
        for q in (p["parts"] if side == "after" else p["parts"][::-1]):
            m = apply_to_model(m, q, side)
        return m
    if k == "restore":
        return load_model(p[side])
    if k == "ss":
        return replace(m, ss=[tuple(q) for q in p[side]])
    if k == "links":
        return replace(m, links=[list(q) for q in p[side]] or None)
    if k == "alt":                             # (the conformer kept aside: the engine's parked, saved in state.json)
        x = np.asarray(m.xyz, np.float64).copy()
        occ = np.asarray(m.occ, np.float64).copy()
        alt = np.asarray(m.altloc).astype("<U4").copy()
        a = np.asarray(p["atoms"], np.int64)
        x[a], occ[a], alt[a] = p[side], p["occ_" + side], p["alt_" + side]
        return replace(m, xyz=x, occ=occ, altloc=alt)
    raise ValueError(f"unknown edit {k}")


def _map_of(p: dict) -> dict:
    """An entry's map ({map: {map, b}}: what it was refined against); older entries have none (the job's)."""
    m = p.get("map")
    return dict(map=dict(map=str(m.get("map", "job")), b=float(m.get("b") or 0.0))) if isinstance(m, dict) else {}


def _target_of(p: dict) -> dict:
    """A target_entry's record ({target: {before, after}: {map, b}}), else nothing."""
    t = p.get("target")
    if not isinstance(t, dict):
        return {}
    return dict(target={s: dict(map=str((t.get(s) or {}).get("map", "job")), b=float((t.get(s) or {}).get("b") or 0.0))
                        for s in ("before", "after")})


def load_target(project, job, key: str, b: float, log=lambda *a: None) -> tuple:
    """The map `key` with B on the job's grid as the editor's target (modelmaps.prepare: cached files): (volume or None
    for the job's own map at B 0, label, b). A use_half job refuses every map but its own half (modelmaps.source_of)."""
    from . import modelmaps
    from .maputil import read_mrc
    key, b = str(key or "job"), float(b or 0.0)
    if key != "job" and modelmaps.work_half(project, job):
        modelmaps.source_of(project, job, key)            # refused: a use_half job edits in its own half map only
    if key == modelmaps.DIFF_KEY:
        raise ValueError("the difference map is shown, never refined against")
    if key == "job" and round(b) == 0:
        return None, "the job's map", 0.0
    r = modelmaps.prepare(project, job, key, b, log=log)
    v, _ = read_mrc(r["path"])
    lab = ("this job's map" if key == "job" else r.get("label", key)) + (f", B {r['b']:+.0f}" if r.get("b") else "")
    return v, lab, float(r.get("b", b))


def target_entry(project, job, eng, key: str, b: float) -> dict:
    """The editor refines against another map from now on, as an edit of its own: undo / redo go back and forth through
    it (a history entry that moves no atom and records the map before and after; `maps_used` skips it), and state.json
    keeps the map (its "target"), so a reopened session refines against it again. Refused while an edit is open (a
    running refinement keeps the map it started with). The same map again changes nothing (entry False)."""
    from . import modelmaps
    key, b = str(key or "job"), float(round(float(b or 0.0)))
    before = eng.map_tag()
    if before["map"] == key and round(float(before["b"])) == round(b):
        return dict(target=dict(eng.target), entry=False, what="")
    if key != "job" and modelmaps.work_half(project, job):
        modelmaps.source_of(project, job, key)            # (the use_half refusal, before anything is read)
    if eng.live is not None or eng.pending is not None or getattr(eng, "build_open", None) is not None:
        raise ValueError("accept or reject the open edit first: a running refinement keeps the map it started with")
    vol, label, b = load_target(project, job, key, b, log=eng.log)
    t = eng.set_target(vol, key, b, label)
    p = dict(atoms=np.zeros(0, np.int64), before=np.zeros((0, 3)), after=np.zeros((0, 3)), b_before=None, b_after=None,
             what=f"refine against {t['label']}", map=eng.map_tag(), target=dict(before=before, after=eng.map_tag()))
    eng.history.append(p)
    eng.future.clear()
    eng._fold()
    return dict(target=t, entry=True, what=p["what"])


def maps_used(history: list) -> list[dict]:
    """The maps a history's edits were refined against: [{map, b, edits}] in order of first use (no record: the job's)."""
    out: dict = {}
    for p in history:
        if p.get("kind") == "restore" or p.get("target"):   # a version brought back, a change of map: nothing refined
            continue
        m = p.get("map") if isinstance(p.get("map"), dict) else dict(map="job", b=0.0)
        k = (m["map"], float(m.get("b") or 0.0))
        out[k] = out.get(k, 0) + 1
    return [dict(map=k[0], b=k[1], edits=n) for k, n in out.items()]


def _ss_json(m):
    """A splice side's disulfide records (ZoneEngine.splice takes the new rows' list when it differs from the model's:
    relabel renames the pairs with their residues), None when it carries none."""
    ss = getattr(m, "ss", None)
    return None if ss is None else [list(q) for q in ss]


def pack_entry(p: dict) -> dict:
    k = p.get("kind", "coords")
    if k == "coords":
        return dict(atoms=np.asarray(p["atoms"]).tolist(), before=np.asarray(p["before"]).tolist(), after=np.asarray(p["after"]).tolist(),
                    what=p.get("what", ""), b_before=None if p.get("b_before") is None else np.asarray(p["b_before"]).tolist(),
                    b_after=None if p.get("b_after") is None else np.asarray(p["b_after"]).tolist(), **_map_of(p), **_target_of(p))
    if k == "splice":
        return dict(kind=k, a0=int(p["a0"]), old=model_json(p["old"]), new=model_json(p["new"]), what=p.get("what", ""), omega=p.get("omega"),
                    old_ss=_ss_json(p["old"]), new_ss=_ss_json(p["new"]), **_map_of(p),
                    **({"dropped_pins": p["dropped_pins"]} if p.get("dropped_pins") else {}))
    if k == "group":
        return dict(kind=k, parts=[pack_entry(q) for q in p["parts"]], what=p.get("what", ""), **_map_of(p))
    if k == "restore":
        return dict(kind=k, before=os.path.basename(p["before"]), after=os.path.basename(p["after"]), what=p.get("what", ""))
    if k == "ss":
        return dict(kind=k, before=[list(q) for q in p["before"]], after=[list(q) for q in p["after"]], pair=list(p["pair"]),
                    op=p.get("op", ""), what=p.get("what", ""), **_map_of(p))
    if k == "links":
        return dict(kind=k, before=[list(q) for q in p["before"]], after=[list(q) for q in p["after"]],
                    atoms=[int(a) for a in p.get("atoms", [])], what=p.get("what", ""))
    if k == "alt":
        return dict(kind=k, atoms=np.asarray(p["atoms"]).tolist(), before=np.asarray(p["before"]).tolist(),
                    after=np.asarray(p["after"]).tolist(), occ_before=np.asarray(p["occ_before"]).tolist(),
                    occ_after=np.asarray(p["occ_after"]).tolist(), alt_before=np.asarray(p["alt_before"]).astype(str).tolist(),
                    alt_after=np.asarray(p["alt_after"]).astype(str).tolist(), parked_before=parked_json(p["parked_before"]),
                    parked_after=parked_json(p["parked_after"]), what=p.get("what", ""), residues=list(p.get("residues", [])),
                    **_map_of(p))
    raise ValueError(k)


def mv_subset(m, rows):
    from . import modelval as mv
    return mv.subset(m, rows)


def _save_parked(model_path: str, eng):
    """A version's conformers kept aside, beside its model file (null: none)."""
    from .project import put_json
    put_json(model_path + ".parked.json", parked_json(getattr(eng, "parked", None)))


def _parked_copy(par):
    """A copy of an engine's parked conformers (modelval.park_alternates' dict), None stays None."""
    if not par:
        return None
    from dataclasses import replace
    P = par["model"]
    return dict(model=replace(P, xyz=np.asarray(P.xyz, np.float64).copy(), occ=np.asarray(P.occ, np.float64).copy(),
                              altloc=np.asarray(P.altloc).astype("<U4").copy()),
                frames={k: {n: np.asarray(v, np.float64).copy() for n, v in f.items()} for k, f in par["frames"].items()},
                alias=dict(par.get("alias") or {}))


def parked_json(par):
    if not par:
        return None
    return dict(model=model_json(par["model"]),
                frames=[[list(k), {n: np.asarray(v, np.float64).tolist() for n, v in f.items()}] for k, f in par["frames"].items()],
                alias=[[list(k), list(v)] for k, v in (par.get("alias") or {}).items()])


def parked_from_json(d):
    if not d:
        return None
    return dict(model=model_from_json(d["model"]),
                frames={tuple(k): {n: np.asarray(v, np.float64) for n, v in f.items()} for k, f in d["frames"]},
                alias={tuple(k): tuple(v) for k, v in d.get("alias") or []})


def unpack_entry(p: dict, d: str) -> dict:
    k = p.get("kind", "coords")
    if k == "coords":
        return dict(atoms=np.asarray(p["atoms"], np.int64), before=np.asarray(p["before"], np.float64).reshape(-1, 3),
                    after=np.asarray(p["after"], np.float64).reshape(-1, 3), what=p.get("what", ""),
                    b_before=None if p.get("b_before") is None else np.asarray(p["b_before"]),
                    b_after=None if p.get("b_after") is None else np.asarray(p["b_after"]), **_map_of(p), **_target_of(p))
    if k == "splice":
        q = dict(kind=k, a0=int(p["a0"]), old=model_from_json(p["old"]), new=model_from_json(p["new"]), what=p.get("what", ""),
                 **_map_of(p))
        for side in ("old", "new"):                # the rows' disulfide records (a renumbering edit renames them)
            if p.get(side + "_ss") is not None:
                q[side].ss = [tuple(r) for r in p[side + "_ss"]]
        if p.get("omega"):
            q["omega"] = p["omega"]
        if p.get("dropped_pins"):
            q["dropped_pins"] = [int(i) for i in p["dropped_pins"]]
        return q
    if k == "group":
        return dict(kind=k, parts=[unpack_entry(q, d) for q in p["parts"]], what=p.get("what", ""), **_map_of(p))
    if k == "restore":
        return dict(kind=k, before=os.path.join(d, "versions", p["before"]), after=os.path.join(d, "versions", p["after"]), what=p.get("what", ""))
    if k == "ss":
        return dict(kind=k, before=[tuple(q) for q in p["before"]], after=[tuple(q) for q in p["after"]], pair=tuple(p["pair"]),
                    op=p.get("op", ""), what=p.get("what", ""), **_map_of(p))
    if k == "links":
        return dict(kind=k, before=[list(q) for q in p["before"]], after=[list(q) for q in p["after"]],
                    atoms=[int(a) for a in p.get("atoms", [])], what=p.get("what", ""))
    if k == "alt":
        return dict(kind=k, atoms=np.asarray(p["atoms"], np.int64), before=np.asarray(p["before"], np.float64).reshape(-1, 3),
                    after=np.asarray(p["after"], np.float64).reshape(-1, 3), occ_before=np.asarray(p["occ_before"], np.float64),
                    occ_after=np.asarray(p["occ_after"], np.float64), alt_before=np.asarray(p["alt_before"], "<U4"),
                    alt_after=np.asarray(p["alt_after"], "<U4"), parked_before=parked_from_json(p["parked_before"]),
                    parked_after=parked_from_json(p["parked_after"]), what=p.get("what", ""), residues=list(p.get("residues", [])),
                    **_map_of(p))
    raise ValueError(k)


# ------------------------------------------------------------------------------------------------- a job's engine, its state
def edit_dir(job) -> str:
    return os.path.join(job.data_path, "model_edit")


EDIT_JOBS = ("RefineModel", "FitModel", "ModelFromSequence", "Structor")   # a model to edit: a refinement's, or a fit's straight away
FIT_MAP_WEIGHT = 20.0                        # a fit has no refined map weight: the editor's start (the page's slider scales it)
FIT_RESOLUTION_A = 4.0                       # a fit whose map has no resolution: FitModelSettings.resolution_a's own fallback


def model_path(project, job) -> str:
    """The model of a RefineModel (refined) or FitModel (placed) job: fitted.cif."""
    p = job.find("fitted.cif")
    if not p:
        raise ValueError(f"{job.name} has no model (fitted.cif)")
    return p


def _fit_target(project, j) -> tuple:
    """A FitModel job's map for editing: the map its model trace is drawn on (the map the model sits in - mirrored when
    the fit chose the mirrored hand), so the editor, the page's maps and the trace share one voxel frame. (vol, apix,
    origin, resolution)."""
    from . import modelmaps
    from .jobspec import settings_of
    from .maputil import read_mrc
    from .modelfit import FitModelSettings
    p = modelmaps.ref_path(project, j)
    vol, apix = read_mrc(p)
    s = settings_of(j, FitModelSettings)
    res = s.resolution_a or modelmaps._resolution(project, j) or FIT_RESOLUTION_A
    return vol, apix, modelmaps._header(p)["origin"], float(res)


def _ccd_same(T) -> bool:
    """A cached topology's CCD entries (its ccd_resolved: hits and misses) are what the lookup gives now - a topology made
    offline is built again once its ligand's entry is there."""
    from . import restraints as rs
    look = rs.ccd_lookup()
    got = getattr(T, "ccd_resolved", None) or {}
    if look is None:
        return not got
    try:
        return all(rs.ccd_signature(look(n)) == sig for n, sig in got.items())
    except Exception:                            # noqa: BLE001 - built again
        return False


def _topology_cached(path: str, cache: str, log=print, read=None):
    """restraints.build of the model file at path, kept in the file cache (pickle) for the next editing process: keyed by
    the file's bytes, the code that reads and builds it and the monomer library (33k atoms: 0.65 s to build, 0.03 s to
    read back). read: the file read already (mv.read_model(path), the caller's: not read again - 1.8 s for 149k atoms)."""
    import hashlib
    import pickle
    from . import modelval as mv
    from . import restraints as rs
    from .modeltools import _read_store, _write_store
    h = hashlib.blake2b(digest_size=20)
    with open(path, "rb") as fh:
        h.update(fh.read())
    here = os.path.dirname(os.path.abspath(__file__))
    for f in ("restraints.py", "modelval.py", "modelgeom.py", "disulfide.py"):
        try:
            with open(os.path.join(here, f), "rb") as fh:
                h.update(fh.read())
        except OSError:
            pass
    try:
        st = os.stat(os.path.join(rs._DATA, "monomers.json.gz"))
        h.update(repr((st.st_size, st.st_mtime_ns)).encode())
    except OSError:
        pass
    h.update(rs.user_key().encode())             # (the ligand dictionaries registered: ligandcif.py)
    key = h.hexdigest()
    kept = _read_store(cache)
    if kept.get("key") == key and isinstance(kept.get("T"), rs.Topology) and _ccd_same(kept["T"]):
        return kept["T"]
    T = rs.build(read if read is not None else mv.read_model(path), log=log)
    _write_store(cache, pickle.dumps(dict(key=key, T=T), protocol=pickle.HIGHEST_PROTOCOL))
    return T


def open_engine(project, job, device=None, log=print) -> ZoneEngine:
    """The engine of a finished RefineModel job (its refined model in its map - the half map it refined against - at its
    resolution and final map weight) or FitModel job (its placed model in the map it sits in, at the fit's resolution);
    the saved edits of an earlier session applied."""
    from . import restraints as rs
    from .jobspec import settings_of
    from .modelrestr import Restraints
    j = project.job(job)
    if j.type not in EDIT_JOBS or j.status != "finished":
        raise ValueError(f"{j.name}: a finished Refine model in map or Fit model into map job")
    summ = project.summary_of(j) or {}
    from .modelval import FIT_JOBS
    cdl, b_max = False, None
    t0 = time.perf_counter()
    rama = None                                      # a refinement's Ramachandran weight (a fit's: Energy's own)
    if j.type in FIT_JOBS:
        vol, apix, origin, res = _fit_target(project, j)
        w = float(summ.get("map_weight") or FIT_MAP_WEIGHT)
        sigma = 1.0
    else:
        s = settings_of(j, mr.RefineModelSettings)
        X = mr._setup(project, j, s, log=lambda *a: None, chains=False, model=False)   # (the maps only)
        vol, apix, origin, res = X["vol"], X["apix"], X["tg"]["origin"], X["res"]
        if s.use_half:
            vol = X["h1"] if s.use_half == 1 else X["h2"]
        w = float(summ.get("map_weight") or s.map_weight or 20.0)
        cdl, b_max = bool(getattr(s, "cdl", False)), getattr(s, "b_max", None)     # as the job refined (version 3: geostd, 300)
        sigma = getattr(s, "restraint_sigma_scale", 1.0)    # the sigmas it refined with, for its map weight (this engine's)
        rama = float(getattr(s, "rama_weight", mr.WEIGHTS["rama"]))
    t1 = time.perf_counter()
    from . import ligandcif                          # the session's ligand dictionaries, before the topology is built
    ligandcif.open_session(project, j, edit_dir(j), log=log)
    eng = ZoneEngine(model_path(project, j), vol, apix, origin, res, w, device=device, log=log, cdl=cdl, b_max=b_max,
                     topology_cache=os.path.join(edit_dir(j), "topology.pkl"), sigma_scale=sigma,
                     ccd=lambda n: ligandcif.ccd_monomer(project, n, fetch=True, log=log))   # (ligands: the CCD's geometry)
    t2 = time.perf_counter()
    eng.open_seconds = {"maps": t1 - t0, "model, restraints and map level": t2 - t1}     # (serve's log line)
    eng.job_name, eng.root = j.name, project.root
    if rama is not None:                             # the job's Ramachandran weight in every zone's energy (Energy's own: 4)
        eng.weights = dict(rama=rama)
    eng.edit_path = edit_dir(j)
    eng._opened = time.time()
    tp = j.find("model_trace.json")
    if tp:
        try:
            with open(tp, encoding="utf-8") as fh:
                eng.trace_map = json.load(fh).get("map", "")
        except (OSError, ValueError):
            pass
    f = os.path.join(edit_dir(j), "state.json")
    rp = j.find("edit_restraints.json")              # a saved edit session's job: its restraints go on with it
    if rp and not os.path.exists(f):
        try:
            with open(rp, encoding="utf-8") as fh:
                eng.restr = Restraints(json.load(fh))
        except (OSError, ValueError):
            pass
    kp = j.find("keep_as_is.json")                   # ... and its residues kept as is (fix all)
    if kp and not os.path.exists(f):
        try:
            with open(kp, encoding="utf-8") as fh:
                eng.keep_as_is = dict(json.load(fh) or {})
        except (OSError, ValueError, TypeError):
            pass
    eng.map_loader = lambda key, b: load_target(project, j, key, b, log=log)
    if os.path.exists(f):
        try:
            with open(f, encoding="utf-8") as fh:
                st = json.load(fh)
            if st.get("restraints"):                 # (older state files have none)
                eng.restr = Restraints(st["restraints"])
            if st.get("atoms") == eng.T0.n:
                eng.restore(st)
                eng.queue_log = list(st.get("queue_log") or [])
                eng.not_water = list(st.get("not_water") or [])
                eng.keep_as_is = dict(st.get("keep_as_is") or {})
                log(f"[zone] {len(eng.history)} earlier edits applied ({eng.T.n:,} atoms now)")
                t = st.get("target")
                if isinstance(t, dict) and (t.get("map", "job") != "job" or round(float(t.get("b") or 0))):
                    try:                             # the map this session refined against (target_entry)
                        eng.to_target(t)
                    except (OSError, ValueError, KeyError) as e:
                        log(f"[zone] refining against the job's map: {t.get('map')} (B {t.get('b')}) could not be read: {e}")
                from .modelmarkers import published_model_files
                eng.files_revision = st.get("files_revision")
                if "files_revision" not in st and (eng.edit_count() or eng.future or
                                                   any(os.path.isfile(p) for p in _autosave_paths(j).values())):
                    save_state(j, eng, autosaved={})
                elif eng.files_revision and published_model_files(eng.edit_path, eng.files_revision) != {"cif", "pdb"}:
                    autosave(j, eng)
        except (OSError, ValueError, KeyError) as e:
            log(f"[zone] the earlier edits could not be read: {e}")
    eng.open_seconds["earlier edits"] = time.perf_counter() - t2
    return eng


def autosave(job, eng: ZoneEngine) -> dict | None:
    """Publish the formats that can hold the committed edit and record their revision after replacing the files."""
    from . import modelval as mv
    from .modelmarkers import published_model_files
    d = edit_dir(job)
    out = _autosave_paths(job)
    m = eng.written_model()
    name = getattr(job, "name", "model")
    ready = published_model_files(d, eng.files_revision)
    for kind, writer in (("cif", lambda p: mv.write_cif(p, m, name=f"{name} edited ({len(eng.history)} edits)")),
                         ("pdb", lambda p: mv.write_pdb(p, m))):
        if kind in ready:
            continue
        try:
            tmp = f"{out[kind]}.tmp{os.getpid()}"
            writer(tmp)
            pathmap.replace(tmp, out[kind])
            ready.add(kind)
        except Exception as e:            # noqa: BLE001 - the state can be replayed and the file rewritten on reopen
            eng.log(f"[zone] autosave {kind}: {type(e).__name__}: {e}")
    if not ready:
        return None
    try:
        stamp = os.path.join(d, "current_revision.json")
        tmp = f"{stamp}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(revision=eng.files_revision, files=sorted(ready)), f)
        pathmap.replace(tmp, stamp)
    except OSError as e:
        eng.log(f"[zone] autosave revision: {type(e).__name__}: {e}")
        return None
    return _autosaved(job, eng, {kind: p for kind, p in out.items() if kind in ready})


def _autosave_paths(job) -> dict:
    return {k: os.path.join(edit_dir(job), f) for k, f in zip(("cif", "pdb"), AUTOSAVE)}


def export_stem(job, eng) -> str:
    """The name the edited model's files are saved under (downloads, Exemplar's export): the job's number and type, the
    newest version of the edits and their count - "j051_RefineModel_v012_37edits" (no edits: "j051_RefineModel_v000")."""
    try:
        vid = max([int(v["id"]) for v in list_versions(eng)] or [0])
    except Exception:                                   # noqa: BLE001 - no versions folder yet
        vid = 0
    n = eng.edit_count()
    jid = getattr(job, "id", None)
    head = f"j{int(jid):03d}" if isinstance(jid, (int, np.integer)) or str(jid).isdigit() else str(getattr(job, "name", "model"))
    typ = str(getattr(job, "type", "") or "model")
    return f"{head}_{typ}_v{vid:03d}" + (f"_{n}edits" if n else "")


def _autosaved(job, eng, out: dict) -> dict:
    root = os.path.dirname(os.path.dirname(os.path.abspath(job.data_path)))     # (data/NNN: the project's root two up)
    stem = export_stem(job, eng)
    return dict(paths=[os.path.relpath(p, root) for p in out.values()], names=[f"{stem}.{kind}" for kind in out],
                edits=eng.edit_count(), time=max(os.path.getmtime(p) for p in out.values()), revision=eng.files_revision)


def current_x(eng) -> np.ndarray:
    """The model's coordinates now: the accepted ones with a running refinement's moving atoms where it has them."""
    x = eng.x.copy()
    L = eng.live
    if L is not None:
        x[np.asarray(L.s.moving)] = L.current()
    return x


OUTSIDE = "outside the running zone"


def _inside_live(eng, op: str, r: int, index="best") -> dict:
    """A tool (rotamer, pepflip, backrub) applied inside the running refinement (as in Croll 2018): computed on its present
    coordinates, its moved atoms handed to it (Live.set_atoms), the refinement going on - one Accept keeps both, one undo
    takes both back. Raises ValueError(OUTSIDE ...) when the tool moves an atom outside the running zone (the page then
    keeps the refinement and starts the tool on its own)."""
    from . import modeltools as mt
    L = eng.live
    x = current_x(eng)
    if op == "pepflip":
        _z, xs, note = mt.pepflip_start(eng, r, x=x)
        label = f"pepflip {r}"
    elif op == "backrub":
        _z, xs, note = mt.backrub_start(eng, r, x=x)
        label = f"backrub {r}"
    else:
        _z, xs, note = mt.rotamer_start(eng, r, index, x=x)
        label = f"rotamer {r}"
    moved = np.flatnonzero(np.abs(xs - x).max(1) > 1e-6)
    if not len(moved):
        return dict(eng.live_frame(0, 0), inside=True, moved=0, note=note)
    if not L.set_atoms(moved, xs[moved], label):
        raise ValueError(f"{OUTSIDE}: the {op} moves atoms the refinement does not")
    return dict(eng.live_frame(0, 0), inside=True, moved=int(len(moved)), note=note)


class EditConflict(RuntimeError):
    """Another editor holds the job."""


_claim_files = WeakSet()
_claim_files_lock = threading.Lock()


def _open_claim_file(path, mode="a+b"):
    with _claim_files_lock:
        f = open(path, mode)
        _claim_files.add(f)
        return f


def _close_claim_file(f):
    with _claim_files_lock:
        f.close()
        _claim_files.discard(f)


def _close_inherited_claims():
    """Close the child's copies so a surviving child cannot keep a dead parent's job locked."""
    try:
        for f in list(_claim_files):
            f.close()
        _claim_files.clear()
    finally:
        _claim_files_lock.release()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(before=_claim_files_lock.acquire, after_in_parent=_claim_files_lock.release,
                        after_in_child=_close_inherited_claims)


@contextlib.contextmanager
def edit_snapshot(folder: str, *, read: bool = False):
    """Serialize replay and export with edit writes while a browser can keep its editing claim."""
    from . import flocks

    path = os.path.join(folder, "snapshot.lock")
    if read:
        try:
            f = _open_claim_file(path, "rb")
        except FileNotFoundError:               # a legacy download can be in a read-only project
            yield
            return
    else:
        os.makedirs(folder, exist_ok=True)
        f = _open_claim_file(path)
    try:
        if not flocks.flock(f, flocks.LOCK_SH if read else flocks.LOCK_EX):
            raise OSError("Move the project to a file system that supports file locking.")
        yield
    finally:
        _close_claim_file(f)


class EditClaim:
    """Hold the job from before state replay until its last autosave has finished."""

    def __init__(self, job):
        from . import fsinfo

        d = edit_dir(job)
        move_project = "Move the project to a local disk to edit this model safely."
        # NFS local flock and BeeGFS client locks may exclude only openers on this host. Editing from two hosts at once
        # is already prevented by the project's single dashboard (one writer per project), so such mounts are allowed;
        # the claim below still proves that it excludes a second opener here, and a network mount is noted in the log.
        if sys.platform != "win32" and fsinfo.fs_type(d) in ("nfs", "nfs4", "beegfs", "fhgfs"):
            import logging
            logging.getLogger(__name__).info("model editor on a network file system (%s): edits are kept to one host "
                                             "by the project's dashboard", fsinfo.fs_type(d))
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, "editor.lock")
        self.owner = os.getpid()
        self.file = _open_claim_file(path)
        try:
            if sys.platform == "win32":
                import msvcrt
                self.file.seek(0)
                msvcrt.locking(self.file.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    with open(path, "r+b") as probe:
                        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    pass  # The second open file description was excluded by the editor's claim.
                except OSError as e:
                    raise OSError(move_project) from e
                else:
                    raise OSError(move_project)
        except (BlockingIOError, PermissionError) as e:
            _close_claim_file(self.file)
            raise EditConflict(f"{job.name} is being edited. Close the other editor and try again.") from e
        except BaseException:
            _close_claim_file(self.file)
            raise

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        if self.file.closed:
            return
        # Keep the lock file in place so another opener always locks the same inode.
        try:
            if os.getpid() == self.owner and sys.platform != "win32":
                import fcntl
                fcntl.flock(self.file, fcntl.LOCK_UN)
        finally:
            _close_claim_file(self.file)


def persist(j, eng, out: dict, op: str) -> dict:
    """An accepted / undone / redone edit kept: the version (accept), the autosave, the checks, state.json."""
    if j is None:
        out.pop("changed", None)
        return out
    try:
        if op == "accept":                     # (the version first: the autosave's download name carries it)
            v = auto_version(eng)
            if v is not None:
                out["version"] = v
        return _checked(eng, out, op)
    finally:                                   # (after _checked: state.json keeps the fix queue's moves of this edit)
        save_state(j, eng, autosaved=out)


def save_state(job, eng: ZoneEngine, *, autosaved: dict | None = None):
    d = edit_dir(job)
    os.makedirs(d, exist_ok=True)
    revision = uuid4().hex if autosaved is not None else getattr(eng, "files_revision", None)
    state = eng.state()
    tmp = os.path.join(d, f"state.json.tmp{os.getpid()}_{threading.get_ident()}")   # (the re-check thread saves too)
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(dict(state, atoms=eng.T0.n, saved=time.time(), files_revision=revision, queue_log=getattr(eng, "queue_log", []),
                       not_water=getattr(eng, "not_water", []), keep_as_is=getattr(eng, "keep_as_is", {}) or {}), f)
    pathmap.replace(tmp, os.path.join(d, "state.json"))
    old = eng._committed_base
    eng._committed_base = eng._base_file
    if old and old != eng._committed_base and old[0] == d and os.path.basename(old[1]) == old[1] and old[1].startswith("base_model_"):
        try:
            os.unlink(os.path.join(*old))
        except OSError:
            pass
    eng.files_revision = revision
    if autosaved is not None:
        autosaved["autosaved"] = autosave(job, eng)


def save_as_job(project, job, eng: ZoneEngine, label: str = "") -> object:
    """A new RefineModel job holding the edited model, queued: the model written first beside this session's state
    (data/NNN/model_edit/saved/edited_K.cif + .json), the job (settings `edits` = that file, model input = this job, the
    same map and resolution) copies it into its own folder, writes it as its model and scores it as a refinement's
    (report, the comparison with this job's model). Not refined again."""
    from . import modelval as mv
    from .jobspec import params_of, settings_of
    from .scheduler import queue_job
    j = project.job(job)
    if not eng.edit_count():                   # (edits folded into the base model count: they are in the model)
        raise ValueError("no accepted edits to save")
    d = os.path.join(edit_dir(j), "saved")
    os.makedirs(d, exist_ok=True)
    fd, path = tempfile.mkstemp(prefix="edited_", suffix=".cif", dir=d)
    os.close(fd)
    mv.write_cif(path, eng.written_model(), name=f"{j.name} edited")
    with open(path[:-4] + ".json", "w", encoding="utf-8") as f:
        json.dump(dict(source=j.name, edits=eng.edit_count(), edits_folded=eng.edit_count() - len(eng.history), atoms_moved=int(len(eng.changed_atoms())),
                       atoms=int(eng.T.n), atoms_job=int(eng.T0.n),
                       zones=[dict(what=p.get("what", ""), kind=p.get("kind", "coords"), **_map_of(p)) for p in eng.history],
                       restraints=eng.restr.to_json(), restraint_counts=eng.restr.counts(), maps=maps_used(eng.history),
                       target=eng.map_tag() if hasattr(eng, "map_tag") else dict(map="job", b=0.0),   # (the map refined against at the end)
                       keep_as_is=dict(getattr(eng, "keep_as_is", {}) or {}),   # (fix all's marks: the saved job's editor keeps them)
                       disulfides=[list(q) for q in eng.ss_pairs()]), f)
    from .modelval import FIT_JOBS
    if j.type in FIT_JOBS:                     # a fit's model edited: the new job's model input is the fit (its map, its hand)
        from .modelfit import FitModelSettings
        s = settings_of(j, FitModelSettings)
    else:
        s = settings_of(j, mr.RefineModelSettings)
    keep = ("cls", "map_path", "resolution_a", "use_half", "validate", "q_scores")
    sett = {k_: v for k_, v in params_of(s).items() if k_ in keep}
    sett["edits"] = project.rel(path)
    # the editor reopens the saved job with these: the parent's backbone targets and B bound, not today's defaults
    sett["cdl"] = bool(getattr(s, "cdl", False))
    sett["b_max"] = float(getattr(s, "b_max", mr.B_MAX))
    if j.type not in FIT_JOBS:                 # (and the parent's Ramachandran weight: open_engine)
        sett["rama_weight"] = float(getattr(s, "rama_weight", mr.WEIGHTS["rama"]))
    from . import ligandcif                    # the session's ligand dictionaries go with the model (scored with them)
    lig = ligandcif.session_paths(eng)
    if lig:
        sett["ligand_restraints"] = ", ".join(lig)
    other = [m["map"] for m in maps_used(eng.history) if m["map"] != "job"]
    if sett.get("use_half") and other:        # edits refined against a map holding the free half (sessions before
        sett["use_half"] = 0                  # modelmaps refused them): no FSC_work / FSC_free test for the saved job
        with open(path[:-4] + ".json", encoding="utf-8") as f:
            side = json.load(f)
        side["free_half_used"] = (f"edits were refined against {', '.join(other[:3])}, which hold half map "
                                  f"{3 - int(s.use_half)}: the saved job is not tested on it (use_half 0)")
        from .project import put_json         # (the saved model's record, rewritten)
        put_json(path[:-4] + ".json", side)
    inputs = {"model_job": j.id}
    if j.params.get("map") not in (None, "", 0):
        inputs["map"] = j.params["map"]
    nj = queue_job(project, "RefineModel", inputs, sett, label or f"{j.name.split('_', 1)[-1]}_edited")
    from . import audit, integrity
    integrity.register(project, [path], nj, "input", "edited model")
    audit.record(project, "model.edits_saved", nj, source=j.name, edits=eng.edit_count(),
                 atoms_moved=int(len(eng.changed_atoms())), model=project.rel(path),
                 sha256=integrity.sha256_file(path))
    return nj


# ------------------------------------------------------------------------------------------------- the worker process
def _device(want: str):
    """auto: a GPU when this process may use one now (CELERIS_DEVICE not cpu, the GPU ledger grants a slot without
    waiting, 2 GB free), else the CPU."""
    from . import gpu
    if want == "cpu" or os.environ.get("CELERIS_DEVICE", "") == "cpu":
        return torch.device("cpu"), "cpu"
    try:
        if not gpu.available():
            return torch.device("cpu"), "no GPU"
        from .engine import gpu_free
        d = gpu.auto_device()                   # (a process holding GPUs: one of those)
        if gpu_free(d) < 2e9:
            return torch.device("cpu"), "GPU busy"
        from . import gpulock
        if gpulock.ledger() is not None and not gpulock.held_by_job() and not gpu.held():
            table = gpulock.gpu_table()         # (a process holding GPUs: d is one of them - gpu.default - no new hold)
            i = gpu._index(d).index or 0        # the slot of the GPU actually used (not GPU 0's)
            vis = gpulock.visible_indices(table)
            uid = gpu.uuid(i) or gpulock.uuid_of_index(vis[i] if vis and i < len(vis) else i, table)
            try:                                # no waiting: a page asks now; the CPU does it when jobs hold the GPU
                gpulock.process_hold(candidates=[uid], count=1, label="model editing (Refine model page)", timeout=0.0, log=lambda *a: None)
            except gpulock.GpuBusy:
                return torch.device("cpu"), "GPU held by jobs"
        return d, "GPU"
    except Exception as e:                     # noqa: BLE001 - the CPU always works
        return torch.device("cpu"), f"GPU not usable ({type(e).__name__})"


def gpu_device(dev) -> bool:
    return dev is not None and torch.device(dev).type != "cpu"


def level_on(level, dev):
    """A copy of a MapLevel on another device: the same voxels, origin and spacing, so the energy there is the one the
    engine's level gives (to float32 rounding), not a new z-scoring."""
    out = mr.MapLevel.__new__(mr.MapLevel)
    for k, v in vars(level).items():
        setattr(out, k, v.to(dev) if torch.is_tensor(v) else v)
    return out


class Route:
    """Where one piece of editing work runs (ZoneEngine.route): dev, the target map's level on it, "GPU" / "CPU", why
    the GPU was wanted and not taken, and the GPU ledger's slot it holds until release()."""

    def __init__(self, dev, level, device: str, why: str = "", hold=None):
        self.dev, self.level, self.device, self.why, self.hold = dev, level, device, why, hold

    def answer(self) -> dict:
        """The keys every answer that starts work carries: device "GPU" / "CPU", device_why (only when a GPU was wanted
        and not taken: "GPU busy", "no GPU", "GPU held by jobs", ...), device_label for the page ("CPU: GPU busy")."""
        out = dict(device=self.device, device_label=self.device + (f": {self.why}" if self.why else ""))
        if self.why:
            out["device_why"] = self.why
        return out

    def release(self):
        dev, hold, self.level, self.hold = self.dev, self.hold, None, None
        if gpu_device(dev) and self.device == "GPU" and hold is not ROUTE_BASE:
            import gc
            from . import gpu
            gc.collect()
            with gpu.use(dev):
                gpu.empty_cache()
        if hold is not None and hold is not ROUTE_BASE:
            from . import gpulock
            gpulock.release_process_holds(hold)


ROUTE_BASE = object()           # Route.hold of work on the engine's own device (nothing to give back)
LIVE_IDLE_SLOT_S = 60.0         # a GPU-routed live refinement settled this long without a pull gives its ledger slot back
GPU_MIN_FREE = 2e9              # a big zone goes to a GPU only with this much free (engine.gpu_free)
GPU_OTHER_GB = 1.0              # ... and, without the GPU ledger, none of whose other processes uses this much (GB): a chain
                                # refine on an RTX PRO 4000 Blackwell another program kept at 100 % ran 2.6-3.1 rounds/s,
                                # 4 CPU threads 7.9-9.4 (the whole-model run 114 vs 53 s)
ROUTE_BIG = os.environ.get("CELERIS_ZONE_BIG_DEVICE", "auto")    # "cpu": big zones stay on the CPU too


def route_choice(n_moving: int, base_dev, big: str | None = None) -> tuple[str, str]:
    """The routing rule without touching a GPU: ("base", "") = the engine's own device (a GPU engine keeps everything;
    a zone under GPU_MIN_ATOMS stays on the CPU), ("cpu", why) = a big zone the CPU does because the GPU may not be used
    (why "GPU off" / "no GPU"), ("gpu", "") = try a GPU (make_route: a slot and memory now, else the CPU with why)."""
    big = ROUTE_BIG if big is None else big
    if gpu_device(base_dev) or int(n_moving) < GPU_MIN_ATOMS:
        return "base", ""
    if str(big).lower() == "cpu":
        return "cpu", "GPU off"
    if os.environ.get("CELERIS_DEVICE", "").strip().lower() == "cpu":
        return "cpu", "no GPU"
    from . import gpu
    try:
        if not gpu.present():                  # (nvidia-smi asked: a worker that stays on the CPU starts no GPU backend)
            return "cpu", "no GPU"
    except Exception:                          # noqa: BLE001 - the CPU always works
        return "cpu", "no GPU"
    return "gpu", ""


def _gpu_slot(label: str):
    """(device, ledger hold or None, "") of a GPU this process may use now, or (None, None, why): the ledger's slot taken
    without waiting (any GPU, the one nvidia-smi says has the most free memory first), then engine.gpu_free >=
    GPU_MIN_FREE on it. Only the chosen GPU is touched (no CUDA context on the others)."""
    from . import gpu, gpulock
    from .engine import gpu_free
    n = gpu.count()
    if n < 1:                                  # (nvidia-smi lists a GPU this process's backend does not see)
        return None, None, "no GPU"
    table = []
    try:
        table = gpulock.gpu_table()
    except Exception:                          # noqa: BLE001 - nvidia-smi missing: torch's numbering
        table = []
    cands = []
    for i in range(n):
        try:
            u = gpu.uuid(i) or gpulock.uuid_of_index(i, table)
        except Exception:                      # noqa: BLE001
            u = None
        cands.append(u)
    num = {}
    for i, u in enumerate(cands):
        try:
            g = gpulock.number_of(u, table) if u else None
        except Exception:                      # noqa: BLE001
            g = None
        num[i] = g
    free_smi = {r["index"]: r.get("free_gb") or 0.0 for r in table}
    order = sorted(range(n), key=lambda i: -free_smi.get(num.get(i), 0.0))
    own = gpu.held()
    if own:                                    # a process holding GPUs (held_gpu): one of those, no slot elsewhere
        order = [i for i in order if i in own] or own
    hold = None
    led = gpulock.ledger()
    if led is None and table:                  # no ledger (off, a network file system): the ledger's own rule for programs
        me = os.getpid()                       # outside it - a GPU where another process uses >= GPU_OTHER_GB is busy
        procs = {r["index"]: r.get("procs") or [] for r in table}
        order = [i for i in order if not any(p.get("pid") != me and (p.get("mem_gb") or 0.0) >= GPU_OTHER_GB
                                             for p in procs.get(num.get(i), []))]
        if not order:
            return None, None, "GPU busy"
    if led is not None and not gpulock.held_by_job():
        uu = [cands[i] for i in order if cands[i] and num.get(i) is not None and num[i] >= 0]
        if uu:
            try:
                hold = gpulock.process_hold(candidates=uu, count=1, label=label, timeout=0.0, log=lambda *a: None)
            except gpulock.GpuBusy:
                return None, None, "GPU held by jobs"
            if hold is not None:
                by_num = {g: i for i, g in num.items() if g is not None}
                order = [by_num[g] for g in hold.gpus if g in by_num] or order[:1]
    i = order[0] if order else 0
    try:
        dev = torch.device(gpu.device(i))
        free = gpu_free(dev)
    except Exception as e:                     # noqa: BLE001 - (the slot taken above is given back below)
        free, why = 0, f"GPU not usable ({type(e).__name__})"
    else:
        why = "GPU busy"
    if free < GPU_MIN_FREE:
        if hold is not None:
            gpulock.release_process_holds(hold)
        return None, None, why
    return dev, hold, ""


def route_info(eng, choice: tuple | None = None) -> dict:
    """The info op's device keys, nothing taken: device / device_label of the engine (small zones), big_device /
    big_device_label what a zone of GPU_MIN_ATOMS or more would get if a GPU is free then (device_why when not),
    gpu_min_atoms, torch_device. choice: route_choice(GPU_MIN_ATOMS, eng.dev) worked out already (serve: while the
    engine opened)."""
    kind, why = route_choice(GPU_MIN_ATOMS, eng.dev) if choice is None else choice
    base = "GPU" if gpu_device(eng.dev) else "CPU"
    big = base if kind == "base" else "CPU" if kind == "cpu" else "GPU"
    out = dict(device=base, device_label=base, big_device=big, big_device_label=big if kind == "base" else big + (f": {why}" if why else " when free"),
               gpu_min_atoms=GPU_MIN_ATOMS, torch_device=str(eng.dev))
    if why:
        out["device_why"] = why
    return out


def make_route(eng, n_moving: int, what: str = "") -> Route:
    """ZoneEngine.route: see route_choice; a GPU route carries a copy of the engine's present target level on it."""
    kind, why = route_choice(n_moving, eng.dev)
    if kind == "base":
        return Route(eng.dev, eng.level, "GPU" if gpu_device(eng.dev) else "CPU", "", ROUTE_BASE)
    if kind == "gpu":
        t0 = time.perf_counter()
        try:
            dev, hold, why = _gpu_slot(f"model editing ({what or 'a big zone'}, {int(n_moving):,} atoms)")
        except Exception as e:                 # noqa: BLE001 - the CPU always works
            dev, hold, why = None, None, f"GPU not usable ({type(e).__name__})"
        if dev is not None:
            try:
                lv = level_on(eng.level, dev)
            except Exception as e:             # noqa: BLE001 - out of memory on a shared card: the CPU
                if hold is not None:
                    from . import gpulock
                    gpulock.release_process_holds(hold)
                why = f"GPU not usable ({type(e).__name__})"
            else:
                eng.log(f"[zone] {what or 'zone'} of {int(n_moving):,} moving atoms on {dev} "
                        f"({time.perf_counter() - t0:.2f} s to take it)")
                return Route(dev, lv, "GPU", "", hold)
    eng.log(f"[zone] {what or 'zone'} of {int(n_moving):,} moving atoms on the CPU: {why}")
    return Route(eng.dev, eng.level, "CPU", why, ROUTE_BASE)


def _pipe_peek(fd: int):
    """Windows: modelzone_api.pipe_peek on the stdin pipe (None elsewhere, and when stdin is not a pipe); the pipe read in
    binary (no CR / LF translation of a request's bytes)."""
    if sys.platform != "win32":
        return None
    from .modelzone_api import pipe_peek
    peek = pipe_peek(fd)
    if peek is not None:
        import msvcrt
        try:
            msvcrt.setmode(fd, os.O_BINARY)
        except OSError:
            pass
    return peek


class _StdinRequests:
    """Windows: the requests are read without ever leaving a read pending on the stdin pipe. A thread blocked reading
    stdin hangs any DLL loaded meanwhile (the C runtime's start-up asks for the standard handles' file type, which waits
    for a pending read on a pipe): a `stats` request hung importing scipy's BLAS. A plain blocking readline on this
    thread was enough while every request ran on it; since reads are answered on threads of their own (READ_THREADS),
    beside the warm-up, the re-checks and a live refinement, a DLL that one of them loaded while this thread waited for
    the next request hung until that request came - an editor op answered only after 300 s. So the pipe is polled
    (PeekNamedPipe) and read only when bytes are waiting: the read returns at once and no read is ever pending. The
    idle time-out is a watchdog that ends the process while it waits for a request."""

    def __init__(self, idle_s: float, fd: int | None = None, peek=None):
        """fd / peek: the tests' pipe and its peek (bytes waiting, -1 at its end); by default stdin and, on Windows,
        PeekNamedPipe (None when stdin is not a pipe: a plain readline as before)."""
        self.idle_s, self.last, self.waiting = idle_s, time.monotonic(), False
        self.end_now = None                    # idle s -> True: end now (serve: _gpu_release)
        self.keep = lambda: False              # True: never end while idle (a fix-all run going on)
        self.fd = sys.stdin.fileno() if fd is None else fd
        self.peek = peek if peek is not None else _pipe_peek(self.fd)
        self.buf = b""
        threading.Thread(target=self._watch, daemon=True).start()

    def _poll_line(self) -> str:
        nap = 0.001
        while b"\n" not in self.buf:
            n = self.peek()
            if n == 0:
                time.sleep(nap)
                nap = min(2 * nap, 0.02)       # (1 ms first: a request answered at once is not held back)
                continue
            chunk = os.read(self.fd, n) if n > 0 else b""
            if not chunk:                      # the pipe closed: the rest, then end of input
                line, self.buf = self.buf, b""
                return line.decode("utf-8", "replace")
            self.buf += chunk
            nap = 0.001
        line, _, self.buf = self.buf.partition(b"\n")
        return (line + b"\n").decode("utf-8", "replace")

    def _watch(self):
        while True:
            time.sleep(min(30.0, self.idle_s, GPU_IDLE_S))
            idle = time.monotonic() - self.last
            if self.waiting and not self.keep() and (idle > self.idle_s or (self.end_now is not None and self.end_now(idle))):
                os._exit(0)                    # (accepted edits are on disk; a live refinement was never accepted)

    def readline(self, timeout: float):
        self.last, self.waiting = time.monotonic(), True
        try:
            return self._poll_line() if self.peek is not None else sys.stdin.readline()
        finally:
            self.last, self.waiting = time.monotonic(), False


GPU_IDLE_S = float(os.environ.get("CELERIS_ZONE_GPU_IDLE_S") or 300.0)   # a worker that started the GPU backend (a big
# zone routed to a GPU, a GPU engine) ends after this long without a request and with nothing open (no live refinement,
# proposal or open building): a process keeps the backend's context until it ends (on WSL2 /dev/dxg and a driver thread
# too), and an editor page left open kept it for as long as the page asked now and then. The dashboard starts a new
# worker with the next request, which goes on from state.json (3-4 s for the first answer).


def _stacks_after_s() -> float:
    from .modelzone_api import env_seconds
    return env_seconds("CELERIS_ZONE_STACKS_S", 120.0)


STACKS_AFTER_S = _stacks_after_s()


class _Inflight:
    """The requests being answered and since when; a watchdog writes every thread's stack to the worker's log once for
    a request still unanswered after STACKS_AFTER_S (the dashboard gives up after modelzone_api.OP_TIMEOUT_S), so a
    request that hangs says where."""

    def __init__(self, after_s: float = STACKS_AFTER_S, out=None, watch: bool = True):
        """watch: the watchdog thread (the tests call check() themselves)."""
        self.after_s, self.out = after_s, out
        self.lock = threading.Lock()
        self.now: dict = {}                    # key -> [op, started, dumped]
        self._n = 0
        if watch:
            threading.Thread(target=self._watch, daemon=True, name="zone-stacks").start()

    def start(self, op: str) -> int:
        """A request taken from the pipe (its key for done()): timed from here, through its queue and lock waits, to the
        flush of its answer."""
        with self.lock:
            self._n += 1
            self.now[self._n] = [op, time.monotonic(), False]
            return self._n

    def done(self, k: int) -> None:
        with self.lock:
            self.now.pop(k, None)

    @contextlib.contextmanager
    def running(self, op: str):
        k = self.start(op)
        try:
            yield
        finally:
            self.done(k)

    def check(self) -> list:
        """The ops (with their seconds) whose stacks were written now."""
        import faulthandler
        t = time.monotonic()
        with self.lock:
            late = [v for v in self.now.values() if not v[2] and t - v[1] >= self.after_s]
            for v in late:
                v[2] = True
        if late:
            out = self.out or sys.__stderr__
            what = ", ".join(f"{op} ({t - t0:.0f} s)" for op, t0, _d in late)
            print(f"[zone] not answered yet: {what}; every thread's stack follows", file=out, flush=True)
            try:
                faulthandler.dump_traceback(file=out, all_threads=True)
            except (OSError, ValueError, RuntimeError) as e:
                print(f"[zone] stacks not written: {e}", file=out, flush=True)
        return [(op, round(t - t0)) for op, t0, _d in late]

    def _watch(self):
        while True:
            time.sleep(min(15.0, max(0.05, self.after_s / 4)))
            try:
                self.check()
            except Exception:                  # noqa: BLE001 - a diagnostic: never ends the worker
                pass


def _fixall_running(eng) -> bool:
    from .fixall import running
    return running(eng)


def _gpu_release(eng, idle: float) -> bool:
    """End the worker now to give the GPU backend back (GPU_IDLE_S)."""
    from . import gpu
    from .fixall import running
    return (idle >= GPU_IDLE_S and eng.live is None and eng.pending is None and getattr(eng, "build_open", None) is None
            and not running(eng) and gpu.started())


READ_THREADS = 6
# ops that only read the engine (no coordinates, history, pins or proposals changed): answered on reading threads, beside
# each other and beside a long read (a 122k-atom model's first whole-model numbers: ~20 s on 4 CPU threads), never beside
# an op that changes the engine (_RWLock). Every other op runs on the request thread alone, in the order sent.
# ligand_restraints (the session's ligand dictionaries, a list): the page asks for it as the editor opens; as a writer it
# waited for the warm-up's problems list (10 s for 17k atoms measured the first time) and held every read sent after
# it - the page's open (coords), links, versions, atom_info - behind it.
CONCURRENT_READS = frozenset(("info", "coords", "checked", "problems", "queue", "numbers", "stats", "effect", "sequence", "rama",
                              "domains", "chains", "rotamers", "torsions", "glycan", "alternates", "atom_info", "links",
                              "versions", "trace", "restraints", "restraint_near", "contacts_near", "ss_partners",
                              "start_ghost", "launched_jobs", "job_result", "job_ghost", "fixall_status", "fixall_preview",
                              "ligand_restraints", "structor_stages", "version_ghost", "structor_options", "missing_parts"))


class _RWLock:
    """Many readers or one writer; a waiting writer goes before readers that come after it."""

    def __init__(self):
        self.c = threading.Condition()
        self.readers, self.writer, self.waiting = 0, False, 0

    @contextlib.contextmanager
    def read(self):
        with self.c:
            while self.writer or self.waiting:
                self.c.wait()
            self.readers += 1
        try:
            yield
        finally:
            with self.c:
                self.readers -= 1
                self.c.notify_all()

    @contextlib.contextmanager
    def write(self):
        with self.c:
            self.waiting += 1
            while self.writer or self.readers:
                self.c.wait()
            self.waiting -= 1
            self.writer = True
        try:
            yield
        finally:
            with self.c:
                self.writer = False
                self.c.notify_all()


def _warm_up(eng, rw):
    """The whole-model numbers made as the worker opens, on a thread of their own: the problems list, the model map
    (ModelCC), the job's model's numbers and the sequence view's per-residue CC - each read from the edit folder's caches
    when an earlier process kept them. The page's first fix queue, numbers and sequence then wait only for what is not
    made yet. The problems list and the model map are made off the editing lock from a copy of the model taken under its
    read lock (modelrecheck.Rechecker.build, modelstats.build_cc), so an edit, a live refinement or Accept runs
    meanwhile (its places are checked once the list exists; its model-map changes are applied in order): the list of a
    job's model not measured before - every residue's hydrogens placed for its clashes - took 58 s of a 148k-atom
    ribosome's first opening on 4 CPU threads, and every edit waited for it. The log line gives each step's seconds."""
    from . import modelstats as ms
    from . import seqview
    t0 = time.perf_counter()
    R = getattr(eng, "rechecks", None)

    def base(e):
        with rw.read():                       # (the job's model's numbers: its CC read from the model map when no edit
            clean = e.topo == 0 and not len(e.changed_atoms())   # is in it - under the lock, the map as it is)
            if clean:
                return ms.base(e)
        return ms.base(e)                     # (else from the job's model's own atoms: nothing of the engine's changes)

    def per_residue(e):
        with rw.read():
            return seqview.residue_cc(e)

    steps = (("restraints at the engine's coordinates", lambda e: e.rebase_topology(rw)),
             ("problems list", lambda e: R.build() if R is not None else ms.ensure(e, cc=False)),
             ("model map", lambda e: ms.build_cc(e, rw)), ("job's model", base), ("per-residue CC", per_residue))
    took = []
    eng.warming = True
    try:
        for what, step in steps:
            t1 = time.perf_counter()
            step(eng)
            took.append(f"{what} {time.perf_counter() - t1:.1f} s")
        eng.warming = False
        if getattr(eng, "edit_path", "") and (eng.checks is not None and eng.checks.fresh or getattr(eng.cc, "fresh", False)):
            with rw.read():
                if not ms.checking(eng):
                    from .modeltools import now_store
                    now_store(eng)            # (the next editing process of this job starts from them)
        eng.log(f"[zone] whole-model numbers ready ({time.perf_counter() - t0:.1f} s: {', '.join(took)})")
    except Exception as e:                    # noqa: BLE001 - each request makes what it needs itself then
        eng.log(f"[zone] whole-model numbers not made ahead: {type(e).__name__}: {e}")
    finally:
        eng.warming = False


def _wait_ready(eng, timeout: float = 900.0):
    """Until the whole-model numbers another thread makes exist (a read that needs them waits here, not holding the
    editing lock: an edit can run meanwhile)."""
    from . import modelstats as ms
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        building = getattr(eng, "warming", False) or getattr(eng, "_cc_backlog", None) is not None or (
            getattr(eng, "rechecks", None) is not None and eng.rechecks.building)
        if not building or ms.ready(eng):
            return
        time.sleep(0.05)


def _end_threads(eng, readers=None, warm=None):
    """The editing worker's threads ended before it exits (serve's finally): its readers, the warm-up, a fix-all run
    (cancelled: its items were never accepted) and a live refinement (dropped). The worker ends when the page goes
    (stdin closed) whatever runs: a fix-all left running went on in torch into the interpreter's exit, which aborted the
    process ("terminate called without an active exception", exit 134)."""
    if readers is not None:
        readers.shutdown(wait=True)
    if warm is not None:
        warm.join()                           # (its numbers are kept for the next process)
    if _fixall_running(eng):
        from .fixall import cancel
        try:
            cancel(eng)                       # (stops it and waits for it)
        except Exception as e:                # noqa: BLE001 - the live refinement below still ends
            print(f"[zone] fix all not cancelled: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    live = getattr(eng, "live", None)
    if live is not None:                      # keep the claim until a refinement already inside a step has stopped
        live.finish(timeout=None)
        eng.live = None
    if getattr(eng, "rechecks", None) is not None:
        eng.rechecks.close()                  # (a re-check still running: stopped at its next checkpoint)


class _Ahead:
    """fn() on a thread of its own, started now; result() waits for it (fn's exception raised there)."""

    def __init__(self, fn):
        self.fn, self.out, self.err, self.seconds = fn, None, None, 0.0
        self.th = threading.Thread(target=self._run, daemon=True, name="zone-ahead")
        self.th.start()

    def _run(self):
        t0 = time.perf_counter()
        try:
            self.out = self.fn()
        except BaseException as e:            # noqa: BLE001 - raised in result()
            self.err = e
        self.seconds = time.perf_counter() - t0

    def result(self):
        self.th.join()
        if self.err is not None:
            raise self.err
        return self.out


def _log_opening(eng, t0: float, waited_gpu: float, gpu_s: float):
    """The worker log's line of where its opening went: Python, the imports and the project (from the dashboard's
    start of the process), the map(s), the restraints and engine, the earlier edits, the GPU question (and how long
    the open line still waited for it after the engine)."""
    from .modelzone_api import SPAWNED_ENV
    took = []
    try:
        spawned = float(os.environ.get(SPAWNED_ENV) or 0)
    except ValueError:
        spawned = 0.0
    if spawned:
        took.append(f"Python, imports and project {max(0.0, time.time() - spawned - (time.perf_counter() - t0)):.1f} s")
    for k, v in (getattr(eng, "open_seconds", None) or {}).items():
        took.append(f"{k} {v:.1f} s")
    took.append(f"GPU question {gpu_s:.1f} s ({waited_gpu:.1f} s after the engine)")
    eng.log(f"[zone] opened in {time.perf_counter() - t0:.1f} s: " + ", ".join(took))


def serve(root: str, job: str, device: str = "auto", idle_s: float = 1200.0):
    """JSON lines on stdin -> one JSON line each on stdout: {"op": live_start | live_frame | live_grab | live_release |
    live_weight | pepflip | backrub | rotamer | rotamers | rigid | flex_start | problems | refine | anneal | accept | reject |
    undo | redo | pin | unpin_all | tug_start | tug_step | tug_end | save | close, ...}. Ends on close, EOF or idle_s without a request."""
    from .project import Project
    prj = Project(root)
    j = prj.job(job)
    try:
        claim = EditClaim(j)
    except (OSError, EditConflict) as e:
        print(json.dumps(dict(ok=False, error=str(e))), flush=True)
        return
    with claim:
        _serve(prj, j, device, idle_s)


def _serve(prj, j, device: str, idle_s: float):
    from .modelzone_api import LineReader
    out = sys.stdout
    requests = _StdinRequests(idle_s) if sys.platform == "win32" else LineReader(sys.stdin, pump=True)
    sys.stdout = sys.stderr                   # anything printed goes to the log, the protocol stays clean
    torch.set_num_threads(int(os.environ.get("CELERIS_ZONE_THREADS", "4")))     # a shared workstation: a few cores
    t0 = time.perf_counter()
    dev, why = _device(device)
    # where a big zone would run (the open line's big_device): asked while the engine opens - without nvidia-smi
    # (an Intel or AMD GPU) the question starts the GPU backend, which took its own time before the open line
    ahead = _Ahead(lambda: route_choice(GPU_MIN_ATOMS, dev))
    try:
        with edit_snapshot(edit_dir(j)):
            eng = open_engine(prj, j, device=dev, log=lambda m: print(m, file=sys.stderr, flush=True))
    except Exception as e:                    # noqa: BLE001 - said on the page
        out.write(json.dumps(dict(ok=False, error=f"{type(e).__name__}: {e}")) + "\n")
        out.flush()
        return
    t1 = time.perf_counter()
    choice = ahead.result()
    waited = time.perf_counter() - t1
    ri = route_info(eng, choice)              # (device stays the torch name here: the page's open line reads "cpu")
    info = dict(ok=True, device=str(dev), device_why=why, seconds=round(time.perf_counter() - t0, 2), atoms=eng.T.n,
                weight=eng.weight, resolution=eng.res, target=eng.target,
                **{k: ri[k] for k in ("big_device", "big_device_label", "gpu_min_atoms")}, **eng.where())
    out.write(json.dumps(info) + "\n")
    out.flush()
    _log_opening(eng, t0, waited, ahead.seconds)
    rw = _RWLock()
    from . import modelstats as ms
    from .modelrecheck import Rechecker, foreground
    recheck_save = threading.Lock()
    closing = False

    def save_recheck():
        with recheck_save:
            if not closing:
                with edit_snapshot(edit_dir(j)):
                    save_state(j, eng)

    eng.rechecks = Rechecker(eng, rw, save=save_recheck)
    eng.trace_deltas = True                   # (an edit's trace sent as a change against the page's: ZoneEngine.trace_out)
    out_lock = threading.Lock()
    inflight = _Inflight()                    # (a request unanswered for STACKS_AFTER_S: the threads' stacks in the log)
    busy = {"n": 0, "last": time.monotonic()}         # requests in flight on the reading threads, the last answer's time

    def send(res: dict, rid):
        if rid is not None:
            res["_id"] = rid
        line = json.dumps(res, default=_json_default) + "\n"
        with out_lock:
            out.write(line)
            out.flush()

    def answer(op: str, q: dict, rid, retry: bool = False):
        """retry: NotReady raised (numbers still being made off the lock) -> False, nothing sent: the caller waits for
        them without the lock and asks again."""
        try:
            R = getattr(eng, "rechecks", None)
            g0 = R.gen if R is not None else 0
            with ms.no_waiting():             # (never waits for the warm-up's numbers holding the lock: NotReady)
                res = _handle(prj, j, eng, op, q)
            if op not in CONCURRENT_READS:    # (reads answer `checking` as a flag; no edit runs beside them)
                newest_check(eng, g0, res)
            res = dict(ok=True, **res, **{"state": eng.where()})
        except ms.NotReady:
            if retry:
                return False
            res = dict(ok=False, error="the model's numbers are still being made: try again in a moment")
        except Exception as e:                # noqa: BLE001 - said on the page
            res = dict(ok=False, error=f"{e}" if isinstance(e, (ValueError, KeyError)) else f"{type(e).__name__}: {e}")
        send(res, rid)
        return True

    def read_task(op: str, q: dict, rid, k: int):
        try:
            if op == "checked":               # (the edit's re-check waited for here, not holding the lock)
                eng.rechecks.wait(q.get("gen"), float(q.get("timeout") or 60.0))
            for _ in range(100):
                with rw.read():
                    if answer(op, q, rid, retry=True):
                        break
                _wait_ready(eng)
            else:
                send(dict(ok=False, error="the model's numbers are still being made: try again in a moment"), rid)
        finally:
            inflight.done(k)
            with out_lock:
                busy["n"] -= 1
                busy["last"] = time.monotonic()

    from concurrent.futures import ThreadPoolExecutor
    readers = ThreadPoolExecutor(READ_THREADS, thread_name_prefix="zone-read")
    warm = threading.Thread(target=_warm_up, args=(eng, rw), daemon=True, name="zone-warm")
    warm.start()
    if isinstance(requests, _StdinRequests):
        requests.end_now = lambda idle: busy["n"] == 0 and _gpu_release(eng, time.monotonic() - busy["last"])
        requests.keep = lambda: _fixall_running(eng)
    keep_cache = True
    try:
        while True:
            try:
                line = requests.readline(max(0.05, min(idle_s - (time.monotonic() - busy["last"]), 30.0)))
            except TimeoutError:
                if busy["n"]:
                    continue
                idle = time.monotonic() - busy["last"]
                if idle >= idle_s and not _fixall_running(eng):
                    break
                if _gpu_release(eng, idle):
                    print(f"[zone] {idle:.0f} s without a request: this worker ends to give the GPU back (the next request "
                          "starts a new one)", file=sys.stderr, flush=True)
                    break
                continue
            if not line:
                keep_cache = False             # a browser detach can release the claim as soon as its edits are on disk
                break
            rid = None
            try:
                q = json.loads(line)
                rid = q.pop("_id", None)
                op = q.pop("op")
            except Exception as e:                # noqa: BLE001
                send(dict(ok=False, error=f"{type(e).__name__}: {e}"), rid)
                continue
            if op == "close":
                send(dict(ok=True), rid)
                break
            k = inflight.start(op)                # (timed from here to its answer's flush: queue and lock waits too)
            if op in CONCURRENT_READS:            # (on a reading thread: answered beside a long one, e.g. the first
                with out_lock:                    # whole-model numbers of a large model)
                    busy["n"] += 1
                try:
                    readers.submit(read_task, op, q, rid, k)
                except BaseException:
                    inflight.done(k)
                    raise
                continue
            try:
                with foreground(), rw.write(), edit_snapshot(edit_dir(j)):
                    # An op that changes the engine waits for reads in flight and for exports of the committed state.
                    eng.page_has = q.get("have")  # checks in the background give way meanwhile; have: the serial of
                    answer(op, q, rid)            # the page's trace - an edit's trace goes as a change against it)
            finally:
                inflight.done(k)
            busy["last"] = time.monotonic()
    finally:
        try:
            _end_threads(eng, readers, warm)
        finally:
            # A recheck that runs past its shutdown timeout must not save after the job lock is gone.
            with recheck_save:
                closing = True
    if keep_cache and eng.pending is None and getattr(eng, "build_open", None) is None:
        try:                                  # the model as edited, measured again for the next process of this job
            from .modeltools import now_store
            t1 = time.perf_counter()
            if now_store(eng, fresh=True):
                print(f"[zone] the edited model's numbers kept for the next editing process "
                      f"({time.perf_counter() - t1:.1f} s)", file=sys.stderr, flush=True)
        except Exception as e:                # noqa: BLE001 - only a head start lost
            print(f"[zone] the edited model's numbers were not kept: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def newest_check(eng, g0: int, res: dict) -> dict:
    """An op's answer names the newest edit it handed to the re-check thread (modelrecheck; g0: its number before the
    op): an op of several edits - Fill gap, Extend, an extension step undone - kept only one of theirs, or none, and the
    page never asked for the others' checks (op "checked" with since then brings every check after the page's)."""
    R = getattr(eng, "rechecks", None)
    c = res.get("checking") if isinstance(res, dict) else None
    if R is not None and isinstance(res, dict) and not isinstance(c, bool) and R.gen > g0 and (c or 0) < R.gen:
        res["checking"] = R.gen
    return res


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o).__name__)


def _checked(eng: ZoneEngine, out: dict, op: str = "accept") -> dict:
    """An edit's answer with the list of problems brought up to date near the atoms it moved (when the list exists), and
    the fix queue's moves that made (fixqueue.record: to fix / fixed / made worse) with its counts. In the editing worker
    (eng.rechecks) the re-check runs on its own thread (modelrecheck): the answer carries `checking` = the edit's number
    instead, and the page reads the problems and the moves with op "checked"."""
    ch = out.pop("changed", None)
    R = getattr(eng, "rechecks", None)
    g = eng.__dict__.pop("rebuilt", None)
    if g is not None and R is not None:              # a version restored (or that undone / redone): the whole list is
        what = out.get("what") or (eng.history[-1].get("what", "") if op not in ("undo", "reject") and eng.history else "")
        if op == "undo" and eng.future:              # being made again on the re-check thread (modelrecheck.rebuild;
            what = eng.future[-1].get("what", "")    # the editing lock is held: it starts after this answer)
        R.full_op = (op, what)
        out.pop("problems", None)
        out["checking"] = g
        return out
    if ch is None and op == "restore" and eng.checks is not None and out.get("problems") is not None:
        from . import fixqueue                       # a restored version: the list was made again for its model (every
        if R is not None:                            # residue: the table leaves out clean ones)
            R.forget()
        every = dict(items=[eng.checks.entry(r) for r in range(eng.nres)])
        moves = fixqueue.record(eng, op, out.get("what") or (eng.history[-1].get("what", "") if eng.history else ""), every)
        out["queue"] = dict(moves=moves, counts=fixqueue.queue(eng, items=False, model=False)["counts"])
    elif ch is not None and (eng.checks is not None or R is not None):
        from . import fixqueue
        what = out.get("what") or (eng.history[-1].get("what", "") if op not in ("undo", "reject") and eng.history else "")
        if op == "undo" and eng.future:
            what = eng.future[-1].get("what", "")
        if eng.checks is not None:
            fixqueue.snapshot(eng)                   # (the lists as they were, before the re-check)
        if R is not None:
            a = np.asarray(ch, np.int64).reshape(-1)
            a = a[(a >= 0) & (a < eng.T.n)]
            out["checking"] = R.submit(np.concatenate([eng.x[a].reshape(-1, 3), eng.take_left()]), op, what)
            return out
        out["problems"] = eng.checks.update(ch, eng.take_left())
        moves = fixqueue.record(eng, op, what, out["problems"])
        out["queue"] = dict(moves=moves, counts=fixqueue.queue(eng, items=False, model=False)["counts"])
    return out


def _effect(eng: ZoneEngine) -> dict:
    """The open edit's effect (modelstats.effect): a settled live refinement's own (worked out when it settled, for the
    coordinates it shows), a proposal's once (kept while it is open), else measured now."""
    from . import modelstats as ms
    lv = eng.live
    if lv is not None:
        with lv.cv:
            n, same = lv.numbers, lv.nver == lv.ver
        if n is not None and same and n.get("effect") is not None:
            return n["effect"]
        return ms.effect(eng)
    p = eng.pending
    c = getattr(eng, "_effect_cache", None)
    if p is not None and c is not None and c[0] is p:
        return c[1]
    E = ms.effect(eng)
    eng._effect_cache = (p, E) if p is not None else None
    return E


def _zone_of(eng: ZoneEngine, q: dict) -> dict:
    """The zone a request names: scope sphere (residues / atom + diameter_a), residues (exactly those), chain (the chain of
    q.residues[0])."""
    from . import modeltools as mt
    scope = q.get("scope") or "sphere"
    res = [int(r) for r in (q.get("residues") or [])]
    if scope == "all":                        # every residue of the model (Refine all)
        return dict(eng.zone_of(np.arange(eng.nres)), chosen=res[:1], diameter_a=0.0)
    if scope == "chain":
        if not res and q.get("atom") is None:
            raise ValueError("choose a residue of the chain first")
        r0 = res[0] if res else int(eng.T.atom_res[int(q["atom"])])
        return dict(eng.zone_of(mt.chain_residues(eng, r0)), chosen=[r0], diameter_a=0.0)
    if scope == "residues":
        if not res:
            raise ValueError("choose residues first")
        return eng.zone_of(res)
    return eng.select(res, q.get("atom"), float(q.get("diameter_a", 10.0)))


def chains_now(eng: ZoneEngine) -> dict:
    """The edited model's chains against the job's map (chainsupport.measure: CC, atom inclusion, density at the atoms;
    Q per chain from the problems list's per-residue Q when there is one), the chains it suggests dropping, cached per
    model state (topology and coordinates)."""
    from . import chainsupport as cs
    key = (eng.topo, float(np.round(eng.x.sum(), 4)), len(eng.history))
    c = getattr(eng, "_chains_cache", None)
    if c is not None and c[0] == key:
        return c[1]
    S = cs.measure(_np(eng.vol), eng.edited_model(np.float64), eng.apix, eng.origin, eng.res, q=False, log=eng.log)
    if eng.checks is not None:
        ch = np.asarray(eng.model.chain).astype(str)[eng.res_start]
        for r in S["chains"]:
            qs = [v for k, v in eng.checks.qnow.items() if v is not None and ch[k] == r["chain"]]
            r["q"] = round(float(np.mean(qs)), 4) if qs else None
    out = cs.summary(S)
    eng._chains_cache = (key, out)
    return out


# ------------------------------------------------------------------------------------------------- difference map
DIFF_BLOBS = 200                       # blobs sent to the page (reproducible counted first, largest integrated z first)
DIFF_KEYS = ("id", "class", "counted", "reproducible", "peak_z", "integrated_z", "volume_a3", "mass_kda", "gap_a",
             "residues", "centroid_vox", "site_vox", "axes_a", "shape")    # (goBlob centres on site_vox, frames by axes_a)


def _difference(prj, j, eng, fresh: bool = False) -> dict:
    """The Unexplained density analysis (unexplained.analyse: the scaled model map subtracted, the half maps' noise,
    reproducibility) of the PRESENT model in the job's map, for Go to blob (g): the blobs in the analysis' order
    (reproducible counted first, largest integrated z first) with their class, reproducibility, centroid and site (a
    point in the blob, where the page goes; voxels), axes and nearest residues; the z map written to the job's map
    folder (difference_z.mrc). Cached per model version (an edit, undo or redo makes it stale)."""
    from . import modelmaps
    from . import unexplained as ux
    from .maputil import read_mrc, write_mrc
    ver = (len(eng.history), len(getattr(eng, "future", []) or []), int(eng.T.n),
           round(float(np.asarray(eng.x, np.float64).sum()), 3))
    c = getattr(eng, "_diff", None)
    if c is not None and c["ver"] == ver and not fresh:
        return dict(c["out"], cached=True)
    t0 = time.perf_counter()
    full, _ = read_mrc(modelmaps.prepare(prj, j, "job", 0.0, log=eng.log)["path"])
    halves = []
    try:
        for kind in ("half1", "half2"):
            ch = next((x for x in modelmaps.choices(prj, j) if x.get("kind") == kind and x.get("key") != "job"), None)
            if ch is None:
                break
            halves.append(read_mrc(modelmaps.prepare(prj, j, ch["key"], 0.0, log=eng.log)["path"])[0])
    except (OSError, ValueError, KeyError):
        halves = []
    if len(set(np.asarray(full).shape)) != 1:
        raise ValueError("the difference map needs a cubic map box")
    h1, h2 = (halves[0], halves[1]) if len(halves) == 2 and halves[0].shape == full.shape == halves[1].shape else (None, None)
    res = modelmaps._resolution(prj, j) or 4.0
    r = ux.analyse(full, h1, h2, eng.written_model(), float(eng.apix), np.asarray(eng.origin, np.float64), float(res),
                   dev=eng.dev, log=eng.log)
    try:
        d = modelmaps.map_dir(j)
        os.makedirs(d, exist_ok=True)
        write_mrc(os.path.join(d, "difference_z.mrc.tmp.mrc"), r["z"].astype(np.float32), float(eng.apix))
        pathmap.replace(os.path.join(d, "difference_z.mrc.tmp.mrc"), os.path.join(d, "difference_z.mrc"))
    except OSError:
        pass
    blobs = r["blobs"]                 # the analysis' order: reproducible counted blobs first (by integrated z), then the rest
    zp = os.path.join(modelmaps.map_dir(j), "difference_z.mrc")
    out = dict(blobs=[{k: b.get(k) for k in DIFF_KEYS} for b in blobs[:DIFF_BLOBS]], n_blobs=len(blobs),
               z_map=prj.rel(zp) if os.path.exists(zp) else None, z_rev=int(time.time() * 1000),
               halves=h1 is not None, resolution_a=float(res), seconds=round(time.perf_counter() - t0, 1),
               counted=int(sum(1 for b in blobs if b.get("counted"))))
    eng._diff = dict(ver=ver, out=out)
    return dict(out, cached=False)


# ------------------------------------------------------------------------------------------------- building (modelbuild)
BUILD_OPS = ("mutate", "add_residue", "delete_residue", "delete_residues", "delete_side_chain", "cis_trans", "add_sugar", "next_sugar", "build_glycan",
             "add_waters", "place_atom", "build_side_chains", "relabel", "shift_register", "copy_from", "place_fragment",
             "apply_thread", "close_stretch", "place_ligand", "replace_residues", "add_nucleotide", "place_na",
             "symmetry_copies")
GLYCAN_MAX = 20                       # build_glycan: at most this many sugars in one go
BUILD_REFINE_A = 8.0                  # the zone refined after a building edit: residues within this of the new atoms


def glycan_info(eng: ZoneEngine, r: int, tree: str = "auto") -> dict:
    """{glycan: [residues: name, parent, link, depth, node], trees, expected: [next sugars (link, parent, atom)]} for the
    page's glycan line; {glycan: None} when r is not on a glycan (nor an Asn / Ser / Thr)."""
    from . import glycans
    from . import modelbuild as mb
    g = glycans.glycan(eng.T, r)
    if g is None:
        return dict(glycan=None)
    rows = glycans.describe(eng.T, g)
    try:
        names = glycans.trees_for(eng.T, g, tree)
    except ValueError:
        names = []
    node = glycans.place_on_tree(names[0], eng.T, g)["assign"] if names else {}
    for x in rows:
        x["node"] = node.get(x["residue"])
    try:
        exp = mb._tree_candidates(eng, r, tree)
    except ValueError:
        exp = []
    expected = [dict(parent=int(p), atom=a, sugar=s, link=glycans.short_name(s, a, str(eng.T.res_name[p])), where=w)
                for p, a, s, w, _o in exp]
    return dict(glycan=rows, root=int(g["root"]), trees=names, expected=expected)


def _glycan_build(eng: ZoneEngine, r: int, tree: str = "auto", most: int = GLYCAN_MAX) -> dict:
    """The tree followed sugar after sugar from residue r (modelbuild.next_sugar on the whole glycan) until the map
    supports no expected sugar: one build (one undo) of every sugar placed, as apply_build takes it; each sugar is fitted
    with the ones before it in place."""
    from . import modelbuild as mb
    from . import modelval as mv
    a0, r0 = eng.T.n, eng.nres
    moved: dict = {}
    built, stopped = [], None
    try:
        for _ in range(int(most)):
            try:
                d = mb.next_sugar(eng, r, tree, whole=True)
            except ValueError as e:
                stopped = str(e)
                break
            for a, pos in (d.get("start_moves") or {}).items():
                if int(a) < a0:                       # (an atom of a sugar of this build moves with it: it is in `new`)
                    moved.setdefault(int(a), eng.x[int(a)].copy())
                eng.x[int(a)] = pos
            eng.splice(eng.T.n, 0, d["new"])
            built.append(dict(d["sugar"], residue=int(d["residue"]), density=d["search"]["density"], what=d["what"]))
        m = eng.edited_model(np.float64)
        new = mv.subset(m, np.arange(a0, len(m)))
        moves = {a: eng.x[a].copy() for a in moved}
    finally:                                  # back to the model before, the build applied as one change by the caller
        if eng.T.n > a0:
            eng.splice(a0, eng.T.n - a0, mv.subset(eng.edited_model(np.float64), np.arange(0)))
        for a, x0 in moved.items():
            eng.x[a] = x0
    if not built:
        raise ValueError(stopped or "nothing to build")
    names = " ".join(b["name"] for b in built)
    return dict(a0=a0, n_old=0, new=new, residue=r0, residues=list(range(r0, r0 + len(built))), neighbours=[r],
                what=f"build glycan ({len(built)} sugars: {names})", start_moves=moves or None,
                search=dict(sugars=len(built), density=round(float(np.mean([b["density"] for b in built])), 2)),
                built=built, stopped=stopped)


def _side_chain_build(prj, eng: ZoneEngine, q: dict) -> dict:
    """build_side_chains: sidechains.build_side_chains on the edited model - the truncated residues of the zone around the
    chosen residue (scope zone, diameter_a) or of the whole model (scope all) - against the job's map, so the test is
    in-sample (the editor has no half maps); UNK / poly-Ala residues named by the sample's sequences. One splice over the
    residues from the first to the last one built. Refused when nothing passes the test (with the reasons)."""
    from . import modelgeom as mg
    from . import modelval as mv
    from . import sidechains as sc
    m = eng.edited_model(np.float64)
    residues = None
    scope = q.get("scope") or "zone"
    if scope == "residues":                     # exactly these residues
        residues = sorted({int(r) for r in (q.get("residues") or []) if 0 <= int(r) < eng.nres})
        if not residues:
            raise ValueError("choose residues first")
    elif scope != "all":
        if q.get("residue") is None:
            raise ValueError("choose a residue first (or build in the whole model)")
        if scope == "chain":                    # every residue of the chosen residue's chain
            from . import modeltools as mt
            residues = [int(r) for r in mt.chain_residues(eng, int(q["residue"]))]
        else:
            residues = [int(r) for r in eng.select([int(q["residue"])], None, float(q.get("diameter_a") or 10.0))["residues"]]
    smp = None
    try:
        from . import sample as sample_mod
        smp = sample_mod.read(prj)
    except Exception:                                   # noqa: BLE001 - a sample problem never stops an edit
        smp = None
    names = sc.identities(m, "", smp)
    out = sc.build_side_chains(m, _np(eng.vol), eng.apix, eng.origin, eng.res, map_weight=eng.weight, names=names,
                               residues=residues, device=eng.dev, log=eng.log, cdl=eng.cdl,
                               work_device=sc.WORK_DEVICE)      # (the editor's worker: the CPU, a whole model too)
    built = [t for t in out["table"] if t["status"] == "built"]
    where = {"chain": "in the chain", "residues": "in the selection"}.get(scope, "in the zone") if residues is not None else "in the model"
    if not out["table"]:
        raise ValueError(f"no truncated residue {where}")
    if not built:
        why = "; ".join(f"{k} {v}" for k, v in (out["summary"].get("reasons") or {}).items())
        raise ValueError(f"no side chain built: {len(out['table'])} truncated residues {where}, none passed the density test ({why})")
    r0 = mg.residues(m)
    ks = sorted(int(t["r"]) for t in built)
    r1 = mg.residues(out["model"])
    lo, hi = ks[0], ks[-1]
    new = mv.subset(out["model"], np.arange(r1["start"][lo], r1["end"][hi]))
    s = out["summary"]
    return dict(a0=int(r0["start"][lo]), n_old=int(r0["end"][hi] - r0["start"][lo]), new=new, residue=int(lo),
                what=f"build {len(built)} side chain{'s' if len(built) != 1 else ''} {where} (tested in the job's map)",
                side_chains=dict(summary={k: s.get(k) for k in ("candidates", "built", "kept_truncated", "not_buildable", "reasons",
                                                                 "q_before", "q_after", "test")},
                                 residues=[dict(chain=t["chain"], num=t["num"], residue=t["residue"], q_side=t["q_side"],
                                                q_expected=t["q_expected"]) for t in built]))


def _ref_model(prj, ref: str):
    """copy_from's reference: "" = the model being edited (a copy of another chain), else a model file (a project path
    or an absolute one)."""
    from . import modelval as mv
    if not ref:
        return None
    n = pathmap.native(ref)
    p = n if prj is None or os.path.isabs(n) else pathmap.join(prj.root, ref)    # (an absolute path, or no project: as given)
    if not os.path.isfile(p):
        raise ValueError(f"no model file {ref}")
    return mv.read_model(p)


def _build(prj, j, eng: ZoneEngine, op: str, q: dict) -> dict:
    """A building tool: the change applied (topology rebuilt), then a live refinement of its place that Accept keeps with
    it (one undo) and Reject takes back with it; deletions and added waters / ions are accepted at once."""
    from . import modelbuild as mb
    from . import modeltools as mt
    if eng.live is not None or eng.pending is not None or eng.build_open is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    t0 = time.perf_counter()
    r = None if q.get("residue") is None else int(q["residue"])
    if op in ("mutate", "add_residue", "delete_residue", "delete_side_chain", "cis_trans", "add_sugar", "next_sugar",
              "build_glycan") and r is None:
        raise ValueError("choose a residue first")
    if op == "mutate":
        d = mb.mutate(eng, r, q.get("to") or "ALA")
    elif op == "add_residue":                 # by_sequence: the type the sequence has there (seqview.end_type), else ALA
        to, why = q.get("to") or None, None
        if not to and q.get("by_sequence"):
            from . import seqview as sv
            to, why = sv.end_type(eng, prj, r, int(q.get("side") or 0) or mb.terminus(eng, r), q.get("fasta") or "")
        d = mb.add_terminal(eng, r, int(q.get("side") or 0), prior=q.get("prior") or None, side_type=q.get("side_type") or None,
                            ahead=bool(q.get("look")), to=to)
        if q.get("by_sequence"):
            d["typed"] = dict(type=to or "ALA", by_sequence=to is not None, why=why)
    elif op == "delete_residue":
        d = mb.delete_residue(eng, r)
    elif op == "delete_residues":             # a range (r1, r2 of one chain), a list (the page's selection) or chains
        if q.get("chains"):
            d = mb.delete_chains(eng, q["chains"])
        elif q.get("range"):
            d = mb.delete_residues(eng, mb.range_residues(eng, *[int(x) for x in q["range"][:2]]))
        else:
            d = mb.delete_residues(eng, [int(x) for x in q.get("residues") or []])
    elif op == "delete_side_chain":
        d = mb.delete_side_chain(eng, r)
    elif op == "cis_trans":
        d = mb.cis_trans(eng, r)
    elif op == "add_sugar":
        d = mb.add_sugar(eng, r, q.get("sugar") or "", q.get("atom") or "", tree=q.get("tree") or "auto")
    elif op == "next_sugar":
        d = mb.next_sugar(eng, r, q.get("tree") or "auto", whole=bool(q.get("whole")))
    elif op == "build_glycan":
        d = _glycan_build(eng, r, q.get("tree") or "auto", int(q.get("max") or GLYCAN_MAX))
    elif op == "build_side_chains":
        d = _side_chain_build(prj, eng, q)
    elif op == "relabel":                     # chain ID, numbering, occupancy, B of residues or chains (modelbuild.relabel)
        num = lambda k, t: None if q.get(k) in (None, "") else t(q[k])
        d = mb.relabel(eng, residues=q.get("residues"), chains=q.get("chains"), chain=q.get("chain") or None,
                       offset=num("offset", int), start=num("start", int), occ=num("occ", float), b=num("b", float))
    elif op == "shift_register":              # the stretch retyped by the chain's sequence `shift` on (modelbuild.shift_register)
        d = mb.shift_register(eng, q.get("residues") or [], int(q.get("shift") or 0))
    elif op == "copy_from":                   # residues from a reference model / another chain (modelstretch.copy_from)
        from . import modelstretch as ms
        ref = _ref_model(prj, q.get("ref") or "")
        d = ms.copy_from(eng, ref, str(q["ref_chain"]), str(q["chain"]), int(q["lo"]), int(q["hi"]), q.get("mode") or "missing")
    elif op == "place_fragment":              # an ideal helix / strand into the density at a point (modelstretch)
        from . import modelstretch as ms
        p = eng._from_vox(q["point"]) if q.get("vox", True) else np.asarray(q["point"], np.float64)
        d = ms.place_fragment(eng, p, None if q.get("n") in (None, "", 0) else int(q["n"]), q.get("kind") or "helix",
                              q.get("chain") or None, other=bool(q.get("other")))
    elif op == "place_ligand":                # any chemical (CCD code / file) placed into density (modelligand)
        from . import modelligand as ml
        p = None if q.get("point") is None else (eng._from_vox(q["point"]) if q.get("vox", True) else np.asarray(q["point"], np.float64))
        T = ml.template(prj, q.get("code") or "", q.get("path") or "", q.get("name") or "", log=eng.log,
                        smiles=q.get("smiles") or "")
        lk = q.get("link") or None                 # [residue, its atom, the molecule's atom]: a covalent bond
        if p is None and not lk:
            raise ValueError("a point (the view's centre) or a residue atom to bond to")
        d = ml.place(eng, T, p, int(q.get("index") or 0), q.get("chain") or None, link=lk)
    elif op == "add_nucleotide":              # a nucleotide at an RNA / DNA chain end (modelna)
        from . import modelna as mna
        if r is None:
            raise ValueError("choose a nucleotide at a chain end first")
        d = mna.add_nucleotide(eng, r, q.get("to") or "A", int(q.get("side") or 0))
    elif op == "place_na":                    # an ideal A-RNA / B-DNA strand or duplex into density (modelna)
        from . import modelna as mna
        p = eng._from_vox(q["point"]) if q.get("vox", True) else np.asarray(q["point"], np.float64)
        d = mna.place_na(eng, p, q.get("sequence") or "", q.get("kind") or "rna", bool(q.get("duplex")), q.get("chain") or None)
    elif op == "replace_residues":            # residues replaced by one polymer-linking CCD residue (modelligand)
        from . import modelligand as ml
        rr = [int(x) for x in q.get("residues") or []]
        if not rr:
            raise ValueError("choose a residue or a range first")
        T = ml.template(prj, q.get("code") or "", q.get("path") or "", q.get("name") or "", log=eng.log)
        d = ml.replace_residues(eng, min(rr), max(rr), T)
    elif op == "close_stretch":               # residues rebuilt between held anchors, links not needed (modelstretch)
        from . import modelstretch as ms
        rr = [int(x) for x in q.get("residues") or []]
        d = ms.close_stretch(eng, min(rr), max(rr))
    elif op == "apply_thread":                # a fragment given the sequence's types from an offset (modelstretch)
        from . import modelstretch as ms
        d = ms.apply_thread(eng, q.get("residues") or [], q["sequence"], int(q["offset"]), q.get("chain") or None)
    elif op == "symmetry_copies":             # chains copied by the symmetry the user states (modelstretch)
        from . import modelstretch as ms
        chs = q.get("chains") or ([] if r is None else [str(eng.model.chain[eng.res_start[r]])])
        cen = q.get("centre")
        if cen is not None and q.get("vox", True):
            cen = eng._from_vox(cen)
        d = ms.symmetry_copies(eng, chs, q.get("symmetry") or "C1", float(q.get("rise") or 0), float(q.get("twist") or 0),
                               int(q.get("copies") or 0), cen)
    elif op == "add_waters":
        pts = [eng._from_vox(p) for p in q["points"]] if q.get("vox", True) else q["points"]
        d = mb.add_atoms(eng, "HOH", pts)
        placed_at = [np.asarray(p, np.float64).round(3).tolist() for p in pts]
    else:                                     # place_atom: a water or an ion at a point (the view's centre), snapped to a peak
        p = eng._from_vox(q["point"]) if q.get("vox", True) else np.asarray(q["point"], np.float64)
        if q.get("snap", True):                # the highest peak nearby that a water / ion can sit on (not an atom's own)
            p = mb.place_site(eng, p, q.get("kind") or "HOH")
        d = mb.add_atoms(eng, q.get("kind") or "HOH", [p])
        placed_at = [np.asarray(p, np.float64).round(3).tolist()]
    t_build = time.perf_counter() - t0
    now = op in ("delete_residue", "delete_residues", "delete_side_chain", "add_waters", "place_atom", "build_side_chains", "relabel",
                 "shift_register", "apply_thread", "symmetry_copies")
    remap = None                              # residues with conformers kept aside: relabelled with them (one edit); a mutation
    if op not in ("delete_residue", "delete_residues") and int(d["n_old"]):     # to another type drops them (they belong
        sr = eng.split_residues(np.arange(int(d["a0"]), int(d["a0"]) + int(d["n_old"])))   # to the old one); anything else
        if sr and op == "relabel":                                               # that keeps the residue's atoms is refused
            remap = eng.parked_keys_after(int(d["a0"]), int(d["n_old"]), d["new"])
        elif sr and not (op == "mutate" and str(q.get("to") or "").upper() != str(eng.T.res_name[sr[0]])):
            k = eng._res_key(sr[0])
            raise ValueError(f"{k[2]} {k[0]} {k[1]} has two conformers (A / B): Merge them first (Side chain > Merge)"
                             + (f", and {len(sr) - 1} more" if len(sr) > 1 else ""))
    info = eng.apply_build(d["a0"], d["n_old"], d["new"], d["what"], accept=now, omega=d.get("omega"))
    if remap:
        eng.parked_relabel(remap)
    if op == "relabel" and getattr(eng.model, "links", None):   # the bonds' atom keys follow the new chain / numbers
        eng.links_follow(int(d["a0"]), d["new"])
    t_topo = time.perf_counter() - t0 - t_build
    out = dict(what=d["what"], **eng.trace_out(), changed=info["changed"].tolist(), search=d.get("search"),
               seconds_build=round(t_build, 3), seconds_topology=round(t_topo, 3))
    for k in ("sugar", "candidates", "trees", "support", "built", "stopped", "side_chains", "deleted", "relabelled",
              "superpose", "residues", "typed"):
        if d.get(k) is not None:
            out[k] = d[k]
    if d.get("residue") is not None:
        out["residue"] = int(d["residue"])
    if op in ("add_waters", "place_atom"):    # (A, the frame of find_waters' site points: the page's Find waters list follows)
        out["placed"] = placed_at
    if now:
        try:
            out.update(eng.where())
            out["seconds"] = round(time.perf_counter() - t0, 3)
            return _checked(eng, out, "build")
        finally:                              # (after _checked: state.json keeps the fix queue's moves of this edit)
            if j is not None:
                save_state(j, eng, autosaved=out)
    try:                                     # the place refined: a live refinement from the built start
        rn = int(d["residue"])
        new_atoms = np.flatnonzero(eng.T.atom_res == rn)
        if op in ("mutate", "add_residue") and str(eng.T.res_name[rn]) not in ("ALA", "GLY"):   # (a typed new residue too)
            try:
                z, xs, note = mt.rotamer_start(eng, rn, "best")
                z = eng.zone_of([rn] + [x for x in (rn - 1, rn + 1) if 0 <= x < eng.nres])
            except (ValueError, KeyError, IndexError):
                xs, note = None, None
                z = eng.zone_of([rn])
        else:
            xs, note = None, None
            if d.get("residues"):                 # several residues built (a glycan): all of them
                new_atoms = np.flatnonzero(np.isin(eng.T.atom_res, d["residues"]))
            if d.get("start_moves"):              # a parent atom turned to carry the sugar (O6 / Ser OG): the start has it
                xs = eng.x.copy()
                for a, pos in d["start_moves"].items():
                    xs[int(a)] = pos
            near = eng._near_points(eng.x[new_atoms], BUILD_REFINE_A / 2)
            rr = set(np.unique(eng.T.atom_res[near]).tolist()) | {rn} | set(int(x) for x in d.get("neighbours") or [])
            z = eng.zone_of(sorted(rr))
        lv = eng.live_start(z=z, x_start=xs, weight=q.get("weight"), what=op.replace("_", " "), note=note)
    except Exception:
        eng.reject()
        raise
    out.update(lv)
    out.update(eng.where())
    out.pop("changed", None)                  # the problems are checked again when the edit is accepted
    out["seconds"] = round(time.perf_counter() - t0, 3)
    return out


# ------------------------------------------------------------------------------------------------- disulfides
SS_OPS = ("ss_partners", "ss_form", "ss_break")
SS_NEAR_CB_A = 7.0                    # ss_partners: cysteines with CB - CB this near are listed (reachable or not, with why)


def _map_rmsd(eng) -> float:
    if getattr(eng, "_vol_rmsd", None) is None:
        eng._vol_rmsd = float(_np(eng.vol).std()) or 1.0
    return eng._vol_rmsd


def ss_partners(eng, r: int) -> dict:
    """The disulfide partners of cysteine r: its partner now (bonded), and every cysteine whose CB is within SS_NEAR_CB_A,
    nearest first, each with SG - SG now, CB - CB, whether the two can reach a disulfide (disulfide.reach: both chi1 turned,
    CA / CB held) and the map at the SG positions that close it (rmsd units: SG a, midpoint, SG b)."""
    from . import disulfide as ds
    from .modeltools import residue_keys
    r = int(r)
    if not 0 <= r < eng.nres:
        raise ValueError("choose a residue first")
    keys = residue_keys(eng.model)
    k = str(keys[r])
    m = eng.edited_model(np.float64)
    C = ds.cysteines(m)
    name = f"{eng.T.res_name[r]} {k}"
    if k not in C:
        raise ValueError(f"{name} is not a cysteine with CB and SG atoms")
    bonded = {a: b for p in eng.T.ss for a, b in (p, p[::-1])}
    idx = {str(kk): i for i, kk in enumerate(keys)}
    x = np.asarray(eng.x, np.float64)
    out = []
    for o, c in C.items():
        if o == k:
            continue
        cb = float(np.linalg.norm(x[C[k]["CB"]] - x[c["CB"]]))
        if cb > SS_NEAR_CB_A:
            continue
        rc = ds.reach(x, C[k], c)
        e = dict(r=int(idx[o]), key=o, name=f"{eng.T.res_name[idx[o]]} {o}", sg=round(float(np.linalg.norm(x[C[k]["SG"]] - x[c["SG"]])), 2),
                 cb=round(cb, 2), ok=bool(rc["ok"]), reach=None if rc["d"] is None else round(rc["d"], 2),
                 bonded_to=bonded.get(o), bonded=bonded.get(k) == o)
        if not rc["ok"]:
            e["why"] = (f"CB-CB {cb:.1f} Å: too far for a disulfide" if cb > ds.OPEN_CB_A else
                        f"no χ1 pair closes it (best SG-SG {rc['d']:.2f} Å, CB-SG-SG {rc['a1']:.0f}° / {rc['a2']:.0f}°)")
        elif rc["sg_a"] is not None:
            e["density"] = ds.evidence(_np(eng.vol), eng.apix, eng.origin,
                                       np.stack([rc["sg_a"], (rc["sg_a"] + rc["sg_b"]) / 2, rc["sg_b"]]), _map_rmsd(eng))
        out.append(e)
    out.sort(key=lambda e: (not e["bonded"], not e["ok"], e["cb"]))
    return dict(residue=r, key=k, name=name, bonded=bonded.get(k), bonded_r=idx.get(bonded.get(k)) if bonded.get(k) else None,
                partners=out, pairs=len(eng.T.ss))


def _ss_zone(eng, rs_) -> dict:
    """The two cysteines and their sequence neighbours (same chain), refined together."""
    from .modeltools import bonded_next
    rr = set(int(r) for r in rs_)
    for r in list(rr):
        if r > 0 and bonded_next(eng, r - 1):
            rr.add(r - 1)
        if bonded_next(eng, r):
            rr.add(r + 1)
    return eng.zone_of(sorted(rr))


def _disulfide(eng, op: str, q: dict) -> dict:
    """ss_partners {residue}; ss_form {residue, partner (a residue; default its nearest reachable free cysteine)}: the pair
    added to the model's disulfides, the SG atoms put where both chi1 close it (disulfide.reach), then a live refinement of
    the two and their neighbours that Accept keeps with the bond (one undo) and Reject takes back with it; ss_break
    {residue}: its disulfide taken out of the list, then the same refinement (the SG atoms move apart under the contacts).
    Refused: a residue that is not a cysteine, one already bonded (Form), a pair whose geometry cannot reach a disulfide."""
    from . import disulfide as ds
    if op == "ss_partners":
        return ss_partners(eng, int(q["residue"]) if q.get("residue") is not None else -1)
    if eng.live is not None or eng.pending is not None or eng.build_open is not None:
        raise ValueError("a refinement is running: accept or reject it first")
    if q.get("residue") is None:
        raise ValueError("choose a cysteine first")
    t0 = time.perf_counter()
    info = ss_partners(eng, int(q["residue"]))
    k, cur = info["key"], eng.ss_pairs()
    if op == "ss_form":
        if info["bonded"]:
            raise ValueError(f"{info['name']} is already bonded to {info['bonded']}: break that disulfide first")
        cand = [e for e in info["partners"] if e["ok"] and not e["bonded_to"]]
        if q.get("partner") is not None:
            want = int(q["partner"])
            e = next((x for x in info["partners"] if x["r"] == want), None)
            if e is None:
                raise ValueError(f"residue {want} is not a cysteine within {SS_NEAR_CB_A:g} Å (CB-CB) of {info['name']}")
            if e["bonded_to"]:
                raise ValueError(f"{e['name']} is bonded to {e['bonded_to']}: break that disulfide first")
            if not e["ok"]:
                raise ValueError(f"{info['name']} and {e['name']} cannot make a disulfide here: {e.get('why', '')}")
        elif cand:
            e = cand[0]
        else:
            raise ValueError(f"no free cysteine can reach {info['name']} (CB-CB ≤ {ds.OPEN_CB_A:g} Å with both χ1 closing it)")
        pair = ds.pair_key(k, e["key"])
        p = dict(kind="ss", op="form", before=cur, after=ds.pairs_of(cur + [pair]), pair=pair,
                 what=f"form disulfide {pair[0]} – {pair[1]}", map=eng.map_tag())
        m = eng.edited_model(np.float64)
        C = ds.cysteines(m)
        rc = ds.reach(eng.x, C[k], C[e["key"]])
        xs = eng.x.copy()
        xs[C[k]["SG"]], xs[C[e["key"]]["SG"]] = rc["sg_a"], rc["sg_b"]
        partner = e
    else:
        if not info["bonded"]:
            raise ValueError(f"{info['name']} has no disulfide to break")
        pair = ds.pair_key(k, info["bonded"])
        p = dict(kind="ss", op="break", before=cur, after=[x for x in cur if tuple(x) != pair], pair=pair,
                 what=f"break disulfide {pair[0]} – {pair[1]}", map=eng.map_tag())
        xs, partner = None, next((x for x in info["partners"] if x["key"] == info["bonded"]), None)
    eng._do(p, "after")
    eng.build_open = p
    try:
        z = _ss_zone(eng, eng.ss_residues([pair]))
        lv = eng.live_start(z=z, x_start=xs, weight=q.get("weight"), what=p["what"])
    except Exception:
        eng.reject()
        raise
    out = dict(lv, **eng.where())
    out.update(what=p["what"], pair=list(pair), partner=partner, **eng.trace_out(), seconds=round(time.perf_counter() - t0, 3))
    return out


# ------------------------------------------------------------------------------------------------- versions
AUTO_EVERY = 1                        # an automatic version every this many accepted edits (every edit)
AUTO_S = 600.0                        # ... or after this long with at least one edit since the last one
AUTO_KEEP = 50                        # automatic versions kept (the oldest unreferenced ones deleted)
AUTOSAVE = ("current.cif", "current.pdb")   # the edited model as it is now, rewritten after every change (autosave)


def _vdir(eng) -> str:
    d = os.path.join(getattr(eng, "edit_path", None) or ".", "versions")
    os.makedirs(d, exist_ok=True)
    return d


def list_versions(eng) -> list:
    f = os.path.join(_vdir(eng), "index.json")
    if not os.path.exists(f):
        return []
    try:
        with open(f, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return []


def _write_index(eng, L: list):
    f = os.path.join(_vdir(eng), "index.json")
    tmp = f"{f}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(L, fh)
    pathmap.replace(tmp, f)


def _referenced(eng) -> set:
    out = set()

    def walk(p):
        if p.get("kind") == "restore":
            out.update({os.path.basename(p["before"]), os.path.basename(p["after"])})
        for q in p.get("parts", []):
            walk(q)
    for p in eng.history + eng.future:
        walk(p)
    return out


def save_version(eng, name: str = "", auto: bool = False, quiet_stats: bool = False) -> dict:
    """The present model saved as a version (versions/vK.npz, exact arrays) with its numbers (modelstats.live)."""
    L = list_versions(eng)
    k = 1 + max([v["id"] for v in L] or [0])
    fn = f"v{k}.npz"
    save_model(os.path.join(_vdir(eng), fn), eng.edited_model(np.float64))
    _save_parked(os.path.join(_vdir(eng), fn), eng)
    stats = None
    if not quiet_stats:
        try:
            from . import modelstats as ms
            stats = ms.live(eng)["model"]
        except Exception as e:               # noqa: BLE001 - a version without numbers is still a version
            eng.log(f"[zone] the version's numbers: {type(e).__name__}: {e}")
    v = dict(id=k, name=name or (f"auto {k}" if auto else f"version {k}"), time=time.time(), edits=eng.edit_count(),
             atoms=int(eng.T.n), auto=bool(auto), file=fn, stats=stats, last=eng.history[-1].get("what", "") if eng.history else "")
    L.append(v)
    autos = [x for x in L if x.get("auto")]
    if len(autos) > AUTO_KEEP:
        ref = _referenced(eng)
        for x in autos[:len(autos) - AUTO_KEEP]:
            if x["file"] not in ref:
                L.remove(x)
                try:
                    os.remove(os.path.join(_vdir(eng), x["file"]))
                except OSError:
                    pass
    _write_index(eng, L)
    eng._last_version = (time.time(), _changes(eng))
    return v


def _changes(eng) -> int:
    """Rises with every accept, undo and redo: len(history) stops at MAX_HISTORY (_fold) and an undo + a new accept
    gave it back its old value, so no version was made again."""
    return eng.edit_count() + 2 * int(getattr(eng, "undos", 0) or 0)


def auto_version(eng):
    """A version every AUTO_EVERY accepted edits or AUTO_S seconds (with edits since the last)."""
    t, n = getattr(eng, "_last_version", None) or (getattr(eng, "_opened", time.time()), 0)
    k = _changes(eng)
    if k == n:
        return None
    if k - n >= AUTO_EVERY or (time.time() - t >= AUTO_S):
        return save_version(eng, auto=True)
    return None


def restore_version(eng, vid: int) -> dict:
    """The model of a version back, as one edit (undo returns to the model before it)."""
    L = list_versions(eng)
    v = next((x for x in L if x["id"] == vid), None)
    if v is None:
        raise ValueError(f"no version {vid}")
    after = os.path.join(_vdir(eng), v["file"])
    if not os.path.exists(after):
        raise ValueError(f"version {vid}'s file is missing")
    # the model before this restore, in a file of its own: named by the versions' next number alone, two restores with
    # no version saved between them (a restore saves none) wrote one file, and the undo of the first returned the
    # model before the second
    import re
    pre = [int(m_.group(1)) for m_ in (re.fullmatch(r"pre(\d+)\.npz", f) for f in os.listdir(_vdir(eng))) if m_]
    k = 1 + max([x["id"] for x in L] + pre or [0])
    before_fn = f"pre{k}.npz"
    before = os.path.join(_vdir(eng), before_fn)
    save_model(before, eng.edited_model(np.float64))
    _save_parked(before, eng)
    p = dict(kind="restore", before=before, after=after, what=f"restore {v['name']}")
    info = eng._do(p, "after")
    eng.history.append(p)
    eng._revision_serial += 1
    eng.future.clear()
    out = dict(eng.where(), **eng.trace_out(), restored=v)
    if eng.checks is not None:                # made again for the restored model by set_model (the editing worker: on
                                              # its re-check thread, the answer carries `checking`: modelzone._checked)
        out["problems"] = dict(eng.checks.table(), residues=list(range(eng.nres)))
    return out


def rama_now(eng) -> dict:
    """phi, psi and Ramachandran class (modelgeom: 2 favoured, 1 allowed, 0 outlier, -1 not rated) of every residue of
    the model as edited now; kept until the coordinates change."""
    from . import modelgeom as mg
    C = getattr(eng, "_rama_now", None)
    key = (eng.topo, len(eng.history), len(eng.future), float(np.asarray(eng.x).sum()))
    if C is not None and C[0] == key:
        return C[1]
    m = eng.edited_model()
    r = mg.residues(m)
    bb = mg.backbone(m, r)
    nxt = np.where(bb["next_bonded"], np.append(r["name"][1:], ""), "")
    rc = mg.rama_class(r["name"], nxt, np.r_[np.nan, bb["omega"][:-1]])
    rama = mg.rama_lookup(rc, bb["phi"], bb["psi"])
    rama[r["kind"] != "protein"] = -1
    rnd = lambda a: [None if not np.isfinite(v) else round(float(v), 1) for v in a]   # noqa: E731
    out = dict(phi=rnd(bb["phi"]), psi=rnd(bb["psi"]), rama=[int(v) for v in rama], rama_class=[str(c) for c in rc])
    eng._rama_now = (key, out)
    return out


def domains_now(eng) -> dict:
    """Each residue's structural domain (modelmorph.chain_domains: the C-alpha contact graph of its own chain cut where
    the modularity is highest; a chain without a clear cut is one domain): labels per residue, -1 without a C-alpha.
    Computed once per topology (domains do not follow small edits)."""
    from . import modelmorph
    C = getattr(eng, "_domains", None)
    if C is not None and C[0] == eng.topo:
        return C[1]
    from . import modelgeom as mg
    m = eng.model
    nm = np.asarray(m.name).astype(str)
    kind = mg.residues(m)["kind"]
    ca_atoms = np.flatnonzero(nm == "CA")
    ca_atoms = ca_atoms[kind[eng.T.atom_res[ca_atoms]] == "protein"]     # (an ion named CA is no C-alpha)
    res_of = eng.T.atom_res[ca_atoms]
    first = np.unique(res_of, return_index=True)[1]
    ca_atoms, res_of = ca_atoms[first], res_of[first]
    chain = np.asarray(m.chain).astype(str)[ca_atoms]
    lab = modelmorph.chain_domains(np.asarray(eng.x, np.float64)[ca_atoms], chain)
    out = np.full(eng.nres, -1, int)
    out[res_of] = lab
    d = dict(label=out.tolist(), n=int(lab.max() + 1) if len(lab) else 0)
    eng._domains = (eng.topo, d)
    return d


def restore_residues(eng, vid: int, residues) -> dict:
    """These residues' coordinates (and B) put back as a version had them, as one accepted edit (Exemplar's whole-model
    runs: "keep, but restore my fixes"). Residue by residue: one is put back only when the version has the same atoms
    (chain:number:residue:atom, each once); a residue under another name or with other atoms keeps what it has now
    (listed in `kept`), as does the rest of the model."""
    if eng.pending is not None or eng.live is not None or eng.build_open is not None:
        raise ValueError("accept or reject the open edit first")
    v = next((x for x in list_versions(eng) if x["id"] == int(vid)), None)
    if v is None:
        raise ValueError(f"no version {vid}")
    path = os.path.join(_vdir(eng), v["file"])
    if not os.path.exists(path):
        raise ValueError(f"version {vid}'s file is missing")
    return take_residues(eng, load_model(path), residues, lambda n: f"restore {n} residue{'s' if n != 1 else ''} from {v['name']}",
                         none="none of these residues has the same atoms in that version")


def atom_keys(mm) -> np.ndarray:
    """chain:number:residue:atom of every atom of a model (the key take_residues pairs atoms by)."""
    s = lambda a: np.char.strip(np.asarray(a).astype(str))
    return np.char.add(np.char.add(np.char.add(s(mm.chain), ":"), s(mm.resseq)),
                       np.char.add(np.char.add(":", s(mm.resname)), np.char.add(":", s(mm.name))))


def take_residues(eng, m, residues, what, none: str = "none of these residues has the same atoms in that model") -> dict:
    """These residues' coordinates (and B) taken from model m (another version, a job's refined model), as one accepted
    edit. Residue by residue: one is taken only when m has the same atoms (chain:number:residue:atom, each once); a
    residue under another name or with other atoms keeps what it has now (listed in `kept`), as does the rest of the
    model. what: the edit's name, or a function of the number of residues taken."""
    if eng.pending is not None or eng.live is not None or eng.build_open is not None:
        raise ValueError("accept or reject the open edit first")
    kl = atom_keys(m).tolist()
    kv = {k: i for i, k in enumerate(kl)}
    vres = {}                                  # m's atom count per residue (chain:number:residue)
    for k in kl:
        r_ = k.rsplit(":", 1)[0]
        vres[r_] = vres.get(r_, 0) + 1
    rr = np.unique(np.asarray(list(residues), np.int64))
    rr = rr[(rr >= 0) & (rr < eng.nres)]
    kc_all = atom_keys(eng.model)
    pairs, kept = [], []
    for r in rr.tolist():
        atoms = np.flatnonzero(eng.T.atom_res == r)
        kc = kc_all[atoms].tolist()
        rk = kc[0].rsplit(":", 1)[0] if kc else ""
        if not kc or len(set(kc)) != len(kc) or vres.get(rk) != len(kc) or any(k not in kv for k in kc):
            kept.append(int(r))
            continue
        pairs += [(a, kv[k]) for a, k in zip(atoms.tolist(), kc)]
    if not pairs:
        raise ValueError(none)
    ia = np.asarray([a for a, _ in pairs], np.int64)
    iv = np.asarray([b for _, b in pairs], np.int64)
    xv = np.asarray(m.xyz, np.float64)[iv]
    bv = np.asarray(m.b, np.float64)[iv]
    moved = np.abs(xv - eng.x[ia]).max(1) > 1e-6
    if not moved.any() and np.allclose(bv, eng.b[ia]):
        return dict(eng.where(), atoms=[], xyz=[], changed=[], restored=0, entry=False, kept=kept, what="")
    n = len(rr) - len(kept)
    p = dict(atoms=ia, before=eng.x[ia].copy(), after=xv, b_before=eng.b[ia].copy(), b_after=bv,
             what=what(n) if callable(what) else str(what), map=eng.map_tag())
    eng._apply(p, "after")
    eng.history.append(p)
    eng._fold()
    eng.future.clear()
    return dict(eng.where(), atoms=ia.tolist(), xyz=eng._vox(xv), changed=ia.tolist(), restored=int(moved.sum()),
                entry=True, kept=kept, what=p["what"])


def _handle(prj, j, eng: ZoneEngine, op: str, q: dict) -> dict:
    from . import modeltools as mt
    if op == "info":
        return dict(info=dict(route_info(eng), weight=eng.weight, resolution=eng.res, atoms=eng.T.n, target=eng.target))
    if op == "set_map":                        # refine against another map (the Maps panel's target): an undoable edit
        out = target_entry(prj, j, eng, q.get("key") or "job", float(q.get("b") or 0.0))
        if out["entry"]:
            save_state(j, eng)
        return out
    # ---------------------------------------------------------------- a refinement that keeps running
    if op == "live_start":                     # refine (sphere / residues / chain); regularize = map weight 0
        w = 0.0 if q.get("regularize") else q.get("weight")
        return eng.live_start(z=_zone_of(eng, q), weight=w, rotamers=bool(q.get("rotamers")),
                              what="regularize" if q.get("regularize") else {"chain": "chain refine", "all": "refine all"}.get(q.get("scope"), "refine"))
    if op == "live_frame":
        return eng.live_frame(int(q.get("since") or 0), int(q.get("nsince") or 0), q.get("target"), str(q.get("fmt") or ""))
    if op == "live_grab":
        eng._live().grab(int(q["atom"]), q.get("target"), float(q.get("strength", 1.0)))
        return eng.live_frame(int(q.get("since") or 0), int(q.get("nsince") or 0))
    if op == "live_release":
        eng._live().release()
        return eng.live_frame(int(q.get("since") or 0), int(q.get("nsince") or 0))
    if op == "live_weight":
        eng._live().set_weight(float(q["weight"]))
        return eng.live_frame(int(q.get("since") or 0), int(q.get("nsince") or 0))
    # ---------------------------------------------------------------- tools: a live refinement from a moved start, or a proposal
    if op in ("pepflip", "backrub", "rotamer") and eng.live is not None and q.get("inside"):
        return _inside_live(eng, op, int(q["residue"]), q.get("index", "best"))
    if op in ("pepflip", "backrub", "rotamer"):
        if eng.live is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        r = int(q["residue"])
        if op == "pepflip":
            z, xs, note = mt.pepflip_start(eng, r)
        elif op == "backrub":
            z, xs, note = mt.backrub_start(eng, r)
        else:
            z, xs, note = mt.rotamer_start(eng, r, q.get("index", "best"))
        out = eng.live_start(z=z, x_start=xs, weight=q.get("weight"), what=op if op != "rotamer" else "rotamer", note=note)
        return out
    if op == "rebuild":                        # the residue +- 2 (or residues [first, last]) rebuilt with its ends held
        from . import modelrebuild as rb       # (modelrebuild): candidate `index` started as a live refinement
        if eng.live is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        r = q.get("residue")
        z, xs, note = rb.rebuild_start(eng, None if r is None else int(r), q.get("residues"), q.get("index", "best"), log=eng.log)
        return eng.live_start(z=z, x_start=xs, weight=q.get("weight"), what="rebuild", note=note)
    if op == "swing":                          # a chain end turned about its anchor's CA over all orientations (modelswing):
        from . import modelswing               # candidate `index` placed and mended by a flexible fit (mend flex / refine / none)
        r = q.get("residue")
        return modelswing.start(eng, None if r is None else int(r), q.get("residues"), q.get("index", "best"),
                                int(q.get("hinge") or 0), q.get("weight"), str(q.get("mend") or "flex"), bool(q.get("rotamers")))
    if op == "rotamers":                       # the residue's library rotamers, scored (rotamer cycling); on a running
        r = int(q["residue"])                  # refinement's atoms. None to choose (Gly, Ala, Pro, a modified residue
        why = mt.no_rotamers(eng, r)           # or ligand): an empty list and why, not an error - Exemplar's Residue panel
        if why:                                # asks for the residue it showed, and a Modify / mutate just before the
            if getattr(eng, "_rotamers", None) is not None and eng._rotamers[0] == r:      # answer changed it
                eng._rotamers = None           # (the options made before the change: op rotamer would build them)
            return dict(residue=r, name=str(eng.T.res_name[r]), options=[], current=None, note=why)
        return mt.rotamer_options(eng, r, current_x(eng) if eng.live is not None else None)
    if op == "rigid":
        if eng.live is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        return mt.rigid_fit(eng, _zone_of(eng, q), q.get("weight"))
    if op == "torsions":                       # the residue's torsions a hand can turn (chi, a ligand's rotatable bonds)
        out = mt.torsions(eng, int(q["residue"]))
        out["torsions"] = [{k: v for k, v in t.items() if k != "_mv"} for t in out["torsions"]]
        return out
    if op in ("torsion_set", "move_zone"):     # hand edits: a proposal (no refinement), replaced by the next while dragging
        if eng.live is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        if eng.pending is not None and not eng.pending.get("hand"):
            raise ValueError("a proposal is open: accept or reject it first")
        old, eng.pending = eng.pending, None             # (an open hand proposal is replaced - kept when this one fails)
        try:
            if op == "torsion_set":
                out = mt.set_torsion(eng, int(q["residue"]), str(q["name"]), float(q["angle"]), bool(q.get("numbers", True)))
            else:
                out = mt.move_zone(eng, _zone_of(eng, q), eng._from_vox(q["from"]), eng._from_vox(q["to"]), q.get("mode") or "shift",
                                   bool(q.get("numbers", True)))
        except Exception:
            eng.pending = old
            raise
        eng.pending["hand"] = True
        return out
    if op == "flex_start":                     # flexible fit (modelflex): blurred maps coarse to fine, elastic network, H-bonds
        from . import modelflex
        return modelflex.start(eng, _zone_of(eng, q), q.get("weight"), bool(q.get("rotamers")), q.get("rigid", "auto"))
    if op == "checked":                        # an edit's re-check (modelrecheck; serve waits for it first): the problems
        R = getattr(eng, "rechecks", None)     # near it, the fix queue's moves, the counts
        if R is None:
            return dict(gen=0, checking=False)
        return R.result(q.get("since"))
    if op == "problems":                       # the list of problems (made the first time: every residue checked)
        from . import modelstats as ms
        if eng.checks is None:
            t0 = time.perf_counter()
            ms.ensure(eng, cc=False)            # (one Checks, whichever thread asks first: a live refinement's too)
            out = eng.checks.table()
            out["seconds"] = round(time.perf_counter() - t0, 2)
            return dict(out, checking=ms.checking(eng))
        return dict(eng.checks.table(), checking=ms.checking(eng))   # (checking: an edit's re-check still runs)
    # ---------------------------------------------------------------- proposals, accept / reject, history
    if op == "anneal":
        return eng.anneal(q.get("residues") or (), q.get("atom"), float(q.get("diameter_a", 10.0)), q.get("weight"),
                          bool(q.get("rotamers")), bool(q.get("adp")), int(q.get("steps", 300)), float(q.get("temperature", 3.0)))
    if op == "refine":
        return eng.refine(q.get("residues") or (), q.get("atom"), float(q.get("diameter_a", 10.0)), q.get("weight"),
                          bool(q.get("rotamers")), bool(q.get("adp")))
    if op in ("accept", "undo", "redo"):
        was_open = eng.pending is not None or eng.live is not None or eng.build_open is not None
        out = getattr(eng, op)()
        if op == "undo" and was_open:          # (undo of an open edit is its reject: no history entry moved)
            op = "reject"
        return persist(j, eng, out, op)
    if op == "reject":
        return eng.reject()
    if op in ("alt_split", "alt_swap", "alt_merge"):   # alternate conformers: split a residue into A / B, swap the edited one,
        r = int(q["residue"])                          # merge back to one
        out = (eng.alt_split(r, float(q.get("occupancy", 0.5))) if op == "alt_split" else eng.alt_swap(r) if op == "alt_swap"
               else eng.alt_merge(r))
        out["changed"] = list(out["atoms"])
        try:
            return _checked(eng, out, "build")
        finally:
            save_state(j, eng, autosaved=out)
    if op in ("link_add", "link_remove"):      # a bond between any two atoms (covale / metalc), taken out again
        out = eng.link_add(int(q["a"]), int(q["b"]), q.get("kind") or "auto") if op == "link_add" else eng.link_remove(int(q["index"]))
        try:
            return _checked(eng, out, "build")
        finally:
            save_state(j, eng, autosaved=out)
    if op == "links":
        return dict(links=eng.links_now())
    if op in ("contacts_near", "clashscore", "write_hydrogens"):   # all-atom contacts and hydrogens (modelh)
        from . import modelh
        from .ligandreport import ccd_file
        fetch = op != "contacts_near"            # (around the centre, often: only the project's CCD files)
        ccd = (lambda name: ccd_file(prj, name, fetch=fetch, log=lambda *_: None)) if prj is not None else None
        if op == "contacts_near":
            return modelh.editor_near(eng, q["centre"], float(q.get("radius", 10.0)), ccd)
        if op == "clashscore":
            return modelh.editor_clashscore(eng, ccd)
        path = os.path.join(edit_dir(j), "current_h.cif")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        mh = modelh.write_with_hydrogens(eng.written_model(), path + ".part.cif", ccd)
        pathmap.replace(path + ".part.cif", path)
        return dict(path=pathmap.rel(path, prj.root) if prj is not None else path, atoms=int(len(mh)),
                    hydrogens=int((np.asarray(mh.element).astype(str) == "H").sum()))
    if op == "alternates":                     # a residue's conformers, and the ones kept aside placed for drawing
        r = int(q["residue"])
        return dict(alternates=eng.alternates(r), ghost=eng.alt_ghost(r))
    if op == "pin":
        a = int(q["atom"])
        if q.get("on", a not in eng.pins):
            eng.pins.add(a)
        else:
            eng.pins.discard(a)
        save_state(j, eng)
        return eng.where()
    if op == "unpin_all":
        eng.pins.clear()
        save_state(j, eng)
        return eng.where()
    if op == "tug_start":
        return eng.tug_start(int(q["atom"]), float(q.get("diameter_a", 10.0)), q.get("weight"), float(q.get("strength", 1.0)))
    if op == "tug_step":
        return eng.tug_step(q["target"], int(q.get("iters", TUG_ITERS)))
    if op == "tug_end":
        return eng.tug_end(bool(q.get("settle", True)), bool(q.get("rotamers")))
    if op == "coords":                         # every changed atom's coordinates (a page opened on earlier edits)
        out = dict(eng.where(), target=eng.target)
        if j is not None and getattr(eng, "files_revision", None):
            from .modelmarkers import published_model_files
            ready = published_model_files(edit_dir(j), eng.files_revision)
            paths = {kind: p for kind, p in _autosave_paths(j).items() if kind in ready}
            if paths:
                out["autosaved"] = _autosaved(j, eng, paths)
        if eng.topo or getattr(eng, "parked", None):   # atoms added / removed, or conformers kept aside (the job's
            return dict(out, trace=eng.trace())          # trace file has them all): the whole trace
        a = eng.changed_atoms()
        return dict(out, atoms=a.tolist(), xyz=eng._vox(eng.x[a]))
    # ---------------------------------------------------------------- building: atoms added, removed, renamed
    if op == "glycan":                         # the glycan at a residue: its sugars, the trees it fits, what they expect next
        return glycan_info(eng, int(q["residue"]), q.get("tree") or "auto")
    if op == "glycan_nav":                     # along the glycan's tree: parent / child / next branch
        from . import glycans
        r = glycans.navigate(eng.T, int(q["residue"]), q.get("way") or "next")
        return dict(glycan_info(eng, r, q.get("tree") or "auto"), residue=int(r))
    if op in BUILD_OPS:
        return _build(prj, j, eng, op, q)
    if op in SS_OPS:                           # disulfides: the partners in reach, Form / Break (a live refinement after)
        return _disulfide(eng, op, q)
    if op == "difference":                    # Go to blob: the density the present model does not explain (unexplained.py)
        return _difference(prj, j, eng, bool(q.get("fresh")))
    if op == "start_ghost":                   # the job's model under the edits: per trace atom its start (voxels) or None
        return eng.start_ghost(float(q.get("moved_a", 1.0)))
    if op == "register_scan":                 # is the sequence threaded where the map says (modelbuild.register_scan)
        from . import modelbuild as mb
        return mb.register_scan(eng, residues=q.get("residues") or None, chain=q.get("chain") or None,
                                method=q.get("method") or "rotamer")
    if op == "extend_step":                   # one residue of Extend (modelstretch.extend_step): added, typed, accepted
        from . import modelstretch as ms
        if eng.live is not None or eng.pending is not None or eng.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        r = int(q["residue"])
        side = int(q.get("side") or 0) or __import__("celeris.modelbuild", fromlist=["terminus"]).terminus(eng, r)
        to = q.get("to")
        if not to:                             # the next type from the sequence (the chain aligned to it)
            nx = ms.next_types(eng, r, side, q.get("sequence") or "", 1)
            if not nx:
                return dict(residue=r, kept=False, stopped="the sequence ends here", floor=q.get("floor"), z=None,
                            type=None, **eng.trace_out())
            to = nx[0]
        return ms.extend_step(prj, j, eng, r, to, side, None if q.get("floor") is None else float(q["floor"]),
                              bool(q.get("follow", True)), None if q.get("with_side") is None else bool(q["with_side"]),
                              None if q.get("look") is None else bool(q["look"]),
                              None if q.get("hbond") is None else bool(q["hbond"]))
    if op == "fill_gap":                      # a chain break filled from both ends, the junction closed (modelstretch)
        from . import modelstretch as ms
        if eng.live is not None or eng.pending is not None or eng.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        return ms.fill_gap(prj, j, eng, int(q["residue"]), q.get("sequence") or "", q.get("types") or "",
                           bool(q.get("follow", True)))
    if op in ("grow_step", "grow_preview", "missing_parts", "build_missing"):   # Build here (modelgrow): Structor on the
        from . import modelgrow as mg                                          # unbuilt density around an end / a point
        if op == "missing_parts":
            return mg.missing_parts(eng, q.get("sequence") or "", q.get("chain") or None)

        def number(key, default, low=-math.inf, high=math.inf, integer=False):
            x = q.get(key)
            if x is None or isinstance(x, str) and not x:
                return default
            try:
                v = float(x)
                if math.isfinite(v) and low <= v <= high and (not integer or v.is_integer()):
                    return int(v) if integer else v
            except (TypeError, ValueError, OverflowError):
                pass
            bounds = f" from {low:g} to {high:g}" if math.isfinite(low) and math.isfinite(high) else \
                f" of at least {low:g}" if math.isfinite(low) else ""
            expected = "a whole number" if integer else "a finite number"
            raise ValueError(f"Give {key} as {expected}{bounds}.")

        pt = q.get("point")
        if pt is not None:
            try:
                pt = np.asarray(pt, np.float64).reshape(3)
                if q.get("vox", True):
                    pt = eng._from_vox(pt)
            except (TypeError, ValueError, OverflowError):
                raise ValueError("Choose a point with three finite coordinates.") from None
            if not np.isfinite(pt).all():
                raise ValueError("Choose a point with three finite coordinates.")
        res = number("residue", None, integer=True)
        valid_res = res is not None and 0 <= res < eng.nres
        kw = dict(radius=number("radius", mg.RADIUS_A, *mg.RADIUS_LIMITS),
                  zone=number("zone", mg.BUILT_ZONE_A, 0))
        step = number("step", 12 if op == "grow_preview" else mg.STEP, *mg.STEP_LIMITS, integer=True)
        if op == "grow_preview":
            if res is not None and not valid_res:
                raise ValueError("Choose a residue in the current model.")
            if res is None and pt is None:
                raise ValueError("Choose a chain end or give a point.")
            return mg.preview(eng, res, pt, step=step, **kw)
        if eng.live is not None or eng.pending is not None or eng.build_open is not None:
            raise ValueError("a refinement is running: accept or reject it first")
        if op == "build_missing":
            return mg.build_missing(prj, j, eng, q.get("sequence") or "", q.get("which") or "all", step=step,
                                    compare=bool(q.get("compare", True)), chain=q.get("chain") or None,
                                    deadline=q.get("_build_deadline", math.inf), **kw)
        if "residue_key" in q or "model_revision" in q:
            key = ":".join(eng._res_key(res)) if valid_res else None
            if not key or q.get("residue_key") != key or q.get("model_revision") != eng.model_revision():
                raise ValueError("The model changed. Refresh the editor and choose the chain end again.")
        if res is not None and q.get("key"):    # (the page's next step: the end it means, and the model it saw)
            k = eng._res_key(res) if valid_res else ("", "")
            if f"{k[0]}:{k[1]}" != str(q["key"]) or \
                    q.get("model_edits") not in (None, "") and int(q["model_edits"]) != eng.edit_count():
                raise ValueError("the model changed since the last step (another tab?): choose the chain end again")
        if res is not None and not valid_res:
            raise ValueError("Choose a residue in the current model.")
        out = mg.grow_step(prj, j, eng, residue=res, point=pt, step=step, sequence=q.get("sequence") or "",
                           types=q.get("types") or "sequence", floor=number("floor", None),
                           limit=number("limit", None, 0, integer=True), side=number("side", 0, -1, 1, integer=True), **kw)
        if out.get("end") is not None:
            k = eng._res_key(int(out["end"]))
            out.update(end_key=f"{k[0]}:{k[1]}", end_identity=":".join(k), model_edits=eng.edit_count(),
                       model_revision=eng.model_revision())
        return out
    if op in ("ligand_restraints", "restraints_add", "restraints_rdkit", "restraints_remove", "restraints_text"):
        from . import ligandcif                    # ligand restraint dictionaries (AceDRG / eLBOW / Grade files, RDKit)
        out = ligandcif.editor_op(prj, j, eng, op, q)
        if out.get("retopo"):
            save_state(j, eng)
        return out
    if op in ("superpose", "superpose_apply"):  # one model / chain on another (modelsuperpose: pdb_align or superpose.py)
        from . import modelsuperpose
        out = modelsuperpose.run(prj, j, eng, q, apply=op == "superpose_apply")
        if not out.get("entry"):
            return out
        try:                                   # (an accepted edit: versions, autosave, the fix queue, as restore_residues)
            v = auto_version(eng)
            if v is not None:
                out["version"] = v
            return _checked(eng, out, "accept")
        finally:
            save_state(j, eng, autosaved=out)
    if op == "reference_ghost":               # a reference model superposed for viewing (modelstretch.reference_ghost)
        from . import modelstretch as ms
        ref = _ref_model(prj, q.get("ref") or "")
        if ref is None:
            raise ValueError("give the reference model file")
        return ms.reference_ghost(eng, ref, q.get("chain") or None, q.get("ref_chain") or None)
    if op == "thread":                        # where a fragment sits in a sequence (modelstretch.thread)
        from . import modelstretch as ms
        return ms.thread(eng, q.get("residues") or [], q["sequence"])
    if op == "check_waters":                  # waters too close to the model or without density (modelbuild.check_waters);
        from . import modelbuild as mb            # numbers: + every water's numbers for the page's sliders
        return mb.check_waters(eng, float(q.get("level", 1.0)), bool(q.get("numbers", False)))
    if op == "not_water":                     # Find waters' sites the user dismissed (points, A), kept with the session
        pts = [[round(float(v), 3) for v in p] for p in (q.get("points") or [])]
        eng.not_water = [] if q.get("clear") else list(getattr(eng, "not_water", [])) + pts
        save_state(j, eng)
        return dict(not_water=eng.not_water)
    if op == "find_waters":
        from . import modelbuild as mb
        near = q.get("near")
        return mb.find_waters(eng, float(q.get("level", 1.0)), None if near is None else eng._from_vox(near), float(q.get("radius", 0.0)))
    if op == "trace":
        if q.get("model_revision") == eng.model_revision():
            return {}
        return dict(trace=eng.trace())
    if op == "atom_info":                      # atom names, B, occupancy (the page's crosshair and environment)
        m = eng.model
        return dict(name=m.name.astype(str).tolist(), b=np.round(eng.b, 1).tolist(), occ=np.round(np.asarray(m.occ, float), 2).tolist(),
                    origin=eng.origin.tolist(), apix=eng.apix, topo=eng.topo)
    # ---------------------------------------------------------------- restraints, NCS (modelrestr, modelncs)
    if op.startswith("restraint"):
        from . import modelrestr
        out = modelrestr.handle(eng, op, q)
        if out.pop("changed_restraints", False):
            save_state(j, eng)
        return out
    if op.startswith("ncs"):
        from . import modelncs
        return modelncs.handle(eng, op, q)
    # ---------------------------------------------------------------- live numbers, versions
    if op in ("stats", "numbers"):             # the live numbers: the model, and a zone (residues, or the sphere around them);
        from . import modelstats as ms         # numbers: also the open edit's effect and the fix queue's counts
        # (a read: residues the model no longer has - the page's trace one step behind a deleted residue - are left out,
        #  and with none left the numbers are the model's alone, not a refusal)
        rr = [int(r) for r in (q.get("residues") or []) if 0 <= int(r) < eng.nres] or None
        if rr and q.get("diameter_a"):
            rr = eng.select(rr, None, float(q["diameter_a"]))["residues"]
        if op == "numbers":
            from . import fixqueue
            return dict(numbers=dict(stats=ms.live(eng, rr), effect=_effect(eng), queue=fixqueue.queue(eng, items=False)))
        return dict(stats=ms.live(eng, rr, wait=bool(q.get("wait", True))))
    if op == "effect":                         # the open edit's deltas before Accept (modelstats.effect)
        return dict(effect=_effect(eng))
    if op == "rama":                           # every residue's phi / psi / Ramachandran class now (Exemplar's plot)
        return dict(rama=rama_now(eng))
    if op == "domains":                        # structural domains per residue (Exemplar's "on: domain")
        return dict(domains=domains_now(eng))
    if op == "chains":                         # each chain against the job's map (chainsupport): Build's chain list
        return dict(chains=chains_now(eng))
    if op == "restore_residues":               # some residues back as a version had them (one edit)
        out = restore_residues(eng, int(q["version"]), q.get("residues") or [])
        if not out.get("entry"):
            return _checked(eng, out, "accept")
        try:                                   # (a history entry, B alone too: saved as every accepted edit)
            v = auto_version(eng)
            if v is not None:
                out["version"] = v
            return _checked(eng, out, "accept")
        finally:                               # (after _checked: state.json keeps the fix queue's moves of this edit)
            save_state(j, eng, autosaved=out)
    if op == "sequence":                       # the sequence viewer: chains, alignment to the sample / a FASTA (seqview.py)
        from . import seqview
        return dict(sequence=seqview.live(eng, prj, q.get("fasta") or "", wait=bool(q.get("wait", True))))
    if op == "queue":                          # the fix queue: to fix / fixed / made worse, the moves (fixqueue.py)
        from . import fixqueue
        from . import modelstats as ms
        return dict(queue=fixqueue.queue(eng, kind=q.get("kind") or None), checking=ms.checking(eng))
    # ---------------------------------------------------------------- fix all (fixall.py): a background run, a review list
    if op == "fixall_start":                   # every listed problem's best fix tried on a copy of the model
        from . import fixall
        if eng.live is not None or eng.pending is not None or eng.build_open is not None:
            raise ValueError("accept or reject the open edit first")
        return fixall.start(eng, q)
    if op == "fixall_status":                  # progress and the items made since `since` (a reading op)
        from . import fixall
        R = getattr(eng, "fixall", None)
        return R.status(int(q.get("since") or 0)) if R is not None else dict(fixall=None)
    if op == "fixall_cancel":
        from . import fixall
        return fixall.cancel(eng)
    if op == "fixall_preview":                 # an item's moved atoms where its fix puts them (the view's preview)
        from . import fixall
        return fixall.preview(eng, int(q["id"]))
    if op == "fixall_reject":
        from . import fixall
        return fixall.reject_items(eng, [int(i) for i in q.get("ids") or []])
    if op == "fixall_accept":                  # each item one edit (Undo takes it back); stale items refused
        from . import fixall
        out = fixall.accept_items(eng, [int(i) for i in q.get("ids") or []])
        if not out["applied"]:
            out.pop("changed", None)
            return dict(out, fixall=fixall.run_of(eng).status()["fixall"])
        try:
            v = auto_version(eng)
            if v is not None:
                out["version"] = v
            out = _checked(eng, out, "accept")
            out["fixall"] = fixall.run_of(eng).status()["fixall"]
            return out
        finally:
            save_state(j, eng, autosaved=out)
    if op == "keep_as_is":                     # residues kept with their outlier: left out of fix all, listed in Deposition
        from . import fixall
        if q.get("residues") is not None or q.get("residue") is not None:
            rr = [int(r) for r in (q.get("residues") or [q.get("residue")])]
            out = fixall.set_keep(eng, rr, bool(q.get("on", True)), str(q.get("note") or ""))
            save_state(j, eng)
            return out
        return fixall.keep_list(eng)
    if op == "versions":
        from . import exemplarjobs as xj
        xj.autoload_own_stages(prj, j, eng)        # (an editor on a Structor build: its stage models are versions)
        return dict(versions=list_versions(eng))
    if op == "save_version":
        if eng.pending is not None or eng.live is not None or eng.build_open is not None:
            raise ValueError("accept or reject the open edit first")
        v = save_version(eng, q.get("name") or "", auto=False)
        return dict(version=v, versions=list_versions(eng))
    if op == "restore_version":
        if eng.pending is not None or eng.live is not None or eng.build_open is not None:
            raise ValueError("accept or reject the open edit first")
        if eng.checks is not None:
            from . import fixqueue
            fixqueue.snapshot(eng)                 # (the lists as they were: restore_version makes the problems list again)
        from . import exemplarjobs as xj
        v_ = next((x for x in list_versions(eng) if x["id"] == int(q["id"])), None)
        if v_ is not None and v_.get("ca_only") and not xj.CA_ONLY_RESTORE:
            raise ValueError(f"{v_['name']} holds C-alphas only: the editor's restraints need a backbone - show it beside "
                             "the working model, or restore the built or refined model of the same build")
        out = restore_version(eng, int(q["id"]))
        try:
            out["versions"] = list_versions(eng)
            return _checked(eng, out, "restore")
        finally:                               # (after _checked: state.json keeps the fix queue's moves of this edit)
            save_state(j, eng, autosaved=out)
    if op == "save":
        if eng.pending is not None or eng.live is not None:
            raise ValueError("accept or reject the last refinement first")
        nj = save_as_job(prj, j, eng, q.get("label") or "")
        return dict(job=nj.name, id=nj.id)
    if op in JOB_OPS:                          # jobs started from the editor on the edited model (exemplarjobs.py)
        return _job_op(prj, j, eng, op, q)
    raise ValueError(f"unknown op {op}")


JOB_OPS = ("launch_job", "launched_jobs", "job_result", "job_ghost", "job_take", "job_state", "structor_stages",
           "structor_load", "version_ghost", "structor_options")


def _job_op(prj, j, eng, op: str, q: dict) -> dict:
    """The Jobs tab's ops: launch_job {kind, settings, label} (the job queued on the model as edited now),
    launched_jobs (the links, the kinds), job_result / job_ghost {launched}, job_take {launched, residues | chains |
    all, include_edited} (one edit), job_state {launched, state}."""
    from . import exemplarjobs as xj
    if op == "launch_job":
        return dict(launched=xj.launch(prj, j, eng, str(q.get("kind") or ""), q.get("settings") or {}, q.get("label") or ""))
    if op == "launched_jobs":
        return dict(jobs=xj.read_links(j), kinds={k: dict(v, settings=list(xj.USER_SETTINGS[k])) for k, v in xj.KINDS.items()})
    if op == "job_result":
        return dict(result=xj.result(prj, j, eng, q["launched"]))
    if op == "job_ghost":
        return dict(ghost=xj.ghost(prj, j, eng, q["launched"], float(q.get("moved_a", 0.5))))
    if op == "job_state":
        return dict(entry=xj.set_state(j, q["launched"], str(q.get("state") or "")))
    if op == "structor_stages":                # a Structor build as it goes (launched, or the edit job itself)
        return xj.structor_stages(prj, j, eng, q.get("launched"), bool(q.get("ghosts")))
    if op == "structor_load":                  # its stage models into Versions (the working model unchanged)
        return xj.load_structor_stages(prj, j, eng, q.get("launched"))
    if op == "version_ghost":                  # a version beside the working model
        return dict(ghost=xj.version_ghost(prj, eng, int(q["id"])))
    if op == "structor_options":               # the Build model (Structor) dialog's choices
        return xj.structor_options(prj, j, eng)
    out = xj.take(prj, j, eng, q["launched"], residues=q.get("residues"), chains=q.get("chains"),
                  every=bool(q.get("all")), include_edited=bool(q.get("include_edited")))
    if not out.get("entry"):
        return _checked(eng, out, "accept")
    try:                                       # (one edit: saved, versioned and autosaved as every accepted edit)
        v = auto_version(eng)
        if v is not None:
            out["version"] = v
        return _checked(eng, out, "accept")
    finally:
        save_state(j, eng, autosaved=out)


if __name__ == "__main__":
    from celeris.oomguard import apply as _oom_apply
    _oom_apply()                                   # (child_env: the kernel's first choice when memory runs out)
    import argparse
    ap_ = argparse.ArgumentParser(description="the zone-refinement worker of a Refine model in map page (JSON lines)")
    ap_.add_argument("cmd", choices=["serve"])
    ap_.add_argument("root")
    ap_.add_argument("job")
    ap_.add_argument("--device", default="auto")
    ap_.add_argument("--idle", type=float, default=1200.0)
    a_ = ap_.parse_args()
    serve(a_.root, a_.job, a_.device, a_.idle)
