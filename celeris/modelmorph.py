# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""An atomic model along a motion: the ModelMorph job ("Model along a motion").

The frames of a motion - a path drawn in the volume explorer (ModeMaps kind path), a series along one mode (a Modes3D
job, or ModeMaps kind series) or the reconstructions in bins along a mode (ModeMaps kind bins) - each get the user's
model (a FitModel / RefineModel job or a model file, in the frame of the consensus map) refined into them, one after
the other, each frame starting from its neighbour's fit:

    energy(x) = geometry (restraints.py, as RefineModel) + w_elastic sum_(i,j) (|x_i - x_j| - d_ij)^2 - w_map sum z_a rho(x_a)

The elastic network ties every pair of residues (C-alpha, P of nucleic acids) closer than `elastic_cutoff_a` to its
distance in the start model (Tirion 1996; Atilgan et al. 2001's network, used here as a restraint as in real-space
refinement with reference restraints): a domain where the frame's density is weak moves as a body with its neighbours,
a hinge costs only the few pairs across it. The frames are low resolution (a Modes3D job's 6-12 A), which sets the
blur of the map target (modelrefine.MapLevel: 1.4 r, then r; the first frame fitted 2 r, 1.4 r, r) and the map weight
(chosen once, by RefineModel's whole-model trials on the first frame fitted, then the same for every frame).
The first frame fitted is the one nearest the mean (latent point 0: the consensus the model was fitted to); the others
follow outwards in both directions. No rotamer search and no B refinement: side chains are not defined at these
resolutions.

Outputs: morph.cif (one mmCIF, a model per frame), morph.pdb (MODEL / ENDMDL: ChimeraX coordinate sets),
frames/frame_NN.pdb, the frames' maps (frames/frame_NN.mrc) and morph.cxc, which plays model and map together in
ChimeraX; per-residue displacement from frame 0 (in the B-factor column of every frame) and from the frame before in
displacement.csv; rigid bodies: per chain and per domain (domains found from the motion, or the user's) - rotation
angle, axis, screw translation and a point on the axis, relative to the largest domain - and hinge residues (where the
motion stops being rigid: the residue's neighbourhood does not superpose, `strain`); per frame the fit (Phenix's
CC_mask at the frame's resolution, mean Q-score) and per residue the local CC, so the frames and regions where the
density does not support the model show. What changes from the first frame to the last (morphcontacts.py: top movers,
hydrogen bonds, salt bridges and residue contacts gained / lost, each marked by whether the backbone carries it) in
contacts.json / contacts.csv. Validation: scripts/modelmorph_eval.py (a known hinge in a real model).
"""
from __future__ import annotations

import csv
import json
import math
import os
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import pathmap
from .jobspec import params_of, settings_of, warn_mark
from .project import Job, Project, logged

ELASTIC_CUTOFF_A = 10.0
MIN_DOMAIN_FRAC = 0.05          # a domain holds at least this share of the residues (and MIN_DOMAIN residues)
MIN_DOMAIN = 12
MIN_DOMAIN_DEG = 2.0            # domains rotate at least this much relative to each other (else one body)
STRAIN_RADIUS_A = 10.0          # a residue's neighbourhood for its local rotation and strain
HINGE_SEQ = 6                   # hinge residues: strained and within this many residues of a change of body
HINGE_RUN = 8                   # ... between runs of at least this many residues of each body (not small islands)
JUMP_RATIO = 4.0                # a step between frames this many times the median step: warned as a jump (cross-fade)
PIECE_RES = 40                  # pieces(): compact pieces of ~ this many residues
RIGID_LEVELS = (2, 4)           # the rigid stage's structural domains: 2, then 4 bodies in the first frame, 2 after it
                                # (scripts/modelmorph_eval.py maps, simulated 7.5 deg turn, middle frame, 6 A, no
                                # noise, from the unturned model: 2-4 5.55 deg, 2 alone 5.55, 4 alone 2.53, no rigid
                                # stage 2.52; docs/wiki/modelmorph.md)
MIN_BODY_RES = 200              # StatePathway's rigid levels: no finer level than bodies of this many residues on average
                                # (small bodies follow a linear mode's cross-fade instead of the domains' motion)
RIGID_ENM = 0.1                 # the network's weight in the rigid stage (keeps bodies from sliding into each other)
MAX_PIECES = 400
LINK_MAX_A = float("inf")       # the rigid stage is also undone past this link stretch: off (2 A undid the right 7.5 deg
                                # turn at 4 A from a zero start, anchor 1.5 vs 7.2 deg; the fit test alone is the guard)
LINK_BREAK_A = 8.0              # ... but a move that breaks the model is undone whatever the fit says: a link between
                                # bodies stretched past this (a gap no peptide closes without unfolding; 2 A undid a right
                                # turn, see LINK_MAX_A), or OVERLAP_SHARE of the residues (at least OVERLAP_MIN) pushed into
                                # another body (C-alphas under OVERLAP_CA_A apart). The fit test is a sum of density at the
                                # atoms, which bodies piled into the densest part raise: a 6CVM hinge path fitted at 19.2 A
                                # kept a 4-body move of 23.5 A rms there and the model came apart (C-alpha rmsd 28-33 A)
OVERLAP_CA_A = 3.0
OVERLAP_SHARE = 0.02
OVERLAP_MIN = 5
LINK_SIGMA_A = 0.25             # bonds between rigid pieces: soft springs of this sd in the rigid stage (0.1 at 4 A from
                                # a zero start: anchor 6.8 vs 7.2 deg, mean error 0.32 vs 0.26)
# The model must be in the frames before any frame is fitted: a model never docked is dragged through empty space in
# every frame. A model may fit the mirrored frames (the other hand) better than the frames as they are.
PLACED_CC = 0.3                 # CC_mask at the frames' resolution at or above which the model counts as placed
MIN_CC = 0.2                    # under this after docking, or after the first frame's fit: the model is not in the frames
PAGE_ATOMS = 50000              # the page's trace (model_trace.json) of a larger model: backbone ribbon atoms only
SS_WEIGHT = 1.0                 # the input model's helix / strand H-bonds as restraints (restraint_terms); 0: off.
                                # modelmorph_eval ss (4 / 6 / 8 A x noise 1 / 2): H-bonds kept 0.85-0.96 -> 0.93-0.99,
                                # rmsd lower in all six, angle error -0.19 to +0.05 deg; weight 3 the same; FitModel
                                # morph of 6CVM A in EMD-7770 unchanged (rmsd 0.222 A)
REFERENCE_WEIGHT = 0.0          # reference pairs to the input model (Nicholls et al. 2014) (restraint_terms); 0: off. At 8 A
                                # rmsd 1.16 -> 1.57 A, Ramachandran outliers 0.29 -> 1.37 %; better at 4-6 A, where
                                # the synthetic motion (a rigid turn of the input) favours it by construction
STOP_CHUNK = 50                 # the flexible fit in pieces of this many L-BFGS iterations, ...
STOP_A = 0.0                    # ... stopped once a piece moves the C-alphas less than this (A rms); 0: never
SKIP_COARSE = True              # frames after the first: no flexible fit at 2x the resolution (the rigid stage still;
                                # modelmorph_eval speed, 4 / 6 / 8 A x noise 0 / 1: angle error +0.01 to +0.05 deg, rmsd
                                # lower in all six, 27-52 % faster)
MAX_ANCHOR_MOVE = 2.0           # the first frame's fit moving the model as one body by more than this x the resolution
                                # (rms): it was not where the density is - stop
# A frame whose fit failed is named in the summary's warnings (fit_failures) - never a model passed on silently:
CHAIN_BREAK_A = 1.5             # neighbouring residues' C-alphas (P of nucleic acids) this much further apart than in the
ADJ_MAX_A = 8.0                 # input (pairs closer than ADJ_MAX_A there: bonded neighbours): the chain is broken
FAIL_ANGLE_RMSD = 4.0           # bond-angle rmsd (deg) above this: the geometry was torn (the broken 6CVM path: 5.8)
FIT_DROP = 0.05                 # the first frame's CC_mask this much under the unfitted model's in the same map: the fit
                                # made the model fit worse
PATH_MOVE_SD = 0.25             # frames move along a mode whose coordinate spans more than this (sd of the prior; as
MOVE_SHARE = 0.2                # modes._path_maps' noise warning) and whose density change is MOVE_SHARE of the largest


# ============================================================================================ rigid-body geometry
def kabsch(P: np.ndarray, Q: np.ndarray, w: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """R, t with Q ~ R P + t (least squares, optional weights)."""
    P, Q = np.asarray(P, np.float64), np.asarray(Q, np.float64)
    w = np.ones(len(P)) if w is None else np.asarray(w, np.float64)
    w = w / w.sum()
    cp, cq = (w[:, None] * P).sum(0), (w[:, None] * Q).sum(0)
    H = ((P - cp) * w[:, None]).T @ (Q - cq)
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T)) or 1.0
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, cq - R @ cp


def rotvec(R: np.ndarray) -> np.ndarray:
    """Axis x angle (degrees) of a rotation matrix."""
    c = np.clip((np.trace(R) - 1) / 2, -1.0, 1.0)
    th = math.acos(c)
    if th < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    n = np.linalg.norm(v)
    if n < 1e-9:                                   # 180 degrees: the axis from R + I
        w, V = np.linalg.eigh((R + np.eye(3)) / 2)
        v, n = V[:, -1], 1.0
    return v / n * math.degrees(th)


def screw(R: np.ndarray, t: np.ndarray) -> dict:
    """The motion x -> R x + t as a screw: angle (deg), unit axis, translation along it (A), the point of the axis
    nearest the origin (A)."""
    rv = rotvec(R)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-6:
        n = float(np.linalg.norm(t))
        return dict(angle_deg=0.0, axis=(t / n).tolist() if n > 0 else [0.0, 0.0, 1.0], translation_a=n, point=None)
    u = rv / ang
    along = float(t @ u)
    p = np.linalg.lstsq(np.eye(3) - R, t - along * u, rcond=None)[0]
    p = p - (p @ u) * u
    return dict(angle_deg=ang, axis=u.tolist(), translation_a=along, point=p.tolist())


def relative_motion(P0, Pf, D0, Df) -> dict:
    """Motion of body D between two frames, with body P (the fixed one) superposed first: screw of D0 -> Df' where
    Df' = Df after the move that puts Pf on P0. Also the rms of D after its own best fit (how rigid it stayed)."""
    Rf, tf = kabsch(Pf, P0)
    Dp = Df @ Rf.T + tf
    R, t = kabsch(D0, Dp)
    out = screw(R, t)
    out["rms_after_fit_a"] = float(np.sqrt((((D0 @ R.T + t) - Dp) ** 2).sum(1).mean()))
    out["R"] = R
    return out


def axis_angle_deg(u, v) -> float:
    """Angle between two axes, sign-free (0..90)."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    c = abs(float(u @ v) / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-12))
    return math.degrees(math.acos(min(1.0, c)))


# ============================================================================================ residues
def residue_atoms(m) -> dict:
    """One atom per residue for the motion analysis (CA; P / C4' of nucleic acids; else the first atom): index, chain,
    key, polymer kind."""
    from . import modelgeom
    r = modelgeom.residues(m)
    nm = m.name.astype(str)
    idx = np.empty(len(r["start"]), int)
    for i, (s, e) in enumerate(zip(r["start"], r["end"])):
        names = list(nm[s:e])
        for want in ("CA", "P", "C4'", "C1'"):
            if want in names:
                idx[i] = s + names.index(want)
                break
        else:
            idx[i] = s
    poly = r["kind"] != "other"
    return dict(idx=idx, chain=r["chain"].astype(str), key=r["key"].astype(str), num=r["num"].astype(str),
                name=r["name"].astype(str), poly=poly, atom_res=r["atom_res"])


def neighbours(P: np.ndarray, radius: float) -> list:
    """Per point the indices within radius (itself included)."""
    from scipy.spatial import cKDTree
    return cKDTree(P).query_ball_point(P, radius)


def local_rotations(P, Q, nbr) -> np.ndarray:
    """Per residue the rotation (vector, degrees) that best superposes its neighbourhood from P onto Q."""
    out = np.zeros((len(P), 3))
    for i, nb in enumerate(nbr):
        if len(nb) >= 4:
            out[i] = rotvec(kabsch(P[nb], Q[nb])[0])
    return out


def strain(P, Q, nbr) -> np.ndarray:
    """Per residue the rms (A) of its neighbourhood after the neighbourhood's best superposition from P onto Q: 0 in a
    body that moves rigidly, high where the motion bends (hinges)."""
    out = np.zeros(len(P))
    for i, nb in enumerate(nbr):
        if len(nb) >= 4:
            R, t = kabsch(P[nb], Q[nb])
            out[i] = math.sqrt((((P[nb] @ R.T + t) - Q[nb]) ** 2).sum(1).mean())
    return out


def _kmeans(X: np.ndarray, k: int, seed: int = 0, n_init: int = 8, iters: int = 60) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    best, best_l = None, np.inf
    for _ in range(n_init):
        c = X[rng.choice(len(X), 1)]
        while len(c) < k:                                  # k-means++
            d = ((X[:, None] - c[None]) ** 2).sum(-1).min(1)
            c = np.vstack([c, X[rng.choice(len(X), 1, p=d / d.sum() if d.sum() > 0 else None)]])
        for _ in range(iters):
            lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
            c2 = np.array([X[lab == j].mean(0) if (lab == j).any() else c[j] for j in range(k)])
            if np.allclose(c2, c):
                break
            c = c2
        loss = float(((X - c[lab]) ** 2).sum())
        if loss < best_l:
            best, best_l = lab, loss
    return best, best_l


def _smooth_labels(lab: np.ndarray, nbr: list, passes: int = 3) -> np.ndarray:
    """Each residue takes its neighbourhood's commonest label (isolated residues join their surroundings)."""
    lab = lab.copy()
    for _ in range(passes):
        new = lab.copy()
        for i, nb in enumerate(nbr):
            v = np.bincount(lab[nb])
            new[i] = int(v.argmax()) if v[lab[i]] < v.max() else lab[i]
        if (new == lab).all():
            break
        lab = new
    return lab


def _rigid_assign(P, Q, lab, k, rounds: int = 6) -> np.ndarray:
    """Each residue to the body whose rigid motion (fitted to its members, P -> Q) moves it best; refitted and
    reassigned a few rounds (local rotations blur at the contacts between bodies)."""
    lab = lab.copy()
    for _ in range(rounds):
        err = np.full((len(P), k), np.inf)
        for j in range(k):
            sel = lab == j
            if sel.sum() >= 4:
                R, t = kabsch(P[sel], Q[sel])
                err[:, j] = ((P @ R.T + t - Q) ** 2).sum(1)
        new = err.argmin(1)
        if (new == lab).all():
            break
        lab = new
    return lab


def find_domains(P: np.ndarray, Q: np.ndarray, max_domains: int = 4, min_res: int | None = None,
                 min_deg: float = MIN_DOMAIN_DEG, radius: float = STRAIN_RADIUS_A, seed: int = 0) -> dict:
    """Rigid bodies of a motion P -> Q (residue points): each residue's local rotation (its neighbourhood superposed),
    clustered (k-means, k = 1 .. max_domains: the largest k whose bodies all hold min_res residues and rotate at least
    min_deg relative to each other, as DynDom's criteria), labels smoothed over space. Returns labels (0 = the largest
    body) and the local rotations."""
    n = len(P)
    min_res = max(MIN_DOMAIN, int(MIN_DOMAIN_FRAC * n)) if min_res is None else min_res
    nbr = neighbours(P, radius)
    rv = local_rotations(P, Q, nbr)
    best = np.zeros(n, int)
    for k in range(2, max_domains + 1):
        if n < k * min_res:
            break
        lab, _ = _kmeans(rv, k, seed)
        lab = _smooth_labels(_rigid_assign(P, Q, lab, k), nbr)
        cnt = np.bincount(lab, minlength=k)
        if (cnt < min_res).any():
            continue
        ok = True
        bodies = [np.flatnonzero(lab == j) for j in range(k)]
        for a in range(k):
            for b in range(a + 1, k):
                m = relative_motion(P[bodies[a]], Q[bodies[a]], P[bodies[b]], Q[bodies[b]])
                if m["angle_deg"] < min_deg:
                    ok = False
        if ok:
            best = lab
    order = np.argsort(-np.bincount(best))                  # 0 = the largest
    remap = np.empty_like(order)
    remap[order] = np.arange(len(order))
    return dict(labels=remap[best], rotations=rv)


def parse_domains(text: str, res: dict) -> np.ndarray | None:
    """The user's domains: "A:1-200, A:250-300; A:201-249; B" - groups separated by ';', each a list of chain or
    chain:first-last ranges. Residues in no group: -1 (left out of the bodies). None: text empty / auto / chains."""
    from .modelgeom import resnum_int
    t = (text or "").strip()
    if not t or t.lower() in ("auto", "chains"):
        return None
    nums = resnum_int(res["num"])
    lab = np.full(len(nums), -1, int)
    for g, part in enumerate(x for x in t.split(";") if x.strip()):
        for item in part.replace(" ", "").split(","):
            if not item:
                continue
            ch, _, rng = item.partition(":")
            sel = res["chain"] == ch
            if rng:
                a, _, b = rng.partition("-")
                lo, hi = int(a), int(b or a)
                sel &= (nums >= lo) & (nums <= hi)
            if not sel.any():
                raise ValueError(f"domains: {item!r} matches no residue of the model")
            lab[sel] = g
    return lab


def ranges_of(keys_num: np.ndarray, chain: np.ndarray, sel: np.ndarray) -> list[str]:
    """Selected residues as ranges 'A:12-18'."""
    from .modelgeom import resnum_int
    nums = resnum_int(keys_num)
    out, i = [], 0
    idx = np.flatnonzero(sel)
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and chain[idx[j + 1]] == chain[idx[i]] and nums[idx[j + 1]] - nums[idx[j]] <= 2:
            j += 1
        a, b = nums[idx[i]], nums[idx[j]]
        out.append(f"{chain[idx[i]]}:{a}" + (f"-{b}" if b != a else ""))
        i = j + 1
    return out


def motion_analysis(traj: np.ndarray, res: dict, domains=None, max_domains: int = 4, ref: int = 0) -> dict:
    """traj (F, R, 3): one point per residue per frame. Displacements from frame ref and from the frame before, rigid
    bodies (per chain and per domain, relative to the largest; domains from the motion between the two most different
    frames unless given), hinge residues (strain), per frame. Each body's and chain's `span` (and a body's angle_deg)
    is its motion between those two frames (`compared`), `frames` its motion from frame ref to every frame."""
    F, R = traj.shape[:2]
    disp0 = np.sqrt(((traj - traj[ref]) ** 2).sum(-1))                              # (F, R)
    step = np.zeros((F, R))
    step[1:] = np.sqrt(((traj[1:] - traj[:-1]) ** 2).sum(-1))
    # the two most different frames
    msd = np.array([[float(((traj[a] - traj[b]) ** 2).sum(-1).mean()) for b in range(F)] for a in range(F)])
    fa, fb = np.unravel_index(int(msd.argmax()), msd.shape)
    fa, fb = int(min(fa, fb)), int(max(fa, fb))
    P, Q = traj[fa], traj[fb]
    nbr = neighbours(P, STRAIN_RADIUS_A)
    st = strain(P, Q, nbr)
    if domains is None:
        dom = find_domains(P, Q, max_domains)
        labels, source = dom["labels"], "found from the motion"
    else:
        labels, source = np.asarray(domains, int), "given"
    chains = list(dict.fromkeys(res["chain"].tolist()))
    # hinges: residues whose neighbourhood does not move rigidly, and residues at a boundary between bodies
    thr = max(0.5, float(np.median(st) + 4 * 1.4826 * np.median(np.abs(st - np.median(st)))))
    strained = st > thr
    # a hinge (DynDom's sense) is a strained residue where the chain passes from one body to another: within
    # HINGE_SEQ residues along its chain of a change of body. Strain elsewhere is local flexibility - or the fit's own
    # noise (beta-gal at 6 A: ~120 such residues against 3-7 at the true hinge)
    seam = np.zeros(R, bool)
    for c in dict.fromkeys(res["chain"].tolist()):
        ix = np.flatnonzero(res["chain"] == c)
        lab_c = labels[ix]
        starts = np.r_[0, np.flatnonzero(lab_c[1:] != lab_c[:-1]) + 1]
        runs = [(s0, e0, lab_c[s0]) for s0, e0 in zip(starts, np.r_[starts[1:], len(ix)]) if e0 - s0 >= HINGE_RUN]
        for (_, e0, la), (s1, _, lb) in zip(runs[:-1], runs[1:]):     # islands shorter than HINGE_RUN do not count
            if la != lb and la >= 0 and lb >= 0:
                seam[ix[max(0, e0 - HINGE_SEQ): s1 + HINGE_SEQ]] = True
    hinge = strained & seam
    flexible = strained & ~seam
    boundary = np.zeros(R, bool)
    for i, nb in enumerate(nbr):
        if labels[i] >= 0 and any(labels[j] >= 0 and labels[j] != labels[i] for j in nb):
            boundary[i] = True
    bodies = []
    ids = [k for k in sorted(set(labels.tolist())) if k >= 0]
    fixed = np.flatnonzero(labels == ids[0]) if ids else np.arange(R)
    for k in ids:
        sel = np.flatnonzero(labels == k)
        rows = []
        for f in range(F):
            if k == ids[0]:
                Rf, tf = kabsch(traj[ref][sel], traj[f][sel])
                m = screw(Rf, tf)
                m["rms_after_fit_a"] = float(np.sqrt((((traj[ref][sel] @ Rf.T + tf) - traj[f][sel]) ** 2).sum(1).mean()))
            else:
                m = relative_motion(traj[ref][fixed], traj[f][fixed], traj[ref][sel], traj[f][sel])
                m.pop("R", None)
            rows.append(_round_motion(m))
        span = _span_motion(traj, fa, fb, sel, None if k == ids[0] else fixed)
        bodies.append(dict(domain=int(k) + 1, residues=int(len(sel)), ranges=ranges_of(res["num"], res["chain"], labels == k),
                           relative_to="the map frame (it is the fixed body)" if k == ids[0] else f"domain {ids[0] + 1}",
                           frames=rows, span=span, angle_deg=span["angle_deg"]))
    per_chain = []
    if len(chains) > 1:
        big = max(chains, key=lambda c: int((res["chain"] == c).sum()))
        cb = np.flatnonzero(res["chain"] == big)
        for c in chains:
            sel = np.flatnonzero(res["chain"] == c)
            if len(sel) < 3:
                continue
            rows = []
            for f in range(F):
                if c == big:
                    Rf, tf = kabsch(traj[ref][sel], traj[f][sel])
                    m = screw(Rf, tf)
                else:
                    m = relative_motion(traj[ref][cb], traj[f][cb], traj[ref][sel], traj[f][sel])
                    m.pop("R", None)
                rows.append(_round_motion(m))
            per_chain.append(dict(chain=c, residues=int(len(sel)), relative_to="the map frame" if c == big else f"chain {big}",
                                  frames=rows, span=_span_motion(traj, fa, fb, sel, None if c == big else cb)))
    return dict(disp0=disp0, step=step, strain=st, labels=labels, domain_source=source, bodies=bodies, chains=per_chain,
                hinge=hinge, boundary=boundary, hinge_ranges=ranges_of(res["num"], res["chain"], hinge),
                flexible=flexible, flexible_ranges=ranges_of(res["num"], res["chain"], flexible),
                boundary_ranges=ranges_of(res["num"], res["chain"], boundary), strain_threshold_a=round(thr, 3),
                compared=(fa, fb))


def _span_motion(traj: np.ndarray, fa: int, fb: int, sel: np.ndarray, fixed: np.ndarray | None) -> dict:
    """A body's (residues sel) motion from frame fa to frame fb - the two frames `compared` names - relative to the
    fixed body's residues (None: in the map frame). The per-frame rows are relative to frame ref instead, so with the
    two most different frames elsewhere than at ref (a path that turns back, a first frame in the middle) row fb is
    not this motion."""
    if fixed is None:
        Rf, tf = kabsch(traj[fa][sel], traj[fb][sel])
        m = screw(Rf, tf)
        m["rms_after_fit_a"] = float(np.sqrt((((traj[fa][sel] @ Rf.T + tf) - traj[fb][sel]) ** 2).sum(1).mean()))
    else:
        m = relative_motion(traj[fa][fixed], traj[fb][fixed], traj[fa][sel], traj[fb][sel])
    return _round_motion(m)


def _round_motion(m: dict) -> dict:
    return dict(angle_deg=round(float(m["angle_deg"]), 3), axis=[round(float(x), 4) for x in m["axis"]],
                translation_a=round(float(m["translation_a"]), 3),
                point=None if m.get("point") is None else [round(float(x), 2) for x in m["point"]],
                rms_after_fit_a=None if m.get("rms_after_fit_a") is None else round(float(m["rms_after_fit_a"]), 3))


# ============================================================================================ the morph
def _elastic(energy, x_ref: torch.Tensor, idx: np.ndarray, cutoff: float, w: float):
    """The elastic network on the residue points idx at the distances of x_ref (pairs within cutoff)."""
    dev = x_ref.device
    ii = torch.as_tensor(idx, device=dev)
    c = x_ref[ii]
    d = torch.cdist(c, c)
    a, b = torch.nonzero((d < cutoff) & (d > 0), as_tuple=True)
    keep = a < b
    energy.ref = (ii[a[keep]], ii[b[keep]], d[a, b][keep])
    energy.w_ref = float(w)
    return int(keep.sum())


def _set_reference(energy, x_ref: torch.Tensor):
    """The same network's distances from another model (elastic_to "previous")."""
    a, b, _ = energy.ref
    energy.ref = (a, b, (x_ref[a] - x_ref[b]).norm(dim=1))


def pieces(x: np.ndarray, res: dict, per_piece: int = PIECE_RES, seed: int = 0) -> np.ndarray:
    """Every atom's piece (whole residues): residues split into compact spatial pieces of ~per_piece residues (k-means
    on their C-alphas)."""
    pts = x[res["idx"]]
    k = int(np.clip(round(len(pts) / per_piece), 1, MAX_PIECES))
    lab = np.zeros(len(pts), int) if k == 1 else _kmeans(pts, k, seed, n_init=2)[0]
    return lab[res["atom_res"]]


def _modularity(ca: np.ndarray, chain: np.ndarray, lab: np.ndarray) -> float:
    """Newman's modularity of a labelling on the contact graph structural_domains clusters (same weights)."""
    from scipy.spatial import cKDTree
    pairs = cKDTree(ca).query_pairs(10.0, output_type="ndarray")
    w = np.exp(-((np.linalg.norm(ca[pairs[:, 0]] - ca[pairs[:, 1]], axis=1) / 6.0) ** 2))
    seq = np.flatnonzero((chain[1:] == chain[:-1]) & (np.linalg.norm(ca[1:] - ca[:-1], axis=1) < 4.5))
    a = np.concatenate([pairs[:, 0], seq])
    b = np.concatenate([pairs[:, 1], seq + 1])
    ww = np.concatenate([w, np.full(len(seq), 2.0)])
    m2 = 2 * ww.sum()
    if m2 <= 0:
        return 0.0
    k = lab.max() + 1
    deg = np.bincount(a, ww, len(ca)) + np.bincount(b, ww, len(ca))
    inside = 2 * np.bincount(lab[a][lab[a] == lab[b]], ww[lab[a] == lab[b]], k).sum()
    tot = np.bincount(lab, deg, k)
    return float(inside / m2 - ((tot / m2) ** 2).sum())


def _smooth_runs(lab: np.ndarray, min_run: int = 12) -> np.ndarray:
    """Labels along a chain with the runs shorter than min_run residues joined to their longer neighbour (spectral
    clusters cut a few residues here and there: a selection by domain wants whole stretches), renumbered 0.."""
    lab = np.asarray(lab).copy()
    for _ in range(len(lab)):
        cut = np.flatnonzero(np.diff(lab)) + 1
        starts, ends = np.r_[0, cut], np.r_[cut, len(lab)]
        n = ends - starts
        if len(n) < 2 or n.min() >= min_run:
            break
        k = int(np.argmin(n))
        left = n[k - 1] if k > 0 else -1
        right = n[k + 1] if k + 1 < len(n) else -1
        lab[starts[k]:ends[k]] = lab[starts[k] - 1] if left >= right else lab[ends[k]]
    _, lab = np.unique(lab, return_inverse=True)
    return lab


def chain_domains(ca: np.ndarray, chain: np.ndarray, ks=(2, 3, 4, 6), min_res: int = 40, q_min: float = 0.3) -> np.ndarray:
    """One domain label per C-alpha: each chain on its own, cut by structural_domains at the k of highest modularity
    (Newman) if that is above q_min (a clear cut), else the whole chain one domain; labels numbered across chains."""
    ca = np.asarray(ca, np.float64)
    chain = np.asarray(chain).astype(str)
    out = np.zeros(len(ca), int)
    nxt = 0
    for c in dict.fromkeys(chain.tolist()):
        idx = np.flatnonzero(chain == c)
        best, bq = None, q_min
        if len(idx) >= 2 * min_res:
            for lab in structural_domains(ca[idx], chain[idx], ks=ks, min_res=min_res):
                _, lab = np.unique(lab, return_inverse=True)
                q = _modularity(ca[idx], chain[idx], lab)
                if q > bq:
                    best, bq = lab, q
        if best is None:
            best = np.zeros(len(idx), int)
        best = _smooth_runs(best)
        out[idx] = best + nxt
        nxt += int(best.max()) + 1
    return out


def structural_domains(ca: np.ndarray, chain: np.ndarray, ks=(2, 4, 8), min_res: int = 30, seed: int = 0) -> list:
    """The model's own compact domains at several granularities (spectral clustering of the C-alpha contact graph:
    Gaussian weights within 10 A, chain neighbours tied strongly; Ng-Jordan-Weiss on the first k eigenvectors of the
    normalised adjacency), each a residue label array; clusters under min_res residues go to their most connected
    neighbour. The motion's bodies are looked for among them - a hinge between structural domains is the common case;
    a body inside a domain is left to the flexible fit."""
    from scipy.sparse import coo_matrix, diags
    from scipy.sparse.linalg import eigsh
    from scipy.spatial import cKDTree
    n = len(ca)
    if n < 2 * min_res:
        return []
    pairs = cKDTree(ca).query_pairs(10.0, output_type="ndarray")
    w = np.exp(-((np.linalg.norm(ca[pairs[:, 0]] - ca[pairs[:, 1]], axis=1) / 6.0) ** 2))
    seq = np.flatnonzero((chain[1:] == chain[:-1]) & (np.linalg.norm(ca[1:] - ca[:-1], axis=1) < 4.5))
    a = np.concatenate([pairs[:, 0], seq])
    b = np.concatenate([pairs[:, 1], seq + 1])
    ww = np.concatenate([w, np.full(len(seq), 2.0)])
    A = coo_matrix((np.concatenate([ww, ww]), (np.concatenate([a, b]), np.concatenate([b, a]))), shape=(n, n)).tocsr()
    deg = np.asarray(A.sum(1)).ravel() + 1e-9
    Dm = diags(1 / np.sqrt(deg))
    kmax = min(max(ks), n // min_res)
    if kmax < 2:
        return []
    _, vec = eigsh(Dm @ A @ Dm, k=kmax, which="LA", tol=1e-6, maxiter=5000, v0=np.ones(n) / np.sqrt(n))
    vec = vec[:, ::-1]
    out = []
    for k in ks:
        if k > kmax:
            break
        Y = vec[:, :k] / (np.linalg.norm(vec[:, :k], axis=1, keepdims=True) + 1e-12)
        lab, _ = _kmeans(Y, k, seed)
        for _ in range(k):                                   # small clusters into their best-connected neighbour
            cnt = np.bincount(lab, minlength=k)
            small = [c for c in range(k) if 0 < cnt[c] < min_res]
            if not small:
                break
            c = small[0]
            m = lab == c
            link = np.asarray(A[m].sum(0)).ravel()
            tot = np.bincount(lab, weights=link, minlength=k)
            tot[c] = -1
            lab[m] = int(np.argmax(tot))
        _, lab = np.unique(lab, return_inverse=True)
        if lab.max() >= 1 and not any(np.array_equal(lab, o) for o in out):
            out.append(lab)
    return out


def rigid_pieces(energy, x: torch.Tensor, level, w_map: float, piece: np.ndarray, iters: int = 100,
                 link_sigma: float = LINK_SIGMA_A, clashes: bool = True) -> torch.Tensor:
    """Each piece moved as a rigid body (rotation about its centre + shift) against the map, the elastic network and
    clashes, the covalent bonds between pieces as soft springs (sd link_sigma A) instead of their stiff restraints -
    the flexible fit then mends them. Rigid pieces are needed because the flexible fit alone moves a domain as a whole
    only slowly, and stiff bonds between pieces leave them a narrow valley: beta-gal's domain 5 turned 7.5 degrees at
    6 A came back as 1.6 degrees from the flexible fit, 1.3 from the true two bodies with their stiff linker bond."""
    from .modelrefine import REFRESH
    dev = x.device
    p = torch.as_tensor(piece, device=dev, dtype=torch.long)
    P = int(piece.max()) + 1
    cnt = torch.zeros(P, device=dev).index_add_(0, p, torch.ones(len(p), device=dev)).clamp_min(1)
    c = torch.zeros(P, 3, device=dev).index_add_(0, p, x) / cnt[:, None]
    r0 = x - c[p]
    rad = (torch.zeros(P, device=dev).index_add_(0, p, (r0 ** 2).sum(1)) / cnt).sqrt().clamp_min(3.0)
    u = torch.zeros(P, 3, device=dev, requires_grad=True)       # rotation vector x piece radius (A at the rim)
    t = torch.zeros(P, 3, device=dev, requires_grad=True)
    zero = torch.zeros(P, device=dev)
    bd = energy.tt.bonds
    cross = p[bd[:, 0]] != p[bd[:, 1]]
    la, lb, l0 = bd[cross, 0], bd[cross, 1], energy.tt.bond_d[cross]

    def coords():
        w = u / rad[:, None]
        K = torch.stack([zero, -w[:, 2], w[:, 1], w[:, 2], zero, -w[:, 0], -w[:, 1], w[:, 0], zero], 1).view(P, 3, 3)
        R = torch.linalg.matrix_exp(K)
        return torch.einsum("nij,nj->ni", R[p], r0) + c[p] + t[p]
    opt = torch.optim.LBFGS([u, t], lr=1.0, max_iter=REFRESH, history_size=30, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-4, tolerance_change=1e-7)
    zs = energy.zs

    names = ("nonbonded", "reference") if clashes else ("reference",)

    def soft(y):
        e = ((((y[la] - y[lb]).norm(dim=1) - l0) / link_sigma) ** 2).sum()
        tm = energy.some_terms(y, names)        # within a piece nothing changes: only clashes and springs count
        return e + sum(tm.values())

    def closure():
        opt.zero_grad()
        y = coords()
        e = soft(y) - w_map * (zs * level.rho(y)).sum()
        e.backward()
        return e
    done = 0
    while done < iters:
        if clashes:
            energy.refresh(coords().detach())
        opt.step(closure)
        done += REFRESH
    return coords().detach()


def restraint_terms(T, x, dev, ss: float = 0.0, reference: float = 0.0) -> tuple:
    """Energy.extra for a morph: ss > 0 = the backbone H-bonds of the helices and strands of the model as it is
    (modelrestr.ss_hbonds: N - O at 2.9 A, sigma 0.1, Geman-McClure alpha 3, Phenix's secondary-structure restraints)
    at weight ss; reference > 0 = reference pairs, Nicholls et al. 2014 (every atom pair of a chain within REF_D 5 A and >= REF_MIN 2.7 A
    apart now, sigma 0.2, alpha 2: a large move costs a bounded amount) at weight reference. Returns (extra or None,
    counts)."""
    from scipy.spatial import cKDTree
    from . import modelrestr as mr_
    from . import modelval as mv
    xx = np.asarray(x.detach().cpu().numpy() if torch.is_tensor(x) else x, np.float64)
    m = mv.subset(T.model, np.arange(T.n))
    parts = []                                       # (I, J, D, S, W, A) arrays per kind: millions of reference
    n_ss = n_ref = 0                                 # pairs on a large model stay arrays, never Python lists
    if ss > 0:
        hb = mr_.ss_hbonds(xx, m)
        if len(hb):
            h = np.asarray([(o, n) for o, n, _d in hb], np.int64)
            k = len(h)
            parts.append((h[:, 0], h[:, 1], np.full(k, mr_.SS_D0), np.full(k, mr_.SS_SIGMA), np.full(k, float(ss)),
                          np.full(k, mr_.SS_ALPHA)))
        n_ss = len(hb)
    if reference > 0:
        tree = cKDTree(xx)
        pr = tree.query_pairs(mr_.REF_D, output_type="ndarray")
        if len(pr):
            ch = m.chain.astype(str)
            d0 = np.linalg.norm(xx[pr[:, 0]] - xx[pr[:, 1]], axis=1)
            keep = (ch[pr[:, 0]] == ch[pr[:, 1]]) & (d0 >= mr_.REF_MIN)
            pr, d0 = pr[keep], d0[keep]
            k = len(pr)
            if k:
                parts.append((pr[:, 0].astype(np.int64), pr[:, 1].astype(np.int64), d0, np.full(k, mr_.REF_SIGMA),
                              np.full(k, float(reference)), np.full(k, mr_.REF_ALPHA)))
            n_ref = k
    if not parts:
        return None, dict(ss_hbonds=n_ss, reference_pairs=n_ref)
    cols = [np.concatenate([p_[i] for p_ in parts]) for i in range(6)]
    t = lambda v, dt=torch.float32: torch.as_tensor(v, device=dev, dtype=dt)   # noqa: E731
    return ((t(cols[0], torch.long), t(cols[1], torch.long)) + tuple(t(c) for c in cols[2:]),
            dict(ss_hbonds=n_ss, reference_pairs=n_ref))


def hbonds_kept(T, pairs, x) -> float | None:
    """The share of the H-bonds (O, N index pairs) still under modelrestr.SS_MAX at x."""
    from . import modelrestr as mr_
    if not len(pairs):
        return None
    xx = np.asarray(x, np.float64)
    p = np.asarray(pairs, np.int64)
    return float((np.linalg.norm(xx[p[:, 0]] - xx[p[:, 1]], axis=1) < mr_.SS_MAX).mean())


def _flexible(mr, energy, x, level, w, iters: int, ca_idx, stop_a: float) -> tuple:
    """modelrefine.lbfgs for iters iterations, in pieces of STOP_CHUNK when stop_a > 0: stopped once a piece moves
    the C-alphas (ca_idx) less than stop_a A rms. Returns (x, iterations run)."""
    if not stop_a or stop_a <= 0 or iters <= STOP_CHUNK:
        return mr.lbfgs(energy, x, level, w, iters), iters
    sel = ca_idx if len(ca_idx) else slice(None)     # (a model without polymer residues: every atom)
    done = 0
    while done < iters:
        n = min(STOP_CHUNK, iters - done)
        y = mr.lbfgs(energy, x, level, w, n)
        done += n
        moved = float((y[sel] - x[sel]).norm(dim=1).pow(2).mean().sqrt())
        x = y
        if moved < stop_a:
            break
    return x, done


def frame_order(n: int, anchor: int) -> list[tuple[int, int]]:
    """(frame, the frame it starts from): the anchor first (-1: the input), then outwards both ways."""
    out = [(anchor, -1)]
    out += [(f, f - 1) for f in range(anchor + 1, n)]
    out += [(f, f + 1) for f in range(anchor - 1, -1, -1)]
    return out


def _overlapping(P: np.ndarray, lab: np.ndarray) -> int:
    """Residues (rows of P, one atom each) closer than OVERLAP_CA_A to a residue of another body (lab)."""
    from scipy.spatial import cKDTree
    pr = cKDTree(np.asarray(P, np.float64)).query_pairs(OVERLAP_CA_A, output_type="ndarray")
    if not len(pr):
        return 0
    pr = pr[lab[pr[:, 0]] != lab[pr[:, 1]]]
    return int(len(np.unique(pr.ravel())))


def rigid_break(stretch_a: float, before: np.ndarray, after: np.ndarray, lab: np.ndarray) -> str | None:
    """Why a move of the rigid stage broke the model (None: it did not): stretch_a = the largest stretch of a bond
    between bodies; before / after = one atom per residue (C-alpha ...), lab = the residues' bodies. Broken = a link
    stretched past LINK_BREAK_A, or bodies pushed into each other (residues newly within OVERLAP_CA_A of another
    body's: more than OVERLAP_SHARE of them and OVERLAP_MIN)."""
    if stretch_a > LINK_BREAK_A:
        return f"a link between bodies stretched {stretch_a:.1f} A"
    lab = np.asarray(lab)
    new = _overlapping(after, lab) - _overlapping(before, lab)
    if new > max(OVERLAP_MIN, OVERLAP_SHARE * len(lab)):
        return f"{new} residues pushed into another body"
    return None


def adjacent_pairs(res: dict, x0: np.ndarray) -> tuple:
    """Neighbouring polymer residues of one chain bonded in the input (their atoms - res['idx'] - closer than
    ADJ_MAX_A): (i, d0) - the pairs (i, i + 1) as rows of res['idx'] and their distances in x0."""
    n = len(res["idx"])
    if n < 2:
        return np.zeros(0, np.int64), np.zeros(0)
    i = np.arange(n - 1)
    poly, ch = np.asarray(res["poly"], bool), np.asarray(res["chain"]).astype(str)
    i = i[poly[i] & poly[i + 1] & (ch[i] == ch[i + 1])]
    P = np.asarray(x0, np.float64)[np.asarray(res["idx"])]
    d0 = np.linalg.norm(P[i + 1] - P[i], axis=1)
    keep = d0 < ADJ_MAX_A
    return i[keep], d0[keep]


def chain_breaks(x: np.ndarray, res: dict, pairs: tuple) -> int:
    """How many neighbouring residues (adjacent_pairs) are CHAIN_BREAK_A or more further apart in x than in the input."""
    i, d0 = pairs
    if not len(i):
        return 0
    P = np.asarray(x, np.float64)[np.asarray(res["idx"])]
    return int((np.linalg.norm(P[i + 1] - P[i], axis=1) - d0 > CHAIN_BREAK_A).sum())


def fit_failures(history: list, quality: list | None = None, min_cc: float | None = MIN_CC) -> list:
    """The frames whose fit failed, [{frame (1-based), reasons}] in frame order: the chain broken (chain_breaks), bond
    angles torn (angle rmsd above FAIL_ANGLE_RMSD), CC_mask (atom radius: placement's, the one MIN_CC was set on) under
    min_cc, or the first frame fitted ending under the unfitted model's CC_mask in the same map (FIT_DROP)."""
    out = []
    for h in sorted(history, key=lambda h_: h_["frame"]):
        f, why = int(h["frame"]), []
        if h.get("chain_breaks"):
            why.append(f"the chain broken at {h['chain_breaks']} place{'s' if h['chain_breaks'] > 1 else ''}")
        if (h.get("angle_rmsd") or 0.0) > FAIL_ANGLE_RMSD:
            why.append(f"bond angles {h['angle_rmsd']:.1f} deg rmsd")
        cc = h.get("cc_mask")
        if quality and f < len(quality) and quality[f].get("cc_mask_atom_radius") is not None:
            cc = quality[f]["cc_mask_atom_radius"]
        if cc is not None and np.isfinite(cc):
            if min_cc is not None and cc < min_cc:
                why.append(f"CC_mask {cc:.2f}")
            elif h.get("cc_mask_input") is not None and h.get("cc_mask") is not None \
                    and h["cc_mask"] < h["cc_mask_input"] - FIT_DROP:
                why.append(f"CC_mask {h['cc_mask']:.2f}, under the unfitted model's {h['cc_mask_input']:.2f}")
        if why:
            out.append(dict(frame=f + 1, reasons=why))
    return out


def failure_warning(failed: list) -> str | None:
    """One summary warning naming the frames whose fit failed (fit_failures), or None."""
    if not failed:
        return None
    many = len(failed) > 1
    return (f"the fit failed in frame{'s' if many else ''} "
            + "; ".join(f"{x['frame']} ({', '.join(x['reasons'])})" for x in failed)
            + f": the model there is not a fit to the frame{'s' if many else ''} - check the frames' resolution "
              f"(resolution_a) and the model's placement, or fit without the rigid stage (rigid_bodies)")


def morph(model, frames: list, res_a: float, anchor: int = 0, w_elastic: float = 1.0, elastic_to: str = "start",
          cutoff_a: float = ELASTIC_CUTOFF_A, map_weight: float | None = None, iters: int = 200, trial_iters: int = 25,
          weight_grid=None, rigid_levels=RIGID_LEVELS, rigid_iters: int = 100, coarse_steps: bool = True,
          link_sigma: float = LINK_SIGMA_A, rigid_blur: float = 2.0, link_max_a: float = LINK_MAX_A,
          rigid_check: bool = True, min_cc: float | None = MIN_CC, device=None, min_body_res: int = 0,
          rigid_per_level: bool | None = None, stop_a: float | None = None, skip_coarse: bool | None = None,
          ss_weight: float | None = None, reference_weight: float | None = None, log=print) -> dict:
    """The model (a modelval.Model, hydrogens dropped) refined into each frame: frames = [(map (z, y, x), apix,
    origin_a)], every map in the model's frame. Each frame, from the input (the anchor) or its neighbour's fit:
    (1) the model's structural domains (structural_domains at the granularities rigid_levels, coarse to fine) moved as
    rigid bodies against the map blurred to 2x the resolution - soft links between bodies, a weak network, no clashes;
    every level in the first frame (from the input: perhaps a large jump), the coarsest alone in the frames after it
    (coarse_steps: small steps, where the finer bodies only bent the static part - RIGID_LEVELS' numbers; False: every
    level in every frame, for large steps such as StatePathway's state - saddle - state); the stage is undone when it
    lowers the fit at the frame's own resolution (rigid_check) - level by level, the others kept, with rigid_per_level
    (default: when coarse_steps is off); levels after the first whose bodies would average fewer than min_body_res
    residues are left out (MIN_BODY_RES);
    (2) the flexible fit (geometry + elastic network + map) at 2x, 1.4x and 1x the resolution (in pieces of
    STOP_CHUNK iterations, stopped once a piece moves the C-alphas less than stop_a A rms; skip_coarse: the frames
    after the first without the 2x level). The network's
    distances: elastic_to "fit" (this frame's rigid-body fit: the bodies keep their shape, their interfaces may
    change), "start" (the input model) or "previous" (the frame it starts from). Returns {xyz: [F arrays (n, 3)],
    model (the atoms, frame 0's coordinates), weight, pairs, history, domains}."""
    from . import gpu
    from . import modelrefine as mr
    from . import modelval as mv
    from . import restraints as rs
    t0 = time.perf_counter()
    dev = device or mv._dev()
    if gpu.is_gpu(dev):
        from .engine import cap_memory
        cap_memory(dev)
    if mv.has_alternates(model):                   # (restraints.build takes one position per atom: run_model_morph
        model = mv.one_conformer(model)            #  has chosen already; other callers get the same choice)
    T = rs.build(model)
    log(f"[morph] {rs.describe(T)}")
    res = residue_atoms(mv.subset(T.model, np.arange(T.n)))
    energy = mr.Energy(T, dev)
    x_start = torch.as_tensor(T.x0, device=dev)
    pairs = _elastic(energy, x_start, res["idx"][res["poly"]], cutoff_a, w_elastic) if w_elastic > 0 else 0
    log(f"[morph] elastic network: {pairs:,} pairs of {int(res['poly'].sum()):,} residues within {cutoff_a:g} A, "
        f"weight {w_elastic:g}, to the {elastic_to}")
    w_ss = SS_WEIGHT if ss_weight is None else float(ss_weight)
    w_rf = REFERENCE_WEIGHT if reference_weight is None else float(reference_weight)
    energy.extra, rcount = restraint_terms(T, x_start, dev, w_ss, w_rf)
    from .modelrestr import ss_hbonds
    hb0 = [(o, n) for o, n, _d in ss_hbonds(T.x0, mv.subset(T.model, np.arange(T.n)))]   # the input's, measured per frame
    if energy.extra is not None:
        log(f"[morph] restraints of the input model: {rcount['ss_hbonds']:,} helix / strand H-bonds (weight {w_ss:g}), "
            f"{rcount['reference_pairs']:,} reference pairs (weight {w_rf:g})")
    t_map = dict(bond=mr.TARGET_BOND, angle=mr.TARGET_ANGLE, rama_loss=mr.RAMA_LOSS)
    doms = structural_domains(T.x0[res["idx"]], res["chain"], tuple(rigid_levels)) if rigid_levels and rigid_iters > 0 else []
    small = [d for d in doms[1:] if len(d) / (int(d.max()) + 1) < min_body_res]
    if small:
        log(f"[morph] rigid stage: {', '.join(str(int(d.max()) + 1) for d in small)} bodies left out (under "
            f"{min_body_res} residues a body)")
        doms = [doms[0]] + [d for d in doms[1:] if len(d) / (int(d.max()) + 1) >= min_body_res]
    if elastic_to == "fit" and pairs and not doms:
        log("[morph] no rigid stage: the network's distances are each frame's start (elastic_to fit = previous; a fit as "
            "one body changes no distance)")
    if doms:
        log(f"[morph] rigid stage: the model's structural domains, {' then '.join(str(d.max() + 1) for d in doms)} bodies "
            f"(sizes {', '.join('/'.join(str(c) for c in np.bincount(d)) for d in doms)} residues)")
    xyz = [None] * len(frames)
    hist = []
    w = map_weight
    ca_idx = torch.as_tensor(res["idx"][res["poly"]], device=dev)
    rep_idx = torch.as_tensor(res["idx"], device=dev, dtype=torch.long)       # one atom per residue (rigid_break)
    adj = adjacent_pairs(res, T.x0)                                           # (chain_breaks per frame)
    from . import progress
    steps = progress.Steps(len(frames), "frames", tag="[morph]", what="frame")

    def stage(f, what):                     # a frame of a ribosome takes many minutes: say where it is
        log(f"[morph] frame {f + 1}/{len(frames)}: {what} ({time.perf_counter() - t0:.0f} s)")
    for i_f, (f, src) in enumerate(frame_order(len(frames), anchor)):
        v, apix, origin = frames[f]
        x = x_start if src < 0 else torch.as_tensor(xyz[src], device=dev, dtype=torch.float32)
        if elastic_to in ("previous", "fit") and src >= 0 and pairs:
            _set_reference(energy, x)
        # what the network's distances are this frame: "fit" without a kept rigid stage is the frame's start (a fit as
        # one body moves no distance: the network's pairs are rigid-invariant) - the previous frame, the input's for
        # the first
        ref_kind = elastic_to if elastic_to != "fit" else ("previous" if src >= 0 else "start")
        levels = [2 * res_a, 1.4 * res_a, res_a]
        skip0 = bool(SKIP_COARSE if skip_coarse is None else skip_coarse) and src >= 0
        if src < 0:
            stage(f, f"geometry alone ({T.n:,} atoms)")
            x = mr.lbfgs(energy, x, None, 0.0, trial_iters * 2)          # geometry alone first (RefineModel's start)
        h = dict(frame=f, start=src)
        last = None
        for k, lres in enumerate(levels):
            t_l = time.perf_counter()
            level = mr.MapLevel(v, apix, origin, lres, x, dev)
            h["map_level_s"] = round(h.get("map_level_s", 0.0) + time.perf_counter() - t_l, 2)
            if w is None or (src < 0 and map_weight is None):
                grid, window = (tuple(weight_grid or mr.WEIGHT_GRID), None) if last is None else mr._near_grid(last)
                stage(f, f"map weight: {len(grid)} trials at {lres:.1f} A")
                last, tr = mr._pick_weight(energy, x, level, grid, t_map, trial_iters, None, None, window=window)
                h.setdefault("trials", []).append(dict(res=round(lres, 2), weight=last, trials=tr))
                if k == len(levels) - 1:
                    w = last
                wk = last
            else:
                wk = w
            if k == 0 and doms:
                saved = (energy.ref, energy.w_ref)
                if energy.ref is None:
                    _elastic(energy, x, res["idx"][res["poly"]], cutoff_a, RIGID_ENM)
                else:
                    _set_reference(energy, x)
                    energy.w_ref = RIGID_ENM
                x_in = x
                rlevel = level if abs(rigid_blur - 2.0) < 1e-6 else mr.MapLevel(v, apix, origin, rigid_blur * res_a, x, dev)
                stretch_all = 0.0
                bd = energy.tt.bonds
                # kept only when the bodies stayed joined and the fit at the frame's own resolution rose: at 8 A the
                # bodies fitted to the 16 A map drifted apart (rmsd 4.2 A against 1.3 without the stage). per_level
                # (every level in every frame): each level on its own, the next starting from the last kept one - one
                # level that lowers the fit must not take the good moves of the others with it (6CVM hinge through
                # StatePathway: 8 bodies -370 to -440 after +80 to +250 for 2, the whole stage undone); else the stage as
                # a whole (ModelMorph's frames: per level the same at 6 A, at 8 A 3 of 4 arms 0.1-0.7 deg worse)
                per_level = (not coarse_steps) if rigid_per_level is None else bool(rigid_per_level)
                fine = mr.MapLevel(v, apix, origin, res_a, x_in, dev)
                fit_in = float((energy.zs * fine.rho(x_in)).sum())
                fit_prev, levels_done = fit_in, []
                stretch_kept = 0.0
                for d in (doms if src < 0 or not coarse_steps else doms[:1]):
                    stage(f, f"{int(d.max()) + 1} rigid bodies at {rigid_blur * res_a:.1f} A")
                    lab = torch.as_tensor(d[res["atom_res"]], device=dev)
                    x_lv = x
                    x = rigid_pieces(energy, x, rlevel, wk, d[res["atom_res"]], rigid_iters, link_sigma, clashes=False)
                    cross = lab[bd[:, 0]] != lab[bd[:, 1]]
                    stretch = float(((x[bd[cross, 0]] - x[bd[cross, 1]]).norm(dim=1) - energy.tt.bond_d[cross]).abs().max()) \
                        if bool(cross.any()) else 0.0
                    stretch_all = max(stretch_all, stretch)
                    fit_now = float((energy.zs * fine.rho(x)).sum())
                    # a move that breaks the model is undone in either mode, whatever the fit says (rigid_break)
                    broken = rigid_break(stretch, x_lv[rep_idx].detach().cpu().numpy(),
                                         x[rep_idx].detach().cpu().numpy(), d) if rigid_check else None
                    kept = broken is None and (not (per_level and rigid_check)
                                               or (fit_now >= fit_prev and stretch <= link_max_a))
                    levels_done.append(dict(bodies=int(d.max()) + 1, gain=round(fit_now - fit_prev, 2), kept=kept,
                                            moved_a=round(float((x - x_lv).norm(dim=1).pow(2).mean().sqrt()), 3),
                                            **({"broken": broken} if broken else {})))
                    if kept:
                        fit_prev = fit_now
                        stretch_kept = max(stretch_kept, stretch)
                    else:
                        x = x_lv
                gain = fit_prev - fit_in
                del fine
                h.update(rigid_gain=round(gain, 2), rigid_link_max_a=round(stretch_all, 2), rigid_levels=levels_done)
                if not per_level and rigid_check and (gain < 0 or stretch_kept > link_max_a):
                    x = x_in
                    for p in levels_done:
                        p["kept"] = False
                if not any(p["kept"] for p in levels_done):
                    h["rigid_kept"] = False
                stage(f, "rigid levels " + ", ".join(f"{p['bodies']} {'kept' if p['kept'] else 'undone'} "
                                                     f"({p['gain']:+.3g}, {p['moved_a']:.2f} A"
                                                     + (f"; it broke the model: {p['broken']}" if p.get("broken") else "")
                                                     + ")" for p in levels_done))
                energy.ref, energy.w_ref = saved
                if elastic_to == "fit" and pairs:
                    _set_reference(energy, x)
                    if any(p["kept"] for p in levels_done):
                        ref_kind = "fit"
            if k == 0 and skip0:
                del level
                continue
            stage(f, f"flexible fit at {lres:.1f} A, weight {wk:.3g}")
            x, n_it = _flexible(mr, energy, x, level, wk, iters, ca_idx, STOP_A if stop_a is None else stop_a)
            h.setdefault("iterations", []).append(n_it)
            del level
        g = mr.validate_fast(energy.tt, x)
        h.update(elastic_reference=ref_kind if pairs else None)
        hk = hbonds_kept(T, hb0, x.detach().cpu().numpy())
        h.update(hbonds_kept=None if hk is None else round(hk, 4))
        h.update(weight=w, bond_rmsd=round(g["bond_rmsd"], 4), angle_rmsd=round(g["angle_rmsd"], 2),
                 rama_outliers_pct=round(g["rama_outliers_pct"], 2), clash_score_riding=round(g["contact_score_riding"], 1),
                 moved_from_start_a=round(float((x - x_start).norm(dim=1).pow(2).mean().sqrt()), 3),
                 seconds=round(time.perf_counter() - t0, 1))
        xyz[f] = x.detach().cpu().numpy().astype(np.float64)
        h["chain_breaks"] = chain_breaks(xyz[f], res, adj)
        if src < 0 and min_cc is not None:
            # fail fast: a model that does not fit the first frame, or slid away as one body, will not fit the others
            mf = mv.subset(T.model, np.arange(T.n))
            mf.xyz = xyz[f]
            q = placement(mf, v, apix, origin, res_a)
            rm = rigid_move(T.x0[res["idx"]], xyz[f][res["idx"]])
            mf.xyz = np.asarray(T.x0, np.float64)            # the unfitted model in the same map (fit_failures)
            q0 = placement(mf, v, apix, origin, res_a)
            h.update(cc_mask=round(q["cc_mask"], 4), rigid_move_a=round(rm["rms_a"], 2),
                     cc_mask_input=round(q0["cc_mask"], 4) if np.isfinite(q0["cc_mask"]) else None)
            log(f"[morph] frame {f + 1} fitted: CC_mask {q['cc_mask']:.3f}; as one body the model moved {rm['rms_a']:.1f} A "
                f"rms ({rm['angle_deg']:.1f} deg, centre {rm['shift_a']:.1f} A)")
            if not q["cc_mask"] >= min_cc:
                raise RuntimeError(f"stopped after the first frame: the model fits frame {f + 1} with CC_mask "
                                   f"{q['cc_mask']:.2f} (under {min_cc}) - it is not in these frames (placement, hand, "
                                   f"chains?); the other frames were not fitted")
            if rm["rms_a"] > MAX_ANCHOR_MOVE * res_a:
                raise RuntimeError(f"stopped after the first frame: the fit moved the model as one body by {rm['rms_a']:.0f} A "
                                   f"rms ({rm['angle_deg']:.0f} deg, centre {rm['shift_a']:.0f} A), more than "
                                   f"{MAX_ANCHOR_MOVE:g} x the {res_a:.1f} A resolution - it was not where the density is "
                                   f"(dock it into the consensus map first); the other frames were not fitted")
        hist.append(h)
        steps(i_f + 1)
        log(f"[morph] frame {f + 1}/{len(frames)} (from {'the input' if src < 0 else f'frame {src + 1}'}): weight {w:.3g}, "
            f"moved {h['moved_from_start_a']:.2f} A rms from the start, bonds {h['bond_rmsd']:.4f}, angles "
            f"{h['angle_rmsd']:.2f} ({h['seconds']} s){steps.tail()}")
    if gpu.is_gpu(dev):
        gpu.empty_cache()
    m0 = mv.subset(T.model, np.arange(T.n))
    return dict(xyz=xyz, model=m0, weight=w, pairs=pairs, history=hist, residues=res, domains=doms,
                start=T.x0.astype(np.float64), seconds=round(time.perf_counter() - t0, 1))


def fit_quality(model, v, apix, origin, res_a: float, log=print) -> dict:
    """The fit of a frame's model: CC_mask by Phenix's definition at the frame's resolution, mean Q, per-residue CC and Q."""
    from . import modelval as mv
    r = mv.report(v, model, apix, origin, res_a=res_a, q=True, geometry=False, log=lambda *a, **k: None)
    s = r["summary"]
    keys = residue_atoms(model)["key"]
    at = {k: i for i, k in enumerate(r["residues"]["key"])}
    pos = np.array([at.get(k, -1) for k in keys])

    def col(name):
        v = np.asarray([np.nan if x is None else x for x in r["residues"][name]], float)
        return np.where(pos >= 0, v[np.clip(pos, 0, max(len(v) - 1, 0))] if len(v) else np.nan, np.nan)
    return dict(cc_mask=s.get("cc_mask"), cc_mask_atom_radius=mv.cc_calibrated(s), cc_volume=s.get("cc_volume"),
                q_mean=s.get("q_mean"),
                q_expected=s.get("q_expected"), atom_inclusion=s.get("atom_inclusion"),
                residue_cc=col("cc"), residue_q=col("q"))


def placement(model, v, apix, origin, res_a: float) -> dict:
    """How well the model sits in a map, in about a second even for a ribosome: cc_mask = the atom-radius CC_mask at
    res_a (modelval.cc_calibrated: the CC PLACED_CC / MIN_CC were set on; the report's earlier CC_mask),
    cc_mask_molecular = the report's (phenix.map_model_cc's) CC_mask, atom inclusion at the level enclosing the
    model's volume, the share of atoms inside the box."""
    from . import modelval as mv
    s = mv.report(v, model, apix, origin, res_a=res_a, q=False, geometry=False, log=lambda *a, **k: None)["summary"]
    cc = mv.cc_calibrated(s)
    return dict(cc_mask=float(cc) if cc is not None else float("nan"), cc_mask_molecular=s.get("cc_mask"),
                atom_inclusion=s.get("atom_inclusion"), atoms_in_box=s.get("atoms_in_box"))


def rigid_move(P: np.ndarray, Q: np.ndarray) -> dict:
    """The rigid part of the move P -> Q (points per residue): rms displacement of the best superposition's rigid
    motion, its turn (deg) and the centroid's shift (A)."""
    R, t = kabsch(P, Q)
    d = P @ R.T + t - P
    return dict(rms_a=float(np.sqrt((d ** 2).sum(1).mean())), angle_deg=float(np.linalg.norm(rotvec(R))),
                shift_a=float(np.linalg.norm(Q.mean(0) - P.mean(0))))


def _frame_maps(maps: list, mirrored: bool) -> list:
    from .voltools import flip_hand
    if not mirrored:
        return list(maps)
    out = []
    for a, ap, o in maps:
        f = flip_hand(a)
        out.append((f.cpu().numpy() if torch.is_tensor(f) else np.asarray(f), ap, o))
    return out


def place_model(model, maps: list, anchor: int, res_a: float, mirrored: bool, dock: str = "auto", name: str = "the model",
                log=print) -> dict:
    """The model in the frames before any frame is fitted. Its fit to the frame nearest the mean (anchor) is measured
    (placement); with dock "auto" a model under PLACED_CC there - or with "always" any model - is docked into that
    frame by FitModel's global search over every orientation and both hands (modelfit.fit_model), and the placement
    kept when it fits better. A model still under MIN_CC is refused (ValueError) with what to do. mirrored: the frames
    are taken mirrored (a fit into the mirrored consensus map); docking decides the hand itself. Returns {model,
    mirrored, before, after, docking (None or its numbers)}."""
    from .modelfit import fit_model
    t0 = time.perf_counter()
    dock = str(dock or "auto").strip().lower()
    if dock not in ("auto", "always", "off"):
        raise ValueError(f"dock {dock!r}: auto, always or off")
    a, apix, origin = maps[anchor]
    before = placement(model, *_frame_maps([maps[anchor]], mirrored)[0], res_a)
    hand = " (mirrored)" if mirrored else ""
    log(f"[morph] {name} in frame {anchor + 1}{hand}, the one nearest the mean, at {res_a:.1f} A: CC_mask "
        f"{before['cc_mask']:.3f}, atom inclusion {before['atom_inclusion']}, in the box {before['atoms_in_box']} "
        f"({time.perf_counter() - t0:.1f} s)")
    out = dict(model=model, mirrored=mirrored, before=before, after=before, docking=None)
    if dock == "always" or (dock == "auto" and not before["cc_mask"] >= PLACED_CC):
        log(f"[morph] " + ("docking it" if dock == "always" else f"not placed (CC_mask under {PLACED_CC}): docking it")
            + f" into frame {anchor + 1} - every orientation, both hands (as Fit model into map)")
        t1 = time.perf_counter()
        r = fit_model(model, a, apix, res_a, origin, search="global", check_hand=True, copies=1, log=log)
        after = placement(r["model"], *_frame_maps([maps[anchor]], r["hand_flipped"])[0], res_a)
        d = dict(cc=round(float(r["cc"]), 4), cc_other_hand=None if r["cc_other_hand"] is None else round(float(r["cc_other_hand"]), 4),
                 hand_flipped=bool(r["hand_flipped"]), confidence=(r.get("confidence") or {}).get("level"),
                 separation_sigma=(r.get("confidence") or {}).get("separation_sigma"),
                 rotation_deg=round(float(np.linalg.norm(rotvec(np.asarray(r["R"])))), 2),
                 cc_mask=round(after["cc_mask"], 4), seconds=round(time.perf_counter() - t1, 1))
        log(f"[morph] docked: cc {d['cc']:.3f}" + (f" (other hand {d['cc_other_hand']:.3f})" if d["cc_other_hand"] is not None else "")
            + f", {'MIRRORED frames' if d['hand_flipped'] else 'the frames as they are'}, confidence {d['confidence']}, "
            f"CC_mask {before['cc_mask']:.3f} -> {after['cc_mask']:.3f} ({d['seconds']} s)")
        if after["cc_mask"] > before["cc_mask"]:
            out.update(model=r["model"], mirrored=bool(r["hand_flipped"]), after=after, docking=dict(d, kept=True))
        else:
            out["docking"] = dict(d, kept=False)
            log(f"[morph] the docked placement fits no better: the model kept where it was")
    cc = out["after"]["cc_mask"]
    if not cc >= MIN_CC:
        how = (f"; a global search of every orientation in both hands found nothing better (cc {out['docking']['cc']:.2f})"
               if out["docking"] else "")
        if out["docking"]:
            todo = "is it the right model (and chains), and are the frames' pixel size and resolution right?"
        else:
            todo = ("dock it first with Fit model into map (into the consensus map), then choose that job as the model"
                    + (", or set Dock the model to auto" if dock == "off" else ""))
        raise ValueError(f"{name} is not in these frames: CC_mask {cc:.2f} in frame {anchor + 1} (the one nearest the "
                         f"mean) at {res_a:.1f} A{how}. Nothing was fitted: {todo}")
    return out


# ============================================================================================ the frames
def _modes3d_arrays(project, v):
    from .latent import PROVIDERS
    return PROVIDERS["Modes3D"]._arrays(project, v)


def moved_modes(vsum: dict, z_pts: np.ndarray) -> list:
    """The modes (0-based) the frames move along: the coordinate spans more than PATH_MOVE_SD and the mode's share of
    the frames' density change (span x the mode's sd; the modes are unit vectors) is at least MOVE_SHARE of the
    largest mode's. A path through the particles' mean coordinates in bins (or clusters) also wanders a little along
    every other mode; such a mode changes the frames by little and must not set their resolution (a 6CVM hinge path
    through five bins' means: the third, noisy mode's 19.2 A was taken, the rigid stage at 38 A broke the model)."""
    z_pts = np.asarray(z_pts, np.float64)
    if z_pts.ndim != 2 or not z_pts.size:
        return []
    ms = vsum.get("modes") or []
    span = np.ptp(z_pts, axis=0)
    sd = np.array([abs(float((ms[k].get("sd") if k < len(ms) and isinstance(ms[k], dict) else None) or 1.0))
                   for k in range(z_pts.shape[1])])
    amp = span * sd
    top = float(amp.max())
    if top <= 0:
        return []
    out = [k for k in range(len(amp)) if span[k] > PATH_MOVE_SD and amp[k] >= MOVE_SHARE * top]
    return out or [int(np.argmax(amp))]          # (a short path: the mode that moves it most)


def _moved_res(vsum: dict, z_pts: np.ndarray, filt: float) -> float:
    """The coarsest shown resolution of the modes the frames move along (moved_modes; each mode shown to where its
    halves agree)."""
    ms = vsum.get("modes") or []
    r = float(filt)
    for k in moved_modes(vsum, z_pts):
        if k < len(ms):
            r = max(r, float(ms[k].get("display_res_a") or filt))
    return r


def series_mode(project: Project, j, s) -> tuple:
    """(mode, note) of a ModeMaps series job fitted with settings s: the mode given if the series holds it; mode 0 =
    a one-mode series' own mode (noted), else mode 1. A mode the series does not hold - given, or mode 1 by default
    on a series of several other modes - is refused naming its modes (at make and at run)."""
    js = project.summary_of(j) if j.status == "finished" else {}
    made = [int(x) for x in (js.get("modes") or j.params.get("modes") or ())]
    mode = int(s.mode or 1)
    if not made or mode in made:
        return mode, None
    if int(s.mode or 0) or len(made) > 1:          # a mode given, or no single mode to take: refused
        raise ValueError(f"{f'mode {mode}' if int(s.mode or 0) else 'no mode given (0: mode 1 here)'}: "
                         f"{j.name} is a series along mode{'s' if len(made) > 1 else ''} "
                         f"{', '.join(map(str, made))} - choose {'one of them' if len(made) > 1 else 'it'} "
                         f"(or give its Modes3D job for another mode)")
    return made[0], f"mode {made[0]}: {j.name} is a series along mode {made[0]} only"


def frames_of(project: Project, ref, s) -> dict:
    """The frames of a motion job: {maps: [(map, apix, origin)], z: (F, K) latent points or None, labels, res_a,
    anchor, kind, source (the Modes3D job), poses (its consensus refinement)}."""
    from .maputil import read_mrc
    j = project.job(ref)
    if j.type == "StatePathway":
        return state_frames(project, j)
    note = None
    if j.type == "Modes3D":
        v, kind = j, "series"
        ser_n, ser_rng, mode = int(s.n_frames or 10), float(s.series_range or 2.0), int(s.mode or 1)
    elif j.type == "ModeMaps":
        v = project.job(j.params["modes3d"])
        js = project.summary_of(j) if j.status == "finished" else {}
        kind = js.get("kind") or j.params.get("kind")
        ser_n = int(j.params.get("n_frames") or 20)
        ser_rng = float(j.params.get("series_range") or 2.0)
        mode = int(s.mode or 1)
        if kind == "series":            # the series' own modes (modes empty: every mode of its Modes3D job)
            mode, note = series_mode(project, j, s)
    else:
        raise ValueError(f"{j.name}: frames come from a Modes3D or a ModeMaps (path, series, bins) job")
    vsum = project.summary_of(v)
    K = int(vsum.get("n_modes") or len(vsum.get("modes") or []))
    filt = float(vsum.get("filter_res_a") or 8.0)
    out = dict(kind=kind, source=v, job=j, K=K, note=note, mode=mode if kind == "series" else None)
    if kind == "clusters":
        raise ValueError(f"{j.name} is a clusters job: clusters have no order along a motion - use a path, a series or bins")
    if kind in ("path", "series"):
        if kind == "path":
            pts = np.asarray(project.summary_of(j).get("frames_points") or [], np.float64)
            if not len(pts):
                from .latent import parse_path, resample_path
                pts = resample_path(parse_path(j.params.get("path", ""), K), int(j.params.get("n_frames") or 20))
        else:
            if mode < 1 or mode > K:
                raise ValueError(f"mode {mode}: {v.name} has modes 1..{K}")
            pts = np.zeros((ser_n, K))
            pts[:, mode - 1] = np.linspace(-ser_rng, ser_rng, ser_n)
        mean, basis, sd, _, apix = _modes3d_arrays(project, v)
        maps = [((mean + np.tensordot(z[:K] * sd, basis, 1)).astype(np.float32), apix, np.zeros(3)) for z in pts]
        mm_ = moved_modes(vsum, pts)
        out.update(maps=maps, z=pts, labels=[f"z = ({', '.join(f'{x:.2f}' for x in z)})" for z in pts],
                   res_a=_moved_res(vsum, pts, filt), anchor=int(np.argmin((pts ** 2).sum(1))),
                   res_source=(f"the modes' resolution (where their halves agree) of the mode{'s' if len(mm_) > 1 else ''} "
                               f"the frames move along ({', '.join(str(k + 1) for k in mm_)})"), halves=None,
                   halves_note=f"the {kind}'s frames are the full set's mean and modes ({v.name} keeps no per-half "
                               f"modes)")
        return out
    if kind == "bins":
        if j.status != "finished":
            raise ValueError(f"{j.name} is not finished: its bin maps are needed")
        tab = project.summary_of(j).get("class_table") or []
        maps, z, labels, resl, halves = [], [], [], [], []
        from .modelval import _origin
        for r_ in tab:
            p = j.find(f"class{r_['cls']:02d}_map.mrc")
            if not p:
                continue
            a, ap = read_mrc(p)
            o_ = np.asarray(_origin(p, ap))
            maps.append((a.astype(np.float32), ap, o_))
            hp = [j.find(f"class{r_['cls']:02d}_half{h}_unfil.mrc") for h in (1, 2)]
            halves.append([(read_mrc(x)[0].astype(np.float32), ap, o_) for x in hp] if all(hp) else None)
            z.append(r_.get("coordinates_mean") or [0.0] * K)
            labels.append(f"bin {r_['cls']}")
            if r_.get("resolution_a"):
                resl.append(float(r_["resolution_a"]))
        if len(maps) < 2:
            raise ValueError(f"{j.name}: fewer than two bin maps")
        z = np.asarray(z, np.float64)
        ok = all(h is not None for h in halves)
        # the bins are reconstructions of their own particles, measured by their own FSC: fitted at their resolution,
        # not floored at the modes' filter (that floor fitted bins of ~3 A at a 6 A filter). One resolution for every
        # frame - the coarsest bin's - so that the frames' fits and the displacements between them compare
        own = len(resl) == len(maps)
        out.update(maps=maps, z=z, labels=labels, res_a=max(resl) if own else max([filt] + resl),
                   anchor=int(np.argmin((z ** 2).sum(1))),
                   res_source=(f"the coarsest bin's FSC resolution (bins {min(resl):.1f} - {max(resl):.1f} A; one "
                               f"resolution for every frame, so their fits compare)" if own else
                               f"the modes' filter {filt:g} A or the coarsest bin's FSC resolution (a bin has no FSC "
                               f"resolution)"),
                   frames_res_a=[float(x) for x in resl] if own else None,
                   halves=halves if ok else None,
                   halves_note=None if ok else "a bin without half maps")
        return out
    raise ValueError(f"{j.name}: unknown kind {kind!r}")


def _pm(p, e) -> str:
    return f"{p * 100:.0f} %" + (f" ± {e * 100:.0f}" if e else "")


def _kt(x, e) -> str:
    return f"{x:+.2f}" + (f" ± {e:.2f}" if e else "") + " kT"


def _states_without_halves(route, halves, info) -> str:
    """Why the states' frames are not cross-validated, naming the states without half maps (one is enough)."""
    if not any(x["reconstructed"] for x in info):
        return ("the states have no half maps (StatePathway made no reconstructions of the states: its maps are the "
                "latent model's)")
    miss = [k for k, h in zip(route, halves) if h is None]
    no_rec = [k for k, x in zip(route, info) if not x["reconstructed"]]
    one = len(miss) == 1
    return (f"state{'' if one else 's'} {', '.join(map(str, miss))} {'has' if one else 'have'} no half maps"
            + (" (no reconstruction of its own - too few core particles, or all in one half set: the latent model's "
               "map)" if set(miss) <= set(no_rec) else ""))


def state_frames(project: Project, j) -> dict:
    """The states of a StatePathway job as the frames of a motion: each state's core particles reconstructed from its
    own half sets (classNN_map.mrc, classNN_half1 / 2_unfil.mrc: the fit is cross-validated and the changes get a noise
    floor), in the order of the route (the summary's `route`: the states connected by their distances in the latent
    space or in the order the user gave, turned by the user's anchor), each labelled with its population; `states`
    holds per frame the population, dG and the barrier (the saddle's, when the two basins touch) / dG to the next
    state with their errors. A state without a reconstruction (StatePathway reconstruct off) is the latent
    model's map at its centre (frames/stateNN_latent.mrc): no half maps, not cross-validated."""
    from .maputil import read_mrc
    from .modelval import _origin
    if j.status != "finished":
        raise ValueError(f"{j.name} is not finished: its states' maps are needed")
    S = project.summary_of(j) or {}
    tab = {int(r["cls"]): r for r in S.get("class_table") or []}
    route = [int(k) for k in S.get("route") or [] if int(k) in tab]
    if len(route) < 2:
        raise ValueError(f"{j.name}: {len(route)} state{'' if len(route) == 1 else 's'} on its route - a motion needs two "
                         f"states or more (a landscape with one basin has no path)")
    lj = project.job(j.params["latent"])
    v = project.job(lj.params["modes3d"]) if lj.type == "ModeMaps" else lj
    vsum = project.summary_of(v) or {}
    axes = S.get("axes") or []
    modes = [a.get("mode") for a in axes]
    linear = v.type == "Modes3D" and all(isinstance(m_, int) for m_ in modes)
    K = int(vsum.get("n_modes") or len(vsum.get("modes") or [])) if linear else len(axes)
    sad = {}
    for x in S.get("saddles") or []:
        sad[(int(x["a"]), int(x["b"]))] = (x["barrier_from_a_kT"], x.get("barrier_from_a_err_kT"))
        sad[(int(x["b"]), int(x["a"]))] = (x["barrier_from_b_kT"], x.get("barrier_from_b_err_kT"))
    maps, halves, z, labels, resl, info = [], [], [], [], [], []
    for i, k in enumerate(route):
        r_ = tab[k]
        p = j.find(f"class{k:02d}_map.mrc")
        sm = S.get("state_maps") or []
        rec = k - 1 < len(sm) and bool(sm[k - 1])
        if not p:
            raise ValueError(f"{j.name}: state {k} has no map")
        a, ap = read_mrc(p)
        o_ = np.asarray(_origin(p, ap))
        maps.append((a.astype(np.float32), ap, o_))
        hp = [j.find(f"class{k:02d}_half{h}_unfil.mrc") for h in (1, 2)]
        halves.append([(read_mrc(x)[0].astype(np.float32), ap, np.asarray(_origin(x, ap))) for x in hp] if all(hp) else None)
        c = [float(x) for x in r_.get("centre") or [0.0] * len(axes)]
        if linear:
            zk = [0.0] * K
            for m_, x in zip(modes, c):
                if 1 <= m_ <= K:
                    zk[m_ - 1] = x
            z.append(zk)
        else:
            z.append(c)
        pop, pe = float(r_.get("population") or 0.0), r_.get("population_err")
        labels.append(f"state {k} ({_pm(pop, pe)})")
        if rec and r_.get("resolution_a"):
            resl.append(float(r_["resolution_a"]))
        row = dict(state=k, population=pop, population_err=pe, dG_kT=r_.get("dG_kT"), dG_err_kT=r_.get("dG_err_kT"),
                   particles=r_.get("particles"), resolution_a=r_.get("resolution_a") if rec else None,
                   reconstructed=rec)
        if i + 1 < len(route):
            k2 = route[i + 1]
            r2 = tab[k2]
            b_ = sad.get((k, k2))
            dg = None if r_.get("dG_kT") is None or r2.get("dG_kT") is None else float(r2["dG_kT"]) - float(r_["dG_kT"])
            e1, e2 = r_.get("dG_err_kT"), r2.get("dG_err_kT")
            de = None if e1 is None or e2 is None else float(np.hypot(e1, e2))
            row["to_next"] = dict(state=k2, dG_kT=None if dg is None else round(dg, 3),
                                  dG_err_kT=None if de is None else round(de, 3),
                                  barrier_kT=None if b_ is None else round(float(b_[0]), 3),
                                  barrier_err_kT=None if b_ is None or b_[1] is None else round(float(b_[1]), 3))
        info.append(row)
    z = np.asarray(z, np.float64)
    ok = all(h is not None for h in halves)
    rec_all = all(x["reconstructed"] for x in info)
    ref = S.get("reference_state")
    anchor = route.index(int(ref)) if ref in route else int(np.argmax([x["population"] for x in info]))
    filt = float(vsum.get("filter_res_a") or 8.0)
    land = None                                    # the landscape with the frames on it (the page's picture)
    lp = j.find("landscape.json")
    if lp:
        try:
            with open(lp, encoding="utf-8") as f:
                L = json.load(f)
            land = dict(source=j.name, grid=L.get("grid"), G=L.get("G"), G_sd=L.get("G_sd"), path=L.get("path"),
                        axes=[dict(key=a.get("key"), label=a.get("label")) for a in L.get("axes") or axes],
                        frames=[dict(state=x["state"], label=labels[i],
                                     point=[round(float(c), 4) for c in (tab[x["state"]].get("centre") or [])])
                                for i, x in enumerate(info)])
        except (OSError, ValueError, KeyError, TypeError):
            land = None
    return dict(kind="states", source=v, job=j, K=K, maps=maps, z=z, labels=labels, states=info, landscape=land,
                res_a=max(resl) if rec_all and resl else max([filt] + resl), anchor=anchor,
                res_source="the coarsest state's FSC resolution" if rec_all and resl else
                "the latent model's resolution (states without their own reconstruction)",
                halves=halves if ok else None,
                halves_note=None if ok else _states_without_halves(route, halves, info),
                route_note=f"states in the order of {j.name}'s route" + (" (directed by its anchor)" if S.get("directed")
                                                                          else " (no direction: either way round)"))


def transition_label(a: dict, b: dict) -> str:
    """'state i (p %) -> state j (p %), dG ± err' between two frames of a states job (state_frames' rows), with the
    barrier when j is the next state on the route."""
    def dg(x, y):
        if x.get("dG_kT") is None or y.get("dG_kT") is None:
            return ""
        d = float(y["dG_kT"]) - float(x["dG_kT"])
        e = None if x.get("dG_err_kT") is None or y.get("dG_err_kT") is None else float(np.hypot(x["dG_err_kT"], y["dG_err_kT"]))
        return f", ΔG {_kt(d, e)}"
    out = (f"state {a['state']} ({_pm(a['population'], a.get('population_err'))}) → state {b['state']} "
           f"({_pm(b['population'], b.get('population_err'))}){dg(a, b)}")
    nx = a.get("to_next") or {}
    if nx.get("state") == b["state"] and nx.get("barrier_kT") is not None:
        out += f", barrier {nx['barrier_kT']:.2f}" + (f" ± {nx['barrier_err_kT']:.2f}" if nx.get("barrier_err_kT") else "") + " kT"
    return out


def model_frame_shift(project: Project, frames: dict, model_job, frame_map) -> tuple[np.ndarray, str]:
    """The shift (A) that takes the model from the map it was fitted to into the frames' frame: both maps' centres
    (origin + (n // 2) apix) put on each other (the frames and the consensus share the particles' box). The map: the
    fit's (model_job) map, else the frames' consensus refinement's."""
    from .modelval import _origin
    from .voltools import job_maps
    ref = None
    if model_job is not None and model_job.params.get("map") not in (None, "", 0):
        ref = model_job.params["map"]
    else:
        p = frames["source"].params.get("poses")
        ref = p if p not in (None, "", 0) else None
    v, apix, origin = frame_map
    c_frame = np.asarray(origin, float) + (v.shape[0] // 2) * apix
    if ref is None:
        return np.zeros(3), "no reference map: the model is taken as in the frames' frame"
    try:
        jm = job_maps(project, ref, halves=False)
    except (ValueError, KeyError, OSError) as e:
        return np.zeros(3), f"the model's map could not be read ({e}): taken as in the frames' frame"
    from .voltools import cube_origin
    o = cube_origin(jm["source"], jm["apix"], jm["map"].shape[0])
    c_ref = o + (jm["map"].shape[0] // 2) * jm["apix"]
    return c_frame - c_ref, f"{jm['name']}'s frame (box {jm['map'].shape[0]} at {jm['apix']:.3f} A/px)"


# ============================================================================================ files
def write_models_cif(path: str, models: list, name: str = "morph", names: dict | None = None):
    """One mmCIF holding every frame as a model (pdbx_PDB_model_num 1..F; the frames are one model's atoms moved), with
    the label ids and the records they refer to of modelval.write_cif, and names ({chain: description}) as its entity
    records."""
    from .modelval import atom_site_lines, cif_block_name, entity_lines, label_scheme
    block = cif_block_name(name)
    lines = [f"data_{block}", "#", f"_entry.id {block}", "#"]
    if models:
        sch = label_scheme(models[0], names)
        k = 1
        for mi, m in enumerate(models):
            lines += atom_site_lines(m, sch if len(m) == len(models[0]) else label_scheme(m, names), model_num=mi + 1, first_id=k, header=mi == 0, close=mi == len(models) - 1)
            k += len(m)
        lines += entity_lines(models[0], names, sch)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def write_models_pdb(path: str, models: list):
    """MODEL / ENDMDL records, one per frame (ChimeraX: open ... coordsets true)."""
    from .modelval import write_pdb
    tmp = path + f".tmp{os.getpid()}"
    with open(path, "w", encoding="utf-8") as f:
        for mi, m in enumerate(models):
            write_pdb(tmp, m)
            with open(tmp, encoding="utf-8") as g:
                lines = [ln for ln in g if not ln.startswith("END")]
            head = ("REMARK", "SSBOND", "LINK  ")       # (the file's records: once, before the first model)
            if mi == 0:
                f.write("".join(ln for ln in lines if ln.startswith(head)))
            body = [ln for ln in lines if not ln.startswith(head)]
            f.write(f"MODEL     {mi + 1:4d}\n" + "".join(body) + "ENDMDL\n")
        f.write("END\n")
    if os.path.exists(tmp):
        os.remove(tmp)


def write_defattr(path: str, res: dict, values: np.ndarray, name: str = "moved"):
    """A ChimeraX attribute file: one value per residue (ChimeraX gives coordinate sets the first model's B-factors,
    so the per-frame B column cannot colour a played morph)."""
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"attribute: {name}\nmatch mode: 1-to-1\nrecipient: residues\n")
        for c, n, ins, v in zip(res["chain"], res["num"], res.get("ins", [""] * len(values)), values):
            f.write(f"\t/{c}:{n}{str(ins or '').strip()}\t{float(v):.3f}\n")


def write_cxc(path: str, pdb: str, maps: list, level: float, bmax: float, defattr: str | None = None):
    """ChimeraX: the model as coordinate sets and the frames' maps as a volume series, played together back and forth
    (both advance one frame per pauseFrames graphics frames; vseries play's `markers` would tie them but takes marker
    sets only), the model coloured by each residue's largest displacement from frame 1 (defattr: attribute moved)."""
    n = len(maps)
    with open(path, "w", encoding="utf-8") as f:
        f.write("# ChimeraX: open this file - the model and its map play along the motion\n")
        f.write(f"# the B-factor column of every frame = the residue's displacement from frame 1 (A)\n")
        f.write(f"open {pathmap.rel(pdb, os.path.dirname(path))} coordsets true\n")
        f.write("open " + " ".join(pathmap.rel(p, os.path.dirname(path)) for p in maps) + " vseries true\n")
        f.write(f"volume #2 level {level:.6g} style surface transparency 0.65\n")
        f.write("cartoon #1\nhide #1 atoms\n")
        if defattr:
            f.write(f"open {pathmap.rel(defattr, os.path.dirname(path))}\n")
            f.write(f"color byattribute r:moved #1 palette blue:white:red range 0,{max(bmax, 0.5):.2f}\n")
        f.write(f"coordset #1 1,{n} pauseFrames 6 loop 1000 bounce true\n")
        f.write("vseries play #2 loop true direction oscillate pauseFrames 6\n")
        f.write("view\n")


def write_displacement_csv(path: str, res: dict, ana: dict, quality: list | None):
    F, R = ana["disp0"].shape
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        head = ["chain", "residue", "name", "domain", "strain_a", "hinge"] + [f"from_first_f{k:02d}" for k in range(F)] + \
               [f"from_previous_f{k:02d}" for k in range(1, F)]
        if quality:
            head += [f"cc_f{k:02d}" for k in range(F)]
        w.writerow(head)
        for i in range(R):
            row = [res["chain"][i], res["num"][i], res["name"][i], int(ana["labels"][i]) + 1 if ana["labels"][i] >= 0 else "",
                   f"{ana['strain'][i]:.3f}", int(bool(ana["hinge"][i]))]
            row += [f"{ana['disp0'][k, i]:.3f}" for k in range(F)] + [f"{ana['step'][k, i]:.3f}" for k in range(1, F)]
            if quality:
                row += ["" if not np.isfinite(q["residue_cc"][i]) else f"{q['residue_cc'][i]:.3f}" for q in quality]
            w.writerow(row)


# ============================================================================================ figure
def morph_figure(path: str, ana: dict, quality: list | None, labels: list, title_: str):
    from .plotstyle import themed
    themed(_draw_morph)(path, ana, quality, labels, title_)


def _draw_morph(path, ana, quality, labels, title_):
    from .plotstyle import T, grid_y, plt, title, top
    F, R = ana["disp0"].shape
    fig, axs = plt.subplots(1, 3, figsize=(12.0, 3.9))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.8), bottom=0.15, wspace=0.32)
    a1, a2, a3 = axs
    im = a1.imshow(ana["disp0"].T, aspect="auto", origin="lower", cmap="magma", interpolation="nearest",
                   extent=(0.5, F + 0.5, -0.5, R - 0.5))
    hz = np.flatnonzero(ana["hinge"])
    if len(hz):
        a1.plot(np.full(len(hz), F + 0.45), hz, ls="none", marker="<", ms=3, color=T.series[1])
    a1.set_xlabel("frame")
    a1.set_ylabel("residue (file order)")
    a1.set_title("Displacement from frame 1 (Å)")
    fig.colorbar(im, ax=a1, fraction=0.05, pad=0.02)
    for b in ana["bodies"][1:]:
        a2.plot(np.arange(1, F + 1), [r["angle_deg"] for r in b["frames"]], lw=1.6, marker="o", ms=3,
                label=f"domain {b['domain']} vs {b['relative_to']}")
    for c in ana["chains"]:
        if c["relative_to"].startswith("chain"):
            a2.plot(np.arange(1, F + 1), [r["angle_deg"] for r in c["frames"]], lw=1.0, ls="--",
                    label=f"chain {c['chain']} vs {c['relative_to']}")
    if not ana["bodies"][1:] and not any(c["relative_to"].startswith("chain") for c in ana["chains"]):
        a2.text(0.5, 0.5, "one rigid body", transform=a2.transAxes, ha="center", color=T.ink2)
    else:
        a2.legend(fontsize=7, frameon=False)
    a2.set_xlabel("frame")
    a2.set_ylabel("rotation from frame 1 (°)")
    a2.set_title("Rigid bodies")
    grid_y(a2)
    if quality:
        x = np.arange(1, F + 1)
        a3.plot(x, [q["cc_mask"] for q in quality], lw=1.6, marker="o", ms=3, color=T.series[0], label="CC_mask")
        qq = [q["q_mean"] if q["q_mean"] is not None else np.nan for q in quality]
        a3.plot(x, qq, lw=1.6, marker="s", ms=3, color=T.series[2], label="Q (mean)")
        a3.set_ylim(min(0.0, np.nanmin(qq) - 0.05) if np.isfinite(np.nanmin(qq)) else 0, 1)
        a3.legend(fontsize=7, frameon=False)
    else:
        a3.text(0.5, 0.5, "not computed", transform=a3.transAxes, ha="center", color=T.ink2)
    a3.set_xlabel("frame")
    a3.set_title("Fit to each frame")
    grid_y(a3)
    title(fig, "Model along the motion", title_)
    fig.savefig(path)
    plt.close(fig)


def write_frames_trace(path: str, models: list, apix: float, origin, frame_maps: list, res: dict, ana: dict,
                       quality: list | None = None, z=None, labels=None, anchor: int = 0):
    """model_trace.json of the first frame (modelval.write_trace: the frames' voxel grid) + every frame's atoms
    (frames_xyz, the same atoms in the same order) and per-residue values per frame (disp: from frame 1, step: from
    the previous frame, cc) for the page's 3D view (web/morphview.js: modelview.js colours by `b`)."""
    from . import modelval as mv
    keep = ~np.isin(np.asarray(models[0].element).astype(str), ("H", "D"))
    reduced = bool(keep.sum() > PAGE_ATOMS)
    if reduced:
        # a large model (6YWE: 219k atoms, 10 frames = 50 MB of JSON): the page gets the backbone's ribbon atoms only
        # (C-alpha + O of proteins, P + OP1 of nucleic acids, one atom of anything else)
        nm = np.asarray(models[0].name).astype(str)
        first = np.zeros(len(nm), bool)
        first[res["idx"]] = True
        keep &= first | np.isin(nm, ("CA", "O", "P", "OP1"))
        models = [mv.subset(m, keep) for m in models]
        keep = np.ones(int(keep.sum()), bool)
    mv.write_trace(path, models[0], apix, origin, frame_maps[0])
    with open(path, encoding="utf-8") as f:
        tr = json.load(f)
    tr["backbone_only"] = reduced
    o = np.asarray(origin, float)[None]
    tr["frames_xyz"] = [np.round((m.xyz[keep] - o) / apix, 2).reshape(-1).tolist() for m in models]
    pos = {k: i for i, k in enumerate(res["key"].tolist())}
    ix = [pos.get(k, -1) for k in tr["residues"]["key"]]

    def per(a):
        a = np.asarray(a, float)
        return [[None if i < 0 or not np.isfinite(row[i]) else round(float(row[i]), 3) for i in ix] for row in a]
    tr["frames"] = len(models)
    tr["disp"] = per(ana["disp0"])
    tr["step"] = per(ana["step"])
    tr["moved"] = per(ana["disp0"].max(0)[None])[0] if ana["disp0"].size else []   # each residue's largest move (any frame)
    tr["domain"] = [None if i < 0 else int(ana["labels"][i]) + 1 for i in ix]
    tr["hinge"] = [0 if i < 0 else int(ana["hinge"][i] or ana["boundary"][i]) for i in ix]
    if quality:
        tr["cc"] = per([q["residue_cc"] for q in quality])
    tr["disp_max"] = round(float(np.percentile(ana["disp0"], 99)), 3) if ana["disp0"].size else 0.0
    tr.update(frame_maps=list(frame_maps), labels=list(labels or []), anchor=int(anchor),
              z=None if z is None else np.round(np.asarray(z, float), 4).tolist())
    with open(path, "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(tr), f, separators=(",", ":"))


# ============================================================================================ the job
@dataclass
class ModelMorphSettings:
    model: str = ""                 # the atomic model in the frame of the consensus map: a PDB id or a .pdb / .cif file;
                                    # empty: the model of the model input (a fit)
    chains: str = ""                # only these chains (e.g. "A, B"); empty: the whole model
    drop_chains: str = ""           # leave these chains out (e.g. "B, C": partners the frames do not hold); auto: the
                                    # chains chainsupport.py finds absent from the frame nearest the mean after the model
                                    # is placed there (a morph pulls a chain without density into its neighbours')
    dock: str = "auto"              # the model's fit to the frame nearest the mean is measured first (CC_mask at the
                                    # frames' resolution): "auto" docks a model that is not placed there (CC_mask under
                                    # PLACED_CC) by Fit model into map's global search, every orientation and both hands;
                                    # "always" docks any model; "off" takes it
                                    # as given. A model under MIN_CC after that is refused before anything is fitted
    mode: int = 0                   # series (a Modes3D input or a ModeMaps series): the mode whose series is fitted; 0:
                                    # a one-mode ModeMaps series' own mode, else mode 1 (a series of several modes
                                    # without mode 1: refused, give one of them)
    n_frames: int = 10              # a Modes3D input: frames of the series made here
    series_range: float = 2.0       # a Modes3D input: from -range to +range standard deviations along the mode
    resolution_a: float = 0.0       # the frames' resolution (blur of the map target); 0: the shown resolution (where
                                    # their halves agree) of the modes the frames move along (moved_modes), for bins
                                    # the coarsest bin's FSC resolution
    elastic_weight: float = 1.0     # weight of the elastic network (0: none; larger: the model bends less). On the
                                    # simulated 15 deg hinge (scripts/modelmorph_eval.py maps, 6 A, no noise, from the
                                    # unturned model) 0 - 10 recovered 14.79 - 12.78 deg: a stiffer network lags;
                                    # docs/wiki/modelmorph.md
    elastic_to: str = "fit"         # the network's distances: "fit" (the frame's rigid-body fit: bodies keep their
                                    # shape; with the rigid stage off or undone in a frame, the frame's start - a fit as
                                    # one body changes no distance - so "previous"), "start" (the input model) or
                                    # "previous" (the frame the fit starts from)
    elastic_cutoff_a: float = 10.0  # residue pairs closer than this (A) are tied
    map_weight: float = 0.0         # the map's weight; 0: RefineModel's whole-model trials on the first frame, then fixed
    iters: int = 200                # L-BFGS iterations per blur level and frame (100 lagged behind a 10 degree turn)
    rigid_bodies: str = "2,4"       # first stage of every frame: the model's structural domains moved as rigid bodies,
                                    # these many, coarse to fine (the flexible fit alone turns a domain slowly); "": off
    domains: str = "auto"           # rigid bodies: "auto" (from the motion), "chains", or groups of ranges
                                    # "A:1-200, A:300-350; A:201-299; B"
    max_domains: int = 4            # auto: at most this many bodies
    validate: bool = True           # per frame: CC_mask and Q-scores of the model against the frame
    fit_half: str = "auto"          # the frames the model is fitted to: auto = half map 1 of each frame when every frame
                                    # has half maps (ModeMaps bins: a reconstruction per bin), so the other half measures
                                    # overfitting (CC_mask / Q work vs free per frame); 1 or 2: that half; full: the full
                                    # maps. Series and paths are made from the full set's modes: not cross-validated
    frame_kind: str = "series"      # a Modes3D input: "series" = maps along `mode` made from the mean and the mode
                                    # (fast; the full set's modes, so not cross-validated and no noise floor for the
                                    # changes between frames) or "bins" = reconstructions of the particles in n_bins bins
                                    # along `mode` (a ModeMaps bins job queued first; each bin has half maps, so the fit is
                                    # cross-validated and the frame nearest the mean, fitted to both halves, gives the
                                    # changes a noise floor). A ModeMaps input is used as it is
    n_bins: int = 4                 # frame_kind bins: bins along the mode (equal numbers of particles)
    gpus: str = "auto"              # GPUs: "auto" (one free) or a list like "0"
    truncate: str = "off"           # the frames' models written with side chains removed: cb (kept to CB) or ca (a CA
                                    # trace: frames of 8 - 20 A carry no side chains); off: as fitted


def explorer_list(project: Project, job) -> dict:
    """For the volume explorer of a Modes3D / ModeMaps job: the ModelMorph jobs on it (its own, or on a ModeMaps job of
    the same Modes3D) with their trace files, and the finished jobs holding a fitted model (for "Fit the model along
    this path")."""
    from .modelval import MODEL_JOBS, model_file
    job = project.job(job)
    # a ModeMaps job's family is its Modes3D's
    root = project.job(job.params["modes3d"]) if job.type != "Modes3D" and job.params.get("modes3d") else job
    rows = project.jobs()
    fam = {root.id} | {int(r.id) for r in rows.itertuples() if r.type == "ModeMaps"
                       and int(json.loads(r.params).get("modes3d", -1) or -1) == root.id}
    out, models = [], []
    for r in rows.itertuples():
        if r.type == "ModelMorph":
            p = json.loads(r.params)
            if int(p.get("frames", -1)) in fam:
                j = project.job(int(r.id))
                tr = j.find("model_trace.json") if r.status == "finished" else None
                s = project.summary_of(j) if r.status == "finished" else {}
                out.append(dict(job=j.name, status=r.status, frames_job=int(p["frames"]), frames=s.get("frames"),
                                kind=s.get("kind"), trace=project.rel(tr) if tr else None,
                                max_displacement_a=s.get("max_displacement_a"), cc_mask_median=s.get("cc_mask_median"),
                                own=int(p["frames"]) == job.id))
        elif r.type in MODEL_JOBS and r.status == "finished" and model_file(project.job(int(r.id))):
            models.append(dict(job=project.job(int(r.id)).name, type=r.type))
    out.sort(key=lambda d: (not d["own"], d["job"]))
    return dict(morphs=out, models=models[::-1], supported=job.type in MORPH_SOURCES)


MORPH_SOURCES = ("Modes3D", "ModeMaps")     # latent jobs whose frames ModelMorph takes


def queue_from_explorer(project: Project, job, points=None, n_frames: int = 12, model_job=None, model: str = "",
                        elastic_weight: float = 1.0, label: str = "") -> dict:
    """The explorer's "Fit the model along this path": a ModeMaps path through points (queued; or this job's own frames
    when it is a path / series / bins job and no points are given) and a ModelMorph job queued on it."""
    from .latent import path_job
    from .scheduler import queue_job
    job = project.job(job)
    if job.type not in MORPH_SOURCES:
        raise ValueError(f"Model along a motion fits the frames of a Modes3D or ModeMaps job; {job.name} is a "
                         f"{job.type} job (its path's frames are written as files, which it does not take)")
    if points:
        frames = project.job(path_job(project, job, points, n_frames, label)["job"])
    elif job.type == "ModeMaps" and (project.summary_of(job).get("kind") or job.params.get("kind")) in ("path", "series", "bins"):
        frames = job
    else:
        raise ValueError("draw a path first (Path, then click points on the scatter)")
    if model_job in (None, "", 0) and not str(model or "").strip():
        raise ValueError("choose a fitted model (a Fit model / Refine model job) or give a PDB id / file")
    inputs = {"frames": frames.id}
    if model_job not in (None, "", 0):
        inputs["model_job"] = project.job(model_job).id
    s = dict(elastic_weight=float(elastic_weight))
    if str(model or "").strip():
        s["model"] = str(model).strip()
    j = queue_job(project, "ModelMorph", inputs, s, label)
    return dict(job=j.name, status=j.status, frames=frames.name)


def queue_from_states(project: Project, job, model_job=None, model: str = "", label: str = "") -> dict:
    """The StatePathway page's "Models of the states": a ModelMorph job on its states (their reconstructions along the
    route), queued, with the pathway's own model (its model setting, chains, or its model input) unless one is given."""
    j = project.job(job)
    if j.type != "StatePathway":
        raise ValueError(f"{j.name} is not a StatePathway job")
    if j.status != "finished":
        raise ValueError(f"{j.name} is not finished")
    ps = j.params or {}
    if model_job in (None, "", 0) and not str(model or "").strip():
        model, model_job = str(ps.get("model") or "").strip(), ps.get("model_job")
    if model_job in (None, "", 0) and not str(model or "").strip():
        raise ValueError("choose the model to fit (a Fit model / Refine model job, or a PDB id / file): "
                         f"{j.name} was run without one")
    from .statepath import STATE_MODEL_KEYS, StatePathwaySettings
    sps = settings_of(j, StatePathwaySettings)           # (the fit settings the pathway's own models job takes)
    new = queue_states_job(project, j, model_job, model, str(ps.get("chains") or ""),
                           {k: getattr(sps, k) for k in STATE_MODEL_KEYS}, label=label)
    return dict(job=new.name, status=new.status, frames=j.name)


def queue_states_job(project: Project, j, model_job=None, model: str = "", chains: str = "", values: dict | None = None,
                     label: str = ""):
    """A ModelMorph job on a StatePathway job's states, queued (the pathway may still be running: it starts when that
    has finished). StatePathway queues it itself when it was given a model - the one path by which a pathway's states
    get models."""
    from .scheduler import queue_job
    j = project.job(j)
    inputs = {"frames": j.id}
    if model_job not in (None, "", 0):
        inputs["model_job"] = project.job(model_job).id
    s = dict(values or {})
    if str(model or "").strip():
        s["model"] = str(model).strip()
    if str(chains or "").strip():
        s["chains"] = str(chains).strip()
    return queue_job(project, "ModelMorph", inputs, s, label or f"states_of{j.id:03d}")


def _levels(text) -> tuple:
    """"2,4" -> (2, 4); "" / "0" / "off" -> () (no rigid stage)."""
    t = str(text or "").replace(";", ",").strip().lower()
    if t in ("", "0", "off", "none"):
        return ()
    try:
        ks = tuple(sorted({int(x) for x in t.split(",") if x.strip()}))
    except ValueError:
        raise ValueError(f"rigid_bodies {text!r}: numbers of bodies such as 2,4 (empty: no rigid stage)")
    if any(k < 2 or k > 64 for k in ks):
        raise ValueError(f"rigid_bodies {text!r}: each between 2 and 64")
    return ks


def fit_work_half(v, have_halves: bool) -> int:
    """The fit_half setting: the half map (1 / 2) every frame is fitted to, 0 the full maps (auto: 1 with halves)."""
    t = str(v if v is not None else "auto").strip().lower()
    if t in ("", "auto"):
        return 1 if have_halves else 0
    if t in ("full", "0", "none", "off"):
        return 0
    if t in ("1", "2"):
        if not have_halves:
            raise ValueError(f"fit_half {v}: the frames have no half maps (ModeMaps bins and reconstructed StatePathway states have them): auto or full")
        return int(t)
    raise ValueError(f"fit_half {v!r}: auto, 1, 2 or full")


def _one_state_frames(project: Project, pathway, s: "ModelMorphSettings"):
    """Frames for a StatePathway that found one state: no states to order, but the motion within its basin is still
    there along the pathway's reproducible mode. The frames become the pathway's latent job's - a ModeMaps path / series
    / bins job as it is; a Modes3D job (or a clusters ModeMaps job's Modes3D) as bins along that mode, reusing a ModeMaps
    bins job along it that exists already. A one-state landscape over several modes cannot say which to follow: refused,
    naming the modes. Returns (frames job, settings)."""
    import dataclasses
    S = project.summary_of(pathway) or {}
    modes = [int(a["mode"]) for a in S.get("axes") or [] if a.get("mode")]
    lj = project.job(pathway.params["latent"])
    lkind = ((project.summary_of(lj) or {}).get("kind") if lj.status == "finished" else None) or lj.params.get("kind")
    if lj.type == "ModeMaps" and lkind in ("bins", "path", "series"):
        return lj, s
    v = project.job(lj.params["modes3d"]) if lj.type == "ModeMaps" else lj
    if v.type != "Modes3D":
        raise ValueError(f"{pathway.name} found one state: frames along its latent model need a Modes3D or ModeMaps "
                         f"job (its latent job {lj.name} is a {lj.type})")
    if len(modes) != 1:
        raise ValueError(f"{pathway.name} found one state over modes {', '.join(map(str, modes)) or '?'}: choose "
                         f"{v.name} as the frames and the mode to follow")
    mode = modes[0]
    for r in reversed(list(project.jobs("ModeMaps").itertuples())):   # a bins job along that mode made already (newest)
        j = project.job(int(r.id))
        if (j.status not in ("failed", "cancelled")
                and int(j.params.get("modes3d") or 0) == v.id and j.params.get("kind") == "bins"
                and [int(m) for m in (j.params.get("modes") or [])] == [mode]):
            return j, dataclasses.replace(s, mode=mode)
    return v, dataclasses.replace(s, mode=mode, frame_kind="bins")


def model_morph_job(project: Project, frames, model_job=None, s: ModelMorphSettings = None, label: str = "") -> Job:
    from .modelval import is_pdb_id, model_file
    if isinstance(model_job, ModelMorphSettings):
        s, model_job, label = model_job, None, s if isinstance(s, str) else label
    s = s or ModelMorphSettings()
    if not s.model and model_job in (None, "", 0):
        raise ValueError("Model along a motion: give the model (a PDB id or a .pdb / .cif file) or a job holding one")
    if s.elastic_to not in ("fit", "start", "previous"):
        raise ValueError(f"elastic_to {s.elastic_to!r}: fit, start or previous")
    _levels(s.rigid_bodies)
    fit_work_half(s.fit_half, True)
    from .modelrefine import check_truncate
    check_truncate(s.truncate, 0.0, False, "Model along a motion")
    fj = project.job(frames)
    if fj.type not in ("Modes3D", "ModeMaps", "StatePathway"):
        raise ValueError(f"{fj.name}: frames come from a Modes3D, a ModeMaps or a StatePathway job")
    kind = (project.summary_of(fj).get("kind") if fj.status == "finished" else None) or fj.params.get("kind")
    along = None
    if fj.type == "StatePathway" and fj.status == "finished":
        route = (project.summary_of(fj) or {}).get("route")
        if route is not None and len(route) < 2:     # one basin: the motion within it, along the pathway's own mode
            along = fj
            fj, s = _one_state_frames(project, fj, s)
            kind = (project.summary_of(fj).get("kind") if fj.status == "finished" else None) or fj.params.get("kind")
    if fj.type == "ModeMaps" and kind == "clusters":
        raise ValueError(f"{fj.name} is a clusters job: clusters have no order along a motion - use a path, a series or bins")
    if fj.type == "ModeMaps" and kind == "series":
        series_mode(project, fj, s)                 # (a mode the series does not hold: refused now, not at run)
    fk = str(s.frame_kind or "series").strip().lower()
    if fk not in ("series", "bins"):
        raise ValueError(f"frame_kind {s.frame_kind!r}: series or bins")
    if fk == "bins" and fj.type == "Modes3D" and int(s.n_bins) < 2:
        raise ValueError(f"n_bins {s.n_bins}: at least 2 bins along the mode")
    mj = None
    if model_job not in (None, "", 0):
        mj = project.job(model_job)
        if not model_file(mj) and mj.status == "finished":
            raise ValueError(f"Model along a motion: {mj.name} holds no atomic model")
    if fk == "bins" and fj.type == "Modes3D":       # reconstructed frames: a ModeMaps bins job queued first, fitted when done
        n_modes = int(fj.params.get("n_modes") or (project.summary_of(fj) or {}).get("n_modes") or 1)
        mode = int(s.mode or 1)                     # (0: mode 1 for a Modes3D input)
        if not 1 <= mode <= n_modes:
            raise ValueError(f"mode {s.mode}: {fj.name} has modes 1..{n_modes}")
        from .scheduler import queue_job, queueing_lane
        fj = queue_job(project, "ModeMaps", {"modes3d": fj.id}, dict(kind="bins", modes=[mode], n_bins=int(s.n_bins)),
                       f"bins{int(s.n_bins)}_mode{mode}_on{fj.id:03d}", lane=queueing_lane())   # (where the morph runs)
    params, ins = dict(params_of(s), frames=fj.id), [fj]
    if along is not None:
        params["frames_from"] = along.id
    if mj is not None:
        params["model_job"] = mj.id
        ins.append(mj)
    m = s.model.strip()
    tag = (m.upper() if is_pdb_id(m) else os.path.splitext(os.path.basename(m))[0]) if m else f"model{params.get('model_job', 0):03d}"
    return project.new_job("ModelMorph", params, ins, label or f"{tag}_along{fj.id:03d}")


@logged
def run_model_morph(project: Project, job, log=print) -> dict:
    from . import modelval as mv
    from .modelrefine import input_model
    job = project.job(job)
    s = settings_of(job, ModelMorphSettings)
    t0 = time.time()
    warnings = []
    fr = frames_of(project, job.params["frames"], s)
    if fr.get("note"):
        log(f"[morph] {fr['note']}")
    res_a = float(s.resolution_a or fr["res_a"])
    mj = project.job(job.params["model_job"]) if job.params.get("model_job") not in (None, "", 0) else None
    path, model = mv.resolve_model(project, s, job.params.get("model_job"), log=log)
    fit_frame = None                           # (a model file given with a fit job: the fit's map frame, one candidate)
    if mj is not None and s.model.strip():     # the coordinates are the file's (resolve_model): its frame and hand are
        warnings.append(f"the model setting ({s.model.strip()}) is used, not {mj.name}'s model: {mj.name}'s hand is "
                        f"not applied to it, and its map frame only where the file fits better there (as Landscape "
                        f"and pathway does)")
        log(f"[morph] {warnings[-1]}")
        fit_frame = model_frame_shift(project, fr, mj, fr["maps"][fr["anchor"]])
        mj = None                              # not the fit job's - a placed file was moved / mirrored by another fit
    from . import chainsupport as cs
    drop_auto = str(s.drop_chains or "").strip().lower() == "auto"
    model = input_model(cs.split(model, s.chains, "" if drop_auto else s.drop_chains))
    from .modelgeom import WATER
    model = mv.subset(model, np.flatnonzero(~np.isin(model.resname.astype(str), WATER)))   # (waters: not at these resolutions)
    if mv.has_alternates(model):                   # one conformer per residue: the frames are coordinate sets of one atom
        n_all = len(model)                         # list, and at a motion's resolutions alternates are not resolved
        model = mv.one_conformer(model)
        alt_note = (f"alternate conformers: each residue's highest-occupancy one followed, {n_all - len(model):,} atoms "
                    "of the others left out of the frames (the frames are coordinate sets of one atom list, and a "
                    "motion's resolutions do not resolve alternates)")
        log(f"[morph] {alt_note}")
        warnings.append(alt_note)
    shift, frame_src = model_frame_shift(project, fr, mj, fr["maps"][fr["anchor"]])
    if fit_frame is not None and np.abs(fit_frame[0] - shift).max() > 1e-3:
        # the file's frame is not known: the consensus map's (a file alone) or the fit's map's (a copy of that fit's
        # model, e.g. placed in a region bin) - the one it fits in the anchor frame (a 30 A shift is no close call)
        cc = [placement(mv.moved(model, np.eye(3), sh) if np.abs(sh).max() > 1e-3 else model,
                        *fr["maps"][fr["anchor"]], res_a)["cc_mask"]
              for sh in (shift, fit_frame[0])]
        log(f"[morph] the model file in {frame_src}: CC_mask {cc[0]:.3f}; in {fit_frame[1]}: CC_mask {cc[1]:.3f}")
        if cc[1] > cc[0]:
            shift, frame_src = fit_frame[0], fit_frame[1] + " (the model file fits there)"
    if np.abs(shift).max() > 1e-3:
        model = mv.moved(model, np.eye(3), shift)
    mirrored = bool(mj is not None and ((project.summary_of(mj) or {}).get("hand_flipped")
                                        or mv.mirrored_fit(project, mj) is not None))   # (or a refinement of such a fit)
    name = (s.model.strip().upper() if mv.is_pdb_id(s.model.strip()) else os.path.basename(path)) if s.model.strip() else (
        mj.name if mj is not None else os.path.basename(path))
    pl = place_model(model, fr["maps"], fr["anchor"], res_a, mirrored, s.dock, name, log=log)
    model, mirrored, docking = pl["model"], pl["mirrored"], pl["docking"]
    chain_sup = None
    try:                                           # each chain against the frame the model is placed in
        av, a_ap, a_o = _frame_maps([fr["maps"][fr["anchor"]]], mirrored)[0]
        S = cs.measure(av, model, a_ap, a_o, res_a, q=False, log=log)
        log("[morph] " + cs.text(S).replace("\n", "\n[morph] "))
        chain_sup = cs.summary(S)
        if drop_auto:
            drop = cs.resolve_drop("auto", S)
            chain_sup["dropped"] = drop
            if drop:
                log(f"[morph] drop_chains auto: {', '.join(drop)} left out (no density for them in the frame)")
                model = cs.split(model, "", drop)
    except ValueError:
        raise
    except Exception as e:                         # noqa: BLE001 - the numbers never stop a morph
        log(f"[morph] chain support not measured: {type(e).__name__}: {e}")
    maps = view = _frame_maps(fr["maps"], mirrored)        # view: the frames as written (full maps)
    # cross-validation: the frames' half maps (bins) - the model fitted to one half of every frame, the other half free
    wh = fit_work_half(s.fit_half, fr.get("halves") is not None)
    # what saw the other half before the work half was chosen (the anchor frame's full map): that half is then not
    # independent of the fit, and the job says so - in the log, the summary and its records - instead of calling it free
    full_used = ([f"the docking search (placement and hand, {'kept' if docking.get('kept') else 'compared'}) in "
                  f"frame {fr['anchor'] + 1}'s full map"] if docking else [])
    if chain_sup and "dropped" in chain_sup:       # (the auto decision, also one that kept every chain)
        full_used.append(f"drop_chains auto ({'chains ' + ', '.join(chain_sup['dropped']) + ' left out' if chain_sup['dropped'] else 'every chain kept'} "
                         f"on frame {fr['anchor'] + 1}'s full map)")
    free = "other" if full_used else "free"        # the name of the other half's scores in the records
    tested = bool(wh) and not full_used and bool(s.validate)   # = cross_validation.tested and the frames' label
    free_maps = None
    if wh:
        maps = _frame_maps([h[wh - 1] for h in fr["halves"]], mirrored)
        free_maps = _frame_maps([h[2 - wh] for h in fr["halves"]], mirrored)
        log(f"[morph] cross-validated: the model is fitted to half map {wh} of every frame, half map {3 - wh} is free"
            if tested else
            f"[morph] not cross-validated: the model is fitted to half map {wh} of every frame; half map {3 - wh} is "
            + (f"not free ({'; '.join(full_used)} used both half maps)" if full_used else
               "not scored (validate off)"))
    cv_note = None if wh else ("not cross-validated: " + ("fit_half full" if str(s.fit_half).strip().lower() == "full"
                                                          else fr.get("halves_note") or "the frames have no half maps"))
    upstream = (f"{mj.name} placed the model in its map (a map of both half sets)" if mj is not None else
                "the given model's own placement (not known to this job)")
    if mirrored:
        why = ("the global search placed it there" if docking and docking["kept"] else
               f"{mj.name} placed it in the mirrored consensus map" if mj is not None else "")
        warnings.append(f"the model fits the MIRRORED frames ({why}): every frame was mirrored (z about the centre voxel) "
                        f"so that model and maps agree - frames/frame_NN.mrc and morph.cxc hold the mirrored frames; "
                        f"the motion's own maps have the other hand")
    log(f"[morph] {os.path.basename(path)}: {len(model):,} atoms into {len(maps)} frames of {fr['job'].name} "
        f"({fr['kind']}), {res_a:.1f} A ({fr['res_source'] if not s.resolution_a else 'given'}); model from {frame_src}"
        + (f", moved {np.linalg.norm(shift):.2f} A" if np.abs(shift).max() > 1e-3 else ""))
    r = morph(model, maps, res_a, fr["anchor"], s.elastic_weight, s.elastic_to, s.elastic_cutoff_a,
              s.map_weight or None, s.iters, rigid_levels=_levels(s.rigid_bodies), log=log)
    res = r["residues"]
    F = len(maps)
    traj = np.stack([x[res["idx"]] for x in r["xyz"]])
    dom = None
    if (s.domains or "").strip().lower() == "chains":
        ch = list(dict.fromkeys(res["chain"].tolist()))
        dom = np.array([ch.index(c) for c in res["chain"]])
    else:
        dom = parse_domains(s.domains, res)
    ana = motion_analysis(traj, res, dom, s.max_domains)
    # per-frame fit
    quality = None
    if s.validate:
        quality = []
        for f in range(F):
            m = mv.subset(r["model"], np.arange(len(r["model"])))
            m.xyz = r["xyz"][f]
            q = fit_quality(m, maps[f][0], maps[f][1], maps[f][2], res_a)
            try:                                   # MolProbity's clashscore of the frame (hydrogens placed: modelgeom.clashes)
                from . import modelgeom as mg
                cl = mg.clashes(m, mg.residues(m))
                q["clash_score"] = cl["score"] if cl["kind"] == "all-atom" else None
            except Exception:                      # noqa: BLE001 - a number of the table, never the job's failure
                q["clash_score"] = None
            if free_maps is not None:
                qf = fit_quality(m, free_maps[f][0], free_maps[f][1], free_maps[f][2], res_a)
                q.update({f"cc_mask_{free}": qf["cc_mask"], f"q_mean_{free}": qf["q_mean"]})
            quality.append(q)
            log(f"[morph] frame {f + 1}: CC_mask {q['cc_mask']:.3f}, Q {q['q_mean'] if q['q_mean'] is not None else float('nan'):.3f}"
                + (f" (half {wh}); {free} half: CC_mask {q[f'cc_mask_{free}']:.3f}, Q {q[f'q_mean_{free}'] or float('nan'):.3f}"
                   if free_maps is not None else ""))
    # files: models (B = displacement from frame 1), maps, ChimeraX, csv, json, figure
    models = []
    disp_atom = []
    keep = np.arange(len(r["model"]))
    trunc = None
    if str(getattr(s, "truncate", "off") or "off").lower() != "off":
        from . import sidechains as sc
        keep = sc.truncation_keep(r["model"], s.truncate)
        trunc = dict(level=str(s.truncate).lower(), atoms_before=int(len(r["model"])), atoms_after=int(len(keep)))
        log(f"[morph] frames written truncated to {trunc['level'].upper()}: {trunc['atoms_before']:,} -> "
            f"{trunc['atoms_after']:,} atoms")
    for f in range(F):
        m = mv.subset(r["model"], np.arange(len(r["model"])))
        m.xyz = r["xyz"][f]
        m.b = ana["disp0"][f][res["atom_res"]].astype(np.float32)
        if trunc is not None:
            m = mv.subset(m, keep)
        models.append(m)
        disp_atom.append(m.b)
    fd = os.path.join(job.path, "frames")
    os.makedirs(fd, exist_ok=True)
    frame_files = []
    from .modes import surface_level
    for f in range(F):
        mv.write_pdb(os.path.join(fd, f"frame_{f:02d}.pdb"), models[f])
        p = os.path.join(fd, f"frame_{f:02d}.mrc")
        project.write_mrc(p, view[f][0], view[f][1], "float16", origin_a=view[f][2])   # (where the model sits)
        frame_files.append(p)
    write_models_cif(job.out("morph.cif"), models, job.name)
    write_models_pdb(job.out("morph.pdb"), models)
    write_defattr(job.out("moved.defattr"), res, ana["disp0"].max(0))
    write_cxc(job.out("morph.cxc"), job.out("morph.pdb"), frame_files, surface_level(view[fr["anchor"]][0]),
              float(np.percentile(ana["disp0"], 99)), job.out("moved.defattr"))
    write_displacement_csv(job.out("displacement.csv"), res, ana, quality)
    # the page's trace: C-alpha per frame (modelview.js) + per-residue values
    with open(job.out("morph_trace.json"), "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(dict(
            frames=F, keys=res["key"].tolist(), chain=res["chain"].tolist(), num=res["num"].tolist(),
            ca=[np.round(t, 2).tolist() for t in traj], disp0=np.round(ana["disp0"], 3).tolist(),
            step=np.round(ana["step"], 3).tolist(), strain=np.round(ana["strain"], 3).tolist(),
            domain=(ana["labels"] + 1).tolist(), hinge=ana["hinge"].astype(int).tolist(),
            cc=None if not quality else [[None if not np.isfinite(x) else round(float(x), 3) for x in q["residue_cc"]] for q in quality],
            z=None if fr["z"] is None else np.round(fr["z"], 4).tolist(), labels=fr["labels"],
            frame_maps=[project.rel(p) for p in frame_files], anchor=fr["anchor"])), f)
    res_t = res
    if trunc is not None:                          # the residues' C-alpha indices in the truncated frames
        inv = np.full(len(r["model"]), -1, np.int64)
        inv[keep] = np.arange(len(keep))
        res_t = dict(res, idx=inv[np.asarray(res["idx"], np.int64)])
    write_frames_trace(job.out("model_trace.json"), models, maps[0][1], maps[0][2], [project.rel(p) for p in frame_files],
                       res_t, ana, quality, z=fr["z"], labels=fr["labels"], anchor=fr["anchor"])
    tag = f"{job.name} · {fr['job'].name} ({fr['kind']}) · {F} frames · {res_a:.1f} Å"
    morph_figure(job.out("morph.png"), ana, quality, fr["labels"], tag)
    frames_tab = []
    for f in range(F):
        h = next(x for x in r["history"] if x["frame"] == f)
        row = dict(frame=f + 1, label=fr["labels"][f], z=None if fr["z"] is None else [round(float(x), 3) for x in fr["z"][f]],
                   started_from=h["start"] + 1 if h["start"] >= 0 else 0,
                   rms_from_first_a=round(float(np.sqrt((ana["disp0"][f] ** 2).mean())), 3),
                   max_from_first_a=round(float(ana["disp0"][f].max()), 3),
                   rms_from_previous_a=round(float(np.sqrt((ana["step"][f] ** 2).mean())), 3),
                   bond_rmsd=h["bond_rmsd"], angle_rmsd=h["angle_rmsd"], rama_outliers_pct=h["rama_outliers_pct"],
                   clash_score_riding=h.get("clash_score_riding", h.get("clash_score")))   # (the restraints' count)
        if fr.get("frames_res_a"):                     # (bins: each frame's own FSC resolution; fitted at frames_res_a)
            row["resolution_a"] = round(float(fr["frames_res_a"][f]), 2)
        if quality:
            q = quality[f]
            if q.get("clash_score") is not None:       # MolProbity's all-atom clashscore of the frame's model
                row.update(clash_score=q["clash_score"], clash_kind="all-atom")
            row.update(cc_mask=None if q["cc_mask"] is None else round(float(q["cc_mask"]), 4),
                       q_mean=None if q["q_mean"] is None else round(float(q["q_mean"]), 4),
                       residues_cc_below_0_5=int(np.sum(np.nan_to_num(q["residue_cc"], nan=1.0) < 0.5)))
            for k_ in (f"cc_mask_{free}", f"q_mean_{free}"):
                if k_ in q:
                    row[k_] = None if q[k_] is None else round(float(q[k_]), 4)
        frames_tab.append(row)
    if quality:
        cc = np.array([q["cc_mask"] for q in quality], float)
        low = [f + 1 for f in range(F) if cc[f] < np.nanmedian(cc) - 0.1]
        if low:
            warnings.append(f"frame{'s' if len(low) > 1 else ''} {', '.join(map(str, low))} fit{'' if len(low) > 1 else 's'} "
                            f"clearly worse than the others (CC_mask < median - 0.1): the density does not support the model there")
    steps = np.array([r_["rms_from_previous_a"] for r_ in frames_tab[1:]], float)
    if len(steps) >= 3 and steps.max() > 0.5 and steps.max() > JUMP_RATIO * np.median(steps):
        k = int(np.argmax(steps)) + 1
        warnings.append(f"the model jumps between frames {k} and {k + 1} ({steps.max():.1f} Å rms against a median step of "
                        f"{np.median(steps):.1f} Å): the frames may fade density from one place to another (a linear mode "
                        f"shows a motion larger than the resolution that way) rather than move it - more frames or bins "
                        f"along the mode, or a path through the particles' own coordinates, show it better")
    failed = fit_failures(r["history"], quality)  # a frame whose fit failed is said, never passed on silently
    if failed:
        warnings.append(failure_warning(failed))
    vs = project.summary_of(fr["source"])
    moved = [k + 1 for k in range(fr["K"]) if fr["z"] is not None and float(np.ptp(fr["z"][:, k])) > PATH_MOVE_SD]
    noise = [m["mode"] for m in vs.get("modes") or [] if m["mode"] in moved and m.get("half_cc") is not None
             and m["half_cc"] < 0.5]
    if noise:
        warnings.append(f"the frames move along mode{'s' if len(noise) > 1 else ''} {', '.join(map(str, noise))}, which "
                        f"{'do' if len(noise) > 1 else 'does'} not reproduce between the half sets: that motion is noise")
    bodies = [dict(b, frames=None, span=None, angle_deg=round(float(b["angle_deg"]), 2), axis=b["span"]["axis"],
                   point=b["span"]["point"], translation_a=b["span"]["translation_a"]) for b in ana["bodies"]]
    span = f"frames {ana['compared'][0] + 1} → {ana['compared'][1] + 1}"
    summ = dict(frames=F, kind=fr["kind"], frames_job=fr["job"].name, modes3d=fr["source"].name,
                model=pathmap.rel(path, project.root) if str(path).startswith(str(project.root)) else path,
                model_frame=frame_src, shift_a=[round(float(x), 3) for x in shift], atoms=int(len(r["model"])),
                placement_cc_mask=round(pl["before"]["cc_mask"], 4), placed_cc_mask=round(pl["after"]["cc_mask"], 4),
                docking=docking, frames_mirrored=mirrored, chain_support=chain_sup,
                anchor_cc_mask=next((h_.get("cc_mask") for h_ in r["history"] if h_["start"] < 0), None),
                residues=int(len(res["idx"])), frames_res_a=round(res_a, 2),
                frames_res_source="given (resolution_a)" if s.resolution_a else fr["res_source"],
                anchor_frame=fr["anchor"] + 1,
                elastic_weight=s.elastic_weight, elastic_to=s.elastic_to, elastic_pairs=r["pairs"],
                map_weight=r["weight"], max_displacement_a=round(float(ana["disp0"].max()), 2),
                rms_displacement_a=round(float(np.sqrt(((traj[ana["compared"][1]] - traj[ana["compared"][0]]) ** 2)
                                                       .sum(-1).mean())), 2),
                compared=span, domains=len(ana["bodies"]), domain_source=ana["domain_source"], bodies=bodies,
                chains=[dict(c, frames=None, span=None, angle_deg=c["span"]["angle_deg"],
                             translation_a=c["span"]["translation_a"]) for c in ana["chains"]],
                hinges=ana["hinge_ranges"][:40], flexible=ana["flexible_ranges"][:40], boundaries=ana["boundary_ranges"][:40],
                strain_threshold_a=ana["strain_threshold_a"], frames_table=frames_tab, failed_frames=failed,
                seconds_fit=r["seconds"], warnings=warnings)
    if trunc is not None:
        summ["truncation"] = trunc
    summ["fitted_against"] = f"half map {wh} of each frame" if wh else "the frames' full maps"
    summ["frames_label"] = frames_label(fr["kind"], tested)   # (= cross_validation.tested)
    if job.params.get("frames_from") not in (None, "", 0):   # a one-state StatePathway: the motion within its basin
        pw = project.job(int(job.params["frames_from"]))
        summ["frames_from"] = pw.name
        summ["frames_from_note"] = (f"{pw.name} found one state; the frames follow its mode {s.mode} within that basin "
                                    f"({project.job(job.params['frames']).name}), not states with populations")
    if fr.get("states"):                         # a StatePathway's states: population, dG and the step to the next
        summ.update(states=fr["states"], route_note=fr.get("route_note"))
        if fr.get("landscape"):
            with open(job.out("states_landscape.json"), "w", encoding="utf-8") as f:
                json.dump(mv._jsonable(fr["landscape"]), f)
    if wh and quality:
        cw = np.array([q["cc_mask"] for q in quality], float)
        cf = np.array([np.nan if q.get(f"cc_mask_{free}") is None else q[f"cc_mask_{free}"] for q in quality], float)
        summ["cross_validation"] = dict(
            tested=tested, work=f"half map {wh}", **{free: f"half map {3 - wh}"},
            **({"free_not_independent": full_used} if full_used else {}),
            scope=f"this job's fit only: {upstream}",
            cc_mask_work_median=round(float(np.nanmedian(cw)), 4),
            **{f"cc_mask_{free}_median": round(float(np.nanmedian(cf)), 4),
               f"work_minus_{free}_median": round(float(np.nanmedian(cw - cf)), 4)},
            note=(("" if tested else "not cross-validated: ")
                  + f"per frame CC_mask / Q on the half map fitted (cc_mask, q_mean in the frames table) and on the "
                  f"other (cc_mask_{free}, q_mean_{free})" + (f"; the other half is NOT free: {'; '.join(full_used)} "
                                                              f"used the full map before the halves were split"
                                                              if full_used else "")))
        if full_used:
            warnings.append(f"cross-validation not independent: {'; '.join(full_used)} used both half maps, so half "
                            f"map {3 - wh}'s scores are not free scores")
    else:
        summ["cross_validation"] = dict(tested=False, note=cv_note or "not cross-validated (validate off)")
    if quality:
        summ.update(cc_mask_min=round(float(np.nanmin(cc)), 4), cc_mask_median=round(float(np.nanmedian(cc)), 4),
                    q_mean_median=round(float(np.nanmedian([q["q_mean"] for q in quality if q["q_mean"] is not None] or [np.nan])), 4))
    if F >= 2:                                     # what changes between the frames (morphcontacts.py)
        try:
            from . import morphcontacts as mc
            meta = mc.meta_from_analysis(res, ana)
            half = None
            a0 = fr["anchor"]
            if wh and free_maps is not None:       # the noise floor: the anchor fitted again, to its other half map
                tf = time.time()
                log(f"[morph] noise floor: frame {a0 + 1} fitted again from the same start, to half map {3 - wh} "
                    f"(map weight {r['weight']:.3g} as fitted)")
                r2 = morph(model, [free_maps[a0]], res_a, 0, s.elastic_weight, s.elastic_to, s.elastic_cutoff_a,
                           r["weight"], s.iters, rigid_levels=_levels(s.rigid_bodies), log=lambda *a: None)
                if len(r2["model"]) == len(r["model"]):
                    mh = mv.subset(r["model"], np.arange(len(r["model"])))
                    mh.xyz = r2["xyz"][0]
                    if trunc is not None:
                        mh = mv.subset(mh, keep)
                    half = (models[a0], mh, wh)
                    summ["noise_fit_seconds"] = round(time.time() - tf, 1)
            out = mc.write_job(job, models, meta, res_a, summ, a0 + 1, summ["frames_label"], half, log=log)
            summ["contacts"] = mc.short(out["overview"], out["first"])
            cn = out["first"]["counts"]
            log(f"[morph] frame 1 -> {F}" + (" (above the noise floor)" if half else " (no noise floor)") + ": " + "; ".join(
                f"{mc.KIND_LABEL[k]}s {cn[k]['gained']} gained, {cn[k]['lost']} lost ({cn[k]['gained_findings'] + cn[k]['lost_findings']} "
                f"findings)" for k in mc.KINDS) + f" ({out['overview']['seconds']} s)")
        except Exception as e:                     # noqa: BLE001 - the comparison never stops a finished morph
            log(f"[morph] contact changes not computed: {type(e).__name__}: {e}")
    with open(job.out("morph.json"), "w", encoding="utf-8") as f:
        json.dump(mv._jsonable(dict(summary=summ, bodies=ana["bodies"], chains=ana["chains"], history=r["history"])), f)
    summ["seconds"] = round(time.time() - t0, 1)
    for w in warnings:
        log(f"[morph] warning: {w}")
    log(f"[morph] {F} frames, {len(ana['bodies'])} bodies ({ana['domain_source']}), largest move "
        f"{summ['max_displacement_a']} A; " + "; ".join(f"domain {b['domain']}: {b['angle_deg']:.1f} deg" for b in bodies[1:])
        + f" ({summ['seconds']} s)")
    project.set_status(job, "finished", mv._jsonable(summ))
    return summ


def frames_label(kind: str, cross_validated: bool) -> str:
    """How the frames were made, as the summary and the page say it: a series / path is the full set's mean and modes
    (never cross-validated); bins are reconstructions (cross-validated when fitted to half maps)."""
    if kind in ("bins", "states"):
        return f"{kind} (reconstructed, " + ("cross-validated)" if cross_validated else "not cross-validated)")
    return f"{kind or 'series'} (not cross-validated)"


def remake_with_bins(project: Project, job, n_bins: int | None = None, label: str = "") -> dict:
    """A series / path ModelMorph job made again on reconstructed frames: a ModeMaps bins job along the mode it moves
    along most (a series: its mode) queued on the same Modes3D job, and a ModelMorph on it with the same model and
    settings (frame_kind bins: fitted to half maps, with a noise floor)."""
    from .scheduler import queue_job
    j = project.job(job)
    if j.type != "ModelMorph":
        raise ValueError(f"{j.name} is not a Model along a motion job")
    s = settings_of(j, ModelMorphSettings)
    if j.params.get("frames") in (None, "", 0):
        raise ValueError(f"{j.name} has no frames job to make bins from")
    fj = project.job(j.params["frames"])
    if fj.type == "StatePathway":
        raise ValueError(f"{j.name} is fitted to reconstructed frames already ({fj.name}'s states)")
    kind = fj.params.get("kind") if fj.type == "ModeMaps" else "series"
    if fj.type == "ModeMaps" and ((project.summary_of(fj) or {}).get("kind") or kind) == "bins":
        raise ValueError(f"{j.name} is fitted to reconstructed frames already ({fj.name}, bins)")
    v = fj if fj.type == "Modes3D" else project.job(fj.params["modes3d"])
    mode = int(s.mode or 1)
    if not int(s.mode or 0) and kind == "series" and fj.type == "ModeMaps":    # 0: a one-mode series' own mode
        made = [int(x) for x in ((project.summary_of(fj) or {}).get("modes") or fj.params.get("modes") or ())]
        mode = made[0] if len(made) == 1 else mode
    z = [r_.get("z") for r_ in (project.summary_of(j) or {}).get("frames_table") or [] if r_.get("z")]
    if kind == "path" and z:                       # the mode the path moves along most
        mode = int(np.argmax(np.ptp(np.asarray(z, float), axis=0))) + 1
    import dataclasses
    values = {f.name: getattr(s, f.name) for f in dataclasses.fields(ModelMorphSettings) if f.name != "gpus"}
    values.update(frame_kind="bins", mode=mode, n_bins=int(n_bins or s.n_bins or 4), fit_half="auto")
    inputs = {"frames": v.id}
    if j.params.get("model_job") not in (None, "", 0):
        inputs["model_job"] = int(j.params["model_job"])
    new = queue_job(project, "ModelMorph", inputs, values, label or f"{(j.label or 'morph')[:40]}_bins")
    return dict(job=new.name, status=new.status, frames=project.job(new.params["frames"]).name, mode=mode,
                n_bins=values["n_bins"])


def key(s: dict) -> str:
    if not s.get("frames"):
        return ""
    out = f"{s['frames']} frames · {s.get('frames_res_a', s.get('resolution_a', 0)):g} Å · max move {s.get('max_displacement_a', 0):.1f} Å"
    if s.get("frames_label"):
        out += f" · {s['frames_label']}"
    rot = [b for b in (s.get("bodies") or [])[1:]]
    if rot:
        out += " · " + ", ".join(f"{b['angle_deg']:.1f}°" for b in rot[:3])
    if s.get("cc_mask_min") is not None:
        out += f" · CC {s['cc_mask_min']:.2f}–{s.get('cc_mask_median', 0):.2f}"
    return out + warn_mark(s)


def spec():
    """The ModelMorph entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    from .modelval import MODEL_JOBS
    return JobSpec("ModelMorph", "an atomic model refined into each frame of a motion (a path, a series along a mode, or "
                   "bins along it), each frame from its neighbour's fit, with geometry restraints and an elastic network "
                   "to the start: a multi-model file, per-residue displacement, rigid bodies, hinges, the fit per frame",
                   ModelMorphSettings,
                   (Input("frames", ("Modes3D", "ModeMaps", "StatePathway"),
                          doc="the motion: a ModeMaps job (path, series or bins), a Modes3D job (a series along `mode`, or "
                              "bins along it) or a StatePathway job (its states' reconstructions along its route)"),
                    Input("model_job", MODEL_JOBS, optional=True, require=("model",), doc="a job holding the model fitted to the consensus map; "
                                                                     "or the model setting")),
                   model_morph_job, run_model_morph, key=key, figures=("morph.png",), holds=())
