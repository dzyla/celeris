# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Tilt-series alignment (tomo_align.py), landmarks followed through the series: patch tracking, contours seeded on
corners and tracked both ways, positions measured again on a solution."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "tomo_align")          # (this file's code runs in tomo_align's namespace: modparts.include)

from typing import TYPE_CHECKING
import math

import numpy as np
import torch
import torch.nn.functional as Fn

from .tomo_io import tilt_matrices
from .tomo_align_images import _disk, _patches, _wide_offset, match, seed_landmarks, stretch_matrix
from .tomo_align_solve import Solution

if TYPE_CHECKING:
    from .tomo_align import TomoAlignSettings


def track(images: list[torch.Tensor], tilt_deg: np.ndarray, psi: float, shifts: np.ndarray, apix: float,
          s: TomoAlignSettings, log=None):
    """Seed and track landmarks: observations (n, 5) = (landmark, tilt, u_x, u_y, ncc), the corrected shifts and the
    number of landmarks."""
    dev = images[0].device
    T = len(images)
    order = np.argsort(tilt_deg)
    ref = int(order[np.argmin(np.abs(tilt_deg[order]))])
    pos = int(np.flatnonzero(order == ref)[0])
    fid_a = s.fiducial_nm * 10.0
    patch_a = s.patch_a or (2.5 * fid_a if fid_a > 0 else 640.0)
    p = max(8, int(round(patch_a / apix / 2)) * 2)
    S = max(2, int(round(s.search_a / apix)))
    W = p + 2 * S
    mask = _disk(p, 0.45 * p, dev)
    h, w = images[0].shape
    margin = (p / 2 + 2) * apix
    seeds = seed_landmarks(images[ref], apix, s.n_landmarks, fid_a, p, margin + S * apix)
    M = len(seeds)
    if M < 3:
        raise ValueError(f"only {M} landmarks found on the 0-degree tilt")
    shifts = shifts.copy()
    # references: fiducial mode - the mean bead (refined twice); patch mode - each landmark's own patch
    refs0 = _patches(images[ref], seeds, p, apix)
    if fid_a > 0:
        for _ in range(2):
            tmpl = refs0.mean(0, keepdim=True).expand(M, -1, -1)
            off, c = match(tmpl, _patches(images[ref], seeds, W, apix), mask)
            seeds = seeds + off * apix
            refs0 = _patches(images[ref], seeds, p, apix)
        tmpl = refs0.mean(0)
    A2 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
    # landmark 3D positions: from the seed (height 0) at the reference tilt
    P = np.zeros((M, 3))
    P[:, :2] = np.linalg.solve(A2[ref][:, :2], (seeds.cpu().numpy() - shifts[ref]).T).T
    obs = [np.c_[np.arange(M), np.full(M, ref), seeds.cpu().numpy(), np.ones(M)]]
    last = {m: (ref, seeds[m]) for m in range(M)}         # each landmark's latest observation (tilt, position)
    seen = {m: [(ref, seeds.cpu().numpy()[m])] for m in range(M)}

    def refit(m):
        """Landmark m's 3D position from its observations (weak prior on height 0)."""
        rows, ys = [], []
        for t, u in seen[m]:
            rows.append(A2[t])
            ys.append(u - shifts[t])
        D = np.concatenate(rows + [np.array([[0, 0, 1e-3]])])
        y = np.concatenate(ys + [np.zeros(1)])
        P[m] = np.linalg.lstsq(D, y, rcond=None)[0]

    coarse = shifts.copy()
    for side in (range(pos + 1, T), range(pos - 1, -1, -1)):
        prev = ref
        # each side starts from the reference tilt: in patch mode a landmark's reference is its latest observation, and
        # after the first side that is the far end of the series (+40 deg vs -2 deg on the patch: 0 matches on real data)
        last = {m: (ref, seeds[m]) for m in range(M)}
        for k in side:
            t = int(order[k])
            # the coarse shifts are a chain: the correction found for the previous tilt carries over
            shifts[t] = coarse[t] + (shifts[prev] - coarse[prev])
            prev = t
            pred = np.einsum("ij,mj->mi", A2[t], P) + shifts[t]
            inside = (np.abs(pred[:, 0]) < w // 2 * apix - margin - S * apix) & \
                     (np.abs(pred[:, 1]) < h // 2 * apix - margin - S * apix)
            idx = np.flatnonzero(inside)
            if len(idx) == 0:
                continue
            if fid_a > 0:
                refs = tmpl[None].expand(len(idx), -1, -1)
            else:                                      # each landmark's patch in its latest tilt, stretched to t
                refs = []
                for m in idx:
                    tl, ul = last[m]
                    Mx = torch.as_tensor(stretch_matrix(psi, tilt_deg[t], tilt_deg[tl]), device=dev, dtype=torch.float32)
                    refs.append(_patches(images[tl], ul[None], p, apix, Mx)[0])
                refs = torch.stack(refs)
            ctr = torch.as_tensor(pred[idx], device=dev, dtype=torch.float32)
            off, c = match(refs, _patches(images[t], ctr, W, apix), mask)
            off, c = off.cpu().numpy() * apix, c.cpu().numpy()
            good = c > s.min_ncc
            if good.sum() >= 3:                        # the tilt's shift: the median landmark offset
                d = np.median(off[good], axis=0)
                shifts[t] += d
                off = off - d
            ok = good & (np.linalg.norm(off, axis=1) < 0.6 * S * apix)
            for j, m in enumerate(idx):
                if ok[j]:
                    u = np.einsum("ij,j->i", A2[t], P[m]) + shifts[t] + off[j]
                    obs.append(np.array([[m, t, u[0], u[1], c[j]]]))
                    seen[m].append((t, u))
                    last[m] = (t, torch.as_tensor(u, device=dev, dtype=torch.float32))
                    refit(m)
    obs = np.concatenate(obs)
    if log:
        log(f"[tomo align] {M} landmarks, {len(obs)} observations on {T} tilts (patch {p} px, search {S} px)")
    return obs, shifts, M, dict(patch=p, search=S, template=(tmpl.cpu().numpy() if fid_a > 0 else None), ref=ref)


# --------------------------------------------------------------------------------------------- contour tracking
# Texture patches without gold (tracker "contours"): what failed with patches seeded once on the 0-deg tilt and followed
# to the ends (tracker "seeded"; EMPIAR-10988 TS_027, diagnosed with scripts/tomo_align_diag.py): the highest-variance
# patches are lamella edges and contamination blobs (an edge lets the match slide along it), a landmark lost once is
# never replaced (26 of 60 left at -50 deg), and a patch of a thick lamella is not one rigid 3D point over 100 deg: its
# content lies at several heights, so its projection changes with the tilt (the tracked positions disagreed with IMOD's
# alignment by 4 - 41 Å per tilt, systematically, and measuring them again against the 0-deg patch found nothing at all).
# Instead (the idea of IMOD's patch tracking: short contours between neighbouring views): patches on a grid, scored by
# the structure tensor's smaller eigenvalue (texture in two directions, not an edge), each followed from tilt to tilt
# with its neighbouring tilt as the reference, kept only when matching back from the new position returns to the old
# one (forward-backward check), new patches seeded where the followed ones thinned out, and every followed track cut into
# pieces of contour_len tilts overlapping by contour_overlap (IMOD's patch tracking: 16 and 4), each piece its own 3D
# point in the adjustment.
MIN_CONTOUR = 5                          # pieces with fewer observations are left out
BACK_TOL_PX = 1.5                        # forward-backward check: matching back lands within this many pixels
RESEED_BELOW = 0.75                      # seed again where fewer than this share of the target is still followed
MAX_MISSES = 2                           # tilts in a row a patch may fail to match before it is given up
SEED_MAX_Z = 0.0                         # > 0: no seeds where the band-passed image's local power stands this many
                                         # robust sd above its median (contamination, lamella edges); 0: off


def corner_score(img: torch.Tensor, patch: int) -> torch.Tensor:
    """Smaller eigenvalue of the structure tensor averaged over half a patch (Shi & Tomasi): high where the image
    varies in two directions, low on edges (along which a match slides) and in flat areas."""
    gy, gx = torch.gradient(img)
    k = max(3, (patch // 2) | 1)
    pool = lambda x: Fn.avg_pool2d(x[None, None], k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]
    jxx, jyy, jxy = pool(gx * gx), pool(gy * gy), pool(gx * gy)
    return (jxx + jyy) / 2 - torch.sqrt(((jxx - jyy) / 2) ** 2 + jxy ** 2)


def seed_cells(score: torch.Tensor, apix: float, cell: int, margin_px: int, taken_a: np.ndarray | None = None,
               floor: float = 0.25) -> np.ndarray:
    """One seed per grid cell (cell px wide) inside the margin: the cell's highest score, unless a followed patch
    (taken_a (n, 2) Å) lies in the cell or the cell's best is below floor x the median of the cells' bests (featureless
    areas: empty ice, carbon). Positions (k, 2) Å from the image centre."""
    h, w = score.shape
    ny, nx = (h - 2 * margin_px) // cell, (w - 2 * margin_px) // cell
    if ny < 1 or nx < 1:
        return np.zeros((0, 2))
    y0 = (h - ny * cell) // 2
    x0 = (w - nx * cell) // 2
    blk = score[y0:y0 + ny * cell, x0:x0 + nx * cell].reshape(ny, cell, nx, cell).permute(0, 2, 1, 3).reshape(ny, nx, -1)
    v, i = blk.max(-1)
    v, i = v.cpu().numpy(), i.cpu().numpy()
    keep = v > floor * np.median(v)
    if taken_a is not None and len(taken_a):
        cx = np.floor((taken_a[:, 0] / apix + w // 2 - x0) / cell).astype(int)
        cy = np.floor((taken_a[:, 1] / apix + h // 2 - y0) / cell).astype(int)
        ok = (cx >= 0) & (cx < nx) & (cy >= 0) & (cy < ny)
        keep[cy[ok], cx[ok]] = False
    gy, gx = np.nonzero(keep)
    ii = i[gy, gx]
    py = y0 + gy * cell + ii // cell
    px = x0 + gx * cell + ii % cell
    return np.c_[(px - w // 2) * apix, (py - h // 2) * apix].astype(np.float64)


def _grid_cell(h: int, w: int, margin_px: int, target: int) -> int:
    """Cell size (px) giving about 1.5 x target cells inside the margin."""
    area = max(1, (h - 2 * margin_px) * (w - 2 * margin_px))
    return max(4, int(math.sqrt(area / (1.5 * max(1, target)))))


def track_contours(images: list[torch.Tensor], tilt_deg: np.ndarray, psi: float, shifts: np.ndarray, apix: float,
                   s: TomoAlignSettings, log=None, rigid_seeds: np.ndarray | None = None):
    """Texture patches followed from each tilt to the next one outwards (see corner_score's section). rigid_seeds (k, 2)
    Å: patches on the tilt nearest 0 deg (gold beads) followed like the others but kept whole, one landmark each: a
    bead is a rigid point, and long tracks tie the series together. Observations (n, 5) =
    (piece, tilt, u_x, u_y, ncc), the corrected shifts, the number of pieces and info (patch, search, ref, tracks)."""
    dev = images[0].device
    T = len(images)
    order = np.argsort(tilt_deg)
    ref = int(order[np.argmin(np.abs(tilt_deg[order]))])
    pos = int(np.flatnonzero(order == ref)[0])
    patch_a = s.patch_a or 640.0
    p = max(8, int(round(patch_a / apix / 2)) * 2)
    S = max(2, int(round(s.search_a / apix)))
    W = p + 2 * S
    Sb = max(2, int(math.ceil(2 * BACK_TOL_PX)))
    Wb = p + 2 * Sb
    mask = _disk(p, 0.45 * p, dev)
    h, w = images[0].shape
    margin_px = int(p / 2 + S + 2)
    lim = np.array([w // 2, h // 2]) * apix - (p / 2 + S + 2) * apix
    target = max(8, int(s.n_landmarks))
    cell = _grid_cell(h, w, margin_px, target)
    scores = {}

    def score_of(t):
        if t not in scores:
            sc = corner_score(images[t], p)
            if SEED_MAX_Z > 0:
                k = max(3, (p // 2) | 1)
                e = Fn.avg_pool2d((images[t] ** 2)[None, None], k, stride=1, padding=k // 2, count_include_pad=False)[0, 0]
                med = e.median()
                z = (e - med) / ((e - med).abs().median() * 1.4826 + 1e-12)
                sc = torch.where(z > SEED_MAX_Z, torch.zeros_like(sc), sc)
            scores[t] = sc
        return scores[t]
    A2 = tilt_matrices(np.zeros(T), tilt_deg, np.full(T, psi))[:, :2]
    shifts = shifts.copy()
    coarse = shifts.copy()
    tracks: list[dict] = []                            # each: obs {tilt: (u (2,), ncc)}, the side it is followed on

    def start(t, xy, sides):
        for u in xy:
            tracks.append(dict(obs={t: (np.asarray(u, float), 1.0)}, sides=sides))

    if rigid_seeds is not None and len(rigid_seeds):
        start(ref, rigid_seeds, (1, -1))
        for tr in tracks:
            tr["rigid"] = True
    start(ref, seed_cells(score_of(ref), apix, cell, margin_px,
                          np.array([tr["obs"][ref][0] for tr in tracks]).reshape(-1, 2)), (1, -1))

    def predict(tr, t):
        """Where the track's feature should be in tilt t: from its 3D fit once it spans a few degrees, else its last
        position moved by the stretch onto t (height 0)."""
        ts = np.array(sorted(tr["obs"], key=lambda k: abs(tilt_deg[k] - tilt_deg[t])))[:8]
        if len(ts) >= 2 and np.ptp(tilt_deg[ts]) >= 3.0:
            D = np.concatenate([A2[k] for k in ts] + [np.array([[0, 0, 1e-3]])])
            y = np.concatenate([tr["obs"][k][0] - shifts[k] for k in ts] + [np.zeros(1)])
            P = np.linalg.lstsq(D, y, rcond=None)[0]
            return A2[t] @ P + shifts[t]
        k = int(ts[0])
        return stretch_matrix(psi, tilt_deg[k], tilt_deg[t]) @ (tr["obs"][k][0] - shifts[k]) + shifts[t]

    n_back = n_tried = 0
    for side, steps in ((1, range(pos + 1, T)), (-1, range(pos - 1, -1, -1))):
        for tr in tracks:
            tr["misses"] = 0
            tr["last"] = ref if ref in tr["obs"] and side in tr["sides"] else None
        prev = ref
        for k in steps:
            t = int(order[k])
            shifts[t] = coarse[t] + (shifts[prev] - coarse[prev])
            act = [tr for tr in tracks if side in tr["sides"] and tr["last"] is not None and tr["misses"] < MAX_MISSES]
            # seed again at the previous tilt where the followed patches thinned out
            if len(act) < RESEED_BELOW * target:
                taken = np.array([tr["obs"][tr["last"]][0] for tr in act if tr["last"] == prev]).reshape(-1, 2)
                xy = seed_cells(score_of(prev), apix, cell, margin_px, taken)
                n0 = len(tracks)
                start(prev, xy, (side,))
                for tr in tracks[n0:]:
                    tr["misses"], tr["last"] = 0, prev
                act = act + tracks[n0:]
            prev = t
            if not act:
                continue
            pred = np.array([predict(tr, t) for tr in act])
            inside = (np.abs(pred) < lim).all(1)
            idx = np.flatnonzero(inside)
            for j in np.flatnonzero(~inside):
                act[j]["last"] = None                  # left the field
            if not len(idx):
                continue
            la = np.array([act[j]["last"] for j in idx])
            u_la = np.array([act[j]["obs"][act[j]["last"]][0] for j in idx])
            refs = torch.empty((len(idx), p, p), device=dev)
            for a in np.unique(la):                    # references: each track's last observation, stretched onto t
                sel = np.flatnonzero(la == a)
                Mx = torch.as_tensor(stretch_matrix(psi, tilt_deg[t], tilt_deg[a]), device=dev, dtype=torch.float32)
                refs[torch.as_tensor(sel, device=dev)] = _patches(images[a], torch.as_tensor(u_la[sel], device=dev,
                                                                                           dtype=torch.float32), p, apix, Mx)
            ctr = torch.as_tensor(pred[idx], device=dev, dtype=torch.float32)
            off, c = match(refs, _patches(images[t], ctr, W, apix), mask)
            off, c = off.cpu().numpy() * apix, c.cpu().numpy()
            good = c > s.min_ncc
            need = max(3, (len(idx) + 1) // 2)
            if s.retrack and good.sum() < need and len(idx) >= 3:   # most missed: the tilt's offset from wider windows
                d = _wide_offset(refs, images[t], ctr, p, S, apix, mask, s.min_ncc, need)
                if d is not None:                      # (kept only when more patches match there)
                    ctr2 = torch.as_tensor(pred[idx] + d, device=dev, dtype=torch.float32)
                    off2, c2 = match(refs, _patches(images[t], ctr2, W, apix), mask)
                    off2, c2 = off2.cpu().numpy() * apix, c2.cpu().numpy()
                    if (c2 > s.min_ncc).sum() > good.sum():
                        shifts[t] += d
                        pred[idx] += d
                        off, c, good = off2, c2, c2 > s.min_ncc
            if good.sum() >= 3:                        # the tilt's shift: the median offset
                d = np.median(off[good], axis=0)
                shifts[t] += d
                pred[idx] += d
                off = off - d
            found = pred[idx] + off
            # forward-backward: the patch found in t, stretched back, must land on the reference position
            back = torch.empty((len(idx), p, p), device=dev)
            fnd = torch.as_tensor(found, device=dev, dtype=torch.float32)
            for a in np.unique(la):
                sel = np.flatnonzero(la == a)
                Mx = torch.as_tensor(stretch_matrix(psi, tilt_deg[a], tilt_deg[t]), device=dev, dtype=torch.float32)
                back[torch.as_tensor(sel, device=dev)] = _patches(images[t], fnd[torch.as_tensor(sel, device=dev)], p,
                                                                  apix, Mx)
            wins = torch.empty((len(idx), Wb, Wb), device=dev)
            for a in np.unique(la):
                sel = np.flatnonzero(la == a)
                wins[torch.as_tensor(sel, device=dev)] = _patches(images[a], torch.as_tensor(u_la[sel], device=dev,
                                                                                           dtype=torch.float32), Wb, apix)
            ob, cb = match(back, wins, mask)
            ob = ob.cpu().numpy()
            back_ok = np.linalg.norm(ob, axis=1) <= BACK_TOL_PX
            n_tried += int(good.sum())
            n_back += int((good & ~back_ok).sum())
            ok = good & back_ok & (np.linalg.norm(off, axis=1) < 0.8 * S * apix)
            for j, jj in enumerate(idx):
                tr = act[jj]
                if ok[j]:
                    tr["obs"][t] = (found[j], float(c[j]))
                    tr["last"], tr["misses"] = t, 0
                else:
                    tr["misses"] += 1
    # tracks cut into overlapping pieces, each its own landmark; the cuts staggered from track to track, so that no
    # tilt is a boundary of every piece
    rows, n_piece, piece_track = [], 0, []
    L = int(s.contour_len) if s.contour_len > 0 else T
    step = max(1, L - max(0, min(int(s.contour_overlap), L - 1)))
    rng = np.random.default_rng(0)
    for i_tr, tr in enumerate(tracks):
        ts = sorted(tr["obs"], key=lambda k: tilt_deg[k])
        if len(ts) < MIN_CONTOUR:
            continue
        first = -int(rng.integers(0, step)) if len(ts) > L and not tr.get("rigid") else 0
        if tr.get("rigid"):                            # one landmark: the whole track
            for k in ts:
                u, c = tr["obs"][k]
                rows.append([n_piece, k, u[0], u[1], c])
            n_piece += 1
            piece_track.append(i_tr)
            continue
        a = first
        while a < len(ts):
            part = ts[max(0, a):a + L]
            if len(part) >= MIN_CONTOUR:
                for k in part:
                    u, c = tr["obs"][k]
                    rows.append([n_piece, k, u[0], u[1], c])
                n_piece += 1
                piece_track.append(i_tr)
            if a + L >= len(ts):
                break
            a += step
    obs = np.array(rows, float).reshape(-1, 5)
    if log:
        log(f"[tomo align] {len(tracks)} patches followed ({sum(len(t['obs']) for t in tracks)} positions; "
            f"{n_back} of {n_tried} matches failed the forward-backward check), {n_piece} pieces of <= {L} "
            f"tilts, {len(obs)} observations on {T} tilts (patch {p} px, search {S} px)")
    return obs, shifts, n_piece, dict(patch=p, search=S, template=None, ref=ref, tracks=len(tracks),
                                      piece_track=np.asarray(piece_track, int))


def remeasure(images, obs_model: Solution, tilt_deg, apix, s: TomoAlignSettings, info: dict, M: int, radius_a: float):
    """All landmarks measured again in every tilt at the bundle model's predicted positions (search radius_a)."""
    dev = images[0].device
    T = len(images)
    p = info["patch"]
    S = max(2, int(round(radius_a / apix)))
    W = p + 2 * S
    mask = _disk(p, 0.45 * p, dev)
    A2 = obs_model.matrices(tilt_deg)[:, :2]
    pred = np.einsum("tij,mj->tmi", A2, obs_model.points) + obs_model.shifts[:, None]
    h, w = images[0].shape
    margin = (p / 2 + S + 2) * apix
    ref = info["ref"]
    out = []
    tmpl = info.get("template")
    if tmpl is not None:
        tmpl = torch.as_tensor(tmpl, device=dev)
    for t in range(T):
        inside = (np.abs(pred[t, :, 0]) < w // 2 * apix - margin) & (np.abs(pred[t, :, 1]) < h // 2 * apix - margin)
        idx = np.flatnonzero(inside)
        if not len(idx):
            continue
        if tmpl is not None:
            refs = tmpl[None].expand(len(idx), -1, -1)
        else:                                          # the landmark at the 0-deg tilt, stretched to this tilt
            Mx = torch.as_tensor(stretch_matrix(obs_model.psi, tilt_deg[t], tilt_deg[ref]), device=dev, dtype=torch.float32)
            refs = _patches(images[ref], torch.as_tensor(pred[ref, idx], device=dev, dtype=torch.float32), p, apix, Mx)
        off, c = match(refs, _patches(images[t], torch.as_tensor(pred[t, idx], device=dev, dtype=torch.float32), W, apix),
                       mask)
        off, c = off.cpu().numpy() * apix, c.cpu().numpy()
        ok = (c > s.min_ncc) & (np.linalg.norm(off, axis=1) < 0.8 * S * apix)
        u = pred[t, idx] + off
        out.append(np.c_[idx[ok], np.full(ok.sum(), t), u[ok], c[ok]])
    return np.concatenate(out) if out else np.zeros((0, 5))
