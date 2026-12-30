# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Tilt-series alignment (tomo_align.py), the coarse shifts: dark areas masked, masked correlation of tilt pairs,
links over several neighbours checked against each other."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "tomo_align")          # (this file's code runs in tomo_align's namespace: modparts.include)

import numpy as np
import torch
import torch.nn.functional as Fn

from .tomo_align_images import _peak2d, _sample, prepare, soft_window, stretch_matrix


# --------------------------------------------------------------------------------------------- coarse
# Stages move: on FIB-milled lamellae (EMPIAR-11983 NAV_195) neighbouring tilts are 1,000 - 3,500 Å apart in the image
# (-21 -> -18 deg: (-2288, -1056) Å at masked NCC 0.43, closed by -18 -> -15 and -21 -> -15), and some tilts match
# nothing (+18: motion streaks, z <= 5.7). The chain of plain neighbour correlations within +-1500 Å picked wrong peaks
# there (the overlap of a far shift weighs less), every later tilt inherited them, the patch tracker's 160 Å search
# never found those tilts and fill_missing_tilts kept the wrong values (jumps of 200 - 480 Å). Now: masked NCC over the
# whole overlap (Padfield 2012), each tilt against COARSE_K tilts on either side in angle, placed from 0 deg outwards by
# the links that agree, then all agreeing links adjusted together; a tilt with no link is "unlinked" (does not follow).
COARSE_K = 4                             # each tilt correlated with this many next tilts in angle (skips bad ones)
COARSE_MIN_Z = 8.0                       # a link on its own: peak this many sd above the map's median (NAV_195 /
                                         # TS_045: noise peaks 4 - 7.5, links 8 - 36)
COARSE_WEAK_Z = 5.0                      # a weaker peak is a link when a triangle of links closes on it (TS_045's only
                                         # link across -21 / -18: -21 -> -15 at z 6 - 9, closed by -24 -> -21 -> -15)
COARSE_MIN_OVERLAP = 0.05                # shifts leaving less than this share of the field in common are not searched
                                         # (TS_045 -21 -> -15: 7.9 kÅ apart, the only link across, z 8.4)
COARSE_TOL_A = 80.0                      # links further than max(this, 10 px) from the agreed position are dropped
COARSE_TOL_FRAC = 0.04                   # ... plus this share of the shift for a triangle's closure (the stretch about the
                                         # image centre is off far from it: TS_045 -21 -> -15 -> -9 closes to 93 Å at 4.1 kÅ)
DARK_FRAC = 0.4                          # dark_mask: smoothed intensity below this x the median (milled edge, shadow)


def dark_mask(img: torch.Tensor, mean: float, apix: float, blur_a: float = 150.0) -> torch.Tensor:
    """Weights (h, w) 0 where a prepared image (mean removed: `mean` = the original mean) is dark - the lamella's milled
    edge or a shadow entering the field at high tilt, which otherwise rules the correlation -, 1 elsewhere, softened;
    all ones when the image has no positive mean (normalised input)."""
    if not mean > 0:
        return torch.ones_like(img)
    x = img + mean
    k = max(3, int(round(blur_a / apix)) | 1)
    m = Fn.avg_pool2d(x[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]
    d = (m > DARK_FRAC * m.median()).float()
    return Fn.avg_pool2d(d[None, None], k, 1, k // 2, count_include_pad=False)[0, 0]


def prepare_masked(img, apix: float, apix_out: float, device=None):
    """prepare() and dark_mask() of one tilt image (array, tensor or callable)."""
    img = img() if callable(img) else img
    mean = float(img.float().mean()) if torch.is_tensor(img) else float(np.mean(img, dtype=np.float64))
    x = prepare(img, apix, apix_out, device)
    return x, dark_mask(x, mean, apix_out)


def masked_ncc(a: torch.Tensor, ma: torch.Tensor, b: torch.Tensor, mb: torch.Tensor, min_overlap: float):
    """Normalised cross-correlation of b against a over their common masked area for every shift (Padfield 2012;
    zero-padded, so no wrap-around): maps (2h, 2w), fftshifted (shift 0 at the centre), of the NCC and of the overlap
    as a share of a's mask, both 0 where the overlap is below min_overlap. Peak at +t when b(x) = a(x - t)."""
    h, w = a.shape
    H, W = 2 * h, 2 * w
    F = lambda x: torch.fft.rfft2(x, s=(H, W))
    C = lambda A, B: torch.fft.fftshift(torch.fft.irfft2(A.conj() * B, s=(H, W)))
    fa, fma, fb, fmb = F(a * ma), F(ma), F(b * mb), F(mb)
    ov = C(fma, fmb)
    sa, sb = C(fma, fb), C(fa, fmb)
    o = ov.clamp_min(1.0)
    num = C(fa, fb) - sa * sb / o
    va = (C(F(a * a * ma), fmb) - sb * sb / o).clamp_min(1e-6)
    vb = (C(fma, F(b * b * mb)) - sa * sa / o).clamp_min(1e-6)
    r = num / (torch.sqrt(va) * torch.sqrt(vb))
    keep = ov >= min_overlap * float(ma.sum())
    return torch.where(keep, r, torch.zeros_like(r)), torch.where(keep, ov / float(ma.sum()), torch.zeros_like(ov))


def _pair_link(a, ma, b, mb, apix: float, min_overlap: float):
    """(tau (2,) Å, ncc, z) of b against a: the peak of masked_ncc x sqrt(overlap share) - an NCC over fewer pixels
    is noisier (its sd ~ 1 / sqrt(pixels)), so small overlaps would win by noise -, z over the searched part."""
    r, ov = masked_ncc(a, ma, b, mb, min_overlap)
    r = r * ov.clamp_min(0).sqrt()
    dy, dx, v = _peak2d(r[None])
    ok = r != 0
    vals = r[ok]
    if vals.numel() < 16:
        return np.zeros(2), 0.0, 0.0
    z = float((v[0] - vals.median()) / vals.std().clamp_min(1e-9))
    return np.array([float(dx[0]), float(dy[0])]) * apix, float(v[0]), z


def coarse_shifts(images: list[torch.Tensor], tilt_deg: np.ndarray, psi_deg: float, apix: float,
                  masks: list[torch.Tensor] | None = None, info: dict | None = None, k_next: int = COARSE_K,
                  min_z: float = COARSE_MIN_Z) -> np.ndarray:
    """Shifts (T, 2) Å of each tilt relative to the tilt nearest 0 deg, from links between tilts near in angle (the
    higher tilt stretched by cos(theta_i) / cos(theta_j) onto the lower one: points at height 0 coincide): masked NCC
    over the whole overlap, k_next tilts on either side. Placed from 0 deg outwards, each tilt where most of its links
    to tilts placed before it agree (weighted by their z), then every agreeing link adjusted together (least squares).
    A link: a peak of z >= min_z, or of z >= COARSE_WEAK_Z that a triangle of links closes on. A tilt with no link to
    the tilts placed before it is unlinked: its shift is its neighbour's, and info["unlinked"] lists it.
    info (optional dict) receives unlinked, anchor, links (i, j, z, residual Å, used, tau) and per-tilt best z."""
    T = len(images)
    tilt_deg = np.asarray(tilt_deg, np.float64)
    order = np.argsort(tilt_deg, kind="stable")
    i0 = int(order[np.argmin(np.abs(tilt_deg[order]))])
    pos = int(np.flatnonzero(order == i0)[0])
    h, w = images[0].shape
    dev = images[0].device
    masks = masks if masks is not None else [None] * T
    win = soft_window(h, w, 0.05, dev)
    ys = (torch.arange(h, device=dev, dtype=torch.float32) - h // 2) * apix
    xs = (torch.arange(w, device=dev, dtype=torch.float32) - w // 2) * apix
    Y, X = torch.meshgrid(ys, xs, indexing="ij")
    mk = [win if m is None else win * m for m in masks]
    links = {}                                         # (i, j): (M_ij, tau, ncc, z) with s_j = M_ij (s_i + tau)
    for k in range(T):
        i = int(order[k])
        for d in range(1, k_next + 1):
            if k + d >= T:
                break
            j = int(order[k + d])
            M = stretch_matrix(psi_deg, tilt_deg[i], tilt_deg[j])
            q = torch.stack([M[0, 0] * X + M[0, 1] * Y, M[1, 0] * X + M[1, 1] * Y], -1)
            b, mb = _sample(images[j], q, apix), _sample(mk[j], q, apix)
            tau, v, z = _pair_link(images[i], mk[i], b, mb, apix, COARSE_MIN_OVERLAP)
            links[(i, j)] = (M, tau, v, z)
    tol = max(COARSE_TOL_A, 10 * apix)

    def edge(a, b):
        """(M, c) of the link a -> b in either direction: s_b = M s_a + c."""
        if (a, b) in links:
            M, tau = links[(a, b)][:2]
            return M, M @ tau
        M, tau = links[(b, a)][:2]
        return np.linalg.inv(M), -tau
    weak = {e for e, v in links.items() if v[3] >= COARSE_WEAK_Z}
    rank = {int(t): k for k, t in enumerate(order)}
    ok = {e for e in weak if links[e][3] >= min_z}
    for (i, j) in weak - ok:                           # a weaker link a triangle of links closes on
        for t in range(T):
            if t in (i, j) or abs(rank[t] - rank[i]) > k_next or abs(rank[t] - rank[j]) > k_next:
                continue
            if (min(i, t, key=rank.get), max(i, t, key=rank.get)) not in weak or \
                    (min(t, j, key=rank.get), max(t, j, key=rank.get)) not in weak:
                continue
            M1, c1 = edge(i, t)
            M2, c2 = edge(t, j)
            _, c3 = edge(i, j)
            if np.linalg.norm(M2 @ c1 + c2 - c3) <= tol + COARSE_TOL_FRAC * np.linalg.norm(c3):
                ok.add((i, j))
                break
    best = np.zeros(T)
    for (i, j) in ok:
        z = links[(i, j)][3]
        best[i], best[j] = max(best[i], z), max(best[j], z)
    if best[i0] == 0 and best.any():                   # the tilt nearest 0 deg matches nothing: anchored on the next one
        good = np.flatnonzero(best > 0)
        i0 = int(good[np.argmin(np.abs(tilt_deg[good]) + 1e-6 * np.abs(good - i0))])
        pos = int(np.flatnonzero(order == i0)[0])

    def predict(i, j):
        """Position of j from placed i (either direction of the link)."""
        if (i, j) in links:
            M, tau, _, z = links[(i, j)]
            return M @ (s[i] + tau), z
        M, tau, _, z = links[(j, i)]
        return np.linalg.solve(M, s[i]) - tau, z

    s = np.zeros((T, 2))
    placed = np.zeros(T, bool)
    placed[i0] = True
    unlinked = []
    for side in (range(pos + 1, T), range(pos - 1, -1, -1)):
        for k in side:
            j = int(order[k])
            cand = []
            for d in range(1, k_next + 1):
                kk = k - d if k > pos else k + d          # tilts before it, toward 0 deg
                if not 0 <= kk < T:
                    continue
                i = int(order[kk])
                if placed[i] and ((i, j) in ok or (j, i) in ok):
                    cand.append(predict(i, j))
            if not cand:
                unlinked.append(j)
                continue
            P = np.array([c[0] for c in cand])
            Z = np.array([c[1] for c in cand])
            support = [(Z * (np.linalg.norm(P - P[a], axis=1) <= tol)).sum() for a in range(len(P))]
            a = int(np.argmax(support))
            agree = np.linalg.norm(P - P[a], axis=1) <= tol
            s[j] = (P[agree] * Z[agree, None]).sum(0) / Z[agree].sum()
            placed[j] = True
    # every link between placed tilts that agrees with the placement, adjusted together (s_i0 = 0)
    idx = {t: n for n, t in enumerate(np.flatnonzero(placed & (np.arange(T) != i0)))}
    rows, rhs, wts, used = [], [], [], []
    for (i, j), (M, tau, v, z) in links.items():
        if not (placed[i] and placed[j]) or (i, j) not in ok:
            continue
        e = s[j] - M @ (s[i] + tau)
        if np.linalg.norm(e) > tol:
            continue
        used.append((i, j))
        for c in range(2):
            row = np.zeros(2 * len(idx))
            if j in idx:
                row[2 * idx[j] + c] = 1.0
            if i in idx:
                row[2 * idx[i]:2 * idx[i] + 2] -= M[c]
            rows.append(row)
            rhs.append((M @ tau)[c])
            wts.append(min(z, 20.0))
    if idx and rows:
        A_ = np.array(rows) * np.sqrt(wts)[:, None]
        sol = np.linalg.lstsq(A_, np.array(rhs) * np.sqrt(wts), rcond=None)[0]
        for t, n in idx.items():
            if np.abs(A_[:, 2 * n:2 * n + 2]).sum() > 0:
                s[t] = sol[2 * n:2 * n + 2]
    for j in unlinked:                                 # the nearest placed tilt toward 0 deg (the old chain's start)
        k = int(np.flatnonzero(order == j)[0])
        step = -1 if k > pos else 1
        kk = k + step
        while 0 <= kk < T and not placed[order[kk]]:
            kk += step
        if 0 <= kk < T:
            s[j] = stretch_matrix(psi_deg, tilt_deg[order[kk]], tilt_deg[j]) @ s[order[kk]]
    if info is not None:
        info.update(unlinked=sorted(int(t) for t in unlinked), best_z=best, anchor=i0, shifts=s.copy(),
                    links=[(int(i), int(j), round(float(links[(i, j)][3]), 1),
                            round(float(np.linalg.norm(s[j] - links[(i, j)][0] @ (s[i] + links[(i, j)][1]))), 1),
                            (i, j) in ok, links[(i, j)][1].round(0).tolist()) for (i, j) in links])
    return s


def _coarse_note(cinfo: dict, tilt_deg: np.ndarray) -> str:
    u = cinfo.get("unlinked") or []
    return (f"; {len(u)} tilts match none of their neighbours (" + ", ".join(f"{tilt_deg[t]:+.0f}°" for t in u) + ")") \
        if u else ""
