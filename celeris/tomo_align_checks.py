# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.
"""Tilt-series alignment (tomo_align.py), checks of an aligned series: the aligned view, jumps between tilts, the
tilt axis agreed over series, field coverage, which tilts to leave out."""
from __future__ import annotations

from . import modparts
modparts.part(__name__, "tomo_align")          # (this file's code runs in tomo_align's namespace: modparts.include)

import math

import numpy as np
import torch
import torch.nn.functional as Fn

from . import gpu
from .tomo_align_images import _peak2d, bandpass, prepare, soft_window


# --------------------------------------------------------------------------------------------- aligned views, jumps
def aligned_view(img: torch.Tensor, apix: float, z_rot_deg: float, shift_a, A: np.ndarray | None = None,
                 shape: tuple[int, int] | None = None) -> torch.Tensor:
    """A tilt image (at apix, centre n // 2) in the aligned frame: output pixel (u, v) Å (centre n // 2, tilt axis along
    y) read at Rz(z_rot) (u, v) + shift - the usual aligned stack (IMOD's newstack -xform). With A (3 x 3) at
    [A (u, v, 0)]_xy + shift instead: the tilt's view of the z = 0 plane, stretched by 1 / cos(tilt) across the axis,
    in which a well-aligned series' tilts agree (tilt_jumps)."""
    dev = img.device
    h, w = img.shape
    H, W = shape or (h, w)
    if A is None:
        c, s_ = math.cos(math.radians(z_rot_deg)), math.sin(math.radians(z_rot_deg))
        m = torch.tensor([[c, -s_], [s_, c]], device=dev)
    else:
        m = torch.as_tensor(np.asarray(A, np.float32)[:2, :2], device=dev)
    sh = torch.as_tensor(np.asarray(shift_a, np.float32), device=dev)
    v = (torch.arange(H, device=dev, dtype=torch.float32) - H // 2) * apix
    u = (torch.arange(W, device=dev, dtype=torch.float32) - W // 2) * apix
    V, U = torch.meshgrid(v, u, indexing="ij")
    x = (m[0, 0] * U + m[0, 1] * V + sh[0]) / apix + w // 2
    y = (m[1, 0] * U + m[1, 1] * V + sh[1]) / apix + h // 2
    g = torch.stack([2 * x / (w - 1) - 1, 2 * y / (h - 1) - 1], -1)[None]
    return Fn.grid_sample(img.float()[None, None], g, mode="bilinear", padding_mode="zeros", align_corners=True)[0, 0]


JUMP_APIX, JUMP_LOWPASS_A, JUMP_HIGHPASS_A = 10.0, 40.0, 500.0
# tilts further out of line than this are named in a warning: RELION's IMOD fiducial alignments of TS_01 / TS_03 have
# medians of 2.4 / 1.5 Å and one tilt at 85 Å (TS_01 +54); projection matching lost TS_01's / TS_03's +57 / +60 tilts
# (~200 - 440 Å) without a low held-out correlation
MIN_TILTS = 3                   # enabled tilts a series needs to be aligned (fewer: left out, the job goes on)
JUMP_WARN_A = 50.0


def tilt_jumps(images: list, apix_img: float, A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray,
               apix: float = JUMP_APIX, lowpass_a: float = JUMP_LOWPASS_A, highpass_a: float = JUMP_HIGHPASS_A,
               max_jump_a: float = 500.0, device=None) -> dict:
    """How far each aligned tilt jumps out of line with its neighbours by angle. Consecutive tilts' views of the z = 0
    plane (aligned_view with A: the cos stretch included) are cross-correlated between highpass_a and lowpass_a (half
    amplitude there): the peak's offset is the step between them. A specimen centred off z = 0 slides smoothly (its
    height times the change of tan(tilt)); that one height, fitted to all pairs, is taken out. What is left still
    slides smoothly where the content lies at several heights (gold on both ice surfaces: RELION's TS_01 steps
    ~25 Å at every tilt with no tilt out of line) or the tilt angles are a little off, so the jump of a tilt is its
    position against the line through its two neighbours, (step in - step out) / 2: one tilt moved by e reads e there
    and e / 2 at its neighbours, a smooth slide nothing (the end tilts: against the line through the next two).
    Returns per tilt (T,) jump_a (Å) and its x / y, step_a (the offset to the tilt before it on its side of the
    lowest one; NaN there), the fitted height and the jumps' median / p90 / max."""
    dev = device or gpu.default()
    T = len(images)
    ims = [prepare(im() if callable(im) else im, apix_img, apix, dev) for im in images]
    h, w = ims[0].shape
    win = soft_window(h, w, 0.15, dev)
    sig = lambda a: 0.1874 * a                          # Gaussian sigma (Å) with half amplitude at a
    views = []
    for t in range(T):
        x = bandpass(aligned_view(ims[t], apix, 0.0, shifts[t], A=A[t]) * win, apix, sig(highpass_a), sig(lowpass_a))
        views.append(torch.fft.rfft2(x * win))
    order = np.argsort(tilt_deg)
    ref = int(np.argmin(np.abs(tilt_deg)))
    k_ref = int(np.flatnonzero(order == ref)[0])
    lim = int(max_jump_a / apix)
    d = np.full((T, 2), np.nan)
    for k in range(T):
        if k == k_ref:
            continue
        t, p = int(order[k]), int(order[k - 1] if k > k_ref else order[k + 1])     # toward the lowest tilt
        c = torch.fft.fftshift(torch.fft.irfft2(views[p].conj() * views[t], s=(h, w)))
        part = c[h // 2 - lim:h // 2 + lim + 1, w // 2 - lim:w // 2 + lim + 1]
        dy, dx, _ = _peak2d(part[None])
        d[t] = [float(dx[0]) * apix, float(dy[0]) * apix]
    # parallax of a height z0: a point at (X, Y, z0) appears at (X, Y) + z0 inv(A2) A[:2, 2] in a tilt's view
    par = np.stack([np.linalg.solve(A[t][:2, :2], A[t][:2, 2]) for t in range(T)])
    dp = np.full((T, 2), np.nan)
    for k in range(T):
        if k != k_ref:
            t, p = int(order[k]), int(order[k - 1] if k > k_ref else order[k + 1])
            dp[t] = par[t] - par[p]
    ok = np.isfinite(d[:, 0])
    z0 = float((dp[ok] * d[ok]).sum() / max((dp[ok] ** 2).sum(), 1e-12))
    r = d - z0 * dp
    # steps in angle order: D[k] = position of order[k + 1] - position of order[k]
    D = np.stack([r[order[k + 1]] if k + 1 > k_ref else -r[order[k]] for k in range(T - 1)]) if T > 1 \
        else np.zeros((0, 2))
    e = np.full((T, 2), np.nan)
    for k in range(T):
        if 0 < k < T - 1:
            e[order[k]] = (D[k - 1] - D[k]) / 2
        elif T >= 3:
            e[order[k]] = D[1] - D[0] if k == 0 else D[-1] - D[-2]
    mag = np.hypot(e[:, 0], e[:, 1])
    step = np.hypot(r[:, 0], r[:, 1])
    nan = lambda f, x: float(f(x)) if np.isfinite(x).any() else float("nan")
    return dict(jump_a=mag, jump_xy_a=e, step_a=step, step_xy_a=r, raw_xy_a=d, height_a=z0,
                p90_a=nan(lambda x: np.nanpercentile(x, 90), mag), max_a=nan(np.nanmax, mag),
                median_a=nan(np.nanmedian, mag), step_median_a=nan(np.nanmedian, step),
                step_p90_a=nan(lambda x: np.nanpercentile(x, 90), step))


# --------------------------------------------------------------------------------------------- tilts left out
AXIS_CONSENSUS_MIN = 5                   # axis_consensus: at least this many series with a fitted axis
AXIS_CONSENSUS_DEG = 1.5                 # ... a fitted axis further than max(this, 4 robust sd) from their median is
                                         # an outlier (one microscope: EMPIAR-11983's AreTomo2 axes 84.3 - 85.8 deg)
AXIS_CONSENSUS_RANGE = 1.0               # ... the series aligned again refine the axis within +- this (deg)


def axis_consensus(per: list[dict], fit_psi: bool = True) -> tuple[float | None, dict]:
    """The session's tilt axis from the series' alignment records (stats: psi, psi_nominal, psi_from): the median of
    the axes fitted (not left at the nominal), and the series to align again from it {name: why}."""
    if not fit_psi:
        return None, {}
    nominal = lambda p: (str(p.get("psi_from", "")).startswith("nominal")
                         or abs(float(p["psi"]) - float(p["psi_nominal"])) < 0.01)
    fitted = np.array([float(p["psi"]) for p in per if not nominal(p)])
    if len(fitted) < AXIS_CONSENSUS_MIN:
        return None, {}
    # angles on the circle (psi and psi + 360 are the same axis, psi + 180 the other orientation): the median of the
    # axes unwrapped about their circular mean - a plain median of 0.3 / 0.4 / 359.6 / 359.7 deg was 180, and every
    # series was aligned again from the opposite orientation
    off = lambda a, c: (np.asarray(a, np.float64) - c + 180.0) % 360.0 - 180.0
    t = np.radians(fitted)
    ref = float(np.degrees(np.arctan2(np.sin(t).mean(), np.cos(t).mean())))
    c = ref + float(np.median(off(fitted, ref)))
    near = float(fitted[np.argmin(np.abs(off(fitted, c)))])
    c = near + float(off(c, near))                   # in the fitted values' own range (0 - 360 or -180 - 180)
    tol = max(AXIS_CONSENSUS_DEG, 4 * 1.4826 * float(np.median(np.abs(off(fitted, c)))))
    redo = {}
    for p in per:
        d = abs(float(off(float(p["psi"]), c)))
        if nominal(p):
            redo[p["name"]] = f"axis left at the nominal {float(p['psi']):.2f} deg"
        elif d > tol:
            redo[p["name"]] = f"axis {float(p['psi']):.2f} deg, {d:.1f} deg from the others'"
    return c, redo


REF_NEAR = 5                             # reject_tilts: the reference field from one of the 5 tilts nearest 0 deg
REJECT_ROUNDS = 3                        # reject_tilts: align, leave out, align again - at most this many times again


def field_coverage(A: np.ndarray, shifts: np.ndarray, tilt_deg: np.ndarray, shape_a: tuple, n: int = 24,
                   ref: int | None = None) -> np.ndarray:
    """Share (T,) of the area a reference tilt (default: the one nearest 0 deg) shows (its field at height 0) that
    each aligned tilt shows too:
    points of the plane z = 0 on an n x n grid over the reference tilt's image, projected into each tilt
    ([A X]_xy + shift), inside its image (shape_a = (height, width) Å, centred). 1 for every tilt of a series whose
    stage kept the area in view (a high tilt sees a wider strip of the plane, not a narrower one)."""
    T = len(tilt_deg)
    ref = int(np.argmin(np.abs(tilt_deg))) if ref is None else int(ref)
    hh, ww = shape_a[0] / 2, shape_a[1] / 2
    g = np.linspace(-1, 1, n) * (1 - 1.0 / n)
    U = np.stack(np.meshgrid(g * ww, g * hh, indexing="xy"), -1).reshape(-1, 2)
    X = np.linalg.solve(A[ref][:2, :2], (U - shifts[ref]).T).T          # the reference's field in the plane z = 0
    out = np.zeros(T)
    for t in range(T):
        u = X @ A[t][:2, :2].T + shifts[t]
        out[t] = float(np.mean((np.abs(u[:, 0]) <= ww) & (np.abs(u[:, 1]) <= hh)))
    return out


def reject_candidates(tilt_deg: np.ndarray, jump_a: np.ndarray, coverage: np.ndarray, unlinked, s,
                      ref: int | None = None) -> dict:
    """Tilts (index: why) that do not follow the series (reject_tilts): matched by none of their neighbours in the
    coarse correlation, showing less than s.reject_coverage of the reference tilt's area, or out of line with their
    neighbours by more than s.reject_jump_a - only where the jump is the largest of the tilt and its two neighbours in
    angle (one tilt moved by e reads e there and about e / 2 at its neighbours). The reference tilt (default: the one
    nearest 0 deg) is kept unless it matches nothing."""
    T = len(tilt_deg)
    ref = int(np.argmin(np.abs(tilt_deg))) if ref is None else int(ref)
    out = {}
    for t in unlinked or ():
        out[int(t)] = "matches none of its neighbours (coarse correlation)"
    for t in np.flatnonzero(np.asarray(coverage) < s.reject_coverage):
        if t != ref:
            out.setdefault(int(t), f"shows {100 * coverage[t]:.0f} % of the area of the {tilt_deg[ref]:+.0f}° tilt (moved "
                                   "out of the field)")
    j = np.nan_to_num(np.asarray(jump_a, np.float64), nan=0.0)
    o = np.argsort(tilt_deg)
    for k in range(T):
        t = int(o[k])
        if t == ref or j[t] <= s.reject_jump_a:
            continue
        if all(j[t] >= j[o[kk]] for kk in (k - 1, k + 1) if 0 <= kk < T):   # (a neighbour left out now may be the
                                                                            # cause: the next round measures again)
            out.setdefault(t, f"{JUMP_WHY} by {j[t]:.0f} Å")
    return out


JUMP_WHY = "out of line with its neighbours"     # reject_candidates' reason for a jump (the only one given back)
