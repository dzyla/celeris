# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Helical symmetry scan: candidate helical symmetries (rise, twist, point group about the axis) over a range given by
the user, each scored by how well it predicts parts of the 2D class averages it was not given.

    prep = prepare(avgs, counts, apix, res_a=8)            # class averages, axis vertical (helspectra's "avg")
    q = Scorer(prep).score(rise, twist, cn)                # per candidate: mean leave-one-view-out score, its error
    res = scan(prep, ScanSettings(rise_min_a=1, rise_max_a=20, twist_min_deg=40, twist_max_deg=140), lines, dk)

Why a class average tests a symmetry (DeRosier & Moore 1970; the class-average reconstruction of SPRING, Desfosses
et al. 2014): a helix with rise p and twist phi is unchanged by a turn of phi about its axis with a move of p along it,
so its projection at azimuth alpha + k phi is the projection at alpha moved by k p along the axis. Under a candidate,
one class average (its segments at one azimuth, up to that screw) is therefore a set of views: the image moved by k p,
at azimuth k phi (+ 360 j / n under Cn). Under the true symmetry those views are projections of one object; under a
wrong one they are not.

The score, leave-one-view-out (no free parameter fitted per view): row by row (z), every view's row is, by the
central-slice theorem, the slice's 2D Fourier transform along one line: at Fourier radius |k| the value on a circle at
the view's azimuth (and its complex conjugate at azimuth + 180 deg, the mirror view). On that circle the transform is a
sum of Bessel orders n e^{i n psi}, orders bounded by the filament's radius r (J_n(2 pi k r) is negligible for
n > 2 pi k r) and, under Cn, multiples of n only. With independent order amplitudes of prior power w_n(k)
(order_weights) the values over azimuth have the covariance kappa_k(d psi) = sum_n w_n(k) e^{i n d psi}, and each
view is predicted from the class's other views by the kriging (Gaussian-process) mean; leaving out a view and its
mirror has a closed form (r_B = [K^-1]_BB^-1 [K^-1 y]_B). The prediction of a view never uses its own pixels (other
views are the same image at other heights: other rows). Rows a view does not hold (moved past the class average's
ends) enter with infinite noise. A class's score: per Fourier radius the correlation of its views with their
predictions, averaged over the radii weighted by the views' power (the same weights for every candidate); a
candidate's score is the mean over the classes, its error their standard error.

Tried and dropped (synthetic 22 A / 60 deg helix, 12 classes of 48 px at 4 A): a map back-projected from one class and
its projections matched to the other classes at their best azimuth - flat (0.70-0.72 for every candidate), since a
back-projection from a few views returns each view at its own azimuth and the best azimuth then finds the nearest
training view; filtered back-projection as the predictor - a dip at the truth (a ramp-filtered view is not the view);
the correlation pooled over all radii - a dip at every twist of 6 subunits per turn (coincident azimuths predict the
noisy radii confidently, scattered ones not at all: pooled, the latter are scored on the clean radii only).

Images are compared without their equator (the mean along z of every column, the projection of the cylindrical
average: the same for every symmetry) and, by default, half-whitened (divided by the 4th root of the classes' mean
power spectrum): the strong lines of the 1-start helix otherwise outweigh the weak lines of the subunits, which alone
tell apart lattices of one pitch.

Grid steps (what the data can tell apart): over a class average of length L, a rise error dp moves the k = L / (2 p)-th
subunit from the centre by k dp, and a twist error dphi turns it by k dphi, an arc of r k dphi at the radius r; two
candidates differ visibly when that reaches about half the resolution d. The steps are dp = p d / L (a geometric grid
in rise, log step d / L) and dphi = p d / (r L) rad: the nearest grid point is at most a quarter of the resolution off
at the ends. The best local maxima are refined on grids three times finer.

The layer lines (helindex.score_lattices on the segments' sum of power spectra) are a filter: when a point group's grid
holds more than `max_scored` points, only the points whose lattices explain the observed lines best (soft score) are
scored, and the result says so. Each listed candidate carries the share of the observed lines it explains.

Ambiguities reported instead of decided (the job proposes; the user chooses, helindexjob.choose):
  - the hand: twist and -twist give mirror maps with the same set of projections; the scan is over |twist|, and the
    scores of the two hands are equal by construction (the covariance is even in d psi);
  - lattices of the same 1-start pitch (`same_pitch_as`) and Bessel order shifts of it (`same_lines_as`): at a
    resolution where the subunits are not resolved a helix looks like a continuous one of that pitch, and every rise
    along it predicts the class averages about as well;
  - k x or 1 / k of a better screw (`multiple_of`): the sub-lattice of a true helix is consistent with it;
  - ties: candidates within `tie_se` standard errors of the best (the difference paired over the same classes).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu


# --------------------------------------------------------------------------------------------- the class averages
def _fshift_cols(img: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Images (n, z, x) moved by s (n,) px along x (Fourier shift, rows unchanged)."""
    n, _, bx = img.shape
    k = np.fft.rfftfreq(bx)
    f = np.fft.rfft(img, axis=-1) * np.exp(-2j * np.pi * k[None, None, :] * np.asarray(s, np.float64)[:, None, None])
    return np.fft.irfft(f, n=bx, axis=-1)


def axis_offset(img: np.ndarray) -> float:
    """The column (px from the centre column b // 2) about which the image's profile across the axis is symmetric:
    the profile's correlation with its mirror, at sub-pixel by a parabola."""
    p = np.asarray(img, np.float64).mean(0)
    p = p - np.median(p)
    b = len(p)
    f = np.fft.fft(p)
    cc = np.real(np.fft.ifft(f * f))              # sum_x p(x) p(s - x): peaks at s = 2 x0 (mirror about x0)
    c0 = b // 2
    # p(x) mirrored about c0 + d sits at index 2 (c0 + d) mod b
    ds = np.arange(-b // 4, b // 4 + 1)
    v = cc[(2 * (c0 + ds)) % b]
    v2 = cc[(2 * (c0 + ds) + 1) % b]              # half-pixel offsets
    vals = np.stack([v, v2], 1).reshape(-1)
    pos = np.stack([ds, ds + 0.5], 1).reshape(-1)
    i = int(np.argmax(vals))
    if 0 < i < len(vals) - 1:
        a, c = vals[i - 1], vals[i + 1]
        den = a - 2 * vals[i] + c
        di = 0.5 * (a - c) / den if den < 0 else 0.0
        return float(pos[i] + 0.5 * np.clip(di, -1, 1))
    return float(pos[i])


WHITEN_POWER = 0.5


def _whiten(a: np.ndarray, w: np.ndarray, eps: float = 0.02) -> np.ndarray:
    """The images (n, z, x) divided in 2D Fourier space by the square root of their mean power spectrum (smoothed over
    3 x 3 Fourier pixels; + eps x its mean): every layer line weighs about as much as any other, the strong low orders
    of the 1-start helix no longer drown the weak lines of the subunits (which tell the rise apart). Rows re-weighted
    by w after."""
    from scipy.ndimage import uniform_filter
    f = np.fft.fft2(a * w[None, :, None])
    ps = uniform_filter((np.abs(f) ** 2).mean(0), 3, mode="wrap")
    f = f / ((ps + eps * ps.mean()) ** (0.5 * WHITEN_POWER))[None]
    return np.real(np.fft.ifft2(f)) * (w > 0)[None, :, None]


def rows_held(a: np.ndarray, edge: float) -> int | None:
    """Half the run of rows about the centre (px) where every column of the (column-cropped) class averages differs
    between the classes: a circular mask's fill is the same in every class, so a row that reaches past the mask in any
    column has a column whose spread over the classes is ~0. Minus the mask's soft edge. None for fewer than 3 classes
    or when every row is held (no mask cuts the filament: map side views, a tube mask).
    The class averages of real classifications are masked by a circle (EMPIAR-13411: 0.45 of the box): its edge, a
    dark halo and the flat corners, moved along the axis with a view, spoiled every prediction near the ends."""
    K, b, _ = a.shape
    if K < 3:
        return None
    sd = a.std(0).min(1)                       # per row, its least-varying column
    c = b // 2
    inner = float(np.median(sd[c - b // 8: c + b // 8 + 1]))
    if inner <= 0:
        return None
    low = sd < 0.1 * inner
    up = next((d for d in range(1, c) if low[c + d]), None)
    dn = next((d for d in range(1, c + 1) if low[c - d]), None)
    if up is None and dn is None:
        return None
    return max(2, int(min(x for x in (up, dn) if x is not None) - edge))


def prepare(avgs, counts, apix: float, res_a: float = 8.0, radius_a: float = 0.0, max_classes: int = 16,
            min_share: float = 0.01, whiten: bool = True) -> dict:
    """Class averages (K, b, b) with the filament axis vertical (rows = z) and their segment counts -> the scan's
    working images: on a grid with Nyquist at res_a (Fourier-cropped), each moved across the axis so that its profile
    is symmetric about the centre column, cropped across the axis to the filament's radius + a margin, rows weighted
    by where the average holds the filament (its mask), the equator (mean along z of every column) removed. Classes
    holding fewer than min_share of the segments are left out; at most max_classes (the largest)."""
    from .helindex import filament_radius
    a = np.asarray(avgs, np.float64)
    counts = np.asarray(counts, np.float64)
    K, b, _ = a.shape
    order = [int(i) for i in np.argsort(-counts, kind="stable")]
    keep = [i for i in order if counts[i] >= min_share * counts.sum()][:max_classes]
    if not keep:            # more than 1 / min_share classes of about one size: none holds the share - the largest
        keep = order[:max_classes]
    if not keep:
        raise ValueError("helical scan: no class average to score")
    a, counts = a[keep], counts[keep]
    # working grid: Nyquist at res_a (never finer than the averages), even box
    apw = max(float(apix), 0.5 * float(res_a))
    bw = int(round(b * apix / apw))
    bw -= bw % 2
    bw = min(bw, b - b % 2)
    from .helspectra import MIN_GRID
    if bw < MIN_GRID:
        raise ValueError(f"res_a {res_a:g} A on {b} px class averages at {apix:g} A/px gives a {bw} px working grid (at "
                         f"least {MIN_GRID}): a finer res_a, at most {2 * apix * b / MIN_GRID:.0f} A")
    if bw != b:
        x = torch.as_tensor(a, dtype=torch.float32)
        from .engine import ft_resize
        a = torch.fft.irfft2(ft_resize(torch.fft.rfft2(x, norm="forward"), bw), s=(bw, bw), norm="forward").double().numpy()
    apw = b * apix / bw
    # the axis: one offset for all classes, from their counts-weighted mean (all azimuths together: its profile across
    # the axis is the cylindrical average's, symmetric). One class's own profile is not: a box of a few subunits of a
    # helix projects asymmetrically (synthetic 22 A / 60 deg helix, 48 px box: per-class estimates up to 0.7 px off
    # noise-free, and a wrong axis spoils the mirror views that predict much of a class)
    mean = np.tensordot(counts / counts.sum(), a, 1)
    off0 = axis_offset(mean)
    off = np.full(len(a), off0 if abs(off0) >= 0.25 else 0.0)
    a = _fshift_cols(a, -off)
    if not float(radius_a or 0) >= 0:           # (clamped to 3 pixels below: scan() never saw the value given)
        raise ValueError("radius_a: the filament's outer radius in A (0: from the picking's filament width)")
    rad = float(radius_a) or float(np.median([filament_radius(im, apw) for im in a]))
    rad = min(max(rad, 3 * apw), 0.48 * bw * apw)
    half = min(bw // 2 - 1, int(math.ceil(1.15 * rad / apw)) + 2)
    c = bw // 2
    cols = slice(c - half, c + half + 1)
    a = a[:, :, cols]
    bu = a.shape[-1]
    # rows: where the average holds the filament - the row energy against the central half's median (a class average
    # is masked by a circle or a tube: its ends fade); weights 1 there, a cosine over 8 % of the box at each end
    e = (a - a.mean(1, keepdims=True)).std(2).mean(0)
    cen = e[bw // 4: 3 * bw // 4]
    ok = e >= 0.35 * np.median(cen)
    zc = np.arange(bw) - c
    lim = np.abs(zc[ok]).max() if ok.any() else bw // 2 - 1
    # the run of rows about the centre that hold it
    lo_run = c
    while lo_run - 1 >= 0 and ok[lo_run - 1]:
        lo_run -= 1
    hi_run = c
    while hi_run + 1 < bw and ok[hi_run + 1]:
        hi_run += 1
    lim = min(lim, c - lo_run, hi_run - c)
    held = rows_held(a, max(2.0, 0.06 * bw))     # rows inside the class averages' circular mask, clear of its edge
    if held is not None:
        lim = min(lim, held)
    lim = max(4, lim)
    tap = max(1.0, 0.08 * bw)
    w = np.clip((lim - np.abs(zc)) / tap, 0, 1)
    w = 0.5 - 0.5 * np.cos(np.pi * w)
    # the equator out: each column's weighted mean along z (the cylindrical average's projection)
    eq = (a * w[None, :, None]).sum(1, keepdims=True) / max(w.sum(), 1e-9)
    a = (a - eq) * (w > 0)[None, :, None]
    if whiten:
        a = _whiten(a, w)
    sd = np.sqrt((a ** 2 * w[None, :, None]).sum((1, 2)) / max(w.sum() * bu, 1)).clip(1e-12)
    a = a / sd[:, None, None]
    return dict(img=a.astype(np.float32), w=w.astype(np.float32), counts=counts, classes=keep, apix=apw, box=bw,
                rows_held_px=held,
                bu=bu, radius_a=rad, length_a=2.0 * lim * apw, offsets_px=off.tolist(), res_a=2.0 * apw)


# --------------------------------------------------------------------------------------------- scoring
def order_weights(radius_px: float, k: np.ndarray, cn: int, n_max: int | None = None) -> np.ndarray:
    """(nk, n_max + 1): the prior power of Bessel order n at Fourier radius k (cycles / px) of a filament whose mass is
    spread evenly over the disc of radius radius_px: the area-weighted mean of J_n(2 pi k r)^2 over r. Under Cn only
    orders that are multiples of n occur."""
    from scipy.special import jv
    kmax = float(np.max(k)) if len(k) else 0.5
    n_max = n_max or int(math.ceil(2 * math.pi * radius_px * kmax)) + 4
    r = (np.arange(64) + 0.5) / 64 * radius_px
    n = np.arange(n_max + 1)
    J = jv(n[None, None, :], 2 * math.pi * np.asarray(k)[:, None, None] * r[None, :, None]) ** 2   # (nk, nr, n)
    w = (J * r[None, :, None]).sum(1) / r.sum()
    w[:, n % max(1, int(cn)) != 0] = 0.0
    return w


class Scorer:
    """Scores of candidate symmetries on prepared class averages (prepare).

    Each class average is taken alone. Its views under a candidate (the image moved by k p along the axis, at azimuth
    k phi) are, row by row, projections of one slice of the helix at several azimuths: by the central-slice theorem the
    1D Fourier transform of a row at radius |k| is the slice's 2D transform on the circle of that radius at the view's
    azimuth (and its complex conjugate at azimuth + 180 deg: the mirror view). On that circle the transform is a sum of
    Bessel orders n e^{i n psi}, with orders bounded by the filament's radius (J_n(2 pi k r) is negligible for
    n > 2 pi k r) and, under Cn, multiples of n only. Treating the order amplitudes as independent with the prior power
    order_weights gives a covariance over azimuth kappa_k(psi - psi') = sum_n w_n(k) e^{i n (psi - psi')}, and every view
    is predicted from the others by the kriging (Gaussian-process) mean - leave-one-view-out in closed form,
    r_B = [K^-1]_BB^-1 [K^-1 y]_B for the view and its mirror. Rows a view does not hold (moved past the class
    average's ends) enter with infinite noise. A class's score is the share of its views' power the other views
    predict, 1 - sum |r|^2 / sum |y|^2 over the rows each view holds and the rows' Fourier radii; a candidate's score
    is the mean over the classes, its error their standard error. A view is never predicted from its own pixels."""

    def __init__(self, prep: dict, dev=None, max_views: int = 24, noise: float = 0.1, log=None):
        self.p = prep
        self.dev = dev or gpu.default()
        self.log = log or (lambda *a: None)
        img = torch.as_tensor(prep["img"], device=self.dev)
        self.w = torch.as_tensor(prep["w"], device=self.dev)
        self.K, self.bz, self.bu = img.shape
        self.apix = float(prep["apix"])
        self.rad_px = float(prep["radius_a"]) / self.apix
        self.k = np.fft.rfftfreq(self.bu)
        self.nk = len(self.k)
        self.noise = float(noise)
        self.max_views = int(max_views)
        c = self.bu // 2                                     # each row's transform about the axis column
        ph = torch.exp(2j * math.pi * torch.as_tensor(self.k, device=gpu.exact_device(self.dev)) * c).to(torch.complex64).to(self.dev)
        self.Y = torch.fft.rfft(img, dim=-1) * ph            # (K, bz, nk)
        # rfft halves: the radii 0 < k < Nyquist stand for two (+k and -k)
        kw = np.full(self.nk, 2.0)
        kw[0] = 1.0
        if self.bu % 2 == 0:
            kw[-1] = 1.0
        self.kw = torch.as_tensor(kw, device=self.dev, dtype=torch.float32)
        self._wn = {}

    def wn(self, cn: int) -> torch.Tensor:
        if cn not in self._wn:
            self._wn[cn] = torch.as_tensor(order_weights(self.rad_px, self.k, cn), device=self.dev,
                                           dtype=torch.float32)
        return self._wn[cn]

    def _views(self, rise, twist):
        """Per candidate the views of one image: azimuth (rad, C x V), shift along the axis (px, C x V) and 1 / 0 for
        padding. k from -K to K (K: the views moved by less than half the averages' length), at most max_views (evenly
        spread k when there are more)."""
        L = 0.5 * float(self.p["length_a"])
        out_a, out_s, out_m = [], [], []
        for r, t in zip(rise, twist):
            kmax = max(1, int(L / r))
            ks = np.arange(-kmax, kmax + 1)
            if len(ks) > self.max_views:
                ks = np.unique(np.round(np.linspace(-kmax, kmax, self.max_views)).astype(np.int64))
            out_a.append(np.radians((ks * t) % 360.0))
            out_s.append(ks * r / self.apix)
            out_m.append(np.ones(len(ks)))
        V = max(len(x) for x in out_a)
        pad = lambda xs, v: np.stack([np.concatenate([x, np.full(V - len(x), v)]) for x in xs])     # noqa: E731
        return pad(out_a, 0.0), pad(out_s, 0.0), pad(out_m, 0.0)

    def batch(self, V: int) -> int:
        """Candidates per batch from free memory: the kriging systems (bz x nk of (2V)^2, real, three copies) and the
        views."""
        per = self.bz * self.nk * (2 * V) ** 2 * 4 * 5 + self.K * V * 2 * self.bz * self.nk * 8 * 3
        if gpu.is_gpu(self.dev):
            from .engine import gpu_free
            free = 0.4 * gpu_free(self.dev)
        else:
            free = 1e9
        return int(max(1, min(512, free // max(per, 1))))

    def _shift(self, s: torch.Tensor, m: torch.Tensor):
        """Every class's rows moved by s (C, V) px along z (Fourier, along z zero-padded twice: nothing wraps) and the
        row weights moved likewise (linear): (K, C, V, bz, nk) complex, (C, V, bz)."""
        bz = self.bz
        Z = torch.fft.fft(torch.cat([self.Y, torch.zeros_like(self.Y)], 1), dim=1)            # (K, 2bz, nk)
        fz = torch.fft.fftfreq(2 * bz, device=self.dev)
        ph = torch.exp(-2j * math.pi * fz[None, None, :] * s[:, :, None]).to(torch.complex64)  # (C, V, 2bz)
        out = torch.fft.ifft(Z[:, None, None] * ph[None, :, :, :, None], dim=3)[:, :, :, :bz]  # (K, C, V, bz, nk)
        z = torch.arange(bz, device=self.dev, dtype=torch.float32)
        zz = z[None, None, :] - s[:, :, None]
        z0 = torch.floor(zz)
        f = zz - z0
        wp = torch.cat([self.w, torch.zeros(1, device=self.dev)])
        wv = 0.0
        for d, wt in ((0, 1 - f), (1, f)):
            iz = (z0 + d).long()
            iz = torch.where((iz >= 0) & (iz < bz), iz, torch.full_like(iz, bz))
            wv = wv + wp[iz] * wt
        return out, wv * m[:, :, None]

    def _score_batch(self, rise, twist, cn: int) -> np.ndarray:
        """(C, K) scores of candidates in Ccn, every class."""
        dev = self.dev
        ang, shifts, m = self._views(rise, twist)
        C, V = ang.shape
        a = torch.as_tensor(ang, device=dev, dtype=torch.float32)
        mm = torch.as_tensor(m, device=dev, dtype=torch.float32)
        Ys, wv = self._shift(torch.as_tensor(shifts, device=dev, dtype=torch.float32), mm)
        a2 = torch.cat([a, a + math.pi], 1)                                   # (C, 2V): the views and their mirrors
        d = a2[:, :, None] - a2[:, None, :]                                    # (C, 2V, 2V)
        wn = self.wn(cn)                                                       # (nk, n)
        n = torch.arange(wn.shape[1], device=dev, dtype=torch.float32)
        cosn = torch.cos(d[..., None] * n)                                     # (C, 2V, 2V, n)
        cosn[..., 1:] *= 2.0
        Kk = torch.einsum("cijn,kn->ckij", cosn, wn)                           # (C, nk, 2V, 2V) kappa_k(psi_i - psi_j)
        del cosn
        k0 = wn[:, 0] + 2 * wn[:, 1:].sum(1)                                   # (nk,) kappa_k(0)
        w2 = torch.cat([wv, wv], 1)                                            # (C, 2V, bz)
        dn = self.noise * k0[None, None, :, None] / w2.clamp_min(1e-4).permute(0, 2, 1)[:, :, None, :]   # (C, bz, nk, 2V)
        A = Kk[:, None] + torch.diag_embed(dn)                                 # (C, bz, nk, 2V, 2V)
        Ai = torch.linalg.inv(A)
        del A
        out = np.zeros((C, self.K), np.float32)
        Vi = torch.arange(V, device=dev)
        q00, q11, q01 = Ai[..., Vi, Vi], Ai[..., Vi + V, Vi + V], Ai[..., Vi, Vi + V]   # (C, bz, nk, V)
        det = (q00 * q11 - q01 * q01)
        sc = (wv >= 0.5).float() * mm[:, :, None]                              # (C, V, bz) rows scored
        others = (wv.sum(1, keepdim=True) - wv)                                # (C, V, bz) the other views there
        sc = sc * (others >= 0.5).float()
        sc = sc.permute(0, 2, 1)[:, :, None, :] * self.kw[None, None, :, None]   # (C, bz, nk, V)
        Aic = Ai.to(torch.complex64)
        del Ai
        for c in range(self.K):
            y = Ys[c].permute(0, 2, 3, 1)                                      # (C, bz, nk, V)
            y2 = torch.cat([y, torch.conj(y)], -1)                             # (C, bz, nk, 2V)
            al = torch.einsum("cznij,cznj->czni", Aic, y2)  # K^-1 y
            # the pair (view, mirror) left out: r = Q^-1 alpha_B, Q = the pair's 2 x 2 block of K^-1
            r = (q11 * al[..., :V] - q01 * al[..., V:]) / det
            yh = y - r                                                         # the prediction from the other views
            # per Fourier radius the correlation of the views with their predictions, then a mean over the radii
            # weighted by the views' own power (the same for every candidate): pooled over radii, a candidate whose
            # predictions vanish where the noise is (wide view spacing) would be scored on the clean radii alone
            num = (sc * (torch.conj(y) * yh).real).sum((1, 3))                  # (C, nk)
            py = (sc * y.abs() ** 2).sum((1, 3))
            den = torch.sqrt(py) * torch.sqrt((sc * yh.abs() ** 2).sum((1, 3)))     # (sqrt(p1) sqrt(p2), float32)
            ck = num / den.clamp_min(1e-12)
            wk = py.mean(0, keepdim=True)
            out[:, c] = ((ck * wk).sum(1) / wk.sum(1).clamp_min(1e-12)).cpu().numpy()
        return out

    def score(self, rise, twist, cn: int, log_every: float = 0.0) -> dict:
        """Scores of candidates (arrays rise_a, |twist| deg) in Ccn: dict(score (C,) the mean over classes,
        se (C,), per_class (C, K))."""
        rise = np.asarray(rise, np.float64).reshape(-1)
        twist = np.asarray(twist, np.float64).reshape(-1)
        C = len(rise)
        out = np.zeros((C, self.K), np.float32)
        Vmax = len(self._views([max(float(rise.min()), 1e-3)], [0.0])[0][0]) if C else 1
        nb = self.batch(Vmax)
        t0 = last = time.perf_counter()
        for i in range(0, C, nb):
            sl = slice(i, min(C, i + nb))
            out[sl] = self._score_batch(rise[sl], twist[sl], cn)
            if log_every and time.perf_counter() - last > log_every:
                last = time.perf_counter()
                self.log(f"[helscan] C{cn}: {min(C, i + nb):,} of {C:,} candidates scored "
                         f"({time.perf_counter() - t0:.0f} s)")
        n = out.shape[1]
        return dict(score=out.mean(1), se=out.std(1, ddof=1) / math.sqrt(n) if n > 1 else np.zeros(C),
                    per_class=out)


# --------------------------------------------------------------------------------------------- the grid
def canonical_twists(lo: float, hi: float, cn: int, step: float) -> np.ndarray:
    """|twist| values on a grid of `step` deg in [0, 180 / cn] (a twist under Ccn is defined modulo 360 / cn, and its
    sign is the hand) whose equivalents t, -t, +- t + 360 j / cn reach the user's range [lo, hi]."""
    per = 360.0 / cn
    g = np.arange(0.0, 0.5 * per + 1e-9, step)
    if not len(g):
        return g
    keep = np.zeros(len(g), bool)
    for j in range(-cn - 1, cn + 2):
        for s in (1, -1):
            v = s * g + j * per
            keep |= (v >= lo - 0.5 * step) & (v <= hi + 0.5 * step)
    return g[keep]


def in_range(t: float, lo: float, hi: float, cn: int) -> float:
    """The equivalent of a |twist| (t, -t, +- t + 360 j / cn) inside [lo, hi], nearest its middle (t itself when
    none is)."""
    per = 360.0 / cn
    best, bd = t, math.inf
    mid = 0.5 * (lo + hi)
    for j in range(-cn - 1, cn + 2):
        for s in (1, -1):
            v = s * t + j * per
            if lo - 1e-6 <= v <= hi + 1e-6 and -180.0 < v <= 180.0 and abs(v - mid) < bd:
                best, bd = v, abs(v - mid)
    return float(best)


def grid(rise_min: float, rise_max: float, twist_min: float, twist_max: float, cn: int, length_a: float,
         radius_a: float, res_a: float, fine: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The scan's (rise, |twist|) grid for Ccn (module docstring: steps p d / L and p d / (r L) rad, divided by fine),
    and each point's twist step (deg)."""
    lstep = res_a / length_a / fine
    rises = np.exp(np.arange(math.log(rise_min), math.log(rise_max) + 0.5 * lstep, lstep))
    R, T, S = [], [], []
    for p in rises:
        st = math.degrees(p * res_a / (radius_a * length_a)) / fine
        st = min(st, 2.0)
        tw = canonical_twists(twist_min, twist_max, cn, st)
        R.append(np.full(len(tw), p))
        T.append(tw)
        S.append(np.full(len(tw), st))
    return np.concatenate(R), np.concatenate(T), np.concatenate(S)


# --------------------------------------------------------------------------------------------- the scan
@dataclass
class ScanSettings:
    rise_min_a: float = 1.0
    rise_max_a: float = 20.0
    twist_min_deg: float = 0.0
    twist_max_deg: float = 180.0
    point_group: str = "C1"           # the stated point group about the axis (never searched)
    max_scored: int = 20000           # per point group: above this, the layer lines pick which grid points are scored
    n_keep: int = 20                  # candidates listed
    tie_se: float = 2.0
    refine: bool = True


def _local_maxima(R, T, sc, rstep_log, tsteps, n: int) -> list[int]:
    """Indices of the best points that are not within 2.5 steps (rise and twist) of a better one."""
    o = np.argsort(-sc)
    out = []
    lr = np.log(R)
    for i in o:
        if any(abs(lr[i] - lr[j]) <= 2.5 * rstep_log and abs(T[i] - T[j]) <= 2.5 * max(tsteps[i], tsteps[j])
               for j in out):
            continue
        out.append(int(i))
        if len(out) >= n:
            break
    return out


def order_shift(c1: dict, c2: dict) -> int:
    """d != 0 when two lattices of one point group have the same pitch (within 1 %) and 1 / rise differs by d / pitch:
    on every layer line of m != 0 the orders shift by m d and the lines stay where they are (helindex's order_shift_of),
    so their power spectra are the same up to where each line peaks across the axis; else 0."""
    if c1["cn"] != c2["cn"] or not c1.get("pitch_a") or not c2.get("pitch_a"):
        return 0
    p1, p2 = float(c1["pitch_a"]), float(c2["pitch_a"])
    if abs(p1 - p2) > 0.01 * p2:
        return 0
    d = p2 * (1.0 / c1["rise_a"] - 1.0 / c2["rise_a"])
    return int(round(d)) if abs(d - round(d)) < 0.15 and round(d) else 0


def annotate(cands: list[dict], per_class: np.ndarray, tie_se: float = 2.0) -> list[dict]:
    """Ranks, ties with the best (the difference paired over the same classes), order-shift relatives, the same 1-start
    pitch, multiples."""
    from .helindex import _multiple
    o = np.argsort([-c["score"] for c in cands], kind="stable")
    cands = [cands[i] for i in o]
    per_class = per_class[o]
    for i, c in enumerate(cands):
        c["rank"] = i + 1
        d = per_class[0] - per_class[i]
        n = len(d)
        se = float(d.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
        c["behind_best"] = round(float(d.mean()), 4)
        c["behind_se"] = round(se, 4)
        c["tie_with_best"] = bool(i > 0 and d.mean() <= tie_se * max(se, 1e-9))
        notes = []
        for j in range(i):
            q = cands[j]
            k = _multiple(dict(c, cn=c["cn"]), dict(q, cn=q["cn"])) if c["cn"] == q["cn"] else 0
            if k:
                c.setdefault("multiple_of", dict(rank=q["rank"], k=k))
                notes.append(f"{k}x the screw of #{q['rank']}")
                continue
            k = _multiple(dict(q, cn=q["cn"]), dict(c, cn=c["cn"])) if c["cn"] == q["cn"] else 0
            if k:
                c.setdefault("multiple_of", dict(rank=q["rank"], k=-k))
                notes.append(f"1/{k} of the screw of #{q['rank']}")
                continue
            d_ = order_shift(c, q)
            if d_:
                c.setdefault("same_lines_as", dict(rank=q["rank"], shift=d_))
                notes.append(f"the same layer lines as #{q['rank']} (Bessel orders shifted by {d_})")
            elif q["cn"] == c["cn"] and q.get("pitch_a") and c.get("pitch_a") and \
                    abs(q["pitch_a"] - c["pitch_a"]) <= 0.02 * q["pitch_a"]:
                c.setdefault("same_pitch_as", q["rank"])
                notes.append(f"the same 1-start pitch as #{q['rank']}: told apart only by the subunits' lines")
        c["notes"] = notes
    return cands


EXPLAIN_SHARE = 0.6      # a lattice scored explains at least this share of the best share of the observed lines


def check_counts(n_keep, max_scored, radius_a=0.0) -> None:
    """Refuses a scan that could list or score nothing (when the job is made, and before the scan scores: n_keep 0
    failed in the last step, after every grid point was scored) and a negative filament radius."""
    if int(n_keep) < 1:
        raise ValueError("n_keep: at least 1 candidate is listed")
    if int(max_scored) < 1:
        raise ValueError("max_scored: at least 1 grid point is scored per point group")
    if float(radius_a or 0) < 0:
        raise ValueError("radius_a: the filament's outer radius in A (0: from the picking's filament width)")


def scan(prep: dict, s: ScanSettings, lines=None, dk: float = 0.0, dev=None, log=print) -> dict:
    """Stage 1 over the whole range: per point group the grid (module docstring), filtered by the layer lines when it
    is larger than s.max_scored, scored on held-out class averages; the best local maxima refined on grids three times
    finer and listed with their ambiguities. lines / dk: helindex.observed_lines of the segments' sum of power spectra
    (optional: without them every grid point is scored, and a point group whose grid holds more than s.max_scored
    points is refused - there is nothing to choose among them by)."""
    from .helindex import point_groups, score_lattices, IndexSettings
    check_counts(s.n_keep, s.max_scored, prep.get("radius_a", 0.0))
    t0 = time.perf_counter()
    groups = point_groups(IndexSettings(point_group=s.point_group))
    sc = Scorer(prep, dev=dev, log=log)
    L, r, d = float(prep["length_a"]), float(prep["radius_a"]), float(prep["res_a"])
    log(f"[helscan] {sc.K} class averages, "
        f"{prep['box']} px at {prep['apix']:.2f} A (length used {L:.0f} A, radius {r:.0f} A), {sc.max_views} views at most")
    cands, landscape, pair_rows, info = [], {}, [], {}
    # the layer lines as a hard filter: a lattice must explain (the lowest Bessel order of its line within the line's
    # range, helindex.score_lattices) most of the observed lines - at least EXPLAIN_SHARE of the best share any grid
    # point reaches. The soft score (explained less a penalty per predicted line not seen) is only the order within the
    # filter: at the resolution of class averages most predicted lines are too weak to be seen, and the penalty put
    # lattices predicting few lines first (EMPIAR-13411 type IVb pilus, 8.01 A / 94.55 deg: explains all 3 observed
    # lines, soft score -1.2; a C3 7.98 A / 57.1 deg explaining 2 of 3, soft 5.8)
    grids = {}
    for cn in groups:
        R, T, S = grid(s.rise_min_a, s.rise_max_a, s.twist_min_deg, s.twist_max_deg, cn, L, r, d)
        ex = ll = None
        if lines and len(R):
            qs = [score_lattices(lines, dk, R[i:i + 20000], T[i:i + 20000], cn, soft=True) for i in range(0, len(R), 20000)]
            ll = np.concatenate([q["score"] for q in qs])
            ex = np.concatenate([score_lattices(lines, dk, R[i:i + 20000], T[i:i + 20000], cn)["explained"]
                                 for i in range(0, len(R), 20000)])
        grids[cn] = (R, T, S, ex, ll)
    best_ex = max([float(g[3].max()) for g in grids.values() if g[3] is not None and len(g[3])] or [0.0])
    for cn in groups:
        R, T, S, ex, ll = grids[cn]
        n_grid = len(R)
        if not n_grid:
            continue
        filt = False
        if ex is not None and best_ex > 0:
            keep = ex >= EXPLAIN_SHARE * best_ex - 1e-9
            R, T, S, ex, ll = R[keep], T[keep], S[keep], ex[keep], ll[keep]
            filt = n_grid > len(R)
            if not len(R):
                info[f"C{cn}"] = dict(grid=int(n_grid), scored=0, filtered=True, seconds=0.0)
                log(f"[helscan] C{cn}: none of {n_grid:,} grid points explains the observed layer lines")
                continue
        if len(R) > s.max_scored:
            if ll is None:
                raise ValueError(f"C{cn}: {n_grid:,} grid points and no layer lines to choose among them: narrow the "
                                 "range or allow more (max_scored)")
            o = np.lexsort((-ll, -ex))[:s.max_scored]
            R, T, S, ex, ll = R[o], T[o], S[o], ex[o], ll[o]
            filt = True
        t1 = time.perf_counter()
        q = sc.score(R, T, cn, log_every=20.0)
        log(f"[helscan] C{cn}: {len(R):,} of {n_grid:,} grid points scored"
            + (" (those explaining the observed layer lines)" if filt else "") + f" in {time.perf_counter() - t1:.1f} s; best "
            f"{q['score'].max():.4f}")
        info[f"C{cn}"] = dict(grid=int(n_grid), scored=int(len(R)), filtered=filt,
                              seconds=round(time.perf_counter() - t1, 1))
        landscape[f"C{cn}"] = dict(rise=R.astype(np.float32), twist=T.astype(np.float32),
                                   score=q["score"].astype(np.float32),
                                   ll=None if ll is None else ll.astype(np.float32))
        top = _local_maxima(R, T, q["score"], d / L, S, max(4, s.n_keep))
        for i in top:
            c = dict(rise_a=float(R[i]), twist_deg=float(T[i]), cn=cn, score=float(q["score"][i]),
                     se=float(q["se"][i]), tstep=float(S[i]), ll_score=None if ll is None else float(ll[i]))
            cands.append(c)
            pair_rows.append(q["per_class"][i])
    if not cands:
        raise ValueError("no grid point in the range (check the rise and twist ranges)")
    # the best candidates refined: grids 3x finer (+- 1.5 steps), then the best of each kept
    o = np.argsort([-c["score"] for c in cands])[:max(s.n_keep, 8)]
    cands = [cands[i] for i in o]
    pair_rows = [pair_rows[i] for i in o]
    if s.refine:
        t1 = time.perf_counter()
        for ci, c in enumerate(cands):
            lstep = d / L / 3.0
            rr = c["rise_a"] * np.exp(np.arange(-4, 5) * lstep)
            tt = c["twist_deg"] + np.arange(-4, 5) * c["tstep"] / 3.0
            RR, TT = np.meshgrid(rr, tt, indexing="ij")
            RR, TT = RR.reshape(-1), TT.reshape(-1)
            ok = (TT >= 0) & (TT <= 180.0 / c["cn"]) & (RR >= s.rise_min_a * 0.98) & (RR <= s.rise_max_a * 1.02)
            if lines and best_ex > 0:              # (the refined lattice still explains the lines)
                ok &= score_lattices(lines, dk, RR, TT, c["cn"])["explained"] >= EXPLAIN_SHARE * best_ex - 1e-9
            if not ok.any():
                continue
            q = sc.score(RR[ok], TT[ok], c["cn"])
            i = int(np.argmax(q["score"]))
            if q["score"][i] > c["score"]:
                c.update(rise_a=float(RR[ok][i]), twist_deg=float(TT[ok][i]), score=float(q["score"][i]),
                         se=float(q["se"][i]))
                pair_rows[ci] = q["per_class"][i]
        log(f"[helscan] {len(cands)} candidates refined on 3x finer grids in {time.perf_counter() - t1:.1f} s")
    # duplicates after refinement (two maxima that met)
    keep, seen = [], []
    for i, c in enumerate(sorted(range(len(cands)), key=lambda k: -cands[k]["score"])):
        cc = cands[c]
        if any(q["cn"] == cc["cn"] and abs(q["rise_a"] - cc["rise_a"]) <= 0.5 * d / L * cc["rise_a"]
               and abs(q["twist_deg"] - cc["twist_deg"]) <= 0.5 * cc["tstep"] for q in seen):
            continue
        seen.append(cc)
        keep.append(c)
    cands = [cands[i] for i in keep][:s.n_keep]
    P = np.stack([pair_rows[i] for i in keep][:s.n_keep])
    for c in cands:
        tw = c["twist_deg"]
        c.update(sym=f"C{c['cn']}", twist_in_range=round(in_range(tw, s.twist_min_deg, s.twist_max_deg, c["cn"]), 4),
                 pitch_a=round(360.0 * c["rise_a"] / tw, 2) if tw > 1e-6 else None,
                 subunits_per_turn=round(360.0 / tw, 3) if tw > 1e-6 else None)
    if lines:
        for c in cands:
            q = score_lattices(lines, dk, [c["rise_a"]], [c["twist_deg"]], c["cn"])
            c["lines_explained"] = round(float(q["explained"][0]), 3)
            c["lines_missing"] = int(q["missing"][0])
    cands = annotate(cands, P, s.tie_se)
    for c in cands:
        for k in ("rise_a", "twist_deg"):
            c[k] = round(c[k], 4)
        c["score"], c["se"] = round(c["score"], 5), round(c["se"], 5)
        # the scan grid's steps here (what the class averages tell apart, module docstring): a refinement's rise /
        # twist search bounds are set from them (web/helscan.js: +- 3 steps, within 1 - 10 % and 1 - 10 deg)
        c["rise_step_a"] = round(c["rise_a"] * (math.exp(d / L) - 1.0), 4)
        c["twist_step_deg"] = round(float(c.pop("tstep", 0.0) or 0.0), 4)
    warnings = []
    ties = [c for c in cands if c["tie_with_best"]]
    if ties:
        warnings.append(f"{len(ties)} candidate(s) score within {s.tie_se:g} standard errors of the best "
                        f"({', '.join('#' + str(c['rank']) for c in ties[:6])}): the class averages do not tell them "
                        "apart (the share of the layer lines each explains is listed beside them)")
    warnings.append("the hand is not determined by projections: every candidate holds for twist and -twist")
    if any(v["filtered"] for v in info.values()):
        warnings.append(f"only lattices explaining at least {EXPLAIN_SHARE:.0%} of the best share of the observed "
                        "layer lines were scored in " + ", ".join(k for k, v in info.items() if v["filtered"]) +
                        ": a lattice whose lines were misread (a line too weak or merged with another) may be missing")
    return dict(candidates=cands, landscape=landscape, groups=info, warnings=warnings, classes=sc.K, max_views=sc.max_views, seconds=round(time.perf_counter() - t0, 1),
                prep=dict(apix=prep["apix"], box=prep["box"], bu=prep["bu"], radius_a=round(r, 1),
                          length_a=round(L, 1), res_a=round(d, 2)))
