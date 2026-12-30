# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The CTF of a whole tilt series in one fit, constrained by the tilt geometry.

Per tilt the image is cut into half-overlapping tiles; each tile's centre lies at a distance d (Å) from the tilt axis
through the image centre. On a specimen whose mid-plane is tilted by theta + delta, the defocus there is

    df(d) = df_t - hand x tan(theta_t + delta) x d                  (RELION 5's geometry: defocus = U + hand x depth)

so the tiles are grouped into strips parallel to the axis (`spread_a` of defocus each at most) and every strip's
mean |FT| is fitted at once: one smooth background and envelope per tilt (polynomials in |k|, least squares, as
preprocess.estimate_ctf), the CTF^2 of each strip at its own defocus. Unlike a strip along the axis (the per-tilt
fit before), every tile of a tilted image is used. A thick specimen and a tile wider than a strip average CTF^2 over
a range of defocus; both fade the rings as

    <CTF^2> = 1/2 [1 - cos(2 chi) sinc(pi lambda k^2 t / cos(theta)) sinc(pi lambda k^2 |slope| w)]

(McMullan et al. 2015 for the thickness, as CTFFIND5 - Elferich et al. 2024 - fits it; uniform ranges of defocus,
their characteristic functions multiply). Shared by the series: the astigmatism (the objective lens', fixed in the
camera frame), the specimen's tilt offset delta, its thickness t and the sign of the gradient (the hand); per tilt:
the defocus. Order: per-tilt defocus (circular), shared astigmatism, delta, thickness, per-tilt defocus again; tilts
whose defocus is far from their neighbours' and fitted to low resolution are searched again near them.

The defocus reported is the image centre's on the specimen mid-plane (tomo_io.CTF_AT_IMAGE), U >= V, angle of U from
the image x axis (RELION's convention).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import preprocess as pp
from .engine import Optics


def _tile_spectra(img: torch.Tensor, apix: float, tile: int, axis_deg: float):
    """sqrt of the power spectrum of every half-overlapping tapered tile (n, tile, tile // 2 + 1) and the tiles'
    distances from the tilt axis through the image centre (n,) Å."""
    ny, nx = img.shape
    st = tile // 2
    tiles = img.unfold(0, tile, st).unfold(1, tile, st)
    nr, nc = tiles.shape[:2]
    dev = img.device
    r = torch.arange(tile, device=dev, dtype=torch.float32)
    edge = torch.clamp(torch.minimum(r, tile - 1 - r) / (tile * 0.05), max=1.0)
    win = torch.sin(0.5 * math.pi * edge) ** 2
    out = []
    for i in range(nr):
        t = tiles[i].float()
        t = (t - t.mean((1, 2), keepdim=True)) * win[None, :, None] * win[None, None, :]
        out.append(torch.fft.rfft2(t).abs().pow(2))
    ps = torch.cat(out)                                              # (nr * nc, tile, h), row-major
    cy = (torch.arange(nr, device=dev).float() * st + tile / 2 - ny // 2) * apix
    cx = (torch.arange(nc, device=dev).float() * st + tile / 2 - nx // 2) * apix
    Y, X = torch.meshgrid(cy, cx, indexing="ij")
    a = math.radians(axis_deg)
    d = (X * math.cos(a) + Y * math.sin(a)).flatten()                # along the perpendicular (cos a, sin a)
    return ps, d


class _Tilt:
    """One tilt's strips: band pixels of each strip's mean spectrum, concatenated (P,), with their |k|^2,
    cos / sin 2 phi, Cs term, the strip's distance and weight, the smooth basis."""

    def __init__(self, img, apix, optics, tile, axis_deg, theta, spread_a, res_lo, res_hi, deg, d_max=None):
        dev = img.device
        ps, d = _tile_spectra(img, apix, tile, axis_deg)
        t = abs(math.tan(math.radians(theta)))
        width = max(spread_a / t, 0.5 * tile * apix) if t > 1e-3 else 1e12
        b = torch.round(d / width).long()
        keys = torch.unique(b)
        fy, fx = pp.freqs(tile, dev)
        box_a = tile * apix
        sy, sx = (fy / box_a)[:, None], (fx / box_a)[None, :]
        k2 = sx * sx + sy * sy
        k = k2.sqrt()
        spots = pp.spot_mask(ps.mean(0).sqrt(), k, 6.0)
        band = (k >= 1 / res_lo) & (k <= 1 / res_hi) & ~spots
        ang = torch.atan2(sy.expand_as(k2), sx.expand_as(k2))
        kb = k[band]
        kn = (kb - 1 / res_lo) / (1 / res_hi - 1 / res_lo)
        B0 = pp._basis(kn, deg)
        ys, Bs, ds, ns = [], [], [], []
        for key in keys.tolist():
            sel = b == key
            n = int(sel.sum())
            y = ps[sel].mean(0).sqrt()[band]
            ys.append(y)
            Bs.append(B0 * math.sqrt(n))
            ds.append(float(d[sel].mean()))
            ns.append(n)
        mu = torch.cat(ys).mean()
        sd = torch.cat(ys).std()
        w = torch.cat([torch.full_like(kb, math.sqrt(n)) for n in ns])
        self.y = torch.cat([(y - mu) / sd for y in ys]) * w
        self.n_eff = 0.25 * len(self.y)      # independent spectrum pixels (half-overlapping tiles, Hermitian halves)
        self.B = torch.cat(Bs)
        self.ds = torch.tensor(ds, device=dev)
        self.ns = ns
        nb = len(ns)
        self.k2 = k2[band].repeat(nb)
        self.c2a = torch.cos(2 * ang[band]).repeat(nb)
        self.s2a = torch.sin(2 * ang[band]).repeat(nb)
        self.dpix = torch.repeat_interleave(self.ds, len(kb))
        lam, cs = optics.wavelength, optics.cs_mm * 1e7
        q0 = optics.q0
        self.c0 = (-0.5 * math.pi * cs * lam ** 3 * k2[band] * k2[band]
                   + math.atan(q0 / math.sqrt(1 - q0 ** 2))).repeat(nb)
        self.lam = lam
        self.theta = theta
        self.smear_a = (tile * apix, min(width, 1e6) if t > 1e-3 else 0.0)  # tile and strip widths (Å)
        self.ps_centre = ps[(d.abs() <= max(width, tile * apix) / 2)].mean(0).sqrt() if bool(
            (d.abs() <= max(width, tile * apix) / 2).any()) else ps.mean(0).sqrt()
        self.k, self.fy, self.fx, self.box_a, self.spots = k, fy, fx, box_a, spots

    def c2(self, df, ax, ay, slope, thick):
        """<CTF^2> (m, P) for candidates df (m,), astigmatism half-vector (ax, ay) (m,), gradient slope (m,) Å/Å,
        thickness (m,) Å."""
        loc = df[:, None] + slope[:, None] * self.dpix[None] + ax[:, None] * self.c2a + ay[:, None] * self.s2a
        chi = math.pi * self.lam * loc * self.k2 + self.c0
        cth = max(math.cos(math.radians(self.theta)), 0.2)
        att = (torch.sinc(self.lam * self.k2[None] * (thick[:, None] / cth))
               * torch.sinc(self.lam * self.k2[None] * slope.abs()[:, None] * self.smear_a[0])
               * torch.sinc(self.lam * self.k2[None] * slope.abs()[:, None] * self.smear_a[1]))
        return 0.5 * (1 - torch.cos(2 * chi) * att)

    def score(self, df, ax, ay, slope, thick, chunk=16):
        out = []
        for i in range(0, len(df), chunk):
            s = slice(i, i + chunk)
            out.append(pp._fit_score(self.y, self.c2(df[s], ax[s], ay[s], slope[s], thick[s]), self.B))
        return torch.cat(out)


def _slope(hand, theta, delta):
    return -hand * math.tan(math.radians(theta + delta))


def fit_series(images, apix: float, optics: Optics, tilt_deg, axis_deg: float, hand: int = -1,
               df_range=(5000.0, 50000.0), pre_exposure=None, tile: int = 512, spread_a: float = 300.0,
               res_lo: float = 50.0, res_hi: float = 6.0, deg: int = 4, delta_range: float = 6.0,
               thick_max: float = 4000.0, fit_hand: bool = True, prior_sd_a: float = 500.0,
               thick_from_deg: float = 30.0, thickness_a=None, delta_deg=None,
               res_hi_cos: bool = True, log=None) -> dict:
    """Every tilt's defocus (image centre, mid-plane), the shared astigmatism, tilt offset, thickness and gradient
    sign. images: 2D tensors (one device) or functions returning one; tilt_deg: nominal tilts. Returns dict(tilts=[dict(defocus_u,
    defocus_v, defocus_angle, fit_res_a, score)], astig_a, astig_angle, delta_deg, thickness_a, hand_sign)."""
    tilt_deg = np.asarray(tilt_deg, np.float64)
    T = len(images)
    say = log or (lambda m: None)
    res_hi = max(res_hi, 2.1 * apix)                   # (below Nyquist)
    tl = []
    for img, th in zip(images, tilt_deg):              # (an image or a function reading it: one in memory at a time)
        img = img() if callable(img) else img
        from .tomo_preprocess import ctf_tile          # each image's own tile: the largest even one it holds (511-
        rh = max(res_hi / math.sqrt(max(math.cos(math.radians(th)), 0.25)) if res_hi_cos else res_hi, 2.1 * apix)
        tl.append(_Tilt(img, apix, optics, ctf_tile(img.shape, tile, th), axis_deg, float(th), spread_a, res_lo, rh,
                        deg))                          # pixel images raised in unfold; a series may mix sizes)
        dev = img.device
        del img
    one = lambda v, m: torch.full((m,), float(v), device=dev)

    def scan(t, dfs, ax, ay, delta, thick, sign):
        m = len(dfs)
        sl = sign * _slope(hand, tilt_deg[t], delta)
        return tl[t].score(dfs, one(ax, m), one(ay, m), one(sl, m), one(thick, m))

    # 1) per-tilt defocus, circular, nominal geometry
    grid = torch.exp(torch.linspace(math.log(df_range[0]), math.log(df_range[1]), 400, device=dev))
    df = np.zeros(T)
    sc = np.zeros(T)
    for t in range(T):
        s = scan(t, grid, 0, 0, 0.0, 0.0, 1.0)
        j = int(s.argmax())
        loc = float(grid[j]) + torch.linspace(-150, 150, 31, device=dev)
        s2 = scan(t, loc, 0, 0, 0.0, 0.0, 1.0)
        df[t], sc[t] = float(loc[int(s2.argmax())]), float(s2.max())
    df = _near_series(df, sc, tilt_deg, lambda t, g: scan(t, g, 0, 0, 0.0, 0.0, 1.0), dev, say)
    df = _consistent(df, sc, tilt_deg, lambda t, g: scan(t, g, 0, 0, 0.0, 0.0, 1.0), dev, say)
    order = np.argsort(np.abs(tilt_deg))
    low = order[: max(3, int(np.sum(np.abs(tilt_deg) <= 30)))]

    def total(ax, ay, delta, thick, sign, tilts=None, span=150.0, n=7):
        """Sum over tilts of each tilt's best score near its defocus."""
        tot = 0.0
        best = {}
        for t in (range(T) if tilts is None else tilts):
            g = torch.as_tensor(df[t] + np.linspace(-span, span, n), dtype=torch.float32, device=dev)
            s = scan(t, g, ax, ay, delta, thick, sign)
            j = int(s.argmax())
            tot += float(s[j])
            best[t] = float(g[j])
        return tot, best

    # 2) gradient sign (hand x the axis direction), decided with the tilt offset below; until then the hand's
    sign = 1.0
    hi = [t for t in range(T) if abs(tilt_deg[t]) >= 15]
    # 3) shared astigmatism on the low tilts: magnitude x angle grid, then local
    best = (total(0, 0, 0.0, 0.0, sign, low)[0], 0.0, 0.0)
    mean_df = float(np.median(df[low]))
    top = max(0.04 * mean_df, 400.0)
    for A in np.linspace(top / 8, top, 8):
        for ang in np.arange(0, 180, 15.0):
            ax, ay = 0.5 * A * math.cos(2 * math.radians(ang)), 0.5 * A * math.sin(2 * math.radians(ang))
            s, _ = total(ax, ay, 0.0, 0.0, sign, low)
            if s > best[0]:
                best = (s, ax, ay)
    for step in (60.0, 20.0):
        improved = True
        while improved:
            improved = False
            for dx, dy in ((step, 0), (-step, 0), (0, step), (0, -step)):
                s, _ = total(best[1] + dx, best[2] + dy, 0.0, 0.0, sign, low)
                if s > best[0] + 1e-6:
                    best, improved = (s, best[1] + dx, best[2] + dy), True
    ax, ay = best[1], best[2]
    # 4) gradient sign and tilt offset delta together, on the tilts from 15 deg; 5) thickness on every tilt
    delta = 0.0
    if len(hi) >= 3 and (delta_range > 0 or fit_hand):
        cands = np.arange(-delta_range, delta_range + 1e-6, 1.0) if delta_range > 0 else np.zeros(1)
        best_sd = None
        for sg in ((1.0, -1.0) if fit_hand else (sign,)):
            sd = [total(ax, ay, float(x), 0.0, sg, hi)[0] for x in cands]
            j = int(np.argmax(sd))
            if best_sd is None or sd[j] > best_sd[0]:
                best_sd = (sd[j], sg, float(cands[j]))
        _, sign, c = best_sd
        if delta_range > 0:
            fine = np.arange(c - 0.75, c + 0.76, 0.25)
            sd = [total(ax, ay, float(x), 0.0, sign, hi)[0] for x in fine]
            delta = float(fine[int(np.argmax(sd))])
        if sign < 0:
            say("defocus gradient against the hand's: the series' gradient sign is turned")
    if delta_deg is not None and np.isfinite(float(delta_deg)):        # (given: an evaluation's truth)
        delta = float(delta_deg)
    thick = 0.0
    if thickness_a is not None and np.isfinite(float(thickness_a)):
        thick, thick_max = float(thickness_a), 0.0
    if thick_max > 0:
        cands = np.arange(0.0, thick_max + 1, 250.0)
        steep = [t for t in range(T) if abs(tilt_deg[t]) >= thick_from_deg]
        steep = steep if len(steep) >= 3 else None       # (the steep tilts: their paths are 1 / cos longer)
        st = [total(ax, ay, delta, float(x), sign, steep)[0] for x in cands]
        thick = float(cands[int(np.argmax(st))])
    # 6) per-tilt defocus with the shared terms: the maximum a posteriori under a broad prior around the series'
    #    trend (a + b sin(tilt), fitted to the tilts within 30 deg), so a noisy high tilt keeps the series' defocus
    #    unless its rings say otherwise
    if prior_sd_a > 0:
        mu = _series_trend(df, tilt_deg)
        for t in range(T):
            g = torch.as_tensor(mu[t] + np.arange(-3000, 3001, 20.0), dtype=torch.float32, device=dev)
            s64, g64 = pp._f64(scan(t, g, ax, ay, delta, thick, sign), g)    # (Apple MPS, Intel GPUs: on the CPU)
            s = s64.clamp(max=1 - 1e-9)
            ll = -0.5 * tl[t].n_eff * torch.log1p(-s) - (g64 - mu[t]) ** 2 / (2 * prior_sd_a ** 2)
            j = int(ll.argmax())
            df[t], sc[t] = float(g[j]), float(s[j])
    else:
        for t in range(T):
            g = torch.as_tensor(df[t] + np.arange(-600, 601, 40.0), dtype=torch.float32, device=dev)
            s = scan(t, g, ax, ay, delta, thick, sign)
            df[t], sc[t] = float(g[int(s.argmax())]), float(s.max())
        df = _consistent(df, sc, tilt_deg, lambda t, g: scan(t, g, ax, ay, delta, thick, sign), dev, say)
    _, fine = total(ax, ay, delta, thick, sign, span=40.0, n=17)
    A = 2 * math.hypot(ax, ay)
    ang = 0.5 * math.degrees(math.atan2(ay, ax)) % 180
    out = []
    for t in range(T):
        d0 = fine[t]
        u, v = d0 + A / 2, d0 - A / 2
        fr = _fit_res(tl[t], u, v, ang, optics, res_lo, deg)
        out.append(dict(defocus_u=u, defocus_v=v, defocus_angle=ang, fit_res_a=fr,
                        score=float(scan(t, torch.tensor([d0], device=dev), ax, ay, delta, thick, sign)[0])))
    say(f"series CTF: astigmatism {A:.0f} A at {ang:.0f} deg, tilt offset {delta:+.2f} deg, thickness {thick:.0f} A, "
        f"gradient sign {sign:+.0f}")
    return dict(tilts=out, astig_a=A, astig_angle=ang, delta_deg=delta, thickness_a=thick, hand_sign=sign)


def _series_trend(df, tilt_deg):
    """The series' defocus as a + b sin(tilt), least squares on the tilts within 30 deg, twice with the tilts more
    than 3 robust sd off left out (T,)."""
    x = np.sin(np.radians(tilt_deg))
    use = np.abs(tilt_deg) <= 30
    if use.sum() < 3:
        return np.full(len(df), float(np.median(df)))
    for _ in range(2):
        A = np.c_[np.ones(use.sum()), x[use]]
        c = np.linalg.lstsq(A, df[use], rcond=None)[0]
        r = df - (c[0] + c[1] * x)
        mad = 1.4826 * np.median(np.abs(r[use])) + 1e-6
        keep = use & (np.abs(r) <= 3 * mad + 50)
        if keep.sum() < 3 or (keep == use).all():
            break
        use = keep
    return c[0] + c[1] * x


def _fit_res(tt: _Tilt, u, v, ang, optics, res_lo, deg) -> float:
    try:
        fr, _ = pp._fit_resolution(tt.ps_centre, tt.k, u, v, ang, optics, tt.fy, tt.fx, tt.box_a, res_lo, deg,
                                   keep=~tt.spots)
        return float(fr)
    except Exception:
        return float("nan")


def _near_series(df, sc, tilt_deg, scan_fn, dev, say, far_a: float = 3000.0, window: float = 3000.0):
    """Tilts further than far_a from the median of the tilts within 30 deg (the series' defocus, where the rings are
    clearest) are searched again within +- window of it: a ring alias of a noisy high tilt fits about as well."""
    low = np.abs(tilt_deg) <= 30
    if low.sum() < 3:
        return df
    med = float(np.median(df[low]))
    df = df.copy()
    for t in range(len(df)):
        if abs(df[t] - med) > far_a:
            g = torch.as_tensor(med + np.arange(-window, window + 1, 25.0), dtype=torch.float32, device=dev)
            s = scan_fn(t, g)
            say(f"tilt {tilt_deg[t]:+.1f}: defocus {df[t]:.0f} -> {float(g[int(s.argmax())]):.0f} A (series {med:.0f})")
            df[t], sc[t] = float(g[int(s.argmax())]), float(s.max())
    return df


def _consistent(df, sc, tilt_deg, scan_fn, dev, say, far_a: float = 2500.0, window: float = 2500.0):
    """Tilts whose defocus is further than far_a from the median of the tilts within 15 deg of them are searched
    again within +- window of that median; the new value is kept (a ring alias in a noisy tilt fits as well, the
    neighbours' defocus is the better prior)."""
    df = df.copy()
    for t in range(len(df)):
        nb = [u for u in range(len(df)) if u != t and abs(tilt_deg[u] - tilt_deg[t]) <= 15]
        if len(nb) < 2:
            continue
        med = float(np.median(df[nb]))
        if abs(df[t] - med) > far_a:
            g = torch.as_tensor(med + np.arange(-window, window + 1, 25.0), dtype=torch.float32, device=dev)
            s = scan_fn(t, g)
            say(f"tilt {tilt_deg[t]:+.1f}: defocus {df[t]:.0f} -> {float(g[int(s.argmax())]):.0f} A "
                f"(neighbours {med:.0f})")
            df[t], sc[t] = float(g[int(s.argmax())]), float(s.max())
    return df
