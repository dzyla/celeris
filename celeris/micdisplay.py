# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The grey levels of a micrograph picture: the Python twin of web/micdisplay.js (the dashboard's viewers), for the
pictures the server makes (starred.render_png: Save image, the Starred gallery's zip, the Whole micrograph download).

Levels from the main population (`robust`: median and 1.4826 MAD of a regular sample of the inside, the window clipped to
+- 3 of them and measured again, 5 times) so that carbon, contamination, the hole edge or gold go black or white instead of
squeezing the ice into a few grey levels; optional flattening (the picture minus its Gaussian background at max(400 A,
2.5 particle diameters), made from the picture clipped to the population's +- 3 sd on a binned copy); window Auto =
centre -+ 2.576 sd (the 0.5 - 99.5 % of a Gaussian), Range = 0.5 - 99.5 % of the inside; black / white points as
fractions of that window, contrast about its middle, invert. The same sample, statistics, background and window as the
JS (tests/test_micdisplay.py runs both on the same pictures)."""
from __future__ import annotations

import math

import numpy as np

K = 2.576
FLAT_A = 400.0
MAX_SAMPLE = 200000
DEFAULTS = dict(mode="auto", flat=True, invert=False, black=0.0, white=1.0, contrast=1.0)


def boxes(sigma: float, n: int = 3) -> list[int]:
    """Radii of n box passes that make a Gaussian of sigma (as micdisplay.js)."""
    wi = math.sqrt(12 * sigma * sigma / n + 1)
    wl = int(math.floor(wi))
    if wl % 2 == 0:
        wl -= 1
    wu = wl + 2
    m = round((12 * sigma * sigma - n * wl * wl - 4 * n * wl - 3 * n) / (-4 * wl - 4))
    return [((wl if i < m else wu) - 1) // 2 for i in range(n)]


def _box(a: np.ndarray, r: int, axis: int) -> np.ndarray:
    """Running mean of 2r + 1 along axis, edges repeated."""
    pad = [(0, 0)] * a.ndim
    pad[axis] = (r + 1, r)
    c = np.cumsum(np.pad(a.astype(np.float64), pad, mode="edge"), axis=axis)
    n = a.shape[axis]
    hi = np.take(c, np.arange(2 * r + 1, 2 * r + 1 + n), axis=axis)
    lo = np.take(c, np.arange(0, n), axis=axis)
    return (hi - lo) / (2 * r + 1)


def gauss_blur(f: np.ndarray, sigma: float) -> np.ndarray:
    """The low-pass of micdisplay.js: three box passes per axis (edges repeated)."""
    if not sigma > 0.3:
        return np.asarray(f, np.float32)
    a = np.asarray(f, np.float64)
    for r in boxes(sigma):
        if r >= 1:
            a = _box(_box(a, r, 1), r, 0)
    return a.astype(np.float32)


def sample(f: np.ndarray) -> np.ndarray:
    """The sorted sample of the inside on micdisplay.js's grid (3 % margins)."""
    h, w = f.shape
    m = max(2, int(math.floor(min(w, h) * 0.03 + 0.5)))
    x0, y0 = min(m, w >> 2), min(m, h >> 2)
    iw, ih = w - 2 * x0, h - 2 * y0
    st = max(1, int(math.ceil(math.sqrt(iw * ih / MAX_SAMPLE))))
    s = np.asarray(f[y0:h - y0:st, x0:w - x0:st], np.float32).ravel()
    return np.sort(s[np.isfinite(s)])


def _median(s: np.ndarray) -> float:
    n = len(s)
    return float(s[n // 2]) if n % 2 else 0.5 * float(s[n // 2 - 1]) + 0.5 * float(s[n // 2])


def robust(s: np.ndarray, iters: int = 5, z: float = 3.0) -> tuple[float, float]:
    """(centre, sd) of the main population of the sorted sample s."""
    if not len(s):
        return 0.0, 1.0
    w = s
    c = _median(w)
    sd = 1.4826 * float(np.median(np.abs(w - c)))
    for _ in range(iters):
        if not sd > 0:
            break
        a, b = np.searchsorted(s, c - z * sd, "left"), np.searchsorted(s, c + z * sd, "right")
        if b - a < 16:
            break
        w = s[a:b]
        c = _median(w)
        sd = 1.4826 * float(np.median(np.abs(w - c)))
    if not sd > 0:
        sd = float(s[-1] - s[0]) / 6 or 1.0
    return c, sd


def pct(s: np.ndarray, p: float) -> float:
    return float(s[min(len(s) - 1, max(0, int(math.floor(p / 100 * (len(s) - 1) + 0.5))))]) if len(s) else 0.0


def background(f: np.ndarray, sigma: float, lo: float, hi: float, ref: np.ndarray | None = None) -> np.ndarray:
    """The slow background of f (as micdisplay.js): a normalised convolution of the pixels inside [lo, hi] (about ref,
    per pixel, when given) - outliers left out, not averaged in, so ice beside contamination keeps its level - with
    the clipped picture as a weak (1 %) fallback where a whole neighbourhood is outside; on a copy block-binned by q,
    back to full size bilinearly."""
    h, w = f.shape
    q = max(1, int(sigma // 6))
    bh, bw = -(-h // q), -(-w // q)
    f = np.asarray(f, np.float64)
    l, u = (lo, hi) if ref is None else (ref + lo, ref + hi)
    inside = ((f >= l) & (f <= u)).astype(np.float64)
    clip = np.clip(f, l, u)

    def binsum(a):
        return np.pad(a, ((0, bh * q - h), (0, bw * q - w))).reshape(bh, q, bw, q).sum((1, 3))
    g = lambda a: gauss_blur(a, sigma / q).astype(np.float64)   # noqa: E731
    e = 0.01
    b = (g(binsum(f * inside)) + e * g(binsum(clip))) / np.maximum(g(binsum(inside)) + e * g(binsum(np.ones_like(f))), 1e-12)

    def axis(n, nb):
        u = np.clip((np.arange(n) - (q - 1) / 2) / q, 0, nb - 1)
        i0 = np.minimum(np.floor(u).astype(int), max(nb - 2, 0)) if nb > 1 else np.zeros(n, int)
        t = u - i0 if nb > 1 else np.zeros(n)
        return i0, np.minimum(i0 + 1, nb - 1), t
    x0, x1, fx = axis(w, bw)
    y0, y1, fy = axis(h, bh)
    a0 = b[y0][:, x0] + fx * (b[y0][:, x1] - b[y0][:, x0])
    a1 = b[y1][:, x0] + fx * (b[y1][:, x1] - b[y1][:, x0])
    return (a0 + fy[:, None] * (a1 - a0)).astype(np.float32)


def flat_sigma(px: float, diameter_a: float | None = None) -> float:
    return max(FLAT_A, 2.5 * float(diameter_a or 0)) / px if px > 0 else 0.0


def process(f: np.ndarray, sigma: float = 0.0, flat_px: float = 0.0, mode: str = "auto", flat: bool = True,
            black: float = 0.0, white: float = 1.0, contrast: float = 1.0, **_) -> dict:
    """The picture's display floats `out`, the window lo / hi, its base window and the population's c / s."""
    out = gauss_blur(np.asarray(f, np.float32), sigma)
    s = sample(out)
    c, sd = robust(s)
    if flat and flat_px > 1:
        # twice: the first background (clip about the whole picture's population) gives the local level, the second
        # clips about it, so a dark blob in the ice leaves (almost) no bright rim beside it
        bg = background(out, flat_px, c - 3 * sd, c + 3 * sd)
        c1, s1 = robust(sample(out - bg))
        bg = background(out, flat_px, c1 - 3 * s1, c1 + 3 * s1, bg)
        out = out - bg + np.float32(c)
        s = sample(out)
        c, sd = robust(s)
    base = [pct(s, 0.5), pct(s, 99.5)] if mode == "range" else [c - K * sd, c + K * sd]
    if not base[1] > base[0]:
        base[1] = base[0] + 1
    span = base[1] - base[0]
    b, w = float(black), float(white)
    lo, hi = base[0] + min(b, w - 0.01) * span, base[0] + max(w, b + 0.01) * span
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo) / max(float(contrast or 1), 0.05)
    return dict(out=out, lo=mid - half, hi=mid + half, base=base, c=c, s=sd)


def to_u8(out: np.ndarray, lo: float, hi: float, invert: bool = False) -> np.ndarray:
    v = np.clip((out - lo) * (255.0 / max(hi - lo, 1e-12)), 0, 255)
    if invert:
        v = 255 - v
    return np.rint(v).astype(np.uint8)                # (rounded as a canvas's Uint8ClampedArray: half to even)


def render(f: np.ndarray, sigma: float = 0.0, flat_px: float = 0.0, **o) -> np.ndarray:
    """8-bit picture of f as the dashboard shows it (o: mode, flat, invert, black, white, contrast)."""
    o = {**DEFAULTS, **{k: v for k, v in o.items() if v is not None}}
    r = process(f, sigma, flat_px, **o)
    return to_u8(r["out"], r["lo"], r["hi"], bool(o["invert"]))
