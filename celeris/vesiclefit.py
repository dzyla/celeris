# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Whole vesicles in a micrograph from the oriented bilayer response (membranes2d.bilayer_response): a circle
accumulator (every pixel with a bilayer response votes, along its normal, for the centres of the circles it could lie
on), candidates checked around the whole rim, refined, and kept as closed contours.

Why: a vesicle's rim is a faint, protein-decorated ring in a crowded micrograph. Stick voting (membranes2d) integrates
the evidence along a membrane only a few hundred A; the ring as a whole carries many times that, and the circle
accumulator adds it up from every piece at once, whichever pieces the local tracer broke. A candidate is a centre and a
radius; its evidence is read back along the contour (`rim_evidence`: the strongest answer of the bilayer filter within
`RIM_BAND_A` of it whose normal agrees with the contour's, every `RIM_STEP_A`), and a candidate stays when enough of
the rim answers above `RIM_Z` (coverage) with a high enough mean. The contour is then the whole closed curve (the
vesicle is closed): gaps are bridged, the parts outside the micrograph's valid area and inside the veto left out.
Ellipses (a vesicle squeezed in the ice) are fitted from the circle by a local search over five parameters
(`refine`).

The null is the same procedure on a phase-randomised copy of the image (membranes2d.phase_randomised).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import gpu

RADII_A = (140.0, 3000.0)      # vesicle radius range (A), the bilayer's middle
RADIUS_STEP = 1.045            # radii in a geometric series
VOTE_Z = 1.5                   # a pixel votes when its bilayer response (z units) exceeds this ...
VOTE_ZMAX = 4.0                # ... with weight min(z, VOTE_ZMAX) - VOTE_Z
NORMAL_TOL_DEG = 28.0          # (rim evidence) a response counts when its normal is this close to the contour's normal
RIM_BAND_A = 14.0              # ... within this distance of the contour
RIM_STEP_A = 14.0              # samples along the contour
RIM_Z = 2.0                    # a rim sample answers above this z
PART_MIN = 0.25               # the votes of a circle are divided by the share of it inside the frame, down to this
MAX_PER_RADIUS = 12            # accumulator maxima kept per radius
CENTRE_OUT = 0.5               # centres up to this x radius outside the micrograph (a vesicle cut by the border)


def _gauss1d(sigma: float, dev) -> torch.Tensor:
    r = max(1, int(math.ceil(3 * sigma)))
    x = torch.arange(-r, r + 1, device=dev, dtype=torch.float32)
    k = torch.exp(-0.5 * (x / sigma) ** 2)
    return k / k.sum()


def _blur(a: torch.Tensor, sigma: float) -> torch.Tensor:
    k = _gauss1d(sigma, a.device)
    r = (len(k) - 1) // 2
    x = a[None, None]
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (r, r, 0, 0)), k.view(1, 1, 1, -1))
    x = torch.nn.functional.conv2d(torch.nn.functional.pad(x, (0, 0, r, r)), k.view(1, 1, -1, 1))
    return x[0, 0]


def radii_px(wa: float, radii_a=RADII_A) -> np.ndarray:
    r = [radii_a[0] / wa]
    while r[-1] * RADIUS_STEP <= radii_a[1] / wa:
        r.append(max(r[-1] * RADIUS_STEP, r[-1] + 1.0))
    return np.asarray(r)


def vote(z: torch.Tensor, ang: torch.Tensor, rs: np.ndarray, valid: torch.Tensor | None = None,
         per_radius: int = MAX_PER_RADIUS, floor: float = 0.0):
    """Circle accumulator of the bilayer response z (h, w; z units) with its normal angles ang (radians): per radius
    in rs (pixels) the local maxima of the blurred votes, as a (4, n) array (x, y, r in pixels, score = votes per pixel
    of circumference). Pixels outside `valid` do not vote."""
    H, W = z.shape
    dev = z.device
    w = (z.clamp(max=VOTE_ZMAX) - VOTE_Z).clamp_min(0)
    if valid is not None:
        w = w * valid
    m = w > 0
    ys, xs = torch.nonzero(m, as_tuple=True)
    ww = w[m]
    c, s = torch.cos(ang[m]), torch.sin(ang[m])
    P = int(math.ceil(CENTRE_OUT * float(rs.max())))
    HH, WW = H + 2 * P, W + 2 * P
    out = []
    xf, yf = xs.float() + P, ys.float() + P
    for r in rs:
        acc = torch.zeros(HH * WW, device=dev, dtype=gpu.wide(dev))       # (MPS has no float64: float32 there)
        for sg in (1.0, -1.0):
            ix = torch.round(xf + sg * float(r) * c).long()
            iy = torch.round(yf + sg * float(r) * s).long()
            ok = (ix >= 0) & (ix < WW) & (iy >= 0) & (iy < HH)
            acc.index_add_(0, iy[ok] * WW + ix[ok], ww[ok].to(acc.dtype))
        a = _blur(acc.view(HH, WW).float(), max(1.5, 0.025 * float(r))) / (2 * math.pi * float(r))
        a = torch.round(a * 1e5) / 1e5          # (repeatable maxima: atomic additions differ in the last bits)
        k = 2 * max(2, int(0.06 * float(r))) + 1
        mx = torch.nn.functional.max_pool2d(a[None, None], k, 1, k // 2)[0, 0]
        pk = (a == mx) & (a > floor)
        py, px = torch.nonzero(pk, as_tuple=True)
        sc = a[py, px]
        if len(sc) > per_radius:
            top = torch.topk(sc, per_radius).indices
            py, px, sc = py[top], px[top], sc[top]
        # a circle with its centre near or outside the frame has only part of its rim in the image: the votes are per
        # whole circumference, so a big vesicle cut by the frame is scored by the share of the circle that is inside
        th = torch.arange(32, device=dev).float() * (2 * math.pi / 32)
        cxs, cys = px.float() - P, py.float() - P
        inside = ((cxs[:, None] + float(r) * torch.cos(th)[None]).ge(0) & (cxs[:, None] + float(r) * torch.cos(th)[None]).lt(W)
                  & (cys[:, None] + float(r) * torch.sin(th)[None]).ge(0) & (cys[:, None] + float(r) * torch.sin(th)[None]).lt(H)).float().mean(1)
        sc = sc / inside.clamp_min(PART_MIN)
        for yy, xx, v in zip(py.tolist(), px.tolist(), sc.tolist()):
            out.append((xx - P, yy - P, float(r), v))
    if not out:
        return np.zeros((4, 0))
    return np.asarray(out, np.float64).T


def _sample_np(img: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    return ndimage.map_coordinates(img, [y, x], order=1, mode="nearest")


def _bilinear(S: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """(h, w, k) stack sampled at (x, y) pixels (clipped to the border): (k, n)."""
    H, W, k = S.shape
    x = np.clip(x, 0, W - 1.001)
    y = np.clip(y, 0, H - 1.001)
    x0, y0 = x.astype(np.int64), y.astype(np.int64)
    fx, fy = (x - x0).astype(np.float32)[:, None], (y - y0).astype(np.float32)[:, None]
    return ((S[y0, x0] * (1 - fx) + S[y0, x0 + 1] * fx) * (1 - fy)
            + (S[y0 + 1, x0] * (1 - fx) + S[y0 + 1, x0 + 1] * fx) * fy).T


class Field:
    """The arrays rim evidence reads: z (bilayer response, z units), cos / sin of 2 x the normal angle, validity."""

    def __init__(self, Bz: np.ndarray, An: np.ndarray, valid: np.ndarray | None):
        self.z = Bz.astype(np.float32)
        self.c2, self.s2 = np.cos(2 * An).astype(np.float32), np.sin(2 * An).astype(np.float32)
        self.valid = None if valid is None else valid.astype(np.float32)
        v = np.ones_like(self.z) if valid is None else self.valid
        self.stack = np.ascontiguousarray(np.stack([self.z, self.c2, self.s2, v], -1))


def rim_evidence(F: Field, cx: float, cy: float, a: float, b: float, phi: float, wa: float):
    """Evidence round an ellipse (centre cx, cy and semi-axes a, b in pixels, axis a at angle phi; a circle: a = b): per
    sample (every RIM_STEP_A of arc), the best bilayer response z within RIM_BAND_A of the contour whose normal is within
    NORMAL_TOL_DEG of the contour's normal. Returns (z (nan where the sample has no valid pixel), contour points
    (n, 2) in pixels, outward normal angles (n,), seen (n,) bool, offset of the best answer along the normal in pixels)."""
    n = max(16, int(2 * math.pi * 0.5 * (a + b) * wa / RIM_STEP_A))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    cph, sph = math.cos(phi), math.sin(phi)
    ex, ey = a * np.cos(t), b * np.sin(t)
    px, py = cx + ex * cph - ey * sph, cy + ex * sph + ey * cph
    nu, nv = np.cos(t) / a, np.sin(t) / b
    nx, ny = nu * cph - nv * sph, nu * sph + nv * cph
    nn = np.hypot(nx, ny)
    nx, ny = nx / nn, ny / nn
    ang = np.arctan2(ny, nx)
    H, W = F.z.shape
    band = max(1, int(round(RIM_BAND_A / wa)))
    best = np.full(n, -np.inf)
    at = np.zeros(n)
    thr = math.cos(2 * math.radians(NORMAL_TOL_DEG))
    c2a, s2a = np.cos(2 * ang), np.sin(2 * ang)
    for d in range(-band, band + 1):
        qx, qy = px + d * nx, py + d * ny
        inside = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
        v, c2, s2, vd = _bilinear(F.stack, qx, qy)
        ok = inside & (c2 * c2a + s2 * s2a >= thr) & (vd > 0.5) & (v > best)
        best = np.where(ok, v, best)
        at = np.where(ok, d, at)
    seen = np.isfinite(best)
    seen &= _bilinear(F.stack, px, py)[3] > 0.5       # a sample in the invalid area is not seen at all
    seen &= (px >= 0) & (px <= W - 1) & (py >= 0) & (py <= H - 1)
    return np.where(seen, best, np.nan), np.c_[px, py], ang, seen, at


def rim_points(c: dict, wa: float, step_a: float):
    """The contour of a candidate at step_a spacing, moved onto the bilayer's ridge: where the rim answers (z above
    RIM_Z) each sample is shifted along its normal to the best answer (smoothed along the contour: a median of 3 then a
    Gaussian of ~2 samples; a vesicle is not a perfect ellipse), across gaps the shifts are interpolated. Returns
    (points (n, 2) pixels, outward normal angles (n,) radians)."""
    zr, pts, ang, seen = c["zr"], c["pts"], c["ang"], c["ok"]
    off = c.get("off")
    if off is None:
        off = np.zeros(len(zr))
    ans = seen & (np.nan_to_num(zr, nan=-9) > RIM_Z)
    m = len(zr)
    if ans.sum() >= 8:
        idx = np.arange(m)
        o = np.interp(idx, idx[ans], off[ans], period=m)
        o = np.median(np.stack([np.roll(o, 1), o, np.roll(o, -1)]), 0)
        k = np.exp(-0.5 * (np.arange(-4, 5) / 2.0) ** 2)
        k /= k.sum()
        o = sum(k[j] * np.roll(o, j - 4) for j in range(9))
        pts = pts + o[:, None] * np.c_[np.cos(ang), np.sin(ang)]
    n = max(36, int(len(zr) * RIM_STEP_A / step_a))
    t = np.linspace(0, m, n, endpoint=False)
    xx = np.interp(t, np.arange(m + 1), np.r_[pts[:, 0], pts[0, 0]])
    yy = np.interp(t, np.arange(m + 1), np.r_[pts[:, 1], pts[0, 1]])
    ux, uy = np.cos(ang), np.sin(ang)
    nx_ = np.interp(t, np.arange(m + 1), np.r_[ux, ux[0]])
    ny_ = np.interp(t, np.arange(m + 1), np.r_[uy, uy[0]])
    return np.c_[xx, yy], np.arctan2(ny_, nx_)


CONTRAST_OFFSETS_A = (40.0, 55.0, 70.0)


def ring_contrast(F: Field, c: dict, wa: float) -> float:
    """How much the bilayer answers on the contour more than on parallel contours 40-70 A inside and outside it (z
    units, the mean of the two sides): a bilayer is a sharp ring, the texture of protein in a lumen or in a clump
    answers about as much beside the contour as on it."""
    P, ang = rim_points(c, wa, wa)
    u = np.c_[np.cos(ang), np.sin(ang)]

    H, W = F.z.shape
    reach = max(CONTRAST_OFFSETS_A) / wa
    keep = (P[:, 0] >= reach) & (P[:, 0] <= W - 1 - reach) & (P[:, 1] >= reach) & (P[:, 1] <= H - 1 - reach)
    if keep.sum() < 8:                                # the rim is not in the frame: no contrast to judge
        return 0.0
    P, u = P[keep], u[keep]

    def level(dr):
        Q = P + (dr / wa) * u
        return float(_bilinear(F.stack, Q[:, 0], Q[:, 1])[0].mean())
    inner = np.mean([level(-d) for d in CONTRAST_OFFSETS_A])
    outer = np.mean([level(d) for d in CONTRAST_OFFSETS_A])
    return level(0.0) - 0.5 * (inner + outer)


def score_rim(zr: np.ndarray, seen: np.ndarray) -> tuple:
    """(coverage, mean z of the answering samples, share of the contour seen): coverage = answering samples / seen."""
    if not seen.any():
        return 0.0, 0.0, 0.0
    ans = np.nan_to_num(zr, nan=-9) > RIM_Z
    return float(ans.sum() / seen.sum()), float(np.mean(zr[ans])) if ans.any() else 0.0, float(seen.mean())


def _objective(zr: np.ndarray, seen: np.ndarray) -> float:
    if seen.sum() < 8:
        return -1e9
    v = np.clip(np.nan_to_num(zr, nan=0.0), 0, VOTE_ZMAX)
    return float(v[seen].mean() * math.sqrt(seen.mean()))


def fit_ellipse(P: np.ndarray):
    """Direct least-squares ellipse (Halir and Flusser's stable form of Fitzgibbon's fit) through points (n, 2):
    (cx, cy, a, b, phi) with a >= b, or None when the points do not fit an ellipse."""
    x, y = P[:, 0] - P[:, 0].mean(), P[:, 1] - P[:, 1].mean()
    sc = max(float(np.abs(x).max()), float(np.abs(y).max()), 1e-9)
    x, y = x / sc, y / sc
    D1 = np.c_[x * x, x * y, y * y]
    D2 = np.c_[x, y, np.ones_like(x)]
    S1, S2, S3 = D1.T @ D1, D1.T @ D2, D2.T @ D2
    try:
        T = -np.linalg.solve(S3, S2.T)
        M = S1 + S2 @ T
        M = np.array([M[2] / 2, -M[1], M[0] / 2])
        w, v = np.linalg.eig(M)
        cond = 4 * v[0] * v[2] - v[1] ** 2
        k = np.where(cond > 0)[0]
        if not len(k):
            return None
        a1 = np.real(v[:, k[0]])
        a2 = T @ a1
    except np.linalg.LinAlgError:
        return None
    A, B, C, D, E, Fc = a1[0], a1[1], a1[2], a2[0], a2[1], a2[2]
    den = B * B - 4 * A * C
    if abs(den) < 1e-12:
        return None
    x0, y0 = (2 * C * D - B * E) / den, (2 * A * E - B * D) / den
    num = 2 * (A * E * E + C * D * D - B * D * E + den * Fc)
    f1, f2 = math.sqrt(max((A - C) ** 2 + B * B, 0)), A + C
    d1, d2 = den * (f1 - f2), den * (-f1 - f2)
    if num / d1 <= 0 or num / d2 <= 0:
        return None
    a_, b_ = math.sqrt(num / d1), math.sqrt(num / d2)
    phi = 0.5 * math.atan2(-B, C - A) if abs(B) > 1e-12 or A != C else 0.0
    if a_ < b_:
        a_, b_, phi = b_, a_, phi + math.pi / 2
    return x0 * sc + P[:, 0].mean(), y0 * sc + P[:, 1].mean(), a_ * sc, b_ * sc, phi


ELLIPSE_RATIO = 0.93          # an ellipse replaces the circle only when its axes differ by more than this ratio ...
ELLIPSE_GAIN = 1.04           # ... and it scores this much better (the rim objective)
RAY_BAND_A = 45.0             # ellipse seeding: the strongest aligned answer along each ray within this of the circle


def ray_points(F: Field, cx, cy, a, b, phi, wa, band_a: float = RAY_BAND_A) -> np.ndarray:
    """Per sample round the contour, the position of the strongest aligned bilayer answer (z above RIM_Z) within
    RAY_BAND_A of it along the normal: (m, 2) pixels (samples with none left out)."""
    n = max(16, int(2 * math.pi * 0.5 * (a + b) * wa / RIM_STEP_A))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    cph, sph = math.cos(phi), math.sin(phi)
    ex, ey = a * np.cos(t), b * np.sin(t)
    px, py = cx + ex * cph - ey * sph, cy + ex * sph + ey * cph
    nu, nv = np.cos(t) / a, np.sin(t) / b
    nx, ny = nu * cph - nv * sph, nu * sph + nv * cph
    nn = np.hypot(nx, ny)
    nx, ny = nx / nn, ny / nn
    ang = np.arctan2(ny, nx)
    H, W = F.z.shape
    thr = math.cos(2 * math.radians(NORMAL_TOL_DEG))
    c2a, s2a = np.cos(2 * ang), np.sin(2 * ang)
    band = max(1, int(round(band_a / wa)))
    best = np.full(n, RIM_Z)
    bx, by = np.full(n, np.nan), np.full(n, np.nan)
    for d in range(-band, band + 1):
        qx, qy = px + d * nx, py + d * ny
        inside = (qx >= 0) & (qx <= W - 1) & (qy >= 0) & (qy <= H - 1)
        v, c2, s2, vd = _bilinear(F.stack, qx, qy)
        ok = inside & (c2 * c2a + s2 * s2a >= thr) & (vd > 0.5) & (v > best)
        best = np.where(ok, v, best)
        bx, by = np.where(ok, qx, bx), np.where(ok, qy, by)
    m = np.isfinite(bx)
    return np.c_[bx[m], by[m]]


def _fit_contour(Pt: np.ndarray, circle: bool):
    if circle:
        A_ = np.c_[2 * Pt[:, 0], 2 * Pt[:, 1], np.ones(len(Pt))]
        sol = np.linalg.lstsq(A_, (Pt ** 2).sum(1), rcond=None)[0]
        rr = math.sqrt(max(sol[2] + sol[0] ** 2 + sol[1] ** 2, 0.0))
        return (sol[0], sol[1], rr, rr, 0.0) if rr > 4 else None
    return fit_ellipse(Pt)


def _ellipse_radial(Pt: np.ndarray, e) -> np.ndarray:
    """Approximate distance (pixels) of points from the ellipse e = (cx, cy, a, b, phi): the scaled radius's deficit."""
    cph, sph = math.cos(e[4]), math.sin(e[4])
    dx, dy = Pt[:, 0] - e[0], Pt[:, 1] - e[1]
    u, v = dx * cph + dy * sph, -dx * sph + dy * cph
    q = np.sqrt((u / e[2]) ** 2 + (v / e[3]) ** 2)
    return (q - 1.0) * 0.5 * (e[2] + e[3])


def refine(F: Field, cx, cy, r, wa, ellipse: bool = True):
    """Local search (coordinate steps, shrinking) on the mean clipped rim response: a circle (cx, cy, r) first, then
    an ellipse (a, b, phi) from it. Returns (cx, cy, a, b, phi, objective)."""
    P = dict(cx=cx, cy=cy, a=r, b=r, phi=0.0)

    def f(P):
        zr, _, _, seen, _ = rim_evidence(F, P["cx"], P["cy"], P["a"], P["b"], P["phi"], wa)
        return _objective(zr, seen)
    cur = f(P)
    steps = dict(cx=3.0, cy=3.0, a=3.0, b=3.0, phi=0.15)
    circle_phase = True
    for it in range(40):
        improved = False
        for k in (("cx", "cy", "a") if circle_phase else ("cx", "cy", "a", "b", "phi")):
            for sg in (1, -1):
                Q = dict(P)
                Q[k] = P[k] + sg * steps[k]
                if circle_phase and k == "a":
                    Q["b"] = Q["a"]
                if Q["a"] < 4 or Q["b"] < 4:
                    continue
                v = f(Q)
                if v > cur + 1e-6:
                    P, cur, improved = Q, v, True
                    break
        if not improved:
            if circle_phase and ellipse and steps["cx"] <= 1.0:
                circle_phase = False
                circle = (dict(P), cur)
                for _ in range(3):             # seed the ellipse from the strongest answers round the circle
                    Pt = ray_points(F, P["cx"], P["cy"], P["a"], P["b"], P["phi"], wa)
                    e = fit_ellipse(Pt) if len(Pt) >= 12 else None
                    if e is None or not (0.45 < e[3] / e[2] <= 1.0) or e[2] > 2.5 * P["a"]:
                        break
                    Q = dict(cx=e[0], cy=e[1], a=e[2], b=e[3], phi=e[4])
                    v = f(Q)
                    if v > cur + 1e-6:
                        P, cur = Q, v
                    else:
                        break
                steps = dict(cx=1.5, cy=1.5, a=2.0, b=2.0, phi=0.1)
                cur = f(P)
                continue
            steps = {k: s * 0.5 for k, s in steps.items()}
            if steps["cx"] < 0.3:
                break
    if P["b"] > P["a"]:
        P["a"], P["b"], P["phi"] = P["b"], P["a"], P["phi"] + math.pi / 2
    if ellipse and not circle_phase and not (P["b"] < ELLIPSE_RATIO * P["a"] and cur > ELLIPSE_GAIN * circle[1]):
        P, cur = circle                  # (a vesicle is a circle unless an ellipse explains clearly more of its rim)
    for _ in range(2):      # polish (the search above moves in whole steps): a fit through the strongest answers near the contour
        Pt = ray_points(F, P["cx"], P["cy"], P["a"], P["b"], P["phi"], wa, band_a=2.0 * RIM_BAND_A / 3)
        if len(Pt) < 12:
            break
        e = None
        for trim in range(3):                     # (trimmed: a protein's edge on the rim is not the rim)
            e = _fit_contour(Pt, P["a"] == P["b"] or not ellipse)
            if e is None:
                break
            res = np.abs(_ellipse_radial(Pt, e))
            keep = res <= max(3.0 * float(np.median(res)), 4.0 / wa)
            if keep.all() or keep.sum() < 12:
                break
            Pt = Pt[keep]
        if e is None or not (0.45 < e[3] / e[2] <= 1.0):
            break
        Q = dict(cx=e[0], cy=e[1], a=e[2], b=e[3], phi=e[4])
        v = f(Q)
        if v >= cur - 0.03 and abs(Q["a"] - P["a"]) < 8 and abs(Q["cx"] - P["cx"]) < 8 and abs(Q["cy"] - P["cy"]) < 8:
            P, cur = Q, max(v, cur)
    return P["cx"], P["cy"], P["a"], P["b"], P["phi"], cur


def nms(cand: np.ndarray, wa: float) -> np.ndarray:
    """Indices of candidates (x, y, r, score rows) kept strongest first: one with a stronger one whose centre lies
    within 0.2 r and radius within the larger of 25 A or 12 % is dropped (concentric vesicles stay)."""
    order = np.argsort(-cand[3], kind="stable")
    keep = []
    for i in order:
        x, y, r = cand[0, i], cand[1, i], cand[2, i]
        if not any(math.hypot(cand[0, j] - x, cand[1, j] - y) < 0.2 * r and abs(cand[2, j] - r) < max(25.0 / wa, 0.12 * r)
                   for j in keep):
            keep.append(i)
    return np.asarray(keep, int)


def find_vesicles(Bz: torch.Tensor, An: torch.Tensor, wa: float, valid: np.ndarray | None, vote_floor: float = 0.0,
                  max_candidates: int = 60, ellipse: bool = True):
    """Candidate vesicles of one micrograph (Bz: bilayer response in z units, An: normal angles in radians, both on
    the work grid): a list of dicts (cx, cy, a, b, phi in pixels; coverage, mean_z, seen, objective, vote; zr, pts,
    ang, ok: the rim samples). Accumulator maxima below vote_floor are not examined."""
    rs = radii_px(wa)
    vt = torch.as_tensor(valid, device=Bz.device, dtype=torch.float32) if valid is not None else None
    cand = vote(Bz, An, rs, vt, floor=vote_floor)
    if cand.shape[1] == 0:
        return []
    cand = cand[:, nms(cand, wa)]
    top = np.argsort(-cand[3], kind="stable")[:max_candidates]
    F = Field(Bz.cpu().numpy(), An.cpu().numpy(), valid)
    out = []
    for i in top:
        cx, cy, r, v = cand[:, i]
        cx, cy, a, b, phi, obj = refine(F, cx, cy, r, wa, ellipse)
        zr, pts, ang, seen, off = rim_evidence(F, cx, cy, a, b, phi, wa)
        cov, mz, sn = score_rim(zr, seen)
        c_ = dict(cx=cx, cy=cy, a=a, b=b, phi=phi, zr=zr, pts=pts, ang=ang, ok=seen, off=off)
        out.append(dict(contrast=ring_contrast(F, c_, wa), cx=cx, cy=cy, a=a, b=b, phi=phi, coverage=cov, mean_z=mz, seen=sn, objective=obj, vote=float(v),
                        zr=zr, pts=pts, ang=ang, ok=seen, off=off))
    return out


def contour_points(c: dict, wa: float, step_a: float = 7.0) -> np.ndarray:
    """(n, 2) points of a candidate's ellipse in pixels, about step_a apart."""
    n = max(24, int(math.pi * (c["a"] + c["b"]) * wa / step_a))
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    cph, sph = math.cos(c["phi"]), math.sin(c["phi"])
    ex, ey = c["a"] * np.cos(t), c["b"] * np.sin(t)
    return np.c_[c["cx"] + ex * cph - ey * sph, c["cy"] + ex * sph + ey * cph]


def evidence(c: dict) -> float:
    """The candidate's total rim evidence: clipped z summed over the samples it sees."""
    z = np.clip(np.nan_to_num(c["zr"], nan=0.0), 0, VOTE_ZMAX)
    return float(z[c["ok"]].sum()) * min(1.0, max(c.get("contrast", 1.5), 0.0) / 1.5)


NEST_SHARE = 0.45              # a candidate with this share of its contour inside a stronger vesicle ...
NEST_CONTRAST = 2.2            # ... or its rim stands out less than this from the contours beside it (ring_contrast)
NEST_COVERAGE = 0.9            # ... is the lumen's texture unless it answers all round (coverage at least this)


def inside(c: dict, P: np.ndarray, shrink_px: float = 0.0) -> np.ndarray:
    """Which points P (n, 2, pixels) lie inside candidate c's ellipse (shrunk by shrink_px)."""
    cph, sph = math.cos(c["phi"]), math.sin(c["phi"])
    dx, dy = P[:, 0] - c["cx"], P[:, 1] - c["cy"]
    u, v = dx * cph + dy * sph, -dx * sph + dy * cph
    return (u / max(c["a"] - shrink_px, 1.0)) ** 2 + (v / max(c["b"] - shrink_px, 1.0)) ** 2 < 1.0


def dedupe(cands: list, wa: float, near_a: float = 40.0, share: float = 0.3) -> list:
    """Strongest total evidence first; a candidate is dropped when more than `share` of its answering rim samples lie
    within near_a of a contour already kept (one vesicle found as several circles, or a ring inside / round it), or
    when NEST_SHARE of its contour lies inside a stronger vesicle and it does not answer all round (NEST_COVERAGE):
    the texture of a lumen full of protein makes rings too."""
    from scipy.spatial import cKDTree
    out, trees = [], []
    for c in sorted(cands, key=lambda c: -evidence(c)):
        ans = c["ok"] & (np.nan_to_num(c["zr"], nan=-9) > RIM_Z)
        if trees and ans.any():
            P = c["pts"][ans]
            near = np.zeros(len(P), bool)
            for t in trees:
                near |= t.query(P, distance_upper_bound=near_a / wa)[0] < np.inf
            if near.mean() > share:
                continue
            if (c["coverage"] < NEST_COVERAGE or c.get("contrast", 9.0) < NEST_CONTRAST) and any(
                    inside(d, contour_points(c, wa), 0.5 * 20.0 / wa).mean() > NEST_SHARE for d in out):
                continue
        out.append(c)
        trees.append(cKDTree(contour_points(c, wa)))
    return out
