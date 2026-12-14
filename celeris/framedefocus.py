# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-frame defocus for Polish (`defocus_frames`): the specimen moves along the beam during the exposure (beam-induced
doming of the ice over a hole: Brilot et al. 2012, Naydenova et al. 2020), so a particle's defocus changes from frame to
frame. Polish's motion models (tracks, field, joint fit) keep one defocus per particle for all its frames; this module
fits the change over the movie and corrects each frame's CTF to the particle's own defocus before the frames are summed.

The data: per particle b, frame n and defocus offset z on a grid (Å), the Polish log-likelihood of the frame moved back
along its displacement d_bn (field + track, as polished),

    L_bn(z) = alpha sum_k wl_nk Re(X_bnk e^{2 pi i k.d_bn} conj(Pr_bk)) C_b(z)_k - alpha^2 / 2 sum_k wl_nk a_nk |Pr_bk|^2 C_b(z)_k^2

with Pr the projection of the particle's own half map (odd optics included) and C_b(z) its CTF at defocus + z: exact in
z (no linearisation), tabulated once per micrograph as two matrix products over the band ("curves", `build_curves`) and
read by cubic interpolation in the optimiser, as framewarp's correlation surfaces are read for shifts.

The model: dz_bn = s(x_b, y_b, t_n) + e_b(t_n). s is a surface over the micrograph (degree 0: the whole micrograph
moves along z; 1: a plane, the local tilt; 2: a curved dome) whose coefficients are natural splines over the movie
(T knots, as the warp field's time axis); e_b is the particle's own change (a drift and a curvature over the movie,
Gaussian prior). Both are time-centred: sum_n w_n dz_bn = 0 for every particle with w_n each frame's share of the
signal, so the mean defocus stays the particle's own (CtfRefine's, the joint fit's) and only its change over the movie is
fitted. Gold standard: each half set of a micrograph gets its own surface from its own particles against their own half
maps. A finer model is kept only when the data left out of its fit gain: particles left out of the surface's fit
(`folds`), frames left out of the particle terms' (even / odd frames).

The correction: frame n of particle b is multiplied by r_bn = (C_b C_bn + beta) / (sum_m rho_m C_bm^2 + beta) before
the weighted sum (C_b the CTF at the particle's defocus, C_bn at the frame's, rho_m(k) = a_m^2 / s2_m over its sum: the
frames' shares of the information). Without beta this is the least-noise combination of the frames whose signal is
C_b P times the plain weighted sum's amplitude (each frame weighted by its own CTF, the sum divided by the frames' mean
C^2), so the sum carries one CTF, the particle's; r = 1 where every frame's defocus is the particle's, and a particle
whose frames all keep its defocus is polished as without this step (bit for bit: those rows are not touched).
"""
from __future__ import annotations

import math

import numpy as np
import torch

from . import gpu
from .tomo_warp import spline_weights

BETA = 0.05             # the correction's regulariser (CTF^2 units, CTF in -1..1), where every frame's CTF is near a
                        # zero at once


# ------------------------------------------------------------------------------------------------ the curves
def defocus_step(res_a: float, wavelength_a: float, range_a: float) -> float:
    """The grid step (Å) of the curves: 1/16 of the CTF's period in defocus at the band's edge (2 / (lambda k^2)),
    within 2 - 25 Å and at least range / 60."""
    period = 2.0 / (wavelength_a * (1.0 / res_a) ** 2)
    return float(np.clip(period / 16, max(2.0, range_a / 60), 25.0))


def curve_bytes(n_particles: int, n_frames: int, bi: int, box_a: float, res_a: float, range_a: float,
                wavelength_a: float, chunk: int = 4) -> int:
    """GPU bytes build_curves needs for a micrograph of n_particles: the four curve arrays (N, n, G) float32 and one
    chunk's work - its CTFs on the band's rectangle (chunk, G, Ky, Kx) a few times over (C, C^2, transposes), the frame
    products (chunk, n, Kb) and the frames' cut."""
    K = min(bi // 2 - 1, int(math.ceil(box_a / res_a)))
    Ky, Kx = 2 * K + 1, K + 1
    G = 2 * max(1, int(math.ceil(range_a / defocus_step(res_a, wavelength_a, range_a)))) + 1
    curves = 4 * 4 * n_particles * n_frames * G
    work = 4 * chunk * G * Ky * Kx * 4 + 6 * 8 * chunk * n_frames * Ky * Kx
    return int(curves + work)


class DefocusCurves:
    """One micrograph's particles: cross, power (N, n, G) on the defocus grid g (G,) Å (odd, 0 in the middle), the same
    for the band below the low resolution (cross_lo, power_lo: the first steps of a fit), positions xy (N, 2) px in a
    frame of `shape` (ny, nx), half (N,)."""

    def __init__(self, cross, power, g, xy, shape: tuple, half, cross_lo=None, power_lo=None):
        self.cross, self.power, self.g = cross, power, g
        self.cross_lo = cross if cross_lo is None else cross_lo
        self.power_lo = power if power_lo is None else power_lo
        self.xy = np.asarray(xy, np.float64).reshape(-1, 2)
        self.shape = tuple(shape)
        self.half = np.asarray(half)
        self.N, self.n, self.G = cross.shape
        self.step = float(g[1] - g[0]) if len(g) > 1 else 1.0
        self.range_a = float(g[-1])

    def alpha(self, sel=None) -> float:
        """The amplitude maximising alpha C(0) - alpha^2 P(0) / 2 of the particles sel (clamped to 0.2 .. 3)."""
        s = torch.as_tensor(np.arange(self.N) if sel is None else sel, device=self.cross.device)
        c0 = self.cross[s, :, self.G // 2].sum()
        p0 = self.power[s, :, self.G // 2].sum()
        return float(torch.clamp(c0 / p0.clamp_min(1e-30), 0.2, 3.0))

    def frame_weights(self, sel=None) -> np.ndarray:
        """w_n (n,): each frame's share of the signal power at zero offset (the time-centring's weights)."""
        s = torch.as_tensor(np.arange(self.N) if sel is None else sel, device=self.cross.device)
        w = self.power[s, :, self.G // 2].sum(0).cpu().double().numpy()
        return w / w.sum() if w.sum() > 0 else np.full(self.n, 1.0 / self.n)

    def ll(self, dz: torch.Tensor, alpha: float, sel=None, low: bool = False) -> torch.Tensor:
        """L_bn(dz_bn) (m, n) of the particles sel (index tensor; None: all) at offsets dz (m, n) Å."""
        C, Pw = (self.cross_lo, self.power_lo) if low else (self.cross, self.power)
        if sel is not None:
            C, Pw = C[sel], Pw[sel]
        x = (dz - float(self.g[0])) / self.step
        return alpha * _cubic(C, x) - 0.5 * alpha * alpha * _cubic(Pw, x)


def _cubic(Y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Catmull-Rom interpolation of Y (m, n, G) at fractional indices x (m, n), clamped to the grid; differentiable."""
    G = Y.shape[-1]
    x = x.to(Y.dtype).clamp(0, G - 1)
    i = torch.floor(x).clamp(0, G - 2)
    f = x - i
    i = i.long()
    idx = torch.stack([i - 1, i, i + 1, i + 2], -1).clamp(0, G - 1)
    p0, p1, p2, p3 = Y.gather(-1, idx).unbind(-1)
    return p1 + 0.5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))


def build_curves(batches, d: np.ndarray, ctf_rows, ctf_fn, wl_full: torch.Tensor, a_full: torch.Tensor,
                 band: torch.Tensor, bi: int, box_a: float, res_a: float, xy, shape: tuple, half, range_a: float,
                 wavelength_a: float, lo_res_a: float = 0.0, chunk: int = 4, dev=None) -> DefocusCurves:
    """The curves of one micrograph. batches: (j, X (B, n, bi, bh) frame spectra, Pr (B, bi, bh) the projection of the
    particle's half map without its CTF); d (N, n, 2) Å each particle's displacement (field + track), in the order of
    the batches' particles; ctf_rows(j) -> (B, 6) CTF rows; ctf_fn(rows (m, 6), ky, kx 1/Å) -> (m, Ky, Kx) the CTF
    the reference uses; wl_full / a_full (n, bi, bh) Polish's likelihood weights and frame amplitudes, band (bi, bh)."""
    from .framewarp import rectangle, surface_grid
    dev = dev or band.device
    rows, cols, ky, kx = rectangle(bi, box_a, res_a, dev)
    inb = band[rows][:, cols].reshape(-1)
    flat = torch.nonzero(inb).squeeze(1)
    KY = ky[:, None].expand(len(ky), len(kx)).reshape(-1)[flat]
    KX = kx[None, :].expand(len(ky), len(kx)).reshape(-1)[flat]
    n = wl_full.shape[0]
    Wl = wl_full[:, rows][:, :, cols].reshape(n, -1)[:, flat]                      # (n, Kb)
    Wp = (wl_full * a_full)[:, rows][:, :, cols].reshape(n, -1)[:, flat]
    lo = ((KY ** 2 + KX ** 2) <= (1.0 / lo_res_a) ** 2).float() if lo_res_a else None
    g = surface_grid(range_a, defocus_step(res_a, wavelength_a, range_a), dev)       # (G,)
    dd = torch.as_tensor(np.asarray(d, np.float32), device=dev)
    out = {k: [] for k in ("c", "p", "cl", "pl")}
    at = 0
    for j, X, Pr in batches:
        B = len(j)
        r6 = ctf_rows(j).to(dev)
        for i in range(0, B, chunk):                # (a few particles at a time: (m, n, Kb) products, (m, G, Kb) CTFs)
            k = slice(i, min(B, i + chunk))
            m = r6[k].shape[0]
            Xb = X[k][:, :, rows][:, :, :, cols].reshape(m, n, -1)[:, :, flat]
            dj = dd[at + i:at + i + m]
            Xb = Xb * torch.exp((2j * math.pi) * (dj[..., 0, None] * KX + dj[..., 1, None] * KY))
            Pb = Pr[k][:, rows][:, :, cols].reshape(m, -1)[:, flat]
            H = (Xb * Pb.conj()[:, None]).real * Wl[None]                           # (m, n, Kb)
            Q = (Pb.abs() ** 2)[:, None] * Wp[None]
            del Xb
            rr = r6[k][:, None].repeat(1, len(g), 1)
            rr[..., 0] += g
            rr[..., 1] += g
            C = ctf_fn(rr.reshape(-1, r6.shape[1]), ky, kx).reshape(m, len(g), -1)[:, :, flat]     # (m, G, Kb)
            Ct, C2t = C.transpose(1, 2), (C * C).transpose(1, 2)
            out["c"].append(torch.bmm(H, Ct))                                       # (kept on the device:
            out["p"].append(torch.bmm(Q, C2t))                                      # curve_bytes counts them)
            if lo is not None:
                out["cl"].append(torch.bmm(H * lo, Ct))
                out["pl"].append(torch.bmm(Q * lo, C2t))
            del C, Ct, C2t, H, Q
        at += B
        X = Pr = None
    cat = {k: (torch.cat(v) if v else None) for k, v in out.items()}
    return DefocusCurves(cat["c"], cat["p"], g, xy, shape, half, cat["cl"], cat["pl"])


# ------------------------------------------------------------------------------------------------ the model
N_TERMS = {0: 1, 1: 3, 2: 6}


def surface_terms(xy: np.ndarray, shape: tuple, degree: int) -> np.ndarray:
    """(m, N_TERMS[degree]) monomials of the positions xy (m, 2) px, centred on the micrograph and scaled by its half
    width (u, v in -1 .. 1 along its longer side): 1; u, v; u^2, uv, v^2."""
    ny, nx = shape
    L = max(nx, ny) / 2.0
    u = (np.asarray(xy, np.float64)[:, 0] - nx / 2.0) / L
    v = (np.asarray(xy, np.float64)[:, 1] - ny / 2.0) / L
    t = [np.ones_like(u)]
    if degree >= 1:
        t += [u, v]
    if degree >= 2:
        t += [u * u, u * v, v * v]
    return np.stack(t, 1)


def time_basis(n: int, T: int, w: np.ndarray | None = None) -> np.ndarray:
    """(n, T): natural-spline weights of T knots over the movie minus their w-weighted mean over the frames (w (n,)
    sums to 1; None: plain mean), so every value they make has weighted mean 0 over the frames."""
    Wt = spline_weights(np.arange(n) / max(n - 1, 1), T)
    w = np.full(n, 1.0 / n) if w is None else np.asarray(w, np.float64)
    return Wt - (w @ Wt)[None]


def particle_basis(n: int, w: np.ndarray | None = None) -> np.ndarray:
    """(n, 2): the particle term's drift t and curvature 4 (t - 1/2)^2 over the movie (t 0 .. 1), time-centred: its
    coefficients are the change from the first to the last frame and the bow at mid-movie (Å)."""
    t = np.arange(n) / max(n - 1, 1)
    B = np.stack([t, 4 * (t - 0.5) ** 2], 1)
    w = np.full(n, 1.0 / n) if w is None else np.asarray(w, np.float64)
    return B - (w @ B)[None]


def surface_values(theta: np.ndarray, degree: int, T: int, xy: np.ndarray, shape: tuple, n: int,
                   w: np.ndarray | None) -> np.ndarray:
    """dz (m, n) Å of the surface (degree, T, theta (N_TERMS[degree], T)) at pixels xy (m, 2)."""
    return surface_terms(xy, shape, degree) @ np.asarray(theta, np.float64) @ time_basis(n, T, w).T


def fit_surface(cv: DefocusCurves, sel: np.ndarray, degree: int, T: int, w: np.ndarray, alpha: float,
                sigma_a: float = 200.0, start: np.ndarray | None = None, base: np.ndarray | None = None,
                iters: int = 40) -> np.ndarray:
    """theta (N_TERMS[degree], T) Å maximising sum_bn L_bn(base_bn + s(x_b, t_n)) of the particles sel minus
    |theta|^2 / (2 sigma_a^2); low-resolution curves first, then the full ones (L-BFGS)."""
    dev = cv.cross.device
    s = torch.as_tensor(sel, device=dev)
    Mt = torch.as_tensor(surface_terms(cv.xy[sel], cv.shape, degree), dtype=torch.float32, device=dev)
    Wt = torch.as_tensor(time_basis(cv.n, T, w), dtype=torch.float32, device=dev)
    b0 = torch.zeros((len(sel), cv.n), device=dev) if base is None else torch.as_tensor(base, dtype=torch.float32,
                                                                                         device=dev)
    th0 = np.zeros((N_TERMS[degree], T), np.float32) if start is None else np.asarray(start, np.float32)
    th = torch.tensor(th0, device=dev, requires_grad=True)
    for low in ((True, False) if cv.cross_lo is not cv.cross else (False,)):
        opt = torch.optim.LBFGS([th], lr=1.0, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-9,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            dz = b0 + Mt @ th @ Wt.T
            f = -cv.ll(dz, alpha, s, low=low).sum() + (th ** 2).sum() / (2 * sigma_a ** 2)
            f.backward()
            return f
        opt.step(closure)
    return th.detach().cpu().numpy().astype(np.float64)


def fit_particles(cv: DefocusCurves, sel: np.ndarray, base: np.ndarray, w: np.ndarray, alpha: float,
                  sigma_a: float = 30.0, frames=None, iters: int = 40) -> np.ndarray:
    """Each particle's own term c (m, 2) Å on `particle_basis` about base (m, n), prior N(0, sigma_a^2), maximising its
    frames' likelihood (frames: only these frames' data, to score the terms on the others)."""
    dev = cv.cross.device
    s = torch.as_tensor(sel, device=dev)
    Bp = torch.as_tensor(particle_basis(cv.n, w), dtype=torch.float32, device=dev)
    b0 = torch.as_tensor(base, dtype=torch.float32, device=dev)
    mask = torch.ones(cv.n, device=dev)
    if frames is not None:
        mask = torch.zeros(cv.n, device=dev)
        mask[torch.as_tensor(frames, device=dev)] = 1.0
    c = torch.zeros((len(sel), 2), device=dev, requires_grad=True)
    for low in ((True, False) if cv.cross_lo is not cv.cross else (False,)):
        opt = torch.optim.LBFGS([c], lr=1.0, max_iter=iters, tolerance_grad=1e-7, tolerance_change=1e-9,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            dz = b0 + c @ Bp.T
            f = -(cv.ll(dz, alpha, s, low=low) * mask).sum() + (c ** 2).sum() / (2 * sigma_a ** 2)
            f.backward()
            return f
        opt.step(closure)
    return c.detach().cpu().numpy().astype(np.float64)


def _gain(cv: DefocusCurves, sel: np.ndarray, dz: np.ndarray, base: np.ndarray, alpha: float, frames=None) -> float:
    """Log-likelihood of the particles sel at offsets dz (m, n) minus at base (nats; frames: only these)."""
    dev = cv.cross.device
    s = torch.as_tensor(sel, device=dev)
    with torch.no_grad():
        a = cv.ll(torch.as_tensor(dz, dtype=torch.float32, device=dev), alpha, s)
        b = cv.ll(torch.as_tensor(base, dtype=torch.float32, device=dev), alpha, s)
        diff = gpu.exact(a - b)
        if frames is not None:
            diff = diff[:, torch.as_tensor(frames, device=diff.device)]
        return float(diff.sum())


def _ladder(degree: int, knots: int) -> tuple:
    """Surfaces tried in order: every degree at T = 2 knots (a change linear in time), then more knots at the degree
    kept."""
    return [(dg, 2) for dg in range(0, degree + 1)], list(range(3, knots + 1))


def select_dome(cv: DefocusCurves, sel: np.ndarray, mode: str = "plane", degree: int = 2, knots: int = 3,
                sigma_a: float = 200.0, sigma_particle_a: float = 30.0, folds: int = 3, min_gain: float = 2.0,
                seed: int = 0, min_particles: int = 10, iters: int = 40) -> dict:
    """The per-frame defocus of particles sel (one half set of a micrograph). Surfaces tried coarse to fine (`_ladder`),
    each scored on particles left out of its fit (`folds` folds); a finer one kept when the left-out particles gain more
    than min_gain nats per parameter it adds (N_TERMS[degree] x (T - 1): the time-centring takes one knot) over the one
    kept so far, then fitted again on all of them. mode "particle": each particle's own term on top, kept when frames
    left out of its fit gain more than 2 min_gain (even frames fit, odd frames score, and the other way). min_gain 2:
    frames without a change gained at most 4 nats on a 3-parameter surface (6 synthetic micrographs, 150 particles
    per half set), a dome of 120 Å thousands.
    Returns dict(degree, T (0: no surface), theta, gains {"dDtT": nats}, heldout_gain, alpha, w (frame weights),
    particle (bool), particle_gain, c (m, 2) or None, dz (m, n) Å)."""
    sel = np.asarray(sel, np.int64)
    w = cv.frame_weights(sel) if len(sel) else np.full(cv.n, 1.0 / cv.n)
    out = dict(degree=-1, T=0, theta=None, gains={}, heldout_gain=0.0, alpha=1.0, w=w, particle=False,
               particle_gain=None, c=None, dz=np.zeros((len(sel), cv.n)), m=len(sel))
    if len(sel) < max(min_particles, 2 * folds) or cv.n < 3:
        return out
    alpha = cv.alpha(sel)
    out["alpha"] = alpha
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(sel))
    parts = [order[k::folds] for k in range(folds)]                       # (positions within sel)
    zero = np.zeros((len(sel), cv.n))
    steps, more_t = _ladder(degree, knots)

    def score(dg, T):
        total = 0.0
        for k in range(folds):
            te = parts[k]
            tr = np.concatenate([parts[i] for i in range(folds) if i != k])
            th = fit_surface(cv, sel[tr], dg, T, w, alpha, sigma_a, iters=iters)
            dz = surface_values(th, dg, T, cv.xy[sel[te]], cv.shape, cv.n, w)
            total += _gain(cv, sel[te], dz, zero[te], alpha)
        return total

    npar = lambda dg, T: N_TERMS[dg] * (T - 1)                              # noqa: E731
    best, best_gain, best_p = None, 0.0, 0
    for dg, T in steps:                         # every degree: a micrograph may tilt without moving at its centre
        g = score(dg, T)
        out["gains"][f"d{dg}t{T}"] = round(g, 2)
        if g > best_gain + min_gain * max(1, npar(dg, T) - best_p):
            best, best_gain, best_p = (dg, T), g, npar(dg, T)
    if best is not None:
        for T in more_t:
            g = score(best[0], T)
            out["gains"][f"d{best[0]}t{T}"] = round(g, 2)
            if g > best_gain + min_gain * max(1, npar(best[0], T) - best_p):
                best, best_gain, best_p = (best[0], T), g, npar(best[0], T)
            else:
                break
    dz = np.zeros((len(sel), cv.n))
    if best is not None:
        dg, T = best
        th = fit_surface(cv, sel, dg, T, w, alpha, sigma_a, iters=iters)
        dz = surface_values(th, dg, T, cv.xy[sel], cv.shape, cv.n, w)
        out.update(degree=dg, T=T, theta=th, heldout_gain=round(best_gain, 2))
    if mode == "particle" and sigma_particle_a > 0:
        Bp = particle_basis(cv.n, w)
        ev, od = np.arange(0, cv.n, 2), np.arange(1, cv.n, 2)
        g = 0.0
        for fit_f, test_f in ((ev, od), (od, ev)):
            c = fit_particles(cv, sel, dz, w, alpha, sigma_particle_a, frames=fit_f, iters=iters)
            g += _gain(cv, sel, dz + c @ Bp.T, dz, alpha, frames=test_f)
        out["particle_gain"] = round(g, 2)
        if g > 2 * len(sel) * min_gain:          # (two parameters per particle: drift and curvature)
            c = fit_particles(cv, sel, dz, w, alpha, sigma_particle_a, iters=iters)
            dz = dz + c @ Bp.T
            out.update(particle=True, c=c)
    out["dz"] = dz
    return out


def fit_domes(cv: DefocusCurves, per_half: bool = True, seed: int = 0, **kw) -> tuple:
    """({half: select_dome(...)} over the half sets (or {-1: all}), dz (N, n) Å of every particle)."""
    halves = {int(h): np.flatnonzero(cv.half == h) for h in np.unique(cv.half)} if per_half else {-1: np.arange(cv.N)}
    res, dz = {}, np.zeros((cv.N, cv.n))
    for h, k in halves.items():
        r = select_dome(cv, k, seed=seed + max(h, 0), **kw)
        res[h] = r
        dz[k] = r["dz"]
    return res, dz


# ------------------------------------------------------------------------------------------------ the correction
def correction(Cz: torch.Tensor, Cn: torch.Tensor, rho: torch.Tensor, beta: float = BETA) -> torch.Tensor:
    """r (B, n, ...) = (Cz Cn + beta) / (sum_n rho_n Cn^2 + beta): the frames' multipliers taking their CTFs Cn (B, n,
    ...) to the particle's Cz (B, ...), rho (n, ...) the frames' shares of the information (summing to 1 over n);
    1 where every Cn is Cz (up to rounding of sum rho)."""
    D = (rho[None] * Cn * Cn).sum(1, keepdim=True)
    return (Cz[:, None] * Cn + beta) / (D + beta)


# ------------------------------------------------------------------------------------------------ records
def micrograph_numbers(res: dict, dz: np.ndarray, xy: np.ndarray, shape: tuple, n: int) -> dict:
    """A micrograph's dome per half set: the surface kept, its change over the movie at the micrograph's centre (last
    frame minus first, Å; + = more underfocus at the end), the spread of that change over the particles, the left-out
    gains."""
    out = {}
    for h, r in res.items():
        key = "all" if h == -1 else f"h{h}"
        e = dict(model=(f"d{r['degree']}t{r['T']}" if r["theta"] is not None else "none"), gains=r["gains"],
                 heldout_gain=r["heldout_gain"], alpha=round(float(r["alpha"]), 3), particles=int(r["m"]),
                 particle_term=bool(r["particle"]), particle_gain=r["particle_gain"])
        if r["theta"] is not None:
            centre = np.array([[shape[1] / 2.0, shape[0] / 2.0]])
            s = surface_values(r["theta"], r["degree"], r["T"], centre, shape, n, r["w"])[0]
            e["centre_change_a"] = round(float(s[-1] - s[0]), 1)
            e["centre_series_a"] = [round(float(x), 1) for x in s]
            e["theta"] = np.round(r["theta"], 2).tolist()
        ch = r["dz"][:, -1] - r["dz"][:, 0] if len(r["dz"]) else np.zeros(0)
        if len(ch):
            e["particle_change_a"] = dict(median=round(float(np.median(ch)), 1),
                                          p05=round(float(np.percentile(ch, 5)), 1),
                                          p95=round(float(np.percentile(ch, 95)), 1))
        out[key] = e
    return out


def summary(rows: list) -> dict:
    """The job's dome numbers from its micrographs' records (micrograph_numbers)."""
    models, gains, cen, part, pk = {}, [], [], [], 0
    for r in rows:
        for e in r.values():
            models[e["model"]] = models.get(e["model"], 0) + 1
            gains.append(float(e["heldout_gain"]))
            if "centre_change_a" in e:
                cen.append(float(e["centre_change_a"]))
            if "particle_change_a" in e:
                part.append(float(e["particle_change_a"]["median"]))
            pk += int(e["particle_term"])
    cen, part = np.asarray(cen), np.asarray(part)
    q = lambda a, p: round(float(np.percentile(a, p)), 1) if len(a) else None       # noqa: E731
    return dict(models=dict(sorted(models.items())), heldout_gain_total=round(float(np.sum(gains)), 1),
                heldout_gain_median=round(float(np.median(gains)), 2) if gains else None,
                half_micrographs=len(gains), with_surface=int(len(cen)), particle_terms=pk,
                centre_change_a=dict(median=q(cen, 50), abs_median=q(np.abs(cen), 50), p05=q(cen, 5), p95=q(cen, 95))
                if len(cen) else None,
                particle_change_a_median=q(part, 50))


def figure(path, rows: list, title_: str):
    from .plotstyle import themed
    themed(_draw)(path, rows, title_)


def _draw(path, rows, title_):
    """Left: the change at the micrograph's centre over the movie, per half set with a surface. Middle: the change from
    the first to the last frame at the centre. Right: the models kept."""
    from .plotstyle import T, grid_y, note, plt, title, top
    fig, ax = plt.subplots(1, 3, figsize=(15.6, 4.6))
    fig.subplots_adjust(left=0.06, right=0.98, top=top(fig, 0.82), bottom=0.14, wspace=0.3)
    ch = []
    for r in rows:
        for e in r.values():
            if "centre_series_a" in e:
                y = np.asarray(e["centre_series_a"])
                ax[0].plot(np.arange(1, len(y) + 1), y, lw=0.8, alpha=0.5, color=T.series[0])
                ch.append(e["centre_change_a"])
    ax[0].axhline(0, color=T.ink3, lw=1, ls="--")
    ax[0].set(title="Defocus change at the micrograph centre", xlabel="frame", ylabel="Å (+ = more underfocus)")
    if ch:
        ax[1].hist(ch, bins=min(40, max(5, len(ch) // 2)), color=T.series[1])
        note(ax[1], f"median {np.median(ch):.0f} Å", "upper right")
    ax[1].set(title="Last frame minus first, centre", xlabel="Å", ylabel="half sets of micrographs")
    m = {}
    for r in rows:
        for e in r.values():
            m[e["model"]] = m.get(e["model"], 0) + 1
    ks = sorted(m)
    ax[2].bar(ks, [m[k] for k in ks], color=T.series[2])
    ax[2].set(title="Surface kept (degree d, knots t)", ylabel="half sets of micrographs")
    for a in ax:
        grid_y(a)
    title(fig, "Per-frame defocus", title_)
    fig.savefig(path)
    plt.close(fig)
