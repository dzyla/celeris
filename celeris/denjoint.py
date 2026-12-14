# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""EXPERIMENTAL, imported by nothing: the density modification's prior used inside the half-map solve instead of after it.

Density modification (denmod.density_modify) takes a solved half map A, filters it (x = F A: the half maps' B-factor x
FSC^0.5 per shell), replaces each voxel by its posterior mean under a mixture prior fitted to x's own values with the
noise deconvolved (protein: K Gaussians on x / s, s the local signal scale; solvent: one Gaussian), and combines the
result with A per Fourier shell. Here the same prior enters the reconstruction itself. With the poses fixed, each half
map a is the minimiser of

    E(a) = 1/2 (a - a0)^T H (a - a0) - lam sum_v log p_v((F a)_v)

a0 the half map solved as always (num / (den + R0)), H the precision of that solve in the diagonal (Fourier sampling)
approximation the reconstruction itself uses: H = (den + R0) / sigma2 per Fourier voxel, so 1/2 (a - a0)^T H (a - a0)
is, up to a constant, the images' Gaussian log-likelihood plus the baseline regulariser 1/2 a^T R0 a. sigma2 per shell
is calibrated so that the solve's predicted noise variance sigma2 den / (den + R0)^2 matches the two half maps'
measured noise <|A1 - A2|^2> / 2. p_v is the fitted prior, unchanged, read as one mixture per voxel (FORM "mixture";
M_v the half's soft protein mask, s_v the local scale, y = F a):

    p_v(y) = M_v sum_k pi_k N(y; s_v mu_k, s_v^2 v_k) + (1 - M_v) N(y; mu_s, v_s).

The prior, the local scale s, the masks and F are fitted once (prior_parts: denmod's own steps 1-2, the same numbers)
and frozen. The mixture is handled by majorisation: with responsibilities r_vk at the current estimate, -log p_v is
bounded by the quadratic sum_k r_vk (y - m_k)^2 / (2 V_k) over all components k (protein and solvent), so each outer
step solves

    (H + lam F^T D F) a = H a0 + lam F^T D m,     D_v = sum_k r_vk / V_k,   D_v m_v = sum_k r_vk m_k / V_k.

joint_solve does this by conjugate gradients (every operator a Fourier multiplier or a real-space diagonal); it does
not converge (the solvent component's precision is ~1e6 x the data's), so the measured solver is joint_solve_hqs
(half-quadratic splitting with continuation; both of its steps closed-form). The data enter once, through a0 and H; no
modified map is fed back in as an observation.

Responsibilities: resp "map" - the first step from the noisy start (variance v_k + the voxel's noise, denmod's E-step),
later ones at the current estimate with v_k alone (majorise-minimise); "fixed" - the first step's responsibilities kept
(one quadratic prior: E is then quadratic, its minimiser affine in a0); "vb" - every step with
v_k + S_v, S_v = 1 / (1 / noise_v + lam D_v), a per-voxel posterior variance proxy (mean-field style).

lam = 1 would be the posterior if the voxels' prior terms were independent; the filtered map's voxels are correlated,
so lam is a setting (chosen on separate data, see the doc).
"""
from __future__ import annotations

import math
import time

import torch

from . import abinitio as ab
from .denmod import DensityModifySettings, _shell_index, fit_prior, local_scale, posterior_mean


def prior_parts(a1: torch.Tensor, a2: torch.Tensor, mask: torch.Tensor, apix: float,
                s: DensityModifySettings | None = None) -> dict:
    """denmod.density_modify's steps 1-2 for both halves, the same code and numbers: the filter F (rfft grid), each
    half's protein mask, noise sds, local scale, protein prior (on x / s) and solvent prior, and the posterior-mean map
    D_i (density_modify's modified map before the per-shell combination). Default settings: denmod.REFERENCE_SETTINGS
    (the self-fitted prior these steps implement; the job's library / auto prior is not reproduced here)."""
    from .masking import _grid, auto_mask, noise_sigma
    from .sharpen import SharpenSettings, postprocess
    from .denmod import REFERENCE_SETTINGS
    s = s or REFERENCE_SETTINGS
    dev = a1.device
    a1, a2, m = a1.float(), a2.float(), mask.float().clamp(0, 1)
    n = a1.shape[0]
    box_a = n * apix
    nsh = n // 2 + 1
    sh = _shell_index(n, dev)
    pp = postprocess(a1.cpu().numpy(), a2.cpu().numpy(), m.cpu().numpy(), apix,
                     SharpenSettings(b_factor=s.b_factor, fit_from_a=s.fit_from_a, local_res=False), dev=dev)
    b = float(pp["b_factor"])
    import numpy as np
    f12 = torch.as_tensor(np.nan_to_num(pp["fsc"]["corrected"], nan=0.0), device=dev, dtype=torch.float64)
    res_in = float(pp["resolution_a"])
    lp = s.protein_lowpass_a or max(6.0, 2 * res_in)
    nb_, vox_ = _grid(n, apix, lp)
    sd_ = noise_sigma(a1, a2, nb_, vox_, lp)
    half_masks = tuple(auto_mask(h, apix, lowpass_a=lp, k_sigma=5.0, extend_a=s.protein_extend_a,
                                 soft_a=s.protein_soft_a, halves=(a1, a2), noise_sd=sd_) * m for h in (a1, a2))
    b_filt = torch.exp(-b * (torch.arange(nsh, device=dev, dtype=torch.float64) / box_a) ** 2 / 4)
    fw = f12.clamp(0, 1).clone()
    z = torch.nonzero(fw[3:] <= 0.01)
    if len(z):
        fw[3 + int(z[0]):] = 0
    fw = fw ** float(s.filter_power)
    F = (b_filt * fw).float()[sh].reshape(n, n, nsh)
    A = [torch.fft.rfftn(a1), torch.fft.rfftn(a2)]
    noise = torch.fft.irfftn((A[0] - A[1]) * F, s=(n,) * 3) / math.sqrt(2)
    halves = []
    for i in (0, 1):
        x = torch.fft.irfftn(A[i] * F, s=(n,) * 3)
        hm = half_masks[i]
        inside, outside = hm >= 0.5, hm <= 0.02
        sp = float(noise[inside].std())
        ss = float(noise[outside].std()) if bool(outside.any()) else sp
        ls = local_scale(x, hm, sp, apix, s.local_scale_a, s.local_scale_floor) if s.local_scale_a > 0 \
            else torch.ones_like(x)
        prot = fit_prior(x / ls, inside.float(), sp / ls, s.components)
        solv = fit_prior(x, outside.float(), ss, 1) if bool(outside.any()) else None
        ep = posterior_mean(x / ls, prot, sp / ls) * ls
        es = posterior_mean(x, solv, ss) if solv is not None else ep
        d = hm * ep + (1 - hm) * es
        halves.append(dict(mask=hm, ls=ls, prot=prot, solv=solv, sp=sp, ss=ss, d=d, x=x))
    return dict(F=F, halves=halves, b_factor=b, fsc=f12, res=res_in, sh=sh, n=n)


def precision(vol: ab.Volume, lam_frac: float, noise_shell: torch.Tensor, n: int) -> torch.Tensor:
    """H's Fourier multiplier on the real map's rfft grid (n, n, n // 2 + 1), for the real-space quadratic
    1/2 (a - a0)^T H (a - a0): (den + R0) / sigma2_shell x n^3 (torch's unnormalised rfftn), with den / R0 read from the
    Volume's accumulators at the map's frequencies (padded index pad k) and sigma2_shell such that the solve's predicted
    noise sigma2 den / (den + R0)^2 averages to noise_shell (<|A1 - A2|^2> / 2 per shell, unnormalised rfftn)."""
    from .uncertalign import shell_lambda
    vol._finish()
    G, H, pad, dev = vol.G, vol.G // 2, vol.pad, vol.dev
    den = vol.den.view(G, G, H)
    lam = shell_lambda(vol, lam_frac)
    k = (torch.fft.fftfreq(n, device=dev) * n).round().long()
    kx = torch.arange(n // 2 + 1, device=dev)
    iz = (pad * k + G // 2).clamp(0, G - 1)
    ix = (pad * kx).clamp(max=H - 1)
    d = den[iz[:, None, None], iz[None, :, None], ix[None, None, :]]
    lm = lam[iz[:, None, None], iz[None, :, None], ix[None, None, :]]
    sh = _shell_index(n, dev).reshape(n, n, n // 2 + 1)
    nsh = n // 2 + 1
    u = d / (d + lm) ** 2
    cnt = torch.bincount(sh.reshape(-1), minlength=nsh).clamp_min(1).float()
    u_mean = torch.bincount(sh.reshape(-1), weights=u.reshape(-1).float(), minlength=nsh) / cnt
    sig2 = noise_shell.float() / u_mean.clamp_min(1e-30)
    return (d + lm) / sig2[sh].clamp_min(1e-30) * float(n) ** 3


def noise_per_shell(a1: torch.Tensor, a2: torch.Tensor) -> torch.Tensor:
    """<|A1 - A2|^2> / 2 per shell (unnormalised rfftn of the unmasked half maps)."""
    n = a1.shape[0]
    sh = _shell_index(n, a1.device)
    D = torch.fft.rfftn(a1.float() - a2.float())
    p = (D.real ** 2 + D.imag ** 2).reshape(-1) / 2
    nsh = n // 2 + 1
    cnt = torch.bincount(sh, minlength=nsh).clamp_min(1).float()
    return torch.bincount(sh, weights=p, minlength=nsh) / cnt


FORM = "mixture"     # how the protein and solvent priors are joined at a voxel of soft protein mask M:
                     # "mixture" - one mixture, the protein components with weights M pi_k, the solvent's with 1 - M
                     # (M read as the prior probability that the voxel is protein); "blend" - the energies blended,
                     # M E_protein + (1 - M) E_solvent. With "blend" the solvent term's precision (1 / v_s, ~1e6 x the
                     # data's) flattens every voxel with M < ~0.999, the protein mask's soft edge included: on the 2k
                     # set at the true poses the FSC with the truth in 20-8 A fell 0.952 -> 0.938 even at lam 0.001


def _components(part: dict):
    """The prior at every voxel as one mixture in the units of y = F a: log weights (V, C), means, variances."""
    pi, mu, v = (p.float() for p in part["prot"])
    ls, hm = part["ls"].reshape(-1, 1), part["mask"].reshape(-1, 1).clamp(0, 1)
    mus = [ls * mu]
    vs = [ls ** 2 * v]
    lw = [torch.log((hm * pi).clamp_min(1e-30))]
    if part["solv"] is not None:
        _, m_s, v_s = (p.float() for p in part["solv"])
        mus.append(m_s.expand_as(ls))
        vs.append(v_s.expand_as(ls))
        lw.append(torch.log((1 - hm).clamp_min(1e-30)))
    return torch.cat(lw, 1), torch.cat(mus, 1), torch.cat(vs, 1)


def _prior_quadratic(y: torch.Tensor, part: dict, tot_extra=None):
    """D, D m of the majoriser at y (filtered map values) and the precision per voxel; tot_extra (y units, per voxel
    or a number): added to every component's variance in the responsibilities (None: the variances alone)."""
    if FORM == "blend":
        return _prior_quadratic_blend(y, part, tot_extra)
    lw, mu, v = _components(part)
    yy = y.reshape(-1, 1)
    tot = v if tot_extra is None else v + (tot_extra.reshape(-1, 1) if torch.is_tensor(tot_extra) else tot_extra)
    r = torch.softmax(lw - 0.5 * torch.log(tot) - 0.5 * (yy - mu) ** 2 / tot, 1)
    D = (r / v).sum(1).reshape(y.shape)
    Dm = (r * mu / v).sum(1).reshape(y.shape)
    return D, Dm, D


def _prior_quadratic_blend(y: torch.Tensor, part: dict, tot_extra=None):
    pi, mu, v = (p.float() for p in part["prot"])
    ls, hm = part["ls"], part["mask"]
    z = (y / ls).reshape(-1, 1)
    if tot_extra is None:
        tot = v
    else:                               # (y units -> z units)
        tz = tot_extra / ls ** 2 if torch.is_tensor(tot_extra) else tot_extra / ls ** 2
        tot = v + tz.reshape(-1, 1)
    lp = torch.log(pi) - 0.5 * torch.log(tot) - 0.5 * (z - mu) ** 2 / tot
    r = torch.softmax(lp, 1)
    Dp = ((r / v).sum(1).reshape(y.shape)) / ls ** 2
    Dmp = ((r * mu / v).sum(1).reshape(y.shape)) / ls
    if part["solv"] is not None:
        _, mus, vs = (p.float() for p in part["solv"])
        Ds, Dms = 1.0 / vs, mus / vs
    else:
        Ds, Dms = Dp, Dmp
    D = hm * Dp + (1 - hm) * Ds
    return D, hm * Dmp + (1 - hm) * Dms, D


def _noise_y2(part: dict) -> torch.Tensor:
    """The start's noise variance of y per voxel: sp^2 in the protein, ss^2 in the solvent, blended by the mask."""
    hm = part["mask"].clamp(0, 1)
    return hm * part["sp"] ** 2 + (1 - hm) * part["ss"] ** 2


def joint_solve(a0: torch.Tensor, h: torch.Tensor, F: torch.Tensor, part: dict, lam: float, n_outer: int = 6,
                n_cg: int = 25, resp: str = "map", tol: float = 1e-4) -> tuple[torch.Tensor, dict]:
    """The half map minimising E (module docstring). a0 (n^3) the baseline half map, h its precision multiplier
    (precision()), F the prior's filter (rfft grid), part = prior_parts(...)["halves"][i]. Returns (a, info: CG
    iterations per outer step, E's terms, seconds)."""
    t0 = time.perf_counter()
    n = a0.shape[0]

    def four(a, mult):
        return torch.fft.irfftn(torch.fft.rfftn(a) * mult, s=(n,) * 3)

    a = a0.clone()
    if lam <= 0:
        return a, dict(cg=[], seconds=0.0)
    rhs0 = four(a0, h)
    noise_z2 = _noise_y2(part)                            # the noisy start's variance of y (denmod's E-step)
    info = dict(cg=[], resid=[])
    dz_prev = None
    for it in range(n_outer):
        y = four(a, F)
        if resp == "vb":
            extra = noise_z2 if dz_prev is None else 1.0 / (1.0 / noise_z2 + lam * dz_prev)
        else:
            extra = noise_z2 if it == 0 else None
        D, Dm, dz_prev = _prior_quadratic(y, part, extra)
        rhs = rhs0 + lam * four(Dm, F)

        def A(x):
            return four(x, h) + lam * four(D * four(x, F), F)
        r = rhs - A(a)
        p = r.clone()
        rr = float((r * r).sum())
        rr0 = rr
        k = 0
        for k in range(1, n_cg + 1):
            Ap = A(p)
            alpha = rr / max(float((p * Ap).sum()), 1e-30)
            a = a + alpha * p
            r = r - alpha * Ap
            rr_new = float((r * r).sum())
            if rr_new <= tol ** 2 * rr0:
                break
            p = r + (rr_new / rr) * p
            rr = rr_new
        info["cg"].append(k)
        info["resid"].append(round(math.sqrt(rr_new / max(rr0, 1e-30)), 6))
    info["seconds"] = round(time.perf_counter() - t0, 3)
    return a, info


def joint_solve_hqs(a0: torch.Tensor, h: torch.Tensor, F: torch.Tensor, part: dict, lam: float,
                    betas=None, y_iters: int = 3, resp: str = "map") -> tuple[torch.Tensor, dict]:
    """The same minimiser of E by half-quadratic splitting (the CG of joint_solve does not converge when the solvent
    term's precision 1 / v_s is ~1e6 x the data's: the system's condition number): with y ~ F a,

        min_{a, y} 1/2 (a - a0)^T H (a - a0) - lam sum_v log p_v(y_v) + beta / 2 |y - F a|^2,

    alternating the y-step (per voxel: the majoriser's quadratic, y = (lam D m + beta u) / (lam D + beta), u = F a,
    y_iters times with the responsibilities at the current y) and the a-step (a Fourier multiplier: A = (h A0 +
    beta F Y) / (h + beta F^2)), beta raised geometrically (continuation) so that y = F a in the end (beta -> inf: E's
    minimiser). betas: multiples of the median of h where F > 0.05 (default 10^-2 .. 10^6, 17 steps). The first y-step
    takes its responsibilities with the start's noise (denmod's E-step); resp "map": later ones at y alone."""
    t0 = time.perf_counter()
    n = a0.shape[0]
    if lam <= 0:
        return a0.clone(), dict(steps=0, seconds=0.0)
    A0 = torch.fft.rfftn(a0)
    hA0 = h * A0
    sel = F > 0.05
    h_ref = float(h[sel].median()) if bool(sel.any()) else float(h.median())
    betas = [10 ** (-2 + 0.5 * j) for j in range(17)] if betas is None else betas
    noise_z2 = _noise_y2(part)
    a = a0.clone()
    y = torch.fft.irfftn(A0 * F, s=(n,) * 3)
    first = True
    fixed = None
    dz = None
    for bm in betas:
        beta = bm * h_ref
        u = torch.fft.irfftn(torch.fft.rfftn(a) * F, s=(n,) * 3)
        for _ in range(y_iters):
            if resp == "fixed":         # the responsibilities of denmod's E-step (noisy start), kept: one quadratic
                if fixed is None:
                    fixed = _prior_quadratic(y, part, noise_z2)[:2]
                D, Dm = fixed
            elif resp == "vb":          # tot = v + a per-voxel posterior variance proxy of z
                extra = noise_z2 if dz is None else 1.0 / (1.0 / noise_z2 + lam * dz)
                D, Dm, dz = _prior_quadratic(y, part, extra)
            else:                       # "map": majorise-minimise at the current y
                extra = noise_z2 if first else None
                D, Dm, _ = _prior_quadratic(y, part, extra)
            first = False
            y = (lam * Dm + beta * u) / (lam * D + beta)
        A = (hA0 + beta * F * torch.fft.rfftn(y)) / (h + beta * F * F)
        a = torch.fft.irfftn(A, s=(n,) * 3)
    gap = float(torch.sqrt(((y - torch.fft.irfftn(torch.fft.rfftn(a) * F, s=(n,) * 3)) ** 2).mean()) /
                torch.sqrt((y ** 2).mean()).clamp_min(1e-30))
    return a, dict(steps=len(betas), split_gap=round(gap, 6), seconds=round(time.perf_counter() - t0, 3))


def energy(a: torch.Tensor, a0: torch.Tensor, h: torch.Tensor, F: torch.Tensor, part: dict, lam: float) -> dict:
    """E's two terms at a (the prior's exact negative log density, not the majoriser)."""
    n = a.shape[0]
    d = torch.fft.rfftn(a - a0)
    # 1/2 (a - a0)^T H (a - a0) in real space = 1/2 * (1 / n^3) sum over the full grid h |d|^2 (rfft half grid: the
    # kx > 0 columns stand for their mates)
    w = torch.full_like(h, 2.0)
    w[..., 0] = 1.0
    if n % 2 == 0:
        w[..., -1] = 1.0
    data = 0.5 * float((w * h * (d.real ** 2 + d.imag ** 2)).sum()) / n ** 3
    y = torch.fft.irfftn(torch.fft.rfftn(a) * F, s=(n,) * 3)
    if FORM == "blend":
        pi, mu, v = (p.float() for p in part["prot"])
        z = (y / part["ls"]).reshape(-1, 1)
        lp = torch.logsumexp(torch.log(pi) - 0.5 * torch.log(2 * math.pi * v) - 0.5 * (z - mu) ** 2 / v, 1)
        e_p = (-lp.reshape(y.shape) + torch.log(part["ls"]))
        if part["solv"] is not None:
            _, mus, vs = (p.float() for p in part["solv"])
            e_s = 0.5 * (y - mus) ** 2 / vs + 0.5 * torch.log(2 * math.pi * vs)
        else:
            e_s = e_p
        prior = float((part["mask"] * e_p + (1 - part["mask"]) * e_s).sum())
    else:
        lw, mu, v = _components(part)
        yy = y.reshape(-1, 1)
        prior = float(-torch.logsumexp(lw - 0.5 * torch.log(2 * math.pi * v) - 0.5 * (yy - mu) ** 2 / v, 1).sum())
    return dict(data=data, prior=prior, total=data + lam * prior)
