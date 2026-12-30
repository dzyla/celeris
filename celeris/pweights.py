# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-particle weights for 3D reconstruction (Refine3D / Reconstruct `particle_weights`): a relative B-factor per
particle, fitted against a gold-standard reference of its own half set and shrunk toward the population, applied as an
envelope exp(-B q / 4) on the particle's CTF (q = |k|^2 in 1/A^2).

Model. A particle's spectrum at its pose is x = a e(B) c P + n: P the map's projection, c the CTF, e(B) = exp(-B q / 4)
the particle's own fall-off relative to the map's, a a contrast scale, n Gaussian noise with variance sigma2 per shell.
With the envelope in the CTF every route of the code treats a particle with the right weight: the reconstruction inserts
a e c x with weight a^2 e^2 c^2 (Wiener / maximum-likelihood insertion: a particle whose signal fades early at high
frequency adds little there and nothing of its noise), and the pose search scores the same model (likelihood terms
a e c P against x). FREALIGN (Grigorieff 2007) weights particles by a B-factor derived from their score; here the
B-factor is fitted per particle as a parameter of the likelihood.

Fit, for a refinement's particles at their poses:
    - each half set is split into two random quarters by image (an image's symmetry copies stay together); each
      quarter is back-projected alone (reconstruct.backproject, on the box of the band only) and a particle is scored
      against the map of the OTHER quarter of its OWN half: never a map that holds the particle (its own noise would
      correlate with itself: at 2 A that self term is larger than the signal), never the other half's (the two half
      maps stay independent - the FSC is gold standard, as in sieve.py);
    - the reference is masked and Wiener-filtered by the two quarters' FSC (FSC_q per shell: the best linear estimate of
      the signal from one quarter map; with it E[Re x* c P] / E[|c P|^2] = a e at every shell, so the fit is unbiased
      by the reference's noise);
    - per particle and shell s: X_s = sum w Re(x* c P) / sigma2_s, W_s = sum w |c P|^2 / sigma2_s (w the half-plane
      weight); the log-likelihood gain of (a, B), profiled over a >= 0, is L(B) = max(0, sum e_s X_s)^2 / sum e_s^2 W_s;
    - the noise spectrum, the prior and the centre below are fitted for each half set alone, so a half's B values
      depend on its own images only (and the mask);
    - L on a grid of B (BGRID) for every particle; the population's distribution of B on that grid by empirical Bayes
      (the nonparametric maximum-likelihood prior of Kiefer & Wolfowitz 1956, EM over the grid's probabilities: a
      Gaussian prior collapsed on a simulated set with 30 % poor particles - their curves are flat above ~150 A^2, and
      the narrow Gaussian the good 70 % ask for pulled them back to the mean) and each particle's B = its posterior
      mean minus the median particle's. Particles whose curves carry no information keep the population's mean; with
      no real spread between particles the prior concentrates on one value and every weight stays ~1. Up-weighting is
      capped (W_CAP at the working box's Nyquist, above the highest frequency any insertion reaches - the final
      reconstruction goes to b / 2 - 1 - so at every frequency); the log reports the smallest and largest weights.
This is not a junk filter: a particle of pure noise has a flat likelihood in B and keeps the population's value
(weight ~1); the weights only move particles whose signal is measured.
The scale a is profiled, not applied: the contrast scale per particle is particle_scale's (Refine3D) or the poses
job's (Reconstruct).

    w = fit(clf, idx, A, t, half, sym="O", ctf_rows=rows, res_a=2.0, diameter_a=120)
    rows[:, 4] += w["b"]            # B per row, relative to the population (A^2)
"""
from __future__ import annotations

import math
import os
import time

import numpy as np
import torch

from . import gpu

BGRID = (-200.0, 600.0, 5.0)    # B (A^2) searched per particle: from, to, step
PRIOR_SAMPLE = 50000           # particles the population's prior is fitted on (all particles get their posterior)
LOW_A = 30.0                    # shells finer than this enter the fit (the coarser ones are ice and contrast, not
                                # the particle's fall-off)
EM_ITERS = 1000
MIN_QUARTER = 20                # particles a quarter needs for its map
W_CAP = 4.0                     # no particle's weight above this times the typical particle's at any frequency: B is
                                # capped at the working box's Nyquist, where a negative B weighs most (the grid's lower
                                # B values give 1e7 at 1.7 A; the insertions reach b / 2 - 1 in the last reconstruction,
                                # past the fit's band; down-weighting is not capped)
PEAK_B3 = 64.0                  # bytes per voxel of the band box (bs^3, bs <= the working box) at pad 1 while the quarter
                                # maps are made (_pad_for's 2 x 96 + 64 at pad 2, / 8; the real maps, mask, shell
                                # index and FFT temporaries ~28 more): what jobs.session_3d plans the working box with
                                # when a job fits weights (it runs before the reconstruction, not beside it)
CHUNK_ROWS = 16384              # rows whose per-shell sums stay on the GPU between copies to the host


def _shells(bs: int, box_a: float, k_hi: float, dev):
    from .engine import freqs
    fy, fx = freqs(bs, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= k_hi)
    sh = torch.round(kr[band]).long()
    return fy, fx, kr, band, sh


def _quarter_bits(n_img: int, img: torch.Tensor, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(int(seed) + 7)
    return (torch.randperm(n_img, generator=g) % 2)[img.cpu().long()]


def _mask_at(mask, b: int, bs: int, diameter_a: float, box_a: float, dev) -> torch.Tensor:
    from . import abinitio as ab
    if mask is None:
        apix_s = box_a / bs
        r = 0.5 * diameter_a / apix_s if diameter_a else 0.4 * bs
        return ab.sphere_mask(bs, min(r, 0.5 * bs - 4), 3.0, dev)
    m = torch.as_tensor(mask).to(dev).float()
    if m.shape[0] != bs:
        m = ab._to_box(m, bs, dev) * (bs / m.shape[0]) ** 3
    return m.clamp(0, 1)


def _pad_for(bs: int, dev, log) -> int:
    """pad 2 (symmetry by one resampling) when two quarter accumulators and a projection volume fit, else 1."""
    from .engine import gpu_free
    need = (2 * 96 + 64) * bs ** 3
    if gpu.is_gpu(dev):
        if need < 0.7 * gpu_free(dev):
            return 2
        log(f"[weights] {need / 2 ** 30:.1f} GB for the quarter maps at pad 2 is not free: pad 1")
        return 1
    return 2 if bs <= 160 else 1


def fit(clf, idx, A, t, half, sym: str = "C1", ctf_rows=None, res_a: float | None = None, mask=None,
        diameter_a: float = 0.0, weight=None, seed: int = 0, batch: int = 256, log=print) -> dict | None:
    """Relative B-factors (n,) of the rows idx at poses A (n, 3, 3), shifts t (n, 2) (A), half sets half (n,) 0 / 1.
    ctf_rows: (n, 6) CTF rows without the weights (default clf.ctf_p[idx]); res_a: the map's resolution (the band
    reaches refine_particles' alignment band of it, else Nyquist); mask: a solvent mask on the box clf.bmax (default
    the particle sphere); weight: per-row reconstruction weight (0: left out of the quarter maps, still fitted).
    Everything is fitted per half set - its quarter maps, its noise spectrum, its prior and its centre - so a half's
    B values depend on that half's images only (and on the mask).
    Returns dict(b, sd, b_ml, scale (n,) numpy; mu, tau, band and the distribution) or None: a quarter too small, or
    the GPU out of memory (logged; the caller goes on without weights for this fit, nothing else is changed)."""
    from .abinitio import _is_oom
    oom = None
    try:
        out = _fit(clf, idx, A, t, half, sym, ctf_rows, res_a, mask, diameter_a, weight, seed, batch, log)
    except Exception as e:                      # noqa: BLE001 - only out of memory is caught
        if not _is_oom(e):
            raise
        oom = type(e).__name__
    if oom is not None:                         # (out of the except block: the failed fit's tensors freed first)
        gpu.release_after_oom()
        log(f"[weights] out of GPU memory ({oom}): no weights from this fit")
        return None
    if out is not None and os.environ.get("CELERIS_PWEIGHTS_CONTROL", "").strip().lower() == "shuffle":
        # evaluation control: the same distribution of weights given to random particles (a gain that survives this
        # is not the per-particle information)
        g = np.random.default_rng(seed + 101)
        out["b"] = out["b"][g.permutation(len(out["b"]))]
        out["control"] = "shuffle"
        log("[weights] CELERIS_PWEIGHTS_CONTROL=shuffle: the weights given to random particles (a control)")
    return out


def _fit(clf, idx, A, t, half, sym, ctf_rows, res_a, mask, diameter_a, weight, seed, batch, log):
    from . import abinitio as ab
    from .engine import TWO_PI, ctf_2d, has_bfactor
    from .maputil import kgrid3
    from .reconstruct import backproject
    t0 = time.perf_counter()
    dev, b, box_a = clf.dev, clf.bmax, clf.box_a
    idx = torch.as_tensor(idx).long().cpu()
    n = len(idx)
    A = torch.as_tensor(A).float().cpu()
    t = torch.as_tensor(t).float().cpu()
    half = torch.as_tensor(half).long().cpu()
    cp = (clf.ctf_p[idx] if ctf_rows is None else torch.as_tensor(ctf_rows)).float().cpu().clone()
    bfac = has_bfactor(cp)
    weight = torch.ones(n) if weight is None else torch.as_tensor(weight).float().cpu()
    k_hi = b / 2 - 1
    if res_a and res_a > 0:
        k_hi = min(k_hi, 1.15 * box_a / float(res_a) + 3)
    bs = int(min(b, 2 * math.ceil(k_hi) + 8))
    bs += bs % 2
    bs = min(bs, b)
    k_hi = min(k_hi, bs / 2 - 1)
    q = _quarter_bits(int(getattr(clf, "N", int(idx.max()) + 1)), idx, seed)
    for h in (0, 1):
        for j in (0, 1):
            if int(((half == h) & (q == j)).sum()) < MIN_QUARTER:
                log(f"[weights] half {h + 1} quarter {j + 1}: fewer than {MIN_QUARTER} particles - no weights")
                return None
    fy, fx, kr, band, sh = _shells(bs, box_a, k_hi, dev)
    bidx = torch.nonzero(band.flatten()).squeeze(1)  # the band's pixels as indices: one host sync here, none per batch
    S = int(sh.max()) + 1
    hw = ab.half_plane_weight(fx, band)
    fyb = fy[:, None].expand_as(kr)[band]
    fxb = fx[None, :].expand_as(kr)[band]
    msk = _mask_at(mask, b, bs, diameter_a, box_a, dev)
    pad = _pad_for(bs, dev, log)
    XP = torch.zeros(n, S)
    PP = torch.zeros(n, S)
    XX = torch.zeros(2, S, dtype=gpu.wide(dev), device=dev)
    cnt = torch.zeros(S, dtype=gpu.wide(dev), device=dev).index_add_(0, sh, hw.to(gpu.wide(dev)))
    chunk = max(batch, CHUNK_ROWS // batch * batch)   # rows whose sums stay on the GPU between copies to the host
    fsc_q = []
    for h in (0, 1):
        rows = torch.nonzero(half == h).squeeze(1)
        vq = [ab.Volume(bs, dev, pad=pad, grid_correct=pad == 1, spectrum=False) for _ in (0, 1)]
        for v in vq:
            v.clear()
        backproject(clf, idx[rows], A[rows], t[rows], q[rows], sym, b=bs, pad=pad, grid_correct=pad == 1,
                    weight=weight[rows], ctf_p=cp[rows], into=vq)
        maps = []
        for v in vq:
            ab._regularise_solve(v, 0.02)
            maps.append(v.real())
            v.free_acc()
        vq = None
        # (two particle groups of one half, not the job's two halves: no shared band - the rule as released)
        f = ab.corrected_masked_fsc(maps[0], maps[1], msk, shared_k=0).float().nan_to_num(0).clamp(0, 1)
        fsc_q.append(f.cpu())
        maps = [m_ * msk for m_ in maps]
        sh3 = torch.round(kgrid3(bs, dev)).long().clamp(max=len(f) - 1)
        for j in (0, 1):
            ref = torch.fft.irfftn(torch.fft.rfftn(maps[1 - j]) * f[sh3], s=maps[0].shape)
            vol = ab.Volume(bs, dev, pad=pad, grid_correct=pad == 1)
            vol.set_real(ref)
            del ref
            rq = rows[q[rows] == j]
            for c0 in range(0, len(rq), chunk):
                rc = rq[c0:c0 + chunk]
                xp_d = torch.zeros(len(rc), S, device=dev)
                pp_d = torch.zeros(len(rc), S, device=dev)
                for i in range(0, len(rc), batch):
                    r = rc[i:i + batch]
                    x = clf._fetch(idx[r], dev, bs).flatten(1).index_select(1, bidx)
                    c = ctf_2d(cp[r].to(dev), clf.optics, fy, fx, box_a, bfactor=bfac).flatten(1).index_select(1, bidx)
                    tt = t[r].to(dev)
                    P = vol.project(A[r].to(dev), band) * c
                    P = P * torch.exp(-1j * TWO_PI / box_a * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))
                    xp_d[i:i + len(r)].index_add_(1, sh, hw * (x.conj() * P).real)
                    pp_d[i:i + len(r)].index_add_(1, sh, hw * P.abs() ** 2)
                    XX[h].index_add_(0, sh, (hw * x.abs() ** 2).sum(0).to(XX.dtype))
                    del x, c, P
                XP[rc], PP[rc] = xp_d.cpu(), pp_d.cpu()
                del xp_d, pp_d
            vol = None
        del sh3, maps
    lo = max(2, int(math.ceil(box_a / LOW_A)))
    qs = (torch.arange(lo, S, dtype=torch.float32) / box_a) ** 2
    q_edge = float(qs[-1])
    q_nyq = (0.5 / (box_a / b)) ** 2              # |k|^2 at the working box's Nyquist (1/A^2)
    b_floor = -4.0 * math.log(W_CAP) / q_nyq      # no particle counts more than W_CAP x the typical one up to Nyquist
    XXh = XX.cpu()
    b_out = np.zeros(n, np.float32)
    sd_out = np.zeros(n, np.float32)
    bml_out = np.zeros(n, np.float32)
    sc_out = np.zeros(n, np.float32)
    per_half = []
    for h in (0, 1):
        rows = torch.nonzero(half == h).squeeze(1)
        xp, pp = XP[rows], PP[rows]
        # this half's noise per shell: residuals at each particle's own least-squares scale
        a_ls = (xp[:, lo:].sum(1) / pp[:, lo:].sum(1).clamp_min(1e-30)).clamp_min(0)
        res = (XXh[h] - 2 * (a_ls[:, None] * xp).sum(0).double() + (a_ls[:, None] ** 2 * pp).sum(0).double())
        sig2 = (res / (cnt.cpu() * len(rows)).clamp_min(1)).float()
        good = sig2[1:][sig2[1:] > 0]
        sig2 = sig2.clamp_min(float(good.median()) * 1e-3 if len(good) else 1e-12)
        w_ = shrink((xp / sig2)[:, lo:], (pp / sig2)[:, lo:], qs, seed=seed + h, dev=gpu.exact_device(dev),
                    b_min=b_floor)                       # (float64 grid: on the host for MPS)
        r_ = rows.numpy()
        b_out[r_], sd_out[r_], bml_out[r_], sc_out[r_] = w_["b"], w_["sd"], w_["b_ml"], w_["scale"]
        per_half.append({k: w_[k] for k in ("mu", "tau", "sd_median", "shrink", "capped", "em_iterations", "prior")})
    out = _describe(b_out, bml_out, q_edge)
    out.update(b=b_out, sd=sd_out, b_ml=bml_out, scale=sc_out, halves=per_half,
               mu=round(float(np.mean([p["mu"] for p in per_half])), 1),
               tau=round(float(np.mean([p["tau"] for p in per_half])), 1),
               sd_median=round(float(np.mean([p["sd_median"] for p in per_half])), 1),
               shrink=round(float(np.mean([p["shrink"] for p in per_half])), 3),
               capped=int(sum(p["capped"] for p in per_half)), w_cap=W_CAP, b_floor=round(b_floor, 2),
               w_max_nyquist=round(float(np.exp(-float(b_out.min()) * q_nyq / 4)), 3),
               n=n, band_a=[round(LOW_A if lo > 2 else box_a / 2, 1), round(box_a / (S - 1), 2)], box=bs, pad=pad,
               seconds=round(time.perf_counter() - t0, 1),
               quarter_fsc=[[round(float(v), 3) for v in f_] for f_ in fsc_q])
    taus = " / ".join(f"{p_['tau']:.0f}" for p_ in per_half)
    log(f"[weights] {n:,} particles, band {out['band_a'][0]:g} - {out['band_a'][1]:g} A on a {bs} box, each half set "
        f"alone: relative B 5 / 25 / 50 / 75 / 95 % {' / '.join(f'{v:+.0f}' for v in out['b_quantiles'])} A^2, "
        f"population sd {taus} A^2 (each particle's own sd "
        f"{out['sd_median']:.0f}: shrunk {out['shrink']:.0%} toward the mean), weight at {out['band_a'][1]:g} A "
        f"min / 5 / 50 / 95 % / max {out['w_range'][0]:.2f} / "
        f"{' / '.join(f'{v:.2f}' for v in out['w_quantiles'])} / {out['w_range'][1]:.2f}"
        + (f" ({out['capped']:,} capped at {W_CAP:g} at Nyquist)" if out["capped"] else "")
        + f", largest at Nyquist {out['w_max_nyquist']:.2f} ({out['seconds']:.0f} s)")
    return out


def _describe(b: np.ndarray, b_ml: np.ndarray, q_edge: float) -> dict:
    w = np.exp(-b.astype(np.float64) * q_edge / 4)
    return dict(b_quantiles=[round(float(x), 1) for x in np.percentile(b, [5, 25, 50, 75, 95])],
                w_quantiles=[round(float(x), 3) for x in np.percentile(w, [5, 50, 95])],
                w_range=[round(float(w.min()), 3), round(float(w.max()), 3)],
                b_ml_quantiles=[round(float(x), 1) for x in np.percentile(b_ml, [5, 25, 50, 75, 95])])


def _rows_per_block(G: int, dev) -> int:
    """Rows of the posterior pass at once: (rows, G) float64 arrays, ~8 of them alive, in a quarter of free memory."""
    if not gpu.is_gpu(dev):
        return 65536
    from .engine import gpu_free
    return int(max(1024, min(1 << 20, 0.25 * gpu_free(dev) / (G * 8 * 8))))


def shrink(X: torch.Tensor, W: torch.Tensor, q: torch.Tensor, grid=BGRID, sample: int = PRIOR_SAMPLE,
           seed: int = 0, dev="cpu", b_min: float | None = None, block: int | None = None) -> dict:
    """Per particle (rows of X, W: (n, S) noise-weighted cross and power per shell at q = |k|^2, 1/A^2) the profile
    log-likelihood of a relative B on the grid; the population's distribution of B on the grid by empirical Bayes (the
    nonparametric maximum-likelihood prior, Kiefer & Wolfowitz: EM over the grid's probabilities, from a sample of at
    most `sample` particles); each particle's posterior mean and sd under it. b = posterior mean - the median particle's
    (the typical particle keeps weight 1), at least b_min (the cap on up-weighting). The posterior pass runs in blocks
    of rows (`block`, default sized from the free GPU memory); X and W stay on the host."""
    t0 = time.perf_counter()
    X = torch.as_tensor(X).cpu().double()
    W = torch.as_tensor(W).cpu().double()
    n = X.shape[0]
    Bg = torch.arange(grid[0], grid[1] + 0.5 * grid[2], grid[2], dtype=torch.float64, device=dev)
    G = len(Bg)
    E = torch.exp(-Bg[:, None] * torch.as_tensor(q).double().to(dev)[None, :] / 4)    # (G, S)
    E2 = E * E

    def loglik(r):
        x_, w_ = X[r].to(dev), W[r].to(dev)
        L_ = (x_ @ E.T).clamp_min(0) ** 2 / (w_ @ E2.T).clamp_min(1e-30)    # (rows, G)
        return L_ - L_.max(1, keepdim=True).values

    sel = (torch.randperm(n, generator=torch.Generator().manual_seed(seed))[:sample] if n > sample
           else torch.arange(n))
    ls = torch.exp(loglik(sel))
    pi = torch.full((G,), 1.0 / G, dtype=torch.float64, device=dev)
    k_em = 0
    for k_em in range(EM_ITERS):
        post = ls * pi[None, :]
        post = post / post.sum(1, keepdim=True).clamp_min(1e-300)
        pi_n = post.mean(0)
        if k_em % 20 == 19 and float((pi_n - pi).abs().max()) < 1e-6:     # (a host sync every 20 iterations)
            pi = pi_n
            break
        pi = pi_n
    del ls, post
    block = int(block or _rows_per_block(G, dev))
    m = torch.zeros(n, dtype=torch.float64)
    v = torch.zeros(n, dtype=torch.float64)
    b_ml = torch.zeros(n, dtype=torch.float64)
    sd0 = torch.zeros(n, dtype=torch.float64)
    for i in range(0, n, block):
        r = torch.arange(i, min(n, i + block))
        lik = torch.exp(loglik(r))
        b_ml[r] = Bg[lik.argmax(1)].cpu()
        post = lik * pi[None, :]
        post = post / post.sum(1, keepdim=True).clamp_min(1e-300)
        m_ = post @ Bg
        m[r] = m_.cpu()
        v[r] = (post @ Bg ** 2 - m_ ** 2).clamp_min(0).cpu()
        p0 = lik / lik.sum(1, keepdim=True)            # the likelihood's own width (a flat prior)
        sd0[r] = (p0 @ Bg ** 2 - (p0 @ Bg) ** 2).clamp_min(0).sqrt().cpu()
        del lik, post, p0, m_
    centre = float(m.median())
    pi_c = pi.cpu()
    Bc = Bg.cpu()
    tau = math.sqrt(max(0.0, float(pi_c @ Bc ** 2) - float(pi_c @ Bc) ** 2))
    bb = m - centre
    capped = 0
    if b_min is not None:
        capped = int((bb < b_min).sum())
        bb = bb.clamp_min(b_min)
    qc = torch.as_tensor(q).cpu().double()
    e_m = torch.exp(-(bb + centre)[:, None] * qc[None, :] / 4)
    scale = (X * e_m).sum(1).clamp_min(0) / (W * e_m * e_m).sum(1).clamp_min(1e-30)
    scale = scale / scale.median().clamp_min(1e-30)
    var_ml = float((b_ml - b_ml.mean()).pow(2).mean())
    out = dict(b=bb.float().numpy(), sd=v.sqrt().float().numpy(), b_ml=(b_ml - centre).float().numpy(),
               em_iterations=k_em + 1, em_seconds=round(time.perf_counter() - t0, 1), scale=scale.float().numpy(),
               mu=round(centre, 1), tau=round(tau, 1), sd_median=round(float(sd0.median()), 1),
               shrink=float(1.0 - float(bb.var()) / var_ml) if var_ml > 0 else 1.0, capped=capped,
               prior=dict(b=[round(float(x), 1) for x in Bc[pi_c > 1e-3]],
                          p=[round(float(x), 4) for x in pi_c[pi_c > 1e-3]]))
    out.update(_describe(out["b"], out["b_ml"], float(qc[-1])))
    return out


def per_image(idx, b) -> np.ndarray:
    """B per row made one per image (rows sharing an image - symmetry copies, SymExpand rows - get their mean)."""
    idx = np.asarray(idx)
    b = np.asarray(b, np.float64)
    u, inv = np.unique(idx, return_inverse=True)
    s = np.bincount(inv, weights=b, minlength=len(u))
    c = np.bincount(inv, minlength=len(u))
    return (s / np.maximum(c, 1))[inv].astype(np.float32)


def summary(w: dict | None) -> dict | None:
    """What a job's summary keeps of a fit (no per-particle arrays)."""
    if w is None:
        return None
    keep = ("n", "mu", "tau", "sd_median", "shrink", "b_quantiles", "w_quantiles", "w_range", "capped", "w_cap",
            "w_max_nyquist",
            "b_ml_quantiles", "band_a", "box", "pad", "seconds", "control")
    out = {k: w[k] for k in keep if k in w}
    out["shrink"] = round(float(out.get("shrink", 0.0)), 3)
    if w.get("halves"):
        out["halves"] = [{k: h[k] for k in ("mu", "tau", "sd_median", "capped")} for h in w["halves"]]
    sc = np.asarray(w.get("scale", []))
    if len(sc):
        out["scale_quantiles"] = [round(float(x), 3) for x in np.percentile(sc, [5, 50, 95])]
    return out
