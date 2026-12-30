# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D classification without alignment (RELION Class3D --skip_align; Scheres 2012): the particles
keep the orientations and shifts of a consensus refinement, and K maps are fitted to them by expectation-
maximisation over the class assignment only.

    start    (default) labels from the main directions of variability: every particle's residual against the
             consensus, components found by a power iteration on the debiased covariance of the residuals over
             all particles at once, the coefficients clustered into K groups. EM from random subsets (RELION) has to
             amplify noise into the first differences and at low SNR often splits by noise instead. Random subsets
             and consensus + noise are options.
    E-step   every particle (or symmetry copy, see below) against every class, at its fixed pose, over the
             frequencies up to res_a: ll_k = -s sum_f |x - CTF P_k e_t|^2 / sigma2(f), s the share of the box inside
             the particles' circular mask (the masked images' independent Fourier coefficients: calibrated
             posteriors); posterior over the classes with the class priors. The noise spectrum sigma2 is the residual
             power of the best class, re-estimated every iteration. From random or noisy starts the first
             assignments are kept soft by a temperature (typical particle ~60/40) that falls to 1 over the first half
             of the iterations.
    M-step   per class two half reconstructions (the particles' gold-standard halves), each particle in its best
             class (hard, default) or weighted by its posterior (soft); the reference is their average, regularised
             with the class's own half-map FSC as RELION's T does: each shell times T SSNR / (1 + T SSNR), SSNR =
             2 FSC / (1 - FSC) - T = 1 is the Wiener filter, larger T trusts the data more (more detail, more
             overfitting; RELION's default for 3D classification is 4).

Focus mask (focused classification): the references are multiplied by the mask, so only that region is compared,
and (subtract=True) every particle first loses the projection of the consensus map outside the mask (signal
subtraction on the fly, at its pose): the rest of the particle no longer pulls the assignment. Particles that are
already subtracted (a Subtract job) take subtract=False. The class maps are always reconstructed from the original
particles, whole.

Symmetry expansion (focused classification of a symmetric particle, RELION's relion_particle_symmetry_expand): every
particle is classified once per symmetry-related pose A @ R (R in the group), each copy independently; with a
focus mask on one subunit each copy looks at a different subunit. The classes are then reconstructed without
symmetry. Symmetry (imposed or expanded) is the user's choice only: never applied unless the user states it.

Iterations run on a small box (Nyquist just beyond res_a: the E-step uses nothing finer); the final maps and half
maps are reconstructed once at the working box, a few classes at a time (as many as fit the GPU), so the memory
is that of one or two classes whatever K is, and the particle spectra can stay in host memory (200k+ particles).

abinitio.classify3d (the 3D classes of an ab initio run) is this function with the ab initio settings.
"""
from __future__ import annotations

import functools
import math
import os
import threading
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch
import torch.nn.functional as F

from . import gpu
from .clock import since
from .abinitio import (SYM_RESAMPLE, Volume, _free, _live, _real_space_constraints, _regularise_solve, _to_box, auto_pad,
                       shell_scaled_solve,
                       corrected_masked_fsc, fsc_maps, fsc_sphere, half_plane_weight, lowpass, mask_diameter, require_finite_halves, resolution_from_fsc, sphere_mask,
                       symmetry_ops, CLASS_CORE_POST, CLASS_MIN, class_floor)
from .maputil import kgrid3, shared_band_job
from .engine import TWO_PI, ctf_2d, freqs, has_bfactor, release_cache
from .project import logged


# --------------------------------------------------------------------------------------------- helpers
def rebox(vol: torch.Tensor, b: int, dev, values: bool = False) -> torch.Tensor:
    """A real map in the units of the particle spectra at its box (a reconstruction, or a map scaled to the data),
    Fourier-cropped / padded to box b in those units at b (values=True: the voxel values kept, for masks). A map of
    the same object at box b1 projects to spectra b1 / b times those of the map at b with the same voxel values;
    _to_box multiplies the values by (b1 / b)^3."""
    b1 = vol.shape[0]
    out = _to_box(vol.to(dev).float(), b, dev)
    return out * (b / b1) ** (3 if values else 2)


def _ssnr_filter(fsc_: torch.Tensor, reg_t: float, half_set: bool = False) -> torch.Tensor:
    """Per-shell reference filter T SSNR / (1 + T SSNR), SSNR from the half-set FSC: of the full set (2 FSC / (1 - FSC))
    or, for a half-set reference, of a half (FSC / (1 - FSC))."""
    f = fsc_.nan_to_num(0).clamp(0, 0.999)
    ssnr = (1 if half_set else 2) * f / (1 - f)
    return reg_t * ssnr / (1 + reg_t * ssnr)


FOLD_STORE = None      # loo_folds: where the folds' accumulators are kept - None: the GPU when they fit, else host


def fold_of_rows(idx: torch.Tensor, rows: torch.Tensor, n_folds: int, seed: int) -> torch.Tensor:
    """loo_folds: the fold of every row (rows index idx), drawn per physical image (distinct host index of idx), so
    that repeated images - symmetry copies, a caller's repeated indices - are all in one fold and never in a reference
    another copy of themselves is scored against."""
    u, inv = torch.unique(torch.as_tensor(idx).long().cpu(), return_inverse=True)
    fu = torch.randperm(len(u), generator=torch.Generator().manual_seed(seed)) % int(n_folds)
    return fu[inv][torch.as_tensor(rows).long().cpu()]


def _groups(K: int, per_class: float, budget: float) -> list[list[int]]:
    """Classes in groups whose reconstructions (per_class bytes each) fit the budget: one data pass per group."""
    g = int(max(1, min(K, budget // max(per_class, 1.0))))
    return [list(range(i, min(K, i + g))) for i in range(0, K, g)]


def kmeans_starts(Z: torch.Tensor, K: int, seed: int, n_starts: int = 8, log=print) -> tuple:
    """Labels (R,) and centres (K, d) of k-means on the coordinates Z (R, d), k-means++ starts, best of n_starts. Coordinates
    that are not finite or fewer rows than classes raise ValueError. When every row already sits on a centre (repeated or
    identical coordinates: the distance mass is 0 and k-means++ has nothing to draw from) the next unused row becomes the
    centre, so classes stay empty rather than invented; reseed_small then shares rows out and the log says how many
    distinct positions there were."""
    R = len(Z)
    if R < K:
        raise ValueError(f"{K} classes from {R} particles: fewer particles than classes")
    if not bool(torch.isfinite(Z).all()):
        raise ValueError("the variability coordinates are not finite (a residual or a component held NaN or Inf)")
    dev = Z.device
    best, lab, best_cen = float("inf"), None, None
    gk = torch.Generator().manual_seed(seed)
    degenerate = 0
    for _ in range(n_starts):
        pick = [int(torch.randint(R, (1,), generator=gk))]
        cen = Z[pick]
        for _k in range(1, K):
            d2 = torch.cdist(Z, cen).min(1).values ** 2
            mass = float(d2.sum())
            if mass > 0 and math.isfinite(mass):
                # seeded (the device generator was not: the same coefficients gave different partitions run to run)
                i = int(torch.multinomial((d2 / mass).cpu(), 1, generator=gk))
            else:
                degenerate = degenerate or len(cen)
                i = next(r for r in range(R) if r not in pick)
            pick.append(i)
            cen = torch.cat([cen, Z[[i]]])
        for _i in range(50):
            l_ = torch.cdist(Z, cen).argmin(1)
            new = torch.stack([Z[l_ == k].mean(0) if (l_ == k).any() else cen[k] for k in range(K)])
            if torch.allclose(new, cen):
                break
            cen = new
        inertia = float((torch.cdist(Z, cen).min(1).values ** 2).sum())
        if inertia < best:
            best, lab, best_cen = inertia, l_, cen
    if degenerate:
        log(f"[class3d] the variability coordinates have only {degenerate} distinct position(s) for {K} classes: "
            "the starting classes beyond those are not structural differences")
    return lab.to(dev), best_cen


VAR_COMPONENTS = 12             # variability start: components computed (variability_components)
VAR_SKEW_Z = 5.0                # ... a component past the first min(K - 1, 4) is clustered when the skewness of its
                                # coefficients is above this many standard errors (sqrt(6 / rows))


def variability_components(K: int) -> tuple[int, int]:
    """(components computed, components always clustered) of the variability start for K classes. The first
    min(K - 1, 4) are always clustered; the start computes VAR_COMPONENTS and clusters the later ones whose
    coefficients are skewed (|skewness| > VAR_SKEW_Z standard errors). Past the first two or three components the
    residuals' covariance has many directions of nearly equal variance, and a state held by few particles is one of
    them, not necessarily among the first K - 1 (EMPIAR-10076, K 5: its 1.8 % state on the 7th of 12 components,
    skewness -54 standard errors). With the first K - 1 only, that state was split over the other classes in every
    seed; more components clustered unconditionally put noise directions into the clustering (a simulated 95 / 5
    set, K 2: components 2 - 12 had |skewness| <= 2.6 standard errors, and with 3 components one seed of three
    classified at chance). Heterogeneity benchmark cases (records/benchmarks/heterogeneity.md), seeds 0 / 1 / 2,
    ARI with the first min(K - 1, 4) components -> with this selection: EMPIAR-10076 0.720 / 0.683 / 0.725 -> 0.829 /
    0.830 / 0.830 (its 1.8 % state: recall 0.03 / 0.94 / 0.01 at precision 0.004 / 0.12 / 0.001 -> 0.91 - 0.92 at
    0.95 - 0.97); h2 0.788 / 0.794 / 0.794 -> 0.794 / 0.794 / 0.794 (its second component, skewness -31 standard
    errors, joins); m1, m2, m3, m4, h1 within 0.004 of before (no component added: every later one at most 3.8
    standard errors); m0 (one state) ARI 0 either way. The threshold is a screen, not a significance test:
    sqrt(6 / R) is the standard error of the skewness for coefficients of one variance, and each row's coefficient has
    its own noise. Components without a state passed it on simulated sets with a focus mask (one-state control: z 10.9
    in one seed of three) and at a real data set's spread of defocus (a 90 / 10 set: one to four components of |z|
    5.3 - 9.9 in every seed), and on EMPIAR-10076 9 - 12 of the 12 components pass: on real data the start clusters
    nearly all of the 12 components, and the measurements above (EMPIAR-10076, the held-out sets) are of that start;
    the classifications there were not worse than with the first components only. With symmetry copies as rows
    (sym_expand, SymExpand poses) classify clusters the first min(K - 1, 4) only: with the later ones the copies'
    start moved (D2 test bed, mask + subtract + sym_expand D2, 3 seeds, ARI: o50 0.149 -> 0.131, h15 0.604 -> 0.560). The extra components cost ~1.2 s each per classification on
    80k particles (RTX PRO 6000), the job classifies three times (all particles and each half set)."""
    base = max(1, min(K - 1, 4))
    return max(base, VAR_COMPONENTS), base


TIE_NATS = 10.0                 # mixture_starts: a later start must beat k-means' by this much log-likelihood
BIC_SPREADS = 0                 # mixture_starts' delta_bic: spreads counted per added class (0: the model's one shared
                                # spread; 1: the count before, a spread per class). scripts/class3d_bic_eval.py (20
                                # seeds a case, d 2 / 4, 2,000 / 20,000 rows, K 2 / 3), runs with delta_bic > 0 at
                                # 0 against 1: one Gaussian cloud 0 against 0 of 160, one heavy-tailed cloud 19
                                # against 10 of 160 (11 against 5 of 20 at K 3, d 4, 2,000 rows: no test of
                                # heterogeneity with either), two populations 377 against 311 of 560. Read by Class3D's
                                # split / merge only


def mixture_starts(Z: torch.Tensor, nvar: torch.Tensor, K: int, seed: int, n_starts: int = 8, n_iter: int = 300,
                   log=print) -> tuple:
    """Labels (R,), centres (K, d) and a summary of a Gaussian mixture on the variability coordinates Z (R, d) whose
    rows carry their own measurement noise nvar (R, d, the variance of each coefficient from its particle's CTF and
    noise): each class k has a mean and a weight, the classes share one intrinsic (diagonal) spread V, and a row of
    class k is N(mu_k, V + nvar_i) (extreme deconvolution, Bovy et al. 2011). k-means on these coordinates cuts them
    into equal pieces whatever the data hold (coordinates dominated by noise are one round cloud); the mixture lets
    the classes have their own sizes. One spread for all classes: with a spread per class a wide class took the tails
    of a heavy-tailed cloud and starts flipped with GPU rounding. Starts: k-means' best partition,
    then n_starts - 1 k-means++ ones, each kept only when clearly better (TIE_NATS)."""
    R, d = Z.shape
    dev = Z.device
    Z = gpu.exact(Z)                  # float64 (near-tied optima: TIE_NATS); on the CPU for MPS
    nvar = gpu.exact(nvar)
    v_all = Z.var(0)
    best = None

    def fit(mu, V, pw):
        llt = None
        for _ in range(n_iter):
            Sv = V[None] + nvar[:, None]                                       # (R, K, d)
            dz = Z[:, None] - mu[None]
            lk = -0.5 * ((dz ** 2 / Sv) + torch.log(2 * math.pi * Sv)).sum(-1) + torch.log(pw)[None]
            tot = torch.logsumexp(lk, 1)
            q = torch.exp(lk - tot[:, None])
            b = mu[None] + V[None] / Sv * dz
            Bv = V[None] - V[None] ** 2 / Sv
            qs = q.sum(0).clamp_min(1e-12)
            mu = (q[..., None] * b).sum(0) / qs[:, None]
            V = ((q[..., None] * ((mu[None] - b) ** 2 + Bv)).sum((0, 1)) / R).clamp_min(1e-6 * v_all)
            V = V[None].expand(len(mu), -1)                                    # one spread, shared
            pw = (qs / R).clamp_min(1e-6)
            pw = pw / pw.sum()
            llt_new = float(tot.sum())
            if llt is not None and abs(llt_new - llt) < 1e-7 * abs(llt):
                llt = llt_new
                break
            llt = llt_new
        return mu, V, pw, q, llt

    # the first start is k-means' best partition (8 starts); another start replaces it only when clearly better
    # (> TIE_NATS): near-tied optima of a cloud without groups must not flip with the rows' order or GPU rounding
    V0 = (v_all - nvar.mean(0)).clamp_min(0.05 * v_all)[None].repeat(K, 1)
    for s_ in range(n_starts):
        _, cen = kmeans_starts(Z.float().to(dev), K, seed, log=lambda *a: None) if s_ == 0 else \
            kmeans_starts(Z.float().to(dev), K, seed + 101 * s_, n_starts=1, log=lambda *a: None)
        r_ = fit(gpu.exact(cen), V0.clone(), torch.full((K,), 1.0 / K, dtype=torch.float64, device=Z.device))
        if best is None or r_[4] > best[4] + TIE_NATS:
            best = r_
    mu, V, pw, q, llk = best
    ll1 = fit(Z.mean(0, keepdim=True), (v_all - nvar.mean(0)).clamp_min(0.05 * v_all)[None],
              torch.ones(1, dtype=torch.float64, device=Z.device))[4]
    # K classes add K - 1 means (d each) and K - 1 free weights to the one-class model; the spread is one, shared
    # (BIC_SPREADS 0). The count was (K - 1)(2 d + 1), a spread per class the model does not have: the penalty too
    # large by (K - 1) d ln R (d 4, R 20,000, K 2: 39.6). Measured: scripts/class3d_bic_eval.py, numbers at BIC_SPREADS
    dbic = 2 * (llk - ll1) - (K - 1) * ((1 + BIC_SPREADS) * d + 1) * math.log(R)
    lab = q.argmax(1)
    mixture_starts.last_q = q.float().cpu() if mixture_starts.keep_q else None   # (start_core: each row's posterior)
    info = dict(weights=[round(float(w), 4) for w in pw], loglik_gain=round(llk - ll1, 1), delta_bic=round(dbic, 1),
                noise_share=round(float((nvar.mean(0) / v_all).mean()), 3))
    # (delta_bic is no test of heterogeneity: heavy-tailed one-population coordinates read large positive values)
    log(f"[class3d] variability coordinates: mixture of {K} with weights "
        f"{', '.join(f'{w:.2f}' for w in info['weights'])} (log-likelihood {llk - ll1:+.1f} over one class; "
        f"measurement noise {info['noise_share'] * 100:.0f}% of the coordinates' spread)")
    return lab.to(dev), mu.float().to(dev), info


mixture_starts.keep_q = False        # start_core (classify sets it for its own start) / diagnostics: keep last_q
mixture_starts.last_q = None


def reseed_small(Z: torch.Tensor, lab: torch.Tensor, cen: torch.Tensor, half: torch.Tensor, min_n: int | None = None,
                 log=print) -> torch.Tensor:
    """Starting labels lab (R,) from k-means on the coordinates Z (R, d) with centres cen (K, d): a cluster with fewer
    than min_n rows (default abinitio.CLASS_MIN - two half maps' worth, whatever the set's size - at most
    R / 2K), or with fewer than half of that in either gold-standard half (half (R,) 0 / 1), takes the rows nearest its
    centre from the clusters that can spare them (those above min_n), half by half. k-means on noisy coordinates puts
    a few outliers in a cluster of their own (a class of a few rows, so that one of its half maps may have no
    particles); a small cluster of a real minority is left as it is (a share as the floor filled a 0.5 % state's
    start from its neighbours to 1 %: half of its rows wrong)."""
    R, K = len(lab), len(cen)
    if min_n is None:
        min_n = CLASS_MIN
    min_n = int(max(2, min(min_n, R // (2 * K))))
    need_h = int(math.ceil(min_n / 2))
    lab = lab.clone()
    half = half.to(lab.device).long()
    moved = []
    for k in range(K):
        n_before = int((lab == k).sum())
        for h in (0, 1):
            short = need_h - int(((lab == k) & (half == h)).sum())
            if short <= 0:
                continue
            counts = torch.bincount(lab, minlength=K)
            spare = (counts - min_n).clamp_min(0)
            ok = (half == h) & (lab != k) & (spare[lab] > 0)
            d = torch.where(ok, ((Z - cen[k]) ** 2).sum(1), torch.full_like(Z[:, 0], float("inf")))
            for i in torch.argsort(d).tolist():                         # nearest first, no donor below min_n
                if short <= 0 or not torch.isfinite(d[i]):
                    break
                j = int(lab[i])
                if counts[j] > min_n:
                    lab[i] = k
                    counts[j] -= 1
                    short -= 1
        n_after = int((lab == k).sum())
        if n_after != n_before:
            moved.append(f"class {k + 1} {n_before} -> {n_after}")
    if moved:
        log(f"[class3d] starting classes below {min_n} particles (or {need_h} per half set) filled from the rows "
            f"nearest their centres: " + ", ".join(moved))
    return lab


@dataclass
class Class3DResult:
    z: torch.Tensor                 # (R,) best class per row (cpu)
    post: torch.Tensor              # (R, K) posterior at T = 1 with the class priors (cpu)
    A: torch.Tensor                 # (R, 3, 3) pose of each row in its class (the chosen symmetry copy with relax_ops)
    fit: torch.Tensor               # (R,) normalised correlation with the best class's projection (E-step band)
    maps: list                      # per class: average of the halves weighted by `fsc`, soft sphere (cpu), or None
    halves: list                    # per class: (half 1, half 2) unfiltered (cpu), or None
    fsc: list                       # per class: sphere-masked half-map FSC at the final box (cpu), or None
    res: list                       # per class: its resolution (FSC 0.143, sphere mask), nan if empty
    history: list                   # per iteration: populations, weights, changed, mean max posterior, T, res
    box: int                        # final box
    box_iter: int                   # box of the iterations
    iterations: int
    converged: bool
    envelope: torch.Tensor | None = None   # the final maps' real-space envelope (soft sphere / helical cylinder, cpu)


def copies_loglik(ll: torch.Tensor, marginal: bool) -> tuple:
    """A class's log-likelihood per row from its copies' (rows, copies) and each row's best copy: the log of the mean of
    the copies' likelihoods (marginal: the copy a nuisance, each copy equally likely before the data) or the best
    copy's. Marginal, a row fitting one copy well and the others badly ([0, -100]: -0.69) loses to a class all its
    copies fit a little worse ([-0.3, -0.3]: -0.3); by the best copy it wins."""
    v, s = ll.max(1)
    if marginal and ll.shape[1] > 1:
        v = torch.logsumexp(ll, 1) - math.log(ll.shape[1])
    return v, s


def report_band(res_a: float, box_a: float, b: int) -> float:
    """The last shell a reported class map keeps: Refine3D's band (refine_particles' insert_kmax: 1.3 x box_a / res + 6
    shells, at most b / 2 - 1), past which its final map's FSC weights are 0. In a tight solvent mask the corrected FSC
    of noise shells scatters about 0 by a few hundredths (fewer independent voxels than in the sphere): weighted, those
    shells add noise (tests/test_class3d_weight.py checks the band on a simulated C2 set)."""
    return min(b / 2 - 1, 1.3 * box_a / res_a + 6) if res_a == res_a and res_a > 0 else b / 2 - 1


def weighted_class_map(h1: torch.Tensor, h2: torch.Tensor, f: torch.Tensor, envelope=None,
                       k_band: float | None = None) -> torch.Tensor:
    """A class's map from its half maps (real, b^3, one device): their mean weighted per shell (cycles / box b) by
    sqrt(2 F / (1 + F)) of the FSC f, 0 past shell k_band (None: none), times envelope (Class3DResult.envelope; None:
    none) - classify's final map with another FSC, as refine_particles' final_map weights by the corrected FSC of the
    mask it reports in, to its band."""
    x = 0.5 * (h1.float() + h2.float())
    n = x.shape[0]
    f = f.clone()
    if k_band is not None:
        f[int(k_band) + 1:] = 0
    w = torch.sqrt((2 * f / (1 + f)).clamp(0, 1).nan_to_num(0)).to(x.device, torch.float32)
    sh = torch.round(kgrid3(n, x.device)).long().clamp_(max=len(w) - 1)
    out = torch.fft.irfftn(torch.fft.rfftn(x) * w[sh], s=x.shape)
    if envelope is not None:
        out = out * envelope.to(out.device, torch.float32)
    return out.nan_to_num(0)


def report_class_mask(map_: torch.Tensor, h1: torch.Tensor, h2: torch.Tensor, res_sphere: float, apix: float,
                      diameter_a, envelope=None, *, record: dict, log=print) -> torch.Tensor:
    """The report (solvent) mask of a class classify made (jobs.report_mask, checked), built at the resolution the job
    reports, not the sphere's: a first mask from classify's map (weighted by the sphere FSC) at the sphere's
    resolution gives the corrected FSC in a solvent mask; the mask is then made again from the map weighted by that FSC
    at its resolution. The caller weights the class map by the corrected FSC in the returned mask (weighted_class_map)
    - the curve it reports, as Refine3D's final map. In a focused, symmetry-expanded classification the sphere FSC can
    read far coarser than the solvent mask's: a class map weighted by it would be filtered far coarser than the
    resolution reported beside it. record (report_mask's): the second mask's check."""
    from .jobs import report_mask
    m0 = report_mask(map_, apix, res_sphere, h1, h2, diameter_a, record={}, log=lambda *a: None)
    f0 = corrected_masked_fsc(h1, h2, m0)
    n = int(map_.shape[-1])
    r0 = resolution_from_fsc(f0, n * apix)
    del m0
    m1 = weighted_class_map(h1, h2, f0, envelope, report_band(r0, n * apix, n))
    return report_mask(m1, apix, r0 if r0 == r0 else res_sphere, h1, h2, diameter_a, record=record, log=log)


def class_files(job, r: Class3DResult, k: int, report: bool, apix: float, diameter_a, dev, *, record: dict,
                log=print):
    """Class k's files (jobs.write_model_maps: classNN_map / _map_nomask / _mask / _half1_unfil / _half2_unfil) and,
    report (a class with enough particles for an FSC of its own), classNN_fsc.json (jobs.write_class_fsc): the class
    map weighted by the curve the job reports - the corrected FSC in the class's solvent mask, made at that resolution
    (report_class_mask), to report_band - as Refine3D's final map (abinitio.refine_particles' final_map weights by the
    corrected FSC of its mask, to its band); r.maps[k] is replaced by it. Without report: classify's map (weighted by its sphere FSC, the only one
    measured) and a report mask made from it at the sphere's resolution. Returns (map, half 1, half 2, mask - on dev -,
    corrected FSC or None, its resolution or nan)."""
    from .jobs import report_mask, write_class_fsc, write_model_maps
    mk = r.maps[k].to(dev)
    h1, h2 = (h.to(dev) for h in r.halves[k])
    box_a = apix * r.box
    f_c, r_c = None, float("nan")
    if report:
        smask = report_class_mask(mk, h1, h2, r.res[k], apix, diameter_a, r.envelope, record=record, log=log)
        f_c, r_c = write_class_fsc(job, k + 1, h1, h2, smask, box_a, f"{job.name} class {k + 1}",
                                   sphere_masked=r.fsc[k])
        mk = weighted_class_map(h1, h2, f_c, r.envelope, report_band(r_c, box_a, r.box))
        r.maps[k] = mk.cpu()
    else:
        smask = report_mask(mk, apix, r.res[k], h1, h2, diameter_a, record=record, log=log)
    write_model_maps(job, mk, smask, h1, h2, apix, pre=f"class{k + 1:02d}_")
    return mk, h1, h2, smask, f_c, r_c


RELAX_NOT_ASSESSED = ("half-set reproducibility not assessed with relax_sym (classes can sit in different symmetry "
                      "frames)")
REPRO_MIN = 0.3           # a class whose difference from the mean correlates less than this between the half sets'
                          # own classifications is not reproduced
REPRO_MIN_ROWS = 20       # minimum per class within each half set
REPRO_WEAK_MIN = 0.1      # under REPRO_MIN, a class difference reads "weak, above the null" from this r and at least
REPRO_NULL_X = 3.0        # REPRO_NULL_X x the rms r of size-matched random partitions of the same half sets (the
#                           job's own null: a correlation, a diagnostic only - no class, map or filter is chosen by it).
# (r045 F4: real states read r 0.24 (a 10 % hinge, 3 / 3 seeds) and 0.28 (a 30 % hinged class) and were called "not
#  reproduced" by the one threshold, while one-state controls read 0.00 - 0.02.)


def repro_verdict(r, null_rms=None) -> str | None:
    """The reading of one class difference's half-set correlation r: reproduced (r >= REPRO_MIN), weak (above the
    null: r >= max(REPRO_WEAK_MIN, REPRO_NULL_X x null_rms)), or null-like; without a measured null (null_rms None:
    symmetry copies, helical classes) only reproduced or "not reproduced"; None without an r."""
    if r is None:
        return None
    if r >= REPRO_MIN:
        return "reproduced"
    if null_rms is None:
        return "not reproduced"
    if r >= max(REPRO_WEAK_MIN, REPRO_NULL_X * float(null_rms)):
        return "weak"
    return "null-like"


def tied_class_rows(K: int, ties, lives, C, shares, null_c=None) -> list[dict]:
    """One row per class of the job (cls 1-based): the half classes tied to it by their particles (ties: per half
    {half class: job class}, tomo_class3d.tie_classes), the r of that pair (C: half 1 live x half 2 live, lives: the
    two halves' live classes) or None with why (no tied class in a half set, or one too small to compare), the shares
    and, when the null was measured (null_c, same shape as C), the size-matched random partitions' r of that pair."""
    out = []
    for c in range(K):
        row = dict(cls=c + 1)
        own = [next((hk for hk, jc in ties[h].items() if jc == c), None) for h in (0, 1)]
        miss = [h + 1 for h in (0, 1) if own[h] is None]
        small = [h + 1 for h in (0, 1) if own[h] is not None and own[h] not in lives[h]]
        if miss or small:
            row.update(r=None, verdict=(f"no pair in half set {miss[0]}" if miss else
                                        f"too few particles in half set {small[0]}"))
        else:
            i, j = lives[0].index(own[0]), lives[1].index(own[1])
            row.update(r=round(float(C[i, j]), 3), share_half1=round(float(shares[0][own[0]]), 4),
                       share_half2=round(float(shares[1][own[1]]), 4))
            if null_c is not None:
                row["null_r"] = round(float(null_c[i, j]), 3)
        out.append(row)
    return out


def class_cores(z, post, K: int) -> list[int]:
    """Per class (0-based z (R,), posteriors post (R, K)): its rows assigned consistently (posterior of their class
    >= abinitio.CLASS_CORE_POST) - the count abinitio.class_floor judges besides the class's size."""
    z = np.asarray(z)
    core = np.asarray(post)[np.arange(len(z)), z] >= CLASS_CORE_POST if len(z) else np.zeros(0, bool)
    return [int(((z == k) & core).sum()) for k in range(K)]


def classes_ended_empty(sizes, n_rows: int, n: int, repro: dict | None = None,
                        cores=None) -> tuple[list[int], list[str]]:
    """The classes (1-based) of a finished classification that ended without a state of its own, and a warning for
    each: abinitio.class_floor's rule in rows - fewer than CLASS_MIN rows, or under 1 % of the rows without CLASS_MIN
    of them assigned consistently (cores per class: class_cores; not given, every row counts as consistent). On
    particles without discrete states (a continuum or one state) the variability start can give K 2 one populated
    class; the job says so per class, and the half-set record (repro, changed in place) lists them (ended_empty,
    ended_empty_note)."""
    K = len(sizes)
    cc = list(cores) if cores is not None else [int(v) for v in sizes]
    why = {k + 1: class_floor(int(sizes[k]), cc[k], n_rows) for k in range(K)} if K > 1 else {}
    ended = [c for c, w in why.items() if w is not None]
    warns = []
    for c in ended:
        nk = int(sizes[c - 1])
        what = ("ended empty" if nk == 0 else
                f"ended with {nk:,} {'copies' if n_rows != n else 'particles'} ({why[c]})")
        warns.append(f"class {c} {what}: no {'second state' if K == 2 else 'state of its own'} found in these particles")
    if repro is not None and ended:
        repro["ended_empty"] = ended
        repro["ended_empty_note"] = (f"class{'es' if len(ended) > 1 else ''} {', '.join(map(str, ended))} of the job "
                                     f"ended empty or without a consistently assigned core (no state of its own)")
        if not repro.get("not_assessed"):   # (relax_sym: no half set was classified on its own)
            repro["ended_empty_note"] += (f"; the half sets classified on their own kept "
                                          f"{repro.get('classes_half1', 0)} / {repro.get('classes_half2', 0)} classes")
    return ended, warns


def half_class_r(runs, box_a: float, res_a: float, bi: int, sph: torch.Tensor) -> tuple:
    """half_reproducibility's comparison: runs = per half (classification result with .maps, class shares, live
    classes); each half's class maps (times sph) less that half's mean, correlated with the other half's on the band
    to res_a. Returns (C: r of every class pair, half 1 x half 2 - None when a half kept fewer than two classes, also
    none -, out: the record's start)."""
    dev = sph.device
    band = (kgrid3(bi, dev) <= box_a / res_a).float()
    band[..., 0] *= 0.5 ** 0.5           # (applied to both factors: the kx = 0 column counts once, the others twice)
    (r0, w0, l0), (r1, w1, l1) = runs
    out = dict(pairs=[], reproduced=0, classes_half1=len(l0), classes_half2=len(l1))
    if len(l0) < 2 or len(l1) < 2:
        return None, out
    diffs = []
    for r, w, live in runs:
        ms = {k: r.maps[k].to(dev) * sph for k in live}
        mean = sum(float(w[k]) * ms[k] for k in live) / max(sum(float(w[k]) for k in live), 1e-12)
        diffs.append({k: torch.fft.rfftn(ms[k] - mean) * band for k in live})

    def corr(a, b):
        nrm = ((a.abs() ** 2).sum().sqrt() * (b.abs() ** 2).sum().sqrt()).clamp_min(1e-30)
        return float((a.conj() * b).real.sum() / nrm)
    C = np.zeros((len(l0), len(l1)))
    for i, k in enumerate(l0):
        for j, l in enumerate(l1):
            C[i, j] = corr(diffs[0][k], diffs[1][l])
    return C, out


def half_reproducibility(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, K: int, res_a: float,
                         half: torch.Tensor, seed: int = 0, log=print, rows: torch.Tensor | None = None,
                         final_box: int | None = None, labels=None, **kw) -> dict:
    """Do the classes come back from independent particles? Each gold-standard half set is classified on its own (same
    settings, its own references: no particle of one half is in the other's), and each half's class maps, minus that
    half's mean map, are correlated with the other half's in the particle's sphere up to res_a; classes are matched
    by that correlation (Hungarian). A real difference between particles comes back in both halves (r near 1 at
    high signal); a split of one population by noise does not: hard classification can freeze a first partition
    (each particle is part of the class reference it is compared with), so the maps of a noise split differ by more
    than random halves would and the posteriors read confident - the main run alone cannot tell. Returns per half-class
    pair (sorted by share) r and both shares, and the number of classes with r >= REPRO_MIN (None when a half set
    is too small for the check). rows (symmetry-expanded
    classification, as classify's): the particle of each row, A and t per row; a row is in its particle's half, so
    every copy of a particle is classified in the same half run (the copies share the particle's noise). final_box:
    the main run's box (default clf.bmax); the half runs never work at a larger one - the main run's box may be
    capped by the GPU's memory (`working_box`), and 2 (box_a / res_a + 6) can exceed even the particles' box (a
    1024 A box at 6 A: 354 px, where the job had capped 320 to 276 and the half check ran out of memory). labels
    (per row, 0-based: a classification of all the particles, e.g. HeteroRefine's final classes): keep only pairs
    matched to the same final class (cls, 1-based) by majority overlap in both directions in each half."""
    from dataclasses import replace
    from scipy.optimize import linear_sum_assignment
    half = torch.as_tensor(half).long().cpu()
    bi = min(2 * math.ceil(clf.box_a / res_a + 6), int(final_box or clf.bmax))
    quiet = lambda *a: None                                         # noqa: E731
    hel = kw.pop("helical", None)
    runs, rsels = [], []
    rows = None if rows is None else torch.as_tensor(rows).long().cpu()
    # The check needs one row per requested class and two classes large enough to compare in each half.
    smallest = int(torch.bincount(half if rows is None else half[rows], minlength=2).min())
    required = max(K, 2 * REPRO_MIN_ROWS)
    if smallest < required:
        note = (f"class reproducibility was not measured because the smaller half set has {smallest} "
                f"{'copies' if rows is not None else 'particles'} and the check needs at least {required} per half")
        log(f"[class3d] {note}")
        return dict(pairs=[], reproduced=None, note=note)
    for h in (0, 1):
        sel = torch.nonzero(half == h).squeeze(1)
        rows_h, rsel = None, sel
        if rows is not None:              # this half's rows, renumbered to its own particles
            rsel = torch.nonzero(half[rows] == h).squeeze(1)
            pos = torch.full((len(half),), -1, dtype=torch.long)
            pos[sel] = torch.arange(len(sel))
            rows_h = pos[rows[rsel]]
        hh = None
        if hel is not None:       # the half set's own segments (filament / track arrays are per particle)
            sn = sel.numpy()
            hh = replace(hel, filament=None if hel.filament is None else np.asarray(hel.filament)[sn],
                         track=None if hel.track is None else np.asarray(hel.track)[sn],
                         psi_prior=None if hel.psi_prior is None else np.asarray(hel.psi_prior)[sn])
        kw_h = kw
        if isinstance(kw.get("subtract"), (list, tuple)):     # each half set subtracts its own consensus
            kw_h = dict(kw, subtract=kw["subtract"][h])
        if kw.get("particle_key") is not None:                 # (per particle: this half's)
            kw_h = dict(kw_h, particle_key=torch.as_tensor(kw["particle_key"])[sel])
        # (live False: a check's iterations, FSC curves and sphere resolutions are not the job's history)
        r = classify(clf, idx[sel], A[rsel], t[rsel], K, res_a, rows=rows_h, seed=seed + 1000 + h, final_box=bi,
                     log=quiet, helical=hh, **dict(kw_h, live=False))
        cnt = torch.bincount(r.z, minlength=K).float()
        live = [k for k in range(K) if r.maps[k] is not None and cnt[k] >= REPRO_MIN_ROWS]
        runs.append((r, cnt / cnt.sum(), live))
        rsels.append(rsel)
        log(f"[class3d] half set {h + 1} on its own: " + ", ".join(f"{int(c)}" for c in cnt.tolist()) +
            f" {'copies' if rows is not None else 'particles'} in {r.iterations} iterations")
    dev = gpu.default()
    sph = sphere_mask(bi, mask_diameter(clf) / 2 / (clf.box_a / bi), 3.0, dev)
    if hel is not None:                     # the part of a filament's box the screw was imposed from
        from .helical import helical_masks
        sph = helical_masks(bi, clf.box_a / bi, hel.outer_a, hel.inner_a, hel.z_percentage, dev)[1]
    (r0, w0, l0), (r1, w1, l1) = runs
    C, out = half_class_r(runs, clf.box_a, res_a, bi, sph)
    ties = None
    if labels is not None:          # each half's classes tied to the job's classes by their particles
        from .tomo_class3d import tie_classes
        lab = np.asarray(labels)
        kl = max(K, int(lab.max()) + 1)
        ties = [tie_classes(r.z.cpu(), lab[sel.numpy()], kl) for (r, _, _), sel in zip(runs, rsels)]
    if C is None:
        log(f"[class3d] the half sets on their own kept {len(l0)} / {len(l1)} classes: no class difference to compare")
        if ties is not None:
            out["classes"] = [dict(cls=c + 1, r=None, verdict="no class difference to compare") for c in range(K)]
        return out
    # the job's own null: each half set's rows split at random into groups of its classes' sizes, the groups' maps
    # made at the same poses (classify with the labels held, no iteration), compared as the classes are
    null_c = None
    if rows is None and hel is None and not kw.get("copies"):
        env_ = getattr(clf, "envelope_a", None)         # (the null's runs leave the job's sphere as they found it)
        null_runs = []
        g_ = torch.Generator().manual_seed(seed + 2000)
        for h, ((r, w, live), sel) in enumerate(zip(runs, rsels)):
            cnt_ = torch.bincount(r.z.cpu(), minlength=K)
            z_n = torch.repeat_interleave(torch.arange(K), cnt_)[torch.randperm(len(sel), generator=g_)]
            kw_n = dict(kw, init_maps=None, soft=False, split_merge=0, live=False)
            if isinstance(kw.get("subtract"), (list, tuple)):
                kw_n["subtract"] = kw["subtract"][h]
            if kw.get("particle_key") is not None:
                kw_n["particle_key"] = torch.as_tensor(kw["particle_key"])[sel]
            kw_n["n_iter"] = 0
            rn = classify(clf, idx[sel], A[sel], t[sel], K, res_a, z0=z_n, hold=torch.ones(len(sel), dtype=torch.bool),
                          seed=seed + 2000 + h, final_box=bi, log=quiet, helical=None, **kw_n)
            null_runs.append((rn, w, live))
        null_c = half_class_r(null_runs, clf.box_a, res_a, bi, sph)[0]
        clf.envelope_a = env_
    if ties is not None:
        rows_c = tied_class_rows(K, ties, (l0, l1), C, (w0, w1), null_c)
        pairs = [d for d in rows_c if d["r"] is not None]
        null_r = [d["null_r"] for d in pairs if "null_r" in d]
    else:
        ii, jj = linear_sum_assignment(-C)
        pairs = [dict(r=round(float(C[i, j]), 3), share_half1=round(float(w0[l0[i]]), 4),
                      share_half2=round(float(w1[l1[j]]), 4)) for i, j in zip(ii, jj)]
        null_r = [float(null_c[i, j]) for i, j in zip(ii, jj)] if null_c is not None else []
        rows_c = None
    null_rms = float(np.sqrt(np.mean(np.square(null_r)))) if null_r else None
    for d in pairs:
        d["verdict"] = repro_verdict(d["r"], null_rms)
    pairs = sorted(pairs, key=lambda d: -(d["share_half1"] + d["share_half2"]))
    out.update(pairs=pairs, reproduced=sum(d["verdict"] == "reproduced" for d in pairs),
               weak=sum(d["verdict"] == "weak" for d in pairs),
               null_rms=None if null_rms is None else round(null_rms, 3),
               # K 2: the two classes' differences from the mean are one map up to sign and scale - one measurement
               one_difference=len(pairs) == 2 and len(l0) == len(l1) == 2)
    if rows_c is not None:
        out["classes"] = rows_c
    log("[class3d] class differences between the half sets' own classifications: " + ", ".join(
        (f"class {d['cls']} " if "cls" in d else "") + f"r {d['r']:.2f} {d['verdict']} "
        f"({d['share_half1'] * 100:.0f} / {d['share_half2'] * 100:.0f} %)" for d in pairs) +
        (f"; size-matched random splits r rms {null_rms:.3f}" if null_rms is not None else "") +
        "".join(f"; class {d['cls']}: {d['verdict']}" for d in (rows_c or []) if d["r"] is None))
    return out


# ---------------------------------------------------------------------------------------- classification
_HOST = threading.local()       # .toks: the host-ledger reservations of the classify call running in this thread


def _gives_back_host(fn):
    """Whatever classify reserved in the host ledger is released when it returns OR raises: a run that failed in an
    iteration kept its reservation until the process ended, charged against every other job of the machine by a
    process that runs jobs inline."""
    @functools.wraps(fn)
    def wrap(*a, **k):
        prev, _HOST.toks = getattr(_HOST, "toks", None), []
        try:
            return fn(*a, **k)
        finally:
            from . import hostmem
            for tok in _HOST.toks:               # (a token released already: nothing happens)
                hostmem.release(tok)
            _HOST.toks = prev
    return wrap


@_gives_back_host
def classify(clf, idx: torch.Tensor, A: torch.Tensor, t: torch.Tensor, n_classes: int, res_a: float, *,
             rows: torch.Tensor | None = None, half: torch.Tensor | None = None, sym: str = "C1", n_iter: int = 25,
             z0: torch.Tensor | None = None, init: str = "variability", init_maps: list | None = None,
             init_noise: float = 0.05, reg_t: float | None = 4.0, focus: torch.Tensor | None = None,
             subtract: torch.Tensor | None = None, soft: bool = False, priors: bool = True,
             relax_ops: torch.Tensor | None = None, relax_sum: bool = False, box: int | None = None,
             final_box: int | None = None,
             min_change: float | None = None, seed: int = 0, anneal: bool | None = None, cross_half: bool = False,
             ll_scale: float | None = None, start_cluster: str = "mixture", var_starts: int = 4, var_probe: int = 3,
             var_res_a: float | None = None, helical=None, loo_folds: int = 0,
             estep_mask: bool = True, init_lowpass: bool = True, diff_filter: bool = False, diff_t: float = 1.0, split_merge: int = 0, split_merge_iters: int = 8,
             pi_from_z0: bool = False, start_core: float = 0.0, copies: bool = False,
             hold: torch.Tensor | None = None,
             particle_key: torch.Tensor | None = None, live: bool = True, log=print) -> Class3DResult:
    """3D classification of particles idx (host indices into clf) at fixed poses.

    rows: particle (index into idx) of each row (symmetry expansion: every particle several times, with A and t
    per row; rows of one particle next to each other); default one row per particle. A (R, 3, 3), t (R, 2) A.
    half: (n,) gold-standard half of each particle (default a random split, seed). sym: symmetry imposed on the
    class maps. Initialisation: the labels z0; else init_maps (K real maps in the units of the particle spectra at
    their box, e.g. the consensus scaled to the data), each low-passed to res_a with independent noise (init_noise x
    its standard deviation in the sphere); else init="variability" (labels from the main directions of variability
    of the residuals against the consensus, variability_labels) or "random" (random particle subsets). anneal (None:
    for random subsets and init_maps, whose first classes differ by noise only): the first posteriors are kept soft
    (typical particle ~60/40), the temperature falls to 1 over the first half of the iterations. reg_t: RELION's T
    (None: every reference low-passed to res_a instead, the ab initio behaviour). focus: mask (real, any box) applied
    to the references (only that region is compared); subtract: consensus map (units of the particle spectra) whose
    part outside the focus mask is subtracted from every particle at its pose before comparing. soft:
    posterior-weighted reconstructions (else each row in its best class, once annealed); priors: class priors in the
    posterior. cross_half (research): each row compared with the other half-set's reference only (no
    self-attraction; the smaller class's reference is noisier). ll_scale: log-likelihood factor (None: the share of the box inside the particles' soft circular mask -
    masked images have that share of independent Fourier coefficients, so the posteriors are calibrated). relax_ops:
    (S, 3, 3) operators of a (pseudo-)symmetry: each row is also tried at A @ R and keeps its best per class (the
    first reconstruction puts every row at all of them). relax_sum (with relax_ops): the copy is a nuisance of the
    E-step - each class's log-likelihood is the log of the mean of its copies' likelihoods (each copy equally likely
    before the data), not the best copy's; the reconstruction puts each row at its best copy of its class; the first
    reconstruction puts every row at its pose as given (copy 1: the start's asymmetry is kept); the variability start
    works at the poses as given. box: box of the iterations (default: Nyquist just beyond
    res_a); final_box: box of the final maps (default clf.bmax). start_cluster (init "variability"): "mixture"
    (mixture_starts: the classes keep the sizes the coordinates hold) or "kmeans" (equal pieces of a
    unimodal cloud). var_starts / var_probe: each variability component starts from var_starts random directions,
    var_probe passes each, and the one with the largest variance beyond the noise along it (which the power
    iteration maximises) runs the rest of the passes: a single random start can stay off the main direction.

    Even from the true maps the
    hard iterations drift from the true labels at low SNR (noise 10: ARI 0.27 after one E-step, 0.02 - 0.11 at the
    end): classes mix, their difference shrinks, assignments get worse. Whether the classes are in the data at all
    is half_reproducibility's question.

    var_res_a (None: res_a): the variability start's components (variability_labels)
    are found from the frequencies to var_res_a only; the E-step keeps res_a. The power iteration finds the top
    eigenvectors of the residuals' covariance, and with many frequencies a state held by few particles can stay below
    the noise's own top directions; the coarser band holds more of its signal per frequency. The Class3D job's
    default (Class3DSettings version 2); a value not coarser than res_a is the start over res_a. The start then works
    at its own box (Nyquist just beyond var_res_a): the same frequencies on a smaller box (variability_labels).

    loo_folds (RESEARCH, 0 = off): every row is compared with references that hold none of its own noise - the
    particles are split into loo_folds random folds (a particle's copies in one fold), and a row of fold f is scored
    against each class's reference made without fold f (its half map without the fold, averaged with the other half's
    whole map). A row is otherwise part of the reference it is compared with, and in hard EM that self-term holds any
    first partition (heterogeneity benchmark: from the true partition one E-step scores ARI 0.94 on a 50/50 set whose
    Bayes classifier with the true maps reaches 0.86). The final maps are made from every particle as before. The
    references of a fold are made in the E-step, fold by fold, from the classes' accumulators less that fold's (one
    more back-projection of the particles per iteration; the memory of a few classes' accumulators, not K x folds).
    diff_filter (RESEARCH, off): each class's reference is the classes' mean (weighted by their particles, filtered as
    a reference by its own half-set FSC) plus the class's difference from it filtered by that difference's own
    half-set FSC (diff_t SSNR / (1 + diff_t SSNR), diff_t 1: the Wiener filter of the difference). Noise in a class
    reference that is not in the others adds to every comparison over all frequencies, where the classes' difference
    has signal only at some: with the true maps as references one E-step reaches the Bayes classifier (50/50 set, ARI
    0.855 vs 0.854), with the true partition's reconstructions (20,000 particles a class, no self-term) 0.755.
    start_core (RESEARCH, 0 = off; variability start with the mixture): the first M-step reconstructs each starting
    class from its core only - the rows whose mixture posterior of their class is at least start_core (and the rows reseed_small moved);
    the other rows enter from the first E-step on. 0: every row. A starting class that holds a small state together
    with the edge of a large state makes a reference partly like the large state, which then gathers more of it every
    iteration. Not a default. START_CORE_MIN keeps the cores of spare classes (more classes than states) from being
    empty.
    copies: the particles are symmetry copies written as images of their own (a symmetry-expanding Subtract: one
    image per copy, sharing the original particle's noise) - the variability start as with copies as rows (also
    when idx repeats an index). particle_key (per particle of idx, e.g. its uid): the physical particle each image is a
    copy of - the held-out folds and the random half split (half not given) keep one key's images together.
    estep_mask / init_lowpass (RESEARCH): the E-step's images with the alignment circle (default) or as loaded;
    init_maps low-passed to res_a (default) or not.

    helical (filament segments): a helical.HelicalRefine - every class map gets the screw symmetry (its rise / twist /
    point group, helical.symmetrize_helical in real space) after each solve, the components of the variability start
    too; the references are masked by the cylinder over the whole box and the FSC by the cylinder tapered to the central
    z_percentage (helical_masks) instead of the sphere; with its per-particle filament (and track) a filament (or a
    window along it, class_unit) is one class: its segments' evidence summed (helical.filament_class_evidence).

    split_merge (RESEARCH, with loo_folds, K >= 3, one row per particle): after the EM, up to this many moves - the
    two classes that cost least to merge (by the final posteriors) become one, the class whose particles a two-class
    classification of their own splits with the most evidence (its variability start's mixture log-likelihood gain)
    becomes two (only a class whose own variability coordinates hold two populations by BIC), and the EM runs again
    from those labels for at most split_merge_iters iterations; the move is kept when the held-out log-likelihood
    rises (against the converged run: a move must win in fewer iterations).

    live: the iterations and the final class maps go to the job's live view (abinitio._live); False for runs that are
    not the job's own classification (the half-set check, split_merge's trial splits, HeteroRefine's scoring runs):
    their iterations and FSC curves are not the job's history. The final point carries no resolution - the returned
    `res` is the sphere's, and the jobs report each class in its solvent mask (report_class_mask)."""
    if split_merge and helical is not None:
        # (its candidate splits classify a class's segments alone, without the helical symmetry and filament grouping)
        log("[class3d] split_merge: not with helical classes (left out)")
        split_merge = 0
    if split_merge and int(n_classes) >= 3 and loo_folds and rows is None and init_maps is None:
        return _split_merge(dict(locals()), log)
    dev = clf.dev
    box_a, diam = clf.box_a, mask_diameter(clf)       # the 3D sphere (the map's envelope, >= the 2D particle mask)
    n, K = len(idx), int(n_classes)
    idx = torch.as_tensor(idx).long().cpu()
    if rows is None and not copies and len(torch.unique(idx)) < n:
        copies = True           # (a caller's repeated indices: copies of one image)
    rows = torch.arange(n) if rows is None else torch.as_tensor(rows).long().cpu()
    R = len(rows)
    g = torch.Generator().manual_seed(seed + 7)
    if half is None:        # (drawn from g: the generator's later draws - random starts - as before)
        half = fallback_halves(n, particle_key, seed, g)
    elif particle_key is not None:              # (copies of one particle in one half: the first copy's)
        half, n_moved = key_halves(half, particle_key)
        if n_moved:
            log(f"[class3d] {n_moved:,} images put in the half set of the other copies of their particle (the given "
                f"halves had split them)")
    half_r = torch.as_tensor(half).long().cpu()[rows].to(dev)
    NF = int(loo_folds or 0)
    if NF == 1 or NF < 0:
        raise ValueError("loo_folds: 0 (off) or at least 2 folds")
    if min_change is None:      # with folds some particles flip between folds' references every iteration
        min_change = 0.01 if NF else 0.005
    fold_r = None
    if NF:              # every row of one physical image (symmetry copies, repeated indices) in one fold: they share its noise
        key_ = idx if particle_key is None else torch.as_tensor(particle_key).long().cpu()
        if helical is not None and getattr(helical, "filament", None) is not None:
            # (filament segments overlap: a filament's segments share noise, so one fold per filament, as the
            # refinement's helical folds)
            key_ = torch.as_tensor(np.asarray(helical.filament)).long()
        fold_r = fold_of_rows(key_, rows, NF, seed + 29).to(dev)
    host_tok = None                          # loo_folds: the host ledger's reservation of offloaded fold accumulators
    fold_ctx_place = [None]                  # loo_folds: where they are kept (logged when it changes)
    fold_ctx = None                          # loo_folds: what the E-step makes each fold's references from (mstep_loo)
    A, t = A.to(dev).float(), t.to(dev).float()
    ops = symmetry_ops(sym).to(dev)
    X = torch.eye(3, device=dev)[None] if relax_ops is None else relax_ops.to(dev).float()
    S = len(X)
    kal = box_a / res_a
    bf = final_box or clf.bmax
    be = box or min(bf, 2 * int(math.ceil(kal + 6)))
    ph = TWO_PI / box_a
    fy, fx = freqs(be, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    band = (kr >= 1) & (kr <= kal)
    shb = torch.round(kr[band]).long()
    nsh = int(kr.max()) + 2
    fyb = fy[:, None].expand(be, be // 2 + 1)[band]
    fxb = fx[None, :].expand(be, be // 2 + 1)[band]
    hwb = half_plane_weight(fx, band)          # the kx = 0 column counts each frequency and its mate: half weight
    Fb = int(band.sum())
    sph = sphere_mask(be, diam / 2 / (box_a / be), 3.0, dev)
    fsc_m = sph
    if helical is not None:
        from . import helical as hx
        if relax_ops is not None:
            raise ValueError("helical 3D classification: no symmetry expansion (the screw is imposed on every class)")
        sph, fsc_m = hx.helical_masks(be, box_a / be, helical.outer_a, helical.inner_a, helical.z_percentage, dev)
    fm = None if focus is None else rebox(focus, be, dev, values=True).clamp(0, 1)
    rmask = sph if fm is None else fm * sph
    fmask_e = fsc_m if fm is None else fm * fsc_m          # the FSC of the iterations' class maps

    def grow_sphere(maps_, b_=None):
        """The 3D sphere grows to hold these maps' density (abinitio.envelope_diameter; not for helical); b_: the maps'
        box (default be)."""
        nonlocal diam, sph, fsc_m, rmask, fmask_e
        if helical is not None:
            return
        from .abinitio import envelope_diameter
        e_ = max([diam] + [envelope_diameter(x_, box_a / (b_ or be), diam) for x_ in maps_])
        if e_ > diam + 2 * box_a / be:
            log(f"[class3d] the density reaches {e_:.0f} A across: the 3D sphere is {e_:.0f} A (was {diam:.0f} A)")
            diam = e_
            clf.envelope_a = diam
            sph = fsc_m = sphere_mask(be, diam / 2 / (box_a / be), 3.0, dev)
            rmask = sph if fm is None else fm * sph
            fmask_e = fsc_m if fm is None else fm * fsc_m

    def screw(v: Volume, b: int, final: bool = False):
        """The class's screw symmetry imposed on a solved half map (helical); final (the reported halves): with the
        reported maps' in-plane oversampling (helical.SLAB_UP_FINAL; the plain one if the GPU has no room)."""
        if helical is not None:
            v.set_real(hx.symmetrize_reported(v.real(), box_a / b, helical.rise_a, helical.twist_deg, helical.sym,
                                              helical.z_percentage, final=final, log=log, dihedral_axis="find"))

    fil_ = trk_ = None
    if helical is not None and getattr(helical, "filament", None) is not None and helical.class_unit != "segment":
        fil_ = np.asarray(helical.filament)[rows.numpy()]
        trk_ = None if helical.track is None else np.asarray(helical.track, np.float64)[rows.numpy()]

    def unit_ll(ll_):
        """Per-row class evidence of its filament / window (helical), else the row's own."""
        if fil_ is None:
            return ll_
        return hx.filament_class_evidence(ll_, fil_, trk_, helical.class_unit, helical.class_window_a,
                                          helical.class_overlap)
    Vsub = None
    if subtract is not None:
        if fm is None:
            raise ValueError("subtraction needs a focus mask (the consensus outside it is subtracted)")
        Vsub = Volume(be, dev)
        Vsub.set_real(rebox(subtract, be, dev) * (1 - fm) * sph)
    s_best = torch.zeros((R, K), dtype=torch.long, device=dev)   # chosen relax copy per row and class
    if ll_scale is None:        # share of the box inside the particles' soft circular mask (engine._load)
        # (the 3D jobs' images carry the box-edge window and _fetch_align's 1.5 x radius circle instead, a larger
        # share; the factor is the particles' circular mask's)
        B_ = getattr(clf, "B_full", None)
        r_px = clf.radius_a / clf.apix_full if B_ else 0
        ll_scale = min(1.0, math.pi * (r_px + 0.025 * B_) ** 2 / B_ ** 2) if B_ else 1.0
    pad_e = 2
    t0 = time.time()

    def fetch(sl, b, align=False):
        """Spectra and CTFs of rows sl at box b (each particle read once, then repeated for its rows); align: with the
        particle mask (the E-step; reconstructions use the unmasked images)."""
        pr = rows[sl]
        u, inv = torch.unique_consecutive(pr, return_inverse=True)
        j = idx[u]
        x = (clf._fetch_align if align else clf._fetch)(j, dev, b)
        fyy, fxx = freqs(b, dev)
        ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fyy, fxx, box_a, bfactor=has_bfactor(clf.ctf_p))
        inv = inv.to(dev)
        return x[inv], ctf[inv]

    def ins_ops(pad):
        """Operators to insert every image at; None: insert once and resample the accumulators (Volume.symmetrize, pad
        2 only, as refine_particles: an |S| x shorter back-projection)."""
        return None if len(ops) > 1 and pad >= 2 and SYM_RESAMPLE else ops

    def backproject(W, classes, b, kmax, pad, gc, first=False, final=False, solve=True, rows_sel=None, sb=None):
        """Half reconstructions (num / den accumulated, then solved) of these classes from weights W (R, K). solve
        False: the accumulators, not solved. rows_sel: only these rows (index tensor, ascending). sb: the copy of
        each row per class (relax_ops; default the current s_best)."""
        sb = s_best if sb is None else sb
        vols = {k: [Volume(b, dev, pad=pad, grid_correct=gc, spectrum=False) for _ in (0, 1)] for k in classes}
        ops_i = ins_ops(pad)
        fyy, fxx = freqs(b, dev)
        bp = int(max(32, min(2048, 2e8 // (b * (b // 2 + 1) * 8))))
        if first and S > 1:
            bp = max(8, bp // S)
        n_sel = R if rows_sel is None else len(rows_sel)
        for r0 in range(0, n_sel, bp):
            sl = slice(r0, min(R, r0 + bp)) if rows_sel is None else rows_sel[r0:r0 + bp]
            sld = sl if rows_sel is None else sl.to(dev)
            x, ctf = fetch(sl, b)
            tt = t[sld]
            xs = x * torch.exp(1j * ph * (fxx[None, None, :] * tt[:, 0, None, None] + fyy[None, :, None] * tt[:, 1, None, None]))
            xc, c2 = xs * ctf, ctf * ctf
            del x, xs
            hh = half_r[sld]
            for k in classes:
                w = W[sld, k]
                for h in (0, 1):
                    sel = torch.nonzero((hh == h) & (w > 1e-3)).squeeze(1)
                    if not len(sel):
                        continue
                    ww = w[sel][:, None, None]
                    if first and S > 1 and not relax_sum:   # every row at all its related poses, so no copy is
                                                            # favoured at the start
                        Ain = (A[sld][sel][:, None] @ X[None]).reshape(-1, 3, 3)
                        vols[k][h].insert((xc[sel] * ww / S).repeat_interleave(S, 0),
                                          (c2[sel] * ww / S).repeat_interleave(S, 0), Ain, kmax=kmax, ops=ops_i)
                    else:
                        Ain = A[sld][sel] if S == 1 else A[sld][sel] @ X[sb[sld][sel, k]]
                        vols[k][h].insert(xc[sel] * ww, c2[sel] * ww, Ain, kmax=kmax, ops=ops_i)
        if not solve:
            return vols
        for k in classes:
            for v in vols[k]:
                if ops_i is None:
                    v.symmetrize(ops)
                _regularise_solve(v, 0.02)
                v.free_acc()
                screw(v, b, final)
        return vols

    def make_ref(V: Volume, fk, half_set: bool = False, mask=None) -> Volume:
        r = V
        if reg_t is None:
            lowpass(r, res_a, box_a)
        else:
            r.filter_shells(_ssnr_filter(fk, reg_t, half_set))
        _real_space_constraints(r, rmask if mask is None else mask, positive=False, center=False)
        return r

    live_fsc = [None] * K

    def solved(accs, sym_=True):
        """A new solved half map from the sum of accumulators [(acc tensor (G G G/2, 3), already completed, or None,
        sign)] (on any device; not changed)."""
        v = Volume(be, dev, pad=pad_e, grid_correct=False, spectrum=False)
        v._acc()
        for a_, sgn in accs:
            if a_ is not None:
                v.acc.add_(a_.to(dev, non_blocking=True), alpha=sgn)
        if any(sgn < 0 and a_ is not None for a_, sgn in accs):
            # a fold taken out of a class's sums: where (nearly) all of a voxel's weight was the fold's, the float32
            # difference is rounding (weight <= 0, or ~1e-7 / ~1e-7): that voxel holds nothing
            d_ = v.acc[:, 2]
            if DIAG is not None:        # (research) the share of voxels a fold took more weight from than they held
                DIAG.setdefault("fold_negative", []).append(
                    float((d_ < -1e-3 * float(d_.abs().max().clamp_min(1e-30))).float().mean()))
            v.acc[d_ <= 1e-5 * float(d_.abs().max().clamp_min(1e-30))] = 0
        v._open = False
        if sym_ and ins_ops(pad_e) is None:
            v.symmetrize(ops)
        _regularise_solve(v, 0.02)
        v.free_acc()
        screw(v, be)
        return v

    def acc_of(vol: Volume):
        """A back-projection volume's accumulator tensor, completed (None: nothing inserted)."""
        if vol.acc is None:
            return None
        vol._finish()
        return vol.acc

    def mstep_loo(W, first=False):
        """mstep with loo_folds and / or diff_filter. Classes in groups that fit the GPU (as mstep); what the E-step
        needs later - each class's accumulators (loo_folds) and solved halves - is kept on the GPU when it fits in 0.85
        of the free memory with a fold's references being made (fold_refs_of: per class two spectra without the fold,
        lo_ft, and two references, rf), else in host memory (reserved in the host ledger, lo_ft included). Returns the references of the whole
        set (the live view, the noise pass; diff_filter: mean + filtered difference) and keeps in fold_ctx what the
        E-step makes each fold's references from (fold_refs_of)."""
        nonlocal fold_ctx, host_tok
        from . import hostmem
        refs, res = [None] * K, [float("nan")] * K
        Kl = list(range(K))
        fold_ctx = None
        G3 = float(pad_e * be) ** 3
        acc_b, ft_b = 6.0 * G3, 8.0 * G3
        keep_b = 2 * K * ((acc_b if NF else 0.0) + ft_b) + 2 * ft_b
        fold_b = 2 * K * ft_b if NF else 0.0        # fold_refs_of: lo_ft (where the store is) and rf (on the GPU)
        on_gpu = (not gpu.is_gpu(dev)) or keep_b + 2 * fold_b + 2 * (3 * acc_b + 3 * ft_b) < 0.85 * _free(dev)
        if FOLD_STORE in ("gpu", "host"):     # (tests: force one place)
            on_gpu = FOLD_STORE == "gpu"
        if host_tok is not None:
            hostmem.release(host_tok)
            host_tok = None
        if not on_gpu:
            host_tok = hostmem.reserve(keep_b + fold_b, "Class3D fold accumulators")
            _HOST.toks.append(host_tok)
        if fold_ctx_place[0] != on_gpu:
            fold_ctx_place[0] = on_gpu
            log(f"[class3d] the classes' accumulators ({keep_b / 1e9:.1f} GB) are kept "
                f"{'on the GPU' if on_gpu else 'in host memory: they do not fit the GPU (slower)'}")

        def put(t):
            if on_gpu:
                return t
            try:                # page-locked: the copies back to the GPU, once per fold, at full speed
                h_ = torch.empty(t.shape, dtype=t.dtype, pin_memory=True)
            except RuntimeError:
                h_ = torch.empty(t.shape, dtype=t.dtype)
            return h_.copy_(t)

        def get(t):
            return t.to(dev, non_blocking=True)
        pw = torch.stack([(W * (half_r == h)[:, None].float()).sum(0) for h in (0, 1)])           # (2, K)
        pw = (pw / pw.sum(1, keepdim=True).clamp_min(1e-12)).tolist()
        accs_s, hv_s, fks = {}, {}, {}
        Mh = [None, None]
        per = 2 * acc_b + 3 * ft_b
        for grp in _groups(K, per, 0.5 * _free(dev)):
            accs = backproject(W, grp, be, be / 2 - 1, pad_e, False, first, solve=False)
            for k in grp:
                a_k = [acc_of(accs[k][h]) for h in (0, 1)]
                hv_k = [solved([(a_k[h], 1.0)]) for h in (0, 1)]
                r0_, r1_ = hv_k[0].real(), hv_k[1].real()
                if float(W[:, k].sum()) >= 1:
                    grow_sphere([(r0_ + r1_) * 0.5])
                fk = fsc_maps(r0_ * fmask_e, r1_ * fmask_e)
                fks[k] = fk
                live_fsc[k] = fk
                if float(W[:, k].sum()) >= 1:
                    res[k] = resolution_from_fsc(fk, box_a, rule="first_below")
                del r0_, r1_
                if diff_filter:
                    for h in (0, 1):
                        Mh[h] = pw[h][k] * hv_k[h].ft if Mh[h] is None else Mh[h] + pw[h][k] * hv_k[h].ft
                if NF:
                    accs_s[k] = [None if a_ is None else put(a_) for a_ in a_k]
                hv_s[k] = [put(v.ft) for v in hv_k]
                accs[k] = None
                del a_k, hv_k
            del accs
        wk, filt_m = {}, None
        if diff_filter:
            Mr = [Volume(be, dev, ft=Mh[h]).real() for h in (0, 1)]
            filt_m = _ssnr_filter(fsc_maps(Mr[0] * fmask_e, Mr[1] * fmask_e), reg_t if reg_t is not None else 1.0)
            for k in Kl:
                r0_, r1_ = (Volume(be, dev, ft=get(hv_s[k][h])).real() for h in (0, 1))
                fd = fsc_maps((r0_ - Mr[0]) * fmask_e, (r1_ - Mr[1]) * fmask_e).nan_to_num(0).clamp(0, 0.999)
                sn = 2 * fd / (1 - fd)
                wk[k] = diff_t * sn / (1 + diff_t * sn)
                del r0_, r1_
            del Mr

        empty_ = {k: float(W[:, k].sum()) < 1 for k in Kl}

        def compose(avg_ft, mean_ft, k):
            if not diff_filter:
                return make_ref(Volume(be, dev, ft=avg_ft), fks[k])
            if empty_[k]:   # (an empty class: no reference - not the filtered mean less a difference from nothing)
                return Volume(be, dev, ft=torch.zeros_like(avg_ft))
            V = Volume(be, dev, ft=mean_ft.clone())
            V.filter_shells(filt_m)
            D = Volume(be, dev, ft=avg_ft - mean_ft)
            D.filter_shells(wk[k])
            R_ = Volume(be, dev, ft=V.ft + D.ft)
            del V, D
            _real_space_constraints(R_, rmask, positive=False, center=False)
            return R_
        mean_all = 0.5 * (Mh[0] + Mh[1]) if diff_filter else None
        for k in Kl:
            r_ = compose(0.5 * (get(hv_s[k][0]) + get(hv_s[k][1])), mean_all, k)
            refs[k] = [r_, r_]
        del mean_all
        if NF:
            # (sb: the copies the accumulators were made at - the E-steps move s_best before a fold is taken out)
            fold_ctx = dict(W=W.clone(), sb=s_best.clone() if S > 1 else None, first=first, accs=accs_s, hv=hv_s, pw=pw, compose=compose, put=put, get=get,
                            Mh=[put(m) for m in Mh] if diff_filter else None, per=3 * acc_b + 3 * ft_b)
        del Mh
        return refs, res

    def fold_refs_of(f, sel):
        """loo_folds: per class [reference for the rows of half 0, of half 1] of fold f (rows sel): each half's map
        without the fold's particles averaged with the other half's whole map (diff_filter: the mean and the class's
        filtered difference of those maps). Classes in groups that fit the GPU."""
        c = fold_ctx
        Kl = list(range(K))
        lo_ft, mean_num = {}, [None, None]
        for grp in _groups(K, c["per"], 0.5 * _free(dev)):
            out_ = backproject(c["W"], grp, be, be / 2 - 1, pad_e, False, c["first"], solve=False, rows_sel=sel,
                               sb=c["sb"])
            for k in grp:
                for h in (0, 1):
                    v = solved([(c["accs"][k][h], 1.0), (acc_of(out_[k][h]), -1.0)])
                    if diff_filter:
                        t_ = c["pw"][h][k] * v.ft
                        mean_num[h] = t_ if mean_num[h] is None else mean_num[h] + t_
                        del t_
                    lo_ft[k, h] = c["put"](v.ft)
                    del v
                out_[k] = None
            del out_
        rf = {k: [None, None] for k in Kl}
        for h in (0, 1):
            mean_f = 0.5 * (mean_num[h] + c["get"](c["Mh"][1 - h])) if diff_filter else None
            mean_num[h] = None
            for k in Kl:
                rf[k][h] = c["compose"](0.5 * (c["get"](lo_ft[k, h]) + c["get"](c["hv"][k][1 - h])), mean_f, k)
                lo_ft[k, h] = None
            del mean_f
        return rf

    def mstep(W, first=False):
        """References per class [for rows of half 0, for rows of half 1] at box be, and per-class resolution. With
        cross_half each row is compared with the other half's reconstruction: a particle is never compared with a
        reference it is part of (its own noise there pulls it into the class it is already in)."""
        if diff_filter or NF:
            return mstep_loo(W, first)
        refs, res = [None] * K, [float("nan")] * K
        per = 2 * 160 * (pad_e * be) ** 3 / 8 + 2 * 64 * (pad_e * be) ** 3 / 8
        for grp in _groups(K, per, 0.5 * _free(dev)):
            vols = backproject(W, grp, be, be / 2 - 1, pad_e, False, first)
            for k in grp:
                h0, h1 = vols[k]
                r0_, r1_ = h0.real(), h1.real()
                if float(W[:, k].sum()) >= 1:     # the sphere holds every class's density (any start)
                    grow_sphere([(r0_ + r1_) * 0.5])
                fk = fsc_maps(r0_ * fmask_e, r1_ * fmask_e)
                del r0_, r1_
                live_fsc[k] = fk                    # (the dashboard's live FSC per class)
                if float(W[:, k].sum()) >= 1:
                    res[k] = resolution_from_fsc(fk, box_a, rule="first_below")    # (alignment control)
                if cross_half:
                    refs[k] = [make_ref(Volume(be, dev, ft=h1.ft), fk, True), make_ref(Volume(be, dev, ft=h0.ft), fk, True)]
                else:
                    r_ = make_ref(Volume(be, dev, ft=0.5 * (h0.ft + h1.ft)), fk)
                    refs[k] = [r_, r_]
                vols[k] = None
            del vols
        return refs, res

    def variability_labels(n_comp: int, n_base: int, n_it: int = 10) -> torch.Tensor:
        """Starting labels from the main directions of variability: every row's residual against the consensus
        (scaled per row), r_i = x_i - s_i CTF P_C, and components D found one at a time by a power iteration on the
        debiased covariance of the whitened residuals (power: the second-moment operator without its diagonal,
        scaled per shell by the sampling density; Katsevich et al. 2015, Anden & Singer 2018), every particle at
        once. Each row's coefficient on a finished component is computed once, by least squares; the coefficients
        are clustered (a Gaussian mixture or k-means, K clusters). A mixture whose classes differ by little signal is found from the
        difference all particles share, where EM from random subsets has to amplify noise first: 30/70 mixture at
        noise 5, 3 seeds: 0.54-0.85 from random subsets, see tests/test_class3d.py. The residuals are computed once
        (band only, fp16) and deflated by each component as it is found, so the images are read twice whatever
        n_comp and n_it. The first n_base components are always clustered; the others (to n_comp) only when their
        coefficients are skewed (variability_components)."""
        # var_res_a coarser than res_a: the components see the frequencies to var_res_a only, so the start works at
        # its own small box (Nyquist just beyond var_res_a, as be is for res_a): the same frequencies on the same
        # Fourier grid (a volume's grid step is 1 / (pad box_a) at any box), only the real-space masks are sampled
        # coarser.
        kv = box_a / float(var_res_a) if (var_res_a and var_res_a > res_a) else kal
        small = bool(var_res_a and var_res_a > res_a and kv >= 2)     # (else the E-step box, unchanged)
        bv = min(be, 2 * int(math.ceil(kv + 6))) if small else be
        if bv == be:
            fy_, fx_, band_, shb_, fyb_, fxb_, hwb_, Fb_ = fy, fx, band, shb, fyb, fxb, hwb, Fb
        else:
            fy_, fx_ = freqs(bv, dev)
            kr_ = torch.sqrt(fy_[:, None] ** 2 + fx_[None, :] ** 2)
            band_ = (kr_ >= 1) & (kr_ <= kal) & (torch.round(kr_) <= kv)    # (= the vband below: only these count)
            shb_ = torch.round(kr_[band_]).long()
            fyb_ = fy_[:, None].expand(bv, bv // 2 + 1)[band_]
            fxb_ = fx_[None, :].expand(bv, bv // 2 + 1)[band_]
            hwb_ = half_plane_weight(fx_, band_)
            Fb_ = int(band_.sum())

        def shape_v():
            """The particle's (sphere or helical cylinder) masks at the start's box (be's edge in A)."""
            if helical is not None:
                return hx.helical_masks(bv, box_a / bv, helical.outer_a, helical.inner_a, helical.z_percentage, dev)
            sv = sphere_mask(bv, diam / 2 / (box_a / bv), 3.0 * bv / be, dev)
            return sv, sv

        def masks_v():
            """The real-space masks at the start's box: (rmask, fmask_e) (be's own when bv == be)."""
            if bv == be:
                return rmask, fmask_e
            sv, fv = shape_v()
            if fm is None:
                return sv, fv
            fmv = rebox(focus, bv, dev, values=True).clamp(0, 1)
            return fmv * sv, fmv * fv
        Wc = torch.ones((R, 1), device=dev)
        vols = backproject(Wc, [0], bv, bv / 2 - 1, pad_e, False)
        h0, h1 = vols[0]
        grow_sphere([(h0.real() + h1.real()) * 0.5], bv)
        rmask_v, fmask_v = masks_v()
        fk = fsc_maps(h0.real() * fmask_v, h1.real() * fmask_v)
        C = make_ref(Volume(bv, dev, ft=0.5 * (h0.ft + h1.ft)), fk, mask=rmask_v)
        del vols, h0, h1
        Cr = C.real()
        Vsub_ = Vsub
        if Vsub is not None and bv != be:
            Vsub_ = Volume(bv, dev)
            Vsub_.set_real(rebox(subtract, bv, dev) * (1 - rebox(focus, bv, dev, values=True).clamp(0, 1)) *
                           shape_v()[0])
        filt = _ssnr_filter(fk, 1.0)               # Wiener: a component cannot be finer than the consensus
        gD = torch.Generator().manual_seed(seed + 13)
        comps, coef = [], torch.zeros((R, n_comp), device=dev)
        prec = torch.ones((R, n_comp), device=dev)
        bp = int(max(32, min(2048, 2e8 // (bv * (bv // 2 + 1) * 8))))
        band_flat = torch.nonzero(band_.reshape(-1)).squeeze(1)
        kins = min(bv / 2 - 1, kal + 2)

        def consensus_residual(sl, isig):
            """Rows sl against the consensus at their poses (scale s_i fitted with weights isig): band only."""
            x, ctf = fetch(sl, bv, align=True)
            tt = t[sl]
            ce = ctf[:, band_] * torch.exp(-1j * ph * (fxb_ * tt[:, 0, None] + fyb_ * tt[:, 1, None]))
            xs = x[:, band_]
            del x, ctf
            if Vsub_ is not None:
                xs = xs - Vsub_.project(A[sl], band_) * ce
            m0 = C.project(A[sl], band_) * ce
            s_ = (xs.conj() * m0).real.mul(isig).sum(1) / (m0.abs() ** 2 * isig).sum(1).clamp_min(1e-20)
            return xs - s_[:, None] * m0

        ctf_keep = []                              # every row's CTF at bv, kept on the GPU when it fits (ctf_rows)

        def ctf_rows(sl):
            tt = t[sl]
            if ctf_keep:
                ctf = ctf_keep[0][sl]
            else:
                j = idx[rows[sl]]
                ctf = ctf_2d(clf.ctf_p[j].to(dev), clf.optics, fy_, fx_, box_a, bfactor=has_bfactor(clf.ctf_p))
            e_t = torch.exp(-1j * ph * (fxb_ * tt[:, 0, None] + fyb_ * tt[:, 1, None]))
            return ctf, ctf[:, band_], e_t

        # noise spectrum from the consensus residuals
        rp, rc = torch.zeros(nsh, device=dev), torch.zeros(nsh, device=dev)
        ones = torch.ones(Fb_, device=dev)
        for r0 in range(0, R, bp):
            r = consensus_residual(slice(r0, min(R, r0 + bp)), ones)
            rp.index_add_(0, shb_, (r.abs() ** 2).sum(0))
            rc.index_add_(0, shb_, torch.full_like(shb_, len(r), dtype=torch.float32))
        isig = 1.0 / (rp / rc.clamp_min(1)).clamp_min(1e-20)[shb_]
        vband = None
        if var_res_a and var_res_a > res_a:      # the components from the frequencies to var_res_a only
            vband = (shb_ <= box_a / float(var_res_a)).float()
            isig = isig * vband
            kins = min(kins, box_a / float(var_res_a) + 2)
            log(f"[class3d] variability components from the frequencies to {var_res_a:g} A (E-step to {res_a:g} A)")
        # every row's residual at these weights, kept for all the passes below (fp16, band only: on the GPU when it
        # fits, else pinned host memory) and deflated by each component once it is found - the images are read twice,
        # not 1 + n_comp (n_it + 1) times, and the consensus and earlier components are not projected again; the
        # cost left is the n_comp x n_it insertions.
        on_gpu = gpu.is_gpu(dev) and R * Fb_ * 4 < 0.25 * _free(dev)
        store = torch.empty((R, Fb_, 2), dtype=torch.float16, device=dev if on_gpu else "cpu",
                            pin_memory=gpu.is_gpu(dev) and not on_gpu)
        sc = None                                   # fp16 scale: rms of the first batch's residuals -> 1
        for r0 in range(0, R, bp):
            sl = slice(r0, min(R, r0 + bp))
            r = consensus_residual(sl, isig)
            if sc is None:
                sc = 1.0 / max(float((r.abs() ** 2).mean().sqrt()), 1e-30)
            store[sl].copy_(torch.view_as_real(r * sc).half())
        del r
        # the CTFs of the n_comp x n_it passes below: made once (the same numbers; e10076 80.5k rows at box 54: 0.5 GB)
        if gpu.is_gpu(dev) and R * bv * (bv // 2 + 1) * 4 < 0.15 * _free(dev):
            ck = torch.empty((R, bv, bv // 2 + 1), device=dev)
            for r0 in range(0, R, bp):
                ck[r0:r0 + bp] = ctf_rows(slice(r0, min(R, r0 + bp)))[0]
            ctf_keep.append(ck)
            del ck

        def residual(sl):
            return torch.view_as_complex(store[sl].to(dev, non_blocking=True).float()) / sc

        def power(c, Dr, n_pass, final):
            """n_pass passes of the power iteration for component c from direction Dr on the covariance of the
            whitened residuals, each frequency's real and imaginary parts two coordinates (w = 1 / sigma^2, h the
            half-plane weight): with u_i = sum h w Re(r_i^* M_i) (M_i = CTF P D) each pass applies the debiased
            second-moment operator sum_i P^T CTF w (u_i r_i - w (Re(r_i)^2 Re(M_i) + j Im(r_i)^2 Im(M_i))) (the
            diagonal left out: white noise has no off-diagonal second moment; insertion weighs the kx = 0 column by
            h) and scales the result by one number per shell, the shell's mean sampling weight
            (shell_scaled_solve: no per-voxel division, no per-row coefficient inside the iteration). Without its
            diagonal the operator is indefinite: when a pass's result points against its direction (a negative
            Rayleigh quotient) the iteration is shifted by the result's size, which keeps it from settling on a
            direction of negative variance (not a guarantee of the largest positive eigenvalue: the shift comes
            before the next pass's mask and filter). final: the last pass computes every row's coefficient on the
            finished direction once (least squares on the fixed component), its precision, and deflates the
            residuals. Returns the last pass's direction, the next direction and the Rayleigh quotient of the
            debiased operator along it (the variance along the direction beyond the noise)."""
            D, lam, shift = None, 0.0, 0.0
            for it_ in range(n_pass):
                # project out the consensus and earlier components, unit norm, smooth like the consensus
                V = Volume(bv, dev)
                V.set_real(Dr * rmask_v)
                V.filter_shells(filt)
                Dr = V.real() * rmask_v
                for Q in [Cr] + comps:
                    Dr = Dr - (Dr * Q).sum() / (Q * Q).sum().clamp_min(1e-30) * Q
                Dr = Dr / Dr.norm().clamp_min(1e-30)
                D = Volume(bv, dev)
                D.set_real(Dr)
                acc = Volume(bv, dev)
                last = final and it_ == n_pass - 1
                lam_t = torch.zeros((), device=dev)
                for r0 in range(0, R, bp):
                    sl = slice(r0, min(R, r0 + bp))
                    r = residual(sl)
                    ctf, cb, e_t = ctf_rows(sl)
                    M = D.project(A[sl], band_) * (cb * e_t)
                    wh = isig * hwb_
                    m2 = (M.abs() ** 2 * wh).sum(1)
                    u = (r.conj() * M).real.mul(wh).sum(1)            # <r_i, CTF P D> / sigma^2
                    # the diagonal of the real second moments: Re(r)^2 Re(M) + j Im(r)^2 Im(M)
                    dg = torch.complex(r.real ** 2 * M.real, r.imag ** 2 * M.imag)
                    lam_t += (u * u - (r.real ** 2 * M.real ** 2 + r.imag ** 2 * M.imag ** 2).mul(
                        isig * wh).sum(1)).sum()
                    if last:
                        ci = u / m2.clamp_min(1e-20)  # the row's coefficient on the finished component, once
                        coef[sl, c] = ci
                        # precision of the coefficient: the masked images hold ll_scale of their coefficients
                        # independently; the half plane counts each frequency with its mate (hwb)
                        prec[sl, c] = 2 * ll_scale * (M.abs() ** 2 * isig * hwb_).sum(1)
                        if c + 1 < n_comp:           # the residual of the next components: this one taken out
                            store[sl].copy_(torch.view_as_real((r - ci[:, None] * M) * sc).half())
                        continue
                    xf = torch.zeros((len(r), bv * (bv // 2 + 1)), dtype=torch.complex64, device=dev)
                    xf[:, band_flat] = cb * e_t.conj() * isig * (u[:, None] * r - isig * dg)
                    acc.insert(xf.view(len(r), bv, bv // 2 + 1), ctf * ctf, A[sl], kmax=kins, ops=ins_ops(acc.pad))
                lam = float(lam_t)
                if not last:
                    if ins_ops(acc.pad) is None:
                        acc.symmetrize(ops)
                    shell_scaled_solve(acc)
                    acc.free_acc()
                    screw(acc, bv)
                    Dn = D.real()
                    y = acc.real()
                    dd = (Dn * Dn).sum().clamp_min(1e-30)
                    if float((Dn * y).sum()) < 0:     # toward a negative eigenvalue: shift by the result's size
                        shift = max(shift, 1.1 * float(y.norm() / dd.sqrt()))
                    Dr = y + shift * Dn
                del acc
            return D, Dr, lam

        n_probe = max(1, min(var_probe, n_it))
        for c in range(n_comp):
            # several random starts, each a few passes, the one along which the residuals vary most goes on: one
            # power iteration from one random start can stay off the main direction for all n_it passes
            starts = []
            for s_ in range(max(1, var_starts)):
                Dr0 = torch.randn((be,) * 3, generator=gD).to(dev)
                if bv != be:            # (the same random start as at be, its frequencies to bv's Nyquist)
                    Dr0 = rebox(Dr0, bv, dev)
                starts.append(power(c, Dr0, n_probe, False)[1:])
            lams = [l_ for _, l_ in starts]
            Dr = starts[int(np.argmax(lams))][0]
            del starts
            D, _, lam = power(c, Dr, n_it - n_probe + 1, True)
            if len(lams) > 1:
                log(f"[class3d] variability component {c + 1}: {len(lams)} starts, variance beyond the noise after {n_probe} "
                    f"passes " + " / ".join(f"{l_:.4g}" for l_ in lams) + f" -> {lam:.4g}")
            comps.append(D.real())              # (real maps: only these are used, by the Gram-Schmidt step)
            sd = float(coef[:, c].std())
            log(f"[class3d] variability component {c + 1}: coefficient spread {sd:.3g} ({since(t0):.1f}s)")
        del store, ctf_keep                         # (free the GPU before the clustering)
        if n_comp > n_base:
            # the components past the first n_base are clustered only when their coefficients are skewed: a state
            # held by few particles puts its rows on one side of the coefficients' centre, while a direction without a
            # state is close to symmetric. A screen, not a test: sqrt(6 / R) is the standard error for coefficients of
            # one variance, and each row's has its own noise (CTF, view), so some components without a state pass it
            # (on real data most of them: variability_components)
            cz = coef - coef.mean(0)
            sk = (cz ** 3).mean(0) / (cz ** 2).mean(0).clamp_min(1e-30) ** 1.5 / math.sqrt(6.0 / R)
            keep = list(range(n_base)) + [c for c in range(n_base, n_comp) if abs(float(sk[c])) > VAR_SKEW_Z]
            log(f"[class3d] variability components clustered: {len(keep)} of {n_comp} (skewness / its standard "
                f"error " + " ".join(f"{float(v):.1f}" for v in sk) + f"; past the first {n_base}: above "
                f"{VAR_SKEW_Z:g})")
            coef, prec = coef[:, keep].contiguous(), prec[:, keep].contiguous()
        sd_ = coef.std(0).clamp_min(1e-12)
        Z = coef / sd_
        classify.last_components = dict(coef=coef.cpu(), prec=prec.cpu())             # (diagnostics, tests)
        if start_cluster == "kmeans":
            lab, best_cen = kmeans_starts(Z, K, seed + 17, log=log)
        else:
            keep_ = mixture_starts.keep_q
            mixture_starts.keep_q = keep_ or bool(start_core)
            try:
                lab, best_cen, info = mixture_starts(Z, 1.0 / (prec * sd_ ** 2).clamp_min(1e-12), K, seed + 17, log=log)
            finally:
                mixture_starts.keep_q = keep_
            classify.last_components.update(mixture=info)
        out_ = reseed_small(Z, lab, best_cen, half_r, log=log)
        if start_core and start_cluster != "kmeans":
            # the first references from each class's core only: rows whose mixture posterior of their class is below
            # start_core (and that reseed_small did not move) stay out of the first reconstruction
            q_ = mixture_starts.last_q.to(out_.device)
            conf = q_.gather(1, out_[:, None]).squeeze(1)
            core = (conf >= float(start_core)) | (out_ != lab)
            # a class whose core is too small for a first reconstruction (START_CORE_MIN) starts from all its rows:
            # with more classes than states the spare classes' posteriors are spread and their cores empty, and from
            # empty references every particle would go to the one class that had a core
            n_min = max(START_CORE_MIN[0], int(math.ceil(START_CORE_MIN[1] * R)))
            n_core = torch.bincount(out_[core], minlength=K)
            small = (n_core < n_min)[out_]
            start_w[0] = (core | small).float()
            classify.last_start_weights = start_w[0].cpu()       # (diagnostics, tests)
        return out_

    # ---- starting references
    if anneal is None:
        anneal = z0 is None and (init_maps is not None or init != "variability" or (S > 1 and not relax_sum))
    start_w = [None]                    # start_core: per row 1 / 0, in / out of the first reconstruction
    if init_maps is None and z0 is None and init == "variability" and K > 1 and (S == 1 or relax_sum):
        # symmetry copies as rows (sym_expand, SymExpand poses) or as images (copies): the first min(K - 1, 4)
        # components only. A copy shares
        # its image's noise with the particle's other copies, so the skewness screen over rows passes components
        # without a state, and the later components moved the copies' start (D2 test bed, mask + subtract +
        # sym_expand, 3 seeds: o50 0.149 -> 0.131, h15 0.604 -> 0.560 with them; o20 / d10 -0.005)
        nc_, nb_ = variability_components(K)
        z0 = variability_labels(nc_ if R == n and not copies else nb_, nb_)
        log(f"[class3d] starting labels from the variability components: {torch.bincount(z0, minlength=K).tolist()}")
        if start_w[0] is not None:
            core_n = torch.bincount(z0[start_w[0] > 0], minlength=K).tolist()
            log(f"[class3d] first references from the classes' cores (mixture posterior >= {float(start_core):g}; a "
                f"class with a core under {max(START_CORE_MIN[0], int(math.ceil(START_CORE_MIN[1] * R)))} from all its "
                f"rows): {core_n}")
    if init_maps is not None:
        grow_sphere([rebox(init_maps[0], be, dev)])
        refs = []
        for k in range(K):
            m = rebox(init_maps[k], be, dev)
            if init_noise > 0:
                nz = torch.randn(m.shape, generator=g).to(dev)
                Vn = Volume(be, dev)
                Vn.set_real(nz)
                lowpass(Vn, res_a, box_a)
                nz = Vn.real()
                sd_m = float((m * sph)[sph > 0.5].std())
                m = m + init_noise * sd_m / max(float(nz[sph > 0.5].std()), 1e-12) * nz
            r = Volume(be, dev)
            r.set_real(m)
            if init_lowpass:
                lowpass(r, res_a, box_a)
            _real_space_constraints(r, rmask, positive=False, center=False)
            refs.append([r, r])
        z_cur = torch.zeros(R, dtype=torch.long, device=dev)
        res = [float("nan")] * K
        W = torch.full((R, K), 1.0 / K, device=dev)
    else:
        z_cur = (torch.randperm(R, generator=g) % K if z0 is None else torch.as_tensor(z0).long().cpu()).to(dev)
        W = F.one_hot(z_cur, K).float()
        if start_w[0] is not None:
            W = W * start_w[0].to(dev)[:, None]
        refs, res = mstep(W, first=True)
    pi = torch.full((K,), 1.0 / K, device=dev)
    if pi_from_z0 and z0 is not None and init_maps is None:   # (a partition scored as it is: its own shares as the
        pi = torch.bincount(z_cur, minlength=K).float() / max(R, 1) + 1e-4 / K     # prior from the first E-step)
        pi = pi / pi.sum()
    log(f"[class3d] {R:,} {'rows' if R != n else 'particles'}, {K} classes, E-step to {res_a:.2f} A "
        f"(box {be}, final box {bf}), {'soft' if soft else 'hard'}, T {reg_t if reg_t is not None else '-'}"
        + (", focus mask" if fm is not None else "") + (", signal subtraction" if Vsub is not None else "")
        + (f", {sym}" if sym.upper() != "C1" else "") + f" ({since(t0):.1f}s)")

    def estep(refs, sigma2):
        """Log-likelihoods (R, K), best copy per class, residual power per shell of the best class, fit. loo_folds:
        the rows fold by fold, each against its fold's references (fold_refs_of)."""
        isig = ((1.0 / sigma2[shb]) if sigma2 is not None else torch.ones(Fb, device=dev)) * hwb
        ll = torch.empty((R, K), device=dev)
        fit = torch.empty(R, device=dev)
        rp = torch.zeros(nsh, device=dev)
        rc = torch.zeros(nsh, device=dev)
        per_row = S * Fb * 8 * (6 + (Vsub is not None))
        B = int(max(16, min(8192, 0.25 * _free(dev) / per_row)))
        if S > 1 and relax_sum:         # (relax_sym: the budget bounds the batch; no row of S copies past it)
            B = int(min(8192, 0.25 * _free(dev) // per_row))
            if B < 1:
                raise ValueError(f"relaxed symmetry: one particle at its {S} symmetry copies needs "
                                 f"{per_row / 1e9:.2f} GB in the E-step, more than a quarter of the GPU's free memory: "
                                 f"use a coarser res_a or a smaller group")

        def run_rows(rsel, refs_):
            n_sel = R if rsel is None else len(rsel)
            for r0 in range(0, n_sel, B):
                sl = slice(r0, min(R, r0 + B)) if rsel is None else rsel[r0:r0 + B]
                sld = sl if rsel is None else sl.to(dev)
                nb = (sl.stop - sl.start) if rsel is None else len(sl)
                x, ctf = fetch(sl, be, align=estep_mask)
                x, ctf = x[:, band], ctf[:, band]
                tt = t[sld]
                ce = ctf * torch.exp(-1j * ph * (fxb * tt[:, 0, None] + fyb * tt[:, 1, None]))     # (nb, F)
                As = A[sld] if S == 1 else (A[sld][:, None] @ X[None]).reshape(-1, 3, 3)
                xs = x[:, None].expand(nb, S, Fb)
                if Vsub is not None:
                    xs = xs - Vsub.project(As, band).reshape(nb, S, Fb) * ce[:, None]
                best = torch.full((nb,), -float("inf"), device=dev)
                best_m = torch.zeros((nb, Fb), dtype=torch.complex64, device=dev)
                best_x = torch.zeros((nb, Fb), dtype=torch.complex64, device=dev)
                ar = torch.arange(nb, device=dev)
                hb = half_r[sld]
                by_half = [torch.nonzero(hb == h).squeeze(1) for h in (0, 1)]
                def proj_k(k):
                    mdl = torch.empty((nb, S, Fb), dtype=torch.complex64, device=dev)
                    for h in (0, 1):
                        if len(by_half[h]):
                            mdl[by_half[h]] = refs_[k][h].project(As.reshape(nb, S, 3, 3)[by_half[h]].reshape(-1, 3, 3),
                                                                  band).reshape(-1, S, Fb)
                    return mdl * ce[:, None]
                a_sh = None
                if SCALE_FIT == "shared" and sigma2 is not None:   # (research) one scale per row (and copy) for
                    num = torch.zeros((nb, S), device=dev)          # every class: its least-squares scale on the
                    den = torch.zeros((nb, S), device=dev)          # classes' prior-weighted references
                    for k in range(K):
                        m_ = proj_k(k)
                        num += float(pi[k]) * ((m_.conj() * xs).real * isig).sum(-1)
                        den += float(pi[k]) * (m_.abs() ** 2 * isig).sum(-1)
                        del m_
                    a_sh = (num / den.clamp_min(1e-12)).clamp_min(0)
                    if DIAG is not None:
                        rows_ = torch.arange(sl.start, sl.stop) if rsel is None else sl.cpu()
                        DIAG.setdefault("scale", torch.zeros(R))[rows_] = a_sh[:, 0].float().cpu()
                for k in range(K):
                    mdl = proj_k(k)
                    if a_sh is not None:
                        mdl = mdl * a_sh[..., None]
                    if SCALE_FIT is True or DIAG is not None:
                        cr_ = ((mdl.conj() * xs).real * isig).sum(-1)                  # (nb, S) cross term
                        pw_ = (mdl.abs() ** 2 * isig).sum(-1)                          # the reference's power
                        xx_ = (xs.abs() ** 2 * isig).sum(-1)
                    if SCALE_FIT is True:   # (research) each particle's best scale per class: power no longer penalised
                        a_ = (cr_ / pw_.clamp_min(1e-12)).clamp_min(0)
                        d2 = xx_ - 2 * a_ * cr_ + a_ * a_ * pw_
                    else:
                        d2 = ((xs - mdl).abs() ** 2 * isig).sum(-1)                    # (nb, S)
                    v, s = copies_loglik(-ll_scale * d2, relax_sum)
                    ll[sld, k] = v
                    if DIAG is not None and sigma2 is not None:   # (research) the terms at the best copy
                        rows_ = torch.arange(sl.start, sl.stop) if rsel is None else sl.cpu()
                        for nm_, t_ in (("cross", cr_), ("power", pw_), ("self", xx_)):
                            DIAG.setdefault(nm_, torch.zeros((R, K)))[rows_, k] = t_[ar, s].float().cpu()
                    s_best[sld, k] = s
                    score = v + torch.log(pi[k]) if priors else v
                    upd = score > best
                    if sigma2 is None:                  # noise pass: the residual against the current class
                        upd = z_cur[sld] == k
                    best[upd] = score[upd]
                    best_m[upd] = mdl[ar[upd], s[upd]]
                    best_x[upd] = xs[ar[upd], s[upd]]
                    del mdl, d2
                r2 = (best_x - best_m).abs() ** 2
                rp.index_add_(0, shb, r2.sum(0))
                rc.index_add_(0, shb, torch.full_like(shb, nb, dtype=torch.float32))
                fit[sld] = ((best_x.conj() * best_m).real.sum(1)
                            / ((best_x.abs() ** 2).sum(1).sqrt() * (best_m.abs() ** 2).sum(1).sqrt()).clamp_min(1e-12))
                del x, ctf, ce, xs, best_m, best_x, r2
        if fold_ctx is not None and sigma2 is not None:
            fr_cpu = fold_r.cpu()
            for f in range(NF):
                sel = torch.nonzero(fr_cpu == f).squeeze(1)
                if len(sel):
                    rf = fold_refs_of(f, sel)
                    run_rows(sel, rf)
                    del rf
        else:
            run_rows(None, refs)
        s2 = torch.where(rc > 0, rp / rc.clamp_min(1), torch.zeros_like(rp))
        s2[rc == 0] = s2[rc > 0][-1] if (rc > 0).any() else 1.0
        return ll, fit, s2.clamp_min(1e-20)

    hold_r = None
    if hold is not None:
        if z0 is None or soft or R != n or init_maps is not None:
            raise ValueError("hold needs starting labels z0, hard classes and one row per particle")
        hold_r = torch.as_tensor(hold).bool().to(dev)
    # ---- noise from the starting references (no assignment yet)
    _, _, sigma2 = estep(refs, None)
    history = []
    T0, T, converged, it = None, 1.0, False, 0
    z_prev = c_prev = None
    fit = torch.zeros(R, device=dev)
    ll = torch.zeros((R, K), device=dev)
    for it in range(1, n_iter + 1):
        s2_used = sigma2
        ll, fit, sigma2 = estep(refs, sigma2)
        ll = unit_ll(ll)
        lp = ll + (torch.log(pi)[None] if priors else -math.log(K))     # (equal priors 1 / K: cv_loglik comparable)
        if T0 is None:
            top2 = ll.topk(2, dim=1).values if K > 1 else torch.zeros((R, 2), device=dev)
            T0 = max(1.0, float((top2[:, 0] - top2[:, 1]).nan_to_num(0).median()) / 0.4) if anneal else 1.0
        f_ = min(1.0, (it - 1) / max(1.0, n_iter / 2))
        T = T0 ** (1 - f_)
        post = torch.softmax(ll / T + (torch.log(pi)[None] if priors else 0), dim=1)
        z = lp.argmax(1)
        if hold_r is not None:           # held rows keep their z0 class: only the others are decided
            z = torch.where(hold_r, z_cur, z)
        if classify.on_iteration is not None:         # (research / diagnostics: the labels of every iteration)
            classify.on_iteration(it, z, ll)
        W = post if soft or T > 1.0 + 1e-6 else F.one_hot(z, K).float()   # hard once annealed: hard from a random
                                                                          # start splits by the noise
        if priors:
            pi = (W.mean(0) + 1e-4 / K)
            pi = pi / pi.sum()
        moved = float((z != z_prev).float().mean()) if z_prev is not None else 1.0
        if S > 1 and relax_sum:         # the copy a row is reconstructed at moves too
            if z_prev is not None:
                moved = moved_share(z, z_prev, s_best, c_prev, W)
            c_prev = s_best.clone()
        z_prev = z
        pops = torch.bincount(z, minlength=K).tolist()
        mp = float(post.max(1).values.mean())
        converged = moved < min_change and T <= 1.0 + 1e-6 and it >= 3
        last = converged or it == n_iter
        if not last:
            if MINIBATCH is not None and it <= int(MINIBATCH[0]):
                keep = torch.rand(R, generator=g).to(dev) < min(1.0, float(MINIBATCH[1]) * K / R)
                W = W * keep[:, None].float()
            refs, res = mstep(W)
        # res: each class's half-map FSC at the iteration box, so never finer than its Nyquist (res_limit_a); the
        # final maps (box bf) give the real per-class resolution
        history.append(dict(it=it, pops=pops, weights=[round(float(w), 1) for w in W.sum(0)], changed=round(moved, 4),
                            max_posterior=round(mp, 4), T=round(T, 3),
                            res=[round(r, 2) if r == r else None for r in res], res_limit_a=round(2 * box_a / be, 2),
                            seconds=round(since(t0), 1),
                            # loo_folds: the particles' log-likelihood against references without them (held out)
                            # with the Gaussian's normalisation (each run estimates its own noise spectrum): runs
                            # with other noise estimates (split_merge, final_classes' pose choice) compare on one scale
                            **({"cv_loglik": round(float(torch.logsumexp(gpu.exact(lp), 1).sum()) - R * ll_scale * float(
                                gpu.exact(hwb * torch.log(math.pi * s2_used[shb])).sum()), 1)} if NF else {})))
        log(f"[class3d] it {it}/{n_iter}: per class {pops}, {moved * 100:.1f}% changed, mean max posterior {mp:.3f}, "
            f"T {T:.1f}, res {' / '.join(f'{r:.2f}' if r == r else '-' for r in res)} A (limit {2 * box_a / be:.1f} A at "
            f"box {be}) ({since(t0):.1f}s)")
        if last:
            break
        if live:
            _live("class3d", it, n_iter, [refs[k] for k in range(K)], res, box_a / be, counts=pops, fsc=list(live_fsc),
                  box_a=box_a, poses=A, extra=dict(envelope_a=float(diam)))
        if fold_ctx is not None:     # (the E-step uses the folds' references: K fewer maps held through it)
            refs = None
    refs = fold_ctx = None
    if host_tok is not None:
        from . import hostmem
        hostmem.release(host_tok)
    release_cache()
    # ---- final half maps per class at the final box, as many classes per data pass as fit
    post = torch.softmax(ll + (torch.log(pi)[None] if priors else 0), dim=1)
    z = post.argmax(1)
    if hold_r is not None:
        z = torch.where(hold_r, z_cur, z)
    W = post if soft else F.one_hot(z, K).float()
    sphf = sphere_mask(bf, diam / 2 / (box_a / bf), 3.0, dev)
    fsph = fsc_sphere(bf, diam, box_a / bf, dev)
    mapm = sphf
    if helical is not None:
        mapm, fsph = hx.helical_masks(bf, box_a / bf, helical.outer_a, helical.inner_a, helical.z_percentage, dev)
    maps, halves, fscs, res_f = [None] * K, [None] * K, [None] * K, [float("nan")] * K
    pad = auto_pad(bf, 2, dev)
    gc = pad == 1
    per = 2 * (pad * bf) ** 3 * 20 + 4 * bf ** 3 * 8
    filled = [k for k in range(K) if float(W[:, k].sum()) >= 2]
    for grp in _groups(len(filled), per, 0.6 * _free(dev)):
        cls_ = [filled[i] for i in grp]
        vols = backproject(W, cls_, bf, bf / 2 - 1, pad, gc, final=True)
        for k in cls_:
            require_finite_halves([vols[k]], f"Class3D class {k + 1}", f"{int((z == k).sum())} particles")
            h0, h1 = vols[k][0].real().nan_to_num(0), vols[k][1].real().nan_to_num(0)
            # the per-class resolution and FSC weighting of the returned maps: in fsc_sphere (1.2 x the particle
            # radius), corrected by phase randomisation - the particle sphere's edge across density correlated the
            # halves by itself. The jobs re-weight a class they report by the corrected FSC in its solvent mask
            # (report_class_mask / weighted_class_map); this sphere weighting stays for what has no such mask: the
            # half-set check's maps, a start's references, a class too small for an FSC of its own
            fk = corrected_masked_fsc(h0, h1, fsph)
            res_f[k] = resolution_from_fsc(fk, box_a)
            out = Volume(bf, dev, pad=pad, ft=0.5 * (vols[k][0].ft + vols[k][1].ft), pre=vols[k][0].pre, grid_correct=gc)
            vols[k] = None
            out.filter_shells(torch.sqrt((2 * fk / (1 + fk)).clamp(0, 1).nan_to_num(0)))
            maps[k] = (out.real() * mapm).nan_to_num(0).cpu()
            halves[k] = (h0.cpu(), h1.cpu())
            fscs[k] = fk.cpu()
            del out, h0, h1
        del vols
        release_cache()
    Az = A if S == 1 else A @ X[s_best[torch.arange(R, device=dev), z]]
    log(f"[class3d] final maps (box {bf}): " + ", ".join(
        f"class {k + 1} {int((z == k).sum())} ({res_f[k]:.2f} A)" if res_f[k] == res_f[k] else f"class {k + 1} empty"
        for k in range(K)) + f" ({since(t0):.1f}s)")
    if live:        # (no resolution: res_f is the sphere's, not what the job reports)
        _live("class3d", it, it, [m if m is not None else torch.zeros((bf,) * 3) for m in maps], [None] * K,
              box_a / bf, counts=torch.bincount(z, minlength=K).tolist(), extra=dict(envelope_a=float(diam)))
    return Class3DResult(z=z.cpu(), post=post.cpu(), A=Az.cpu(), fit=fit.cpu(), maps=maps, halves=halves, fsc=fscs,
                         res=res_f, history=history, box=bf, box_iter=be, iterations=it, converged=converged,
                         envelope=mapm.cpu())


def _split_merge(args: dict, log) -> Class3DResult:
    """classify's split_merge: the EM, then merge / split moves judged by the held-out log-likelihood."""
    n_moves = int(args.pop("split_merge"))
    sm_iters = int(args.pop("split_merge_iters", 8) or 8)
    args.pop("log", None)
    clf, idx, A, t, K, res_a = (args.pop(k) for k in ("clf", "idx", "A", "t", "n_classes", "res_a"))
    K = int(K)
    hook = classify.on_iteration

    def run(**over):
        a_ = dict(args, **over)
        A_ = a_.pop("poses_", A)            # (relax_ops: the poses at each row's chosen copy, so a move keeps them)
        try:
            return classify(clf, idx, A_, t, a_.pop("n_classes", K), res_a, split_merge=0, log=log, **a_)
        finally:
            classify.on_iteration = hook

    def cv(r):
        return float((r.history[-1] or {}).get("cv_loglik", -float("inf"))) if r.history else -float("inf")
    classify.in_split_merge = True                  # (the inner runs: scripts/hetero_sep.py leaves their split_merge 0)
    try:
        return _split_merge_moves(run, cv, clf, idx, A, t, K, res_a, args, n_moves, log, sm_iters)
    finally:
        classify.in_split_merge = False


def _split_merge_moves(run, cv, clf, idx, A, t, K, res_a, args, n_moves, log, sm_iters=8):
    best = run()
    n = len(idx)
    half = args.get("half")
    if half is None:                    # (as classify draws them: by particle for copies written as images)
        half = fallback_halves(n, args.get("particle_key"), int(args.get("seed", 0)))
    half = torch.as_tensor(half).long().cpu()
    moves = []
    for mv in range(n_moves):
        z = best.z.clone()
        lp = torch.log(best.post.clamp_min(1e-30))
        cnt = torch.bincount(z, minlength=K)
        cost = torch.full((K, K), float("inf"))
        for a in range(K):
            for b in range(a + 1, K):
                ia, ib = z == a, z == b
                cost[a, b] = float((lp[ia, a] - lp[ia, b]).sum() + (lp[ib, b] - lp[ib, a]).sum())
        a, b = divmod(int(torch.argmin(cost)), K)
        gains = {}
        for c in range(K):
            sel = torch.nonzero(z == c).squeeze(1)
            if c in (a, b) or len(sel) < max(100, 0.01 * n):
                continue
            classify.last_components = None
            sub = classify(clf, torch.as_tensor(idx)[sel], best.A[sel], t[sel], 2, res_a, split_merge=0, half=half[sel],
                           n_iter=5, seed=int(args.get("seed", 0)) + 31 + c, var_res_a=args.get("var_res_a"),
                           reg_t=args.get("reg_t", 4.0), loo_folds=args.get("loo_folds", 0),
                           diff_filter=args.get("diff_filter", False), focus=args.get("focus"),
                           subtract=args.get("subtract"), sym=args.get("sym", "C1"), priors=args.get("priors", True),
                           relax_ops=args.get("relax_ops"), relax_sum=args.get("relax_sum", False),
                           copies=args.get("copies", False),
                           particle_key=None if args.get("particle_key") is None else
                           torch.as_tensor(args.get("particle_key"))[sel],
                           final_box=min(2 * math.ceil(clf.box_a / res_a + 6), int(args.get("final_box") or clf.bmax)),
                           live=False, log=lambda *x: None)
            mix = (getattr(classify, "last_components", None) or {}).get("mixture") or {}
            if float(mix.get("delta_bic", -1.0)) <= 0:     # no evidence of two populations in this class
                continue
            gains[c] = (float(mix.get("loglik_gain", 0.0)), sel, sub.z)
        if not gains:
            break
        c = max(gains, key=lambda k_: gains[k_][0])
        g_, sel, zs = gains[c]
        z2 = z.clone()
        z2[z == b] = a
        z2[sel[zs == 1]] = b
        log(f"[class3d] split / merge {mv + 1}: classes {a + 1} + {b + 1} merged ({int(cnt[a])} + {int(cnt[b])}), class "
            f"{c + 1} ({int(cnt[c])}) split {int((zs == 0).sum())} / {int((zs == 1).sum())} (its mixture gain {g_:.0f})")
        r2 = run(z0=z2, n_iter=min(int(args.get("n_iter", 25)), sm_iters), poses_=best.A)
        d_ = cv(r2) - cv(best)
        keep = d_ > 0
        moves.append(dict(merged=[a + 1, b + 1], split=c + 1, split_gain=round(g_, 1), cv_change=round(d_, 1), kept=keep))
        log(f"[class3d] split / merge {mv + 1}: held-out log-likelihood {d_:+.0f}: " + ("kept" if keep else "not kept"))
        if not keep:
            break
        best = r2
    classify.last_split_merge = moves
    return best


START_CORE_MIN = (200, 0.005)   # start_core: a class's core is used only with at least max(200 rows, 0.5 % of the rows)
                                # (fixed before testing); else all its rows
SCALE_FIT = False   # (research) the E-step with each particle's least-squares scale per class (>= 0), not 1; "shared":
                    # one scale per particle for every class (on the prior-weighted references; the M-step unscaled)
def use_priors(class_priors: str, copies: bool) -> bool:
    """Class3D class_priors: on / off, or auto - off for symmetry copies, on for whole particles."""
    v = str(class_priors).strip().lower()
    if v not in ("auto", "on", "off"):
        raise ValueError(f"class_priors must be 'auto', 'on' or 'off', not {class_priors!r}")
    return v == "on" or (v == "auto" and not copies)


MINIBATCH = None    # (research) (iterations, rows per class): the first iterations' references from a random subset of
                    # that many rows per class (stochastic EM on mini-batches; the E-step keeps every row)
DIAG = None         # (research) a dict: the E-step's cross / power / self terms per row and class (the last E-step)
classify.last_start_weights = None  # start_core: the rows in (1) / out (0) of the first reconstruction, last run
classify.on_iteration = None       # research hook: f(it, z (R,), ll (R, K)) after every E-step (scripts/hetero_sep.py)


# ------------------------------------------------------------------------------------------------ Class3D job
@dataclass
class Class3DSettings:
    VERSION: ClassVar[int] = 4      # 2: var_res_a 0 -> 20 (migrate keeps 0 for older jobs); 3:
                                    # halves_own_subtraction (older jobs: off, as they ran); 4: loo_folds
                                    # and diff_filter (older jobs: 0 / off, as they ran)
    n_classes: int = 4              # number of classes (K)
    res_a: float = 8.0              # E-step resolution limit (A): particles are compared with the classes up to this
                                    # resolution only; the maps are reconstructed finer
    n_iter: int = 25                # iterations (at most; stops below 1 % of the particles changing class - 0.5 % without
                                    # loo_folds)
    reg_t: float = 4.0              # regularisation T (tau2 fudge): each class reference is its half-map
                                    # average times T SSNR / (1 + T SSNR) per shell; 1 = Wiener filter, larger trusts
                                    # the data more (more detail, more overfitting of small classes)
    mask: str = ""                  # focus mask: a MaskCreate job (number) or an .mrc path; only the masked region of
                                    # the references is compared. Empty: the whole particle (soft sphere)
    subtract: bool = True           # with a focus mask: subtract the consensus map outside the mask from every particle
                                    # at its pose before comparing (signal subtraction on the fly); off for particles
                                    # that are already subtracted (e.g. a Subtract job)
    init: str = "variability"       # starting classes: "variability" (particles clustered along the main directions of
                                    # variability of their residuals against the consensus), "random"
                                    # (random particle subsets) or "consensus" (the consensus map low-passed to
                                    # res_a, independent noise per class). Variability classes are cut by a
                                    # Gaussian mixture of the coordinates with their measurement noise (mixture_starts),
                                    # not k-means: k-means cut a one-population cloud into equal classes
    sym: str = "C1"                 # point-group symmetry imposed on the class maps, the user's choice (never applied unless the user states it)
    sym_expand: str = ""            # symmetry expansion of the poses, the user's choice (e.g. "D2"): every particle is
                                    # classified at each of its symmetry-related poses independently (focused
                                    # classification of one subunit of a symmetric particle); classes in C1, the table
                                    # has one row per copy (column copy)
    var_res_a: float = 20.0         # variability start: its components from the frequencies to this resolution (A)
                                    # only (the E-step stays at res_a); 0, or a value not coarser than res_a: to
                                    # res_a (the start of version-1 jobs). With many frequencies a state of few
                                    # particles can stay below the noise's own main directions
    loo_folds: int = 8              # every particle is compared with class references made without its own fold of the
                                    # particles (this many random folds, all copies of one image in one fold; 0: with
                                    # every particle, as older jobs ran).
                                    # A particle inside its class's reference favours that class by its own noise,
                                    # which holds whatever the first E-step gave. Without a focus mask only (inside a
                                    # small mask the self-term is small)
    diff_filter: bool = True        # each class's reference = the classes' mean + its difference from the mean filtered
                                    # by that difference's own half-set FSC (its Wiener filter): noise one class's map
                                    # has and the others' not entered every comparison at every frequency (references
                                    # rebuilt from the true labels classified a 50/50 set at ARI 0.755 against 0.855
                                    # with the true maps). Off: the class's own map, as older jobs ran. Without a focus
                                    # mask only
    split_merge: int = 0            # with loo_folds and 3 or more classes: up to this many moves after the EM - the two
                                    # classes that cost least to merge become one and a class whose own particles hold two
                                    # populations (BIC) becomes two, the EM again from there (at most 8 iterations) - each
                                    # kept only when the particles fit better held out. 0: none
    soft: bool = False              # soft: every particle in every class weighted by its posterior; hard: in
                                    # its best class only (posteriors are written either way)
    relax_sym: str = ""             # a pseudo-symmetry of the particle, the user's choice (e.g. "D2", "C4"): each particle
                                    # is compared with every class at each of its symmetry-related poses and the copy
                                    # is marginalised (the mean of the copies' likelihoods), the class maps stay C1 -
                                    # for a symmetric particle whose state is asymmetric (one bound partner, one subunit
                                    # changed) when the consensus was refined with the symmetry or puts the state at a
                                    # random copy. Not with sym_expand (that classifies every copy on its own)
    class_priors: str = "auto"      # the classes' populations as priors in the E-step (updated every iteration): "on";
                                    # "off": every class equally likely before the data; "auto": off for symmetry
                                    # copies (SymExpand poses, sym_expand), on otherwise. Copies of a partner at one of
                                    # n sites are a lopsided problem (1 in n copies) on which the populations can pull
                                    # the rare copies into the large class
    check_halves: bool = True       # classify each gold-standard half set on its own too and say whether the class
                                    # differences come back (half_reproducibility; about twice the classification time;
                                    # symmetry-expanded copies too, each in its particle's half)
    halves_own_subtraction: bool = True  # with check_halves, a focus mask and subtract: each half set's check subtracts
                                    # its own half map of the reference (made from that half alone), not the full
                                    # consensus - which holds the other half's noise, so the two checks were not
                                    # independent (jobs before settings version 3: the full consensus)
    classes: tuple = ()             # poses from a HeteroRefine / Class3D: only the particles of these 1-based classes
    max_res_a: float = 0.0          # finest resolution loaded and of the final maps / FSC (0: Nyquist of the particles)
    diameter_a: float = 0.0         # particle diameter for the sphere mask (0: from the extraction)
    reference_class: int = 0        # the reference job has classes (3D classification, multi-class ab initio, ...): use
                                    # this class's map as the consensus (1-based); 0: the class most of the particles are in
    seed: int = 0                   # random seed (starting subsets, noise, half split if the poses have none)
    sharpen: bool = True            # sharpen the final half maps with the job's own mask and compute their local
                                    # resolution (as a Sharpen job with mask "refine"; no separate job needed)
    local_res: bool = True          # ... including the local resolution
    mtf: str = ""                   # ... detector MTF (RELION .star, "auto": found from the movies, "ideal") for the
                                    # sharpening; empty: none
    mtf_apix: float = 0.0           # ... the pixel size (A) the MTF refers to (0: the map's)
    keep_duplicates: bool = False       # expert override: keep particles picked twice (centres closer than half the
                                        # picking diameter on one micrograph; counted and logged) - pairs in different
                                        # half sets inflate the FSC, and the half-set record says so
    gpus: str = "auto"              # GPUs: "auto" (one free), "any:2" (two free), "all" (every free one) or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto (when on another
                                    # filesystem), on, off; the directory: CELERIS_SCRATCH or the project setting

    # ---- helical (filament segments at the poses of a helical refinement; docs/guide-helical.md)
    helix: int = 0                  # a HelicalSymmetry (or older HelicalIndex / Scan / Search) job whose chosen
                                    # helical symmetry fills the helical rise, twist and point group below (the `helix` input; 0: none)
    helical_rise_a: float = 0.0     # rise per subunit (A) imposed on every class map (screw symmetry in real space after
                                    # each solve); 0: not helical. The user's choice, e.g. the consensus refinement's:
                                    # never applied unless the user states it. Classes that differ in their screw: HeteroRefine (each class its
                                    # own rise / twist, poses searched)
    helical_twist_deg: float = 0.0  # ... twist per subunit (deg; > 0 right-handed)
    helical_sym: str = "C1"         # ... point group about the helical axis (Cn, Dn)
    helical_outer_a: float = 0.0    # ... filament diameter (A) for the cylinder masks (0: the Pick job's filament width)
    helical_z_percentage: float = 0.3   # ... central part of the box the symmetry is imposed from (and the FSC's)
    helical_classes: str = "filament"   # ... the unit that gets a class: "filament" (its segments' evidence summed: a
                                    # filament is one state), "window" (a stretch of helical_class_window_a along it) or
                                    # "segment". Synthetic one-state set, random start: segment 883 / 17, filament
                                    # 900 / 0
    helical_class_window_a: float = 0.0    # ... window length (A) for helical_classes "window"

    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        """Version 1 jobs ran the variability start over the E-step band unless they set var_res_a (default 0); before
        version 4 every particle was in the references it was compared with and the references were the classes' own
        maps (loo_folds 0, diff_filter off)."""
        params = dict(params)
        if from_version < 2:
            params.setdefault("var_res_a", 0.0)
        if from_version < 3:
            params.setdefault("halves_own_subtraction", False)
        if from_version < 4:
            params.setdefault("loo_folds", 0)
            params.setdefault("diff_filter", False)
            params.setdefault("split_merge", 0)
        return params


def sym_expand_hint(mask, sym_expand, sym, poses_sym, poses_type=""):
    """The note a focused classification gets when the user has stated a symmetry above C1 (this job's sym, or the
    symmetry the poses were refined in) and sym_expand is off; None otherwise. Never a detected symmetry: only the
    user's. Why: a particle aligned to another symmetry copy has its region elsewhere than the mask, so in C1 it is
    classified by the wrong region (masked test bed: a C1
    consensus of a D2 particle put 8 - 62 % of an asymmetric state's particles at another copy)."""
    if not str(mask or "").strip() or str(sym_expand or "").strip() or poses_type == "SymExpand":
        return None
    stated = [str(g).strip().upper() for g in (poses_sym, sym) if str(g or "").strip().upper() not in ("", "C1")]
    if not stated:
        return None
    g = stated[0]
    try:
        n = len(symmetry_ops(g))
    except Exception:  # noqa: BLE001 - an unknown group name: the note without the count
        n = None
    return (f"the particle is stated to be {g} and this classification is focused: a particle aligned to another of "
            f"its {n or 'symmetry'} copies has its region outside the mask and is classified by the wrong one; "
            f"sym_expand {g} classifies every copy in the mask (one table row per copy)")


def check_class3d(s) -> None:
    """Class3D's settings-only refusals checked here (class3d_job)."""
    use_priors(s.class_priors, False)
    from .helical import z_percentage_refusal
    if float(getattr(s, "helical_rise_a", 0) or 0) > 0:      # (not judged for a job without a helix)
        z_percentage_refusal(s.helical_z_percentage)
    if relax_on(s):
        symmetry_ops(s.relax_sym)           # (an unknown group raises here, at make)
        if str(s.sym_expand or "").strip():
            raise ValueError("relax_sym and sym_expand do not go together: relax_sym marginalises the copy of each "
                             "particle, sym_expand classifies every copy on its own")
        if float(s.helical_rise_a or 0) > 0:
            raise ValueError("relax_sym: not with helical classes")
        if str(s.sym or "C1").strip().upper() != "C1":
            raise ValueError("relax_sym keeps the class maps in C1: set sym to C1 (the copies of the stated symmetry are "
                             "compared, not imposed)")


def turned_anchor(poses: dict, A_in: torch.Tensor, A_out: torch.Tensor, ops: torch.Tensor) -> dict:
    """relax_sym: each row's LocalRefine anchor turned by the symmetry operator its pose was turned by (A_out = A_in
    S): anchor -> anchor S, so a LocalRefine of the classes centres its prior on the copy the particle was given."""
    from .abinitio import euler_to_matrix, matrix_to_euler
    rel = A_in.float().transpose(1, 2) @ A_out.float()
    k_ = torch.stack([(rel - S_).abs().amax((1, 2)) for S_ in ops.float()], 1).argmin(1)
    An = euler_to_matrix(torch.as_tensor(poses["anchor_rot"]), torch.as_tensor(poses["anchor_tilt"]),
                         torch.as_tensor(poses["anchor_psi"])).float() @ ops.float()[k_]
    r_, t_, p_ = matrix_to_euler(An)
    return dict(anchor_rot=r_.numpy().astype(np.float32), anchor_tilt=t_.numpy().astype(np.float32),
                anchor_psi=p_.numpy().astype(np.float32))


def pd_codes(col) -> np.ndarray:
    """Integer codes of a column's values (equal values, equal codes)."""
    return np.unique(np.asarray(col), return_inverse=True)[1].astype(np.int64)


def relax_region_refusal(project, qj, pj, rf, ops: torch.Tensor, apix: float, group: str) -> str | None:
    """Why relax_sym cannot classify these images, or None: they are in a re-centred region's frame (rf: re-centred
    now; or the poses / particles already in a region's frame, frames.frame_of - recentred_frame gives None for
    those). Copy S of such an image needs the shift t + (A S c)_xy about the region's centre c, in the frame the
    operators are given in; a region frame records c in the consensus frame and not how a later refinement turned the
    poses, so no region frame is taken (even with c on an axis of the group in the consensus frame)."""
    from .frames import frame_of
    where_ = rf.describe() if rf is not None else None
    if where_ is None:
        for j_ in (qj, pj):
            f_ = frame_of(project, j_) if j_ is not None else None
            if f_ and f_.get("centre_a") is not None:
                where_ = "({:.1f}, {:.1f}, {:.1f}) A".format(*[float(x) for x in f_["centre_a"]])
                break
    if where_ is None:
        return None
    return (f"relax_sym: {qj.name}'s images are in the frame of a region re-centred at {where_}: the {group.upper()} "
            f"copies of a re-centred image need shifts of their own; classify the whole particle's images, or this "
            f"region with sym_expand")


def fallback_halves(n: int, particle_key, seed: int, g=None) -> torch.Tensor:
    """classify's random half split when none is given: drawn from g (classify's generator, seed + 7, which its later
    draws continue - a new generator here made the random start equal the halves), or from a new one seeded so (the
    split / merge probes, which repeat classify's first draw); per particle of particle_key (copies written as images
    in one half), else per row (randperm(n) % 2, as before)."""
    if g is None:
        g = torch.Generator().manual_seed(int(seed) + 7)
    if particle_key is None:
        return torch.randperm(n, generator=g) % 2
    u_, inv_ = torch.unique(torch.as_tensor(particle_key).long().cpu(), return_inverse=True)
    return (torch.randperm(len(u_), generator=g) % 2)[inv_]


def copies_halves(half, key, seed: int) -> tuple:
    """The poses' halves (n,) for images that are copies of particles (key): each particle's copies in its first
    copy's half; when that leaves one half set empty, a random split by particle (seed + 1). Returns (halves as numpy,
    the validation rule - "copies_redone" / "copies_resplit" - or None when nothing moved, images moved). Copies of
    one particle only: ValueError (no two half sets)."""
    n_key = len(torch.unique(torch.as_tensor(np.asarray(key)).long()))
    if n_key < 2:
        raise ValueError(f"these {len(np.asarray(key))} images are symmetry copies of {n_key} particle: two half sets "
                         f"need two particles")
    h_, moved = key_halves(half, key)
    h_ = h_.numpy()
    if not moved:
        return h_, None, 0
    if len(np.unique(h_)) < 2:
        u_, inv_ = torch.unique(torch.as_tensor(np.asarray(key)).long(), return_inverse=True)
        if len(u_) < 2:
            raise ValueError(f"these {len(h_)} images are symmetry copies of {len(u_)} particle: two half sets need two "
                             f"particles")
        h_ = ((torch.randperm(len(u_), generator=torch.Generator().manual_seed(int(seed) + 1)) % 2)[inv_]).numpy()
        return h_, "copies_resplit", moved
    return h_, "copies_redone", moved


def key_halves(half, key) -> tuple:
    """Halves (n,) with every image of one key (a particle's copies) in the half of its first image; (halves, number
    of images moved)."""
    h_ = torch.as_tensor(np.asarray(half)).long().cpu()
    k_ = torch.as_tensor(np.asarray(key)).long().cpu()
    u_, inv_ = torch.unique(k_, return_inverse=True)
    first = torch.full((len(u_),), len(k_), dtype=torch.long)
    first.scatter_reduce_(0, inv_, torch.arange(len(k_)), reduce="amin", include_self=True)
    want = h_[first[inv_]]
    return want, int((want != h_).sum())


def moved_share(z, z_prev, sb, sb_prev, W) -> float:
    """relax_sym's convergence measure: per row the larger of a class change (1) and the weight W (its reconstruction
    weights: one-hot when hard, the posteriors when soft) of the classes whose chosen copy moved; the mean over rows.
    A diffuse soft row whose copies all move counts fully however its weight is spread."""
    cls_ = (z != z_prev).float()
    copy_ = ((sb != sb_prev).float() * W).sum(1)
    return float(torch.maximum(cls_, copy_).mean())


def relax_on(s) -> bool:
    """relax_sym names a group above C1."""
    return str(getattr(s, "relax_sym", "") or "").strip().upper() not in ("", "C1")


def _job_ids(v) -> list:
    """Job ids a setting value names: an int, "N" or "N:k", a Job, or a list of them."""
    out = []
    for x_ in (v if isinstance(v, (list, tuple)) else [v]):
        if isinstance(x_, bool) or x_ is None or (isinstance(x_, str) and x_ == ""):
            continue
        if not isinstance(x_, (int, str)) and isinstance(getattr(x_, "id", None), int):
            out.append(int(x_.id))              # (a Job object: class3d_job is called with them)
            continue
        head_ = str(x_).strip().split(":")[0]
        if head_.isdigit():
            out.append(int(head_))
    return out


def referenced_jobs(project, j, reg=None) -> list:
    """Every job a job refers to: its catalog inputs, and the jobs named by its type's inputs (JobSpec.inputs: a
    refinement's particles / poses / reference, Sharpen's refine, VolumeTools' map ...) and by its settings that name
    jobs (uimeta job_types: masks, references ...). Generic over job types, no per-type list. Other parameters are not
    read as jobs: some are counts (a Select's particles), and a job's run-time records (VolumeTools' particles /
    aligned_to / poses_from) name jobs behind its inputs."""
    from .jobinputs_core import _reg
    from .uimeta import TYPES
    reg = reg or _reg()
    spec = reg.get(j.type)
    named = {i_.name for i_ in (spec.inputs if spec is not None else ())}
    named |= {k for k, e in TYPES.get(j.type, {}).get("fields", {}).items() if e.get("job_types")}
    out = [int(x) for x in (j.inputs or []) if str(x).lstrip("-").isdigit()]
    for k in named:
        out += _job_ids((j.params or {}).get(k))
    return list(dict.fromkeys(out))


def _expanding(project, j_, sm=None) -> bool:
    """A job whose rows are symmetry copies of particles: SymExpand, SubParticles (a part's copies, each its own
    image), a job expanding its own (sym_expand: Subtract, Class3D), images imported with copy numbers
    (ImportParticles: imported_copies). A revert keeps copies only with copies "all" (its summary's count)."""
    p_ = j_.params or {}
    if j_.type in ("SymExpand", "SubParticles") or int(p_.get("imported_copies") or 0) > 0:
        return True
    if j_.type == "Subtract" and p_.get("revert"):
        sm = sm if sm is not None else (project.summary_of(j_) or {}) if j_.status == "finished" else {}
        return int(sm.get("copies") or 1) > 1
    return str(p_.get("sym_expand") or "").strip().upper() not in ("", "C1")


def _recentred(project, j_, sm=None) -> bool:
    """A job whose images are re-centred off the particle's centre: a re-centring Subtract (finished: its summary;
    queued: its settings; never a revert - it restores the original images and frame) or SubParticles."""
    if j_.type == "SubParticles":
        return True
    if j_.type != "Subtract" or (j_.params or {}).get("revert"):
        return False
    if j_.status == "finished":
        sm = sm if sm is not None else (project.summary_of(j_) or {})
        return bool(sm.get("recentred")) and sm.get("mask_centre_a") is not None
    return bool((j_.params or {}).get("recentre", True))


def relax_input_refusal(project, particles, poses, s) -> str | None:
    """Why relax_sym cannot run on these inputs, or None - only from direct evidence about the particles and poses
    it will use (the two jobs themselves; at make, in check_job, on an edit and at run time): their rows are symmetry
    copies (a SymExpand / SubParticles job, a job expanding its own copies, a copy column in its table, imported copy
    numbers), their images are re-centred (a re-centring Subtract, SubParticles), or the poses are in a re-centred
    region's frame (frames.frame_of). relax_sym compares each whole particle at its copies, once, about its own
    centre. Jobs further up the chain only warn (relax_ancestry_warning): the chain cannot be followed to the end in
    every case (exports and imports, joins), and a revert restores the original frame. The run checks the rows it
    loads again (copies, repeated uids)."""
    if not relax_on(s):
        return None
    from .frames import frame_of
    for role_, ref_ in (("particles", particles), ("poses", poses)):
        for r_ in (_job_ids(ref_) if ref_ not in (None, "", "none") else []):
            try:
                j_ = project.job(r_)
            except (KeyError, ValueError):
                continue
            why_ = None
            if _expanding(project, j_):
                why_ = f"{j_.name}'s rows are symmetry copies of the particles"
            elif _recentred(project, j_):
                why_ = f"{j_.name}'s images are re-centred on a region"
            else:
                f_ = frame_of(project, j_)
                if f_ and f_.get("centre_a") is not None:
                    why_ = f"{j_.name} is in a re-centred region's frame"
                else:
                    try:
                        if "copy" in list(project.table(j_, "particles").columns):
                            why_ = f"{j_.name}'s rows are symmetry copies of the particles (a copy column)"
                    except Exception:       # noqa: BLE001 - a job without a particle table
                        pass
            if why_:
                return (f"relax_sym takes each whole particle once at its own centre: {why_} - use the particles "
                        f"and poses before the expansion or re-centring (a region: sym_expand)")
    return None


RELAX_ANCESTRY_WARNING = ("an ancestor was re-centred / symmetry-expanded ({}): relax_sym assumes images centred on "
                          "the particle and one row per particle")


def _summary(project, j_) -> dict:
    """A job's summary from its folder (no second catalog lookup: Project.summary_of looks the job up again)."""
    f_, p_ = getattr(project, "_summary_file", None), getattr(j_, "path", None)
    if callable(f_) and isinstance(p_, str) and p_:
        import os
        return f_(os.path.join(p_, "summary.json")) or {}
    return project.summary_of(j_) or {}


def relax_ancestry_warning(project, particles, poses) -> str | None:
    """The warning when a job up the particles' or the poses' references (referenced_jobs, both roots in one walk,
    each job visited once) re-centred or symmetry-expanded the images, or put them in a region's frame (its summary's
    frame record), or None. A revert restores the original images and frame: only its source is followed from it.
    A warning, not a refusal (the run goes on): such a chain may have come back to whole, centred particles."""
    from .jobinputs_core import _reg
    reg = _reg()
    roots = [r_ for ref_ in (particles, poses) if ref_ not in (None, "", "none") for r_ in _job_ids(ref_)]
    seen, todo, found = set(roots), [], []
    for r_ in roots:
        try:
            j_ = project.job(r_)
        except (KeyError, ValueError):
            continue
        todo += ([int(x) for x in _job_ids((j_.params or {}).get("source"))]
                 if j_.type == "Subtract" and (j_.params or {}).get("revert") else referenced_jobs(project, j_, reg))
    batch_ = getattr(project, "batch", None)
    import contextlib
    with (batch_() if callable(batch_) else contextlib.nullcontext()):
        while todo and len(found) < 3:
            r_ = todo.pop(0)
            if r_ in seen:
                continue
            seen.add(r_)
            try:
                j_ = project.job(r_)
            except (KeyError, ValueError):
                continue
            try:
                sm = _summary(project, j_) if j_.status == "finished" else {}
            except (OSError, ValueError):
                sm = {}
            f_ = sm.get("frame") if isinstance(sm.get("frame"), dict) else {}
            if _expanding(project, j_, sm) or _recentred(project, j_, sm) or \
                    (f_.get("kind") == "region" and f_.get("centre_a") is not None):
                found.append(j_.name)
            if j_.type == "Subtract" and (j_.params or {}).get("revert"):
                nxt = _job_ids((j_.params or {}).get("source"))
            else:
                nxt = referenced_jobs(project, j_, reg)
            todo += [x for x in nxt if x not in seen]
    return RELAX_ANCESTRY_WARNING.format(", ".join(found)) if found else None


def class3d_job(project, particles, poses, reference, s: Class3DSettings, label: str = ""):
    """3D classification without alignment: particles of an Extract / Polish / CtfRefine / Select job at the poses of
    a refinement (Refine3D, HeteroRefine, Class3D, InitialModel; matched by uid; a SymExpand job: every copy, each
    image loaded once - the same rows as sym_expand); reference: the job whose map is the
    consensus (default the poses job; used for init="consensus" and for signal subtraction)."""
    from .jobspec import params_of
    if s.n_classes < 1:
        raise ValueError("n_classes must be at least 1")
    check_class3d(s)
    if why := relax_input_refusal(project, particles, poses, s):
        raise ValueError(why)
    if s.init not in ("variability", "random", "consensus"):
        raise ValueError(f"init must be 'variability', 'random' or 'consensus', not {s.init!r}")
    if int(s.loo_folds or 0) == 1 or int(s.loo_folds or 0) < 0:
        raise ValueError("loo_folds: 0 (off) or at least 2 folds")
    if s.sym_expand and s.sym.upper() != "C1":
        raise ValueError("symmetry expansion classifies every copy in C1: set sym to C1")
    if s.helical_rise_a > 0:
        if int(s.split_merge or 0) > 0:
            raise ValueError("split_merge: not with helical classes (its candidate splits would drop the helical symmetry "
                             "and the filament grouping)")
        if s.sym_expand or s.sym.upper() != "C1":
            raise ValueError("helical 3D classification: the point group about the axis is helical_sym (sym stays C1, "
                             "no symmetry expansion)")
        if s.helical_classes not in ("filament", "window", "segment"):
            raise ValueError(f"helical_classes {s.helical_classes!r}: filament, window or segment")
        if s.helical_classes == "window" and not s.helical_class_window_a > 0:
            raise ValueError("helical_classes window needs helical_class_window_a > 0 (A)")
    elif s.helical_twist_deg or str(s.helical_sym).upper() != "C1":
        raise ValueError("helical settings are set but the helical rise is 0: give helical_rise_a and helical_twist_deg")
    for grp in (s.sym, s.sym_expand or "C1"):
        symmetry_ops(grp)
    p, q = project.job(particles), project.job(poses)
    if q.type == "SymExpand":           # already expanded: its copies are classified as they are, in C1
        if s.sym_expand:
            raise ValueError(f"{q.name} is already symmetry-expanded: leave sym_expand empty")
        if s.sym.upper() != "C1":
            raise ValueError("symmetry-expanded copies are classified in C1: set sym to C1")
    r = project.job(reference) if reference not in (None, "", 0) else q
    xs = q.params.get("sym") if q.type == "SymExpand" else s.sym_expand
    tag = f"K{s.n_classes}" + ("_focus" if s.mask else "") + (f"_x{str(xs).upper()}" if xs else "")
    from .jobs import helix_jobs, mask_jobs
    ins = [p, q, r] + mask_jobs(project, s.mask) + helix_jobs(project, s.helix)
    return project.new_job("Class3D", dict(params_of(s), particles=p.id, poses=q.id, reference=r.id),
                           [x for i, x in enumerate(ins) if x.id not in [y.id for y in ins[:i]]],
                           label or f"{tag}_on{p.id:03d}")


def focus_mask_like(project, job, qj, rj, s):
    """The map a Class3D's focus mask is placed against (jobs.load_mask like), when its reference was given apart from
    its poses and is not the poses' own map job: that reference's map (its class: reference_class, else class 1, as
    _consensus reads it for a reference that is not the poses' map job) - the start and
    the subtracted consensus come from it, so the mask goes with it (placed against the Subtract's consensus map, a
    mask exported on a zero-stamped region reference was read in the consensus frame and cut the region's offset off
    it). None: the poses job's map, as before."""
    from .jobs_refine3d import class_like, map_job
    from .project import has_classes
    ref = (job.params or {}).get("reference")
    if ref in (None, "", 0) or project.job(ref).id == qj.id or rj.id == map_job(project, qj).id:
        return None
    return class_like(rj, (int(s.reference_class) or 1) if has_classes(rj) else 0)


def _consensus(rj, qj, poses, log, cls: int = 0):
    """The consensus map of a job before masking (a class job: the class most of these particles are in, if it is
    the poses job, else its class 1)."""
    from .jobs import _reference_map
    from .project import has_classes
    k = 0
    if has_classes(rj) and cls:
        k = int(cls)
    elif has_classes(rj):
        mine = rj.id == qj.id and "cls" in poses and len(poses["cls"])
        from .refinecore import largest_class          # (rows without a class, cls -1, left out of the count)
        k = (largest_class(poses["cls"]) or 1) if mine else 1
    vol, apix, path = _reference_map(rj, k)
    log(f"[class3d] consensus map {path} ({vol.shape[0]} px at {apix:.3f} A)")
    return vol, apix


def _half_consensus(project, rj, qj, poses_halves, cons, b, apix, rf, log, resplit: bool = False):
    """(half 1, half 2) consensus maps for check_halves' signal subtraction: the reference job's own half maps (each
    made from one half set alone), on the job's grid, each scaled onto the full consensus (one number per half, least
    squares) - only when the check's half sets are those halves: the poses carry their refinement's half sets and come
    from the reference job (jobs.half_maps_start's rule: the same job or a Subtract / SymExpand of it, not halves made
    again by filament). None otherwise (no half maps, a reference with classes, another split): the full consensus."""
    from .frames import frame_of
    from .jobs import half_maps_start, map_to_box
    from .project import has_classes
    if has_classes(rj):
        log("[class3d] check_halves: the reference has classes - both half sets subtract the full consensus")
        return None
    got = half_maps_start(project, rj, qj, True if poses_halves else None, resplit=resplit) if poses_halves else None
    if got is None:
        log(f"[class3d] check_halves: no half maps of {rj.name} for these half sets - both half sets subtract the full "
            f"consensus")
        return None
    (h1, h2), ap = got
    out = []
    c = torch.as_tensor(cons).float()
    for v in (h1, h2):
        m = map_to_box(v, ap, b, apix) if rf is None else rf.map(v, ap, frame=frame_of(project, rj))
        m = m.float().to(c.device)
        out.append(m * float((m * c).sum() / (m * m).sum().clamp_min(1e-30)))
    log(f"[class3d] check_halves: each half set subtracts its own half map of {rj.name}")
    return out


def loo_args(s, focus, rows) -> dict:
    """classify's loo_folds / diff_filter / split_merge from the settings: without a focus mask only (inside a small
    mask the self-term is small - one E-step from the true partition with it 0.467, without 0.458 on the test bed's 5 %
    region); split_merge with one row per particle."""
    if focus is not None:
        return dict(loo_folds=0, diff_filter=False, split_merge=0)
    return dict(loo_folds=int(s.loo_folds), diff_filter=bool(s.diff_filter),
                split_merge=int(s.split_merge) if rows is None and int(s.loo_folds) else 0)


def anchor_shift_columns(poses: dict, t_r: torch.Tensor, A: torch.Tensor, rf=None) -> dict:
    """A LocalRefine chain's origin shift (anchor_shift_x_a / _y_a) carried into a classification's table: the offset
    from the pose's shift kept, in this table's frame. t_r: the table's shifts (image re-centring and, rf, the region
    frame's (A c)_xy already in); A: the poses' rotations. In a region frame (subtract.RecentredFrame rf) the origin
    moves by (A_anc c)_xy, not by the pose's (A c)_xy that t_r carries: the difference ((A_anc - A) c)_xy is added (it
    was missing: the next LocalRefine's prior centre lay off the origin by it, ~13 A for 15 deg and 50 A)."""
    out = {}
    d = None
    if rf is not None:
        from .abinitio import euler_to_matrix
        A_anc = euler_to_matrix(*(torch.as_tensor(np.asarray(poses[k], np.float64))
                                  for k in ("anchor_rot", "anchor_tilt", "anchor_psi"))).float()
        d = ((A_anc - A.float().cpu()) @ rf.c_xyz.float().cpu())[:, :2].numpy().astype(np.float64)
    for ax_, c_ in (("x", 0), ("y", 1)):
        v = (t_r[:, c_].cpu().numpy() + np.asarray(poses[f"anchor_shift_{ax_}_a"], np.float64)
             - np.asarray(poses[f"shift_{ax_}_a"], np.float64))
        out[f"anchor_shift_{ax_}_a"] = (v if d is None else v + d[:, c_]).astype(np.float32)
    return out


@logged
@shared_band_job
def run_class3d(project, job, log=print) -> dict:
    from . import abinitio as ab
    from .jobs import (_posed_particles, _scale_to_data, _write_results, load_mask, map_job, map_to_box,
                       posterior_hist, session_3d)
    from .jobspec import settings_of
    job = project.job(job)
    s = settings_of(job, Class3DSettings)
    uses_reference = s.init == "consensus" or bool(s.mask and s.subtract)
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    from .jobs import whole_map_job        # (a SymExpand job: its refinement's map; a LocalRefine: the whole particle's
    try:                                   # map behind it - its own holds its region)
        rj = whole_map_job(project, job.params.get("reference") or qj.id)
    except ValueError:                     # poses with no 3D map behind them (ImportParticles, a 2D job): the poses
        rj = map_job(project, job.params.get("reference") or qj.id)    # job, as before; only init consensus /
        # subtract read its map, and they say there is none
    # poses with several copies per particle (a SymExpand job): a row per copy, every image loaded once
    src, poses, t_start, half, n_dup, dist, img = _posed_particles(project, job, pj, qj, tuple(s.classes), log,
                                                                   expand=True)
    vh = _posed_particles.half_history
    from .jobs_sources import empty_half_refusal
    why_ = empty_half_refusal(half)
    if why_:
        raise ValueError(why_)
    pre_expanded = "copy" in poses and "celCopy" not in src.parts
    if pre_expanded and s.sym_expand:
        raise ValueError(f"{qj.name} is already symmetry-expanded: leave sym_expand empty")
    if src.N < 2:
        raise ValueError(f"3D classification needs at least 2 particles ({src.N} with poses in {qj.name})")
    max_res = s.max_res_a or 2.0 * src.apix
    t0 = time.perf_counter()
    ses, clf, info = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log)
    dev, box_a, n, K = clf.dev, clf.box_a, clf.N, int(s.n_classes)
    t_load = time.perf_counter() - t0
    # the final maps are made a few classes at a time: the box needs room for one class's two halves
    b = ab.working_box(clf, n_acc=2, n_ft=3, log=log)
    apix = box_a / b
    from . import refinecore as rc
    from .validation import align_limit_a
    # (the band the class half maps share: both halves assigned against one pooled reference per class to res_a - the
    # band the record declares - or, finer, the one carried from the poses' refinement; abinitio.leak_dip, the reporting
    # rule, and a refinement continued from a class's half maps)
    pooled = dict(limit_a=float(align_limit_a(box_a, s.res_a, b)), start_a=float(s.res_a),
                  source="start") if float(s.res_a or 0) > 0 else None
    band = rc.set_shared_band(rc.finer_band(pooled, rc.poses_band(project, qj)), box_a)
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]),
                           torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t_start).float()
    idx = torch.arange(n)
    poses_halves = half is not None         # (the half sets the poses were refined in: check_halves' own consensus)
    if half is None:
        half = (torch.randperm(n, generator=torch.Generator().manual_seed(s.seed + 1)) % 2).numpy()
    else:                                   # one half per image (a particle's copies share their particle's)
        h_ = np.zeros(n, np.int64)
        h_[img] = half
        half = h_
    from .subtract import recentred_frame
    rf = recentred_frame(project, qj, apix, b, particles=pj)    # a re-centring Subtract's images / poses: the region's frame
    t_poses = t                             # (the poses' own shifts: symmetry copies get their region shift below)
    if rf is not None:
        if uses_reference:
            from .subtract import turned_reference_refusal
            why_ = turned_reference_refusal(project, rj.id, rf, qj)
            if why_:
                raise ValueError(why_)
        t = rf.shifts(A, t)
        log(f"[class3d] {qj.name}'s images are re-centred on its region: the maps, the mask and the poses moved to its "
            f"centre {rf.describe()} (the region's frame, as LocalRefine)")
    focus = None
    if s.mask:
        from .frames import frame_of
        # A different origin shifts the focus off the poses grid when the reference is unused.
        like_ = focus_mask_like(project, job, qj, rj, s) if uses_reference else None
        focus = torch.as_tensor(load_mask(project, s.mask, b, apix, frame=frame_of(project, qj),
                                          like=qj if like_ is None else like_)) \
            if rf is None \
            else rf.mask(project, s.mask, like=like_)
        log(f"[class3d] focus mask {s.mask}: {float((focus > 0.5).float().mean()) * 100:.1f}% of the box")
    from .symalign import applied_sym
    expand_hint = sym_expand_hint(s.mask, s.sym_expand or (s.relax_sym if relax_on(s) else ""), s.sym, applied_sym(project, qj, "") or None,
                                  qj.type)
    if expand_hint:
        log(f"[class3d] note: {expand_hint}")
    cons = None
    if uses_reference:
        ref, ref_apix = _consensus(rj, map_job(project, qj), poses, log, s.reference_class)
        from .frames import frame_of
        # (a reference made in a region's frame holds that region at its box centre: rf.map cuts it accordingly)
        cons = map_to_box(ref, ref_apix, b, apix) if rf is None else rf.map(ref, ref_apix,
                                                                            frame=frame_of(project, rj))
        cons = cons * _scale_to_data(clf, torch.as_tensor(img), A, t, cons, b, max(s.res_a, 10.0))
    if cons is not None and not s.helical_rise_a > 0:
        # the 3D sphere holds the consensus map's density, not only the 2D particle mask's diameter
        from .abinitio import envelope_diameter
        clf.envelope_a = envelope_diameter(cons, apix, clf.p.diameter_a)
        if clf.envelope_a > clf.p.diameter_a + 2 * apix:
            log(f"[class3d] the consensus map's density reaches {clf.envelope_a:.0f} A across: the 3D sphere is "
                f"{clf.envelope_a:.0f} A, the particle mask {clf.p.diameter_a:.0f} A")
    rows, A_r, t_r, copy_ = (torch.as_tensor(img), A, t, torch.as_tensor(poses["copy"]).long()) if pre_expanded \
        else (None, A, t, None)
    if s.sym_expand:                        # the same expansion as a SymExpand job's (row i S + k: A_i S_k)
        from .symexpand import expand_poses
        A_r, k_, i_ = expand_poses(A, s.sym_expand)
        S = len(A_r) // n
        rows, t_r, copy_ = torch.as_tensor(img[i_]), t[torch.as_tensor(i_)], torch.as_tensor(k_)
        if rf is not None:                  # (in a region's frame each copy's own (A S_k c)_xy, not the pose's)
            t_r = rf.shifts(A_r, t_poses[torch.as_tensor(i_)])
        log(f"[class3d] symmetry expansion {s.sym_expand.upper()}: {n:,} particles x {S} = {len(rows):,} copies")
    elif pre_expanded:
        log(f"[class3d] {len(img):,} symmetry copies of {n:,} particles ({qj.name})")
    copies = bool(pre_expanded or "celCopy" in src.parts or (s.sym_expand and len(A_r) > n))
    # images that are copies of fewer particles (a symmetry-expanding Subtract's: a celCopy column, or a uid repeated)
    # share those particles' noise: the variability start as with copies as rows
    image_copies = rows is None and bool("celCopy" in src.parts or
                                         ("celUid" in src.parts and src.parts["celUid"].duplicated().any()))
    # (such images keep their particle together: one held-out fold, one half when the poses carry none)
    pkey = torch.as_tensor(pd_codes(src.parts["celUid"])) if image_copies and "celUid" in src.parts else None
    if pkey is not None and len(torch.unique(pkey)) < 2:
        raise ValueError(f"3D classification needs at least 2 particles: these {len(pkey)} images are symmetry copies "
                         f"of {len(torch.unique(pkey))} particle")
    if pkey is not None and not poses_halves:
        u_, inv_ = torch.unique(pkey, return_inverse=True)
        half = ((torch.randperm(len(u_), generator=torch.Generator().manual_seed(s.seed + 1)) % 2)[inv_]).numpy()
    elif pkey is not None:              # given halves that split a particle's copies: the first copy's half for all
        half, rule_, n_moved_ = copies_halves(half, pkey, s.seed)
        if rule_:
            log(f"[class3d] the poses' half sets split the copies of a particle ({n_moved_:,} images): "
                + ("split again at random by particle" if rule_ == "copies_resplit" else
                   "each particle's copies put in its first copy's half set"))
            # (the poses' halves are no longer the split: no consensus half maps of it, and the record says so)
            poses_halves = False
            vh = dict(vh or {}, rule=rule_)
    relax, relax_warn = None, None
    if relax_on(s):
        check_class3d(s)
        if why := relax_input_refusal(project, pj.id, qj.id, s):        # (as at make: the inputs may have changed)
            raise ValueError(why)
        relax_warn = relax_ancestry_warning(project, pj.id, qj.id)
        if relax_warn:
            log(f"[class3d] warning: {relax_warn}")
        if s.sym_expand or pre_expanded or image_copies:
            raise ValueError("relax_sym takes each particle once: these poses or images are symmetry copies (sym_expand, "
                             "a SymExpand job, a symmetry-expanding Subtract) - relax_sym compares each particle at its "
                             "copies and gives it one class")
        relax = symmetry_ops(s.relax_sym).float()
        if why := relax_region_refusal(project, qj, pj, rf, relax, apix, s.relax_sym):
            raise ValueError(why)
        log(f"[class3d] relaxed symmetry {s.relax_sym.upper()}: each particle at its {len(relax)} symmetry-related "
            f"poses, the copy marginalised; class maps in C1")
    rx = dict(relax_ops=relax, relax_sum=True) if relax is not None else {}
    priors = use_priors(s.class_priors, copies)
    if not priors:
        log("[class3d] class priors held equal" + (" (symmetry copies)" if copies else ""))
    hel, hel_info = None, None
    if s.helical_rise_a > 0:
        from types import SimpleNamespace
        from .jobs import _hetero_helical_setup
        ns = SimpleNamespace(references=("map",), helical_z_percentage=s.helical_z_percentage, helical_tilt_range_deg=90.0,
                             helical_psi_range_deg=90.0, helical_shift_a=0.0, helical_search=False,
                             helical_classes=s.helical_classes, helical_class_window_a=s.helical_class_window_a,
                             helical_lock_iters=0, seed=s.seed)
        hl_, hel_info, _ = _hetero_helical_setup(project, pj, src, img, clf, ns, [dict(
            rise_a=float(s.helical_rise_a), twist_deg=float(s.helical_twist_deg), sym=str(s.helical_sym).upper(),
            outer_a=float(s.helical_outer_a))], dict(rot=poses["rot"], tilt=poses["tilt"], psi=poses["psi"]), log)
        hel = hl_[0]
        hel_info = dict(rise_a=hel.rise_a, twist_deg=hel.twist_deg, sym=hel.sym, outer_diameter_a=round(2 * hel.outer_a, 1),
                        z_percentage=hel.z_percentage, unit=hel_info["unit"], overlap=hel_info["overlap"],
                        filaments=hel_info["filaments"])
        if pre_expanded:
            raise ValueError(f"{qj.name} holds symmetry copies: helical 3D classification takes one pose per segment")
    classify.last_components = None
    r = classify(clf, idx, A_r, t_r, K, s.res_a, rows=rows, half=torch.as_tensor(half), sym=s.sym, n_iter=s.n_iter,
                 init=s.init, init_maps=[cons] * K if s.init == "consensus" else None, reg_t=s.reg_t, focus=focus,
                 subtract=cons if (focus is not None and s.subtract) else None, soft=s.soft, final_box=b, priors=priors,
                 seed=s.seed, var_res_a=s.var_res_a or None, helical=hel, copies=image_copies, particle_key=pkey, **rx,
                 **loo_args(s, focus, rows), log=log)
    seconds = time.perf_counter() - t0
    mix = (getattr(classify, "last_components", None) or {}).get("mixture")     # (this run's start, read before
    repro = None                                                                  # the half-set runs replace it)
    repro_skipped = None
    if not s.check_halves and K > 1 and relax is None:
        repro_skipped = "check_halves is off: whether the classes come back from each half set alone was not tested"
    if relax is not None:
        # each half set's classification can put an asymmetric state at another copy, and each class in a frame of its
        # own: no comparison of the halves' class maps is a test there (registration attempts gave positive evidence
        # for copies of one state, merged distinct ones, or read bands that were not independent)
        repro = dict(pairs=[], reproduced=None, not_assessed=True, note=RELAX_NOT_ASSESSED)
        log(f"[class3d] {RELAX_NOT_ASSESSED}")
    elif s.check_halves and K > 1:
        # symmetry-expanded rows too (SymExpand poses, sym_expand): every copy in its particle's half set
        t1 = time.perf_counter()
        sub_h = cons if (focus is not None and s.subtract) else None
        sub_kind = None if sub_h is None else "shared"
        if sub_h is not None and s.halves_own_subtraction:
            hc_ = _half_consensus(project, rj, qj, poses_halves, cons, b, apix, rf, log,
                                  resplit=bool(getattr(src, "filament_resplit", False)))
            if hc_ is not None:
                sub_h, sub_kind = hc_, "halves"
        repro = half_reproducibility(clf, idx, A_r, t_r, K, s.res_a, torch.as_tensor(half), rows=rows, sym=s.sym,
                                     n_iter=s.n_iter, final_box=b,
                                     init=s.init, init_maps=[cons] * K if s.init == "consensus" else None,
                                     reg_t=s.reg_t, focus=focus, subtract=sub_h, soft=s.soft, seed=s.seed, priors=priors,
                                     var_res_a=s.var_res_a or None, helical=hel, copies=image_copies, particle_key=pkey,
                                     labels=r.z.cpu().numpy(), **loo_args(s, focus, rows), log=log)
        repro["seconds"] = round(time.perf_counter() - t1, 1)
        if sub_kind is not None:        # which consensus each half set's check subtracted (HeteroRefine's start check)
            repro["subtraction"] = sub_kind
    rows_np = np.arange(n) if rows is None else rows.numpy()
    z, post = r.z.numpy(), r.post.numpy()
    rot, tilt, psi = ab.matrix_to_euler(r.A)
    cols = dict(rot=rot.numpy().astype(np.float32), tilt=tilt.numpy().astype(np.float32),
                psi=psi.numpy().astype(np.float32), shift_x_a=t_r[:, 0].numpy().astype(np.float32),
                shift_y_a=t_r[:, 1].numpy().astype(np.float32), cls=z.astype(np.int16),
                fit=r.fit.numpy().astype(np.float32), half=np.asarray(half)[rows_np].astype(np.uint8),
                used=np.ones(len(rows_np), bool), **{f"prob_{k + 1}": post[:, k].astype(np.float32) for k in range(K)})
    if copy_ is not None:
        cols["copy"] = copy_.numpy().astype(np.int16)     # (as every writer of copy: uint8 wrapped past 255)
    if "anchor_rot" in poses and len(poses["anchor_rot"]) == len(cols["rot"]):    # a LocalRefine chain's origin,
        for k_ in ("anchor_rot", "anchor_tilt", "anchor_psi"):                       # carried on (a LocalRefine of
            cols[k_] = np.asarray(poses[k_], np.float32)                             # these classes keeps its priors);
        cols.update(anchor_shift_columns(poses, t_r, A, rf))
        if relax is not None:       # the anchor turned with the copy each particle was given (A -> A S: anchor S)
            cols.update(turned_anchor(poses, A, r.A, relax))
    _write_results(project, job, src, rows_np, cols)
    # per class: solvent mask, corrected FSC, maps (a class too small for an FSC still gets its maps)
    table, fsc_all, res_cls, maps_np, set_warn, set_num = [], {}, [], [], [], {}
    masks_np = []                   # per class: its solvent mask (the map views' outline and masked map), None: none
    mask_recs = {}                  # per class: the report mask's check (jobs.report_mask)
    n_rows = len(rows_np)
    min_n = 100                     # (a count, not a share: a 0.2 % class of a large set keeps its maps and resolution)
    for k in range(K):
        nk = int((z == k).sum())
        m = r.maps[k]
        r_c = float("nan")
        if m is not None:
            mask_recs[f"class{k + 1}"] = {}
            mk, h1, h2, smask, f_c, r_c_ = class_files(job, r, k, nk >= min_n, apix, mask_diameter(clf), dev,
                                                      record=mask_recs[f"class{k + 1}"], log=log)
            if f_c is not None:
                r_c = r_c_
                fsc_all[f"class{k + 1}"] = f_c.cpu().numpy()
                from .fscset import class_numbers, report_halves      # the FSC set + directional FSC (cFAR)
                rep = report_halves(job.out, f"class{k + 1:02d}_", h1, h2, smask, apix, f"{job.name} class {k + 1}",
                                    mask_diameter(clf), corrected=f_c, resolution_a=r_c, helical=hel is not None,
                                    log=log)
                set_warn += [f"class {k + 1}: {w}" for w in rep.get("warnings", [])]
                set_num[k] = class_numbers(rep)
            maps_np.append(r.maps[k].numpy())
            masks_np.append(smask.cpu().half().numpy())     # (float16: K masks beside K maps on the host)
            del mk, h1, h2, smask
        else:
            maps_np.append(np.zeros((b, b, b), np.float32))
            masks_np.append(None)
        res_cls.append(r_c)
        table.append(dict(cls=k + 1, particles=nk, share=round(nk / n_rows, 4), weight=round(float(post[:, k].sum()), 1),
                          confident=int(((z == k) & (post.max(1) > 0.9)).sum()),
                          max_posterior_hist=posterior_hist(post, z, k),
                          # resolution_a: the class's headline, as Refine3D's - the corrected FSC in its solvent mask
                          # (the curve its map is weighted by); the particle sphere's (classify's) beside it, and the
                          # headline only where no mask FSC was measured (in a focused, symmetry-expanded run the
                          # sphere's can read far coarser than the mask's)
                          resolution_a=(round(r_c, 2) if r_c == r_c else
                                        round(r.res[k], 2) if r.res[k] == r.res[k] and nk >= min_n else None),
                          resolution_sphere_a=round(r.res[k], 2) if r.res[k] == r.res[k] and nk >= min_n else None,
                          resolution_solvent_mask_a=round(r_c, 2) if r_c == r_c else None, **set_num.get(k, {})))
    release_cache()
    for row in table:               # the half-set check of each class (tied to the job's classes by their particles)
        d_ = next((d for d in (repro or {}).get("classes") or [] if d["cls"] == row["cls"]), None)
        if d_ is not None:
            row.update(reproducibility_r=d_["r"], reproducibility=d_.get("verdict"))
    tag = f"{job.name} · {n:,} particles" + (f" ({n_rows:,} copies, {s.sym_expand.upper()})" if s.sym_expand else
                                             f" ({n_rows:,} symmetry copies)" if n_rows != n else "") \
        + f" · {K} classes · {s.res_a:g} Å E-step" + (" · focus" if s.mask else "")
    labels = [f"class {k + 1}" for k in range(K)]
    order = sorted(range(K), key=lambda k: -table[k]["particles"])
    figs = class3d_report(job, tag, s.sym, box_a, apix, r, z, post, maps_np, labels, res_cls, fsc_all, order,
                          masks=masks_np)
    masks_np = None                 # (the float16 masks: only for the map views)
    warnings = list(set_warn)
    if expand_hint:
        warnings.append(expand_hint)
    if relax_warn:
        warnings.append(relax_warn)
    ended, warn_ = classes_ended_empty([row["particles"] for row in table], n_rows, n, repro,
                                       cores=class_cores(z, post, K))
    big = [k for k in range(K) if k + 1 not in ended]          # (abinitio.class_floor: a state of its own)
    warnings += warn_
    if K > 1 and len(big) < 2:
        warnings.append(f"only {len(big)} class(es) kept a state of their own: no heterogeneity found at "
                        f"{s.res_a:g} Å with these settings")
    if repro is not None and repro.get("note"):
        warnings.append(repro["note"])
    elif repro is not None and not repro["pairs"] and len(big) >= 2:
        warnings.append(f"the classes are not reproduced by the half sets on their own: each half set classified alone "
                        f"keeps {repro.get('classes_half1', 0)} / {repro.get('classes_half2', 0)} classes, so no class "
                        f"difference comes back from both. The split is not in the data at {s.res_a:g} A in this mask: "
                        f"classes of a split of one population by noise (often a small class with confident "
                        f"posteriors) do not come back")
    unp = [d for d in (repro or {}).get("classes") or [] if d["r"] is None]
    if repro is not None and repro["pairs"] and unp:
        warnings.append(f"class{'es' if len(unp) > 1 else ''} {', '.join(str(d['cls']) for d in unp)} "
                        f"{'have' if len(unp) > 1 else 'has'} no counterpart in the half sets classified on their own "
                        f"(they kept {repro.get('classes_half1', 0)} / {repro.get('classes_half2', 0)} classes), so "
                        f"{'they are' if len(unp) > 1 else 'it is'} not confirmed by independent particles")
    if repro is not None and repro["pairs"] and repro["reproduced"] < 2:
        rs = ", ".join((f"class {d['cls']} " if "cls" in d else "") + f"{d['r']:.2f} ({d.get('verdict')})"
                       for d in repro["pairs"])
        nr_ = repro.get("null_rms")
        warnings.append(f"the classes are not reproduced by the half sets on their own: each half set classified alone "
                        f"gives class maps whose differences correlate r = {rs} with the other's"
                        + (f", where random splits of the same half sets into groups of the same sizes read r rms "
                           f"{nr_:.2f}" if nr_ is not None else "") +
                        f" (reproduced: r of {REPRO_MIN:g} or more; weak: above the random splits). "
                        + ("A weak difference is a real change that is small at this resolution or in this mask; "
                           if repro.get("weak") else "") +
                        f"try fewer classes, a focus mask on the part that varies or a lower E-step resolution; "
                        f"equal-looking classes of similar size are noise")
    mmp = float(np.median(post.max(1)))
    if K > 1 and mmp < 0.6:
        warnings.append(f"assignments are uncertain (median max posterior {mmp:.2f}): the classes are hardly "
                        "distinguishable at this resolution / in this mask")
    for row in table:
        row["scf"] = figs["class_views"].get(row["cls"])
    from .jobs import _sharpen_job_maps, class_outputs, class_summary
    sharp = _sharpen_job_maps(project, job, s, classes=tuple(x["cls"] for x in table if x["particles"] >= 100), log=log)
    for row in table:
        sr = sharp.get(str(row["cls"]), {})
        if "resolution_a" in sr:
            row.update(sharpened_resolution_a=sr["resolution_a"], b_factor=sr["b_factor"])
    hist = class_outputs(job, r.history, table, tag)
    summ = dict(particles=int(n), rows=int(n_rows), duplicates_removed=n_dup, envelope_a=mask_diameter(clf),
                duplicate_distance_a=round(dist, 1), sym=s.sym, sym_expand=s.sym_expand.upper() or None,
                **({"relax_sym": s.relax_sym.upper()} if relax is not None else {}),
                res_a=s.res_a, reg_t=s.reg_t, mask=s.mask or None, subtract=bool(focus is not None and s.subtract),
                init=s.init, soft=s.soft, class_priors=s.class_priors, priors_equal=not priors,
                **({"reproducibility": repro} if repro is not None else {}),
                **({"classes_ended_empty": ended} if ended else {}),
                **({"reproducibility_not_run": repro_skipped} if repro_skipped else {}),
                **({"helical": hel_info} if hel_info is not None else {}),
                **({"start_mixture": mix} if mix else {}),
                apix=round(apix, 4), box=b, box_iter=r.box_iter, iterations=r.iterations,
                converged=r.converged, median_max_posterior=round(mmp, 3), seconds=round(seconds, 1),
                seconds_load=round(t_load, 1), history=r.history, figures=figs["figures"], warnings=warnings,
                **({"sharpened": sharp} if sharp else {}), **class_summary(project, job, table, hist))
    from . import validation as vl
    from .frames import frame_of, stamp
    fr_ = rf.record(project) if rf is not None else frame_of(project, qj)
    if fr_:                 # a region's frame: every map written with the header origin that puts it on the consensus
        summ["frame"] = fr_
        log(f"[class3d] maps in the region's frame: header origin set on {stamp(job, fr_)} files")
    if band:
        summ[rc.BAND_KEY] = band
    band_warn = []
    for row, r_c in zip(table, res_cls):        # (each class's own crossing, as HeteroRefine's class table)
        rec_ = {}
        if r_c == r_c and rc.start_band_note(rec_, r_c, band, what=f"Class {row['cls']}", warnings=band_warn, log=log):
            row.update(rec_)
    if band_warn:
        summ.setdefault("warnings", []).extend(band_warn)
    best_ = [x["resolution_solvent_mask_a"] for x in table if x.get("resolution_solvent_mask_a")]
    from .jobs import solvent_mask_summary
    solvent_mask_summary(summ, mask_recs)
    from .jobs_class2d import note_blanked
    from .refinecore import reduced_box_note, reduced_box_summary
    note_blanked(clf, summ)                         # images the loader set to zero, a working box below the loaded one
    reduced_box_summary(summ, reduced_box_note(clf))
    vl.attach(project, job, summ, log=log, resolution_a=min(best_) if best_ else None, box_a=box_a, qj=qj, pj=pj, src=src,
              half=half, history=vh, fixed=True, start=vl.start_info(project, rj, src),
              shared=[(s.res_a, "both halves assigned to classes against one pooled reference")],
              selection=f"FSC is selection-dependent: both half sets were assigned to classes against one pooled reference "
                        f"per class, to {s.res_a:g} A, so the class's final half maps are not independent of that "
                        f"choice; {vl.CLASS_ADVICE}.")
    project.set_status(job, "finished", summ)
    log("[class3d] " + ", ".join(f"class {x['cls']}: {x['particles']} ({x['resolution_solvent_mask_a']} A)"
                                 for x in table) + f"; {seconds:.0f}s")
    ses.clf = clf = None             # (the local name too: release_cache below frees
    release_cache()                  # nothing while it holds the spectra)
    return summ


def class3d_report(job, tag, sym, box_a, apix, r: Class3DResult, z, post, maps, labels, res_cls, fsc_all, order,
                   masks=None) -> dict:
    """Figures of a Class3D job (job: a Job, files through job.out, or a folder): map_views (projections / sections
    per class, not masked, with each class's mask outline; map_views_masked: x the masks - plots3d.class_summary_pair;
    maps: the classes' maps before masking, masks: per class or None), progress (populations per iteration, convergence, posterior histogram), fsc (the three largest
    classes; fsc.json holds every class's corrected curve), views_classes (angular distribution per class)."""
    import os
    from . import diagnostics as dg
    from . import plots3d
    from .abinitio import matrix_to_euler
    out_ = job.out if hasattr(job, "out") else (lambda nm: os.path.join(job, nm))
    K = len(maps)
    pops = [int((z == k).sum()) for k in range(K)]
    plots3d.class_summary_pair(out_("map_views.png"), maps, labels, pops, res_cls, tag, masks)
    plots3d.class3d_progress_figure(out_("progress.png"), r.history, post, tag)
    curves = [(labels[k], fsc_all[f"class{k + 1}"]) for k in order if f"class{k + 1}" in fsc_all]
    if curves:
        plots3d.fsc_figure(out_("fsc.png"), curves, box_a, apix, tag,
                           heading="Half-map FSC per class (solvent mask, corrected)")
        dg.write_fsc(out_("fsc.json")[:-5], fsc_all, box_a, title=tag)
    rot, tilt, _ = (x.numpy() for x in matrix_to_euler(r.A))
    big = next((m for m in (maps[k] for k in order) if m is not None), None)      # cylinders start at its surface
    radius = dg.particle_radius(None if big is None else (big > 0.2 * big.max()), apix, box_a)
    dg.write_angdist_bild(out_("angdist.bild"), rot, tilt, box_a, radius)        # ChimeraX, RELION's format
    groups, per = [], {}
    for k in order:
        sel = z == k
        if sel.sum() >= 10:
            st = dg.angular_stats(r.A[torch.as_tensor(sel)], sym)
            # the map counts every row by its probability of this class (one pose per row whatever the class); the
            # statistics and the BILD file stay those of the rows assigned to it
            w = None if post is None or len(post) != len(rot) else np.asarray(post, np.float64)[:, k]
            groups.append((labels[k], rot[sel], tilt[sel], st) if w is None else (labels[k], rot, tilt, st, w))
            dg.write_angdist_bild(out_(f"class{k + 1:02d}_angdist.bild"), rot[sel], tilt[sel], box_a, radius)
            per[k + 1] = st["scf"]
    if groups:
        plots3d.views_grid_figure(out_("views_classes.png"), groups, tag, sym=sym)
    d = os.path.dirname(out_("map_views.png"))
    figs = sorted(f for f in os.listdir(d) if f.endswith(".png") and ".light." not in f)
    return dict(figures=figs, class_views=per)
