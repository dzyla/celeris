# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-tilt corrections from a subtomogram refinement (RELION 5's tomo CtfRefine and the per-tilt part of its frame
alignment). Tilt by tilt, every particle seen in it is cut out of the tilt image afresh - at its refined position, a
large box, no CTF applied (the stacks' crop after the CTF cuts off the CTF's delocalised signal and biased the
defocus fit: a phantom's central tilt came out 2000 Å off, 0 with the large box) - and compared with the projection m
of its own half map at its refined pose (gold standard), x ~ a w m with w = CTF x dose weight of the tilt at the
particle's depth:

    TomoCtfRefine   a defocus offset d per tilt (Å, added to U and V; the depths stay): the maximum over a grid of the
                    profile likelihood (sum_p Re(conj x w_d m) / s2)^2 / (2 sum_p |w_d m|^2 / s2) (+ a parabola), and an
                    amplitude scale a = that ratio at the best offset (rlnCtfScalefactor; median 1 over all series,
                    scale_norm: a series with weaker signal weighs less, as RELION's absolute per-frame scales).
                    An offset is applied only where it is determined: the band's fine end must pass the tilt's first
                    CTF zero (k_hi^2 >= 1 / (lambda dF): inside the first lobe the CTF's shape hardly changes with dF
                    and the free scale takes the rest - a 80-32 A band at 3.5 um ran to the range's edge in 90 % of
                    the tilts and gave the others offsets spread over the whole range), and each half set's best
                    offset must be confirmed by the other half (`offset_check`); every other tilt keeps its input
                    defocus and scale
                    astigmatism: also (z0, A1, A2) per tilt - mean defocus and Cartesian astigmatism, by L-BFGS on
                    the profile likelihood from the grid's best offset, kept where held-out particles (20 % of each
                    half set) gain; dose_bfactor: a B-factor and scale per tilt on top of the dose weight, closed form
                    from the per-shell ratios of each series (column ctf_bfactor, used by TomoExtract and the 3D jobs)
    TomoPolish      a shift per tilt (Å, added to the tilt's alignment shift): the peak of sum_p conj(w m) x / s2
                    within max_shift_a (phase correlation; sub-pixel by a parabola): where the particles really are in
                    that tilt relative to where the alignment puts them; max_grid >= 2: an image warp per tilt instead
                    (tomo_warp: a natural-spline shift field on an n x n grid over the tilt image, displacements as
                    phase ramps on the uncropped spectra, fit to min(1 / d(FSC 0.2), 1 / (1.15 d(FSC 0.143))), the
                    grid chosen by held-out particles): its mean goes into the alignment shift, the rest into the
                    tilt series' warp columns, which TomoExtract applies to every particle position; motion: each
                    particle's 3D trajectory over the dose-ordered tilts as well (tomo_motion: velocities under a
                    prior correlated between neighbours, its strengths chosen by held-out tilts), each half set's
                    particles on their own images after the tilts' fields, the per-image positions in ishifts/

s2 per tilt and shell: the mean |x|^2 of its particles (mostly noise). The corrected tilt series is the job's own
(tilt_series.json + tilts/ + relion/tomograms.star): a TomoExtract job with `tilts` = this job cuts the particles again
with it (picks = the refinement: its refined positions and orientations), and the refinement goes on from those.
"""
from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import ClassVar

import numpy as np
import torch

from . import gpu
from .clock import since
from .engine import ctf_2d, freqs, release_cache
from .jobspec import params_of, settings_of
from .project import logged
from .tomo_ctfrefine_core import (ctf_band, _base_tilts, _make, _noise, _save, _series_name, _setup, band_passes_zero,
    ENVELOPE_B, envelope_profile, first_zero_a, fit_limit, half_indicator, HALF_OFFSET_WARN_PX, HELD_OUT_Z,
    held_out_z, NO_SCRATCH, NUISANCE_Z, offset_check, offset_sums, parabola, per_tilt, polished_already,
    RECUT_CHUNK_BYTES, recut_references, reference_mask, REFERENCE_MASKS, reference_sphere, REFERENCES,
    register_other, scan_with_shift, shift_spectra, shift_window, shifted_copy, signal_power, SIGNAL_POWERS,
    sphere_radius_a, start_shifts, tilt_particles, tilt_shift, tilt_shifts, use_recut)  # noqa: F401
from .tomo_ctfrefine_polish import (_confirm_summary, _fit_halves, _frames, _image_field_summary, _polish_warp,
    check_warp_settings, CONFIRM_WEAK_SHARE, MIN_HALF_PARTICLES, random_split_rule, run_tomo_polish, tomo_polish_job,
    TomoPolishSettings, tw_fit, tw_terms, warp_ladder_of, WARP_REFERENCES)  # noqa: F401


# ------------------------------------------------------------------------------------------------ defocus, scale
DOSE_BFACTOR_OFF = ("per-tilt dose B-factors would be fitted against the other half map, which keeps the half sets "
                    "from staying independent")


@dataclass
class TomoCtfRefineSettings:
    # dose_bfactor: refused: the per-tilt B and scale are fitted against the
    # OTHER half map - a fitted weight of the data across the halves. The sound alternative, each half against its own
    # half map, is biased by the image's own noise in that map (simulated B 0.61 of the truth vs 0.76 - 0.91 against
    # the other half, see dose_bfactor below) and its B would have to be applied per half set in TomoExtract and every
    # 3D job; neither is done. No workflow, preset or manuscript row turned it on (the HIV-1 CA map got worse with it).
    UNSUPPORTED: ClassVar[dict] = {"scratch": NO_SCRATCH,     # (it never took effect)
                                   **{k: DOSE_BFACTOR_OFF for k in ("dose_bfactor", "dose_bfactor_model",
                                                                     "dose_groups")}}
    VERSION: ClassVar[int] = 6          # 2: dose_bfactor_model, defocus_envelope; dose_bfactor against the other half
                                        # map and for every tilt with particles (older jobs: as they ran); 3: the fits'
                                        # references (reference_mask, signal_power, `reference`; older jobs: as they
                                        # ran); 4: `reference` renamed fit_reference (a version-3 job's value kept)
                                        # 5: shift_range_a (older jobs: 0, as they ran); 6: the half-set check's z
                                        # with C's own noise variance (offset_check; older jobs: on P, as they ran)
    scratch: str = "auto"               # not used: the job reads the tilt-series images, not particle stacks, so
                                        # nothing is copied to the scratch disk (values other than auto are refused)
    defocus_range_a: float = 2000.0     # offsets searched per tilt, +- this (Å) about its defocus
    defocus_step_a: float = 50.0        # grid step (Å); the best point refined by a parabola
    shift_range_a: float = 20.0         # each tilt's own image shift allowed for: found first within this range (Å;
                                        # the peak of the tilt's summed correlation with the refinement's half maps,
                                        # as TomoPolish finds it; 0: not looked for), the particles are cut and the
                                        # job's references made at it, and what is left is taken out of each scan.
                                        # The tilt series' shifts are not changed (TomoPolish does that; skipped when
                                        # `tilts` is a TomoPolish of the same refinement). Without it a tilt series
                                        # not yet polished gives blurred references and a correlation whose sign
                                        # turns at high frequency: both half sets confirm a wrong defocus. Simulated
                                        # (49 particles, 31 tilts, defocus off 700 Å rms, fit to 8.5 Å, 3 seeds),
                                        # defocus error rms after the fit, shifts off 2 Å rms per axis: 260 / 459 /
                                        # 591 -> 109 / 344 / 289 Å; 4 Å: 835 / 646 / 893 -> 108 / 344 / 280 (TomoPolish
                                        # first: 109 / 344 / 279); exact shifts: unchanged. Taking the shift out of
                                        # the scan alone (references as before) gave 982 / 698 / 1164 at 4 Å. Jobs
                                        # made before settings version 5: 0
    signal_power: str = "halves"        # the defocus scan's signal power P(d) = sum w_d^2 |m|^2: "halves" = from the two
                                        # half maps' projections, Re(m1 conj m2), noise-free, with C(d) against the
                                        # other half and weighted by the references' FSC filter alike; "reference" =
                                        # |m|^2 of one half map, which holds that map's noise. One tilt, 49 exact
                                        # images, references with FSC 0.143 at 11 Å: offsets at 0 / 30 / 60 / 90
                                        # e/Å^2 -143 / +301 / +633 / +845 Å (reference) vs +17 / -36 / +67 / +7 (+-80;
                                        # halves); on the simulated series below the same (mean +24 vs +27 Å). Jobs
                                        # made before settings version 3: reference
    fit_reference: str = "auto"         # the references of the per-tilt fits: "refinement" (its half maps), "recut"
                                        # (half maps reconstructed from the particles cut again at the fit's box -
                                        # one more pass over the tilt images), "auto" (recut when the stacks were
                                        # cropped below the fit's box: the refinement's half maps then carry the
                                        # crop's oscillating transfer). Simulated series (36 particles 320 Å apart,
                                        # 1.5 um, star = truth, crop 112 of 192 Å, 0 - 90 e/Å^2; mean offset at < 30 /
                                        # >= 60 e/Å^2, trend over 0 - 90): refinement + solvent mask -88 / +45 Å, +192
                                        # Å; refinement + sphere -55 / +47, +153; recut + solvent +47 / +181, +191;
                                        # recut + sphere +27 / +32, -7; stacks not cropped, refinement + sphere +38 /
                                        # +43, +2 (scatter of single tilts 50 - 70 Å; tests/test_tomo_sta_fixes).
                                        # Jobs made before settings version 3: refinement
    reference_mask: str = "sphere"      # the references' mask: "sphere" (1.2 x the particle's radius, soft edge) or
                                        # "solvent" (the refinement's mask: a tight one cuts the particle's low-
                                        # resolution density, the data held 1.5x the model's signal at 32 Å, and the
                                        # defocus followed it with the dose - numbers at reference). Jobs made before
                                        # settings version 3: solvent
    defocus_envelope: bool = False      # the defocus scan with each tilt's signal envelope exp(-B k^2 / 4) profiled out
                                        # (B beyond the dose weight, chosen per offset). One tilt, 300 particles, 1.5
                                        # um, extra B 720 Å^2: offset +89 -> -3 Å (tests/test_tomo_ctf_identifiable).
                                        # Whole simulated series (extra B 0 -> 720 Å^2 over 0 -> 90 e/Å^2): mean FSC to
                                        # the truth 8.6 - 16 Å 0.378 -> 0.396 (121 particles) but 0.290 -> 0.276 (144,
                                        # neighbours in the boxes), the offsets moved up at every tilt: off
    fit_scale: bool = True              # also the tilts' amplitude scales (rlnCtfScalefactor)
    scale_norm: str = "all"             # scales relative to: "all" (median 1 over all series: a series with weaker
                                        # signal weighs less; HIV CA 3.70 -> 3.69 Å) or
                                        # "series" (median 1 in each)
    max_res_a: float = 0.0              # finest resolution used (Å; 0: the refinement's)
    min_res_a: float = 30.0             # coarsest resolution used (Å)
    bin: float = 0.0                    # binning of the tilt images for the fit (0: the extraction's)
    box: int = 0                        # box (binned pixels) the particles are cut in, large enough for the CTF's
                                        # delocalisation (0: the extraction's box, before its crop)
    min_particles: int = 20             # tilts seen by fewer particles keep their values
    local_shifts: bool = True           # particles cut at the refinement's per-image shifts too (its local motion)
    astigmatism: bool = False           # also each tilt's astigmatism: mean defocus and Cartesian astigmatism (A1, A2)
                                        # refined from the grid's best defocus, kept where held-out particles gain
    dose_bfactor: bool = False          # also a B-factor per tilt on top of the dose weight, with its scale (closed form
                                        # per series, Polish's solver; relative: the best tilt 0), from every tilt seen
                                        # by min_particles (not only those whose defocus was fitted: at ~10 Å most
                                        # tilts' bands lie inside the first CTF lobe), against the other half map (the
                                        # own half map holds the image's own noise: simulated B came out at 0.61 of
                                        # the truth, 0.76 - 0.91 against the other half); used in the extraction's
                                        # weights (w) and the 3D jobs' (w^2)
    dose_bfactor_model: str = "dose"    # dose_bfactor's model: "dose" = B = slope x pre-exposure, one slope per tilt
                                        # series (signal lost faster or slower than the dose weight says), "ssnr" =
                                        # a B per dose group of all series from the group's SSNR against the half
                                        # maps (dose_group_bfactors; B non-decreasing with the dose; simulated series
                                        # below, 2 seeds: r 0.94 / 0.94 with the truth, B too low at high dose - 382 /
                                        # 463 Å^2 at 85 e/Å^2 for 680 -; mean FSC to the truth shells 3 - 13 / 8 - 13
                                        # 0.582 / 0.392 and 0.588 / 0.405 vs "dose" 0.582 / 0.391, 0.589 / 0.404, no
                                        # B 0.592 / 0.400, 0.588 / 0.391), or "tilt" = a free B per tilt. Simulated series (extra B 0 -> 720 Å^2 over 0 -> 90
                                        # e/Å^2): "dose" r 1.000 with the truth, 657 Å^2 at 90 e/Å^2 (121 particles;
                                        # 549 with 144); "tilt" r 0.93 / 0.62 (one tilt's particles fit B to +-100 -
                                        # 200 Å^2). Whether the weights help the map was not settled there: mean FSC to
                                        # the truth 8.6 - 16 Å at the star's defocus, dose weight alone / fitted B /
                                        # true B: 0.301 / 0.359 / 0.359 (144 particles), 0.400 / 0.376 / 0.371 (121)
    dose_groups: int = 8                # dose_bfactor_model "ssnr": number of dose groups (all series pooled)
    holdout: float = 0.2                # share of each half set's particles held out to judge the astigmatism
    gpus: str = "auto"                  # "auto": one free GPU; "any:n" / "all" / "0,2": the tilt series shared among
                                        # them for the per-tilt fits (each GPU its own half-map references; the same
                                        # fits)


    @classmethod
    def migrate(cls, params: dict, from_version: int) -> dict:
        p = dict(params)
        # each clause keyed on its key, not on from_version: it holds whatever VERSION the class has
        if "fit_reference" not in p and p.get("reference") in REFERENCES:   # version 3 named it `reference`
            p["fit_reference"] = p["reference"]
        for key, old in (("dose_bfactor_model", "tilt"),       # made before dose_bfactor_model: a free B per tilt
                         ("fit_reference", "refinement"),      # made before fit_reference / reference_mask /
                         ("signal_power", "reference"),        # signal_power: as they ran
                         ("reference_mask", "solvent"),
                         ("shift_range_a", 0.0)):               # made before shift_range_a: no nuisance shift
            if key not in p:
                p[key] = old
        return p


BFACTOR_MODELS = ("dose", "ssnr", "tilt")
SHIFT_WARN_PX = 0.5                 # median nuisance shift (fit pixels) above which the summary says to polish


def check_bfactor_model(s) -> None:
    if getattr(s, "dose_bfactor", False):
        raise ValueError("TomoCtfRefine does not fit dose B-factors: they would be fitted against the other half map, "
                         "which keeps the half sets from staying independent; run it with dose_bfactor off.")
    m = getattr(s, "dose_bfactor_model", "tilt")
    if m not in BFACTOR_MODELS:
        raise ValueError(f"dose_bfactor_model must be one of {', '.join(BFACTOR_MODELS)}, not {m!r}")


def tomo_ctfrefine_job(project, stacks, tilts, s: TomoCtfRefineSettings, label: str = ""):
    check_bfactor_model(s)
    return _make(project, "TomoCtfRefine", stacks, tilts, s, label)


def ctf_cartesian(p: torch.Tensor, dq: torch.Tensor, optics, kx: torch.Tensor, ky: torch.Tensor) -> torch.Tensor:
    """CTF (n, F) of particles p (n, 6: U, V, angle, phase shift, -, scale) at band frequencies kx, ky (F,) 1/Å, with
    a change dq = (dz, dA1, dA2) Å of the mean defocus z0 = (U + V) / 2 and the Cartesian astigmatism A1 = (U - V) / 2
    cos 2 angle, A2 = (U - V) / 2 sin 2 angle (the defocus at frequency angle phi is z0 + A1 cos 2 phi + A2 sin 2 phi:
    engine.ctf_2d's, without its singularity in the angle at U = V). Differentiable in dq."""
    lam, cs = optics.wavelength, optics.cs_mm * 1e7
    k3 = math.atan(optics.q0 / math.sqrt(1 - optics.q0 ** 2))
    s2 = kx * kx + ky * ky
    phi = torch.atan2(ky, kx)
    th = torch.deg2rad(p[:, 2])
    a = 0.5 * (p[:, 0] - p[:, 1])
    z0 = 0.5 * (p[:, 0] + p[:, 1]) + dq[0]
    A1, A2 = a * torch.cos(2 * th) + dq[1], a * torch.sin(2 * th) + dq[2]
    df = z0[:, None] + A1[:, None] * torch.cos(2 * phi)[None] + A2[:, None] * torch.sin(2 * phi)[None]
    chi = math.pi * lam * df * s2[None] - 0.5 * math.pi * cs * lam ** 3 * (s2 * s2)[None] + k3 + \
        torch.deg2rad(p[:, 3])[:, None]
    return p[:, 5, None] * torch.sin(chi)


def fit_sums(x: torch.Tensor, mm: torch.Tensor, isig, dwb, hw, mo: torch.Tensor | None = None,
             cw: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The astigmatism / B fits' per-sample sums of one tilt: R = hw Re(conj(x) m) dwb / s2, Q = hw |m|^2 dwb^2 /
    s2 with m the particle's own half map's projection mm; mo given (signal_power halves): R against the other half
    map's mo times the references' filter cw, Q = hw Re(mm conj(mo)) dwb^2 / s2 - none of either map's noise in Q, as
    the defocus scan's (offset_sums). One half map's |m|^2 holds that map's noise: R / Q fell below the amplitude."""
    if mo is None:
        return (x.conj() * mm).real * isig * dwb * hw, mm.abs() ** 2 * isig * dwb * dwb * hw
    R = (x.conj() * mo).real * isig * dwb * hw
    if cw is not None:
        R = R * cw
    return R, (mm * mo.conj()).real * isig * dwb * dwb * hw


def fit_astigmatism(R: torch.Tensor, Q: torch.Tensor, p: torch.Tensor, optics, kx, ky, d0: float,
                    holdout: np.ndarray, iters: int = 200) -> tuple[np.ndarray, float]:
    """One tilt's (dz, dA1, dA2) (Å) from (d0, 0, 0) maximising the profile likelihood (sum R c)^2 / sum Q c^2 of its
    particles (R = hw Re(conj(x) m) dose / s2, Q = hw |m|^2 dose^2 / s2, c = ctf_cartesian) on the particles not held
    out; kept when the held-out ones gain likelihood (2 a C - a^2 P, a from the others), then refitted on all.
    Returns (dq, held-out gain in nats; dq = (d0, 0, 0) when it does not gain)."""
    dev = R.device
    q0 = np.array([d0, 0.0, 0.0])
    ho = torch.as_tensor(holdout, device=dev)
    use_ho = 5 <= int(holdout.sum()) <= len(holdout) - 5

    def fit(sel, start):
        u = torch.zeros(3, device=dev, requires_grad=True)
        st = torch.as_tensor(np.asarray(start, np.float32), device=dev)
        opt = torch.optim.LBFGS([u], lr=1.0, max_iter=iters, line_search_fn="strong_wolfe")
        Rs, Qs, ps = R[sel], Q[sel], p[sel]

        def closure():
            opt.zero_grad()
            c = ctf_cartesian(ps, st + 100.0 * u, optics, kx, ky)          # steps of 100 Å
            C, P = (Rs * c).sum(), (Qs * c * c).sum()
            f = -torch.where((C > 0) & (P > 0), C * C / P.clamp_min(1e-30), C * 0)
            f.backward()
            return f
        opt.step(closure)
        return (st + 100.0 * u).detach().cpu().numpy().astype(np.float64)

    def ll(dq, tr, te):
        with torch.no_grad():
            dqt = torch.as_tensor(np.asarray(dq, np.float32), device=dev)
            c = ctf_cartesian(p, dqt, optics, kx, ky)
            C, P = (R * c).sum(1), (Q * c * c).sum(1)
            a = float(C[tr].sum() / P[tr].sum().clamp_min(1e-30))
            return 2 * a * float(C[te].sum()) - a * a * float(P[te].sum())
    if not use_ho:
        return fit(torch.ones(len(R), dtype=torch.bool, device=dev), q0), 0.0
    tr = ~ho
    dq = fit(tr, q0)
    gain = ll(dq, tr, ho) - ll(q0, tr, ho)
    if gain <= 0:
        return q0, gain
    return fit(torch.ones(len(R), dtype=torch.bool, device=dev), dq), gain


def tilt_bfactors(y: torch.Tensor, wgt: torch.Tensor, k: torch.Tensor, iters: int = 20, dose=None):
    """Per-tilt signal ratio y (n, K) with weights wgt (n, K) on shells k (1/Å) = c(k) s_i exp(-B_i k^2 / 4):
    alternating weighted least squares (B on a 5 Å^2 grid, c(k) per shell; Polish's per-frame solver with per-tilt
    weights). dose (n,) e/Å^2 given: B_i = beta x dose_i, one slope beta for all n tilts (a grid of 0.1 Å^2 per
    e/Å^2; dose_bfactor_model "dose" - a B per tilt from one tilt's particles was too noisy to apply, see
    TomoCtfRefineSettings). Returns s (largest 1), B (lowest 0) - relative: a B common to all tilts moves into c - and
    c (dose_bfactors also returns the slope)."""
    if dose is not None:
        return dose_bfactors(y, wgt, k, dose, iters)[:3]
    Bs = torch.arange(-500.0, 3000.0, 5.0, device=y.device)
    E = torch.exp(-Bs[:, None] * (k ** 2)[None] / 4)                                 # (nB, K)
    c = (wgt * y).sum(0) / wgt.sum(0).clamp_min(1e-30)
    n = len(y)
    B = torch.zeros(n, device=y.device)
    w3 = wgt[:, None]                                                                # (n, 1, K)
    for _ in range(iters):
        ce = c[None] * E                                                             # (nB, K)
        sc = (w3 * y[:, None] * ce[None]).sum(-1) / (w3 * ce[None] ** 2).sum(-1).clamp_min(1e-30)   # (n, nB)
        err = (w3 * (y[:, None] - sc[..., None] * ce[None]) ** 2).sum(-1)
        b = err.argmin(1)
        s = sc[torch.arange(n, device=y.device), b]
        B_new = Bs[b] - Bs[b].min()
        e = s[:, None] * torch.exp(-B_new[:, None] * k[None] ** 2 / 4)
        c = (wgt * y * e).sum(0) / (wgt * e * e).sum(0).clamp_min(1e-30)
        if bool((B_new == B).all()):
            break
        B = B_new
    m = float(s.max()) if float(s.max()) > 0 else 1.0
    return s / m, B_new, c * m


def dose_group_bfactors(Ysh: np.ndarray, Wsh: np.ndarray, use: np.ndarray, dose: np.ndarray, box_a: float,
                        groups: int = 8, log=None, Xsh: np.ndarray | None = None,
                        S2sh: np.ndarray | None = None) -> dict:
    """dose_bfactor_model "ssnr": the tilts of all series pooled into `groups` groups by accumulated dose (quantiles
    of the pre-exposure); per group and shell, from each image against the projection of the OTHER half map at its
    pose (Ysh = sum Re(conj x model), CTF-weighted; RELION's per-frame B-factor weighting estimates the same from
    per-frame half-map FSCs), the signal amplitude relative to the model's, Ysh / Wsh (Wsh: the model's power, from
    the product of the two half maps' projections, without their noise), times sqrt(N / N_g): the noise power per
    sample of all tilts over the group's (each tilt's from its data power S2sh and the share of it the model does not
    explain, 1 - Ysh^2 / (Wsh Xsh)). y_g(k)^2 is then the group's SSNR over the SSNR its present weights assume, the
    3D jobs weighing every tilt with one noise power per shell (with equal noise in every group: the plain amplitude
    ratio). Xsh / S2sh None: that amplitude ratio. Smoothed over frequency as c(k) s_g exp(-B_g k^2 / 4) (tilt_bfactors: a free B per group, no
    dose law imposed); each tilt gets B interpolated at its dose between the groups' mean doses, and its own scale.
    The weights w (extraction) and w^2 (3D jobs) take B as every other dose_bfactor model's. Returns dict(B (T,), c
    (ns,), nfac (T, ns): each tilt's group factor sqrt(N / N_g) (1 without Xsh), groups: [(mean dose, B, tilts)])."""
    rows = np.flatnonzero(use)
    G = int(max(2, min(groups, len(rows))))
    edges = np.quantile(dose[rows], np.linspace(0, 1, G + 1))
    gi = np.clip(np.searchsorted(edges, dose[rows], side="right") - 1, 0, G - 1)
    keep = [g for g in range(G) if (gi == g).any()]
    Yg = np.stack([Ysh[rows[gi == g]].sum(0) for g in keep])
    Wg = np.stack([Wsh[rows[gi == g]].sum(0) for g in keep])
    ok = (Wg > 0).all(0)
    ok[0] = False
    ks = np.flatnonzero(ok)
    y = Yg[:, ok] / np.maximum(Wg[:, ok], 1e-30)
    if Xsh is not None and S2sh is not None:   # x sqrt(mean noise / the group's noise): the SSNR, not the amplitude
        X_, Y_, W_ = Xsh[rows][:, ok], Ysh[rows][:, ok], np.maximum(Wsh[rows][:, ok], 1e-30)
        frac = np.clip(1 - Y_ ** 2 / W_ / np.maximum(X_, 1e-30), 1e-3, 1)   # each tilt's noise share of its power
        Nt = S2sh[rows][:, ok] * frac                                         # its noise power per sample
        Ng = np.stack([(Nt[gi == g] * X_[gi == g]).sum(0) / np.maximum(X_[gi == g].sum(0), 1e-30) for g in keep])
        Nall = (Nt * X_).sum(0) / np.maximum(X_.sum(0), 1e-30)
        nf = np.sqrt(Nall[None] / np.maximum(Ng, 1e-30))                   # (groups, K)
        y = y * nf
    else:
        nf = np.ones_like(y)
    y = torch.as_tensor(y, dtype=torch.float32)
    sg, Bg, c = tilt_bfactors(y, torch.as_tensor(Wg[:, ok], dtype=torch.float32),
                              torch.as_tensor(ks / box_a, dtype=torch.float32))
    md = np.array([dose[rows[gi == g]].mean() for g in keep])
    o = np.argsort(md)
    # signal lost to exposure only grows with it: B non-decreasing in dose (pool-adjacent-violators, each group
    # weighted by its information on B, sum W k^4 y^2). Unconstrained, the last group of a simulated series (85 e/Å^2,
    # little signal left past 20 Å) fitted B ~100 below the first and moved every other group up by it.
    info = (Wg[:, ok] * (ks / box_a) ** 4 * np.maximum(y.numpy(), 0) ** 2).sum(1)[o]
    Bm = monotone_increasing(Bg.numpy()[o].astype(np.float64), np.maximum(info, 1e-30))
    # each tilt's B at its dose: linear between the groups' mean doses and beyond the first / last along the end
    # segments (held at the end values, the first tilts of each group below its mean read 5 % high in scale)
    mdo = md[o]
    B = np.zeros(len(dose))
    B[rows] = np.interp(dose[rows], mdo, Bm)
    if len(mdo) > 1:
        lo, hi = dose[rows] < mdo[0], dose[rows] > mdo[-1]
        B[rows[lo]] = Bm[0] + (dose[rows[lo]] - mdo[0]) * (Bm[1] - Bm[0]) / max(mdo[1] - mdo[0], 1e-9)
        B[rows[hi]] = Bm[-1] + (dose[rows[hi]] - mdo[-1]) * (Bm[-1] - Bm[-2]) / max(mdo[-1] - mdo[-2], 1e-9)
    b0 = min(float(B[rows].min()), float(Bm.min()))
    Bm -= b0
    B[rows] -= b0
    Bg = torch.as_tensor(np.empty_like(Bm)).index_put_((torch.as_tensor(o),), torch.as_tensor(Bm))
    # c(k) and the groups' scales again at these B (alternating least squares): c from the free fit belongs to its
    # own B, and the constraint or the shift to 0 left it tilted with k (the first tilts' scales 1.15 for a true 1)
    wg_, kk_ = torch.as_tensor(Wg[:, ok], dtype=torch.float64), torch.as_tensor(ks / box_a, dtype=torch.float64) ** 2
    y64, Eg = y.double(), torch.exp(-Bg.double()[:, None] * kk_[None] / 4)
    c = c.double()
    for _ in range(20):
        sg = (wg_ * y64 * c[None] * Eg).sum(1) / (wg_ * (c[None] * Eg) ** 2).sum(1).clamp_min(1e-30)
        e_ = sg[:, None] * Eg
        c = (wg_ * y64 * e_).sum(0) / (wg_ * e_ ** 2).sum(0).clamp_min(1e-30)
    cf = np.zeros(Wsh.shape[1])
    cf[ok] = c.numpy()
    # each tilt's noise factor sqrt(Nbar / N) at its dose as its B: log nf_g between the groups' mean doses (the end
    # groups' values beyond them) - its scale is fitted to Y / C x it, as c(k) was to the groups' y
    lnf = np.log(np.maximum(nf[o], 1e-30))
    nfac = np.ones(Wsh.shape)
    nfac[np.ix_(rows, np.flatnonzero(ok))] = np.exp(np.stack([np.interp(dose[rows], mdo, lnf[:, j])
                                                              for j in range(lnf.shape[1])], 1))
    out = dict(B=B, c=cf, nfac=nfac, groups=[(round(float(md[j]), 1), round(float(Bg[j]), 1), int((gi == keep[j]).sum()))
                                  for j in o])
    if log:
        log("dose groups (mean dose e/Å^2, B Å^2, tilts): " + "; ".join(f"{d:g}: {b:g} ({n})" for d, b, n in
                                                                          out["groups"]))
    return out


def ssnr_tilt_scales(Y: torch.Tensor, C: torch.Tensor, B: torch.Tensor, c: torch.Tensor,
                     k: torch.Tensor, nfac: torch.Tensor | None = None) -> torch.Tensor:
    """dose_bfactor_model ssnr: each tilt's scale s_t under the dose groups' B and c(k), fitted to its sums in the
    group fit's own normalisation: y = Y / C (C: the product of the two half maps' projections, signal only), weights
    C, model c(k) s_t exp(-B_t k^2 / 4). Y / W (W: one half map's |m|^2, its noise included, the noise share rising
    with frequency) made s_t an FSC-weighted mean whose weights moved to low frequency with the dose (relative scale
    0.81 / 1.00 / 1.11 at 0 / 45 / 90 e/Å^2 for a true 1). nfac (n, K): each tilt's group factor sqrt(Nbar / N_g)
    (dose_group_bfactors), by which c(k) was fitted too - without it, late tilts noisier at high frequency gave 0.797
    / 1.000 / 1.052. Y, C (n, K), B (n,), c (K,), k (K,) 1/Å."""
    Y, C, B, c, k = (torch.as_tensor(v, dtype=torch.float64) for v in (Y, C, B, c, k))
    wgt = C.clamp_min(0)
    y = torch.where(C > 0, Y / C.clamp_min(1e-30), torch.zeros_like(Y))
    if nfac is not None:
        y = y * torch.as_tensor(nfac, dtype=torch.float64)
    e = c[None] * torch.exp(-B[:, None] * k[None] ** 2 / 4)
    sc = (wgt * y * e).sum(1) / (wgt * e * e).sum(1).clamp_min(1e-30)
    return sc.clamp_min(1e-3 * float(sc.max()))


def monotone_increasing(v: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted least-squares non-decreasing fit to v (pool-adjacent-violators)."""
    vals, wts, cnt = [], [], []
    for x, q in zip(v, w):
        vals.append(float(x)); wts.append(float(q)); cnt.append(1)
        while len(vals) > 1 and vals[-2] > vals[-1]:
            q2 = wts[-2] + wts[-1]
            vals[-2] = (vals[-2] * wts[-2] + vals[-1] * wts[-1]) / q2
            wts[-2] = q2; cnt[-2] += cnt[-1]
            del vals[-1], wts[-1], cnt[-1]
    return np.repeat(vals, cnt)


def dose_bfactors(y: torch.Tensor, wgt: torch.Tensor, k: torch.Tensor, dose, iters: int = 20) -> tuple:
    """tilt_bfactors with B_i = beta x dose_i: per slope on the grid the tilts' scales in closed form and the summed
    weighted error; c(k) alternated with the best slope. Returns (s, B, c, beta Å^2 per e/Å^2)."""
    dose = torch.as_tensor(np.asarray(dose, np.float32), device=y.device)
    betas = torch.arange(-30.0, 60.0 + 1e-3, 0.1, device=y.device)                    # Å^2 per e/Å^2
    k2 = (k ** 2)[None, None] / 4
    c = (wgt * y).sum(0) / wgt.sum(0).clamp_min(1e-30)
    beta = None
    for _ in range(iters):
        E = torch.exp(-betas[:, None, None] * dose[None, :, None] * k2) * c[None, None]   # (nb, n, K): c e^{-B k^2/4}
        sc = (wgt[None] * y[None] * E).sum(-1) / (wgt[None] * E * E).sum(-1).clamp_min(1e-30)   # (nb, n)
        err = (wgt[None] * (y[None] - sc[..., None] * E) ** 2).sum((-1, -2))         # (nb,)
        j = int(err.argmin())
        s = sc[j]
        e = s[:, None] * torch.exp(-betas[j] * dose[:, None] * k2[0])
        c = (wgt * y * e).sum(0) / (wgt * e * e).sum(0).clamp_min(1e-30)
        if beta is not None and float(betas[j]) == beta:
            break
        beta = float(betas[j])
    B = betas[j] * dose
    B = B - B.min()
    m = float(s.max()) if float(s.max()) > 0 else 1.0
    return s / m, B, c * m, float(betas[j])


def scale_norm(rel: np.ndarray, levels: dict, scale: np.ndarray, ts: np.ndarray, fitted: np.ndarray,
               how: str = "all") -> np.ndarray:
    """Per-tilt relative scales rel (median 1 in each series) -> how = "all": times each series' level (levels {series:
    median amplitude ratio data / model}) over the median ratio of all fitted tilts, so the series keep their own
    levels as RELION's absolute per-frame scales (a series with weaker signal weighs less); "series": unchanged."""
    if how != "all" or not levels:
        return rel
    g = float(np.median(scale[fitted & (scale > 0)]))
    out = np.asarray(rel, np.float64).copy()
    for k, v in levels.items():
        out[ts == k] *= v / g
    return out


def _astig_to_uva(u, v, ang_deg, dq):
    """(U, V, angle) of tilts after a change dq (T, 3) of (z0, A1, A2)."""
    th = np.radians(ang_deg)
    a = 0.5 * (u - v)
    z0 = 0.5 * (u + v) + dq[:, 0]
    A1, A2 = a * np.cos(2 * th) + dq[:, 1], a * np.sin(2 * th) + dq[:, 2]
    m = np.hypot(A1, A2)
    return z0 + m, z0 - m, np.degrees(0.5 * np.arctan2(A2, A1))


@logged
def run_tomo_ctfrefine(project, job, log=print) -> dict:
    from . import tomo_warp as tw
    from .abinitio import half_plane_weight
    from .tomo_extract import dose_weight
    from . import tomo_refine as tf_r
    job = project.job(job)
    s = settings_of(job, TomoCtfRefineSettings)
    check_bfactor_model(s)
    t0 = time.time()
    S, rj, refs, band, box, bin_, box_a, hi, base, dev, fsc = _setup(
        project, job, s, log=log, own_references=lambda S_, ba: not (use_recut(s, S_, ba) or
                                                                     reference_mask(s) == "sphere"))
    halves = refs_for = None
    recut = use_recut(s, S, box_a)
    sphere = reference_mask(s) == "sphere"
    # the tilts' own shifts first (settings version 5): the particles are cut and the references made at them
    shift_range = float(getattr(s, "shift_range_a", 0.0) or 0.0)
    T = len(base.tilts["ts"])
    pre_shift, geo = np.zeros((T, 2)), base
    if shift_range > 0 and polished_already(project, job):
        log(f"[{job.name}] tilts = a TomoPolish of {rj.name}: its shifts are these half maps' (none looked for)")
    elif shift_range > 0:
        from . import tomo_refine as tf_s
        own = refs
        if own is None:
            own = gpu.retry_on_oom(
                lambda: tf_s.own_half_references(project, rj, S, box, dev, apix=box_a / box),
                lambda: tf_s.own_half_references(project, rj, S, box, dev, apix=box_a / box, pad=1),
                on_oom=lambda e_: log(f"[{job.name}] no GPU memory for 2x-padded references at box {box}: unpadded "
                                      "(gridding-corrected)"))[0]
        pre_shift, _ = tilt_shifts(project, job, s, S, rj, own, band, box, bin_, box_a, base, dev, shift_range, log)
        del own
        release_cache()
        if pre_shift.any():
            geo = shifted_copy(base, pre_shift)
    if recut or sphere:                       # the fits' references made again (settings version 3)
        if recut:                             # from the particles cut again at the fit's box (on this GPU alone)
            h1_, h2_, solvent = gpu.retry_on_oom(
                lambda: recut_references(project, job, s, S, rj, band, box, bin_, box_a, dev, ctf_set=geo,
                                         log=log),
                lambda: recut_references(project, job, s, S, rj, band, box, bin_, box_a, dev, ctf_set=geo,
                                         log=log, pad=1),
                on_oom=lambda e_: log(f"[{job.name}] no GPU memory for 2x-padded reconstructions at box {box}: "
                                      "unpadded (gridding-corrected)"))
        else:
            h1_, h2_, solvent = tf_r.half_maps_at(project, rj, S, box, dev, apix=box_a / box)
        m_ = reference_sphere(rj, S, box, box_a, dev) if sphere else solvent
        if sphere:
            log(f"[{job.name}] references in a sphere of radius {sphere_radius_a(rj, S, box, box_a):.0f} Å, not "
                f"the refinement's solvent mask")
        halves = (h1_.cpu(), h2_.cpu(), m_.cpu(), solvent.cpu())
        del h1_, h2_, m_, solvent

        # the references 2x-padded, else unpadded - decided once here, on the calling thread: the other
        # GPUs' workers (per_tilt) make theirs at the same padding with no retry of their own (release_after_oom
        # empties the allocator's cache, never from a worker while the other GPUs' kernels run)
        refs, fsc = gpu.retry_on_oom(
            lambda: tf_r.references_from_halves(*halves[:3], dev, pad=2),
            lambda: tf_r.references_from_halves(*halves[:3], dev, pad=1),
            on_oom=lambda e_: log(f"[{job.name}] no GPU memory for 2x-padded references at box {box}: unpadded "
                                  "(gridding-corrected)"))
        pad_ = refs[0].pad
        refs_for = lambda d_: tf_r.references_from_halves(*halves[:3], d_, pad=pad_)   # noqa: E731
    fy, fx = freqs(box, dev)
    kk = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shb = torch.round(kk[band]).long()
    ns = int(shb.max()) + 1
    bh = box // 2 + 1
    deltas = np.arange(-s.defocus_range_a, s.defocus_range_a + 1e-6, s.defocus_step_a)
    D = len(deltas)
    score = np.zeros((T, D))
    ratio = np.ones((T, D))
    count = np.zeros(T, np.int64)
    hol = tw.holdout_split(S.half.numpy(), s.holdout)
    dq = np.zeros((T, 3))
    astig_gain = np.full(T, np.nan)
    Ysh, Wsh = np.zeros((T, ns)), np.zeros((T, ns))              # per tilt and shell: sum R c, sum Q c^2
    Xsh, Csh = np.zeros((T, ns)), np.zeros((T, ns))              # (ssnr) sum |x|^2, sum Re(m conj mo) c^2
    S2sh = np.zeros((T, ns))                                     # (ssnr) the data's power per sample
    ssnr = bool(s.dose_bfactor) and getattr(s, "dose_bfactor_model", "dose") == "ssnr"
    envelope = bool(getattr(s, "defocus_envelope", False))
    halves_power = signal_power(s) == "halves"
    wf = torch.sqrt((2 * fsc / (1 + fsc)).clamp(0, 1).nan_to_num(0)).float().cpu() if torch.is_tensor(fsc) else \
        torch.sqrt(torch.as_tensor(np.clip(np.nan_to_num(2 * np.asarray(fsc) / (1 + np.asarray(fsc))), 0, 1),
                                   dtype=torch.float32))                  # the references' filter (references_from_halves)

    def make(d, bd):                                             # one GPU's frequency grids on its band
        fy_, fx_ = freqs(box, d)
        kk_ = torch.sqrt(fy_[:, None] ** 2 + fx_[None, :] ** 2)
        shb_ = torch.round(kk_[bd]).long()
        return dict(dev=d, band=bd, fy=fy_, fx=fx_, shb=shb_, kb=(kk_ / box_a)[bd],
                    cw=wf.to(d)[shb_.clamp_max(len(wf) - 1)] if halves_power else None,
                    kxb=fx_[None, :].expand(box, bh)[bd] / box_a, kyb=fy_[:, None].expand(box, bh)[bd] / box_a,
                    hw=half_plane_weight(fx_, bd), bix=torch.nonzero(bd.reshape(-1)).squeeze(1))

    win = shift_window(box, box_a / box, shift_range) if shift_range > 0 else None

    def fit(c, r, x, mm, p, dose, info):                         # one tilt: its score over the defocus offsets
        d = c["dev"]
        isig = _noise(x, c["shb"], ns)
        op = S.optics_of(info["ts"])                             # this tilt series' optics
        dw = dose_weight(c["kb"], torch.tensor([dose], device=d), op.voltage_kv)[0]
        dfz = float(p[:, :2].mean())                             # the tilt's own defocus (Å; particles' depths in)
        zero = first_zero_a(dfz, op.wavelength)
        out = dict(score=np.zeros(D), ratio=np.ones(D), count=len(x), zero_a=zero)
        h1 = half_indicator(np.asarray(S.half[info["seen"]]))
        if not band_passes_zero(hi, dfz, op.wavelength):         # inside the first lobe: not determined, not fitted
            out["refused"] = "band"
        elif h1 is None:                                         # one half set alone in this tilt: nothing to confirm
            out["refused"] = "halves"
        else:
            h1 = torch.as_tensor(h1, device=d)
            hp = dict(mo=mm, cw=c["cw"]) if halves_power else {}
            mc = info["mo"] if halves_power else mm              # halves: C against the other half map
            def scan(xx):
                if envelope:                                     # the tilt's own envelope profiled out (version 2)
                    accs = offset_sums(xx, mc, isig, h1, p, op, c["fy"], c["fx"], box_a, c["band"], dw, deltas,
                                       shb=c["shb"], ns=ns, var=zvar, **hp)
                    return envelope_profile(accs, np.arange(ns) / box_a)[0], accs.sum(2)
                a_ = offset_sums(xx, mc, isig, h1, p, op, c["fy"], c["fx"], box_a, c["band"], dw, deltas, var=zvar,
                                 **hp)
                return a_, a_
            if win is not None:                                  # the tilt's own shift out of the scan (version 5)
                def model(dlt):
                    q = p.clone()
                    q[:, :2] += dlt
                    wm = ctf_band(q, op, c["fy"], c["fx"], box_a, c["band"]) * dw * mc
                    return wm * c["cw"] if c["cw"] is not None else wm
                x, acc, plain, out["shift"], out["shift_z"] = scan_with_shift(
                    scan, x, model, isig, c["bix"], box, win, box_a / box, c["kxb"], c["kyb"], deltas)
            else:
                acc, plain = scan(x)
            cr, pw = acc[:, 0], acc[:, 1]
            vz = dict(vr_a=acc[:, 4] - acc[:, 5], vr_b=acc[:, 5]) if zvar else {}   # (version 6: C's own noise)
            ok, why = offset_check(cr - acc[:, 2], pw - acc[:, 3], acc[:, 2], acc[:, 3], deltas, **vz)
            out.update(score=np.where((cr > 0) & (pw > 0), cr ** 2 / (2 * np.maximum(pw, 1e-30)), 0.0),
                       ratio=plain[:, 0] / np.maximum(plain[:, 1], 1e-30), refused="" if ok else why)
        if out.get("refused") in ("band", "halves") and not every_b:
            return out                                           # (jobs before version 2: B only where fitted)
        if s.astigmatism or s.dose_bfactor:
            sc = out["score"]
            j = int(np.argmax(sc))
            d0 = deltas[j] + parabola(sc, j) * s.defocus_step_a if 0 < j < D - 1 else 0.0
            if every_b and out.get("refused"):                   # (the defocus this tilt keeps: its input's)
                d0 = 0.0
            pb = p.clone()
            dwb = dw[None] * torch.exp(-p[:, 4, None] * (c["kb"] * c["kb"])[None] / 4)   # the tilt's B with the dose
            pb[:, 4] = 0
            # signal_power halves: against the other half map, the power from both (as the defocus scan's sums)
            R, Q = fit_sums(x, mm, isig, dwb, c["hw"], **(dict(mo=info["mo"], cw=c["cw"]) if halves_power else {}))
            q_t = np.array([d0, 0.0, 0.0])
            if s.astigmatism and 0 < j < D - 1 and not (every_b and out.get("refused") in ("band", "halves")):
                q_t, out["astig_gain"] = fit_astigmatism(R, Q, pb, op, c["kxb"], c["kyb"], d0, hol[info["seen"]])
                out["dq"] = q_t
            if s.dose_bfactor:
                # against the OTHER half map: the own half map holds this image's noise (weight w_t), so Re(conj(x) m)
                # gained ~ w_t |n|^2 / sum w^2 per shell - in the ratio to |m|^2 w_t^2 a bias ~ 1 / w_t, largest for
                # the low-weight late tilts at high frequency: their B came out low (simulated B 0 -> 720 Å^2 over
                # 0 -> 90 e/Å^2: slope 4.9 instead of 8; the HIV tutorial's B "fell with dose")
                mo = info.get("mo")
                if mo is not None:
                    R = (x.conj() * mo * isig).real * dwb * c["hw"]
                    Q = mo.abs() ** 2 * isig * dwb * dwb * c["hw"]
                with torch.no_grad():
                    cc = ctf_cartesian(pb, torch.as_tensor(q_t, dtype=torch.float32, device=d), op, c["kxb"],
                                       c["kyb"])
                    out["Ysh"] = torch.zeros(ns, device=d).index_add_(0, c["shb"], (R * cc).sum(0)).cpu().numpy()
                    out["Wsh"] = torch.zeros(ns, device=d).index_add_(0, c["shb"], (Q * cc * cc).sum(0)).cpu().numpy()
                    if ssnr and mo is not None:          # the data's power, the signal's from both half maps
                        X_ = x.abs() ** 2 * isig * c["hw"]
                        Qc = (mm * mo.conj()).real * isig * dwb * dwb * c["hw"]
                        z_ = torch.zeros(ns, device=d)
                        out["Xsh"] = z_.clone().index_add_(0, c["shb"], X_.sum(0)).cpu().numpy()
                        out["Csh"] = z_.clone().index_add_(0, c["shb"], (Qc * cc * cc).sum(0)).cpu().numpy()
                        out["S2sh"] = (z_.clone().index_add_(0, c["shb"], 1.0 / isig) /     # the tilt's power per
                                       z_.clone().index_add_(0, c["shb"], torch.ones_like(isig)).clamp_min(1)
                                       ).cpu().numpy()                                      # sample and shell
                        del X_, Qc
            del R, Q, dwb
        return out
    refused = np.full(T, "", dtype=object)
    zero_a = np.full(T, np.nan)
    nshift = np.zeros((T, 2))                                    # the nuisance shift taken out of each scan (Å)
    # since settings version 2 (jobs made before run as they ran): dose_bfactor against the other half map and for
    # every tilt with particles (not only those whose defocus was fitted: at ~10 Å most tilts' bands lie inside the
    # first CTF lobe, and their B stayed 0 - 42 of ~1000 tilts got one on a real data set), and the defocus scan with
    # the tilt's envelope profiled out (defocus_envelope)
    v2 = int(job.params.get("settings_version", 1)) >= 2
    # since settings version 6: offset_check's z with C's own noise variance (with signal_power halves P(d) holds no
    # reference noise and z read up to sqrt(2) too high); jobs made before: z on P(d), as they ran
    zvar = int(job.params.get("settings_version", 1)) >= 6
    cross = (bool(s.dose_bfactor) and v2) or halves_power
    every_b = bool(s.dose_bfactor) and v2
    off_a = None
    if cross:                         # the other half map registered onto each particle's own (a drift of one half
        from . import tomo_refine as tf_   # against the other as a whole would read as signal lost with tilt)
        if halves is not None:            # (registered in the solvent mask)
            h1_, h2_, m_ = halves[0].to(dev), halves[1].to(dev), halves[3].to(dev)
        else:
            h1_, h2_, m_ = tf_.half_maps_at(project, rj, S, box, dev, apix=box_a / box)
        off_a = tf_.half_offset_a(h1_, h2_, m_, box_a / box)
        del h1_, h2_, m_
        off_px = float(np.linalg.norm(off_a)) / (box_a / box)
        log(f"[{job.name}] half map 2 against half map 1: ({', '.join(f'{v:.2f}' for v in off_a)}) Å "
            f"({off_px:.2f} px) - the other half registered onto each particle's own")
    for r, o in per_tilt(project, job, s, S, rj, refs, band, box, bin_, box_a, dev, make, fit, log,
                         local_shifts=s.local_shifts, ctf_set=geo, other_half=cross, other_offset_a=off_a,
                         refs_for=refs_for).items():
        score[r], ratio[r], count[r] = o["score"], o["ratio"], o["count"]
        refused[r], zero_a[r] = o.get("refused", ""), o.get("zero_a", np.nan)
        if "shift" in o:                                         # (what the scan still found on top)
            nshift[r] = pre_shift[r] + o["shift"]
        elif pre_shift[r].any():
            nshift[r] = pre_shift[r]
        if "dq" in o:
            dq[r], astig_gain[r] = o["dq"], o["astig_gain"]
        if "Ysh" in o:
            Ysh[r], Wsh[r] = o["Ysh"], o["Wsh"]
            if "Xsh" in o:
                Xsh[r], Csh[r], S2sh[r] = o["Xsh"], o["Csh"], o["S2sh"]
    delta = np.zeros(T)
    scale = np.ones(T)
    fitted = np.zeros(T, bool)
    edge = 0
    k0 = int(np.argmin(np.abs(deltas)))
    gain = np.zeros(T)
    at_edge = np.zeros(T, bool)
    for t in np.flatnonzero(count > 0):
        if refused[t] == "band" or not score[t].any():          # (the input defocus and scale stay; a tilt with
            continue                                             # one half set alone is "not confirmed", not an edge)
        j = int(np.argmax(score[t]))
        if j in (0, D - 1):
            edge += 1
            at_edge[t] = True
            continue
        if refused[t]:                                           # the halves did not confirm an interior best offset
            continue
        delta[t] = deltas[j] + parabola(score[t], j) * s.defocus_step_a
        scale[t] = ratio[t, j]
        gain[t] = score[t, j] - score[t, k0]
        fitted[t] = True
    ts = np.asarray(base.tilts["ts"])
    astig_kept = fitted & np.isfinite(astig_gain) & (astig_gain > 0)
    if s.astigmatism:
        dq[~astig_kept] = 0.0
        dq[~astig_kept, 0] = delta[~astig_kept]
        u, v, ang = _astig_to_uva(np.asarray(base.tilts["defocus_u"], np.float64),
                                  np.asarray(base.tilts["defocus_v"], np.float64),
                                  np.asarray(base.tilts["defocus_angle"], np.float64), dq)
        delta = np.where(astig_kept, dq[:, 0], delta)
        base.set_column("defocus_u", u)
        base.set_column("defocus_v", v)
        base.set_column("defocus_angle", ang)
        base.set_column("ctf_refine_astig_a", np.hypot(dq[:, 1], dq[:, 2]))
    else:
        base.set_column("defocus_u", np.asarray(base.tilts["defocus_u"], np.float64) + delta)
        base.set_column("defocus_v", np.asarray(base.tilts["defocus_v"], np.float64) + delta)
    base.set_column("ctf_refine_delta_a", delta)
    base.set_column("ctf_refine_gain", gain)
    if win is not None:                                          # (recorded; the tilt series' shifts stay)
        base.set_column("ctf_refine_shift_a", np.hypot(nshift[:, 0], nshift[:, 1]))
    rel = np.ones(T)
    bfac = np.zeros(T)
    series_scale = {}                                            # median amplitude ratio per series (data / model)
    slopes = {}                                                  # dose_bfactor_model dose: B slope per series
    bmask = np.zeros(T, bool)                                    # tilts whose B was fitted
    if s.fit_scale or s.dose_bfactor:
        old = np.asarray(base.tilts["ctf_scale"], np.float64) if "ctf_scale" in base.tilts else np.full(T, np.nan)
        old = np.where(np.isfinite(old), old, 1.0)
        hasb = (count > 0) & (Wsh.sum(1) > 0)
        model = getattr(s, "dose_bfactor_model", "tilt")
        grp = None
        if s.dose_bfactor and model == "ssnr" and not (every_b and hasb.sum() >= 3):
            log(f"[{job.name}] dose_bfactor_model ssnr: {int(hasb.sum())} tilts with particles (3 needed"
                + ("" if every_b else "; a job made before settings version 2") + "): a free B per tilt series")
        if s.dose_bfactor and model == "ssnr" and every_b and hasb.sum() >= 3:
            grp = dose_group_bfactors(Ysh, Csh, hasb, np.asarray(base.tilts["pre_exposure"], np.float64), box_a,
                                      int(getattr(s, "dose_groups", 8)), log=lambda m: log(f"[{job.name}] {m}"),
                                      Xsh=Xsh, S2sh=S2sh)
        for k in np.unique(ts):
            sel = (ts == k) & fitted & (scale > 0)
            selb = (ts == k) & hasb if every_b else sel          # version 2: B for every tilt with particles
            if not sel.sum() and not (s.dose_bfactor and selb.sum() >= 3):
                continue
            if s.dose_bfactor and selb.sum() >= 3:
                rows = np.flatnonzero(selb)
                bmask[rows] = True
                ok = Wsh[rows].sum(0) > 0
                ok[0] = False
                y = torch.as_tensor(Ysh[rows][:, ok] / np.maximum(Wsh[rows][:, ok], 1e-30), dtype=torch.float32)
                wgt = torch.as_tensor(Wsh[rows][:, ok], dtype=torch.float32)
                ksh = torch.as_tensor(np.flatnonzero(ok) / box_a, dtype=torch.float32)
                dose_ = np.asarray(base.tilts["pre_exposure"], np.float64)[rows] if model == "dose" else None
                if grp is not None:                              # the dose groups' B, each tilt's own scale
                    B_ = torch.as_tensor(grp["B"][rows], dtype=torch.float32)
                    sc_ = ssnr_tilt_scales(torch.as_tensor(Ysh[rows][:, ok]), torch.as_tensor(Csh[rows][:, ok]),
                                           B_, torch.as_tensor(grp["c"][ok]), ksh,
                                           nfac=torch.as_tensor(grp["nfac"][rows][:, ok])).float()
                elif dose_ is not None:
                    sc_, B_, _, slope_ = dose_bfactors(y, wgt, ksh, dose_)
                    slopes[int(k)] = round(slope_, 2)
                else:
                    sc_, B_, _ = tilt_bfactors(y, wgt, ksh)
                rel[rows] = sc_.numpy() / np.median(sc_.numpy())
                bfac[rows] = B_.numpy()
            else:
                rel[sel] = scale[sel] / np.median(scale[sel])
            if sel.sum():
                series_scale[int(k)] = float(np.median(scale[sel]))
        rel = scale_norm(rel, series_scale, scale, ts, fitted, s.scale_norm)
        base.set_column("ctf_scale", old * rel)
    if s.dose_bfactor:
        oldb = np.asarray(base.tilts["ctf_bfactor"], np.float64) if "ctf_bfactor" in base.tilts else np.zeros(T)
        newb = np.where(bmask, oldb + bfac, oldb)
        for k in np.unique(ts):                                 # relative per series: the best tilt 0
            sel = ts == k
            newb[sel] -= newb[sel].min()
        base.set_column("ctf_bfactor", newb)
    relion_warns = _save(project, job, base, log=log)
    per = []
    for k in np.unique(ts):
        sel = (ts == k) & fitted
        per.append(dict(name=base.series[int(k)]["name"], tilts=int(sel.sum()),
                        delta_median_a=round(float(np.median(delta[sel])), 1) if sel.any() else 0.0,
                        delta_abs_median_a=round(float(np.median(np.abs(delta[sel]))), 1) if sel.any() else 0.0,
                        scale_level=round(series_scale.get(int(k), 1.0), 4),
                        scale_min=round(float(rel[sel].min()), 3) if sel.any() else 1.0,
                        scale_max=round(float(rel[sel].max()), 3) if sel.any() else 1.0))
    try:
        from .plots_tomo_refine import tilt_fit_figure
        panels = [("defocus offset (Å)", delta)]
        if s.astigmatism:
            panels.append(("astigmatism change (Å)", np.hypot(dq[:, 1], dq[:, 2])))
        if s.fit_scale or s.dose_bfactor:
            panels.append(("relative scale", rel))
        if s.dose_bfactor:
            panels.append(("B-factor (Å²)", np.asarray(base.tilts["ctf_bfactor"], np.float64)))
        tilt_fit_figure(job.out("ctf_refine.png"), base, fitted, panels, title=f"{job.name} · per-tilt CTF")
    except Exception as e:                                           # a figure never fails a job
        log(f"[{job.name}] figure: {e!r}")
    seen_t = count > 0
    n_band = int((seen_t & (refused == "band")).sum())
    n_held = int((seen_t & ~fitted & ~at_edge & (refused != "band")).sum())
    kept_level = int(sum(1 for k in np.unique(ts[seen_t]) if int(k) not in series_scale)) \
        if (s.fit_scale or s.dose_bfactor) else 0
    summ = dict(tilts_fitted=int(fitted.sum()), tilts=int(T), at_range_edge=int(edge), fit_res_a=round(hi, 2),
                delta_abs_median_a=round(float(np.median(np.abs(delta[fitted]))), 1) if fitted.any() else 0.0,
                not_determined_band=n_band, not_confirmed=n_held, series_scale_kept=kept_level,
                first_zero_median_a=round(float(np.nanmedian(zero_a[seen_t])), 1) if seen_t.any() else None,
                series=per, seconds=round(time.time() - t0, 1), fit_reference="recut" if recut else "refinement",
                reference_mask=reference_mask(s), signal_power=signal_power(s))
    warns = []
    if win is not None:
        mag = np.hypot(nshift[:, 0], nshift[:, 1])
        moved = seen_t & (mag > 0)
        summ.update(shift_tilts=int(moved.sum()),
                    shift_median_a=round(float(np.median(mag[moved])), 2) if moved.any() else 0.0,
                    shift_p90_a=round(float(np.percentile(mag[moved], 90)), 2) if moved.any() else 0.0)
        log(f"[{job.name}] tilts' own shifts in {int(moved.sum())} of {int(seen_t.sum())} tilts: median "
            f"{summ['shift_median_a']:.2f} Å, 90 % {summ['shift_p90_a']:.2f} Å - the particles were cut and the "
            "references made at them (not written to the tilt series: TomoPolish fits them)")
        if moved.any() and summ["shift_median_a"] > SHIFT_WARN_PX * box_a / box:
            warns.append(f"the tilts sit {summ['shift_median_a']:.1f} Å (median) off their particles' projections: "
                         "the defocus was fitted with those shifts allowed for, the tilt series still holds them - "
                         "run TomoPolish (tilts = this job) before extracting again")
    if n_band:
        warns.append(f"{n_band} of {int(seen_t.sum())} tilts not fitted: the fit band's fine end {hi:.1f} Å does not pass "
                     f"their first CTF zero (median {np.nanmedian(zero_a[seen_t & (refused == 'band')]):.1f} Å) - "
                     "inside the first lobe the defocus is not determined; they keep their defocus and scale "
                     "(refine to a finer resolution first, or set max_res_a finer than the zero)")
    if n_held:
        warns.append(f"{n_held} tilts kept their defocus and scale: the two half sets did not confirm an offset "
                     f"inside +-{s.defocus_range_a:.0f} Å (held-out z >= {HELD_OUT_Z:g})")
    if kept_level:
        warns.append(f"{kept_level} tilt series kept their scale level: no tilt of theirs passed")
    if off_a is not None:
        summ["half_offset_a"] = [round(float(v), 2) for v in off_a]
        if np.linalg.norm(off_a) > HALF_OFFSET_WARN_PX * box_a / box:
            warns.append(f"the two half maps are {np.linalg.norm(off_a):.1f} Å apart as a whole (each half set its own "
                         "gauge): the B-factor fit registered them; refine further, or with fewer particles per half "
                         "check the poses per half set")
    if warns:
        for w_ in warns:
            log(f"[{job.name}] warning: {w_}")
    warns += relion_warns                                        # (logged by _save)
    if warns:
        summ["warnings"] = warns
    if s.astigmatism:
        summ.update(astig_tilts=int(astig_kept.sum()),
                    astig_change_median_a=round(float(np.median(np.hypot(dq[astig_kept, 1], dq[astig_kept, 2]))), 1)
                    if astig_kept.any() else 0.0)
    if s.dose_bfactor:
        b_ = np.asarray(base.tilts["ctf_bfactor"], np.float64)[bmask if bmask.any() else fitted]
        summ.update(bfactor_median=round(float(np.median(b_)), 1) if len(b_) else 0.0,
                    bfactor_max=round(float(b_.max()), 1) if len(b_) else 0.0,
                    bfactor_model=getattr(s, "dose_bfactor_model", "tilt"), bfactor_tilts=int(bmask.sum()))
        if slopes:
            summ["bfactor_slope"] = {base.series[k_]["name"]: v for k_, v in slopes.items()}
    log(f"[{job.name}] {int(fitted.sum())} of {T} tilts fitted: |defocus offset| median "
        f"{summ['delta_abs_median_a']:.0f} Å ({edge} at the range's edge, {n_band} not determined in the band, "
        f"{n_held} not confirmed by the half sets: kept)"
        + (f"; astigmatism changed in {summ['astig_tilts']} tilts (median {summ['astig_change_median_a']:.0f} Å)"
           if s.astigmatism else "")
        + (f"; B-factors median {summ['bfactor_median']:.0f}, max {summ['bfactor_max']:.0f} Å²" if s.dose_bfactor else "")
        + f" ({since(t0):.1f} s)")
    from .tomo_io import note_angles
    note_angles(summ, getattr(base, "angles_turned", None))
    project.set_status(job, "finished", summ)
    release_cache()
    return summ
