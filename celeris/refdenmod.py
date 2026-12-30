# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Density modification of ONE half map for its alignment reference (RefineX: Refine3D / LocalRefine / HeteroRefine
class finals / MultiBody scoring references / TomoRefine3D, setting ref_denmod; denmod.reference_prior is the hook).

Every number below comes from the half map being modified and from fixed settings (the job's particle diameter, a
fixed mask the job was given, the gridding kernel), with one exception: the noise level per Fourier shell is the global
gold-standard statistic of the two halves, (1 - FSC_k) times the half's own power in the particle sphere (a focus job:
in its focus region) - one number per shell (RELION 2012's per-shell FSC). The other half's map, its noise sample and
its masks never enter, and no modified map is compared or fitted with the other half. The standalone DensityModify job
(denmod.density_modify) is a different estimator that combines each modified half against the other half; it is not
used here.

The model. y = the solved half map, s its noise-free expectation (same sampling, attenuation and grid correction),
n = y - s noise, Gaussian with covariance C. D(y) = the posterior-mean modification of the half (denmod.modify: a
noise-deconvolved mixture prior in the half's own protein mask, one Gaussian in its solvent). For each region r (the
half's protein mask; the rest of its solvent mask) and Fourier shell k, with the shell's real inner product

    L(u, v) = sum over the shell of Re FFT(m_r u) conj FFT(m_r v)       (smoothed over +- smooth_shells shells)

the signal moments the combination needs are estimated from the half alone:

    P   = L(y, y) - N,     N = E L(n, n)         the signal power (N exact for a stationary noise model)
    g_D = L(D, y) - T,     T = E L(z, J_D z)     the modified map's covariance with the signal (Stein / SURE:
                                                 Gaussian integration by parts; Ramani, Blu & Unser 2008)
    q_in = P / L(y, y)                           the raw half's own signal fraction

T is a Monte Carlo trace: z drawn from the noise model, J_D z = (D(y + eps z) - D(y)) / eps with the whole
modification (local scale, mixture EM, posterior) recomputed on the perturbed map and the masks, prefilter and noise
levels held fixed. The weights w = S^-1 (P, g_D), S the Gram matrix of (y, D) in the region, are the stationary point
of the estimated risk w^T S w - 2 w^T g + P of the linear combination of y and D (Stein's unbiased risk estimate for
fixed weights) - conditional on the noise model, masks and prefilter, which the trace holds fixed. Shells where the
combination does not beat the raw half, or where the modified map adds nothing the probes resolve, keep the raw half in
the protein region and the raw half times its own signal fraction q_in in the rest of the envelope (its estimate with
no modification). The final map blends the regions' filters spatially (the protein mask's soft edge), while each
region's gain is measured on that region alone. Past the half's own signal (its first shell with P / L(y, y) <= 0.01)
the map is the raw half, unchanged.

The noise model. With a noise sample of the half's own (the refinements give one: noise_from_groups - the half's
particles in two fixed groups, each back-projected by the half map's own operator with the particle scales shrunk to 1 by
their reliability (scales fitted per image against the half's own reference weight up noise that resembles it;
abinitio.NOISE_GROUP_SCALES), a signal-free combination of the two
with the half's own noise variance (combine_groups); no
particle of the other half): the noise's local level (the sample's square in a NOISE_WINDOW Gaussian, so noise inside
the particle - pose errors, flexibility - counts as it does between the gold-standard halves) times a stationary field
of the sample's spectrum. Without one (MultiBody, direct callers): the half's reconstruction noise measured outside
the particle (the job's particle diameter + 3 px, inside 0.46 x the box, outside the half's own solvent mask and any
fixed mask) and taken as stationary - noise inside the particle 1.7 x the solvent's then reads as signal and the half
is modified less than it could be (phantoms: the sample closes most of that gap). A half with neither is left as it is
(Bypass, logged). The prefilter's B is the Guinier fit to the half's masked amplitudes as they are (noise included, as
Sharpen's fit the hook always had): fitted to the noise-corrected signal power it sharpened ~1.6x more and the
modification gained less where the noise is not stationary.

The weight. The reference is weighted per shell by the images' SNR f / (1 - f) plus the combination's own additive SNR
gain over the raw half, odds(q) - odds(q_in), signal-weighted over the regions (denmod.reference_prior): bounded by
odds(q) with q <= 1. (A multiplicative gain odds(q) / odds(q_in) runs away where q_in is near 0: on pure noise without a
solvent mask it reached 20-200 x in single shells and the halves reported 14.85 A from a 15 A start, the honesty test
asking > 15 A.)

Measured (map-model FSC band mean against an independently fitted model, each case paired with the estimator that
combined each half against the other half, three half splits of the same particles unless stated; pad 2, RTX PRO 4000):
beta-gal Refine3D (D2, 4.4k particles, 6CVM, 3.5-2.8 A) 0.5526 vs 0.5530; HCN1 Refine3D (C4, 39k, 5U6O, 4.5-3.6 A)
0.7085 vs 0.7129; CB1 Refine3D (C1, 91k, 6N4B, 4.5-3.6 A) 0.6410 vs 0.6419; HCN1 LocalRefine (cytoplasmic domain, C4,
5U6O, 4.5-3.6 A, three re-drawn half splits, the level read in the focus mask) 0.4218 vs 0.4363 (the level read in
the particle sphere instead: 0.4167); HIV CA TomoRefine3D (bin 1, C6, 5L93, 4.5-3.5 A, one run)
0.5038 vs 0.5087. Without ref_denmod the same cases read 0.5447 / 0.6907 / 0.6075 (three runs on an RTX PRO 6000) /
0.4150 / 0.467 (an earlier refinement from the same start).

refine_half() returns the modified half (moved `strength` of the way) or raises Bypass; the caller attaches the weight
(denmod.reference_prior) and local regularisation as for the raw half.
"""
from __future__ import annotations

import math
import time
import zlib
from dataclasses import asdict, dataclass

import torch

from . import gpu
from .maputil import kgrid3, resolution_from_fsc


class Bypass(Exception):
    """This half cannot be modified from its own data (no solvent outside the particle, no protein region, no signal
    past the low shells): its reference stays the raw half. A reason, not an error."""


@dataclass(frozen=True)
class Policy:
    """The one measured configuration of the in-loop estimator (frozen: a job cannot change it)."""
    components: int = 3             # Gaussians in the protein density prior (denmod.modify; REFERENCE_SETTINGS')
    local_scale_a: float = 8.0      # the prior on density / its local signal scale (window sd, A)
    local_scale_floor: float = 0.1  # ... the local signal variance at least this share of the protein's
    protein_k_sigma: float = 5.0    # the half's protein mask: its map low-passed to max(6 A, 2 x its own resolution)
    protein_extend_a: float = 1.0   # ... thresholded at this many noise sd (the average's noise scale, as before),
    protein_soft_a: float = 4.0     # ... grown by protein_extend_a, soft edge protein_soft_a (A)
    filter_power: float = 0.5       # the prior's input: the half through exp(-B s^2 / 4) x f^filter_power, f the half's
                                    # own signal fraction per shell, B its own Guinier fit (fit_from_a .. its resolution)
    fit_from_a: float = 10.0
    smooth_shells: int = 2          # the per-shell moments averaged over +- this many shells (within the valid band)
    probes: int = 4                 # Monte Carlo probes of the Stein trace per half (the design's start: 2 was not
                                    # certified on a pilot, 4 is its fallback)
    eps: float = 0.01               # the probes' finite-difference step (noise-sd units)
    tail_floor: float = 0.01        # the half's own band ends at its first shell >= 3 with signal fraction <= this
    resolve_z: float = 2.0          # the modified map's new information (c) must exceed this many probe standard errors
    noise_cover: float = 0.46       # the noise region: inside this x the box (the images' window covers it) ...
    noise_buffer_px: float = 3.0    # ... and outside the particle's sphere + this (px)
    min_noise_voxels: int = 5_000   # ... at least this many voxels, else Bypass
    min_band_shells: int = 4        # the half's own signal must reach at least this shell, else Bypass
    ridge: float = 1e-7             # the 2 x 2 solve's relative ridge (denmod.combine's)
    b_from: str = "map"             # the prefilter's B: the Guinier fit to the half's masked amplitudes as they are
                                    # ("map", noise included, as Sharpen's fit the hook always had) or to its
                                    # noise-corrected signal power ("signal")
    noise_window_a: float = 3.0     # a noise sample's local level: its square averaged in a Gaussian of this sd (A)


POLICY = Policy()
# The noise level (each Fourier shell): the global gold-standard statistic of the two halves, (1 - FSC_k) x the half's own
# power in the particle sphere (a focus job: in its focus region) - RELION 2012's per-shell FSC, one number per shell,
# never a fit of one half's map against the other. The half's quarter-split sample keeps its own spatial profile
# (protein / rest) and is raised to that level where it reads lower: the split of a half's own particles cannot see
# noise all of them share (the reference's noise written back through the poses), the gold-standard FSC does.
LEVEL_CLAMP = (1.0, 3.0)            # the sample's per-shell factor: never below 1, above 3 not trusted


# The settings version from which each job type's ref_denmod is this module's estimator. A job of an older version had
# ref_denmod combine each half against the other half; run again it runs this estimator and its summary says so.
WITHIN_HALF_SINCE = dict(Refine3D=12, LocalRefine=7, HeteroRefine=7, MultiBody=2, TomoRefine3D=7)


def _default_on(job_type: str) -> bool:
    """ref_denmod's default for a job type (a job made without the key runs with it: TomoRefine3D's is on)."""
    import dataclasses
    try:
        if job_type == "Refine3D":
            from .jobs_refine3d import Refine3DSettings as cls
        elif job_type == "LocalRefine":
            from .subtract import LocalRefineSettings as cls
        elif job_type == "HeteroRefine":
            from .jobs_hetero import HeteroRefineSettings as cls
        elif job_type == "MultiBody":
            from .multibody import MultiBodySettings as cls
        elif job_type == "TomoRefine3D":
            from .tomo_refine import TomoRefine3DSettings as cls
        else:
            return False
        f = {f_.name: f_ for f_ in dataclasses.fields(cls)}.get("ref_denmod")
        return bool(f is not None and f.default)
    except Exception:  # noqa: BLE001 - (no note rather than a failed job)
        return False


def old_job_note(job) -> str | None:
    """The summary line of a job made before its type's ref_denmod became this estimator (WITHIN_HALF_SINCE), run with
    ref_denmod on; None for any other job."""
    params = getattr(job, "params", None) or {}
    since = WITHIN_HALF_SINCE.get(getattr(job, "type", ""))
    on = params["ref_denmod"] if "ref_denmod" in params else _default_on(getattr(job, "type", ""))
    if not since or on in (None, False, 0, "", "false", "False", "off", "no"):
        return None
    try:
        made = int(params.get("settings_version", 1) or 1)
    except (TypeError, ValueError):
        made = 1
    if made >= since:
        return None
    return ("ref_denmod: this job was made when the density-modified references combined each half map against the "
            "other half; it now runs the within-half estimator (each half modified from its own data, the noise level "
            "from the global per-shell FSC), so its maps can differ from an earlier run of it")


MIN_PROTEIN_VOXELS = 1000           # denmod.MIN_PROTEIN_VOXELS: fewer voxels in the half's protein mask -> Bypass
BYTES_PER_VOXEL = 110               # refine_half's peak device memory ~ this x n^3 + BYTES_FIXED (planned before)
BYTES_FIXED = 200_000_000


# ------------------------------------------------------------------------------------------------ shells and sums
def _shells(n: int, dev) -> tuple[torch.Tensor, int]:
    """Each rfftn voxel's shell (rounded |k|, cycles per box) and the number of shells n // 2 + 1; voxels past the
    inscribed sphere (the corners) in a bin of their own, index n // 2 + 1 (never smoothed into a valid shell)."""
    nsh = n // 2 + 1
    sh = torch.round(kgrid3(n, dev)).long()
    sh = torch.where(sh < nsh, sh, torch.full_like(sh, nsh))
    return sh.reshape(-1), nsh


def _ssum(x: torch.Tensor, sh: torch.Tensor, nsh: int) -> torch.Tensor:
    """Per-shell sums over the stored rfftn half grid (unweighted, as denmod's statistics), wide precision; (nsh + 1,):
    the last entry is the corner bin."""
    w = gpu.wide(x)
    return torch.zeros(nsh + 1, device=x.device, dtype=w).index_add_(0, sh, x.reshape(-1).to(w))


def _cross(a: torch.Tensor, b: torch.Tensor, sh, nsh) -> torch.Tensor:
    return _ssum((a * b.conj()).real, sh, nsh)


def _smooth(v: torch.Tensor, valid: torch.Tensor, w: int) -> torch.Tensor:
    """v averaged over +- w shells among the valid ones (an edge-normalised box: a valid shell's average never reads an
    invalid one); invalid shells keep v."""
    if w <= 0:
        return v
    k = torch.ones(2 * w + 1, dtype=v.dtype, device=v.device)
    vf = valid.to(v.dtype)
    num = torch.nn.functional.conv1d((v * vf)[None, None], k[None, None], padding=w)[0, 0]
    den = torch.nn.functional.conv1d(vf[None, None], k[None, None], padding=w)[0, 0]
    return torch.where(valid & (den > 0), num / den.clamp_min(1e-30), v)


def noise_power(w: torch.Tensor, p_half: torch.Tensor, sh, nsh) -> torch.Tensor:
    """E |FFT(w z)|^2 summed per shell (rfftn half grid) for z stationary with E |FFT(z)_j|^2 = p_j (p_half: on the
    rfftn grid). Exact for a circular field: FFT(c . A), c = z's autocovariance = irfftn(p) / n^3, A = w's
    autocorrelation = irfftn(|rfftn(w)|^2). White noise of variance s^2 (p = n^3 s^2): s^2 sum(w^2) per voxel."""
    n = w.shape[0]
    s = (n,) * 3
    c = torch.fft.irfftn(p_half.to(torch.float32), s=s) / float(n) ** 3
    W = torch.fft.rfftn(w.float())
    A = torch.fft.irfftn(W.real ** 2 + W.imag ** 2, s=s)
    del W
    return _ssum(torch.fft.rfftn(c.mul_(A)).real, sh, nsh)


def _full_sum(v_half: torch.Tensor, n: int) -> float:
    """The sum over the full fftn grid of a Hermitian-even quantity given on the rfftn half grid (the kz = 0 and, n
    even, kz = n / 2 planes once, the others twice)."""
    m = torch.full((v_half.shape[-1],), 2.0, device=v_half.device, dtype=gpu.wide(v_half))
    m[0] = 1.0
    if n % 2 == 0:
        m[-1] = 1.0
    return float((v_half.to(m.dtype) * m).sum())


def _lowpass_filter(n: int, apix: float, res_a: float, dev) -> torch.Tensor:
    """masking._lowpass's filter (cosine edge over 10 % of the frequency) on the rfftn grid."""
    k = torch.fft.fftfreq(n, device=dev) / apix
    kz = torch.fft.rfftfreq(n, device=dev) / apix
    kk = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2)
    k0 = 1.0 / res_a
    return 0.5 * (1 + torch.cos(math.pi * torch.clamp((kk - 0.9 * k0) / (0.2 * k0), 0, 1)))


def stream_seed(*key) -> int:
    """A stable seed from labels (stage, iteration, half, body, class ...): the same call draws the same probes, the
    two halves (and bodies, classes) different ones; never the alignment's random state."""
    return zlib.crc32(repr(tuple(key)).encode()) & 0x7FFFFFFF


# ------------------------------------------------------------------------------------------------ the noise model
def _radius(n: int, dev) -> torch.Tensor:
    r = torch.arange(n, device=dev, dtype=torch.float32) - n // 2
    r2 = r * r
    return ((r2[:, None] + r2[None, :])[:, :, None] + r2[None, None, :]).sqrt_()


def _region(n, dev, diameter_px, policy, exclude=None) -> torch.Tensor:
    rr = _radius(n, dev)
    reg = (rr < policy.noise_cover * n) & (rr > 0.5 * diameter_px + policy.noise_buffer_px)
    del rr
    if exclude is not None:
        reg &= exclude < 1e-3
    return reg


def _noise_psd(yn: torch.Tensor, reg: torch.Tensor, sh, nsh, policy) -> torch.Tensor:
    """The noise power per shell (nsh + 1,: E |FFT(z)_j|^2 of a voxel of that shell) of the normalised half yn from
    the region reg: n^3 / sum(t^2) x the shell mean of |FFT(t (yn - mean))|^2 (t the region, 0 / 1), smoothed over
    +- 2 shells; DC 0 (no noise in the mean: the mean is kept as it is)."""
    n = yn.shape[0]
    t = reg.float()
    cnt_t = float(t.sum())
    if cnt_t < policy.min_noise_voxels:
        raise Bypass(f"{int(cnt_t)} voxels outside the particle inside the images' window (fewer than "
                     f"{policy.min_noise_voxels}): no noise estimate of the half's own")
    mu = float((yn * t).sum()) / cnt_t
    Z = torch.fft.rfftn(t * (yn - mu))
    cnt = _ssum(torch.ones_like(Z.real), sh, nsh)
    p = _ssum(Z.real ** 2 + Z.imag ** 2, sh, nsh) / cnt.clamp_min(1) * (float(n) ** 3 / cnt_t)
    del Z, t
    valid = torch.zeros_like(p, dtype=torch.bool)
    valid[1:nsh] = True
    p = _smooth(p, valid, 2)
    p[0] = 0.0
    return p


# ------------------------------------------------------------------------------------------------ the half's own noise
def group_of(ids) -> torch.Tensor:
    """0 / 1 per particle from its global index (a fixed hash: the same particle in the same group every iteration,
    the two groups of a half about equal): the split behind within_half_noise. Never the gold-standard halves."""
    x = (torch.as_tensor(ids).long().cpu() * 2654435761) % 4294967296
    return (x >= 2147483648).long()


NO_REG = "the half's own regulariser is not known (no solve yet): no noise sample"


def noise_from_groups(q1, q2, reg, kmax: float | None = None) -> torch.Tensor:
    """A noise realisation of one half map from two disjoint groups of ITS OWN particles, each back-projected (not
    solved: abinitio.Volume accumulators u_g, d_g) with the same operator: R[sqrt(d1 d2) (u1 / d1 - u2 / d2) /
    (d1 + d2 + reg)] - no signal (s d_g / d_g cancels), the variance of the half's own noise c (d1 + d2) / (d1 + d2 +
    reg)^2 (R: the half's solve to a real map: Hermitian completion, crop, grid correction). reg: the half's own applied
    regulariser (Volume.last_reg). kmax: cycles per box, the half's reconstruction band (beyond it: zero, as the half).
    q1's accumulators are reused (q1 is consumed), q2's freed. = combine_groups, then solve_noise (refine_particles
    combines the groups it inserted beside the half's own back-projection at once and solves them when the reference
    is made: the same numbers)."""
    if reg is None:
        raise Bypass(NO_REG)
    return solve_noise(combine_groups(q1, q2), reg, kmax)


FILL_MIN_SHARE = 0.1     # combine_groups: fewer frequencies sampled by both groups than this share of those sampled by
                         # either -> no noise sample (Bypass); above it the frequencies one group alone sampled are
                         # filled with noise of the measured level (never left at zero)


def combine_groups(q1, q2, seed: int = 0):
    """The first step of noise_from_groups (no regulariser needed): q1's accumulators become a signal-free combination
    of the two groups whose variance is the half's own noise variance, with weight d1 + d2 (q2 freed). With the noise
    variances of the groups' numerators accumulated (Volume nch 4: V_g, the sum of every inserted point's squared value
    weight x trilinear weight^2 - what refine_particles' and TomoRefine3D's noise groups hold) the combination is
    sqrt((V1 + V2) / (V1 / d1^2 + V2 / d2^2)) (u1 / d1 - u2 / d2): the variance of u1 + u2, the half's numerator, under
    weighted, trilinear or marginalised insertion of independent points. V counts every inserted point as independent;
    one image coefficient inserted more than once (overlapping marginalised supports, Ewald side bands, symmetry copies
    and their resampling) is correlated and V under-counts it - the factor is unchanged by an under-count common to both
    groups (a random split: in expectation), so the variance holds where they agree and is approximate otherwise
    (tests/test_refdenmod.py: within 12 % per shell for identical poses, D2, C4 resampled). Without them (3-channel accumulators: the ideal model
    Var(u_g) = c d_g) sqrt(d1 d2) (u1 / d1 - u2 / d2), the same value under that model. A frequency only one group
    sampled cannot give a signal-free value: it is filled with Gaussian noise of the half's level there, rho_k V (or
    rho_k d) with rho_k the shell's mean |combination|^2 / V (/ d) over the frequencies both sampled (seeded: the same
    draw on any device); q1.filled_share is their share. Bypass where too few frequencies are sampled by both
    (FILL_MIN_SHARE). Returns q1 (3 channels)."""
    for q in (q1, q2):
        if q.acc is None:
            raise Bypass("a group of the half's particles inserted nothing: no noise sample")
        q._acc()
        q._finish()
    exact = q1.acc.shape[1] > 3 and q2.acc.shape[1] > 3
    d1, d2 = q1.den, q2.den
    tiny = 1e-6 * float(torch.maximum(d1.max(), d2.max()).clamp_min(1e-30))
    s1, s2 = d1 > tiny, d2 > tiny
    ok = s1 & s2
    one = s1 ^ s2
    del s1, s2
    n_ok, n_one = int(ok.sum()), int(one.sum())
    either = n_ok + n_one
    if either == 0 or n_ok < FILL_MIN_SHARE * either:
        raise Bypass(f"the two groups of the half's particles share {n_ok} of {either} sampled frequencies "
                     f"(< {FILL_MIN_SHARE:.0%}): no noise sample")
    d1c, d2c = d1.clamp_min(tiny), d2.clamp_min(tiny)
    diff = q1.num / d1c[:, None] - q2.num / d2c[:, None]
    if exact:
        v1, v2 = q1.acc[:, 3], q2.acc[:, 3]
        scale = v1 + v2                                     # the half's numerator variance per unit noise power
        k = (scale / (v1 / (d1c * d1c) + v2 / (d2c * d2c)).clamp_min(1e-30)).sqrt()
        del v1, v2
    else:
        scale = d1 + d2
        k = (d1c * d2c).sqrt()
    diff.mul_(torch.where(ok, k, torch.zeros_like(k))[:, None])
    del k
    den = d1 + d2
    del d1c, d2c, d1, d2                # (views of the accumulators - dropped before these are freed)
    q2.free_acc()
    if n_one:
        _fill_one_group(diff, scale, ok, one, q1.G, q1.pad, seed)
    del scale
    acc = torch.empty((diff.shape[0], 3), device=diff.device, dtype=diff.dtype)
    acc[:, :2] = diff
    acc[:, 2] = den
    del diff, den, ok, one
    q1.acc, q1.nch = acc, 3
    q1._open = False
    q1.filled_share = n_one / either
    return q1


def _fill_one_group(diff, scale, ok, one, G: int, pad, seed: int):
    """combine_groups' fill: the frequencies `one` (sampled by one group only) of diff (P, 2), in place, with complex
    Gaussian noise of variance rho_k scale, rho_k per shell (|diff|^2 / scale over the frequencies both sampled; a shell
    without any: the nearest one with). The accumulators are finished (their x = 0 plane Hermitian: _finish), and so is
    the fill: on the x = 0 plane a value and its mate (-y, -z) are drawn together (the mate the conjugate, scaled to its
    own variance) and a self-conjugate point gets a real value of the full variance. Sums in gpu.wide (float32 on MPS)."""
    from .abinitio import _shells_at
    dev, H = diff.device, G // 2
    wd = gpu.wide(dev)
    nsh = int(math.ceil(math.sqrt(3.0) * (G // 2) / float(pad))) + 2
    s_sum = torch.zeros(nsh, device=dev, dtype=wd)
    s_cnt = torch.zeros(nsh, device=dev, dtype=wd)
    sz = max(1, int(16e6 // (G * H)))
    for z0 in range(0, G, sz):
        z1 = min(G, z0 + sz)
        sl = slice(z0 * G * H, z1 * G * H)
        sh = _shells_at(G, pad, dev, z0, z1, half=True).reshape(-1).long()
        k = ok[sl] & (scale[sl] > 0)
        v = (diff[sl][k] ** 2).sum(1) / scale[sl][k]
        s_sum += torch.bincount(sh[k], weights=v.to(wd), minlength=nsh)[:nsh]
        s_cnt += torch.bincount(sh[k], minlength=nsh)[:nsh].to(wd)
    have = s_cnt > 0
    rho = torch.where(have, s_sum / s_cnt.clamp_min(1), torch.zeros_like(s_sum))
    idx_have = torch.nonzero(have).squeeze(1)
    near = idx_have[torch.argmin((torch.arange(nsh, device=dev)[:, None] - idx_have[None, :]).abs(), 1)]
    rho = rho[near].float()
    fl = torch.nonzero(one).squeeze(1)
    z_, r_ = fl // (G * H), fl % (G * H)
    y_, x_ = r_ // H, r_ % H
    shf = torch.round(torch.sqrt(((z_ - G // 2) ** 2 + (y_ - G // 2) ** 2 + x_ ** 2).float()) / float(pad)).long()
    g = torch.Generator().manual_seed(int(seed))
    draw = torch.randn((len(fl), 2), generator=g).to(dev)
    var = rho[shf.clamp(max=nsh - 1)] * scale[fl].clamp_min(0)
    val = draw * (var / 2).sqrt()[:, None]
    # the x = 0 plane: mate of (z, y, 0) is ((G - z) % G, (G - y) % G, 0) (Volume._mirror_yz)
    on0 = torch.nonzero(x_ == 0).squeeze(1)
    if len(on0):
        own = z_[on0] * G + y_[on0]                 # (places on the plane)
        mate = ((G - z_[on0]) % G) * G + (G - y_[on0]) % G
        self_ = mate == own
        if bool(self_.any()):                       # self-conjugate: real, the full variance
            s0 = on0[self_]
            val[s0, 0] = draw[s0, 0] * var[s0].sqrt()
            val[s0, 1] = 0
        pos = torch.full((G * G,), -1, dtype=torch.long, device=dev)
        pos[own] = on0
        pm = pos[mate]                              # the mate's place among the filled points (-1: not filled)
        lead = (~self_) & (pm >= 0) & (own < mate)
        if bool(lead.any()):
            i_, j_ = on0[lead], pm[lead]
            r_ = (var[j_] / var[i_].clamp_min(1e-30)).sqrt()
            val[j_, 0] = val[i_, 0] * r_
            val[j_, 1] = -val[i_, 1] * r_
    diff[fl] = val


def solve_noise(q1, reg, kmax: float | None = None) -> torch.Tensor:
    """The second step of noise_from_groups: q1 (combine_groups') solved with the half's own regulariser reg, to a real
    map cut at kmax (cycles per box). q1's accumulators are consumed."""
    if reg is None:
        raise Bypass(NO_REG)
    q1.solve(reg)
    q1.free_acc()
    z = q1.real()
    q1.ft = None
    if not bool(torch.isfinite(z).all()):
        raise Bypass("the noise sample is not finite")
    if kmax is not None:
        n = z.shape[0]
        Z = torch.fft.rfftn(z)
        Z[kgrid3(n, z.device) > float(kmax)] = 0
        z = torch.fft.irfftn(Z, s=z.shape)
    return z


# ------------------------------------------------------------------------------------------------ the estimator
PROBE_HOST_BYTES = 8                # host memory per voxel of the probes drawn ahead (_DrawAhead: one waiting, one being
                                    # drawn, float32): 1 GB at box 512 per half, 2 GB with both halves at once


def _plan_device(n: int, dev, log) -> torch.device:
    """The device the estimator runs on: dev when its GPU memory holds the estimate (BYTES_PER_VOXEL), else the CPU.
    The host also holds the probes drawn ahead (PROBE_HOST_BYTES x n^3): a host without room for them refuses (Bypass)
    instead of the operating system's out-of-memory end of the job."""
    dev = torch.device(dev)
    from . import engine
    try:
        host_ = float(engine._host_available())
    except Exception:  # noqa: BLE001 - (no reading: no refusal)
        host_ = float("inf")
    if PROBE_HOST_BYTES * n ** 3 > 0.5 * host_:
        raise Bypass(f"box {n}: {PROBE_HOST_BYTES * n ** 3 / 1e9:.1f} GB of host memory for the probes, "
                     f"{host_ / 1e9:.1f} GB available")
    if not gpu.is_gpu(dev):
        return dev
    from .abinitio import _free
    need, free = BYTES_PER_VOXEL * n ** 3 + BYTES_FIXED, _free(dev)
    if need <= free:
        return dev
    log(f"[3d] density-modified reference: box {n} needs ~{need / 1e9:.1f} GB of GPU memory, {free / 1e9:.1f} GB "
        f"free - on the CPU (slower, the same estimator)")
    return torch.device("cpu")


def refine_half(y: torch.Tensor, apix: float, diameter_a: float, *, fixed_mask: torch.Tensor | None = None,
                within: torch.Tensor | None = None, var_map: torch.Tensor | None = None, strength: float = 1.0,
                seed: int = 0, noise_sample: torch.Tensor | None = None, policy: Policy = POLICY,
                log=None) -> tuple[torch.Tensor, dict]:
    """One half map y (n^3, real) density-modified from its own data (the module's docstring); returns (the half moved
    `strength` of the way to its modification, info). fixed_mask: a mask the job holds fixed (a user's solvent mask,
    a body's mask) - the envelope instead of the half's own; within: a fixed region the half's own envelope is cut to
    (a focus); var_map: the relative noise variance per voxel (1 / K(x)^2 of a gridding-corrected reconstruction);
    noise_sample: a realisation of this half's own noise on y's scale (two disjoint groups of the half's own particles:
    abinitio.within_half_noise) - the noise model then comes from it, region by region (the protein, the rest),
    instead of from the half's solvent alone.
    Raises Bypass when the half cannot be modified from its own data. On a GPU short of memory: on the CPU, the result
    on y's device."""
    log = log or (lambda *a: None)
    if not (0.0 <= float(strength) <= 1.0):
        raise ValueError(f"strength {strength!r} must be within 0 - 1")
    if not (diameter_a and math.isfinite(float(diameter_a)) and float(diameter_a) > 0):
        raise Bypass("no particle diameter: no fixed region to measure the half's noise in")
    home = y.device
    n = int(y.shape[0])
    dev = _plan_device(n, home, log)
    out, info = _refine_half(y.to(dev), float(apix), float(diameter_a),
                             None if fixed_mask is None else fixed_mask.to(dev),
                             None if within is None else within.to(dev),
                             None if var_map is None else var_map.to(dev), float(strength), int(seed), policy,
                             None if noise_sample is None else noise_sample.to(dev))
    if dev != home:
        info["device"] = "cpu"
    return out.to(home), info


class _Noise:
    """The half's noise model: independent stationary fields, each with its power spectrum p (rfftn grid) and a window
    w (None: everywhere), z = amp x sum sqrt(w) z_i (amp: the known noise scale field, None: 1). One field: the
    stationary model; two: the protein / the rest, measured from a noise sample of the half's own."""

    def __init__(self, parts, amp, n, sh, nsh):
        self.parts, self.amp, self.n, self.sh, self.nsh = parts, amp, n, sh, nsh

    def _win(self, m, w):
        v = m if w is None else m * w.sqrt()
        return v if self.amp is None else v * self.amp

    def power(self, m: torch.Tensor) -> torch.Tensor:
        """E L(z, z) through the window m, per shell (nsh + 1,)."""
        return sum(noise_power(self._win(m, w), p, self.sh, self.nsh) for w, p in self.parts)

    def filtered_sd(self, F: torch.Tensor, region: torch.Tensor) -> float:
        """The sd of F z (F on the rfftn grid) averaged over the voxels of region (bool)."""
        M = float(self.n) ** 3
        var = 0.0
        for w, p in self.parts:
            v_ = _full_sum(F * F * p, self.n) / M ** 2
            loc = torch.ones_like(region, dtype=torch.float32) if w is None else w
            if self.amp is not None:
                loc = loc * self.amp ** 2
            var += v_ * float(loc[region].mean()) if bool(region.any()) else v_
        return math.sqrt(max(var, 0.0))

    def draw(self, g) -> torch.Tensor:
        """A realisation; g: the CPU generator of its normal values, or a callable giving them (n^3, on the CPU)
        one field after another (_DrawAhead: the same numbers, drawn ahead on a thread)."""
        n, M = self.n, float(self.n) ** 3
        z = None
        for w, p in self.parts:
            r = g() if callable(g) else gpu.randn((n,) * 3, g, p.device)
            zi = torch.fft.irfftn(torch.fft.rfftn(r.to(p.device)) * (p / M).sqrt(), s=(n,) * 3)
            del r
            if w is not None:
                zi = zi * w.sqrt()
            z = zi if z is None else z + zi
        return z if self.amp is None else z * self.amp


class _DrawAhead:
    """The Stein probes' normal values (gpu.randn of a CPU generator seeded with seed, k fields of n^3 in order) drawn
    on a thread while the half's other steps run: the same numbers as drawing them when needed. next() gives them in
    order (host memory). At most one field waits drawn ahead (+ the one being drawn: 2 n^3 floats, 1 GB at box 512);
    the thread stops when the object goes (a half that bypassed before its probes leaves nothing running)."""

    def __init__(self, seed, n: int, k: int):
        import queue
        import threading
        q = queue.Queue(maxsize=1)
        stop = threading.Event()
        self._q, self._stop, self._k, self._n = q, stop, 0, int(k)

        def run():                  # (holds the queue and the event only: never this object)
            try:
                g = gpu.generator(seed)
                for _ in range(k):
                    if stop.is_set():
                        return
                    x = torch.randn((n,) * 3, generator=g)
                    while not stop.is_set():
                        try:
                            q.put(x, timeout=0.1)
                            break
                        except queue.Full:
                            continue
            except BaseException as e:  # noqa: BLE001 - (a failed draw reaches the consumer, never a silent hang)
                while not stop.is_set():
                    try:
                        q.put(e, timeout=0.1)
                        return
                    except queue.Full:
                        continue
        self._t = threading.Thread(target=run, name="celeris-probes", daemon=True)
        self._t.start()

    def __call__(self) -> torch.Tensor:
        if self._k >= self._n:
            raise IndexError("no more probes")
        self._k += 1
        while True:
            try:
                x = self._q.get(timeout=1.0)
                break
            except Exception:  # noqa: BLE001 - (queue.Empty: a producer that died without a word is an error too)
                if not self._t.is_alive() and self._q.empty():
                    raise RuntimeError("the probe thread ended without its draws")
        if isinstance(x, BaseException):
            self._stop.set()
            raise x
        return x

    def close(self):
        self._stop.set()

    def __del__(self):
        self._stop.set()


def _refine_half(y, apix, diameter_a, fixed_mask, within, var_map, strength, seed, policy, noise_sample=None):
    from . import denmod
    from .abinitio import sphere_mask
    from .masking import auto_mask, lowpass_dynamic
    t0 = time.perf_counter()
    dev = y.device
    n = int(y.shape[0])
    s3 = (n,) * 3
    M = float(n) ** 3
    box_a = n * apix
    y = y.float()
    sh, nsh = _shells(n, dev)
    diam_px = diameter_a / apix
    amp = None if var_map is None else var_map.float().clamp_min(1e-6).sqrt()
    yn = y if amp is None else y / amp
    zn = None
    if noise_sample is not None:            # a noise realisation of this half's own (its within-half split)
        zn = noise_sample.float() if amp is None else noise_sample.float() / amp
    cover = _radius(n, dev) < policy.noise_cover * n
    ahead = _DrawAhead(seed, n, int(policy.probes))     # (the probes' normal values, drawn while steps 1-6 run)

    def stationary(field, region):
        p_ = _noise_psd(field, region, sh, nsh, policy)
        return _Noise([(None, p_[sh].reshape(n, n, n // 2 + 1))], amp, n, sh, nsh)

    # (1) a stationary noise model: the noise sample's (all of it, inside the images' window), else the half's own
    # noise outside the particle (fixed diameter); (2) the half's own resolution in the fixed sphere
    noise_source = "outside the particle"
    if zn is not None:
        noise = stationary(zn, cover)
    else:
        solvent = _region(n, dev, diam_px, policy, fixed_mask)
        noise = stationary(yn, solvent)
        del solvent
    sphere = sphere_mask(n, 0.5 * diam_px, 3.0, dev)

    def signal_fraction(m_):
        Y_ = torch.fft.rfftn(m_ * y)
        s00 = _ssum(Y_.real ** 2 + Y_.imag ** 2, sh, nsh)
        del Y_
        return s00, noise.power(m_)

    def own_resolution(s00, nn):
        f = ((s00 - nn) / s00.clamp_min(1e-30))[:nsh].float()
        f = torch.where(s00[:nsh] > 0, f, torch.full_like(f, float("nan")))
        f[0] = 1.0
        return f, resolution_from_fsc(f, box_a, rule="first_below")

    s00, nn = signal_fraction(sphere)
    f0, res0 = own_resolution(s00, nn)
    def lp_noise_sd(lp_a, region_mask):
        """The noise sd of the half low-passed to lp_a (A), at the average's scale (/ sqrt 2: the threshold scale the
        masks always had), in region_mask's voxels."""
        return noise.filtered_sd(_lowpass_filter(n, apix, lp_a, dev), region_mask > 0.5) / math.sqrt(2.0)

    # (3) the half's own solvent envelope (or the fixed mask), its noise re-measured outside it, its signal fraction
    if fixed_mask is not None:
        m = fixed_mask.float().clamp(0, 1)
    else:
        lp = lowpass_dynamic(res0)
        try:
            m = auto_mask(y * sphere, apix, lowpass_a=lp, k_sigma=5.0, diameter_a=diameter_a,
                          noise_sd=lp_noise_sd(lp, sphere))
        except (ValueError, IndexError) as e:      # (no component above the threshold etc.: no envelope this time)
            raise Bypass(f"no solvent envelope of the half's own ({type(e).__name__}: {e})") from None
        if within is not None:
            m = m * within.float().clamp(0, 1)
        if zn is None:
            try:    # the noise region also outside the half's own envelope (density past the fixed diameter)
                noise = stationary(yn, _region(n, dev, diam_px, policy, m))
            except Bypass:
                pass                # (the envelope covers the region: the first estimate stays)
    del sphere
    if float(m.sum()) < MIN_PROTEIN_VOXELS:
        raise Bypass("an empty solvent envelope")

    def band_and_filter():
        s00_, nn_ = signal_fraction(m)
        f_, res_ = own_resolution(s00_, nn_)
        pw_ = (s00_ - nn_)[:nsh]                                    # the signal power in the envelope per shell
        bad = (~torch.isfinite(f_)) | (pw_ <= 0)
        bad[0] = False
        low = torch.nonzero(bad[1:])
        k_end_ = 1 + int(low[0]) if len(low) else nsh               # the first shell with no measured signal ...
        tail = torch.nonzero((f_[3:] <= policy.tail_floor) | ~torch.isfinite(f_[3:]))
        if len(tail):
            k_end_ = min(k_end_, 3 + int(tail[0]))                  # ... or (from shell 3) a signal fraction <= 0.01
        if k_end_ < policy.min_band_shells:
            raise Bypass(f"the half's own signal ends at shell {k_end_}: nothing to modify")
        # the prefilter: exp(-B s^2 / 4) x f^power, B from the half's own noise-corrected amplitudes
        cnt = _ssum(torch.ones(n, n, n // 2 + 1, device=dev), sh, nsh)[:nsh]
        kk = torch.arange(nsh, device=dev, dtype=gpu.wide(dev))
        sel = (kk >= box_a / policy.fit_from_a) & (kk <= box_a / max(res_, 2 * apix)) & (kk < k_end_) & (pw_ > 0)
        B_ = 0.0
        if int(sel.sum()) >= 3:
            x_ = (kk[sel] / box_a) ** 2
            amp2 = s00_[:nsh] if policy.b_from == "map" else pw_
            v_ = 0.5 * torch.log(amp2[sel] / cnt[sel])
            xm, vm = x_.mean(), v_.mean()
            slope = float(((x_ - xm) * (v_ - vm)).sum() / ((x_ - xm) ** 2).sum().clamp_min(1e-30))
            if math.isfinite(slope) and slope < 0:
                B_ = 4 * slope
        fc = f_.clamp(0, 1).nan_to_num(0)
        F1 = torch.exp(-B_ * (kk / box_a) ** 2 / 4) * fc.to(kk.dtype) ** policy.filter_power
        F1[0] = 1.0
        F1[k_end_:] = 0.0
        F1 = torch.cat([F1, F1.new_zeros(1)])                       # (the corners: 0)
        return res_, k_end_, B_, F1.float()[sh].reshape(n, n, n // 2 + 1)

    res, k_end, B, F = band_and_filter()

    # (5) the half's own protein mask; with a noise sample, the noise model per region (its protein, the rest)
    lpp = max(6.0, 2.0 * res)
    try:
        pm = auto_mask(y, apix, lowpass_a=lpp, k_sigma=policy.protein_k_sigma, extend_a=policy.protein_extend_a,
                       soft_a=policy.protein_soft_a, noise_sd=lp_noise_sd(lpp, m)) * m
    except (ValueError, IndexError) as e:
        raise Bypass(f"no protein region of the half's own ({type(e).__name__}: {e})") from None
    inside, outside = pm >= 0.5, pm <= 0.02
    if int(inside.sum()) < MIN_PROTEIN_VOXELS:
        raise Bypass(f"no protein region ({int(inside.sum())} voxels in the half's protein mask)")
    regional = False
    if zn is not None:
        # the noise's local level: the sample's squared values in a Gaussian window (NOISE_WINDOW_A sd), relative to
        # its mean inside the images' window; the noise = that level x a stationary field of the sample's spectrum
        # (measured on the sample divided by its level)
        from .denmod import _gauss
        wa = max(policy.noise_window_a, 2.0 * apix)
        lv = _gauss(zn * zn, apix, wa) / _gauss(torch.ones_like(zn), apix, wa).clamp_min(1e-6)
        lv = lv / lv[cover].mean().clamp_min(1e-30)
        loc = lv.clamp_min(1e-3).sqrt()
        del lv
        p_ = _noise_psd(zn / loc, cover, sh, nsh, policy)
        noise = _Noise([(None, p_[sh].reshape(n, n, n // 2 + 1))], loc if amp is None else loc * amp, n, sh, nsh)
        regional = True
        res, k_end, B, F = band_and_filter()            # (the band and prefilter with the local noise level)
    sp = noise.filtered_sd(F, inside)
    ss = noise.filtered_sd(F, outside) if bool(outside.any()) else sp
    sig_f = sp

    def mod(x_):
        d_, inf_ = denmod.modify(x_, None, pm, policy.components, apix, policy.local_scale_a, policy.local_scale_floor,
                                 0.0, sigma=(sp, ss))
        if inf_.get("unmodified"):
            raise Bypass(inf_["unmodified"])
        return d_, inf_

    Y = torch.fft.rfftn(y)
    x0 = torch.fft.irfftn(Y * F, s=s3)
    d0, info0 = mod(x0)

    # (6) the regions (the half's protein, the rest of its envelope), their Gram sums and noise terms
    share = torch.where(m > 1e-6, pm / m.clamp_min(1e-6), torch.zeros_like(m)).clamp(0, 1)
    del inside, outside
    regions = [share, 1.0 - share]
    del share
    stats = []
    for r_ in regions:
        mr = m * r_
        MY, MD = torch.fft.rfftn(mr * y), torch.fft.rfftn(mr * d0)
        stats.append(dict(S00=_cross(MY, MY, sh, nsh), S01=_cross(MD, MY, sh, nsh), S11=_cross(MD, MD, sh, nsh),
                          N=noise.power(mr), T=[]))
        del MY, MD, mr

    # (7) the Stein trace: probes z from the noise model, the whole modification redone at y + eps z
    # (a CPU stream, the draws moved to the device: the same numbers on any GPU; drawn ahead when the model is one
    # field, as every model here is)
    g = ahead if len(noise.parts) == 1 else gpu.generator(seed)
    for _ in range(int(policy.probes)):
        z = noise.draw(g)
        Zp = torch.fft.rfftn(z)
        xp = x0 + policy.eps * torch.fft.irfftn(Zp * F, s=s3)
        del Zp
        dp, _ = mod(xp)
        del xp
        dD = (dp - d0).div_(policy.eps)
        del dp
        for st, r_ in zip(stats, regions):
            mr = m * r_
            st["T"].append(_cross(torch.fft.rfftn(mr * dD), torch.fft.rfftn(mr * z), sh, nsh))
            del mr
        del z, dD
    ahead.close()

    # (8) per region: the corrected moments, the guarded 2 x 2 solve, the weights per shell
    valid = torch.zeros(nsh + 1, dtype=torch.bool, device=dev)
    valid[1:k_end] = True
    sm = (lambda v: _smooth(v, valid, int(policy.smooth_shells)))
    W, rec = [], []
    # the combination's SNR gain over the raw half per shell, ADDITIVE (odds(q) - odds(q_in)) and signal-weighted over the
    # regions: the weight the reference is given (denmod.reference_prior). A ratio odds(q) / odds(q_in) instead runs away
    # where the half's own signal fraction q_in is near 0 (pure noise without a solvent mask: 20-200 x in single shells,
    # and the halves then reported 14.85 A from a 15 A start - tests/test_refine_honesty.py)
    g_den = torch.zeros(nsh + 1, dtype=gpu.wide(dev), device=dev)
    a_num = torch.zeros(nsh + 1, dtype=gpu.wide(dev), device=dev)
    for j, st in enumerate(stats):
        S00, S01, S11, N = (sm(st[k]) for k in ("S00", "S01", "S11", "N"))
        Ts = torch.stack([sm(t_) for t_ in st["T"]])
        T = Ts.mean(0)
        se = Ts.std(0) / math.sqrt(len(Ts)) if len(Ts) > 1 else torch.full_like(T, float("inf"))
        P = S00 - N
        gD = S01 - T
        q_in = (P / S00.clamp_min(1e-30)).clamp(0, 1)
        rdg = policy.ridge
        a, b_, d_ = S00 * (1 + rdg), S01, S11 * (1 + rdg)
        det = a * d_ - b_ * b_
        det0 = S00 * S11 - S01 * S01                                  # the unregularised Gram determinant: (y, D)
        ok_det = (det0 > rdg * S00.abs() * S11.abs()) & (det > 0)     # not (numerically) collinear
        dets = torch.where(ok_det, det, torch.ones_like(det))
        w0 = (d_ * P - b_ * gD) / dets
        w1 = (a * gD - b_ * P) / dets
        Ps = torch.where(P > 0, P, torch.ones_like(P))
        q = (w0 * P + w1 * gD) / Ps
        c = gD - S01 * P / S00.clamp_min(1e-30)                       # the modified map's new information
        pos = P > 1e-6 * P[valid].abs().max().clamp_min(1e-30) if bool(valid.any()) else P > 0
        good = (valid & pos & ok_det & (gD > 0) & (q > q_in) & (q <= 1.0)
                & (gD.abs() <= torch.sqrt(P.clamp_min(0)) * torch.sqrt(S11.clamp_min(0)))
                & (c.abs() > policy.resolve_z * se) & torch.isfinite(q))
        if j == 0:       # the protein: the combination divided by q (signal scale 1); elsewhere the raw half
            qd = q.clamp_min(1e-3)
            u0 = torch.where(good, w0 / qd, torch.ones_like(w0))
            u1 = torch.where(good, w1 / qd, torch.zeros_like(w1))
        else:            # the rest: the estimate itself (signal scale q); elsewhere the half x its own signal fraction
            u0 = torch.where(good, w0, torch.where(valid, q_in, torch.ones_like(q_in)))
            u1 = torch.where(good, w1, torch.zeros_like(w1))
        W.append((u0.float(), u1.float()))
        rec.append(int((good & valid).sum()))
        odds = (lambda v: v.clamp(1e-4, 0.999) / (1 - v.clamp(1e-4, 0.999)))
        add_ = torch.where(good, (odds(q) - odds(q_in)).clamp_min(0.0), torch.zeros_like(q))
        wt_ = torch.where(valid & (P > 0), P, torch.zeros_like(P)).to(a_num.dtype)
        g_den += wt_
        a_num += wt_ * add_.to(a_num.dtype)
        del Ts

    # (9) the combination, the regions blended, the change kept within the half's own band
    D0 = torch.fft.rfftn(d0)
    del d0
    U = torch.zeros_like(y)
    for (u0, u1), r_ in zip(W, regions):
        spec = Y * u0[sh].reshape(Y.shape) + D0 * u1[sh].reshape(Y.shape)
        U += torch.fft.irfftn(spec, s=s3) * r_
        del spec
    del D0, regions
    band = valid.float()[sh].reshape(Y.shape)
    dU = torch.fft.rfftn(U - y) * band
    del U, band, Y
    out = y + float(strength) * torch.fft.irfftn(dU, s=s3)
    add_gain = torch.where(g_den > 0, a_num / g_den.clamp_min(1e-30), torch.zeros_like(a_num))[:nsh].clamp_min(0.0)
    info = dict(snr_add=[round(float(v), 5) for v in add_gain.cpu()],
                noise="own particles split" if regional else noise_source,
                own_resolution_a=round(float(res), 3), b_factor=round(float(B), 1), band_shells=int(k_end - 1),
                shells_combined=dict(protein=rec[0], rest=rec[1]), noise_sd=float(sig_f), probes=int(policy.probes),
                sigma_signal_protein=float(info0.get("sigma_signal_protein", float("nan"))),
                seconds=round(time.perf_counter() - t0, 2))
    return out, info


# ------------------------------------------------------------------------------------------------ settings
# The DensityModifySettings the in-loop hook was measured with (denmod.REFERENCE_SETTINGS, field by field). A
# DensityModifySettings handed to the in-loop hook must be exactly this; a field added to DensityModifySettings later
# makes every such check fail (fail closed) until it is measured with the hook and added here.
MEASURED_SETTINGS = dict(
    mask="auto", cls=0, components=3, b_factor=0.0, fit_from_a=10.0, smooth_shells=2, protein_lowpass_a=0.0,
    protein_extend_a=1.0, protein_soft_a=4.0, filter_power=0.5, local_scale_a=8.0, local_scale_floor=0.1,
    local_center_a=0.0, extend_to=0.0, extend_weight=0.1, split_weights=True, cv_split=False, prior="self",
    target_ratio=0.8, target_envelope_a=2.5, adaptive_stats=False, adaptive_z=3.0, adaptive_max=12, auto_candidates="",
    target_gain=1.0, target_local=False, target_levels=3, band_levels=0, final_filter="cv", extrapolate=False,
    extrapolate_filter=False, extrapolate_ratio=0.7, extrapolate_z=1.0, final_filter_extend=False, protein_mass_kda=0.0,
    box_margin_a=0.0, aniso_prior=False, cycles=1, reach_ratio=0.0)


def check_settings(s) -> None:
    """None, or a DensityModifySettings (not a subclass) equal to MEASURED_SETTINGS in every field and with no other
    field; anything else raises ValueError (the in-loop estimator has one configuration: POLICY)."""
    if s is None:
        return
    from .denmod import DensityModifySettings
    if type(s) is not DensityModifySettings:
        raise ValueError(f"ref_denmod takes no density-modification settings of its own ({type(s).__name__} given): "
                         f"the in-loop estimator has one measured configuration")
    got = asdict(s)
    if set(got) != set(MEASURED_SETTINGS):
        extra = sorted(set(got) ^ set(MEASURED_SETTINGS))
        raise ValueError(f"ref_denmod: density-modification settings not measured with the in-loop estimator "
                         f"(fields {', '.join(extra)})")
    diff = [k for k, v in got.items() if type(v) is not type(MEASURED_SETTINGS[k]) or v != MEASURED_SETTINGS[k]]
    bad = [k for k, v in got.items() if isinstance(v, float) and not math.isfinite(v)]
    if diff or bad:
        raise ValueError(f"ref_denmod: settings other than the measured in-loop configuration "
                         f"({', '.join(sorted(set(diff) | set(bad)))})")


def window_fsc(maps, w, smooth: int = 2) -> torch.Tensor:
    """The two halves' FSC per shell in the window w (smoothed +- smooth shells, clamped to [0, 1]): the gold-standard
    per-shell curve fsc_noise_levels reads - the only number of the pair the estimator takes."""
    n = int(maps[0].shape[0])
    dev = maps[0].device
    sh, nsh = _shells(n, dev)
    Y = [torch.fft.rfftn(m.float() * w) for m in maps]
    p = [_cross(y, y, sh, nsh) for y in Y]
    c = _cross(Y[0], Y[1], sh, nsh)
    del Y
    valid = torch.zeros(nsh + 1, dtype=torch.bool, device=dev)
    valid[2:nsh] = True
    f = _smooth(c, valid, smooth) / (torch.sqrt(_smooth(p[0], valid, smooth).clamp_min(0))
                                    * torch.sqrt(_smooth(p[1], valid, smooth).clamp_min(0))).clamp_min(1e-30)
    return f.clamp(0.0, 1.0)


def fsc_noise_levels(maps, diameter_px: float, smooth: int = 2, window=None):
    """Per half, per shell: the global noise power (1 - f_k) L_h(y_h, y_h)_k in the particle sphere (window: a focus
    job's region instead), f the two halves' FSC in that window (window_fsc: smoothed +- smooth shells) - the
    gold-standard per-shell statistic, one number per shell - and L_h each half's own power. Returns (levels [2, nsh + 1],
    window)."""
    from .abinitio import sphere_mask
    n = int(maps[0].shape[0])
    dev = maps[0].device
    w = sphere_mask(n, min(0.5 * float(diameter_px), 0.45 * n), max(2.0, 0.04 * n), dev) if window is None else \
        window.to(dev).float().clamp(0, 1)
    f = window_fsc(maps, w, smooth)
    sh, nsh = _shells(n, dev)
    valid = torch.zeros(nsh + 1, dtype=torch.bool, device=dev)
    valid[2:nsh] = True
    levels = []
    for m in maps:                      # (each half's own power in the window)
        y = torch.fft.rfftn(m.float() * w)
        levels.append((1.0 - f) * _smooth(_cross(y, y, sh, nsh), valid, smooth))
        del y
    return torch.stack(levels), w


def scale_sample_to_level(z: torch.Tensor, level: torch.Tensor, window: torch.Tensor, smooth: int = 2,
                          lo: float = LEVEL_CLAMP[0], hi: float = LEVEL_CLAMP[1]) -> tuple[torch.Tensor, list]:
    """z's power per shell in `window` rescaled to `level` (the global noise level of the half): factor
    clamped to [lo, hi] (the quarters miss shared noise: never less; > hi is not trusted), smoothed over shells."""
    n = int(z.shape[0])
    sh, nsh = _shells(n, z.device)
    pz = _ssum((lambda Z: Z.real ** 2 + Z.imag ** 2)(torch.fft.rfftn(z * window)), sh, nsh)
    valid = torch.zeros(nsh + 1, dtype=torch.bool, device=z.device)
    valid[2:nsh] = True
    Zr = torch.fft.rfftn(z)
    raw = _ssum(Zr.real ** 2 + Zr.imag ** 2, sh, nsh)
    del Zr
    valid &= raw > 1e-6 * float(raw[2:nsh].max().clamp_min(1e-30))   # the sample's band (zero past the half's band end;
    # the windowed power leaks past it, so the band is read from the sample itself)
    ratio = level.to(pz.dtype) / _smooth(pz, valid, smooth).clamp_min(1e-30)
    ratio = torch.where(valid, ratio.clamp(lo, hi), torch.ones_like(ratio))
    ratio = _smooth(ratio, valid, smooth)
    Z = torch.fft.rfftn(z)
    Z *= ratio.sqrt().to(Z.real.dtype)[sh].reshape(Z.shape)
    return torch.fft.irfftn(Z, s=z.shape), [round(float(v), 4) for v in ratio[:nsh]]
