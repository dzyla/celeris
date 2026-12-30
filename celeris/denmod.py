# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Density modification of two half maps (after Terwilliger et al. 2020, Phenix resolve_cryo_em), done on each half
separately and cross-validated between them, and the DensityModify job.

    r = density_modify(h1, h2, mask, apix)    # r["half1"], r["half2"]: modified half maps; r["map"]; r["fsc"]: curves

For each half i on its own:
    1. x_i = F A_i: the half map through a per-shell filter F = the B-factor of the half maps' Guinier fit (as
       Sharpen's) times FSC^p (filter_power p = 0.5; p = 1, the half's Wiener filter, left the prior
       less high-resolution signal to work on). Its noise: F (A_1 - A_2) / sqrt(2), one standard deviation inside and
       one outside the protein.
    2. A prior for the density values (the "histogram"): inside the protein, a mixture of K Gaussians fitted to x_i's
       own voxels with the noise deconvolved (extreme deconvolution: each component seen with variance v_k + sigma^2);
       in the solvent one component (nearly flat). d_i = the posterior mean of every voxel, E[y | x_i] = sum_k r_k(x)
       (mu_k + v_k / (v_k + sigma^2) (x - mu_k)), blended by a soft protein mask M_i: d = M_i E_protein + (1 - M_i)
       E_solvent. For a Gaussian prior this is a scale factor (no information); the protein density's skewed
       distribution makes it non-linear: it lowers noise-sized values and keeps the atoms; in the solvent it flattens.
       Inside the protein the prior is on x / s (local_scale_a 8 A): s = local_scale, the local signal sd (the local
       variance of x in a Gaussian window less the noise variance) relative to the whole protein's, each voxel's noise
       sigma / s (heteroscedastic EM), the posterior mean times s again - one prior shape for a sharp core and a
       weaker, more mobile domain, which a global prior took for low density and flattened.
       M_i is half i's own: made from that half alone (low-passed to max(6 A, 2 x the resolution), threshold from the
       half difference's noise level, +1 A, 4 A soft edge), inside the solvent mask.
    3. Maximum-likelihood combination per Fourier shell: A_i and D_i, each = alpha S + error, the errors of half 1's
       maps independent of half 2's. From the masked spectra, products with the other half's input map give the signal
       power P = <A_1 A_2*> and each map's signal scale (alpha_D1 = <D_1 A_2*> / P), products within a half the error
       covariance; the best linear estimate of S is w = Sigma^-1 g (Sigma: the covariance of (A_i, D_i), g = P (1,
       alpha_D)); U_i = w . (A_i, D_i) / q, q = w . g / P, is an unbiased half map again (signal scale 1), and q the
       predicted squared correlation with the truth (for the input half: its FSC). Shells where it would not beat
       the input half keep the input. split_weights (default): two sets of weights, from the spectra masked to the
       protein (M_i) and to the rest of the solvent mask (detergent, a nanodisc, disordered parts), U_i = M_i' U_prot +
       (1 - M_i') U_rest (M_i' = M_i within the solvent mask); U_rest is left as the estimate w . X (signal scale q, not
       divided by it: in a region with no signal q ~ 0 and the division multiplied its noise by up to 1000), and where
       it keeps the input, the input times its own Wiener weight q_in. A modified map is used only where its
       covariance with the other half reads positive.
The final map: the average of the two modified halves through Sharpen's filter with the cross-validated FSC (the
input's B-factor, sqrt(2 fsc_cv / (1 + fsc_cv)), low-passed at its 0.143 crossing). (Combining the averages (A_1 +
A_2) / 2 and (D_1 + D_2) / 2 once more by the same per-shell likelihood, which prices what the prior makes alike in
both halves, gave the same map-model FSC: beta-gal 0.373 vs 0.375; again with the weights of the average
from its own covariances, -0.001 to +0.005 on the four sets below.)

What the halves share: the solvent mask (from both halves' average at 15 A, as a refinement's), the filter F, the two
noise levels and the per-shell weights (a few numbers per shell, each from hundreds to thousands of Fourier
coefficients). No voxel of one half map enters the other's modified map (the local scale and the protein / rest
regions are each half's own). But the prior is the same non-linear operation on the same signal in both halves: what
it makes from the signal is common to both modified halves whether it is true or not, so the plain FSC between the two
modified halves counts it as signal (beta-gal 2.99 A input: 2.53 A that way).

Reported FSC: the cross-validated FSC, fsc_cv = FSC(U_1, A_2) FSC(U_2, A_1) / FSC(A_1, A_2) (all corrected masked
FSCs, abinitio.corrected_masked_fsc, in the solvent mask). FSC(U_1, A_2) / sqrt(FSC(A_1, A_2)) is U_1's correlation
with the truth, measured against the other half's untouched map (its noise is independent of everything done to half
1, and what the prior made alike in both halves does not correlate with it unless it is true); the product of the two
halves' correlations is the FSC two independent half maps of that quality would have. For the input halves it is their
FSC. Its 0.143 crossing is the job's resolution; the modified halves' own FSC is written beside it.

Measured (scripts/denmod_eval.py: the solvent mask automatic, the model docked into the input average -
FitModel's global search for CB1 - the mean map-model FSC in the model mask over res .. res - 0.6 A, res = the input's
0.143; per-shell filters do not change it, so it measures phases). Input / filter_power 1 alone / with the three changes below / Phenix
resolve_cryo_em 2.1-6048 (defaults, sequence file with all copies; 0.7-1.8 min on 16 cores):
    beta-gal, EMPIAR-10204, 4,452 particles, D2, 2.98 A, vs 6CVM:      0.266 / 0.410 / 0.424 / 0.428
    INX-6 in nanodiscs, EMPIAR-10291, 100.6k, C8, 3.48 A, vs 6KFH*:    0.137 / 0.205 / 0.230 / 0.250
    HCN1, 39k, C4, 3.70 A, vs 5U6O:                                    0.274 / 0.290 / 0.361 / 0.317
    CB1-Gi-scFv16, EMPIAR-10288, 91k, C1, 3.81 A, vs 6N4B:            0.296 / 0.337 / 0.376 / 0.431
(* a model from the same images. Over 6 A .. res: 0.811 / 0.841 / 0.847 / 0.843, 0.702 / 0.715 / 0.717 / 0.728, 0.716
/ 0.703 / 0.730 / 0.739, 0.708 / 0.706 / 0.724 / 0.732). Each change alone, band as above (beta-gal / INX-6 / HCN1 /
CB1): filter_power 0.5 +0.012 / +0.002 / +0.035 / +0.026, then local_scale_a 8 +0.003 / +0.001 / +0.018 / +0.010, then
split_weights -0.001 / +0.023 / +0.019 / +0.003. CB1 per chain (input / with the changes / Phenix): G alpha 0.25 / 0.31 / 0.39, G
beta 0.33 / 0.38 / 0.46, scFv 0.32 / 0.38 / 0.44, receptor 0.11 / 0.22 / 0.21: the remaining gap is in the
well-ordered soluble chains.
Time per call on an idle RTX 4500 Ada (median of 5): box 256 (HCN1) 1.36 -> 1.61 s, the refinement hook's lean call
1.04 -> 1.28 s; box 240 (CB1) 1.06 -> 1.29 s, lean 0.79 -> 1.02 s; peak GPU memory 1.74 -> 1.92 / 1.43 -> 1.58 GiB.
In refinement (reference_prior) the estimator is refdenmod.refine_half: each half from its own data, the noise level
from the global per-shell FSC, no combination against the other half (its numbers in refdenmod's docstring). The
measurements in this paragraph are of this module's density_modify run inside the refinement on both halves, the
estimator used there before (Refine3D preset Membrane or flexible = nu + ref_denmod + particle_scale + marginalize 4,
from a map alone, pad 2; map-model FSC in the model mask after FitModel docking, scripts/mapquality_eval.py): HCN1 39k
(5U6O, 4.5-3.6 A) 0.6107 / 0.6106 (two runs) -> 0.6211 / 0.6228, 3.983 -> 3.944 / 3.940 A (interpolated); CB1 91k
(6N4B, 4.5-3.6 A) 0.5378 / 0.5379 -> 0.5582 / 0.5567, 3.893 -> 3.888 / 3.857 A; beta-gal 153k (EMPIAR-10204, 6CVM,
3.5-2.8 A) 0.8576 -> 0.8580 / 0.8581, 2.521 A (the second new run of each is the version with the sign rule; the
first, the one before it).
With a later Membrane or flexible preset (local_reg instead of nu, align_res_factor 2, noise per
micrograph, ref_denmod), one run each: HCN1 0.6623 -> 0.6714, 3.818 -> 3.825 A; CB1 0.5841 -> 0.5918, 3.740 -> 3.721 A;
326 -> 334 s / 572 -> 574 s.
On the synthetic phantom (tests/test_denmod.py, seed 0, 6 A - 3.2 A) the FSC with the truth where the atoms are
0.648 -> 0.866 (before 0.681), in the whole solvent mask 0.825 -> 0.932 (before 0.928); in an empty region of the mask
the two modified halves' common part is 3e-5 of theirs at the atoms (nothing invented).
local_scale: the local variance is the window's own, G(x^2 w) / G(w) - (G(x w) / G(w))^2 (it
smoothed (x - each neighbour's own mean)^2: a 64-voxel sinusoid at a zero crossing read 0.32 for 0.84); ones when the
protein's signal variance is not reliably positive (it divided by 1e-30 and overflowed float32: NaN halves with B -400
and the solvent mask as protein boundary); with no solvent voxels the rest of the soft mask takes the protein's
posterior (it took a prior fitted to x / s, evaluated on x). The four bench sets moved <= 0.001.
Both input halves with their phases randomised (independently) past 4 A (beta-gal) / 5 A (CB1, HCN1), the 15 shells
past it: the modified average's map-model FSC 0.04 -> 0.31 (before 0.20) / 0.005 -> 0.050 (0.055) / 0.06 -> 0.10
(0.13) - Fourier terms extrapolated from the lower shells, against an independent model - while the cross-validated
FSC there stays 0.037 / 0.001 / 0.041 (input 0.011 / -0.002 / 0.014) and the modified halves' own FSC reads 0.39 /
-0.13 / 0.18: the reported resolution does not count what cannot be checked against the untouched other half.
Tried, neutral or worse (same bench): the protein prior from deposited density - an oracle prior fitted to
the docked model's map through the same filter was worse than the self-fit on all four (-0.007 / -0.025 / -0.009 /
-0.005), a prior from a sharper map of the same half (B -30 / -60: -0.002 to -0.07), the prior fitted on the halves'
average (+0.000 to +0.002; HCN1 -0.006), 4 or 5 components; the protein mask from the sequence's volume (the sample
record's mass x 1.21 A^3 / Da, x 1 / 1.3 / 1.6: CB1 -0.003 to -0.015; even the docked model's own mask, an oracle,
-0.012 to +0.011), its k_sigma 3 / 8 (+-0.005), its low-pass 5 / 10 A (+-0.004); cycles done the published way (each
cycle's prior and filter from the last combined halves, combined with the untouched input against the other untouched
half; or a three-way combination with the first modified map): 2 cycles -0.004 / +0.002 / +0.005 / +0.004, 3 cycles
worse, at 2-3x the time; weights per region of local resolution (2 / 3 bins: noisier weights, -0.06 to +0.001); a
z-test gate on the modified map's correlation (2 / 3 / 5 sigma) or no modification past the filter's end (the modified
map's weak extrapolation past the FSC cut-off helps on average: -0.00 to -0.05); a directional (anisotropic) Wiener
filter or the anisotropic B-factor removed from the prior's input (CB1 -0.05 / -0.11); a local noise level (10 A
window); the noise scaled by 0.7 / 1.4; B +-20 / +30 / +60 on top of the Guinier fit; filter_power 0.25 / 0.35 / 0.7;
modifying the halves' average (half the noise) with Stein-corrected weights (the diagonal Stein term misses the noise
the non-linearity moves across shells: the weights' covariance 1.3-1.4x too high near the resolution, -0.06 on CB1);
the prior's input continued past the FSC's end (extend_to, off: mixed and fragile, numbers at the setting).
Also neutral or worse: more cycles (each from the last combined halves: beta-gal 0.369 / 0.369 / 0.355 /
0.348 for 1 / 2 / 3 / 5), 5 prior components, the prior on the density divided by its local level (with the Wiener
filter p = 1), further modified maps from other B-factors combined alongside, local FSC weighting in 40 A windows, the
input's local-resolution filter. Not a mask effect: the input times the solvent mask (or Phenix's mask) scores as the
input.

E6 gap to Phenix resolve_cryo_em (scripts/denmod_gap.py): the self-fitted protein mixture collapses to near-delta components (heteroscedastic EM with each voxel's
noise sp / local scale, overstated where the scale is floored): the posterior mean posterizes, the modified half
correlates less with the model than its input from 3.5 A and negatively past 2.7 A (aldolase vs 1ZAH). Now (job
defaults): prior "auto" = library_prior (model-map histograms of 12 public X-ray proteins at 0.8 / 0.65 x res,
placed on the self-fit's mean / sd) or the self fit, chosen per map by selection_score (FSC of each modified half with
the other untouched half over res .. res - 0.6 A; no model); adaptive_stats (windows widen where a shell's signal is
< 3 SE); reach_ratio 0.8 (fsc_tail weights past the FSC end); final_filter match_input + extend (the input map's own
amplitude per shell, Sharpen's cv filter past its resolution: Q compares content, not sharpening). Dev M1 (E6 vs X-ray)
aldolase / AcrB / Hb / GroEL / catalase 0.342 -> 0.499 / 0.437 -> 0.444 / 0.179 -> 0.201 / 0.189 -> 0.258 / 0.350
-> 0.427 (Phenix 0.474 / 0.474 / 0.203 / 0.270 / 0.427); 15 dev entries all >= before. Neutral or worse: cycles 2 / 3,
target_gain > 1, target_local / band_levels (+-0.005), local_scale_a 4 / 6 (one entry down), protein_extend_a 3 (phantom
0.869 -> 0.754), fixed +-5 / +-10 smoothing. Hb Q stays -0.011 vs the input map (before -0.015, Phenix -0.013).
reference_prior accepts only the measured REFERENCE_SETTINGS (refdenmod.MEASURED_SETTINGS); its estimator is
refdenmod.refine_half (one half, its own data), not density_modify. 3 candidates cost ~3x one call.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np
import torch

from . import gpu
from .jobspec import params_of, settings_of, warn_mark
from .maputil import kgrid3, read_mrc, resolution_from_fsc, write_mrc
from .plotstyle import GRAY, T, image_axes, plt, themed, title, top, warnings_text
from .project import Job, Project, has_classes, logged


@dataclass
class DensityModifySettings:
    mask: str = "auto"              # solvent mask: "auto" (from the half maps, as Sharpen's "halves"; a helical
                                    # refinement: its own), "input" (the input job's own mask: the refinement's / the
                                    # Sharpen job's), or a MaskCreate job (number) / mask .mrc (path)
    cls: int = 0                    # an input with classes: the class (1-based); 0: the class with most particles
    components: int = 3             # Gaussians in the protein density prior (5: the same, beta-gal and INX-6)
    b_factor: float = 0.0           # B-factor (A^2, RELION sign) of the filter the prior works on and of the final
                                    # map; 0: the half maps' Guinier fit (as Sharpen; beta-gal -63: -30 / -100 worse)
    fit_from_a: float = 10.0        # Guinier fit from this resolution to the map's
    smooth_shells: int = 2          # the per-shell statistics averaged over +- this many shells (0: none)
    protein_lowpass_a: float = 0.0  # each half's own protein mask (the prior's protein / solvent boundary) from that
                                    # half low-passed to this resolution; 0: max(6 A, 2 x the resolution); < 0: the
                                    # solvent mask instead (beta-gal / INX-6 0.355 / 0.205 vs 0.358 / 0.213)
    protein_extend_a: float = 1.0   # ... grown by this much (A; 3: slightly worse with the self-fitted prior; with the library
                                    # prior 3 moved M1 by -0.008 .. +0.007 over 15 development entries and the
                                    # haemoglobin Q -0.011 -> -0.010, but the phantom of tests/test_denmod.py (a tight
                                    # solvent mask) 0.869 -> 0.754 at the atoms: kept at 1)
    protein_soft_a: float = 4.0     # ... with a soft edge this wide (A)
    filter_power: float = 0.5       # the prior's input: each half through the B-factor x FSC^filter_power (1: FSC, the
                                    # half's Wiener filter; 0.5 keeps more high-resolution signal for
                                    # the prior to work on - map-model FSC (top 0.6 A band) +0.012 / +0.026 /
                                    # +0.035 / +0.002 on beta-gal / CB1 / HCN1 / INX-6; 0.25 and 0.7 worse on average)
    local_scale_a: float = 8.0      # protein values divided by their local signal scale (local_scale: the deconvolved
                                    # local sd in a Gaussian window of this sd, A) before the prior and multiplied back
                                    # after, so a weak domain is not taken for low density; 0: off.
                                    # With filter_power 0.5: +0.003 / +0.010 / +0.018 / +0.001 (4 and 15 A: less)
    local_scale_floor: float = 0.1  # ... the local signal variance at least this share of the protein's (0.03: worse)
    local_center_a: float = 0.0    # EXPERIMENTAL: fit the protein prior to density minus its own half's smooth local
                                    # mean (Gaussian sd, A), then add that mean back; 0: off. Local scale and noise
                                    # refer to the residual. 16 A gave small fixed-model gains on three local subsets;
                                    # does not change the solvent prior or make modified halves independent.
    extend_to: float = 0.0          # the prior's input continued past the input FSC's end (<= 0.01) up to this x the
                                    # resolution, at the weight extend_weight (x the B-factor): Fourier terms the prior
                                    # can extrapolate into; 0: off. 0.7 / 0.1: beta-gal / INX-6 / HCN1 / CB1 -0.009 /
                                    # +0.011 / +0.020 / +0.007; 0.8 -0.009 / +0.003 / +0.009 / -0.004; 0.75 / 0.05
                                    # -0.003 / +0.007 / +0.005 / -0.001; 0.7 / 0.2 -0.021 / -0.061 / -0.052 / +0.006
                                    # (the noise past the FSC's end swamps the prior): off, too fragile
    extend_weight: float = 0.1      # ... the weight of those shells
    split_weights: bool = True      # the combination's per-shell weights measured separately in the protein (the half's
                                    # own protein mask) and in the rest of the solvent mask (detergent, disordered
                                    # parts), each applied there; False: one set of weights in the solvent mask. Split
                                    # vs one set: -0.001 / +0.003 / +0.019 / +0.023; three or four regions by
                                    # local resolution: worse (noisier weights)
    cv_split: bool = False          # the per-shell combination weights of each Fourier voxel fitted on the voxels of
                                    # the other parity (checkerboard of kx + ky + kz), so past the lowest three shells
                                    # (fitted on all their voxels, too few to split) the cross-validated FSC is
                                    # measured on voxels the weights were not fitted to. No in-sample bias to remove:
                                    # 6 phantoms cv - true FSC +0.0049 vs +0.0046 without; beta-gal cv 2.553 vs
                                    # 2.569 A, map-model mean FSC 2.89-2.29 A 0.445 vs 0.441
    prior: str = "auto"             # the protein density prior: "self" (a mixture fitted to the half's own values,
                                    # noise deconvolved; the original prior: its components collapse to
                                    # near-delta peaks and the posterior mean posterizes the map - aldolase E6 map-model
                                    # FSC 0.342, the modified half anti-correlated with the model past 2.7 A),
                                    # "library" (library_prior: the histogram of protein model maps at target_ratio x
                                    # the input resolution, put on the half's own deconvolved signal mean / sd; 0.498),
                                    # or "auto" (each of AUTO_CANDIDATES, keeping the one whose modified halves agree
                                    # best with the other untouched half past the resolution: selection_score; the
                                    # library wins on 12 of 15 development entries, self on a 2.2 A map, 0.149 vs 0.075)
    target_ratio: float = 0.8       # ... the library histogram's resolution, x the input resolution (0.65 / 0.8 / 1.0
                                    # / 1.2 tried: 0.65-0.8 best on M1, 1.0 gentler on Q)
    target_envelope_a: float = 3.5  # ... its region: within this distance of an atom (1.5 / 2.5 / 3.5 in the table;
                                    # 3.5 >= 2.5 on 4 / 5 E6 entries, 1.5 worse)
    adaptive_stats: bool = True     # the combination's per-shell statistics averaged over a window that widens where
                                    # the shell's signal power is not adaptive_z standard errors above 0 (up to
                                    # adaptive_max shells; _adaptive_smoother); False: +- smooth_shells everywhere
                                    # (GroEL E6 +0.031, others +-0.003; fixed +-5 / +-10 shells: -0.06 on aldolase)
    adaptive_z: float = 3.0         # ... until the window's signal power is this many standard errors above zero
    adaptive_max: int = 12          # ... at most +- this many shells
    auto_candidates: str = ""       # prior "auto": a "library:0.8,library:0.65,self" style list; "": AUTO_CANDIDATES
    target_gain: float = 1.0        # ... the library histogram's sd x this times the half's deconvolved signal sd
                                    # (1.2 / 1.5: worse on 5 / 5 E6 entries)
    target_local: bool = False      # a prior model per region: the library histogram at each region's local
                                    # resolution (localres of the two halves, clamped to 1 .. 2.2 x the resolution),
                                    # target_levels models from the resolution to the coarsest, each voxel's posterior
                                    # mean blended linearly between the two levels its local resolution lies between
                                    # (15 development entries: within +-0.004 of one global model; off). The local
                                    # resolution is from both halves: each half's per-region model depends on the
                                    # other half (a shared statistic, as the solvent mask)
    target_levels: int = 3          # target_local: the number of local-resolution levels
    band_levels: int = 0            # a prior model per resolution band (0 / 1: off): the prior's input split into this
                                    # many nested low-passes (2 x, 1.4 x the resolution, ..., all), each modified with
                                    # the library histogram at target_ratio x its own cut-off (prior "library"; "self":
                                    # its own fit), and the modified map assembled shell by shell from the band each
                                    # shell belongs to, before the per-shell combination (+-0.005; off)
    final_filter: str = "match_input"  # the final map's filter: "cv" Sharpen's (B x sqrt(2 F / (1 + F)), cut at F's
                                    # 0.143) with F the cross-validated FSC (the original filter); "cv_input_cut" the same
                                    # cut at the input's resolution; "input" with the input FSC; "match_input": per
                                    # shell the input map's own (Sharpen-filtered) amplitude in the mask - the
                                    # modification changes content, not sharpening. Per-residue Q against the input
                                    # map: haemoglobin -0.0136 (cv) vs -0.0112, EMD-73503 -0.021 vs -0.001; map-model
                                    # FSC unchanged (per-shell)
    extrapolate: bool = False       # research: past the shells the other half can verify, the modified map's share
                                    # modelled from its trend (extrapolated_weights), to extrapolate_ratio x the
                                    # resolution, extrapolate_z standard errors below the fit; protein region only.
                                    # FSC_cv still measures those shells against the other half (phase-randomised
                                    # controls: its crossing never past the randomisation edge); the final filter
                                    # cuts at its crossing, so they are in map_unsharpened only. Off: on the E9
                                    # held-out TRAP map M1 +0.008 raw but -0.009 amplitude-matched, and amplitude-
                                    # matched -0.007 on catalase (development); the gain is in sharpening as much as
                                    # in content. Since the accepted measured weights are kept (extrapolated_weights)
                                    # the 15 development entries are never below off (-0.0002 amplitude-matched);
                                    # +0.018, +0.056 raw on the 2.2 A maps, +0.003 .. +0.008 on three (not tested on a
                                    # held-out set)
    extrapolate_filter: bool = False  # ... with extrapolate: the final map's filter continued into those shells
                                    # with the modelled FSC (_extrapolated_filter), so they reach map.mrc. Off: Q of the
                                    # delivered map fell on 4 of 15 development entries (EMD-73503 -0.087, 59 % of
                                    # residues losing > 0.05): the modelled FSC overstates those shells
    extrapolate_ratio: float = 0.7  # extrapolate: up to this multiple of the resolution
    extrapolate_z: float = 1.0      # extrapolate: this many standard errors below the fitted trend
    final_filter_extend: bool = False  # match_input: past the input's resolution the "cv" filter, to the
                                    # cross-validated crossing. Off by the pre-registered rule
                                    # (15 development + 4 held-out entries): both
                                    # variants one Q regression (haemoglobin -0.011), entries with > 10 % of residues
                                    # losing > 0.05 in Q: on 4 (AcrB, haemoglobin, GroEL, CB1), off 1 (haemoglobin);
                                    # mean dQ on +0.0006, off -0.0023; M1 the same (the filter acts after it)
    protein_mass_kda: float = 0.0   # the protein's mass (kDa, e.g. from its sequence; 0: not given; development entries
                                    # with the models' mass: M1 -0.079 .. +0.039, not uniform): each half's protein
                                    # mask threshold set so that it holds mass x 1.21 A^3 / Da (the rest of the solvent
                                    # mask - a micelle, disorder - then takes the solvent / rest statistics)
    box_margin_a: float = 0.0       # research: modify the cube around the solvent mask + this margin (A), not the
                                    # whole box (_boxed); 0: off (5 / 10 A on 15 development entries: -0.015 ..
                                    # +0.025 in M1, EMD-73503 Q -0.025 at 5 A: not uniform)
    aniso_prior: bool = False       # the prior's input with the halves' anisotropic fall-off removed (anisotropy_
                                    # flattener; mean B kept; development entries: M1 -0.10 .. +0.01: off)
    cycles: int = 1                 # cycles: from the second on, the prior works on the last cycle's combined halves
                                    # (filtered as the input; noise from their difference), the combination with the
                                    # untouched input halves as in the first (Terwilliger et al. 2020, step 7); 2 / 3
                                    # worse on 4 / 5 E6 entries (aldolase 0.498 -> 0.482 -> 0.462)
    reach_ratio: float = 0.8        # the prior's input continued past the input FSC's end to this x the resolution,
                                    # weighted by the FSC's fitted exponential tail (fsc_tail) ^ filter_power; 0: off
                                    # (E6: +0.001 / +0.008 / +0.014 / +0.016 / 0 with the self prior)


# --------------------------------------------------------------------------------------------- shells
def _shell_index(n: int, dev) -> torch.Tensor:
    return torch.round(kgrid3(n, dev)).long().clamp(max=n // 2).reshape(-1)


def _ssum(x: torch.Tensor, sh: torch.Tensor, nsh: int) -> torch.Tensor:
    return torch.zeros(nsh, device=x.device, dtype=gpu.wide(x)).index_add_(0, sh, x.reshape(-1).to(gpu.wide(x)))


def _smooth(v: torch.Tensor, w: int) -> torch.Tensor:
    if w <= 0:
        return v
    k = torch.ones(2 * w + 1, dtype=v.dtype, device=v.device)
    num = torch.nn.functional.conv1d(v[None, None], k[None, None], padding=w)[0, 0]
    den = torch.nn.functional.conv1d(torch.ones_like(v)[None, None], k[None, None], padding=w)[0, 0]
    out = num / den
    out[:3] = v[:3]                 # the lowest shells change fast: as measured
    return out


def _adaptive_smoother(p_sum: torch.Tensor, p2_sum: torch.Tensor, cnt: torch.Tensor, w0: int, wmax: int,
                       z: float):
    """A per-shell smoother for shell sums: each shell's statistics are the per-voxel mean over +- w shells (times the
    shell's own voxel count), w the smallest of w0 .. wmax at which the window's signal power p_sum (sums of
    Re(A1 A2*)) is z standard errors above 0 (its standard error from p2_sum, the sums of the squared products); wmax
    where none is. Where the shell holds a clear signal the window stays w0 (as _smooth); where the signal is a small
    part of the noise the window widens until the signal is measured (Terwilliger et al. 2020 smooth the FSC there
    and carry error ratios over from lower shells for the same reason). The lowest 3 shells: as measured."""
    nsh = len(p_sum)

    def box(v, w):
        k = torch.ones(2 * w + 1, dtype=v.dtype, device=v.device)
        return torch.nn.functional.conv1d(v[None, None], k[None, None], padding=w)[0, 0]
    width = torch.full((nsh,), wmax, dtype=torch.long, device=p_sum.device)
    done = torch.zeros(nsh, dtype=torch.bool, device=p_sum.device)
    for w in range(w0, wmax + 1):
        zz = box(p_sum, w) / box(p2_sum, w).clamp_min(1e-300).sqrt()
        hit = (zz >= z) & ~done
        width[hit] = w
        done |= hit
    cnt = cnt.clamp_min(1)
    cache = {w: box(cnt, w) for w in range(w0, wmax + 1)}

    def smooth(v: torch.Tensor, _w=None) -> torch.Tensor:
        out = v.clone()
        for w in range(w0, wmax + 1):
            sel = width == w
            if bool(sel.any()):
                out[sel] = (box(v, w) / cache[w] * cnt)[sel]
        out[:3] = v[:3]
        return out
    smooth.width = width
    return smooth


def fsc_tail(f: torch.Tensor, k_end: int, f_hi: float = 0.2) -> torch.Tensor | None:
    """The FSC past its end (k_end, its first shell <= 0.01) continued as Terwilliger et al. 2020 smooth it below
    FSC_min: f(s) = f(s1) exp(-H (s^2 - s1^2)), s1 the last shell above f_hi, H fitted to log f over s1 .. k_end
    (shells with f > 0). The whole curve with that tail; None where no fall-off can be fitted."""
    fc = gpu.exact(f).clone()           # (float64; on the CPU for MPS, which has none)
    above = torch.nonzero(fc[3:k_end] >= f_hi)
    if not len(above):
        return None
    s1 = 3 + int(above[-1])
    s = torch.arange(len(fc), device=fc.device, dtype=fc.dtype)
    sel = (s > s1) & (s < k_end) & (fc > 0)
    if int(sel.sum()) < 3:
        return None
    x = s[sel] ** 2 - s1 ** 2
    y = torch.log(fc[sel]) - math.log(float(fc[s1]))
    h = -float((x * y).sum() / (x * x).sum())
    if not (h > 0 and math.isfinite(h)):
        return None
    tail = float(fc[s1]) * torch.exp(-h * (s ** 2 - s1 ** 2))
    out = fc.clone()
    out[k_end:] = tail[k_end:]
    return gpu.back(out, f)


MOMENT_CHUNK = 1 << 24      # _weighted_moments: voxels per chunk (128 MB of float64)


def _weighted_moments(x: torch.Tensor, w: torch.Tensor, dtype, n_sample: int) -> tuple[float, float, torch.Tensor]:
    """The weighted mean and variance of x over the voxels with w > 0 (two passes of running sums in dtype, chunk by
    chunk: no copy of the selected voxels) and every max(1, n // n_sample)-th of those voxels' values (n of them), the
    sample fit_prior's start takes its median of - the same voxels as x[w > 0][::step]."""
    sw = swx = 0.0
    cnt = 0
    for i in range(0, len(x), MOMENT_CHUNK):
        wc = w[i:i + MOMENT_CHUNK].to(dtype).clamp_min(0)
        sw += float(wc.sum())
        swx += float((wc * x[i:i + MOMENT_CHUNK].to(dtype)).sum())
        cnt += int((wc > 0).sum())
    if cnt == 0 or sw <= 0:
        raise ValueError("fit_prior: no voxels with a positive weight")
    mean = swx / sw
    step = max(1, cnt // n_sample)
    svar, seen, picks = 0.0, 0, []
    for i in range(0, len(x), MOMENT_CHUNK):
        wc = w[i:i + MOMENT_CHUNK].to(dtype).clamp_min(0)
        xc = x[i:i + MOMENT_CHUNK].to(dtype)
        svar += float(((xc - mean) ** 2 * wc).sum())
        idx = torch.nonzero(wc > 0)[:, 0]
        first = (-seen) % step                  # the first of these whose rank among the selected is a multiple of step
        picks.append(xc[idx[first::step]])
        seen += len(idx)
        del wc, xc, idx
    return mean, svar / sw, torch.cat(picks)


# --------------------------------------------------------------------------------------------- the prior
def fit_prior(x: torch.Tensor, w: torch.Tensor, sigma, k: int = 3, iters: int = 80, max_n: int = 400_000,
              seed: int = 0) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A mixture of k Gaussians (pi, mu, v) for the noise-free values y of voxels x = y + N(0, sigma^2), weights w
    (extreme deconvolution, 1D). sigma: one number, or a map like x (each voxel's own noise: heteroscedastic). Fitted on
    at most max_n voxels (k = 1 with one sigma: on all of them, below)."""
    dev = x.device
    wide = gpu.wide(x)                            # (float32 on MPS)
    het = torch.is_tensor(sigma) and sigma.numel() > 1
    if k == 1 and not het:  # one component: the EM below depends on the weighted mean and variance alone (b - mu' =
        # v / tot (x - mean)), so the same iterations run on those two numbers of every voxel. The solvent fit was a
        # 400k sample drawn by a CPU randperm of all its voxels (16M at box 256: 0.27 s of the 0.3 s fit).
        # Running sums over chunks: the solvent is most of the box, and its voxels and weights gathered in float64
        # with their temporaries were ~12 GiB at box 604 (DensityModify out of memory on a 24 GB card)
        mean, var_x, sample = _weighted_moments(x.reshape(-1), w.reshape(-1), wide, 100_000)
        s2 = float(sigma) ** 2
        mu = float(sample.median())                                   # the start, as below: the median
        v = max(var_x - s2, 1e-6 * var_x + 1e-12)
        for _ in range(iters):
            tot = v + s2
            c = v / tot
            mu = mu + c * (mean - mu)
            v = max(c * c * var_x + v * s2 / tot, 1e-8 * var_x + 1e-12)
        one = lambda a: torch.tensor([a], device=dev, dtype=gpu.wide(dev))   # noqa: E731 (float32 on MPS)
        return one(1.0), one(mu), one(v)
    w = w.reshape(-1)
    sel = torch.nonzero(w > 0)[:, 0]
    if len(sel) > max_n:
        g = torch.Generator(device="cpu").manual_seed(seed)
        sel = sel[torch.randperm(len(sel), generator=g)[:max_n].to(dev)]
    x, w = x.reshape(-1)[sel].to(wide), w[sel].to(wide)    # (selected first, then widened: no full-size copies)
    if het:
        s2 = (sigma.reshape(-1)[sel].to(x.dtype) ** 2)[:, None]
        s2m = float(s2.mean())
    else:
        s2 = s2m = float(sigma) ** 2
    q = torch.linspace(0.5 / k, 1 - 0.5 / k, k, device=dev, dtype=x.dtype)
    mu = torch.quantile(x[:min(len(x), 100_000)], q)
    var_x = float(((x - (w * x).sum() / w.sum()) ** 2 * w).sum() / w.sum())
    v = torch.full((k,), max(var_x - s2m, 1e-6 * var_x + 1e-12) / k, device=dev, dtype=x.dtype)
    pi = torch.full((k,), 1.0 / k, device=dev, dtype=x.dtype)
    for _ in range(iters):
        tot = v + s2
        lp = torch.log(pi) - 0.5 * torch.log(2 * math.pi * tot) - 0.5 * (x[:, None] - mu) ** 2 / tot
        r = torch.softmax(lp, 1) * w[:, None]
        rs = r.sum(0).clamp_min(1e-12)
        b = mu + v / tot * (x[:, None] - mu)                 # each component's posterior mean of y
        bv = v * s2 / tot                                    # ... and variance
        pi = (rs / rs.sum()).clamp_min(1e-6)
        mu = (r * b).sum(0) / rs
        v = ((r * ((b - mu) ** 2 + bv)).sum(0) / rs).clamp_min(1e-8 * var_x + 1e-12)
    return pi, mu, v


def posterior_mean(x: torch.Tensor, prior, sigma, chunk: int = 4_000_000) -> torch.Tensor:
    """E[y | x] for x = y + N(0, sigma^2), y ~ the mixture prior (pi, mu, v); sigma one number or a map like x."""
    pi, mu, v = (p.float() for p in prior)
    het = torch.is_tensor(sigma) and sigma.numel() > 1
    sf = sigma.reshape(-1).float() if het else None
    out = torch.empty_like(x).reshape(-1)
    xf = x.reshape(-1)
    for i in range(0, len(xf), chunk):
        xx = xf[i:i + chunk, None]
        tot = v + (sf[i:i + chunk, None] ** 2 if het else float(sigma) ** 2)
        lp = torch.log(pi) - 0.5 * torch.log(tot) - 0.5 * (xx - mu) ** 2 / tot
        r = torch.softmax(lp, 1)
        out[i:i + chunk] = (r * (mu + v / tot * (xx - mu))).sum(1)
    return out.reshape(x.shape)


def _gauss(v: torch.Tensor, apix: float, sd_a: float) -> torch.Tensor:
    """v smoothed by a Gaussian of standard deviation sd_a (A), by FFT."""
    n = v.shape[0]
    k = torch.fft.fftfreq(n, device=v.device) / apix
    kz = torch.fft.rfftfreq(n, device=v.device) / apix
    kk = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2
    return torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-2 * math.pi ** 2 * sd_a ** 2 * kk), s=v.shape)


def local_scale(x: torch.Tensor, mask: torch.Tensor, sp: float, apix: float, sd_a: float,
                floor: float = 0.1, min_signal: float = 0.01) -> torch.Tensor:
    """The local signal scale of x inside the soft protein mask, relative to the whole protein's: sqrt((local variance
    of x - sp^2) / (variance of x - sp^2)), the local variance the window's own, G(x^2 w) / G(w) - (G(x w) / G(w))^2
    (G a Gaussian of sd sd_a A, w the mask), the local signal variance at least `floor` of the protein's (sp: x's
    noise sd). Ones (no scaling) when the protein's signal variance is not reliably positive (below min_signal of the
    variance of x): a ratio of local and global estimates near 0 / 0 is noise (and overflowed float32)."""
    inside = mask >= 0.5
    if not bool(inside.any()):
        return torch.ones_like(x)
    gv = float(((x - x[inside].mean()) ** 2)[inside].mean())
    sig = gv - sp ** 2
    if not (math.isfinite(sig) and sig > min_signal * gv):
        return torch.ones_like(x)
    # (the same numbers as _gauss three times, in place with one kernel: at box 604 the temporaries were ~8 GiB)
    n = x.shape[0]
    k = torch.fft.fftfreq(n, device=x.device) / apix
    kz = torch.fft.rfftfreq(n, device=x.device) / apix
    g = torch.exp(-2 * math.pi ** 2 * sd_a ** 2 * (k[:, None, None] ** 2 + k[None, :, None] ** 2 + kz[None, None, :] ** 2))

    def smooth(v):              # (v: a list holding the map, emptied here so that its memory goes before the FFT's)
        f = torch.fft.rfftn(v.pop())
        return torch.fft.irfftn(f.mul_(g), s=x.shape)

    w = mask.clamp_min(0)
    den = smooth([w.clone()]).clamp_min_(1e-3)
    lm = smooth([x * w]).div_(den)
    xxw = x * x
    xxw.mul_(w)
    del w
    lv = smooth([xxw]).div_(den)
    del den, g
    lv.sub_(lm * lm)
    del lm
    return lv.sub_(sp ** 2).clamp_min_(floor * sig).div_(sig).sqrt_()


_LIBRARY = {}


def library_prior(d_a: float, envelope_a: float = 2.5, k: int = 5, dev=None) -> tuple:
    """The density histogram of protein model maps cut at d_a A (restraint_data/denmod_histograms.npz, built by
    scripts/denmod_histograms.py from public X-ray structures: standardised quantile functions per resolution,
    interpolated in d), as a noise-free mixture of k Gaussians (pi, mu, v) for standardised values."""
    key = (round(float(d_a), 3), float(envelope_a), int(k))
    if key not in _LIBRARY:             # (fitted once on the CPU in float64: the same numbers on every device)
        import os
        t = np.load(os.path.join(os.path.dirname(__file__), "restraint_data", "denmod_histograms.npz"))
        res, env = t["resolutions"], t["envelopes_a"]
        e = int(np.argmin(np.abs(env - envelope_a)))
        d = float(np.clip(d_a, res[0], res[-1]))
        j = int(np.clip(np.searchsorted(res, d) - 1, 0, len(res) - 2))
        f = (d - res[j]) / (res[j + 1] - res[j])
        q = (1 - f) * t["quantiles"][e, j] + f * t["quantiles"][e, j + 1]
        v = torch.as_tensor(q, dtype=torch.float64)
        _LIBRARY[key] = fit_prior(v, torch.ones_like(v), 0.0, k, iters=300)
    d_ = torch.device(dev or "cpu")
    return tuple(p.to(gpu.wide(d_)).to(d_) for p in _LIBRARY[key])


DA_PER_A3 = 1 / 1.21           # protein density: Da per cubic A (1.21 A^3 per Da)


def _volume_k_sigma(h, m, apix: float, lp: float, sd: float, mass_kda: float) -> float:
    """The threshold (in noise sds of the low-passed half, as auto_mask's k_sigma) at which half h's low-passed map,
    inside the solvent mask, holds the protein's volume mass x 1.21 A^3 / Da (the solvent content a sequence or mass
    sets, as Terwilliger et al. 2020 use it)."""
    from .masking import _grid, _lowpass, _resize
    nb, vox = _grid(h.shape[0], apix, lp)
    lpm = _lowpass(_resize(h.float(), nb), vox, lp)
    mm = _resize(m.float(), nb) > 0.5
    vals = lpm[mm]
    want = int(round(mass_kda * 1000 / DA_PER_A3 / vox ** 3))
    if want < 1 or want >= len(vals):
        return 5.0
    flat = vals.reshape(-1).float()
    thr = float(torch.kthvalue(flat.cpu(), len(flat) - want + 1).values)      # the want-th largest value
    return max(thr / max(sd, 1e-30), 0.5)


def anisotropy_flattener(a1, a2, m, apix: float, res: float, lo_a: float = 10.0, cones: int = 24) -> torch.Tensor:
    """On the rfft grid: exp((u'Bu - tr B / 3) s^2 / 4), B the symmetric tensor fitted to per-cone Guinier B-factors of
    the masked cross-half power over lo_a .. res - multiplying the prior's input by it removes the halves'
    anisotropic fall-off and keeps their mean B (Phenix resolve_cryo_em removes anisotropy before density
    modification; Terwilliger et al. 2020). Ones where fewer than 6 cones can be fitted."""
    n = a1.shape[0]
    dev = a1.device
    f = torch.fft.fftfreq(n, device=dev) * n
    fx = torch.arange(n // 2 + 1, device=dev, dtype=torch.float32)
    kz, ky, kx = torch.meshgrid(f, f, fx, indexing="ij")
    r = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
    u = torch.stack([kz, ky, kx], -1) / r.clamp_min(1e-6)[..., None]
    i = np.arange(cones) + 0.5
    zc = i / cones
    phi = np.pi * (1 + 5 ** 0.5) * i
    rc = np.sqrt(1 - zc ** 2)
    dirs = np.stack([zc, rc * np.sin(phi), rc * np.cos(phi)], 1)
    cone = (u.reshape(-1, 3) @ torch.as_tensor(dirs, device=dev, dtype=torch.float32).T).abs().argmax(1)
    P = (torch.fft.rfftn(a1 * m) * torch.fft.rfftn(a2 * m).conj()).real.reshape(-1)
    sh = torch.round(r).long().reshape(-1)
    k_lo, k_hi = int(math.ceil(n * apix / lo_a)), int(n * apix / res)
    nsh = n // 2 + 1
    idx = sh.clamp(max=nsh - 1) * cones + cone
    sums = torch.zeros(nsh * cones, device=dev, dtype=gpu.wide(dev)).index_add_(0, idx, P.to(gpu.wide(dev)))
    cnts = torch.zeros(nsh * cones, device=dev, dtype=gpu.wide(dev)).index_add_(
        0, idx, torch.ones_like(P, dtype=gpu.wide(dev)))
    mean = (sums / cnts.clamp_min(1)).reshape(nsh, cones).cpu().double().numpy()
    B = np.full(cones, np.nan)
    ks = np.arange(k_lo, k_hi + 1)
    for c in range(cones):
        y = mean[k_lo:k_hi + 1, c]
        ok = y > 0
        if ok.sum() > 3:
            B[c] = -2.0 * np.polyfit((ks[ok] / (n * apix)) ** 2, np.log(y[ok]), 1)[0]     # power ~ exp(-B s^2 / 2)
    okc = np.isfinite(B)
    if okc.sum() < 6:
        return torch.ones_like(r)
    d = dirs
    Am = np.stack([d[:, 0] ** 2, d[:, 1] ** 2, d[:, 2] ** 2, 2 * d[:, 0] * d[:, 1], 2 * d[:, 0] * d[:, 2],
                   2 * d[:, 1] * d[:, 2]], 1)
    x = np.linalg.lstsq(Am[okc], B[okc], rcond=None)[0]
    bt = np.array([[x[0], x[3], x[4]], [x[3], x[1], x[5]], [x[4], x[5], x[2]]])
    q = torch.einsum("...i,ij,...j->...", u, torch.as_tensor(bt, device=dev, dtype=torch.float32), u)
    flat = torch.exp((q - float(np.trace(bt)) / 3) * (r / (n * apix)) ** 2 / 4)
    flat[0, 0, 0] = 1
    return flat.clamp(0.1, 10.0)


def _local_targets(a1, a2, m, apix: float, res: float, levels: int, lib, log=print) -> list:
    """[(library mixture at level d_k, weight map)]: the halves' local resolution (localres, in the solvent mask),
    clamped to res .. 2.2 res; levels d_k geometric over that range; each voxel's weight linear in d between the two
    levels around its local resolution (weights sum to 1)."""
    from .localres import localres
    try:
        lr = localres(a1, a2, m, apix, res, dev=a1.device)["map"]
        lr = torch.as_tensor(lr, device=a1.device, dtype=torch.float32)
    except Exception as e:                 # (a map local resolution cannot measure: one model)
        log(f"[denmod] local resolution not measured ({e!r}): one prior model")
        return [(lib(res), torch.ones_like(a1))]
    lr = torch.nan_to_num(lr, nan=res).clamp(res, 2.2 * res)
    ds = np.geomspace(res, 2.2 * res, levels)
    t = torch.as_tensor(np.log(ds), device=a1.device, dtype=torch.float32)
    x = torch.log(lr)
    out = []
    for k_ in range(levels):
        w = torch.zeros_like(lr)
        if k_ > 0:
            w = torch.where((x >= t[k_ - 1]) & (x <= t[k_]), (x - t[k_ - 1]) / (t[k_] - t[k_ - 1]), w)
        if k_ < levels - 1:
            w = torch.where((x >= t[k_]) & (x < t[k_ + 1]), (t[k_ + 1] - x) / (t[k_ + 1] - t[k_]), w)
        if k_ == 0:
            w = torch.where(x <= t[0], torch.ones_like(w), w)
        if k_ == levels - 1:
            w = torch.where(x >= t[-1], torch.ones_like(w), w)
        out.append((lib(float(ds[k_])), w))
    return out


def _place_target(target, z: torch.Tensor, inside: torch.Tensor, sz, k: int = 3) -> tuple:
    """A standardised target mixture put on z's protein signal: the mean and sd of the mixture fit_prior fits to z
    there (noise deconvolved by its EM, each voxel with its own noise sz; a plain var z - mean sz^2 is wrong where
    the local scale is floored: its sz overstates the noise and the difference went negative)."""
    pi0, mu0, v0 = fit_prior(z, inside.float(), sz, k)
    mean = float((pi0 * mu0).sum())
    sd = math.sqrt(max(float((pi0 * (v0 + mu0 ** 2)).sum()) - mean ** 2, 1e-30))
    pi, mu, v = (p.to(device=z.device, dtype=pi0.dtype) for p in target)
    return pi, mean + sd * mu, sd * sd * v


MIN_PROTEIN_VOXELS = 1000    # modify(): fewer voxels in a half's protein mask -> that half is left unmodified


def modify(x: torch.Tensor, noise: torch.Tensor | None, mask: torch.Tensor, k: int = 3, apix: float = 1.0,
           scale_a: float = 0.0, scale_floor: float = 0.1, center_a: float = 0.0,
           target=None, sigma: tuple | None = None) -> tuple[torch.Tensor, dict]:
    """The modified map of x (one half map, filtered): posterior means under a protein prior inside the mask and a
    solvent prior outside, blended by the soft mask. noise: a map of x's noise (to measure its spread). scale_a > 0:
    inside the protein the prior is on x / s, s = local_scale (window sd scale_a A), with each voxel's noise sp / s,
    and the posterior mean is multiplied by s again: one prior shape for a sharp core and a weaker domain.
    center_a > 0: first subtract the current half's mask-weighted local mean, fit/scale the residual, then restore
    that mean. Measure residual noise after the same linear subtraction; the solvent prior stays on x.
    target: a standardised (mean 0, sd 1) noise-free mixture (pi, mu, v) for the protein (library_prior): put on the
    half's own deconvolved signal mean and sd instead of a mixture fitted to the half's values; or a list of
    (mixture, weight map) pairs: each region's posterior mean under its own mixture, blended by the weights.
    sigma: (protein, solvent) noise sd given instead of measured from `noise` (None then; refdenmod: the half's own
    noise model; not with center_a)."""
    inside, outside = mask >= 0.5, mask <= 0.02
    if int(inside.sum()) < MIN_PROTEIN_VOXELS:     # no protein found in this half (e.g. no signal at all): nothing to
        # fit a protein prior to - the half is left as it is, so its cross-validated FSC is the input's
        return x.clone(), dict(sigma_noise_protein=float("nan"), sigma_noise_solvent=float("nan"),
                               sigma_signal_protein=float("nan"), prior=[],
                               unmodified=f"no protein region ({int(inside.sum())} voxels in the half's protein "
                                          f"mask, fewer than {MIN_PROTEIN_VOXELS}): left unmodified")
    if sigma is not None:
        if center_a > 0:
            raise ValueError("modify: sigma with center_a > 0 (the residual's noise needs the noise map)")
        sp, ss = float(sigma[0]), float(sigma[1])
    else:
        sp = float(noise[inside].std())
        ss = float(noise[outside].std()) if bool(outside.any()) else sp
    center, xp = None, x
    if center_a > 0:
        den = _gauss(mask, apix, center_a).clamp_min(1e-3)
        center = _gauss(x * mask, apix, center_a) / den
        xp = x - center
        residual_noise = noise - _gauss(noise * mask, apix, center_a) / den
        sp = float(residual_noise[inside].std())
        del den, residual_noise  # Do not retain full-grid scratch throughout the prior fit and posterior evaluation.
    if scale_a > 0:
        ls = local_scale(xp, mask, sp, apix, scale_a, scale_floor)
        z, sz = xp / ls, sp / ls
    else:
        ls, z, sz = None, xp, sp
    if isinstance(target, list):        # a prior model per region: [(mixture, weight map), ...], weights summing to 1
        prots = [(_place_target(t, z, inside, sz, k), w) for t, w in target]
        prot = prots[0][0]
        ep = torch.zeros_like(z)
        for pr_, w_ in prots:
            ep += w_ * posterior_mean(z, pr_, sz)
        del prots
    else:
        prot = fit_prior(z, inside.float(), sz, k) if target is None else _place_target(target, z, inside, sz, k)
        ep = posterior_mean(z, prot, sz)
    if ls is not None:
        ep = ep * ls
    if center is not None:
        ep = ep + center
    if bool(outside.any()):
        es = posterior_mean(x, fit_prior(x, outside.float(), ss, 1), ss)
    else:                               # no solvent voxels: the protein's posterior everywhere (its prior is on x / s,
        es = ep                         # with the noise sp / s: not a prior for x itself)
    d = mask * ep + (1 - mask) * es
    sd_y = float(torch.sqrt((prot[0] * (prot[2] + prot[1] ** 2)).sum() - (prot[0] * prot[1]).sum() ** 2))
    info = dict(sigma_noise_protein=sp, sigma_noise_solvent=ss, sigma_signal_protein=sd_y,
                prior=[[round(float(a), 4), float(b), float(c)] for a, b, c in zip(*prot)])
    if center is not None:
        info['local_center_a'] = float(center_a)
    if ls is not None:
        info["local_scale_percentiles"] = [round(float(t), 3) for t in torch.quantile(
            ls[inside][::max(1, int(inside.sum()) // 100_000)].float(),
            torch.tensor([0.05, 0.5, 0.95], device=ls.device))]
    return d, info


# --------------------------------------------------------------------------------------------- combination
def combine(X: list, g: torch.Tensor, P: torch.Tensor, q_in: torch.Tensor, sh, nsh, smooth: int = 2,
            sel: torch.Tensor | None = None, floor: torch.Tensor | None = None) -> dict:
    """Per-shell weights w = Sigma^-1 g of the best linear estimate of the signal from the spectra X (masked maps; X[0]
    the input), g (nsh, m) their covariance with the signal, P its power; q = w . g / P (the predicted squared
    correlation with the truth). Shells where q does not beat q_in (the input's) keep the input. sel: Sigma from
    these voxels only (0 / 1 on the spectra's grid; g, P, q_in then from the same ones). floor (nsh,): the modified
    maps' covariance with the signal must exceed it (density_modify: what the mask alone gives past the input FSC's
    end, -inf elsewhere)."""
    m = len(X)
    S = torch.empty(nsh, m, m, dtype=gpu.wide(P.device), device=P.device)
    for j in range(m):
        for k in range(j, m):
            pr = (X[j] * X[k].conj()).real
            v = _ssum(pr if sel is None else pr * sel, sh, nsh)
            S[:, j, k] = S[:, k, j] = smooth(v) if callable(smooth) else _smooth(v, smooth)
    S = S + torch.diag_embed(1e-7 * torch.diagonal(S, dim1=1, dim2=2))
    empty = torch.diagonal(S, dim1=1, dim2=2).min(1).values <= 0       # a shell without voxels (sel): the input
    S[empty] = torch.eye(m, dtype=S.dtype, device=S.device)
    ok = P > 1e-6 * P[1:].abs().max()
    Ps = torch.where(ok, P, torch.ones_like(P))
    w = gpu.back(torch.linalg.solve(gpu.exact(S), gpu.exact(g)[..., None])[..., 0], S)    # (MPS: on the CPU)
    q = (w * g).sum(1) / Ps
    good = ok & (q > q_in.clamp_min(0)) & (q <= 1.0)
    good &= (g[:, 1:] > 0).all(1)      # a modified map whose covariance with the signal reads negative is noise there
    if floor is not None:
        good &= (g[:, 1:] > floor[:, None]).all(1)
    # (past the input's FSC; CB1 map-model FSC 3.2-2.6 A 0.017 -> 0.060, the input 0.038; the res..res-0.6 A bands of
    # the four bench sets unchanged within 0.001)
    w0 = torch.zeros_like(w)
    w0[:, 0] = 1
    return dict(w=torch.where(good[:, None], w, w0), q=torch.where(good, q, q_in.clamp(0, 1)), good=good)


def _apply(X: list, wt: dict, sh, n: int, unbiased: bool = True, spectrum: bool = False) -> torch.Tensor:
    """w . X (spectra of the unmasked maps), divided by q (unbiased: signal scale 1) where the combination is used.
    unbiased=False: the estimate itself (signal scale q); where the input is kept, the input times its own Wiener
    weight q_in (the input at full weight there was the noisiest choice: in a region without signal, the rest of
    split_weights, it put the solvent's noise back shell by shell)."""
    if unbiased:
        q = torch.where(wt["good"], wt["q"].clamp_min(1e-3), torch.ones_like(wt["q"]))
        w = (wt["w"] / q[:, None]).float()
    else:
        w = torch.where(wt["good"][:, None], wt["w"], wt["w"] * wt["q"].clamp(0, 1)[:, None]).float()
    out = X[0] * w[:, 0][sh].reshape(X[0].shape)
    for j in range(1, len(X)):
        out = out + X[j] * w[:, j][sh].reshape(X[0].shape)
    return out if spectrum else torch.fft.irfftn(out, s=(n,) * 3)


def _parity(n: int, dev) -> torch.Tensor:
    """(kx + ky + kz) mod 2 on the rfftn grid (n, n, n // 2 + 1) (integer frequencies; a voxel and its Friedel mate
    have the same parity)."""
    k = torch.fft.fftfreq(n, device=dev).mul(n).round().long()
    kz = torch.arange(n // 2 + 1, device=dev)
    return ((k[:, None, None] + k[None, :, None] + kz[None, None, :]) % 2).float()


# --------------------------------------------------------------------------------------------- the whole
def _fsc(a, b, m, k_r=None, leak_k=None):
    from .abinitio import corrected_masked_fsc
    from .abinitio import keep_fsc_info
    f = corrected_masked_fsc(a, b, m, k_r=k_r, leak_k=leak_k)
    return keep_fsc_info(f.to(gpu.wide(f)), f)          # (its bridge decision: cross_validated's one support)


def cross_validated(a1, a2, u1, u2, m, f12, input_unmasked: bool = False, skipped=(False, False)) -> tuple:
    """The cross-validated FSC f1o f2o / f12 (each modified half u_i against the other's untouched half a_j; a skipped
    half: the input's cross-half FSC) on one support: when any of the three is the unmasked fallback of a mask too tight
    for the mask correction (FSC bridge rule 2; input_unmasked for f12, the postprocess's), all three are measured
    unmasked - masked numerators over an unmasked denominator clamped to 1. Returns (f1o, f2o, f_cv, the f12 the ratio
    used, support "masked" / "unmasked")."""
    from .abinitio import corrected_masked_fsc, fsc_info_of, fsc_maps
    # the three curves of the ratio randomised on the same shells: the input pair's k_r and second-correction shell.
    # Each pair's own shells differ - a modified half's flattened solvent moves its unmasked FSC's 0.143 crossing (the
    # second correction's start) out, onto the curve's own crossing, and the first randomised shell's known dip (the
    # mask carries the intact shells into it; abinitio "corrected_masked_fsc" notes) then cut the curve below 0.143 in
    # one shell: EMD-58671 FSC(U1, A2) 0.293 -> 0.131 at 4.12 A (masked 0.280, input 0.250), headline 4.24 A against
    # the input's 4.01 A while every other shell was above the input; EMD-65731 3.62 against 3.35 A the same way.
    info = {}
    if not all(skipped):
        corrected_masked_fsc(a1, a2, m, info=info, note=False)     # (the input pair's shells: f12 is the same curve)
    k_r, leak_k = info.get("k_r"), info.get("leak_k", -1)    # (-1: the input pair had no second correction: none)
    f1o = f12.clone() if skipped[0] else _fsc(u1, a2, m, k_r, leak_k)
    f2o = f12.clone() if skipped[1] else _fsc(u2, a1, m, k_r, leak_k)
    unm = [bool(input_unmasked)] + [(fsc_info_of(c) or {}).get("source") == "unmasked" for c in (f1o, f2o)]
    support, f12_cv = ("unmasked" if any(unm) else "masked"), f12
    if any(unm):
        def _u(x, y):
            f = fsc_maps(x, y)
            return f.to(gpu.wide(f))[:len(f12)]
        f12_cv = _u(a1, a2)
        f1o = f12_cv.clone() if skipped[0] else _u(u1, a2)
        f2o = f12_cv.clone() if skipped[1] else _u(u2, a1)
    f_cv = (f1o * f2o / f12_cv.clamp_min(1e-3)).clamp(-1, 1)
    f_cv = torch.where(f12_cv > 0.02, f_cv, f12_cv)         # where the input FSC is noise: no estimate, as the input
    return f1o, f2o, f_cv, f12_cv, support


def _weight_filter(f: torch.Tensor, b_filt: torch.Tensor, res_a: float, box_a: float) -> torch.Tensor:
    """Sharpen's filter: B-factor x sqrt(2 F / (1 + F)) (zero past F's first zero) x a cosine low-pass at res_a."""
    fc = f.clamp(0, 1).clone()
    z = torch.nonzero(fc[3:] <= 0)
    if len(z):
        fc[3 + int(z[0]):] = 0
    kk = torch.arange(len(fc), device=f.device, dtype=gpu.wide(f))
    edge = torch.clamp((kk - box_a / res_a) / 2 + 0.5, 0, 1)
    return b_filt * torch.sqrt(2 * fc / (1 + fc)) * 0.5 * (1 + torch.cos(math.pi * edge))


def extrapolated_weights(P, cD, vAi, vAj, vD, cnt, wt: dict, k_x: int, z: float = 1.0):
    """Weights past the shells the other half can verify (extrapolate, research): where the input halves' FSC f =
    P / sqrt(vAi vAj) is no longer 3 standard errors (1 / sqrt(voxels)) above 0, a shell's weights cannot be measured.
    There the modified half's correlation with the truth relative to the input half's, R = rho_D / rho_A = g / f (g =
    cD / sqrt(vD vAj), each against the other half's untouched map), is modelled from its trend over the falling,
    still verifiable shells: log R = a + b (s^2 - s_f^2), weighted least squares (weights N f^2), and its value z standard
    errors below the fit (the bound drops as the fit's uncertainty grows with the distance). The modified map's share of
    the signal phi = R^2 / (1 + R^2) (independent errors), scaled to the measured share at the last verifiable shell,
    at most 0.95; its signal scale alpha_D carried from the last verifiable shells. Shells s_v .. k_x get the unbiased
    estimate (1 - phi) A + phi D / alpha_D, s_v the first shell from s_f (the first the input FSC cannot verify) on whose
    measured weights combine did not accept. Returns (weights, info) or None where no trend can be fitted."""
    like_w, like_q = wt["w"], wt["q"]
    P, cD, vAi, vAj, vD, cnt = (gpu.exact(t) for t in (P, cD, vAi, vAj, vD, cnt))     # (CPU float64 on MPS)
    w, q, good = gpu.exact(like_w).clone(), gpu.exact(like_q).clone(), wt["good"].clone().to(P.device)
    nsh = len(P)
    dev_ = P.device
    f = P / (torch.sqrt(vAi.clamp_min(0)) * torch.sqrt(vAj.clamp_min(0))).clamp_min(1e-30)   # sqrt(p1) sqrt(p2)
    g = cD / (torch.sqrt(vD.clamp_min(0)) * torch.sqrt(vAj.clamp_min(0))).clamp_min(1e-30)
    se = 1.0 / torch.sqrt(cnt.clamp_min(1))
    low = torch.nonzero((torch.arange(nsh, device=dev_) >= 3) & (f < torch.clamp(3 * se, min=0.02)))
    if not len(low):
        return None
    k_f = int(low[0])                   # the trend is fitted below the first shell the input FSC cannot verify ...
    # ... and modelled from the first shell on from there that combine did not accept: accepted measured weights are
    # kept (replacing them moved the cross-validated crossing a shell coarser where it sat at k_f: CB1 3.35 -> 3.39 A)
    bad = torch.nonzero((torch.arange(nsh, device=dev_) >= k_f) & ~good)
    k_v = int(bad[0]) if len(bad) else nsh
    if k_v >= k_x - 1:
        return None
    s_ = torch.arange(nsh, device=dev_, dtype=P.dtype)
    fit = (s_ < k_f) & (s_ >= 3) & (f < 0.5) & (f > 0) & (g > 0)
    if int(fit.sum()) < 4:
        return None
    xs = (s_[fit] ** 2 - k_f ** 2)
    ys = torch.log(g[fit] / f[fit])
    ws = cnt[fit] * f[fit] ** 2
    X = torch.stack([torch.ones_like(xs), xs], 1)
    A_ = X.T @ (X * ws[:, None])
    beta = torch.linalg.solve(A_, X.T @ (ws * ys))
    r = ys - X @ beta
    dof = max(1, len(ys) - 2)
    s2 = float((ws * r * r).sum() / dof) / float(ws.mean())
    cov = torch.linalg.inv(A_) * s2 * float(ws.mean())
    sx = torch.arange(k_v - 1, k_x, device=dev_, dtype=P.dtype)
    Xe = torch.stack([torch.ones_like(sx), sx ** 2 - k_f ** 2], 1)
    lr = Xe @ beta
    sd = torch.sqrt(((Xe @ cov) * Xe).sum(1).clamp_min(0))
    R = torch.exp(lr - z * sd).clamp(0, 10)
    phi_m = R ** 2 / (1 + R ** 2)
    a_D = cD / P.where(P.abs() > 0, torch.ones_like(P))
    lo = max(3, k_v - 3)
    a_v = float(a_D[lo:k_v][good[lo:k_v]].mean()) if bool(good[lo:k_v].any()) else float("nan")
    b = k_v - 1
    phi_b = float(w[b, 1] / q[b].clamp_min(1e-3) * a_D[b]) if bool(good[b]) else float(phi_m[0])
    if not (math.isfinite(a_v) and a_v > 0 and math.isfinite(phi_b)):
        return None
    c = min(1.5, max(0.0, phi_b / max(float(phi_m[0]), 1e-6)))
    phi = (c * phi_m[1:]).clamp(0, 0.95)
    for j, k in enumerate(range(k_v, k_x)):
        w[k, 0], w[k, 1] = 1 - phi[j], phi[j] / a_v
        q[k], good[k] = 1.0, True
    return (dict(w=gpu.back(w, like_w), q=gpu.back(q, like_q), good=good.to(wt["good"].device)),
            dict(k_v=k_v, k_f=k_f, k_x=k_x, slope=float(beta[1]), phi_boundary=round(phi_b, 3), alpha_D=round(a_v, 4),
                 phi=[round(float(v), 3) for v in phi[::4]], R=[float(v) for v in R[1:]]))


def _extrapolated_filter(filt: torch.Tensor, infos: list, f12: torch.Tensor, b_filt: torch.Tensor) -> torch.Tensor:
    """The final filter continued into the extrapolated shells (extrapolate_filter): where the filter is 0 (past the
    cross-validated crossing) and extrapolated_weights modelled the shell, Sharpen's weight B x sqrt(2 F / (1 + F))
    with the modelled half-map FSC F = (R rho_A)^2: R the modelled gain (mean of the halves'), rho_A^2 the input FSC's
    fitted tail (fsc_tail). The cross-validated FSC (the reported resolution) is not changed."""
    z = torch.nonzero(f12[3:] <= 0.01)
    if not len(z):
        return filt
    ft = fsc_tail(f12, 3 + int(z[0]))
    if ft is None:
        return filt
    out = filt.clone()
    k_v = max(i["k_v"] for i in infos)
    k_x = min(i["k_x"] for i in infos)
    for k in range(k_v, min(k_x, len(out))):
        Rs = [i["R"][k - i["k_v"]] for i in infos if 0 <= k - i["k_v"] < len(i["R"])]
        if not Rs or float(out[k]) > 0:
            continue
        F = min(0.95, (float(np.mean(Rs)) ** 2) * max(float(ft[k]), 0.0))
        out[k] = b_filt[k] * math.sqrt(2 * F / (1 + F))
    return out


def _boxed(h1, h2, mask, apix, s, dev, log, lean) -> dict:
    """box_margin_a > 0 (research): density_modify on the cube around the solvent mask (its voxels above 0.01) plus
    box_margin_a on every side, the outputs put back into the full box (zero outside the cube). Terwilliger et al. 2020
    box the map before density modification: less empty volume (less correlation between neighbouring Fourier terms)
    and a more uniform solvent noise. The FSC curves are the cube's (box_a: the cube's)."""
    from dataclasses import replace
    m = mask.detach().cpu().numpy() if torch.is_tensor(mask) else np.asarray(mask)
    n = m.shape[0]
    idx = np.argwhere(m > 0.01)
    if not len(idx):
        return density_modify(h1, h2, mask, apix, replace(s, box_margin_a=0.0), dev=dev, log=log, lean=lean)
    lo, hi = idx.min(0), idx.max(0) + 1
    size = int(np.ceil((hi - lo).max() + 2 * s.box_margin_a / apix))
    size += size % 2
    if size >= 0.9 * n:
        return density_modify(h1, h2, mask, apix, replace(s, box_margin_a=0.0), dev=dev, log=log, lean=lean)
    c = (lo + hi) // 2
    st = np.clip(c - size // 2, 0, n - size)
    sl = tuple(slice(int(a), int(a) + size) for a in st)

    def cut(v):
        return v[sl].contiguous() if torch.is_tensor(v) else np.ascontiguousarray(np.asarray(v)[sl])
    r = density_modify(cut(h1), cut(h2), cut(mask), apix, replace(s, box_margin_a=0.0), dev=dev, log=log, lean=lean)
    for k in ("half1", "half2", "full", "map", "map_input", "mask"):
        if k in r and r[k] is not None:
            v = r[k]
            if torch.is_tensor(v):
                big = torch.zeros((n,) * 3, dtype=v.dtype, device=v.device)
            else:
                big = np.zeros((n,) * 3, dtype=np.asarray(v).dtype)
            big[sl] = v
            r[k] = big
    r["boxed"] = dict(start=[int(a) for a in st], size=size)
    log(f"[denmod] boxed to {size}^3 of {n}^3 (the solvent mask + {s.box_margin_a:g} A)")
    return r


AUTO_CANDIDATES = (("library", 0.8), ("library", 0.65), ("self", 0.8))     # prior "auto": tried in this order


def selection_score(r: dict) -> float:
    """What prior "auto" maximises: the mean over res .. res - 0.6 A (res = the input FSC 0.143) of each modified half's
    corrected masked FSC with the OTHER, untouched input half, (FSC(U1, A2) + FSC(U2, A1)) / 2 - the numerator of the
    cross-validated FSC, measured without any model; shells past the curves' end not counted."""
    box_a, res = r["box_a"], r["resolution_input_a"]
    f = 0.5 * (np.asarray(r["fsc"]["half1_vs_input2"], float) + np.asarray(r["fsc"]["half2_vs_input1"], float))
    lo, hi = int(np.ceil(box_a / res)), int(box_a / max(res - 0.6, 1e-3)) + 1
    v = f[lo:hi]
    v = v[np.isfinite(v)]
    return float(v.mean()) if len(v) else -1.0


def _auto_prior(h1, h2, mask, apix, s, dev, log, lean) -> dict:
    """prior "auto": density_modify with each of AUTO_CANDIDATES (prior, target_ratio) and the rest of s, the one with
    the highest selection_score kept (its numbers are returned; r["prior_choice"]: every candidate's score). The choice
    reads only the half maps, through the same numerators as the reported FSC_cv (the report is the best of the
    candidates; on 16 phantom runs FSC_cv - true FSC over that band -0.026 with the choice, -0.025 .. -0.029 for each
    candidate alone: no optimism measurable; bands coarser than the crossing chose worse, mean loss 0.009 vs 0.004 on
    the development entries). Measured on the development entries: the library prior is far ahead on most maps
    (aldolase map-model FSC 0.34 -> 0.50), the self-fitted one on a 2.2 A map (0.07 vs 0.15), and the score picks the
    better one there; ~3x the time of one candidate."""
    from dataclasses import replace
    t0 = time.perf_counter()
    best, scores = None, []
    cands = AUTO_CANDIDATES
    if s.auto_candidates:
        cands = tuple((c.split(":")[0], float(c.split(":")[1]) if ":" in c else s.target_ratio)
                      for c in s.auto_candidates.replace(" ", "").split(","))
    for prior, ratio in cands:
        if prior not in ("self", "library"):
            raise ValueError(f"auto_candidates: {prior!r} is not 'self' or 'library'")
        r = density_modify(h1, h2, mask, apix, replace(s, prior=prior, target_ratio=ratio), dev=dev,
                           log=lambda m="", *a: log(m) if "on the CPU" in str(m) else None, lean=lean)
        sc = selection_score(r)
        scores.append(dict(prior=prior, target_ratio=ratio, score=round(sc, 5), seconds=r.get("seconds")))
        if best is None or sc > best[0]:
            if lean and torch.is_tensor(r["half1"]):        # (the kept candidate's halves wait on the host: one set
                home = r["half1"].device                    # of modified halves on the device at a time)
                r["half1"], r["half2"] = r["half1"].cpu(), r["half2"].cpu()
                r["_home"] = home
            best = (sc, r, prior, ratio)
        else:
            del r
        if gpu.is_gpu(torch.device(dev or gpu.default())):
            gpu.empty_cache()
    sc, r, prior, ratio = best
    if "_home" in r:
        home = r.pop("_home")
        r["half1"], r["half2"] = r["half1"].to(home), r["half2"].to(home)
    r["prior_choice"] = dict(prior=prior, target_ratio=ratio, candidates=scores)
    r["seconds"] = round(time.perf_counter() - t0, 2)          # all candidates
    log(f"[denmod] prior: {prior}" + (f" at {ratio:g} x the resolution" if prior == "library" else "")
        + " (" + ", ".join(f"{c['prior']}{'@' + format(c['target_ratio'], 'g') if c['prior'] == 'library' else ''} "
                           f"{c['score']:.4f}" for c in scores) + "; each modified half against the other untouched "
        f"half, {r['resolution_input_a']:.2f} - {r['resolution_input_a'] - 0.6:.2f} A); FSC 0.143: input "
        f"{r['resolution_input_a']:.2f} A, cross-validated {r['resolution_a']:.2f} A")
    return r


BYTES_PER_VOXEL = 92        # density_modify's peak GPU memory: BYTES_PER_VOXEL n^3 + BYTES_FIXED at box n. Measured on
BYTES_FIXED = 300_000_000   # phantoms (lean or not the same): box 604, the solvent mask 1 / 10 / 30 % of the box, 17.05 /
                            # 17.05 / 18.11 GiB (83 - 88 bytes a voxel; EMPIAR-10216's 120 A particle in a 495 A box is the
                            # 1 % case); box 256 1.56 GiB (100 a voxel). Without the present memory layout 26.2 GiB at
                            # box 604 (out of memory on a 24 GB card), 12 GiB of it the solvent prior's float64 copies.
                            # Measured (prior auto, adaptive_stats; RTX 5090, test_denmod_memory's halves): box 256
                            # 1.66 GiB lean / 1.63 full (106 / 104 a voxel, the plan 1.84 GB), box 384 4.44 GiB (84);
                            # the hook's settings and one library candidate the same peak: the candidates run one after
                            # the other, the kept one's lean halves on the host meanwhile


def _plan_device(n: int, dev, log=print) -> torch.device:
    """dev when density_modify's arrays at box n fit in what this process may use there (engine.gpu_free, cached
    blocks released), else the CPU, with a log line: the same numbers, slower - never an out-of-memory error."""
    dev = torch.device(dev)
    if not gpu.is_gpu(dev):
        return dev
    from .abinitio import _free
    need, free = BYTES_PER_VOXEL * n ** 3 + BYTES_FIXED, _free(dev)
    if need <= free:
        return dev
    log(f"[denmod] box {n}: ~{need / 1e9:.1f} GB of GPU memory needed, {free / 1e9:.1f} GB free - density "
        f"modification on the CPU (slower, the same result)")
    return torch.device("cpu")


NULL_DRAWS = 1      # phase randomisations averaged in the mask-only null of the combination past the input FSC's end
                    # (2: beta-gal 008 the same numbers, simulated 9.1 A halves past the end +0.062 / -0.006 vs +0.055 /
                    # -0.001 mean / worst FSC with the truth; a lean call on box 450, RTX PRO 4000 shared: 8.4 s without
                    # the null, 9.2 s with 1 draw, 9.9 s with 2)


def density_modify(h1, h2, mask, apix: float, s: DensityModifySettings | None = None, dev=None, log=print,
                   lean: bool = False, prior_inputs=None) -> dict:
    """Density modification of half maps h1, h2 (n^3) with a soft solvent mask (0..1). Returns dict(half1, half2
    (modified, unbiased), full (their average), map (final, sharpened), map_input (the input through the same kind
    of filter), fsc (curves per shell: input, cv, dm, half1_vs_input2, half2_vs_input1), resolutions, warnings).
    lean (reference_prior, every refinement iteration): only what the hook reads - half1 / half2 as tensors on dev,
    fsc input / cv, the resolutions; no final map, no map_input, no FSC of the modified halves (dm: NaN). Modified
    halves stay on dev; shell curves and fit statistics are copied to the host. The modified halves are the same
    as without it.
    Memory: planned from the free memory before anything is put on the GPU (_plan_device, BYTES_PER_VOXEL); a box that
    does not fit runs on the CPU (r["device"] "cpu", a log line), lean halves returned on dev as usual."""
    from .sharpen import SharpenSettings, postprocess
    s = s or DensityModifySettings()
    if s.box_margin_a > 0:
        return _boxed(h1, h2, mask, apix, s, dev, log, lean)
    if s.prior == "auto":
        return _auto_prior(h1, h2, mask, apix, s, dev, log, lean)
    if int(s.cycles) > 1 and prior_inputs is None:
        from dataclasses import replace
        one = replace(s, cycles=1)
        r = density_modify(h1, h2, mask, apix, one, dev=dev, log=lambda *a: None, lean=True)
        for c in range(1, int(s.cycles)):
            last = c == int(s.cycles) - 1
            r = density_modify(h1, h2, mask, apix, one, dev=dev, log=log if last else (lambda *a: None),
                               lean=lean if last else True, prior_inputs=(r["half1"], r["half2"]))
        return r
    dev = home = torch.device(dev or gpu.default())
    t0 = time.perf_counter()
    dev = _plan_device(int(np.shape(h1)[0]), dev, log)
    if dev != home:
        r = density_modify(h1.cpu() if torch.is_tensor(h1) else h1, h2.cpu() if torch.is_tensor(h2) else h2,
                           mask.cpu() if torch.is_tensor(mask) else mask, apix, s, dev=dev, log=log, lean=lean,
                           prior_inputs=None if prior_inputs is None else tuple(
                               v.cpu() if torch.is_tensor(v) else v for v in prior_inputs))
        if lean:                                        # (the modified halves where the caller's maps are)
            r["half1"], r["half2"] = r["half1"].to(home), r["half2"].to(home)
        r.update(device="cpu", seconds=round(time.perf_counter() - t0, 2))
        return r
    a1, a2, m = (v.to(dev).float() if torch.is_tensor(v) else torch.as_tensor(np.asarray(v), dtype=torch.float32,
                                                                              device=dev) for v in (h1, h2, mask))
    m = m.clamp(0, 1)
    n = a1.shape[0]
    box_a = n * apix
    nsh = n // 2 + 1
    sh = _shell_index(n, dev)
    # the input: Sharpen's numbers (corrected masked FSC, B-factor) - the code a Sharpen job runs
    pp = postprocess(a1, a2, m, apix,
                     SharpenSettings(b_factor=s.b_factor, fit_from_a=s.fit_from_a, local_res=False), dev=dev,
                     statistics_only=True)
    b = float(pp["b_factor"])
    f12 = torch.as_tensor(np.nan_to_num(pp["fsc"]["corrected"], nan=0.0), device=dev, dtype=gpu.wide(dev))
    res_in = float(pp["resolution_a"])
    if s.protein_lowpass_a >= 0:    # each half's own protein / solvent boundary: its map thresholded (halves=: the
                                    # threshold's noise level, one number, from the half difference), in the solvent mask
        from .masking import _grid, auto_mask, noise_sigma
        lp = s.protein_lowpass_a or max(6.0, 2 * res_in)
        nb_, vox_ = _grid(n, apix, lp)
        sd_ = noise_sigma(a1, a2, nb_, vox_, lp)     # the threshold's noise level: one number for both (as before)
        ks = [5.0, 5.0]
        if s.protein_mass_kda > 0:     # the protein's volume from its mass: each half's threshold set so that its
            ks = [_volume_k_sigma(h, m, apix, lp, sd_, s.protein_mass_kda) for h in (a1, a2)]     # core holds it
        half_masks = list(auto_mask(h, apix, lowpass_a=lp, k_sigma=k_, extend_a=s.protein_extend_a,
                                     soft_a=s.protein_soft_a, halves=(a1, a2), noise_sd=sd_) * m
                          for h, k_ in zip((a1, a2), ks))
    else:
        half_masks = [m, m]
    b_filt = torch.exp(-b * (torch.arange(nsh, device=dev, dtype=gpu.wide(dev)) / box_a) ** 2 / 4)
    fw = f12.clamp(0, 1).clone()
    z = torch.nonzero(fw[3:] <= 0.01)
    if len(z):
        fw[3 + int(z[0]):] = 0
    fw = fw ** float(s.filter_power)
    if s.extend_to > 0 and len(z):      # past the input's FSC, to extend_to x the resolution: a constant weight
        k0, k1 = 3 + int(z[0]), min(nsh, int(box_a / (s.extend_to * res_in)) + 1)
        if k1 > k0:
            fw[k0:k1] = float(s.extend_weight)
    if s.reach_ratio > 0 and len(z):    # past the input's FSC, to reach_ratio x the resolution: its fitted tail
        k0, k1 = 3 + int(z[0]), min(nsh, int(box_a / (s.reach_ratio * res_in)) + 1)
        ft = fsc_tail(f12, k0)
        if ft is not None and k1 > k0:
            fw[k0:k1] = ft[k0:k1].clamp(0, 1) ** float(s.filter_power)
    def lib(d_):
        pi_, mu_, v_ = library_prior(s.target_ratio * d_, s.target_envelope_a, dev=dev)
        return (pi_, mu_ * float(s.target_gain), v_ * float(s.target_gain) ** 2)
    target = None
    if s.prior == "library":
        target = lib(res_in)
        if s.target_local and int(s.target_levels) > 1:
            target = _local_targets(a1, a2, m, apix, res_in, int(s.target_levels), lib, log)
    elif s.prior != "self":
        raise ValueError(f"prior {s.prior!r}: 'self', 'library' or 'auto'")
    F = (b_filt * fw).float()[sh].reshape(n, n, nsh)
    if s.aniso_prior:                   # the prior's input without the halves' anisotropic fall-off (mean B kept)
        F = F * anisotropy_flattener(a1, a2, m, apix, res_in)
    A = [torch.fft.rfftn(a1), torch.fft.rfftn(a2)]
    P_in = A if prior_inputs is None else [torch.fft.rfftn(torch.as_tensor(v, device=dev).float()) for v in prior_inputs]
    noise_f = (P_in[0] - P_in[1]) * F / math.sqrt(2)
    noise = torch.fft.irfftn(noise_f, s=(n,) * 3)
    bands_ = None
    if int(s.band_levels) > 1:          # nested low-passes: 2 x, ... the resolution, the last = everything
        cuts = list(np.geomspace(2.0 * res_in, 1.4 * res_in, int(s.band_levels) - 1)) if int(s.band_levels) > 2 \
            else [1.6 * res_in]
        kk = sh.reshape(n, n, nsh)
        bands_ = [(d_, kk <= box_a / d_) for d_ in cuts] + [(res_in, None)]
    D, info = [], []
    for i in (0, 1):
        if bands_ is None:
            d, inf = modify(torch.fft.irfftn(P_in[i] * F, s=(n,) * 3), noise, half_masks[i], s.components, apix,
                            s.local_scale_a, s.local_scale_floor, s.local_center_a, target=target)
            D.append(torch.fft.rfftn(d))
        else:
            spec, done_ = torch.zeros_like(P_in[i]), torch.zeros(P_in[i].shape, dtype=torch.bool, device=dev)
            for d_, keep in bands_:
                lpf = keep if keep is not None else torch.ones_like(done_)
                x_b = torch.fft.irfftn(P_in[i] * F * lpf, s=(n,) * 3)
                n_b = torch.fft.irfftn(noise_f * lpf, s=(n,) * 3)
                t_b = target if (keep is None or s.prior != "library") else lib(d_)
                d, inf = modify(x_b, n_b, half_masks[i], s.components, apix, s.local_scale_a, s.local_scale_floor,
                                s.local_center_a, target=t_b)
                sel_ = lpf & ~done_
                spec = torch.where(sel_, torch.fft.rfftn(d), spec)
                done_ |= sel_
                del x_b, n_b
            D.append(spec)
        info.append(inf)
        del d                           # (its spectrum is kept)
    del noise, noise_f, F, P_in
    # a half modify() left unmodified (no protein region) is returned as its original input: no combination, no solvent
    # weighting, its cross-half FSC the input's (combining it changed it by ~14 %)
    skipped = [bool(inf.get("unmodified")) for inf in info]

    smoother = [s.smooth_shells]
    hw = torch.ones((1, 1, nsh), device=dev, dtype=torch.float32)    # Friedel weights of the rfft grid's last axis
    hw[..., 0] = 0.5
    if n % 2 == 0:
        hw[..., n // 2] = 0.5

    def x(p, q_, sel=None):
        pr = (p * q_.conj()).real
        v = _ssum(pr if sel is None else pr * sel, sh, nsh)
        return smoother[0](v) if callable(smoother[0]) else _smooth(v, smoother[0])

    # Past the input FSC's end (its first shell <= 0.01 from shell 3 on) the modified half's covariance with the other
    # half, both in one mask, holds what the mask spreads there from the lower shells. A shell there is combined only
    # where that covariance beats the same with the other half's phases randomised from that shell on (a mask-only
    # null: the shells below and the mask as they are, corrected_masked_fsc's construction, NULL_DRAWS draws). Without it
    # relion_project particles refined to 9.1 A gave modified halves anti-correlated with the truth past the end
    # (-0.33 at 7 A, the input +0.01), while beta-gal's real gains there stay (numbers at NULL_DRAWS).
    k_end = 3 + int(z[0]) if len(z) else nsh
    noise_v = None
    if k_end < nsh:
        from .abinitio import phase_noise
        noise_v = phase_noise((n,) * 3, 7, 2 * NULL_DRAWS)     # (on the host)

    def null_of(d_, j):
        """Half j with its phases randomised from shell k_end on (draw d_): made when it is used, not kept (memory)."""
        ph = torch.fft.rfftn(noise_v[2 * d_ + j].to(dev))
        ph = ph / ph.abs().clamp_min(1e-30)
        return torch.fft.irfftn(torch.where(sh.reshape(A[j].shape) >= k_end, A[j].abs() * ph, A[j]), s=(n,) * 3)

    draws = range(NULL_DRAWS) if noise_v is not None else range(0)
    past = torch.arange(nsh, device=dev) >= k_end

    def weights(i, MA, MD, sel=None, MN=None, extrap=False):
        smoother[0] = s.smooth_shells
        if s.adaptive_stats:
            pr = (MA[0] * MA[1].conj()).real
            if sel is not None:
                pr = pr * sel
            # the z-test on the signal power counts each independent Fourier term once: the kx = 0 (and Nyquist)
            # planes of the half spectrum hold each term and its Friedel mate, so half weight there
            smoother[0] = _adaptive_smoother(_ssum(pr * hw, sh, nsh), _ssum(pr * pr * hw, sh, nsh),
                                             _ssum(torch.ones_like(pr) if sel is None else sel.expand_as(pr), sh, nsh),
                                             s.smooth_shells, max(int(s.adaptive_max), s.smooth_shells), s.adaptive_z)
            del pr
        P = x(MA[0], MA[1], sel)                             # the signal power (in the mask)
        cD = x(MD[i], MA[1 - i], sel)                        # the modified half's covariance with the signal
        q_in = P / (torch.sqrt(x(MA[i], MA[i], sel)) * torch.sqrt(x(MA[1 - i], MA[1 - i], sel))).clamp_min(1e-30)
        floor = None
        if MN:                                               # the mask-only null of cD past the end
            c0 = sum(x(MD[i], mn[1 - i], sel) for mn in MN) / len(MN)
            floor = torch.where(past, c0, torch.full_like(c0, -float("inf")))
        wt = combine([MA[i], MD[i]], torch.stack([P, cD], 1), P, q_in, sh, nsh, smoother[0], sel, floor)
        if extrap and s.extrapolate and sel is None:
            vAi, vAj, vD = x(MA[i], MA[i]), x(MA[1 - i], MA[1 - i]), x(MD[i], MD[i])
            cnt = _ssum(hw.expand(MA[i].shape), sh, nsh)        # independent terms per shell
            k_x = min(nsh, int(box_a / (s.extrapolate_ratio * res_in)) + 1)
            ext = extrapolated_weights(P, cD, vAi, vAj, vD, cnt, wt, k_x, s.extrapolate_z)
            if ext is not None:
                wt, info_ext = ext
                extrap_info.append(info_ext)
        return wt

    par = _parity(n, dev) if s.cv_split else None
    extrap_info = []

    def combined(i, MA, MD, unbiased=True, MN=None):
        """Half i's combination with the weights measured in the masked spectra MA, MD (a spectrum); MN: the null's
        masked spectra (pairs)."""
        if par is None:
            return _apply([A[i], D[i]], weights(i, MA, MD, None, MN, extrap=unbiased), sh, n, unbiased=unbiased,
                          spectrum=True)
        w_all = weights(i, MA, MD, None, MN)   # each parity's voxels combined with the weights fitted on the other's
        w_odd, w_even = weights(i, MA, MD, par, MN), weights(i, MA, MD, 1 - par, MN)
        for w_ in (w_odd, w_even):              # the few voxels of the lowest shells: fitted on all of them
            for k_ in w_:
                w_[k_][:3] = w_all[k_][:3]
        return (_apply([A[i], D[i]], w_even, sh, n, unbiased=unbiased, spectrum=True) * par
                + _apply([A[i], D[i]], w_odd, sh, n, unbiased=unbiased, spectrum=True) * (1 - par))

    # (memory: weights() reads the modified spectra MD[i] and the null mn[1 - i] of half i only, so each half's loop
    # makes those alone - at box 604 every full-size map is 0.8 GiB)
    if s.split_weights and s.protein_lowpass_a >= 0:
        # per half: the protein (its own soft protein mask) and the rest of the solvent mask, each with its own weights.
        # The rest is left as the estimate itself (w . X, signal scale q): divided by q, as the protein is, a region
        # with little signal (pure solvent: q ~ 0) had its noise multiplied by up to 1 / q
        halves = [None, None]
        for i in (0, 1):
            if skipped[i]:
                halves[i] = (a1, a2)[i].clone()
                continue
            halves[i] = torch.zeros_like(a1)
            dr = torch.fft.irfftn(D[i], s=(n,) * 3)
            nl = [null_of(d_, 1 - i) for d_ in draws]
            share = torch.where(m > 1e-6, half_masks[i] / m.clamp_min(1e-6), torch.zeros_like(m)).clamp(0, 1)
            for unb in (True, False):
                r_ = share if unb else share.neg_().add_(1)    # (1 - share, in place: the same numbers)
                mr = m * r_
                MA = [torch.fft.rfftn(a * mr) for a in (a1, a2)]
                MD = {i: torch.fft.rfftn(dr * mr)}
                MN = [{1 - i: torch.fft.rfftn(v * mr)} for v in nl]     # (weights reads mn[1 - i])
                del mr
                spec = combined(i, MA, MD, unb, MN)
                del MA, MD, MN
                halves[i] += torch.fft.irfftn(spec, s=(n,) * 3).mul_(r_)
                del spec
            del dr, nl, share, r_
            D[i] = half_masks[i] = None         # (half i's own: done)
    else:
        MA = [torch.fft.rfftn(a * m) for a in (a1, a2)]
        MD = [torch.fft.rfftn(torch.fft.irfftn(x_, s=(n,) * 3) * m) for x_ in D]
        MN = [[torch.fft.rfftn(null_of(d_, j) * m) for j in (0, 1)] for d_ in draws]
        halves = [(a1, a2)[i].clone() if skipped[i] else torch.fft.irfftn(combined(i, MA, MD, True, MN), s=(n,) * 3)
                  for i in (0, 1)]
        del MA, MD, MN
    D.clear()
    A.clear()                           # (nothing below reads the spectra or the protein masks)
    half_masks = par = None
    u1, u2 = halves
    # cross-validated FSC: each modified half against the other's untouched half
    f_dm = None if lean else _fsc(u1, u2, m)
    f1o, f2o, f_cv, f12_cv, cv_support = cross_validated(a1, a2, u1, u2, m, f12,
                                                         (pp.get("fsc_dip") or {}).get("source") == "unmasked", skipped)
    if f_dm is None:
        f_dm = torch.full_like(f1o, float("nan"))
    curves = {k: v[:nsh].cpu().numpy() for k, v in dict(input=f12, cv=f_cv, dm=f_dm, half1_vs_input2=f1o,
                                                         half2_vs_input1=f2o).items()}
    if cv_support == "unmasked":
        curves["input_cv_support"] = f12_cv[:nsh].cpu().numpy()     # (the ratio's input curve, unmasked)
    k_end = int(np.argmax(np.isnan(pp["fsc"]["corrected"]))) or nsh
    for v in curves.values():
        v[k_end:] = np.nan
    res_cv, res_inp = (resolution_from_fsc(curves[k], box_a) for k in ("cv", "input"))
    if lean:
        return dict(half1=u1, half2=u2, fsc=curves, box_a=box_a, apix=apix, b_factor=b, resolution_a=res_cv,
                    cv_support=cv_support,
                    resolution_input_a=res_inp, resolution_dm_a=float("nan"), priors=info, skipped=skipped,
                    extrapolated=extrap_info, seconds=round(time.perf_counter() - t0, 2))
    res_dm = resolution_from_fsc(curves["dm"], box_a)
    full = 0.5 * (u1 + u2)
    # the final map: Sharpen's filter with the cross-validated FSC
    if s.final_filter == "cv":
        filt = _weight_filter(torch.as_tensor(np.nan_to_num(curves["cv"], nan=0.0), device=dev), b_filt, res_cv, box_a)
    elif s.final_filter == "cv_input_cut":
        filt = _weight_filter(torch.as_tensor(np.nan_to_num(curves["cv"], nan=0.0), device=dev), b_filt, res_inp,
                              box_a)
    elif s.final_filter == "input":
        filt = _weight_filter(f12, b_filt, res_inp, box_a)
    elif s.final_filter == "match_input":       # per shell, the input map's (Sharpen-filtered) amplitude in the mask:
        # the modification changes the map's content, not its sharpening (cut at the input's resolution)
        fi = _weight_filter(f12, b_filt, res_inp, box_a)
        pi_ = _ssum((torch.fft.rfftn(0.5 * (a1 + a2) * m).abs() ** 2), sh, nsh)
        pi_ = pi_ * fi.to(pi_.dtype) ** 2
        pf_ = _ssum((torch.fft.rfftn(full * m).abs() ** 2), sh, nsh)
        filt = torch.where(fi > 0, torch.sqrt(pi_ / pf_.clamp_min(1e-30)), torch.zeros_like(fi))
        if s.final_filter_extend:          # past the input's cut, to the cross-validated one: the "cv" filter there
            fcv = _weight_filter(torch.as_tensor(np.nan_to_num(curves["cv"], nan=0.0), device=dev), b_filt, res_cv,
                                 box_a)
            filt = torch.where(fi > 0, filt, fcv.to(filt.dtype))
    else:
        raise ValueError(f"final_filter {s.final_filter!r}: 'cv', 'cv_input_cut', 'input' or 'match_input'")
    if s.extrapolate and s.extrapolate_filter and extrap_info:
        filt = _extrapolated_filter(filt, extrap_info, f12, b_filt)
    # where the delivered map's low-pass sits: the cross-validated resolution is that of the modified half maps, the
    # final map holds no Fourier terms past this (match_input / input / cv_input_cut: the input's resolution - on the
    # phantom of tests/test_denmod.py 3.20 A, zero power from the next shell on, beside a headline of 2.67 A)
    cut_a = res_cv if (s.final_filter == "cv" or (s.final_filter == "match_input" and s.final_filter_extend)) else res_inp
    sharp = torch.fft.irfftn(torch.fft.rfftn(full) * filt.float()[sh].reshape(n, n, nsh), s=(n,) * 3)
    filt_i = _weight_filter(f12, b_filt, res_inp, box_a)    # the input the same way (the figure, comparisons)
    sharp_in = torch.fft.irfftn(torch.fft.rfftn(0.5 * (a1 + a2)) * filt_i.float()[sh].reshape(n, n, nsh), s=(n,) * 3)
    warnings = [f"half {i + 1}: {inf['unmodified']}" for i, inf in enumerate(info) if inf.get("unmodified")]
    if not s.b_factor and int(pp["fit"].get("shells", 0)) < 3:    # the Guinier fit needs 3 shells: B 0 (was unsaid)
        warnings.append(f"the B-factor is 0: the Guinier fit had {int(pp['fit'].get('shells', 0))} shells between "
                        f"fit_from_a {s.fit_from_a:g} Å and the map's resolution - set b_factor, or a coarser fit_from_a")
    if res_cv > res_inp + 1e-3:
        warnings.append(f"density modification did not improve the cross-validated FSC ({res_cv:.2f} vs "
                        f"{res_inp:.2f} A)")
    i143 = min(int(round(box_a / res_cv)), nsh - 1)
    lo, hi = max(3, i143 - 5), min(nsh, i143 + 5)
    gap = float(np.nanmean(curves["dm"][lo:hi] - curves["cv"][lo:hi]))
    log(f"[denmod] FSC 0.143: input {res_inp:.2f} A, cross-validated {res_cv:.2f} A (the modified halves' own FSC "
        f"{res_dm:.2f} A: {gap:+.2f} near the crossing, what the prior made alike in both); noise sd "
        f"{info[0]['sigma_noise_protein']:.3g}, signal sd {info[0]['sigma_signal_protein']:.3g} in the protein; "
        f"{time.perf_counter() - t0:.1f} s")
    return dict(half1=u1.cpu().numpy(), half2=u2.cpu().numpy(), full=full.cpu().numpy(), map=sharp.cpu().numpy(),
                map_input=sharp_in.cpu().numpy(), mask=m.cpu().numpy(), fsc=curves, box_a=box_a, apix=apix,
                b_factor=b, resolution_a=res_cv, resolution_input_a=res_inp, resolution_dm_a=res_dm, cv_support=cv_support,
                map_lowpass_a=float(cut_a),
                fsc_gap=round(gap, 3), priors=info, warnings=warnings, skipped=skipped, extrapolated=extrap_info,
                seconds=round(time.perf_counter() - t0, 2))


# --------------------------------------------------------------------------------------------- in refinement
REFERENCE_SETTINGS = DensityModifySettings(prior="self", adaptive_stats=False, reach_ratio=0.0, final_filter="cv",
                                           protein_extend_a=1.0, cycles=1, band_levels=0, target_local=False,
                                           extrapolate=False, extrapolate_filter=False, final_filter_extend=False,
                                           protein_mass_kda=0.0, aniso_prior=False, box_margin_a=0.0,
                                           target_envelope_a=2.5)
# (the settings the in-loop hook was measured with; refdenmod.MEASURED_SETTINGS holds them field by field: the only
# DensityModifySettings reference_prior accepts)
REFERENCE_CONTEXT = ("stage", "res", "apix", "box_a", "k_al", "diameter_a", "fixed_mask", "within", "level_window",
                     "var_map", "body", "cls", "round", "noise")   # what the in-loop estimator of one half may read of the caller's context
                                                # (noise: h -> half h's own noise realisation, its particles split)


def reference_prior(s: DensityModifySettings | None = None, from_a: float = 6.0, stage: str = "half",
                    strength: float = 1.0, log=print):
    """A refine_particles ref_prior hook ("RefineX", ref_denmod of Refine3D / LocalRefine / HeteroRefine / MultiBody /
    TomoRefine3D): every application once the refinement is finer than from_a (the images' FSC 0.143), each half's map
    of `stage` ("half": the solved half maps) density-modified from that half's own data (refdenmod.refine_half: its
    own noise sample from two groups of its own particles, its own masks, prefilter and Stein-corrected combination),
    the sample's level per Fourier shell raised to the global gold-standard noise level of that half, (1 - FSC_k) x its
    own power in the particle sphere (a focus job: its focus region; refdenmod.fsc_noise_levels - one number per shell
    from the two halves' FSC, never a fit of one half's map against the other), and each half's reference = its
    modified map (moved `strength` of the way from the input), weighted per shell by the images' SNR plus the
    modification's own additive SNR gain (refdenmod: odds(q) - odds(q_in)). Only the references change: the
    reconstructions, their FSC and the reported resolution are the images' as always.
    hook.apply(maps, it, ctx) (abinitio._apply_ref_prior uses it): both halves of one application, each from its own
    map and REFERENCE_CONTEXT, one hook.history record per application (iteration, labels, per half: applied or the
    reason it was not, its own resolution, B, combined shells, the noise level's per-shell factor, seconds); nothing is
    kept between applications. hook(x, h, it, ctx): one half the same way without the global level (direct callers).
    s: None or the measured settings (refdenmod.MEASURED_SETTINGS) - anything else raises ValueError here, before any
    refinement runs."""
    import os
    from . import refdenmod as rdm
    rdm.check_settings(s)
    if os.environ.get("CELERIS_REF_DENMOD_PRIOR", "").strip():
        raise ValueError("CELERIS_REF_DENMOD_PRIOR is retired: the in-loop density modification has one measured "
                         "configuration (unset the variable)")
    if stage != "half":
        raise ValueError(f"ref_denmod stage {stage!r}: only 'half'")
    from_a, strength = float(from_a), float(strength)
    if not (math.isfinite(from_a) and from_a > 0):
        raise ValueError(f"ref_denmod_from_a {from_a!r} must be a positive resolution (A)")
    if not (math.isfinite(strength) and 0.0 <= strength <= 1.0):
        raise ValueError(f"ref_denmod_strength {strength!r} must be within 0 - 1")

    def gate(ctx) -> bool:
        return ctx.get("stage") == stage and float(ctx["res"]) <= from_a

    def own(ctx) -> dict:
        return {k: ctx[k] for k in REFERENCE_CONTEXT if k in ctx}

    def sample(h, c):
        """Half h's own noise sample at the global level: (z or None, why not, the level's factor)."""
        z, why = None, None
        if callable(c.get("noise")):
            try:
                z = c["noise"](h)
            except rdm.Bypass as e:
                why = str(e)
            except Exception as e:      # noqa: BLE001 - out of GPU memory only (gpu.device_oom: MPS raises a RuntimeError)
                if not gpu.device_oom(e):
                    raise
                gpu.empty_cache()
                why = "out of GPU memory for the half's own noise sample"
        level = None
        if torch.is_tensor(z) and c.get("_levels") is not None:
            lv_, win_ = c["_levels"]
            fs_ = getattr(z, "filled_share", None)
            z, level = rdm.scale_sample_to_level(z, lv_[h], win_)
            if fs_ is not None:
                z.filled_share = fs_
        return z, why, level

    def one(x, h, it, c, pre=None):
        seed = rdm.stream_seed(stage, int(it), int(h), c.get("body"), c.get("cls"), c.get("round"))
        if isinstance(pre, BaseException):
            raise pre
        z, why, level = sample(h, c) if pre is None else pre
        u, info = rdm.refine_half(x, float(c["apix"]), c.get("diameter_a"), fixed_mask=c.get("fixed_mask"),
                                  within=c.get("within"), var_map=c.get("var_map"), strength=strength, seed=seed,
                                  noise_sample=z, log=log)
        if level is not None:
            info["noise_level_factor"] = level
            info["noise_level_window"] = c.get("_lsrc")
        if torch.is_tensor(z) and getattr(z, "filled_share", None) is not None:
            info["noise_one_group_share"] = round(float(z.filled_share), 4)     # (refdenmod.combine_groups' fill)
        if why:
            info["noise_sample"] = f"not made ({why}): the half's noise outside the particle"
        return u, info

    def curve(fsc, add):
        """The weight of a modified half per shell: SNR = the images' f / (1 - f) + `strength` x the modification's
        additive own SNR gain, where f > 0.02 (elsewhere the images' value as it is); never below the images' own value
        (f above the 0.999 clamp of the odds stays as it is)."""
        if fsc is None or add is None:
            return fsc
        f = torch.as_tensor(fsc).float()
        a_ = torch.zeros_like(f)
        k = min(len(f), len(add))
        a_[:k] = strength * torch.as_tensor(add[:k], dtype=f.dtype, device=f.device)
        fc = f.clamp(0, 0.999)
        s_ = fc / (1 - fc) + a_
        out = torch.where((f > 0.02) & (a_ > 0), torch.maximum(s_ / (1 + s_), f), f)
        from .abinitio import keep_fsc_info
        return keep_fsc_info(out, fsc)

    def _record(h, u, info):
        add = info.pop("snr_add", None)
        if add:
            info["snr_add_max"] = round(max(add), 4)
        return u, dict(half=h + 1, applied=True, _add=add, **info)

    def attempt(x, h, it, c, pre=None) -> tuple:
        try:
            u, info = one(x, h, it, c, pre)
            return _record(h, u, info)
        except rdm.Bypass as e:
            reason = str(e)
        except Exception as e:          # noqa: BLE001 - out of GPU memory only (gpu.device_oom)
            if not gpu.device_oom(e):
                raise
            gpu.empty_cache()
            reason = "out of GPU memory"
        return None, dict(half=h + 1, applied=False, reason=reason)

    def _both_at_once(maps, it, c):
        """Both halves' estimates at once (each its own data, its own side stream; the noise samples first, one
        after the other, as they would be made): [(u, record)] per half, or None when not both fit on the GPU (then
        one after the other). The same numbers either way."""
        import os
        from concurrent.futures import ThreadPoolExecutor
        dev = maps[0].device
        if os.environ.get("CELERIS_REFDENMOD_PARALLEL", "1") == "0" or len(maps) != 2 or not gpu.is_gpu(dev):
            return None
        from .abinitio import _free
        need = 2 * (rdm.BYTES_PER_VOXEL * float(maps[0].shape[0]) ** 3 + rdm.BYTES_FIXED)
        if _free(dev) < need:
            return None
        streams = [gpu.stream(dev), gpu.stream(dev)]
        if None in streams:             # (no side streams, as on MPS: one after the other, before any sample is made)
            return None
        pre = []
        for h in (0, 1):
            try:
                pre.append(sample(h, c))
            except Exception as e:      # noqa: BLE001 - a bypass or out of GPU memory only (gpu.device_oom)
                if not (isinstance(e, rdm.Bypass) or gpu.device_oom(e)):
                    raise
                pre.append(e)
        main = gpu.current_stream(dev)

        def run(h):
            with gpu.use(dev), gpu.on_stream(streams[h]):
                if main is not None and streams[h] is not None:
                    streams[h].wait_stream(main)
                try:
                    r = ("ok", one(maps[h], h, it, c, pre[h]))
                except rdm.Bypass as e:
                    r = ("bypass", str(e))
                except Exception as e:  # noqa: BLE001 - out of GPU memory only (gpu.device_oom)
                    if not gpu.device_oom(e):
                        raise
                    r = ("oom", None)
                if streams[h] is not None:
                    streams[h].synchronize()
                return r
        from . import abinitio as ab_
        ab_._PARALLEL[0] += 1           # (no cached block released while the other half's kernels may use it)
        try:
            with ThreadPoolExecutor(2) as ex:
                got = list(ex.map(run, (0, 1)))
        finally:
            ab_._PARALLEL[0] -= 1
        res = []
        for h, (k, v) in enumerate(got):
            if k == "ok":
                res.append(_record(h, *v))
            elif k == "bypass":
                res.append((None, dict(half=h + 1, applied=False, reason=v)))
            else:                       # out of memory beside the other half: this half again alone, as before
                gpu.empty_cache()       # (its noise sample made again when the one made before was an out-of-memory)
                res.append(attempt(maps[h], h, it, c, None if isinstance(pre[h], BaseException) else pre[h]))
        hook.parallel_runs += 1
        return res

    def apply(maps, it, ctx):
        """(abinitio._apply_ref_prior) -> (maps, weights, changed): each half from its own map and own(ctx), the noise
        level from the two halves' global per-shell FSC; weights the curve above for a modified half, None for one left
        as it is."""
        if not gate(ctx):
            return list(maps), [None, None], False
        t0 = time.perf_counter()
        c = own(ctx)
        if c.get("diameter_a"):
            # the window of the per-shell level: the caller's level window (LocalRefine: its focus mask, in both mask
            # modes), else a dynamic focus (`within`), else the particle sphere
            w_ = c.get("level_window") if torch.is_tensor(c.get("level_window")) else c.get("within")
            focus = torch.is_tensor(w_) and tuple(w_.shape) == tuple(maps[0].shape)
            try:
                lv_ = rdm.fsc_noise_levels(maps, float(c["diameter_a"]) / float(c["apix"]), window=w_ if focus else None)
            except Exception as e:      # noqa: BLE001 - out of GPU memory only (gpu.device_oom): both halves left as
                if not gpu.device_oom(e):   # they are, as a half's own step that runs out
                    raise
                gpu.empty_cache()
                halves = [dict(half=h + 1, applied=False, reason="out of GPU memory for the noise level") for h in (0, 1)]
                hook.history.append(dict(it=int(it), stage=stage, res_a=round(float(ctx["res"]), 3),
                                         estimator="within-half (fscadd)", halves=halves,
                                         seconds=round(time.perf_counter() - t0, 2)))
                log("[3d] density-modified references: out of GPU memory for the noise level - both halves as they are")
                return list(maps), [None, None], False
            c = dict(c, _levels=lv_, _lsrc="focus" if focus else "sphere")
        done = _both_at_once(maps, it, c)
        out, wts, halves = [], [], []
        for h, x in enumerate(maps):
            u, r = done[h] if done else attempt(x, h, it, c)
            out.append(x if u is None else u)
            f_ = ctx["fsc_halves"][h] if ctx.get("fsc_halves") is not None else ctx.get("fsc")  # (two bands: its own cut)
            wts.append(None if u is None else curve(f_, r.pop("_add", None)))
            halves.append(r)
        rec = dict(it=int(it), stage=stage, res_a=round(float(ctx["res"]), 3), estimator="within-half (fscadd)",
                   halves=halves, seconds=round(time.perf_counter() - t0, 2))
        rec.update({k: ctx[k] for k in ("body", "cls", "round") if ctx.get(k) is not None})
        hook.history.append(rec)
        lab = "".join(f" {k} {ctx[k]}" for k in ("body", "cls") if ctx.get(k) is not None)
        log(f"[3d] density-modified references ({stage}{lab}, each half from its own map): " + "; ".join(
            (f"half {r['half']} own resolution {r['own_resolution_a']:.2f} A, {sum(r['shells_combined'].values())} "
             f"shells combined" if r["applied"] else f"half {r['half']} as it is ({r['reason']})") for r in halves)
            + f" ({rec['seconds']:.1f} s)")
        return out, wts, any(o is not x for o, x in zip(out, maps))

    def hook(x, h, it, ctx):
        if not gate(ctx):
            return None
        u, r = attempt(x, h, it, own(ctx))
        w_ = None if u is None else curve(ctx.get("fsc"), r.get("_add"))
        r.pop("_add", None)
        hook.history.append(dict(it=int(it), stage=stage, res_a=round(float(ctx["res"]), 3),
                                 estimator="within-half (fscadd)", halves=[r]))
        return None if u is None else (u, w_)

    hook.apply = apply
    hook.single_half = True
    hook.from_a = from_a        # (refine_particles: the iterations whose back-projection also inserts the noise groups)
    hook.history = []
    hook.parallel_runs = 0      # (both halves at once on side streams: how many times)
    return hook


# --------------------------------------------------------------------------------------------- the job
NOT_INPUTS = ("DensityModify",)     # its modified halves share what the prior made: not independent half maps


def density_modify_job(project: Project, maps, s: DensityModifySettings, label: str = "") -> Job:
    """Density modification of the half maps of any job that holds two (a refinement, a Sharpen job's refinement, an
    ImportMap with half maps, ...; class s.cls of a job with classes)."""
    from .jobspec import refuse
    if int(s.components) < 1:                        # (a division by zero in the prior's fit, during the run)
        refuse(f"components {s.components}: at least 1 Gaussian in the protein density prior")
    from .jobinputs import need
    j = need(project, maps, ("map", "halves"), who="DensityModify")
    if j.type in NOT_INPUTS:
        raise ValueError(f"{j.name}: density-modified half maps are not independent; modify the half maps it came "
                         f"from")
    from .jobinputs_core import modified_halves_refusal
    why = modified_halves_refusal(project, j)       # (the same halves handed on by a VolumeTools / Sharpen job)
    if why:
        raise ValueError(f"DensityModify: {why}")
    return project.new_job("DensityModify", dict(params_of(s), maps=j.id), [j],
                           label or (f"on{j.id:03d}" + (f"c{s.cls}" if s.cls else "")))


def _mask_for(project: Project, src: Job, s: DensityModifySettings, h1, h2, apix, log=print, cls=None):
    """cls: the class whose half maps these are (job_maps' resolved class: cls 0 is the largest class, whose
    classNN_mask.mrc goes with them)."""
    mode = str(s.mask or "auto").strip()
    k = int(s.cls if cls is None else cls)
    if mode.lower() == "auto":
        pre = f"class{k:02d}_" if (has_classes(src) and k) else ""
        from .helparams import rise_given          # (a HeteroRefine's helical classes: a rise per class)
        if rise_given(src.params) and src.find(pre + "mask.mrc"):
            mode = "input"                       # a helical refinement: its own mask, as Sharpen's (an automatic
            log("[denmod] helical refinement: its own mask, not an automatic one")    # one over the whole box
            # length reads the screw copies' interpolation errors as signal: MAVS EMPIAR-10031 2.1 A, the
            # refinement's corrected FSC 3.32 A)
    if mode.lower() == "auto":
        from .masks import auto_mask
        m, info = auto_mask(h1, h2, apix)
        log(f"[denmod] automatic mask: {info['volume_fraction'] * 100:.1f}% of the box")
        return m, "auto", info
    if mode.lower() == "input":
        pre = f"class{k:02d}_" if (has_classes(src) and k) else ""
        p = src.find(pre + "mask.mrc")
        if not p:
            raise ValueError(f"{src.name} has no mask.mrc: use mask auto or a MaskCreate job")
        m, ap = read_mrc(p)
        if m.shape != h1.shape or abs(ap - apix) > 1e-3 * apix:
            from .jobs import load_mask
            m = load_mask(project, p, h1.shape[0], apix)
        return np.clip(m, 0, 1), project.rel(p), {}
    from .frames import frame_of
    from .jobs import load_mask
    return load_mask(project, mode, h1.shape[0], apix, frame=frame_of(project, src), like=src), mode, {}


@logged
def run_density_modify(project: Project, job, log=print) -> dict:
    from .diagnostics import write_fsc
    from .jobinputs import map_paths
    from .voltools import job_maps
    job = project.job(job)
    s = settings_of(job, DensityModifySettings)
    src = project.job(job.params["maps"])
    jm = job_maps(project, src.id, s.cls)
    if jm["half1"] is None:
        raise ValueError(f"{src.name}: no half maps")
    h1, h2, apix = jm["half1"], jm["half2"], jm["apix"]
    mask, mask_src, mask_info = _mask_for(project, src, s, h1, h2, apix, log, cls=jm["cls"])
    r = density_modify(h1, h2, mask, apix, s, log=log)
    write_mrc(job.out("half1_unfil.mrc"), r["half1"], apix, origin_a=jm["origin"])
    write_mrc(job.out("half2_unfil.mrc"), r["half2"], apix, origin_a=jm["origin"])
    write_mrc(job.out("map.mrc"), r["map"], apix, origin_a=jm["origin"])
    write_mrc(job.out("map_unsharpened.mrc"), r["full"], apix, origin_a=jm["origin"])
    write_mrc(job.out("map_masked.mrc"), r["map"] * r["mask"], apix, origin_a=jm["origin"])
    write_mrc(job.out("mask.mrc"), r["mask"], apix, origin_a=jm["origin"])
    tag = f"{job.name} (from {jm['name']}{f' class {s.cls}' if s.cls else ''})"
    write_fsc(job.out("fsc.json")[:-5], dict(cross_validated=r["fsc"]["cv"], modified_halves=r["fsc"]["dm"],
                                             input=r["fsc"]["input"], half1_vs_input2=r["fsc"]["half1_vs_input2"],
                                             half2_vs_input1=r["fsc"]["half2_vs_input1"]),
              r["box_a"], resolution_a=round(r["resolution_a"], 3), main="cross_validated", title=tag)
    figure(job.out("denmod.png"), r, tag)
    dfsc = {}
    try:                            # directional FSC, cross-validated cone by cone as the global one (fscset.py)
        from .fscset import directional_cross_validated

        def arr(x):
            return np.asarray(x.detach().float().cpu() if torch.is_tensor(x) else x, np.float32)
        dfsc = directional_cross_validated(job.out, arr(r["half1"]), arr(r["half2"]), arr(h1), arr(h2),
                                           arr(r["mask"]), apix, tag, log=log)
        r["warnings"] = list(r["warnings"]) + dfsc.pop("warnings", [])
    except Exception as e:          # a diagnostic: never fails the job
        log(f"[3dfsc] skipped ({e!r})")
    for w in r["warnings"]:
        log(f"[denmod] warning: {w}")

    def lst(c):
        return [None if not np.isfinite(x) else round(float(x), 4) for x in c]
    # (project given: a Sharpen job's half maps are those of the job it sharpened - without it they were None here and
    # the job failed after all its work, "no path specified"; job_maps above had found them)
    source_paths = map_paths(src, s.cls, project)
    provenance = dict(source_job=src.id,
                      source_half_maps=[project.rel(source_paths[k]) if source_paths.get(k) else None
                                        for k in ("half1", "half2")],
                      modified_halves_independent=False,
                      priors=r["priors"],
                      products={"map.mrc": "density-modified average, sharpened and FSC weighted",
                                "map_unsharpened.mrc": "density-modified average before final sharpening and FSC weighting",
                                "half1_unfil.mrc": "density-modified half 1; not an independent raw reconstruction",
                                "half2_unfil.mrc": "density-modified half 2; not an independent raw reconstruction"})
    summ = dict(resolution_a=round(r["resolution_a"], 2), resolution_input_a=round(r["resolution_input_a"], 2),
                resolution_modified_halves_a=round(r["resolution_dm_a"], 2), b_factor=round(r["b_factor"], 1),
                map_lowpass_a=round(r["map_lowpass_a"], 2) if r.get("map_lowpass_a") else None,
                fsc="cross-validated: FSC(mod. half 1, input half 2) x FSC(mod. half 2, input half 1) / "
                    "FSC(input halves), corrected masked",
                fsc_gap_modified_vs_cv=r["fsc_gap"], mask=mask_src, mask_auto=mask_info or None,
                mask_fraction=round(float(r["mask"].mean()), 4), apix=round(apix, 4), box=int(h1.shape[0]),
                fsc_cross_validated=lst(r["fsc"]["cv"]), fsc_input=lst(r["fsc"]["input"]),
                map=project.rel(job.out("map.mrc")), map_unsharpened=project.rel(job.out("map_unsharpened.mrc")),
                density_modification=provenance, warnings=r["warnings"], seconds=r["seconds"],
                prior_choice=r.get("prior_choice"), **dfsc)
    log(f"[denmod] {jm['name']}: {summ['resolution_input_a']} -> {summ['resolution_a']} A (cross-validated FSC 0.143; "
        f"modified halves' own FSC {summ['resolution_modified_halves_a']} A), {r['seconds']} s")
    if summ["map_lowpass_a"] and summ["map_lowpass_a"] > summ["resolution_a"] + 0.005:
        log(f"[denmod] map.mrc is low-passed at {summ['map_lowpass_a']} A (final_filter {s.final_filter}): the "
            f"cross-validated {summ['resolution_a']} A is the modified half maps' resolution")
    from .validation import DENMOD_STEP, inherited     # the record of the job these half maps came from (if any)
    inherited(summ, project, src, DENMOD_STEP, cls=s.cls, job=job, log=log,
              why=f"Density modification does not assess half-set independence: its cross-validated FSC rests on "
                  f"{src.name}'s half maps, whose own record (if any) is on that job's page.")
    project.set_status(job, "finished", summ)
    return summ


@themed
def figure(path: str, r: dict, title_: str):
    """FSC before / after (input halves, cross-validated, the modified halves' own), and central sections of the input
    map and the modified map (both sharpened the same way, each with its own FSC weighting)."""
    from .plots3d import _fsc_axes
    fig = plt.figure(figsize=(13, 8.4))
    gs = fig.add_gridspec(2, 3, left=0.06, right=0.98, top=top(fig, 0.8), bottom=0.04 + 0.025 * len(r["warnings"]),
                          hspace=0.3, wspace=0.24)
    ax = fig.add_subplot(gs[0, :2])
    f = r["fsc"]
    # web/charts.json "fsc_density_modified" (the page's FSC card draws the same names and styles)
    from .plotstyle import DASHES, chart
    rows = chart("fsc_density_modified")["curves"]
    data = dict(cross_validated=f["cv"], input=f["input"], modified_halves=f["dm"])
    curves = [(r["label"], data[r["key"]]) for r in rows]
    styles = [(r["colour"], DASHES[r["dash"]], True, r["width"]) for r in rows]
    _fsc_axes(ax, curves, r["box_a"], 1 / (2 * r["apix"]), styles)
    ax.set_title("Half-map FSC (corrected masked)")
    ax = fig.add_subplot(gs[0, 2])
    k = np.arange(len(f["input"])) / r["box_a"]
    gain = np.asarray(f["cv"], float) - np.asarray(f["input"], float)
    ax.axhline(0, color=T.axis, lw=1)
    ax.plot(k, gain, color=T.series[0], lw=1.6)   # (the cross-validated curve's colour, charts.json)
    ax.set_xlim(0, 1 / max(0.8 * r["resolution_input_a"], 2 * r["apix"]))
    ax.set_xlabel("spatial frequency (1/Å)")
    ax.set_ylabel("FSC gain (cross-validated - input)")
    ax.set_title("Gain per shell")
    ax.yaxis.grid(True, color=T.grid, lw=0.8)
    c = r["map"].shape[0] // 2
    for i, (v, name) in enumerate([(r["map_input"], "input"), (r["map"], "density-modified")]):
        lo, hi = np.percentile(v[c], [1, 99.8])
        ax = fig.add_subplot(gs[1, i])
        ax.imshow(v[c], cmap=GRAY, vmin=lo, vmax=hi, origin="lower")
        ax.contour(r["mask"][c], levels=[0.5], colors=T.series[2], linewidths=0.8)
        ax.set_title(f"{name} · central z section · mask outline", fontsize=9, fontweight="normal")
        image_axes(ax)
    ax = fig.add_subplot(gs[1, 2])
    d = r["map"][c] - r["map_input"][c] * (r["map"][c].std() / max(r["map_input"][c].std(), 1e-30))
    lim = np.percentile(np.abs(d), 99.5)
    ax.imshow(d, cmap=T.diverging_cmap, vmin=-lim, vmax=lim, origin="lower")
    ax.set_title("difference (modified - input)", fontsize=9, fontweight="normal")
    image_axes(ax)
    cut = r.get("map_lowpass_a")
    cut_note = (f" · map.mrc low-passed at {cut:.2f} Å (the input's resolution; map_unsharpened.mrc keeps the "
                f"modified halves' band)" if cut and cut > r["resolution_a"] + 0.005 else "")
    title(fig, f"Density modification · input {r['resolution_input_a']:.2f} Å → modified halves {r['resolution_a']:.2f} Å "
               f"(cross-validated)",
          f"{title_} · cross-validated FSC 0.143 {r['resolution_a']:.2f} Å (each modified half against the other "
          f"input half) · the modified halves' own FSC {r['resolution_dm_a']:.2f} Å · B {r['b_factor']:.0f} Å² · "
          f"{r['seconds']:.1f} s{cut_note}")
    warnings_text(fig, r["warnings"])
    fig.savefig(path)
    plt.close(fig)


def key(s: dict) -> str:
    if not s.get("resolution_a"):
        return ""
    cut = s.get("map_lowpass_a")      # map.mrc is cut there (the input's resolution with the default final filter):
    #                                   the cross-validated number is the modified halves', not the delivered map's
    tail = f" · map.mrc {cut} Å" if isinstance(cut, (int, float)) and cut > s["resolution_a"] + 0.005 else ""
    return f"{s.get('resolution_input_a')} → {s['resolution_a']} Å{tail}" + warn_mark(s)


def spec():
    """The DensityModify entry of jobs.registry()."""
    from .jobspec import Input, JobSpec
    return JobSpec("DensityModify", "density modification of the half maps: solvent flattening and a density "
                   "histogram prior on each half alone, combined with the half by maximum likelihood, "
                   "cross-validated against the other half", DensityModifySettings,
                   (Input("maps", (), kind="map", require=("halves",), exclude=NOT_INPUTS,
                          doc="the job whose half maps are modified (a refinement, a Sharpen job, an imported map "
                              "with half maps, ...)"),),
                   density_modify_job, run_density_modify, key=key, figures=("denmod.png",))
