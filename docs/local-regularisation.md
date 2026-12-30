# Local regularisation of refinement references

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Refine3D, LocalRefine and Reconstruct setting `local_reg` (module `celeris/localreg.py`; its docstring has the
equations).

## Method

Each half map's reference is split into band-pass components (raised-cosine bands a quarter octave apart in |k|; the
band below 25 Å keeps the global FSC weight). For band j and voxel x:

- the local power P_j(x) is the band's squared amplitude averaged over a Gaussian window whose width is
  `local_reg_window` wavelengths of that band, so every band's estimate rests on the same number of independent
  samples K (about 100 at window 1, computed exactly from the band's autocorrelation);
- the noise level N_j is the band's error power inside the mask, from the masked half map and the global corrected FSC:
  the masked map's band power times 1 - FSC(k) (`local_reg_noise` fsc);
- the local half-map SNR is s_j(x) = max(P_j / N_j - 1 - κ sqrt(2 / K), 0) (positive-part James-Stein shrinkage with
  `local_reg_kappa` κ standard errors of the noise fluctuation removed);
- the gain is the Wiener weight of the two halves' average at that SNR, q = 2 s / (1 + 2 s), raised to
  `local_reg_power` (1 by default; 0.5 is the form of the uniform reference weight sqrt(2 FSC / (1 + FSC)));
- the reference is the low band plus the sum of g_j(x) h_j(x) over the bands, masked and low-passed at the alignment
  limit as with the uniform weight.

With density-modified references (`ref_denmod`) the gains are measured on the raw half map and the SNR is multiplied by
the modification's per-shell SNR gain (the modified reference's weight over the images' FSC - the images' SNR plus the
modification's own gain, each half from its own data - at most `local_reg_rho_max`) before the gains are applied to the
modified map.

Each half is regularised from its own map. The other half enters only through one global per-shell curve, the FSC (the
noise level and the low band's weight), as in the uniform weighting. No filtered map is compared with an independent
reconstruction or with folds of the data, and the regulariser itself has no set of candidate filters. In LocalRefine,
the gain exponent is by default chosen among 1, 4, 6 and 9 for each half and iteration: each candidate exponent gives a
candidate reference of that half, and the exponent under which a held-out tenth of the same half's particles is most
likely is kept (`local_reg_choose`, docs/wiki/localrefine.md). The candidates are scored within one half by its own
particles and are never compared with the other half's map; Refine3D and the other jobs use a fixed exponent. The method follows published
statistics: Stein (1981), Efron & Morris (1973), Lee (1980), Burt & Adelson (1983).

### Why the noise level comes from the FSC and not from the solvent

The reconstruction noise of a half map can be measured in its solvent, outside the mask. At fixed poses on HCN1
(EMPIAR-10081, 39,352 particles) the power of the half-map difference was 1.5-2.9 times higher inside the particle than
in the solvent in every band from 8 to 4.4 Å: pose errors and particle-to-particle variability add error where the
density is. With the solvent noise level the micelle kept mid-resolution noise in the references; with the in-mask level
from the FSC the scores rose on all three data sets (tables below).

## Held-out test

Under the protocol of [localreg-heldout.md](../records/benchmarks/localreg-heldout.md), written before the runs, five
public sets not used to develop local regularisation or to select its settings (TRPV1 EMPIAR-10059, GLP-1R EMPIAR-10673,
tri-snRNP EMPIAR-10073, *P. falciparum* 80S EMPIAR-10028, apoferritin EMPIAR-10146) were each refined three times with
`local_reg` off and three times at the defaults, from the same three perturbed starts. All five sets improved by more
than the threshold (twice the standard error of the gain and at least 0.004) and none was reduced; the median gain in
mean map-model FSC was +0.034 (data
[localreg-heldout-rc-044.json](../records/data/localreg-heldout-rc-044.json)). These five sets had been processed by
Celeris before, and four of them were among the sets on which the soft final insertion was chosen.

## Development measurements

These measurements and their commits are also the record
[localreg-development.md](../records/benchmarks/localreg-development.md).

Data sets, models and bands: HCN1 (EMPIAR-10081, C4, 5U6O,
4.5-3.6 Å), CB1 (EMPIAR-10288, 90,957 particles, C1, 6N4B, 4.5-3.6 Å), β-galactosidase (EMPIAR-10204, 4.5k particles,
D2, 6CVM, 4.0-3.0 Å). Score: the map-model FSC band mean of the half-map average (the model docked into each map), all
maps of a data set scored in one common mask. Refine3D from the same starting map, RTX PRO 4000 Blackwell. β-gal runs
repeat bit for bit; repeats of the same settings differed by up to 0.0001 on HCN1 and 0.002 on CB1.

### Fixed poses

Reconstruction at the poses of the Membrane-or-flexible refinement, each half regularised alone; scores averaged over
the two halves. rs_model: real-space correlation with the model map, both band-passed, in the solvent mask (micelle
included); solvent: FSC with the model map in the solvent mask. The mid band 8-4.5 Å is shown as well.

| Data set, band | uniform weight | local_reg, solvent noise | local_reg, FSC noise |
| :-- | --: | --: | --: |
| HCN1 4.5-3.6 Å, rs_model | 0.359 | 0.453 | 0.550 |
| HCN1 4.5-3.6 Å, solvent | 0.260 | 0.365 | 0.444 |
| HCN1 8-4.5 Å, rs_model | 0.598 | 0.630 | 0.687 (window 1, κ 3) |
| CB1 4.5-3.6 Å, rs_model | 0.464 | 0.549 | 0.575 |
| CB1 8-4.5 Å, rs_model | 0.668 | - | 0.709 (window 1, κ 3) |
| β-gal 4.0-3.0 Å, rs_model | 0.441 | 0.439 | 0.504 |

(local_reg columns: power 1, κ 2, window 1.5 unless stated.)

### Refine3D

High resolution settings (subpixel, marginalize 4, ref_denmod, particle_scale) plus `local_reg`, against the
presets without it. Map-model band mean (FSC 0.143 interpolated, Å; Refine3D seconds). The `local_reg` columns list window,
κ and ρ_max; power 1 unless stated.

| Arm | HCN1 | CB1 | β-gal |
| :-- | --: | --: | --: |
| cryoSPARC NU refinement (same particles and start) | 0.680 (3.72) | 0.486 (3.83) | 0.652-0.664 (3.01) |
| Standard (no reference improvements) | 0.517 (4.34) | 0.457 (4.09) | 0.643 (3.13) |
| High resolution | 0.571 (4.06) | 0.526 (3.95) | 0.670 (2.99) |
| `local_reg`, solvent noise, 1.5 / 2 / 20 | 0.587 (3.97) | 0.550 (3.88) | - |
| ... solvent noise, ρ_max 1 | 0.593 (3.97) | 0.550 (3.89) | - |
| ... solvent noise, power 0.5 | 0.584 (4.02) | 0.549 (3.85) | - |
| ... solvent noise, window 1 | 0.589 (3.98) | 0.553 (3.86) | - |
| ... solvent noise, no `ref_denmod` | 0.541 (4.24) | 0.491 (3.98) | - |
| `local_reg`, FSC noise, 1.5 / 2 / 20 | 0.609 (3.79), 0.609 repeat | 0.560 (3.85), 0.562 repeat | 0.670 (2.99) |
| ... ρ_max 1 | 0.612 (3.83) | 0.554 (3.87) | 0.669 (3.00) |
| ... ρ_max 3 | 0.609 (3.79) | 0.560 (3.86) | - |
| ... power 0.5 | 0.602 (3.78) | 0.561 (3.84) | - |
| ... gains from the modified map (`local_reg_stats` modified) | 0.605 (3.76) | 0.560 (3.82) | 0.670 (2.98) |
| ... no `ref_denmod` | 0.588 (3.84) | 0.525 (3.88) | - |
| **`local_reg`, FSC noise, 1 / 3 / 20 (the defaults)** | **0.621 (3.78), 107 s** | **0.556 (3.87), 148 s** | **0.669 (2.99), 62 s*** |
| ... 1 / 3 / ρ_max 1 | 0.620 (3.83) | 0.550 (3.89) | 0.669 (3.00) |
| Standard + `local_reg` (defaults) | 0.599 (3.84), 85 s | 0.537 (3.84), 121 s | 0.649 (3.10), 26 s |

\* β-gal time measured while another refinement ran on the same GPU; alone it takes about 30 s. The regularisation
itself takes 0.2-0.3 s per half and iteration at box 240-256. Scores of one data set differ by up to 0.001 between scoring rounds (the common mask is made
from the maps scored together).


### Alignment: micelle weighting, alignment band, noise per micrograph (HCN1 first)

A per-cone weighting of the references (each Fourier voxel below 8 Å times its cone's FSC over the global one, from
the halves' directional FSC) was neutral and is not offered: synthetic preferred-orientation sets ([preferred-orientation.md](preferred-orientation.md))
(sharper blobs so the refinement reaches 6 Å; 80 % in one view / a 30° missing cone), FSC to the truth 8-6 Å
0.7285 / 0.7286, 0.7978 / 0.7980, a second set 0.6024 / 0.6033, cc to the truth equal to 1e-4; β-gal 3,965 particles
(polished, `local_reg`, pad 2, 6CVM, 3.5-2.8 Å) from a refinement's poses 0.5310 / 0.5315 (3.057 / 3.055 Å, cFAR 0.712 /
0.701), from its map alone 0.5339 / 0.5332 (3.017 / 3.016 Å, cFAR 0.709 / 0.717).

Base: `local_reg` with ρ_max 1 (HCN1 0.612). From cryoSPARC NU refinement's poses the Membrane-or-flexible
settings with `local_reg` keep 0.653 (the reconstruction at those poses 0.653): the remaining gap to cryoSPARC is in finding the poses.

| Arm (HCN1) | map-model | Å | s |
| :-- | --: | --: | --: |
| alignment band 1.3x | 0.621 | 3.74 | 292 |
| alignment band 1.5x | 0.628 | 3.82 | 161 |
| graded alignment mask, floor 0.3 | 0.646 | 3.79 | 115 |
| graded alignment mask, floor 0.6 | 0.641 | 3.79 | 106 |
| hard gain (kept where 2s/(1+2s) >= 0.5) | 0.608 | 3.76 | 230 |
| noise spectra per micrograph | 0.618 | 3.80 | 118 |

Combined, on the defaults (window 1, κ 3, ρ_max 20); HCN1 / CB1 / β-gal:

| Arm | HCN1 | CB1 | β-gal |
| :-- | --: | --: | --: |
| `local_reg` | 0.620 | 0.557 | 0.670 |
| + floor 0.3 | 0.653 | 0.547 | 0.670 |
| + floor 0.3, band 1.5x | 0.657 | 0.555 | 0.671 |
| + floor 0.3, band 1.5x, noise per micrograph | 0.659 | 0.561 | 0.671 |
| band 2x, noise per micrograph | 0.643 | 0.588 | 0.670 |
| band 2x, noise per micrograph, floor 0.3 | 0.669 | 0.568 | 0.671 |
| band 2x, noise per micrograph, floor 0.6 (the preset) | 0.658 | 0.588 | - |
| band 2.5x, noise per micrograph, floor 0.3 | 0.668 | - | - |
| cryoSPARC NU refinement | 0.680 | 0.486 | 0.651-0.664 |

Times of the preset (one RTX PRO 4000): HCN1 183 s (`local_reg`
alone 108 s), CB1 324 s (149 s), β-gal 38 s (31 s). The alignment band is most of the cost.

## Recommendation

The **Membrane or flexible** preset is High resolution plus
`local_reg`, `local_reg_mask_floor` 0.6, `align_res_factor` 2 and `noise_groups` micrograph: on the two membrane
proteins it scores above `local_reg` alone by 0.038 (HCN1) and 0.031 (CB1) in the map-model band mean at 1.7-2.2x its
time; on β-galactosidase it equals High resolution. Floor 0.3 is better on HCN1 (0.669) and worse on CB1 (0.568); 0.6 is the
compromise. High resolution and Standard keep the global weighting.

## Default in Refine3D, and the membrane check

`local_reg` is on by default in Refine3D and in LocalRefine (whose gain exponent is chosen by held-out particles,
`local_reg_choose`; HeteroRefine keeps it off), and Refine3D's `membrane` auto
turns on `local_reg_mask_floor` 0.6 half by half when a half measures a micelle, nanodisc or flexible part at the
first iteration finer than 6 Å with a solvent mask. Each half's signal fraction is the mean local gain of the bands
between twice the resolution and the resolution in that half (`localreg.half_evidence`); a half whose fraction is
below 0.25 in at least 20 % of the mask uses the floor for its own graded reference and `align_res_factor` 2 for its
own particles (its alignment and reconstruction band). The other half's map does not enter the decision. The table
below was measured with an earlier rule that averaged the two halves' fractions and set the floor and the band for
both halves together.

Five test projects (fixed start, docked model,
map-model band mean, pad 2, one RTX PRO 4000 Blackwell; seconds of the refinement):

| Arm | HCN1 4.5-3.6 Å | CB1 4.5-3.6 Å | beta-gal 3.5-2.8 Å | T20S 3.5-3.0 Å | INX-6 4.0-3.3 Å |
| :-- | --: | --: | --: | --: | --: |
| Standard (no `local_reg`) | 0.525 / 71 | 0.481 / 98 | 0.521 / 21 | 0.614 / 50 | 0.470 / 141 |
| + `local_reg` | 0.641 / 74 | 0.579 / 102 | 0.529 / 24 | 0.624 / 55 | 0.474 / 143 |
| + `local_reg`, floor 0.6 | 0.668 / 75 | 0.578 / 101 | - | - | - |
| + `local_reg`, band 2x | 0.661 / 133 | 0.598 / 231 | - | - | - |
| + `local_reg`, floor 0.6, band 2x (`membrane` on) | 0.682 / 134 | 0.597 / 229 | 0.529 / 30 | 0.627 / 68 | 0.473 / 194 |
| defaults (`local_reg`, `membrane` auto) | 0.669 / 103 | 0.590 / 190 | 0.529 / 26 | 0.624 / 57 | 0.475 / 194 |

The check's share at the decision: HCN1 27.5 % (5.5 Å, iteration 5), CB1 29.9 % (5.6 Å, iteration 4), INX-6 30.3 %
(5.4 Å, iteration 2, started from a refinement's poses) - detected; beta-gal 2.6 % (4.6 Å), T20S 0.0 % (5.1 Å) - not.
Measured at every iteration (`CELERIS_MEMBRANE_PROBE=1`), the soluble maps stayed at or below 16.4 % down to 3 Å, the
membrane maps rose to 47-62 % below 4.5 Å; at 6.5-7 Å HCN1 read only 13.7 %, so the check waits for 6 Å. Deciding at
iteration 4-5 keeps about two thirds of the gain of `membrane` on from the start (HCN1 0.669 vs 0.682, CB1 0.590 vs
0.597). INX-6 (nanodisc, C8) is detected but gains nothing from the alignment settings (0.475 vs 0.474) and pays 36 %
more time. Repeats of a job agree within 0.0006; differences below 0.004 are noise.

With High resolution's settings (the same projects; seconds):

| Arm | HCN1 | CB1 |
| :-- | --: | --: |
| High resolution, `local_reg` off | 0.637 / 129 | 0.592 / 192 |
| High resolution, `local_reg` on, `membrane` off | 0.682 / 133 | 0.613 / 190 |
| High resolution, `local_reg` on, `membrane` auto | 0.699 / 173 | 0.618 / 323 |
| Membrane or flexible (the alignment settings from the start) | 0.711 / 217 | 0.634 / 377 |

A known membrane protein still does best with **Membrane or flexible** (a project whose sample record states a
membrane protein starts from it); `membrane` auto recovers part of the difference when nobody chose.
