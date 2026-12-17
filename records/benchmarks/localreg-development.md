# Local regularisation: the development arms

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

The measurements on which the settings of local regularisation (`local_reg`, `celeris/localreg.py`; method in
[local-regularisation.md](../../docs/local-regularisation.md)) were chosen: window (`local_reg_window`, 1 or 1.5
wavelengths), noise-fluctuation margin (`local_reg_kappa` κ, 2 or 3), gain power (`local_reg_power` p, 0.5 or 1),
noise level (from the FSC inside the mask or from the solvent), `local_reg_rho_max`, the source of the gains with
density-modified references, and the alignment settings of the Membrane or flexible preset and of Refine3D's `membrane`
check. The data sets are development sets (EMPIAR-10081, -10288, -10204; for the membrane check also T20S and
EMPIAR-10291): the settings were chosen on them, so these numbers are not a held-out test (held-out test:
[localreg-heldout.md](localreg-heldout.md); comparison with other methods: [refine-controls.md](refine-controls.md)).
No protocol was fixed before these runs. The tables are those of local-regularisation.md, numbers unchanged.

## Provenance

| Tables | Commit of the runs | Numbers first committed in |
| :-- | :-- | :-- |
| Fixed poses; Refine3D (window, κ, p, noise level, ρ_max, gains from the modified map, without `ref_denmod`) | commit not recorded (the job files of these runs carry no commit); the code is the work-in-progress series 44eb97cab - d34b276e6 (d34b276e6 sets the defaults window 1, κ 3, p 1, noise from the FSC) | 5bb8a8da5, 0821f0aaf |
| Alignment (graded mask, alignment band, hard gain, noise per micrograph) and the combined table; preset times | commit not recorded; options added in 221d584fc | 0821f0aaf |
| Per-cone weighting paragraph | commit not recorded; the fixed option and its numbers are in 77a387f1b, which then removed it | 77a387f1b |
| Default in Refine3D and the membrane check; High resolution's settings | commit not recorded; numbers committed with the code of the check in 7b86d1e2f | 7b86d1e2f |

## Measurements

Data sets, models and bands as in [benchmark-vs-cryosparc.md](../../docs/benchmark-vs-cryosparc.md): HCN1 (EMPIAR-10081, C4, 5U6O,
4.5-3.6 Å), CB1 (EMPIAR-10288, 90,957 particles, C1, 6N4B, 4.5-3.6 Å), β-galactosidase (EMPIAR-10204, 4.5k particles,
D2, 6CVM, 4.0-3.0 Å). Score: the map-model FSC band mean of the half-map average (the model docked into each map), all
maps of a data set scored in one common mask. Refine3D from the same starting map, RTX PRO 4000 Blackwell. β-gal runs
repeat bit for bit; repeats of the same settings differed by up to 0.0001 on HCN1 and 0.002 on CB1.

### Fixed poses

Reconstruction at the poses of the Membrane-or-flexible refinement, each half regularised alone; scores averaged over
the two halves. rs_model: real-space correlation with the model map, both band-passed, in the solvent mask (micelle
included); solvent: FSC with the model map in the solvent mask. Adaptive local filtering (nu) cuts almost all of the
top band (its cutoffs in the mask: β-gal 4.1 / 5.4 / 9.1 Å at 5 / 50 / 95 %, against a 3.4 Å resolution), so its
top-band FSC is not meaningful (0.03 on β-gal); the mid band 8-4.5 Å is shown for it as well.

| Data set, band | uniform weight | nu | local_reg, solvent noise | local_reg, FSC noise |
| :-- | --: | --: | --: | --: |
| HCN1 4.5-3.6 Å, rs_model | 0.359 | 0.464 | 0.453 | 0.550 |
| HCN1 4.5-3.6 Å, solvent | 0.260 | 0.241 | 0.365 | 0.444 |
| HCN1 8-4.5 Å, rs_model | 0.598 | 0.685 | 0.630 | 0.687 (window 1, κ 3) |
| CB1 4.5-3.6 Å, rs_model | 0.464 | 0.541 | 0.549 | 0.575 |
| CB1 8-4.5 Å, rs_model | 0.668 | 0.691 | - | 0.709 (window 1, κ 3) |
| β-gal 4.0-3.0 Å, rs_model | 0.441 | 0.062 | 0.439 | 0.504 |

(local_reg columns: power 1, κ 2, window 1.5 unless stated.)

### Refine3D

Membrane-or-flexible settings (subpixel, marginalize 4, ref_denmod, particle_scale) with `nu` replaced by `local_reg`
(this is also High resolution plus `local_reg`: the two presets differ only in `nu`), against the presets with `nu`
and without. Map-model band mean (FSC 0.143 interpolated, Å; Refine3D seconds). The `local_reg` columns list window,
κ and ρ_max; power 1 unless stated.

| Arm | HCN1 | CB1 | β-gal |
| :-- | --: | --: | --: |
| cryoSPARC NU refinement (same particles and start) | 0.680 (3.72) | 0.486 (3.83) | 0.652-0.664 (3.01) |
| Standard (no `nu`, no reference improvements) | 0.517 (4.34) | 0.457 (4.09) | 0.643 (3.13) |
| High resolution | 0.571 (4.06) | 0.526 (3.95) | 0.670 (2.99) |
| Membrane or flexible with `nu` | 0.613 (3.84), 112 s | 0.545 (3.85), 160 s | 0.654 (3.01), 29 s |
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

\* β-gal time measured while another refinement ran on the same GPU; alone it takes about 30 s, as with `nu`. On HCN1 and CB1 the `local_reg`
refinements took the time of `nu` or less (no fold reconstructions; the regularisation itself 0.2-0.3 s per half and
iteration at box 240-256). Scores of one data set differ by up to 0.001 between scoring rounds (the common mask is made
from the maps scored together).


### Alignment: micelle weighting, alignment band, noise per micrograph (HCN1 first)

A per-cone weighting of the references (each Fourier voxel below 8 Å times its cone's FSC over the global one, from
the halves' directional FSC) was neutral and is not offered: synthetic preferred-orientation sets ([preferred-orientation.md](../../docs/preferred-orientation.md))
(sharper blobs so the refinement reaches 6 Å; 80 % in one view / a 30° missing cone), FSC to the truth 8-6 Å
0.7285 / 0.7286, 0.7978 / 0.7980, a second set 0.6024 / 0.6033, cc to the truth equal to 1e-4; β-gal 3,965 particles
(polished, `local_reg`, pad 2, 6CVM, 3.5-2.8 Å) from a refinement's poses 0.5310 / 0.5315 (3.057 / 3.055 Å, cFAR 0.712 /
0.701), from its map alone 0.5339 / 0.5332 (3.017 / 3.016 Å, cFAR 0.709 / 0.717).

Base: `local_reg` with ρ_max 1 (HCN1 0.612). From cryoSPARC NU refinement's poses the Membrane-or-flexible
settings with `local_reg` keep 0.653 (the reconstruction at those poses 0.653; with `nu`
0.643): the remaining gap to cryoSPARC is in finding the poses.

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

Times of the preset (one RTX PRO 4000): HCN1 183 s (with `nu` 112 s, `local_reg`
alone 108 s), CB1 324 s (160 s, 149 s), β-gal 38 s (29 s, 31 s). The alignment band is most of the cost.

## Recommendation

`local_reg` is used in place of adaptive local filtering in every preset that had it. The **Membrane or flexible** preset is High resolution plus
`local_reg`, `local_reg_mask_floor` 0.6, `align_res_factor` 2 and `noise_groups` micrograph: on the two membrane
proteins it scores above `nu` by 0.045 (HCN1) and 0.043 (CB1) in the map-model band mean at 1.6-2x its time;
on β-galactosidase it equals High resolution. Floor 0.3 is better on HCN1 (0.669) and worse on CB1 (0.568); 0.6 is the
compromise. High resolution and Standard keep the global weighting.

## Default in Refine3D, and the membrane check

`local_reg` is on by default in Refine3D (LocalRefine and HeteroRefine keep it off), and Refine3D's `membrane` auto
turns on `local_reg_mask_floor` 0.6 and `align_res_factor` 2 when the run measures a micelle, nanodisc or flexible part
(`localreg.membrane_evidence`: at the first iteration finer than 6 Å with a solvent mask, the share of the mask whose
signal fraction - the mean local gain of the bands between 2 x res and res, each half alone - is below 0.25; detected at
20 % or more). Five test projects (fixed start, docked model,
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
