# Quality numbers at the benchmark tag bench-2026-11-27 (348ada74)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Why: the preprint revision cites every Celeris quality number from one frozen commit, tag **bench-2026-11-27**
(348ada74), the commit of the night timing windows. This record reruns at the tag every quality row of the bf535b1b
rerun (postfix-rerun.md: its protocols, harnesses and score configs), and reports old (bf535b1b) -> new
(tag) per row. Data: records/data/benchmark-tag.json and records/data/localreg-heldout-bench.json (no
paths). Quality only; times come from the timing windows on the same tag.

Code: 348ada74 as a `git archive` on the workstation (Python 3.12.16, torch 2.11.0+cu128) and a fresh clone on the
cluster. Scoring: one session per table with the tag's scorers (csbench_score `--no-refine --dock-once`,
relion_compare `score` / relion_postprocess, panel_run `score`, localreg_heldout `score`, the e2e_bench scorer,
modelval Q). The bf535b1b maps were also scored again by the tag's code in the same session ("scorer alone").

FSC = corrected masked FSC 0.143 by RELION's shell rule (interpolated crossing in brackets); mm = map-model mean FSC
over the set's band, model mask / common mask.

## Changes between the two rows, in one place

| Row | Change at the tag | Cause |
| :-- | :-- | :-- |
| A, B, F, H | none beyond 0.002 in mm (H5 apart, within its seed spread) | - |
| D | Celeris chain 2.98 (2.956) -> 2.95 (2.931); mm at one placement 0.702 -> 0.701 | the moved maps' mm depended on resampling (5c91b51c changed the rotation by < 0.1 deg): fixed by exact grid moves; one placement cited |
| E | Q DM 0.460 -> 0.473, sharpened 0.437 -> 0.446; FitModel cc 0.769 -> 0.782 | same particles and resolutions; the run's maps differ slightly (Refine3D 2: 3.01 -> 2.98 A) |
| G 10028 | 4.16 / 4.44 -> 4.43 / 4.80 | GPU model, not code: the tag on the bf535b1b card (RTX 4500 Ada) gives 4.16 / 4.44 exactly; bf535b1b on the tag run's card (RTX PRO 4500 Blackwell) gives 4.40 / 4.75 |
| G 10097 | map-model 4.55 -> 5.91 | run-to-run spread: from one Select job on one card, bf535b1b gives 4.55 / 4.61 / 4.53 / 5.68 A, the tag 4.59 / 4.53 / 5.80 A |
| G 10671 | no "map may be wrong" warning; reported 12.45 -> 12.99-14.23 A, map-model unchanged (14.1 -> 14.0-14.7 A) | c373ce50 (the growing auto mask): InitialModel 12.99 -> 13.58 A from the same Select job; `CELERIS_MASK_GROW=0` at the tag gives back 12.99 / 12.45 A and the warning |

## A. Celeris vs cryoSPARC (manifest REF-1 to REF-4, DEF-1 to DEF-3, REF-L)

Protocol and score configs as postfix-rerun section A (the recorded configs with the Celeris map replaced; mm with the
model docked per map, 153k one placement). GPUs: beta-gal, T20S, HCN1 on GPU 0 (RTX PRO 4000 Blackwell), CB1-Gi and
153k on GPU 2 (RTX PRO 4000), as in the bf535b1b rerun; scoring on GPU 0. cryoSPARC maps unchanged, scored again in
each new common mask.

| Set, band | Arm | Celeris bf535b1b | Celeris tag | cryoSPARC arm, tag session |
| :-- | :-- | :-- | :-- | :-- |
| beta-gal 4,452, D2, 4.0-3.0 A | defaults | 3.15 (3.13), 0.649 | 3.15 (3.13), 0.649 (same map to the last digit) | homogeneous 3.03 (3.03), 0.652 |
| | High resolution | 2.98 (2.98), 0.660 | 2.98 (2.98), 0.660 | NU 3.03 (3.01), 0.651 |
| T20S 10,113, D7, 3.6-2.9 A | defaults | 3.13 (3.13), 0.376 | 3.13 (3.13), 0.376 | homogeneous 3.18 (3.17), 0.381 (fixed scorer; 3.16 (3.15) resampled) |
| | High resolution | 3.10 (3.08), 0.390 | 3.10 (3.08), 0.390 | NU 3.13 (3.12), 0.386 |
| HCN1 39,352, C4, 4.5-3.6 A | defaults | 3.78 (3.76), 0.661 | 3.78 (3.77), 0.662 | homogeneous 4.27 (4.25), 0.509 |
| | Membrane or flexible | 3.70 (3.67), 0.699 | 3.70 (3.66), 0.698 | NU 3.74 (3.72), 0.680 |
| CB1-Gi 90,992, C1, 4.5-3.6 A | defaults | 3.81 (3.76), 0.593 / 0.508 | 3.81 (3.76), 0.592 / 0.507 | homogeneous 4.20 (4.17), 0.357 / 0.252 |
| | Membrane or flexible | 3.64 (3.61), 0.640 / 0.565 | 3.64 (3.61), 0.640 / 0.565 | NU 3.87 (3.84), 0.486 / 0.415 |
| beta-gal 153,345, 320 px, D2, 3.2-2.6 A, one placement | defaults (large_set auto) | 2.67 (2.664), 0.596 / 0.562 | 2.67 (2.664), 0.596 / 0.562 | homogeneous 2.69 (2.691), 0.591 / 0.549 |

Table A was scored again with the fixed scorer (section D): every value above is unchanged except cryoSPARC's T20S
maps, which the scorer moves by a 2-fold of D7 (residual 0.12 / 0.03 deg) and now moves exactly: homogeneous 3.16
(3.15) -> 3.18 (3.17) A, mm 0.381 -> 0.381; NU 3.13 (3.12), 0.386 unchanged. Celeris's maps are not moved.

One placement, beta-gal 4,452: defaults 0.647, High resolution 0.675 (cryoSPARC NU 0.663), as at bf535b1b. Scorer
alone: every bf535b1b map scored by the tag's code gives its bf535b1b values within 0.0002. The T20S NU band mean
moves 0.265 -> 0.259 from the new common mask alone (its mm 0.386 -> 0.386).
Jobs' own resolution (own mask), bf535b1b -> tag: beta-gal 3.035 / 2.951 (both same), T20S 2.957 / 2.942 (same),
HCN1 3.767 -> 3.768, Membrane or flexible 3.662 -> 3.655, CB1-Gi 3.75 -> 3.757, Membrane or flexible 3.567 -> 3.568,
153k 2.662 -> 2.663.

## B. RELION comparison (relion_postprocess in one common mask; one placement)

One Celeris run per set at the tag (run-to-run spread 1-2 %), on GPU 1 (RTX PRO 6000 Blackwell
Max-Q) as at bf535b1b. RELION maps: beta-gal and T20S the bf535b1b rerun's RELION refinements (same particles,
read only), HCN1 the kept idle runs and arms (postfix-rerun deviation 3). The common mask is made from the maps the
protocol names; with one Celeris run it holds RELION + Celeris run 1 (HCN1: the kept RELION maps + Celeris run 1).
The remaining table-B scorings ran on GPU 0 after another program took GPU 1's ledger slot (scoring only).

| Set, band | Celeris bf535b1b (2 runs) | Celeris tag (1 run) | RELION default, tag session |
| :-- | :-- | :-- | :-- |
| beta-gal 4,452, 4.0-3.0 A | 3.12 (3.12), 0.651 / 0.617 | 3.12 (3.12), 0.653 / 0.618 | 3.19 (3.18), 0.613 / 0.574 |
| T20S 10,074, 3.6-2.9 A | 3.13 (3.12), 0.375 / 0.311 | 3.13 (3.12), 0.375 / 0.308 | 3.18 (3.17), 0.343 / 0.273 |
| HCN1 8,000, 4.5-3.6 A | 4.56 (4.543 / 4.557), 0.333 / 0.220 and 0.334 / 0.220 (RTX PRO 6000) | 4.56 (4.557), 0.333 / 0.220 | idle 1: 6.93 (6.82), 0.131 / 0.072 |

HCN1, the bf535b1b mask composition (RELION idle 1 + 2, two mask arms, Celeris bf535b1b runs 1 + 2) scored by the
tag: Celeris bf535b1b 0.333 / 0.220 and 0.334 / 0.220, tag run 0.334 / 0.220; RELION mask + Blush 4.69 (4.68),
0.321 / 0.210; Blush 5.84 (5.78), 0.273 / 0.173. The common-mask column of T20S moves 0.311 -> 0.308 with one Celeris
map in the mask instead of two (same map: 0.3105 in the old composition). Own resolutions as before (beta-gal 3.06,
T20S 2.96, HCN1 4.56 A).

## D. One-machine beta-gal chain (record speed-controlled; RTX PRO 6000, as at bf535b1b)

Upstream identical (Select 5,199; 4,647 extracted; 4,639 after CTF refinement, 4,638 at bf535b1b). Own Refine3D
resolutions 3.03 / 2.95 / 2.92 A (3.007 / 2.939 / 2.907; bf535b1b 3.03 / 2.98 / 2.92), Sharpen 2.92 A, B -51 (as
before).

**The scorer.** The chain configs score maps that the scorer moves into RELION's frame by a rotation: the
two chain maps differ by 119.9 deg (an axis permutation, plus the hand), the matched maps by 179.9 deg (a 2-fold of
D2). Until now the moved halves were resampled (Fourier-upsampled trilinear), and their map-model FSC depended on the
rotation's last 0.1 deg. Bisected on the bf535b1b map pairs: 2d322283 (parent bf535b1b) gives the bf535b1b values,
5c91b51c (align_maps: the global search by local correlation, refinement about mov's centre) gives the tag's. Each map
scored in its own frame (alone, no move) is the reference:

| Map | own frame | moved, bf535b1b scorer | moved, tag scorer | moved, fixed scorer (exact) |
| :-- | :-- | :-- | :-- | :-- |
| Celeris matched refinement, per map | 0.690 | 0.690 | 0.713 | 0.690 (tag map; 0.706 for the bf535b1b map, below) |
| RELION R2, per map | 0.684 | 0.674 | 0.697 | 0.675 |
| Celeris chain (bf535b1b map), per map | 0.685 (0.691 as the unmoved reference of the 3-map config) | 0.715 | 0.726 | 0.692 |

Change: a rotation within 2 deg of one of the 24 grid rotations is applied as an
exact voxel permutation plus the exact Fourier shift, if the grid rotation correlates with the reference within 0.002
of the refined rotation (sphere NCC); other rotations by cubic spline; each moved map records its residual angle and
both scores. Every moved map here was snapped: residuals 0.19-0.35 deg (chain), 0.24 deg (matched), 0.12 / 0.03 deg
(T20S cryoSPARC maps, table A); the grid rotation scored above the refined one in every case (resampling loses
correlation).

With exact moves, the per-map docking itself still varies by up to 0.016 between two nearly identical maps (matched
Celeris: tag map 0.690 with dock cc 0.796, bf535b1b map 0.706 with cc 0.789); the one-placement values (the model
docked once into the mean of the matched-B maps) agree to 0.0005 between the two sessions and are the ones to cite.

Fixed scorer, tag maps (bf535b1b maps in brackets), one placement / per map:

| Value | tag | bf535b1b maps, same scorer |
| :-- | :-- | :-- |
| Common tool, Celeris frame: Celeris FSC | 2.95 (2.931) | 2.98 (2.956) |
| Common tool, Celeris frame: Celeris / RELION mm, one placement | 0.701 / 0.702 | 0.702 / 0.702 |
| Common tool, RELION frame: Celeris / RELION mm, one placement | 0.701 / 0.702 | 0.701 / 0.703 |
| per map: Celeris frame Celeris / RELION; RELION frame Celeris / RELION | 0.704 / 0.675; 0.691 / 0.676 | 0.691 / 0.675; 0.692 / 0.676 |
| Matched particles: Celeris / RELION FSC, mm one placement | 2.92 (2.90), 0.692 / 2.95 (2.92), 0.684 | 0.692 / 0.684 |

RELION's final map: 2.92 A in both frames (2.913 interpolated in the Celeris frame, 2.922 in its own). The chain's maps are level by the model at one placement (0.701
against 0.702 in both frames); the bf535b1b record's per-map reading (0.690 / 0.674, 0.715 / 0.675) came from the
resampled moves.

## E. BGALFIT chain (drive_bgal2.py, Q rule of NOTES_bgal2 round 5; RTX PRO 6000)

| Value | bf535b1b | tag |
| :-- | :-- | :-- |
| Select / final particles | 5,199 / 4,637 | 5,199 / 4,638 |
| Refine3D 1 / 2 / 3 | 3.01 / 3.01 / 2.92 A | 3.03 / 2.98 / 2.92 A |
| DensityModify (cross-validated) | 2.92 -> 2.68 A | 2.95 -> 2.68 A |
| Q chain A Glu684-Gln693, DM / sharpened (mirrored maps) | 0.460 / 0.437 | 0.473 / 0.446 |
| FitModel cc; CC_mask after the morph refinement | 0.769; 0.877 | 0.782; 0.875 |

The map came out in the other hand again (FitModel `hand_flipped`); Q in the mirrored maps, equal to FitModel's
`map_fitted_into` to 4 digits.

## F. e2e_bench beta-gal (record benchmark-e2e, "Run 2 again"; one run at the tag, RTX PRO 4000)

| Value | bf535b1b (3 runs) | tag (1 run) |
| :-- | :-- | :-- |
| Final FSC | 2.99 A (2.975-2.983) | 2.99 A (2.977) |
| Map-model FSC 0.5 | 2.989-2.991 A | 2.992 A |
| Bands 8-5 / 5-4 / 4-3.5 / 3.5-3.0 A | 0.882 / 0.910 / 0.833 / 0.652 | 0.882 / 0.909 / 0.833 / 0.652 |
| First Refine3D; its 3.5-3.0 A band | 3.09 A (3.075-3.086); 0.588-0.589 | 3.09 A (3.074); 0.589 |

Select 3,465 and InitialModel 5.86 A as in every bf535b1b run.

## G. Default-route panel (record panel-rerun; panel_run.py, same panel.json, 100 movies, no purge)

Resolution / map-model FSC 0.5 (A); correct = map-model within 2 x the resolution and finer than 12 A.

The first tag run gave its GPUs the other way round from bf535b1b: 10025, 10216, 10028, 10097, 10031 on RTX PRO 4500
Blackwell, 10671, 10345, 10444 on RTX 4500 Ada (bf535b1b: the reverse). Pick, Class2D and so Select depend on the card
model (10028: 13,351 picks and 8,050 selected particles on the Ada at both commits, 13,341 and 6,647 on the Blackwell
at both commits). The **card-matched** column (each entry on the bf535b1b run's card model) is the tag's panel row.

| EMPIAR | bf535b1b | tag, card-matched | tag, first run (other card) | Select particles bf / matched |
| :-- | :-- | :-- | :-- | :-- |
| 10025 T20S | 2.71 / 2.78 correct | 2.69 / 2.80 correct (CC_mask 0.82) | 2.71 / 2.80 correct | 46,009 / 46,009 |
| 10216 apoferritin | 2.15 / 2.15 correct | 2.15 / 2.16 correct (0.83) | 2.12 / 2.11 correct | 10,576 / 10,576 |
| 10028 80S | 4.16 / 4.44 correct | 4.16 / 4.44 correct (0.77) | 4.43 / 4.80 correct | 8,050 / 8,050 |
| 10097 HA, tilted | 3.42 / 4.55 correct | 3.49 / 5.80 correct (0.72) | 3.42 / 5.91 correct | 68,616 / 68,616 |
| 10031 MAVS (helical) | 4.38 / 7.04 correct | 4.38 / 7.22 correct (0.77) | 4.38 / 7.22 correct | 6,060 / 6,060 |
| 10671 CGRP receptor | 12.45 / 14.1 poor | 14.23 / 13.96 poor (0.18) | 12.99 / 14.7 poor | 32,804 / 32,804 |
| 10345 integrin + 2 Fabs | 19.37 / 20.7 poor | 18.45 / 22.3 poor (0.20) | 18.45 / 13.5 poor | 22,249 / 22,249 |
| 10444 CALHM1 | 3.43 / 7.21 wrong | 3.43 / 7.54 wrong (0.45) | 3.46 / 7.66 wrong | 24,609 / 24,609 |

Still 5 of 8 correct in every arm. Same-input arm (the tag's Refine3D from the 2026-11-21 InitialModel, as the
bf535b1b fix-only arm): 10025 2.69 / 2.81, 10216 2.12 / 2.12, 10028 4.16 / 4.40, 10097 7.29 / 8.34, 10671 12.99 /
14.21, 10345 9.68 / 31.0, 10444 3.43 / 21.2; bf535b1b fix-only: 2.69 / 2.78, 2.12 / 2.11, 4.16 / 4.40, 7.29 / 8.39,
11.95 / 14.06, 9.68 / 31.0, 3.43 / 21.2. Refine3D from one input agrees on six entries; on 10671 it reports 12.99
against 11.95 A at the same map-model FSC (the growing mask, below).

Causes of the three moves of the first tag run:
- 10028 (4.16 -> 4.43 A): the card. Select (the panel rule over the Class2D table) gives the same classes at both
  commits on the same Class2D job (8,050 particles on the bf535b1b job, 6,647 on the tag run's job, with either
  commit's code). The tag on the Ada reproduces bf535b1b exactly (Pick 13,351, Select 8,050, 4.16 / 4.44); bf535b1b on
  the Blackwell gives the tag run's inputs (13,341 / 6,647) and 4.40 / 4.75.
- 10097 (map-model 4.55 -> 5.91 A): run-to-run spread of InitialModel + Refine3D, which are not bit-reproducible on
  this card (InitialModel keeps 67,950-67,993 particles run to run). From the bf535b1b run's Select job on the Ada:
  bf535b1b 4.61, 4.53, 5.68 A (and the original 4.55), the tag 4.59, 4.53 A (a third repeat stopped on a catalog write
  error of the cluster file system) and, in its own card-matched route
  (identical Class2D table and Select), 5.80 A. The map-model FSC 0.5 of this tilted set falls on either side of a
  dip near 5 A.
- 10671 (warning lost): c373ce50, the growing auto mask (0d3481d4, 15ff5769: the dynamic auto mask
  grown while its 0.143 crossing is set by the mask correction). Bisected over the 42 mainline commits bf535b1b..348ada74
  with InitialModel alone from the bf535b1b run's Select job on an RTX PRO 4500 Blackwell: 8e5cbd3e (parent) 12.99 A,
  c373ce50 13.58 A (the two values are reproduced exactly on repeats). The refinement after it reports 14.23 A and
  9.96 A in two runs (bf535b1b: 12.45 A in two runs) at an unchanged map-model FSC (13.96 / 14.10 A against 14.1 /
  14.19 A). Its directional resolutions are 17.9 A worst and 7.5 A best (ratio 2.39, below the clause's 2.5; bf535b1b
  18.1 / 7.1, ratio 2.55; the bf535b1b code again from the same Select job 18.5 / 7.2), so the anisotropy warning no longer says the map may be wrong. The tag with the growth switched off
  (`CELERIS_MASK_GROW=0`, the commit's own switch) from the same Select job: InitialModel 12.99 A, Refine3D 12.45 A,
  map-model 14.74 A, and the warning with the clause again (18.3 against 7.2 A). So c373ce50 removes this wrong-map
  warning from a poor map whose map-model FSC it does not change.

Warnings ("the map may be wrong") on the card-matched run: 10345 (class check, InitialModel and Refine3D, 34 % of
the particles in Refine3D) and 10444 (the anisotropy clause in Refine3D: 11.7 against 2.9 A); 10671 none. 2 of the 3
maps that are not correct (bf535b1b: 3 of 3; by the record's original S2 rule, class check or duplicates: 1 of 3, as at
bf535b1b). In the first tag run (other cards) 10444 also carried the class check. 10444's model placed in one hand with
cc 0.60 against 0.36 in the other (bf535b1b 0.60 / 0.36). The helical-symmetry warning of 10031 (cFAR 0.33 at bf535b1b, a false alarm) is gone:
cf509eca reads the cFAR about the helix axis. 10097 carries no tilted-data note (its directional ratio 4.5 / 3.1 A,
below 2.5).

## H. Local regularisation, held-out and development (C6 protocol)

Same harness (`scripts/localreg_heldout.py`, unchanged), cfg, bands, arms off / on / lr, seeds 0-2, rotating order,
one LSF job per case; labels `lrb_<arm>_s<seed>` (the 6-line wrapper of the bf535b1b rerun with a new prefix);
held-out placements as fixed by the protocol; development sets on fresh copies of the guard projects, D common mask
= `lrb_off_s0`. GPUs: H1, H4, H5, X1 RTX PRO 4500 Blackwell; H2, H3 RTX 4500 Ada; D1-D5 RTX A5000. All 99 refinements
(11 cases x 3 arms x 3 seeds, X1 included) finished; effective settings identical to bf535b1b in every run; largest map-model FSC 0.5 5.87 A.

| Case | off / on / lr, bf535b1b | off / on / lr, tag | D bf535b1b -> tag | s / T, tag | Reading |
| :-- | :-- | :-- | :-- | :-- | :-- |
| H1 TRPV1 EMPIAR-10059 | 0.4857 / 0.5218 / 0.5217 | 0.4868 / 0.5221 / 0.5217 | +0.0361 -> +0.0353 | 0.0026 / 0.0040 | improved |
| H2 GLP-1R-Gs EMPIAR-10673 | 0.3514 / 0.4518 / 0.4323 | 0.3514 / 0.4513 / 0.4321 | +0.1004 -> +0.1000 | 0.0050 / 0.0058 | improved |
| H3 tri-snRNP EMPIAR-10073 | 0.2717 / 0.3084 / 0.3024 | 0.2721 / 0.3085 / 0.3026 | +0.0367 -> +0.0364 | 0.0005 / 0.0040 | improved |
| H4 Pf80S EMPIAR-10028 | 0.3872 / 0.3979 / 0.3979 | 0.3871 / 0.3981 / 0.3981 | +0.0108 -> +0.0110 | 0.0005 / 0.0040 | improved |
| H5 apoferritin EMPIAR-10146 | 0.4780 / 0.4916 / 0.4905 | 0.4749 / 0.4931 / 0.4931 | +0.0136 -> +0.0182 | 0.0055 / 0.0063 | improved |
| X1 PfCRT EMPIAR-10330 (apart) | 0.6373 / 0.6881 / 0.6881 | 0.6369 / 0.6880 / 0.6880 | +0.0507 -> +0.0511 | 0.0001 / 0.0040 | improved |
| D1 HCN1 EMPIAR-10081 | 0.5259 / 0.6680 / 0.6497 | 0.5261 / 0.6684 / 0.6499 | +0.1421 -> +0.1423 | 0.0058 / 0.0067 | improved |
| D2 CB1-Gi EMPIAR-10288 | 0.4892 / 0.5943 / 0.5803 | 0.4891 / 0.5943 / 0.5805 | +0.1050 -> +0.1052 | 0.0075 / 0.0087 | improved |
| D3 beta-gal EMPIAR-10204 | 0.5223 / 0.5271 / 0.5271 | 0.5223 / 0.5271 / 0.5271 | +0.0048 -> +0.0048 | 0.0003 / 0.0040 | improved |
| D4 T20S EMPIAR-10025 | 0.6148 / 0.6267 / 0.6267 | 0.6148 / 0.6266 / 0.6267 | +0.0120 -> +0.0118 | 0.0011 / 0.0040 | improved |
| D5 INX-6 EMPIAR-10291 | 0.4756 / 0.4910 / 0.4878 | 0.4758 / 0.4912 / 0.4874 | +0.0153 -> +0.0154 | 0.0002 / 0.0040 | improved |

Held-out: 5 of 5 improved, 0 worse, median D 0.0353 (bf535b1b 0.0361). Development: 5 of 5, median 0.0154. H5 per
seed +0.0160 / +0.0141 / +0.0244 (bf535b1b +0.0132 / +0.0195 / +0.0080): the one case that moves by more than 0.001,
within its seed spread. lr - off: H1 +0.0349, H2 +0.0808, H3 +0.0304, H4 +0.0110, H5 +0.0182, X1 +0.0512, D1 +0.1239,
D2 +0.0914, D5 +0.0116.

## T20S InitialModel at the tag (cross-check of another session's report)

Another session reported wrong T20S InitialModel maps at the tag. The csbench protocol of the 2026-11-19 repeats
(10,113 particles, Class2D K 50, InitialModel D7 defaults, scored against cryoSPARC NU J77 with 3J9I docked, both
hands; RTX PRO 4000) gives a correct map at the tag on seeds 0, 1, 2 and 3: map-model FSC 0.5 5.83 A, FSC 0.5 against
the NU map 5.65 A, model cc 0.844, from a Class2D made by 40d947af or by the tag; 40d947af on the same input gives
5.83 / 5.65 A (seed 3: 6.11 A map-model). 2026-11-19 (40d947af): 5.83 / 5.65 A, cc 0.843.

## Not rerun

| Item | Why |
| :-- | :-- |
| Every time and speed ratio | the timing windows on the same tag |
| e2e repeats 2-3, table B Celeris run 2 | one quality run per row (run-to-run spread 1-2 %) |
| RELION refinements | RELION maps of the bf535b1b rerun / the study, unchanged code |
| The rows postfix-rerun section J lists | as there |
