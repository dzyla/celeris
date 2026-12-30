# Single-particle guide: measured runs cited by docs/guide-spa.md

**Provenance.** Every number on this page was transcribed, not recomputed. Unless the table says otherwise, a section's
numbers are stated in a commit message; no archived run output. Sections not listed below are of that kind (the commit
is named in each heading or line). One value was measured for this record rather than transcribed: the `anti_trap`
rerun in "Preferred orientation" (scripts/preferred_orientation_eval.py, recorded in commit 8576960d4).

| Section | Transcribed from | Shipped script that reproduces it |
|---|---|---|
| Picking: membrane tracing | an internal benchmark note (not part of the release) with the commits' messages | none |
| Picking: retraining from a 2D selection | commit messages | scripts/picking/trained_arms.py (round 1 AP gains) |
| Wrong-map class check | an internal benchmark note (not part of the release) committed with bf1de360d | none |
| HeteroRefine: decoy presets | the six jobs' archived summary files (run output) | none |
| Ab initio, high band: simulated kinase | commit messages | scripts/abinitio_small_eval.py |
| HeteroRefine without input poses | commit message | scripts/hetero_bench.py |
| Sieve | commit message | scripts/sieve_eval.py |
| Movies to a map: times | sums of the wall times in record auto-chain (public) | none |
| Ab initio: the symmetry fallback | development notes committed with 181a1f249 (not part of the release) | none |
| Denoise | commit messages | training/denoise/denoise_bench.py (the held-out gain) |
| Preferred orientation | commit messages | scripts/preferred_orientation_eval.py |
| Modes3D downstream check | the docstring of celeris/modecheck.py at db314fe97 | scripts/modecheck_eval.py |
| ParticleCurve | a code comment in celeris/particlecurve.py (e5d4be08e) | none |
| all other sections | the commit messages (or code comments) named in them | none |

The single-particle guide (docs/guide-spa.md) cites the runs below. Each section copies the numbers from the commit that
measured them (the commit's message, or a code comment it added, holds the run's results), from the development notes
committed with that code, or from the run's archived job summaries; nothing was recomputed. Data sets are public EMPIAR
entries unless stated; our own sets are anonymous. Simulated sets name the script that made and scored them. Each
section names the commit of the code that ran; later code may differ.

## Picking: minimum distance between picks (commit ce058c2e7)

Automatic blob picking of T20S (EMPIAR-10025) micrographs; recall = share of the particles of a refined T20S set that
have a pick.

| `min_dist_frac` (x diameter) | Recall | Picks |
|---|---|---|
| 0.4 | 97.2 % | 33,681 |
| 0.5 (default) | 90.8 % | 20,901 |
| 0.6 | 76.0 % | 12,973 |

## Picking: blob picks of a 52 kDa particle (commit dddedc62a)

EMPIAR-10641 (streptavidin, 52 kDa, D2; 300 movies at 0.4 Å/px): 0.017 - 0.034 of the automatic blob's picks lay on a
deposited particle at every score threshold, with no rise at the highest scores.

## Picking: membrane tracing (commits 8c51c6bd4 and e0b0ae9d8)

Pick `membrane` at the defaults (`membrane_threshold` 1, `membrane_min_length_a` 300 Å, bilayer 37 Å); our own
micrographs of protein-decorated vesicles at 0.66 Å per pixel (5760 x 4092); one RTX 5090.

Held-out micrographs: 13 micrographs with 119 protein positions marked by hand (not looked at while the method was
developed).

| Reading | Value |
|---|---|
| marks within 100 / 150 / 250 Å of a traced membrane | 89 / 98 / 100 % |
| `along`, offset 75 Å, step 75 Å: marks within 50 / 75 / 110 Å of a candidate | 82 / 92 / 97 % |
| distance of the marked proteins from the bilayer's middle (median) | 76 Å |
| tracing time per micrograph | 1.8 s |

Independent labels: 30 further micrographs of the same grids, 18 for development and 12 held out; every ring the
tracer proposed was labelled by eye as a vesicle or not, and vesicles it missed were added by hand. Per-vesicle recall
and precision (rings at or above the threshold):

| `membrane_threshold` | Development recall | Development precision | Held-out recall | Held-out precision |
|---|---|---|---|---|
| 0.9 | 0.95 | 0.76 | 0.98 | 0.92 |
| 1.0 (default) | 0.93 | 0.76 | 0.96 | 0.96 |
| 1.1 | 0.85 | 0.77 | 0.92 | 1.00 |
| 1.2 | 0.83 | 0.86 | 0.77 | 1.00 |
| 1.3 | 0.71 | 0.89 | 0.65 | 1.00 |

## Ab initio, high band: simulated kinase (commits f37fce347, f59a9c9cf and e9e8cf458)

`scripts/abinitio_small_eval.py`: 20,000 simulated images of a 41 kDa kinase (PDB 1ATP), the whole InitialModel route,
three random starts per run, map against the true map at FSC 0.143; one RTX 5090.

| Stack | `band` high | `band` standard |
|---|---|---|
| SNR 0.01 | 3.1 / 3.1 / 3.1 / 3.1 / 3.2 Å (five seeds), 184 - 186 s | 5.5 Å (three seeds), 12 - 13 s |
| SNR 0.005 | 4.3 / 4.3 / 4.5 Å (three of three seeds right); without the standard band's first stage: wrong | 6.2 - 6.8 Å |
| SNR 0.003 | no fold (0 of 3) | no fold (0 of 3) |

Stacks with a low-resolution background added: the maps from random starts were wrong, and a refinement from one map
reported 4.9 - 6.5 Å for them.

## Ab initio, high band on real data (commit d3292989e)

EMPIAR-10250 (hemoglobin, 64 kDa, 20,000 blob-picked particles from 165 movies, 1.117 Å/px, C1, one RTX PRO 4000
Blackwell); maps against PDB 6NBC, masked FSC 0.5 / 0.143, better hand.

| Run | Map against model, FSC 0.5 / 0.143 | Time |
|---|---|---|
| `band` high, seed 0 | 11.8 / 5.9 Å | 1,266 s |
| `band` high, seed 1 | 12.1 / 4.2 Å | 1,273 s |
| `band` standard, seed 0 | 15.7 / 10.6 Å | 121 s |
| `band` standard, seed 1 | 15.9 / 10.6 Å | 115 s |

EMPIAR-10252 (protein kinase A, 41 kDa, 60,000 particles): no fold in either band (17.7 / 10.7 and 16.8 / 8.6 Å; an
ellipsoid of the protein's size 18.8 / 14.0 Å, the model's own 10 Å map 8.4 / 8.0 Å).

## Wrong-map class check on near-spherical particles (commit bf1de360d)

Wrong-map study maps with a Class2D behind them (84 maps: 46 wrong, 38 right). Per class, the share of the power that
is angular structure in the class (a_c) and in its matched projection (a_p); expectation for a right map
sqrt(a_p / a_c).

| Map | Projections' angular share | Floor | Classes' angular share | Expected | Measured |
|---|---|---|---|---|---|
| apoferritin, Live (EMPIAR-10216) | 1.93 % | 0.12 % | 41 % | 0.38 | 0.43 |
| apoferritin, Live (EMPIAR-13508) | 1.67 % | 0.11 % | 31 % | 0.49 | 0.56 |
| the three wrong maps the check flags | 3.7 - 8.8 % | 0.11 - 0.12 % | | 0.66 - 0.74 | 0.55 - 0.59 |

Floors of all 84 maps 0.05 - 0.43 %. Wrong-map flags before / after the change: wrong maps 3 / 3 of 46, right maps
2 / 0 of 38 (the two apoferritin maps now get a note).

## HeteroRefine: decoy presets without input poses (commit 05bfe414b)

HCN1 (EMPIAR-10081, 39,352 particles, box 218 at 1.527 Å/px, C4) and CB1 (EMPIAR-10288, 90,992 particles, box 218 at
1.136 Å/px, C1), one reference map and two decoys, no input poses; one RTX PRO 4000 Blackwell. Resolution: the job's
best class; map-model: mean FSC over 4.5 - 3.6 Å against the docked model. From the jobs' summaries.

| Data set | Preset | Map's class (particles) | Resolution | Map-model 4.5 - 3.6 Å | Job time |
|---|---|---|---|---|---|
| HCN1 | Clean with decoys (junk removal) | 21,776 | 6.28 Å | | 372 s |
| HCN1 | Clean with decoys, then refine (rigid particle) | 31,393 | 4.32 Å | 0.359 | 464 s |
| HCN1 | Clean with decoys, then refine (membrane or flexible) | 26,759 | 3.66 Å | 0.687 | 514 s |
| CB1 | Clean with decoys (junk removal) | 51,460 | 4.42 Å | | 363 s |
| CB1 | Clean with decoys, then refine (rigid particle) | 50,248 | 3.87 Å | 0.569 | 566 s |
| CB1 | Clean with decoys, then refine (membrane or flexible) | 67,446 | 3.75 Å | 0.621 | 687 s |

## HeteroRefine without input poses (commit 493c81e6f)

`scripts/hetero_bench.py`, one RTX 4500 Ada. Adjusted Rand index against the true or published classes.

| Case | Without poses | Same references at the true (or the ab initio job's) poses |
|---|---|---|
| simulated, 40,000 particles, box 128, two states 50 / 50 | 0.556 / 0.558 (seeds 0 / 1) | 0.586 / 0.586 |
| simulated, 40,000 particles, three states 60 / 30 / 10 | 0.190 | 0.220 |
| EMPIAR-10076 (80,511 particles, five InitialModel references) | 0.36 (job 1,725 s, of which the search 1,486 s) | 0.11, two classes emptied |

## Refine3D: pose-weighting settings

Map-model FSC mean in the band, one mask and one docked model per data set (beta-gal: EMPIAR-10204 against PDB 6CVM,
3.5 - 2.8 Å; HCN1: EMPIAR-10081 against 5U6O, 4.5 - 3.6 Å).

`marginalize` 4 and `particle_scale`, one at a time (commit b42bb4946, comment of the preset High resolution):
beta-gal `marginalize` 0.639 -> 0.645, `particle_scale` 0.645; HCN1 `marginalize` 0.476 -> 0.491, `particle_scale`
0.497; INX-6 (EMPIAR-10291) `marginalize` no change at 1.4 times the time, `particle_scale` 0.607 -> 0.622.

`soft_mass` 0.99 (commit 4b6cc82a2), refinement from moved poses unless stated:

| Data set | Best pose | `soft_mass` | Other arms |
|---|---|---|---|
| beta-gal 3,953 particles | 0.4607 | 0.4792 | `pose_temperature` 3: 0.4833 |
| beta-gal 153,345 particles, from the map | 0.8375 | 0.8448 | |
| HCN1 39,352 particles, from the map | 0.3461 | 0.3882 | `pose_fine` 2: 0.4148; with `pose_window` 2: 0.4550 (about 100 times the time per iteration of best pose); `pose_temperature` 3: 0.3745 |

Time per iteration with `soft_mass`: 1.6 - 2 times (beta-gal 3,953), 3.1 - 4.5 times (153k), 5 - 6 times (HCN1).
Simulated sets (six, C1, truth known): FSC with the truth at 4 - 3.4 Å lower by 0.008 - 0.011 in refinement while the
half-map FSC rose.

`soft_final` 1 against the same refinement without it, map-model FSC in the model's mask, top band (commits 1b45358a5
and a26b63eff):

| Data set | Without (repeat) | With | FSC 0.143 | Job time |
|---|---|---|---|---|
| beta-gal 4,452 (D2) | 0.5208 / 0.5208 | 0.5366 | 3.131 -> 3.015 Å | 23 -> 29 s |
| beta-gal 153,345 | 0.6022 / 0.6021 | 0.6279 | 2.669 -> 2.658 Å | 460 -> 757 s |
| T20S 10,074 (D7) | 0.6139 / 0.6139 | 0.6330 | 3.103 -> 2.955 Å | 54 -> 72 s |
| HCN1 39,352 (C4) | 0.5248 / 0.5254 | 0.5367 | 4.302 -> 4.236 Å | 78 -> 120 s |
| CB1 90,992 (C1) | 0.4819 / 0.4814 | 0.4875 | 4.070 -> 4.058 Å | 103 -> 184 s |
| INX-6 100,631 (C8) | 0.4694 / 0.4699 | 0.4732 | 3.560 -> 3.541 Å | 147 -> 247 s |
| TRPV1 311,070 (EMPIAR-10059, C4) | 0.5591 / 0.5586 | 0.5615 | 2.733 -> 2.694 Å | 1,820 -> 2,516 s |
| GLP-1R 29,609 (EMPIAR-10673) | 0.3831 / 0.3836 | 0.3908 | 3.289 -> 3.267 Å | 349 -> 438 s |
| PfCRT 16,905 (EMPIAR-10330) | 0.5846 / 0.5828 | 0.5936 | 3.852 -> 3.818 Å | 270 -> 323 s |
| 80S ribosome 105,246 (EMPIAR-10028) | 0.4817 / 0.4817 | 0.4825 | 2.979 -> 2.976 Å | 1,186 -> 1,388 s |
| tri-snRNP 138,899 (EMPIAR-10073) | 0.2937 / 0.2936 | 0.3048 | 3.631 -> 3.590 Å | 1,908 -> 2,524 s |

A second soft iteration: -0.0006 to +0.0027 more. Simulated sets (two seeds), FSC with the truth at 4 - 3.4 Å: 0.9933
-> 0.9933, 0.9834 -> 0.9839, 0.9387 -> 0.9414, 0.9823 -> 0.9822.

`particle_weights` (commit cd598cfbe; the same start, one shared mask): beta-gal 4,452 particles 0.5541 -> 0.5577
(the same weights given to random particles 0.5516), 78 -> 93 s; apoferritin EMPIAR-10216, 15,514 particles (O, PDB
7A4M, 2.4 - 1.9 Å) 0.7011 -> 0.7060 (random particles 0.6907), FSC 0.143 1.940 -> 1.931 Å, 287 -> 436 s.

`ewald` (commit f502e05a7): beta-gal 5,143 particles (D2), Refine3D without correction 2.874 Å / 0.645; `ewald` both
(chose -1, 9 s more) 2.855 Å / 0.653; -1 in every iteration 0.654.

## CTF refinement

MAVS filaments (EMPIAR-10031, commit b383d409c): a CTF refinement of a 4.38 Å refinement, followed by another
refinement, gave 4.14 Å.

Held-out optics test (commit a071625f1; CtfRefine, then Reconstruct at the same poses; map-model FSC mean in the band):

| Data set | Gain of the fit (z) | Effect of applying |
|---|---|---|
| TMV, first round | 0.069 % in the sample, 0.059 % held out (z 5.9) | PDB 6SAE, 2.3 - 2.0 Å: 0.289 -> 0.306 |
| beta-gal, second round | 0.051 % (z 6.5) | 6CVM 3.5 - 2.8 Å: 0.5904 -> 0.5911 |
| CB1, second round | 0.045 % (z 8.9) | 6N4B 4.5 - 3.6 Å: 0.407 -> 0.411 |
| HCN1, second round | 0.099 % (z 9.8) | 5U6O 4.5 - 3.6 Å: 0.587 -> 0.589 |

All four are below the 0.1 % of `optics_apply` threshold.

Ewald sign check of CtfRefine (commit f502e05a7): beta-gal 5,143 particles: -1, the signs 3.3 standard errors apart,
4 s of a 24 s job; TMV 11,557 segments: +1, 8.6 errors apart, 5 s of 41 s.

## Particle polishing

Speed (commit 9f05ac643): beta-gal 24 movies, 4,604 particles, one RTX A5000: 97 / 105 / 122 s; GLP-1R (EMPIAR-10673)
223 movies, 29,614 particles, one RTX PRO 4500 Blackwell: 353 / 359 / 365 s.

Reference bias (commit 96d554c4b): on EMPIAR-10204, scored on shells the track fit did not use, polishing gained 0.027
in map-model FSC.

`joint_rounds` (commit 7a56ad8a6): T20S map-model mean FSC 0.8546 -> 0.8583 against alternation; beta-gal 0.7383 -
0.7415 against 0.7411.

`defocus_frames` plane (commit c3316458e; Polish with `warp` and `joint_rounds` 2, then Refine3D from the same poses):

| Data set | Halves' fitted changes, r | Map-model off / plane | Polish time off / plane |
|---|---|---|---|
| apoferritin EMPIAR-10216, 15,514 particles (PDB 7A4M, 2.2 - 2.0 Å) | 0.90 over 27 micrographs | 0.7475 / 0.7468 | 1,147 / 1,396 s |
| beta-gal EMPIAR-10204, 79,066 particles (6CVM, 2.8 - 2.6 Å) | 0.93 over 113 micrographs | 0.6346 / 0.6346 | 2,138 / 2,600 s |

`motion` bayesian (commit 0eef4ae0c): beta-gal tutorial data (24 movies, 5,126 particles, one RTX PRO 6000), Refine3D
after Polish, map-model mean FSC 4 - 2.95 Å against 6CVM: tracks 0.7212 (Polish 22 s), bayesian 0.7231 (47 s).

## SubParticles: localized reconstruction (commit fa80cc764)

EMPIAR-10455 hexon 1 (1200 px at 1.31 Å, imported RELION I1 poses, EMD-8471 binned 2), 3,000 particles -> 180,000
sub-particles in a 192-pixel box, one RTX 5090; corrected masked FSC 0.143.

| Arm | Resolution |
|---|---|
| subtracted, height correction +1 | 3.87 Å |
| subtracted, no height correction | 4.12 Å |
| subtracted, height correction -1 | 4.49 Å |
| not subtracted, +1 | 3.87 Å |
| Refine3D C1 of the +1 sub-particles, 8 iterations | 3.65 Å |

Each SubParticles job took 108 - 136 s.

## Sieve (commit 689028581)

Each set refined by the same Refine3D from the input's poses and half maps; map-model FSC mean in the top band.

| Data set | Arm | Particles | FSC 0.143 | Map-model |
|---|---|---|---|---|
| beta-gal 30k | all | 30,000 | 2.775 Å | 0.739 |
| | Sieve | 18,424 | 2.745 Å | 0.749 |
| | random | 18,424 | 2.842 Å | 0.680 |
| | Sieve, `choose` smallest | 11,314 | 2.810 Å | 0.728 |
| CB1 91k (EMPIAR-10288) | all | 91,000 | 4.171 Å | 0.375 |
| | Sieve | 40,370 | 4.175 Å | 0.372 |
| | Sieve, `keep_views` | 29,362 | 4.165 Å | 0.381 |
| | random | 40,370 / 29,362 | 4.338 / 4.468 Å | 0.292 / 0.239 |

## Movies to a map: times of the measured default route

Derived from the wall times of records/benchmarks/auto-chain.md (section 3: the shared stages, route A and route B2,
the route with the Sieve): beta-gal 211 + 477 + 372 = 1,060 s (18 min), T20S 475 + 417 + 268 = 1,160 s (19 min),
EMPIAR-10028 884 + 1,263 + 542 = 2,689 s (45 min), EMPIAR-10345 836 + 520 + 225 = 1,581 s (26 min), EMPIAR-10444
851 + 1,735 + 1,500 = 4,086 s (68 min). One RTX A5000 per set.

## Ab initio: the symmetry fallback (development notes of commit 181a1f249)

EMPIAR panel copies, InitialModel from the 2D selection of the Live rule, then Refine3D from its map; map-model FSC 0.5
against the deposited model (Å), reported resolution first; InitialModel times on one RTX PRO 4000 Blackwell.

| Set | Without the fallback | With the fallback (held-out particles choose, three fallback starts) | InitialModel time |
|---|---|---|---|
| EMPIAR-10444 (CALHM1, C8) | wrong in 5 of 5 runs (3.43 - 3.54 / 21.2 - 22.0) | 3.29 / 7.06, 3.29 / 7.75, 3.35 / 7.63 (right fold 3 of 3) | 103 - 131 s / 277 - 302 s (2.5 times) |
| INX-6 (C8, 82k particles) | correct 3 of 3 (3.667 / 3.674 / 3.650 at 3.56) | correct 3 of 3 (3.670 / 3.685 / 3.685 at 3.56) | 130 - 165 s / 175 - 194 s |
| EMPIAR-10097 (C3) | correct | the fallback did not trigger (margin +0.16) | unchanged |

EMPIAR-10671 (CGRP receptor, C1): Refine3D from a map made at the deposited particles' deposited poses 6.23 / 8.09 Å.

## Import of micrographs with a CTF file

RELION 5 tutorial, 24 beta-gal micrographs (0.885 Å/px; commit 276050fce): CTF fitted here against CTFFIND 4, median
|defocus difference| 8 Å (max 44); against cryoSPARC Patch CTF 7 Å (max 19); import with cryoSPARC's CTF 7 s.

TIFF row order (commit e0499390c; RELION 5.0.1, CTFFIND 4.1.13): the same rows written as .mrc and .tif gave CTFFIND
angles -51.8 / +51.0° (defoci within 2 Å); RELION's particles from the .tif matched the mirrored rows (30 of 30).

## Phase-plate CTF fits

Synthetic, 40 micrographs (0.3 - 1.5 µm, shifts 0 - 120°, Cs 0.01 / 2.7 mm), commit 38967b955 (RTX 5090): with the
phase fitted none failed; without it 23 of the 32 with a shift failed and the other 9 were 280 - 1,130 Å off. Commit
4aa721010 (RTX PRO 4000): none failed, |defocus error| at most 22 Å, phase error at most 2.3° (modulo 180°).

EMPIAR-10269 (235 Volta phase-plate micrographs): commit 0bebf20cb (RTX 5090), without a phase shift 126 fits failed
at amplitude contrast 0.7 and 80 at 0.95, the fits that held 5.27 Å (median); commit 4aa721010 (RTX PRO 4000), the
range folded at 180°: without the fold 10 fits that held sat at 180°; 3.0 / 3.5 / 3.2 s per micrograph. The shipped
fit (17 failed, 3.60 Å) is in records/benchmarks/phase-contrast-plate-fits.md.

## Several GPUs per movie job (commit 9797732fd)

192 EMPIAR-10204 movies (49 frames), MotionCtf + Pick + Extract, 4 x RTX PRO 4500 Blackwell: one GPU 363 / 373 s, two
GPUs 220 s, four GPUs 160 / 150 / 148 s; every run matched the one-GPU reference on 192 of 192 micrographs (data
arrays, defocus, picks, 15,140 particles).

## Gain reference: defects, fixed pattern, no gain

Defects (commit 2b2d31f2b): EMPIAR-10025 K2 gain (7676 x 7420) 0 defect pixels, RELION 3 beta-gal tutorial gain 7,
EMPIAR-10288 gain 235 (0.002 %).

Fixed pattern (commit be0b070eb; % rms at the micrographs' pixel, as read / with the data set's gain): RELION beta-gal
tutorial (K2 counting, 24 movies) 6.7 / 1.95. EPU gain files of K3 sessions against their movies:
records/benchmarks/gain-estimate.md.

Gain "none" (commit d80f0f312): one synthetic 40-frame 4096 x 4096 movie on 4 CPU threads, orientation search 165 s,
its motion correction 43 s; the fixed-pattern check 0.04 s per movie plus about 10 s per evaluation with a gain (8
evaluations per 200 movies).

## Refit CTF only (commit f257866c8)

20 EMPIAR-10288 micrographs (0.86 Å/px, 40 frames, defocus 1.7 - 2.8 µm, RTX 5090). A MotionCtf of the movies (1.44 s
per movie) and its refit: mean defocus |change| median 18 Å, max 40 Å; fit 3.49 vs 3.50 Å; exposure ratio 1.000;
water-ring index x 0.947 (r 0.981); 0.45 s per micrograph.

## Denoise

Held-out gain at 3 Å, the shipped general network as it is against the best Gaussian low-pass (commit 888215a83;
training/denoise/denoise_bench.py; 40 movies per set, T20S 20, the last 6 micrographs scored): beta-gal 9.83 / 8.87 dB, T20S
10.34 / 9.67, CB1 (EMPIAR-10288) 10.29 / 9.78, GLP-1R (EMPIAR-10673) 9.58 / 9.01, MAVS (EMPIAR-10031) 9.72 / 8.99.

Denoising on the dashboard's CPU (commit d3f3a1d04): 4092 x 5760 at 0.83 Å, 32-core workstation, 2.8 - 3.3 s per
micrograph at 8 threads, 4.1 - 4.5 s at 4.

## TemplateMatch: false-discovery rate and membranes

Commit 8147a909b: on a small protein's real micrographs the picks kept at 5 % behaved as 40 - 47 % particles in
planted-particle mixtures; on the EMPIAR-11544 lamellae the rate of 5 % added 2,830 picks, of which about 300 are
deposited peaks. The lamella and beta-gal comparisons at the shipped code:
records/benchmarks/templatematch-measurements.md.

Membrane-constrained search (commit 9f81139d5; a 1,024 x 1,024 px micrograph at 2 Å, 6 Å search; the test
tests/test_tm2d.py::test_membrane_constrained_search_finds_what_the_whole_grid_misses): the whole grid's threshold 6.4,
the constrained one about 5.1; six particles at z 5.2 - 6.6 all found above it.

## 2D classification: search settings and particle size

Synthetic off-centre particles (35 Å off, mask 180 Å, K 3; commit 14f769bf3): the defaults moved them a median 26 Å in
one iteration and 34 Å in two. `trans_far_a` ring: iterations 1.5 - 2 times as long (commit fb4632958).
`march_margin` 10: GPU time of the iterations 2.3 - 4.8 times; `hard_pose`: 4.8 s against 10.2 s (commit 1680aa77b;
4,090 particles at 128 px, K 50).

Particle size from a Select of 2D classes (commit bb887a6cb): beta-gal 166 Å.

## Picking: noise copies, LoG, Learned picking

Noise-copy flag (commit 66c06e704; 4 copies): none of the micrographs of beta-gal, T20S, EMPIAR-10005, -10017, -10081
and -10345 flagged; about 80 % of noise micrographs (1 - 1/5).

LoG against the automatic blob, held out, AP / recall at 1.5 x the truth count (commit 4f02a203d): our own set .40 /
.67 vs .51 / .64, beta-gal .58 / .90 vs .50 / .79, HCN1 .49 / .86 vs .42 / .75, EMPIAR-10345 .27 / .55 vs .37 / .64.

Learned picking trained on 1000 picks against Topaz trained on the same picks, held out (commit dbd1fd763; recall in
good 2D classes / purity): beta-gal .89 / .81 vs .73 / .50; HCN1 .89 / .66 vs .87 / .53; one of our own sets .71 / .38 vs
.69 / .26; EMPIAR-10345 .79 / .81 vs .59 / .57.

Retraining from a 2D selection, round 1 from 200 positives (commit 8a557193d; scripts/picking/trained_arms.py): AP
+0.055 (our own set), +0.047 (EMPIAR-10345), +0.053 (EMPIAR-10017), +0.012 (beta-gal), +0.143 (HCN1); later rounds
lose. Through the job (commit 26e40105e; AP on held-out micrographs, HCN1 / EMPIAR-10017 / our own set): round 1 0.814 /
0.802 / 0.738, fine-tuning the previous network instead 0.806 / 0.755 / 0.734.

## Ab initio: starts

PfCRT with a Fab in a nanodisc (EMPIAR-10330, 16,905 particles; commit 0d00a4bd6; Refine3D from each start, map-model
FSC 0.5 against 6UKJ): start from 2D classes 8.87 Å (wrong map), particle start 3.74 / 3.74 / 3.74 Å (three seeds).

`start_check` (commit 90e63580a): EMPIAR-10028 seeds 0 / 1 4.58 / 4.58 Å (26.1 / 43.2 without), EMPIAR-10216 seed 0
2.12 Å (25.5 without), seed 1 25.7 Å on a fit tie (0.3005 / 0.2997).

## Refine3D: presets, defaults and the membrane check

Presets (commit 48adc0c5e; RTX PRO 4000, same start per data set, map-model band mean, one fit, one mask): High
resolution before -> with the three steps / Membrane or flexible before -> with: HCN1 0.610 -> 0.637 / 0.700 -> 0.710
(Standard 0.525); CB1 0.581 -> 0.592 / 0.627 -> 0.635 (0.482); beta-gal 0.550 -> 0.558 / 0.548 -> 0.555 (0.521); T20S
0.644 -> 0.656 / 0.646 -> 0.657 (0.614); INX-6 0.497 -> 0.498 / 0.495 -> 0.498 (0.469). High resolution 1.6 - 1.9
times, Membrane or flexible 2.2 - 3.7 times the time of Standard. `pose_fine` 2: CB1 +0.023 / +0.011, lower on HCN1,
1.5 - 2.8 times the time.

`local_reg` and `membrane` auto (commit 7b86d1e2f; fixed start, docked model, pad 2, RTX PRO 4000 Blackwell; map-model
band mean / s):

| Data set | Before | + `local_reg` | `membrane` auto (the default) | `membrane` on |
|---|---|---|---|---|
| HCN1 | 0.525 / 71 | 0.641 / 74 | 0.669 / 103 | 0.682 / 134 |
| CB1 | 0.481 / 98 | 0.579 / 102 | 0.590 / 192 | 0.597 / 229 |
| beta-gal | 0.521 / 21 | 0.529 / 24 | 0.529 / 26 | 0.529 / 30 |
| T20S | 0.614 / 50 | 0.624 / 55 | 0.624 / 57 | 0.627 / 68 |
| INX-6 | 0.470 / 141 | 0.474 / 143 | 0.475 / 192 | 0.473 / 194 |

High resolution: HCN1 0.682 (`membrane` off) -> 0.699 (auto), Membrane or flexible 0.711; CB1 0.613 -> 0.618, Membrane
or flexible 0.634. Detection: HCN1 27.5 % at 5.5 Å, CB1 29.9 % at 5.6 Å, INX-6 30.3 % at 5.4 Å detected; beta-gal 2.6 %
at 4.6 Å, T20S 0.0 % at 5.0 Å not (soluble maps at most 16.4 % at every iteration to 3 Å).

Half-map against map-model FSC (commit b42bb4946): HCN1 0.072 -> 0.216 against 0.476 -> 0.595 on the model; pad 1 on a
busy GPU costs 0.004 - 0.013 on the model.

Pure-noise images, pad 1 against pad 2 (commit 038ca835f; 3,000 images, box 64, a 15 Å start, seeds 0 - 19): pad 1
8 of 20 finer than 14 Å; pad 2 none (14.75 - 16.12 Å).

`drop_frac` 0.1 against 0 (commit 55b4badee): INX-6 3.61 Å either way, beta-gal 2.87 Å.

Inverted contrast (commit 43db27b52): AAV2 (EMPIAR-10202), deposited poses, Reconstruct 2.83 Å with the wrong contrast,
2.09 Å with the right one; Refine3D High resolution 19.1 Å -> 2.22 Å.

Anisotropy on a tilted collection (commit c318ea73d): right maps of EMPIAR-10097 (42° tilt) read 1.29 - 2.96, no tilted
wrong map reached 2.5.

## Refine3D: limits, masks and search options

`limit_tilt_deg` on beta-gal (RELION 5 tutorial, 4,452 particles, D2, from the ab initio poses, RTX PRO 4000): commit
c15e77a3f, limit 30: 595 starts (13.4 %) moved in, 3.144 Å against 3.125 Å (interpolated); limit -40: 77 % moved in,
3.523 Å. Commit 9735b2dcc (defaults, moved starts searched again): none 2.963 Å, map-model 6CVM 4 - 3 Å 0.726; 30
3.010 Å, 0.704. Synthetic noise top views: 157 of 900 in top views without, 0 with, map cc to truth 0.9846 -> 0.9852.

`mask_tighten` (commit 4943d8170; map-model band mean, defaults / Membrane or flexible): HCN1 off 0.5227 / 0.6680,
edges 0.5296 / 0.6691, peak 0.5242 / 0.6732, peak_edges 0.5360 / 0.6755; CB1-Gi off 0.2856 / 0.4256, edges 0.2900 /
0.4291, peak 0.2890 / 0.4267, peak_edges 0.2973 / 0.4202; beta-gal off 0.6126 / 0.6370, edges 0.6137 / 0.6362, peak
0.6116 / 0.6370, peak_edges 0.6140 / 0.6360; repeated runs differed by at most 0.0031. peak_edges with Membrane or
flexible on CB1: mask 0.85 -> 0.29 million Å³, 4.3 % of 6N4B's atoms outside, reported 3.64 -> 3.49 Å while the map
lost 0.0054.

`subpixel` (commit 1e59959d1): beta-gal 4,139 particles, box 240: 3.030 -> 3.014 Å, same time.

`global_method` beam, named "bounded" at the time (commits e3b6729da and dce133546; from a map, `global_iters` 10,
map-model FSC 4.5 - 3.6 Å): CB1 0.610 against grid 0.579 and no global search 0.596; HCN1 0.629 against 0.642 and
0.654; beta-gal 0.491 against 0.453 and 0.490.

`anneal_iters`, first version (commit eb2a9eab5; RTX PRO 4000): 1.2 - 2.3 times the time on HCN1, CB1 and beta-gal;
the map-model values of the option's final form are in records/benchmarks/refine3d-runs.md.

`active_set` (commit 474c7aca4; CB1 40,000 particles, RTX 5090): from a map 0.536 either way; from refined poses 0.561
against 0.563.

`min_step_deg` (commit 282281006): apoferritin, High resolution, 0.5° 1.945 Å (216 s), 0.25° 1.940 Å (350 s), 0.125°
1.942 Å; pose posterior sd at 0.5° 0.29 steps; beta-gal 0.52 steps. Map-model values:
records/benchmarks/refine3d-runs.md.

## Gains by step (commit 3c938a6e5)

RTX 5090. Beta-gal (EMPIAR-10204 copy, 4,604 particles, D2; 3.58 - 2.86 Å, model 6CVM), corrections first: CTF +0.053
± 0.008 (map-model +0.055), polishing +0.029 ± 0.003 (+0.027), realignment +0.007 ± 0.003 (+0.006); sum +0.089 ±
0.009, own half maps +0.100 (residual +0.011). T20S (EMPIAR-10025 copy, 10,059 particles, D7; 3.43 - 2.75 Å, model
6BDF): CTF +0.171 ± 0.013, polishing +0.068 ± 0.006, realignment +0.013 ± 0.005.

## LocalRefine, Subtract, Reconstruct options

LocalRefine `local_reg_choose` held out against no local regularisation (commit 677183045; three random half splits):
HCN1 cytoplasmic domain +0.034, CB1 receptor +0.011, beta-gal half +0.007, ribosome small subunit +0.014.

LocalRefine High resolution (commit d13d83076; map-model FSC mean in focus mask x model mask): HCN1 Standard 0.413
(70 s) -> High resolution 0.476 (98 s); CB1 0.434 -> 0.482; beta-gal half 0.495 (74 s) -> 0.543 (111 s).

LocalRefine soft final iteration (commit 8819bb88d; map-model in the region, without -> with): Standard HCN1 0.4128 ->
0.4142, CB1 0.4339 -> 0.4334, beta-gal half 0.4948 -> 0.5021; High resolution 0.4765 -> 0.4714, 0.4818 -> 0.4824,
0.5431 -> 0.5483. Reconstruct `soft_final` at the poses of a standard Refine3D: beta-gal 0.5208 -> 0.5327, T20S 0.6138
-> 0.6225, HCN1 0.5250 -> 0.5329, CB1 0.4817 -> 0.4822, INX-6 0.4694 -> 0.4679; +6 to +71 s.

Subtract (commit 11019a476; a membrane complex in a micelle, 91k particles, RTX 5090): Refine3D after removing the
micelle, half-map 3.54 against 3.64 Å; map-model FSC 4.5 - 3.6 Å 0.661 against 0.662 (protein), 0.353 against 0.388
(receptor).

## Preferred orientation (simulated; scripts/preferred_orientation_eval.py)

Box 64 at 3 Å, 80 % of 6,000 particles within 12° of one view, fixed poses. Commit 00ecb51f5 (recon pref): map
correlation with the truth, all 6,000 0.958, RebalanceViews p85 (1,179) 0.938, 1,179 random 0.872, Reconstruct
reweight 0.5 / 1 0.951 / 0.947. Commit 00fa6471d (re-measured on main): cFAR of all 6,000 0.600, reweighted 0.591 /
0.585; the 1,179-particle maps' cFAR not measured. Commit 092e826fd (refine pref): `anti_trap` 0.5 / 1, particles more
than 10° off 0.22 % -> 6.0 / 9.7 %. A rerun of `scripts/preferred_orientation_eval.py refine ROOT pref base: at:anti_trap=0.5` on 2026-12-21
did not reproduce it (0.0 % -> 0.02 %); the guides no longer quote these values.

POCS on a 30° missing cone (commit 00fa6471d, recon cone): half maps as they are 10.57 Å (FSC 0.5 with the truth);
POCS 50 iterations 10.93 Å with the half maps' FSC crossing at 8.14 Å (10.29 Å before); 200 iterations 6.45 Å.

## Modes3D downstream check (simulated; scripts/modecheck_eval.py)

From the docstring of celeris/modecheck.py (commit db314fe97; blob particle, box 64, 60 micrographs, 20,000 particles,
3 seeds each, version 0.4.1): motion clear 3 / 3; envelope (B up to 2000 Å²) "tracks defocus" 3 / 3, |r| 0.78 - 0.83
(B up to 5000 Å²: |r| 0.96); top-view density "tracks the viewing direction" 3 / 3, 71 - 72 %, and the two
signal-free modes (sd 2.4 % of the mean) flagged with it in 3 / 3 (25 - 28 %); motion + envelope (B 5000) motion
clear, envelope flagged 3 / 3 (|r| 0.95); motion + top-view density motion clear, density flagged 3 / 3 (71 - 73 %);
scrambled metadata (27,000 modes) 1 flagged. One RTX 4500 Ada; the scrambled sets on one RTX A5000.

## TemplateMatch omit composite (commit 42aeff6f6)

Beta-galactosidase: the omit templates' leak (template_leak) 0.18 - 0.28 of the full template's; the composite's
regional mask-corrected resolution 2.75 Å against 2.95 Å for the whole map.

## ParticleCurve: fixed poses against refined subsets (commit e5d4be08e, code comment in celeris/particlecurve.py)

`refine_subsets`: beta-gal (5,143 particles) 250 particles 3.82 Å at fixed poses, 4.09 Å refined, B 115 ± 3 against
98 ± 3 Å²; HCN1 (39,352) 5,465 particles 5.85 against 6.68 Å, 10,553 particles 4.66 against 5.97 Å, B 233 ± 25
against 221 ± 37 Å².

## CTF-fit limit on a tilted collection (commits 3a1c5fd4b and be2f0532d)

EMPIAR-10097 (40° tilted grids, 100 micrographs). Commit 3a1c5fd4b: the default CTF-fit limit (8 Å) left out all 100
micrographs; a global CTF fit of a tilted micrograph cannot be finer than sqrt(lambda dz), and on 10097 fit /
sqrt(lambda dz) = 0.89 - 1.25 (median 0.99) on all 100; with the limit max(limit, 1.3 sqrt(lambda dz)) 97 of 100 were
kept. Commit be2f0532d (CTF-fit limit 10 Å, fits of 8 - 10 Å flagged): "An 8 A limit without the tilt floor leaves out
all 100 micrographs: the limit moved to 10 A (2 left out, 1 flagged; 8 A left out 3)."
