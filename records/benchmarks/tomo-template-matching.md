# 3D template matching in tomograms: engine, cascade and pytom-match-pick

Benchmark notes for TomoPick's template mode (`celeris/tomo_tm.py`, `tomo_pick.template_mode`).
Scripts: `scripts/tomo_tm_eval.py` (prep / ours / pytom / compare on one tomogram with annotations),
`scripts/tomo_pick_eval.py --modes template --search ...` (the TomoPick job on the RELION 5 HIV tutorial).

## Data and scoring

- **EMPIAR-10988** (S. pombe FIB lamellae, defocus only; DeePiCt's deposited IMOD tomograms, 13.48 Å voxels):
  TS_027 (500 x 928 x 960 voxels), 1,673 annotated cytosolic ribosomes (`TS_027_cyto_ribosomes.csv`). Template
  EMD-14408 (S. pombe 80S) resampled to the voxel size, low-passed to 2.5 voxels, made dark; mask diameter 280 Å;
  high-pass 560 Å; missing wedge from the .rawtlt (sign by the tomogram's power, `wedge_sign`), no CTF (the
  deposited tomograms' CTF handling is not documented). Null: the same tomogram with random phases (same amplitudes).
- Precision / recall / F1 by one-to-one matching within 70 Å (a quarter of the diameter) and 135 Å (DeePiCt's 10
  voxels); at the erfc cut-off (pytom-match-pick's statistic, 1 expected false pick) and the best over thresholds.
- **Search completeness** (`compare`): the share of one search's picks above its cut-off that another search also has
  within 20 Å. The floor is what two exhaustive searches on differently placed grids of the same density share.
- pytom-match-pick 0.14.0 (cupy 14.2, its own environment) on the same tomogram / template / mask files, the same
  tilt angles with `--per-tilt-weighting`, the same `--low-pass` / `--high-pass`; its score map is read with the same
  candidate extraction and its own sigma / search size for the erfc cut-off. Its angular grid (healpix + in-plane) has
  4,608 rotations at `--angular-search 15` (ours 4,392), 15,552 at 10 (ours 14,868).

## Per-rotation cost of the exhaustive search

TS_027 at 20 Å (336 x 626 x 648; padded grid 360 x 672 x 672), batch 4, RTX PRO 6000 Max-Q, ms per rotation:

| stage | tomo_pick.match (before) | tomo_tm (zero-padded FFT along z + mul) | tomo_tm (GEMM along z + Triton mul) |
|---|---|---|---|
| templates (rotate, wedge, normalise) | | 0.15 | 0.13 |
| forward transform onto the grid | full rfftn of the padded template | 2.5 | 1.98 incl. the product |
| product with the tomogram spectrum | | 2.0 | (fused above) |
| inverse transform | | 4.5 | 4.5 |
| max / argmax / statistics | 5 torch passes | 0.8 (Triton) | 0.6-0.8 |
| total | 45 (197 s / 4,392) | 11.0 | 7.1 |

Batches of 16 / 32 rotations made the inverse transform slower per map (11.5 / 15.5 ms): MAX_BATCH 8. A Triton
kernel doing the z-stage DFT and the product in one pass (tl.dot, ieee) took 30 ms per rotation: dropped for cuBLAS.
A per-voxel z (max minus the mean over rotations, over their sd, as 2D template matching) was tried at 15°: best F1
0.04 (edges and empty voxels with a tiny spread over rotations dominate): not pursued.

## Results: EMPIAR-10988 TS_027

20 Å voxels (336 x 626 x 648), all on one RTX PRO 6000 Max-Q unless noted. F1 at the erfc cut-off / best F1 over
thresholds, match distance 135 Å (70 Å in brackets, best).

| search | rotations | time | picks at cut-off | F1 cut-off / best (best at 70 Å) |
|---|---|---|---|---|
| tomo_pick.match (before), 15° | 4,392 | 197 s | 1,573 | 0.727 / 0.730 (0.634) |
| exhaustive, 15° | 4,392 | 35 s | 1,573 | 0.727 / 0.730 (0.634) |
| cascade, 15° (sieve 25°) | | 21.8 s | 1,515 | 0.718 / 0.727 (0.625) |
| pytom-match-pick, 15° | 4,608 | 53 s (62 s wall) | 1,428 | 0.701 / 0.714 (0.617) |
| exhaustive, 10° | 14,868 | 129 s | 1,522 | 0.729 / 0.735 (0.640) |
| exhaustive, 10°, grid turned | 14,868 | | 1,508 | 0.724 / 0.738 (0.642) |
| cascade, 10° (sieve 15°) | | 38.9 s | 1,552 | 0.729 / 0.736 (0.635) |
| cascade, 10° (sieve 20°) | | 21.3 s | 1,533 | 0.723 / 0.731 (0.636) |
| pytom-match-pick, 10° (RTX PRO 4000) | 15,552 | 456 s | 1,356 | 0.693 / 0.719 (0.623) |
| exhaustive, 10° (RTX PRO 4000, 2 pieces) | 14,868 | 303 s (null tomogram) | | |
| cascade, 10° (RTX PRO 4000) | | 44 s (null tomogram) | | |
| **final code**: exhaustive, 15° | 4,392 | 32.4 s | 1,573 | 0.727 / 0.730 (0.634) |
| final: exhaustive, 10° | 14,868 | 105 s | 1,522 | 0.729 / 0.735 (0.640) |
| final: cascade, 15° (defaults: sieve 20.5° at 20 Å) | | 15.1 s | 1,517 | 0.720 / 0.726 (0.631) |
| final: cascade, 10° (defaults: sieve 20° at 20 Å) | | 17.4 s | 1,481 | 0.720 / 0.731 (0.636) |

The rows above "final code" were measured during development (24 sampled rotations for the statistic, grid_sample
rotations, uncropped templates); the scores of the exhaustive search did not change.

Search completeness at 10° (share of the exhaustive picks above its cut-off that the other search has within 20 Å):
the same exhaustive grid turned by a random rotation 0.94 (any candidate 0.97); cascade, sieve 15° 0.93 (0.94),
sieve 20° 0.90 (0.91). Two exhaustive grids of the same density already disagree on 6 % of the picks: the maxima of
noise near the cut-off.

13.48 Å voxels (500 x 928 x 960, the deposited tomogram), 7° (Crowther at the 33.7 Å low-pass: 6.9°):

| search | rotations | time | picks at cut-off | F1 cut-off / best (best at 70 Å) | completeness vs exhaustive |
|---|---|---|---|---|---|
| exhaustive | 43,784 | 1,196 s | 2,141 | 0.721 / 0.761 (0.659) | |
| cascade, sieve 14° at 20 Å | | 73.8 s | 2,077 | 0.717 / 0.748 (0.655) | 0.86 (any 0.88) |
| cascade, sieve 14° at 13.48 Å | | 182 s | 2,178 | 0.714 / 0.751 (0.654) | 0.91 (0.93) |
| cascade, sieve 10.5° at 20 Å | | 118 s | 2,099 | 0.715 / 0.749 (0.654) | 0.86 (0.89) |
| cascade, sieve 14° at 27 Å | | 42.6 s | 1,901 | 0.716 / 0.729 (0.639) | 0.75 (0.79) |
| pytom-match-pick, 7° | 50,544 | 2,012 s (2,061 s wall) | 1,705 | 0.752 / 0.753 (0.651) | |
| final: cascade, defaults (sieve 13.8° at 16.85 Å) | | 87.0 s | 2,103 | 0.723 / 0.751 (0.654) | |

The exhaustive picks the cascade (sieve at 20 Å) misses lie close to the cut-off (median 0.017 above it vs 0.072 for
the picks it finds), 36 % of them within 135 Å of an annotation (found ones 68 %); for 90 % the cascade has a candidate
22-87 Å away. The picks only the cascade has are as often annotated (31 %). The sieve z of the cascade's picks (sieve
at 13.48 Å) is >= 6.4 (1st percentile 7.0): sites from z 5 lose none.

At the erfc cut-off pytom-match-pick keeps fewer picks (1,705, recall 0.76, precision 0.75) than Celeris (2,141,
recall 0.82, precision 0.64): both cut at the same z (7.46 and 7.43 sigma), but the scores differ in scale (pytom's
sigma 0.049, ours 0.040) and Celeris' tail above that z is longer; Celeris' best threshold here is z 7.8. By the best
threshold the exhaustive search leads (0.761 vs 0.753) and the cascade with its default sieve is level (0.751; at
70 Å 0.654 vs 0.651) at 1/23 of pytom-match-pick's time (87 s vs 2,012 s).

Null (the phase-randomised tomogram, 1 expected false pick): exhaustive 10° 0, cascade 10° 0, pytom-match-pick 10° 0
picks above the respective cut-offs (at 20 Å); cascade 7° at 13.48 Å 0 (TS_027) and 0 (TS_026). The cut-off is conservative here rather than calibrated to 1.

## Results: RELION 5 HIV tutorial (TomoPick job)

`scripts/tomo_pick_eval.py --modes template --diameter 200 --lowpass 25 --search ... --step ...`: our 10 Å WBP
tomograms of the 5 tilt series, Reconstruct/job014 (C6) as the template, best F1 per tomogram against RELION's
refined, de-duplicated particles (Select/job016) within 30 Å (precision is a lower bound: the refined set holds only
part of each lattice). One RTX 4500 Ada (24 GB), times for all 5 tomograms:

| search | step | time | best F1 per tomogram (TS_01, 03, 43, 45, 54) |
|---|---|---|---|
| tomo_pick.match (before) | 15° (732 rotations) | 251 s | 0.502 0.402 0.476 0.391 0.263 |
| exhaustive | 15° | 87 s | the same |
| cascade (falls back to exhaustive: a sieve would save little) | 15° | 94 s | the same |
| cascade, old defaults (sieve 30° at 14.3 Å: below the 25 Å band's Nyquist) | 15° | 153 s | 0.417 0.273 0.392 0.319 0.175 |
| exhaustive | 10° | 228 s | 0.524 0.431 0.498 0.406 0.290 |
| cascade | 10° | 179 s | 0.524 0.435 0.502 0.409 0.289 |
| exhaustive | 7° (7,578 rotations) | 651 s | 0.528 0.436 0.501 0.414 0.289 |
| cascade, automatic step | 7.2° | 228 s | 0.531 0.444 0.507 0.419 0.296 |

The HIV lattice is dense (28k-50k sites per tomogram): the local refinement is most of the cascade's time here
(22-40 s of 32-56 s per tomogram), unlike the ribosomes (sieve-bound).

## The cascade's site cap (max_sites 50,000)

`cascade` refines at most `max_sites` (50,000) sieve maxima above `site_z` (5 sieve sigmas), best first. An
EMPIAR-11983 TomoPick (10 Å tomograms, 5.1° step, sieve 14,292 rotations at 10.2°, `min_distance_a` 150 Å) reached
exactly 50,000 sites on every tomogram, which raised the question whether sites that would become picks are cut.
Measured on EMPIAR-10988 (13.48 Å, 280 Å mask, cascade defaults otherwise) by one cascade with a cap of 400,000 and every
smaller cap read from it (sites are taken best first and refined independently, so cap N = the first N sites; scratch
script `sites_cap.py`; a workstation's RTX PRO 4000 Blackwell). Picks = candidates above the erfc cut-off; recall / precision
against the annotated ribosomes within 70 / 135 Å.

| tomogram, min distance, step | sites above z 5 | weakest site z at cap 10k / 25k / 50k | picks at cap 10k / 25k / 50k / all | site rank of the last pick | sieve z of the weakest pick | recall 70 / 135 Å |
|---|---|---|---|---|---|---|
| TS_027, 224 Å (0.8 x D, the default), 7° | 27,247 | 5.99 / 5.10 / - | 1,936 at every cap | 4,858 | 6.52 | 0.684 |
| TS_026 (1,000 slices), 224 Å, 7° | 42,560 | 5.88 / 5.26 / - | 2,060 at every cap | 5,835 | 6.54 | 0.675 |
| TS_027, 150 Å, 7° | 47,035 | 6.19 / 5.55 / - | 2,083 at every cap | 6,785 | 6.44 | 0.697 |
| TS_026, 150 Å, 7° | 61,628 | 6.40 / 5.52 / 5.10 | 2,815 at every cap | 8,870 | 6.54 | 0.711 / 0.860 |
| TS_027, 150 Å, 5.1° (sieve 10.2°, 14,292 rotations) | 51,836 | 6.29 / 5.65 / 5.03 | 1,899 at every cap | 6,037 | 6.62 | 0.683 / 0.794 |

The cap binds on dense settings (61,628 and 51,836 sites), but no pick came from a site ranked beyond 8,870: the
sites the cap drops lie at 5.0-5.1 sieve sigmas, 1.4 sigmas below the weakest pick's sieve score (6.44-6.62), and
the picks, recall and precision are the same at caps of 10,000, 50,000 and none. A higher cap only costs time
(local refinement ~0.65 ms per site at 7° and 27 local rotations here; the EMPIAR-11983 run spent 128 of 284 s per
tomogram refining its 50,000 sites); a lower cap would save time but was not tested on EMPIAR-11983 itself, so the
default stays. The cascade's log line now says when the cap is reached and the weakest site's sieve z
("50000 sites (the max_sites cap; the weakest 5.4 sieve sigmas)"), and TomoPick's `score_stats` keep `sites_capped` /
`site_min_z`: a weakest site within ~1 sigma of the picks' sieve scores would mean the cap cuts real sites.

## Denoised and SIRT-weighted tomograms

TomoPick `tomogram` searches the copies of a Denoise (denoised) or TomoDewedge (wedge_filled) job instead of the
reconstructed tomograms, and TomoReconstruct `weighting` sirt_like filters the tilts as `sirt_iterations` SIRT
iterations would. In both the noise is correlated over many voxels, so the erfc cut-off, which counts every voxel and
rotation as an independent trial, is far too high. `cutoff` null (`tomo_pick.null_cutoff`) runs the same search on a
phase-randomised copy of the tomogram (`phase_random`: the same amplitudes, no particles), fits an exponential tail to
its 20 highest peaks and puts the cut-off where about `fp_ratio` of them would pass; `cutoff` auto uses it on copies
and sirt_like tomograms, and since 2026-11-12 also on raw ones in place of the erfc cut-off (next section).

Data: EMPIAR-10988 TS_026 and TS_027 reconstructed in a Celeris project (13.48 Å voxels, 3000 Å slab, `ctf` none, dose
weighted), DeePiCt's cytosolic ribosomes carried into these tomograms by registering the deposited ones (TS_026: 838,
TS_027: 1,556 of 1,673 inside; normalised cross-correlation 0.14 / 0.16), EMD-14408 as template, diameter 280 Å,
matching at 20 Å voxels (`pick_apix`), cascade at 10°, `fp_ratio` 1, one-to-one matches within 135 Å. Denoised = a
Denoise job on the half tomograms (held-out gain 4.7 dB). TS_027's alignment in this project is poorly determined (its
landmarks' halves 15 Å apart), and every arm scores low there. RTX 5090, shared.

TomoPick jobs (end to end; picks, precision / recall / F1 at the cut-off, best F1 over thresholds; picks of a
`null_tomogram` control run with the same rule):

| tomogram, cut-off | TS_026 | best | TS_027 | best | control TS_026 / TS_027 | time, both |
|---|---|---|---|---|---|---|
| raw (ramp), erfc (default) | 445, 0.54 / 0.29 / 0.38 | 0.589 | 33, 0.33 / 0.01 / 0.01 | 0.370 | - | 21 s |
| raw (ramp), null | 757, 0.55 / 0.49 / 0.52 | 0.589 | 89, 0.48 / 0.03 / 0.05 | 0.370 | 0 / 1 | 33 s |
| denoised, erfc | 30, 0.37 / 0.01 / 0.03 | 0.629 | 0 | 0.434 | - | 16 s |
| denoised, null (auto) | 605, 0.70 / 0.51 / 0.59 | 0.629 | 166, 0.70 / 0.08 / 0.14 | 0.434 | 1 / 0 | 30 s |
| sirt_like 10, null (auto) | 1,218, 0.53 / 0.78 / 0.63 | 0.649 | 150, 0.57 / 0.06 / 0.10 | 0.448 | 2 / 2 | 31 s |

The null cut-off on TS_026 lay at 6.68 (raw), 6.14 (denoised) and 5.47 (sirt_like) standard deviations of the real
search, against 7.02 for erfc; an erfc rule reaches these with 8.2e10, 2.4e9 and 4.5e7 trials of the 8.9e11 searched.
On TS_027 the best thresholds lie well below the null cut-offs (scores 0.368 against 0.429 raw, 0.470 against 0.540
denoised, 0.459 against 0.526 sirt_like).

The same comparison with this benchmark's script (`scripts/tomo_tm_eval.py`: wedge on the template, no CTF, candidate
spacing 0.5 x the diameter; F1 at the erfc / null cut-off, best over thresholds), with sirt_like at 5, 10 and 20
iterations:

| tomogram | TS_026 erfc | TS_026 null | TS_026 best | TS_027 erfc | TS_027 null | TS_027 best |
|---|---|---|---|---|---|---|
| ramp | 0.483 (910) | 0.520 (1,661) | 0.531 | 0.043 (88) | 0.132 (235) | 0.401 |
| sirt_like 5 | 0 (0) | 0.613 (1,073) | 0.617 | 0 (0) | 0.160 (261) | 0.278 |
| sirt_like 10 | 0.002 (13) | 0.558 (1,791) | 0.611 | 0 (0) | 0.092 (158) | 0.403 |
| sirt_like 20 | 0.065 (91) | 0.599 (1,307) | 0.609 | 0 (3) | 0.147 (232) | 0.467 |
| denoised | 0.054 (48) | 0.597 (1,378) | 0.635 | 0 (0) | 0.131 (159) | 0.450 |

On phase-randomised tomograms no pick passed the erfc cut-off in any arm. The null cut-off from the cascade (which
reports only maxima of sites above `site_z` on its sieve) was checked against an exhaustive search of the same
phase-randomised tomograms: the cascade found 75 % of the exhaustive search's peaks above 5.25 standard deviations
on the ramp tomogram (985 of 1,317) and 94 % on sirt_like 20 (15 of 16), and the cut-offs agreed within 0.17 standard
deviations (exhaustive / cascade: ramp 6.42 / 6.37, sirt_like 20 5.56 / 5.73, denoised 5.63 / 5.63). The first
estimator (the erfc rule with the trials implied by the 20th null peak) gave F1 scores on TS_026 within 0.04 of
these but kept 0-1 picks on correlated synthetic noise where 4 were asked for; the exponential tail keeps 3-7
(tests/test_tomo_pick_null.py).

SIRT-like weighting against SIRT itself (`scripts/sirt_eval.py`: a 40 x 128 x 128 phantom at 10 Å, tilts ±60° in 3°
steps, SIRT with ASTRA's normalisation from zero; gain of each one-pass tomogram relative to SIRT's in six bands from
400 to 25 Å, given as largest / smallest, and the correlation with SIRT's tomogram):

| iterations | sirt_like spread, cc | ramp spread, cc | none spread, cc |
|---|---|---|---|
| 2 | 1.15, 0.984 | 1.91, 0.941 | 1.27, 0.969 |
| 5 | 1.30, 0.948 | 1.88, 0.954 | 1.82, 0.889 |
| 10 | 1.33, 0.940 | 1.62, 0.951 | 2.52, 0.826 |
| 20 | 1.28, 0.939 | 1.26, 0.945 | 3.67, 0.779 |

sirt_like follows SIRT's transfer more closely than the ramp up to 10 iterations and as closely at 20; its lowest
band (400-252 Å) is 15-25 % above SIRT's and its highest (40-25 Å) 4-10 % below, which lowers its correlation with
SIRT's tomogram to that of the ramp. With all directions measured (2D, tests/test_tomo_sirt.py) the filter and the
iterations agree within 4 % in every band; the missing wedge makes the 3D match approximate.

Not measured: picking in wedge-filled tomograms with the job (the template keeps the tilts' wedge unless `wedge` is
off), other data sets, and the null cut-off as the default on raw tomograms (it raised F1 at the cut-off on TS_026,
0.38 -> 0.52, and on TS_027 0.01 -> 0.05, at 1.6x the time).

## The null cut-off on raw tomograms: RELION 5 HIV tutorial

Before `cutoff` auto used the null search on raw tomograms (TomoPickSettings version 3, 2026-11-12), it was compared
with the erfc cut-off on the HIV tutorial at the same search settings. Data and scoring as "Results: RELION 5 HIV
tutorial": our 10 Å WBP tomograms of the 5 tilt series (TomoReconstruct, `halves` off), Reconstruct/job014 (C6) as
template, diameter 200 Å, low-pass 25 Å, `min_distance_a` 60 Å, `max_candidates` 20,000, `fp_ratio` 1; recall /
precision / F1 against RELION's refined, de-duplicated particles (Select/job016, origins applied) within 30 Å
(precision a lower bound: the refined set holds only part of each lattice), precision also on the annotated spheres
(picks within 60 Å of a Picks/job009 sphere surface); best F1 over 200 thresholds with its pick count and score in
standard deviations of the search; controls = `null_tomogram` runs with the same rule. TomoPick jobs end to end, scratch
script `hiv_null_eval.py` (<runs>/tomo_null), RTX 5090.

Cascade at 10° (the default search; 2,478 rotations, sieve 14.3° at 12.5 Å):

| tomogram | refined | erfc: picks, R / P / F1, P on spheres | null: picks, R / P / F1, P on spheres | cut-off (sd) erfc / null | best F1 (picks, sd) | controls erfc / null |
|---|---|---|---|---|---|---|
| TS_01 | 4,232 | 8,179, 0.73 / 0.37 / 0.487, 0.68 | 8,179, the same | 6.78 / 6.78 | 0.524 (6,137, 7.65) | 1 / 1 |
| TS_03 | 3,541 | 3,832, 0.46 / 0.41 / 0.435, 0.65 | 3,832, the same | 6.78 / 6.78 | 0.436 (3,927, 6.71) | 2 / 2 |
| TS_43 | 4,745 | 6,388, 0.57 / 0.41 / 0.480, 0.63 | 6,388, the same | 6.78 / 6.78 | 0.502 (4,530, 8.09) | 1 / 1 |
| TS_45 | 4,627 | 8,490, 0.56 / 0.30 / 0.387, 0.61 | 8,490, the same | 6.78 / 6.78 | 0.409 (6,338, 7.63) | 3 / 3 |
| TS_54 | 4,514 | 3,544, 0.26 / 0.32 / 0.287, 0.67 | 3,723, 0.27 / 0.32 / 0.290, 0.67 | 6.78 / 6.69 | 0.290 (3,827, 6.64) | 2 / 3 |

Time for the 5 tomograms: erfc 64 s, null 94 s (the null search 4.4-5.0 s per tomogram). The fitted null tail lay at
or above the erfc cut-off on TS_01-45 (z_K 6.33-6.42, rate 3.6-5.3: z* 6.9-7.2 before the cap), so the cut-off is the
erfc one there: the WBP's noise is close to independent between voxels and the search-size count holds. On TS_54
(rate 7.7) it lay 0.09 sd lower. The best thresholds lie above the cut-off on TS_01, 43 and 45 (7.6-8.1 sd), but
with a partial truth set that is in part the precision bound. With the automatic step (7.2°) the two rules gave the same
picks on 4 tomograms and TS_54 3,613 / 3,682 picks, F1 0.2954 / 0.2953 (erfc 89 s, null 110 s).

Where the threshold is not the erfc cut-off - the exhaustive search's candidate-noise threshold (median + 4 robust
sd of the candidates), also the cascade's fallback at 15° ("a sieve would save little") - the null cut-off (capped at
erfc, 6.6-6.8 sd on every tomogram) was compared with it:

| search | rule | TS_01 | TS_03 | TS_43 | TS_45 | TS_54 | time |
|---|---|---|---|---|---|---|---|
| exhaustive 10° | candidate noise | 4,629, 0.512 | 4,422, 0.426 | 5,645, 0.487 | 4,543, 0.394 | 4,098, 0.287 | 80 s |
| exhaustive 10° | null | 8,122, 0.484 | 3,887, 0.431 | 6,484, 0.475 | 8,475, 0.380 | 3,556, 0.291 | 143 s |
| cascade 15° (exhaustive) | candidate noise | 4,177, 0.475 | 4,017, 0.400 | 5,391, 0.475 | 4,138, 0.368 | 3,798, 0.262 | 41 s |
| cascade 15° (exhaustive) | null | 7,337, 0.482 | 3,206, 0.397 | 5,866, 0.469 | 7,586, 0.378 | 2,842, 0.255 | 66 s |

(picks, F1 at the cut-off; best F1 at 10°: 0.524, 0.432, 0.498, 0.406, 0.291.) The null cut-off lost on 3 of 5
tomograms at both steps (up to 0.028), and the null controls of the exhaustive search kept 2, 5, 3, 1 and 2 picks.
Hence `cutoff` auto (version 3) is null on raw tomograms where the threshold would be the erfc cut-off (the cascade,
`tm_statistics`: `tomo_pick.null_wanted`) and keeps the candidate-noise threshold of an exhaustive search, including the
cascade's fallback. On EMPIAR-10988 TS_026 (raw, cascade 10°, table above) the null cut-off raised F1 0.38 to 0.52.
Jobs made with an older settings version keep erfc on raw tomograms (`TomoPickSettings.migrate`). Spheres picking
has its own threshold (candidate noise of the sphere scores): `cutoff` does not apply.

## Not done / open

- 2D template matching on the tilt images (each tilt matched with CTF-modulated projections, the per-tilt scores
  combined at each 3D position and orientation) was not implemented: the 3D cascade already reaches pytom-match-pick's
  detection at 1/23 of its time on the ribosome lamella, and the 2D route needs per-tilt defocus at each depth and a
  T-fold search (one per tilt) at high resolution; tm2d.py's cascade would be its building block.
- The erfc cut-off keeps more picks than the best-F1 threshold on TS_027 (z 7.43 vs 7.8): on noise (phase-randomised
  tomograms) it passes nothing, so the extra picks are real densities resembling the template (or unannotated
  ribosomes). `fp_ratio` / `threshold` move it.
- Several GPUs: one tomogram per GPU (`multigpu.map_devices`); not measured on several real GPUs.
- The cascade's local refinement dominates on dense lattices (HIV: 28k-50k sites per tomogram); a two-level local
  search (coarser, then the final step) would cut it.

## Repeat at 1cfcef747: the values the manuscript cites (records/data/tomo-template-matching-044.json)

EMPIAR-10988 TS_027 (deposited tomogram, 1,673 annotated ribosomes, template EMD-14408) at 1cfcef747 (0.4.4): cluster job
96956, one RTX A5000 on a node shared with other jobs; campaign bundle TBC-tomo3d/tomo
(row101.sh). pytom-match-pick is not installed there: its arm stays this page's (best F1 0.753, 1,705 picks with F1
0.752 at its cut-off, 2,012 s on an RTX PRO 6000 Max-Q).

| Statement | Value |
|---|---|
| 13.48 Å, 7°, exhaustive: picks at the cut-off, F1 at the cut-off / best (135 Å); best F1 at 70 Å | 2,141, 0.721 / 0.761; 0.659; 2,826 s |
| Default cascade, same | 2,103, 0.723 / 0.751; 0.654; 228 s |
| Exhaustive picks found by the cascade | 0.88 (any 0.90) |
| Phase-randomised tomogram: cascade 7° at 13.48 Å; exhaustive and cascade 10° at 20 Å | 0 / 0 / 0 picks above the cut-off |

Every pick count and F1 value equals the bd66951354 run; the times are on an RTX A5000 (not the RTX PRO 6000 Max-Q of
pytom-match-pick's arm), so the two programs' times are not compared on one GPU model.
