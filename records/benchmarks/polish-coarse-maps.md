# Particle polishing on maps coarser than 4 Å

Question: does Polish (per-particle motion tracks and dose weights, `celeris/polish.py`) improve refinements whose
map is at about 4 Å or coarser? Until this test `PolishSettings.min_resolution_a` (4 Å) refused a Polish of a
refinement coarser than 4 Å (`polish_job` raises when the job is made), and Polish has no held-out test before it
applies its tracks and weights (CtfRefine has one for its optics terms).

## Design (stated before the runs)

Data: finished projects of the E2 supported arm (EMPIAR movies, ~300 per entry, motion correction, picking,
2D and 3D by Celeris). Each data set is one finished Refine3D ("before") whose particles descend from an extraction
of those movies. Deposited models are the panel's copies (no download).

| set | EMPIAR | before | resolution | particles | symmetry | model |
|---|---|---|---|---|---|---|
| A | 12700 | Refine3D 016 | 8.85 Å | 22,421 | C1 | 9U48 |
| B | 11673 | Refine3D 022 (after CtfRefine) | 8.64 Å | 34,393 | C1 | 8AW3 |
| C | 10507 | Refine3D 033 (Sieve 032 poses) | 7.61 Å | 37,947 | C1 | 6WW2 |
| D | 12034 | Refine3D 021 (after CtfRefine) | 4.02 Å | 13,775 | C2 | 8YYU |
| E | 12929 | Refine3D 025 (after CtfRefine) | 3.97 Å | 42,120 | C1 | 9S8L |
| F (control, ~3 Å) | 11347 | Refine3D 022 (after CtfRefine) | 3.06 Å | 32,921 | C2 | 7ZYV |

Arms per set, all on the same code (origin/main at the start of the test) and the same cluster queue:

1. before: the refinement as it is.
2. Polish: Polish of the before refinement with default settings except `min_resolution_a` 0, then Refine3D with
   particles = the Polish job, poses and reference = the before refinement (each half from its own half map), every
   other setting copied from the before refinement (symmetry, mask mode, preset values, resolution limits).
3. control: the same Refine3D without Polish (particles = the before refinement's own particle input), so that a gain
   from one more round of refinement is not credited to Polish.

Measurements, per set, on every arm's unfiltered half maps:

- corrected masked FSC (`abinitio.corrected_masked_fsc`) in ONE fixed mask, the before refinement's `mask.mrc`, for all
  arms; interpolated 0.143 crossing and the mean FSC over a band near the resolution (1.25 x to 1 x the before
  resolution);
- map-model FSC against the deposited model docked into each arm's half-map average (`modelfit.fit_model`, global
  search, both hands - the better hand is kept, a mirrored map is not wrong), FSC 0.5 crossing and the mean
  map-model FSC over the same band;
- run times (job seconds).

Decision rule: Polish helps at a resolution when its arm beats the control on map-model FSC (band mean) and on the
fixed-mask FSC beyond run-to-run noise (taken from the control's spread, and the before - control difference). If it
helps at ~4 Å and coarser, the 4 Å refusal is lowered (to 0, or to the coarsest resolution where it still helped).

Run on cluster GPU nodes (one cluster job per arm), every arm on the same code (before this change). A control arm was repeated on sets A and D. Polish settings: defaults
(motion tracks, `max_res_a` 0 = the refinement's resolution, the extraction's box) with `min_resolution_a` 0.

## Added after the first results

Sets A - F left a gap between 4.02 Å and 7.6 Å, and the coarse sets either fitted their model poorly (A, B: CC_mask
0.25 - 0.27) or were tilted collections (B: 30°). Five random subsets of set D's particles (`ParticleSets`
`max_particles`, seed 7) were therefore refined from Refine3D 021's poses and half maps (each subset's "before"), then
run through the same three arms. Same specimen and model; the resolution is set by the particle count.

| set | particles of D | before | resolution |
|---|---|---|---|
| G | 4,000 | Refine3D 032 | 4.29 Å |
| I | 3,000 | Refine3D 042 | 4.41 Å |
| J | 2,400 | Refine3D 047 | 4.47 Å |
| H | 2,000 | Refine3D 037 | 6.81 Å |
| K | 1,500 | Refine3D 052 | 6.96 Å |

(2,400 particles refined to 4.47 Å and 2,000 to 6.81 Å: no subset landed between 4.5 and 6.8 Å.)

## Results

"near" = mean FSC over the shells from 1.25 x to 1 x the before map's fixed-mask resolution, "coarse" = from 2 x to
1.25 x. Fixed mask = the before refinement's `mask.mrc` for every arm of a set. Own-mask resolution = the job's
headline number (its own dynamic mask). Model docking resolution 8 Å (FitModel global search, both hands).

| set | arm | job | particles | own-mask res. (interp.) | fixed-mask res. (interp.) | fixed FSC near | fixed FSC coarse | map-model FSC 0.5 | map-model near | map-model coarse | CC_mask | job s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F | before | 022 | 32,921 | 3.06 (3.05) | 3.05 | 0.384 | 0.878 | 3.02 | 0.718 | 0.898 | 0.806 | 202 |
| F | control | 045 | 32,897 | 3.06 (3.05) | 3.05 | 0.385 | 0.877 | 3.02 | 0.719 | 0.898 | 0.806 | 530 |
| F | Polish | 044 | 32,897 | 3.06 (3.06) | 3.06 | 0.394 | 0.884 | 3.02 | 0.721 | 0.897 | 0.787 | 566 |
| E | before | 025 | 42,120 | 3.97 (3.94) | 3.94 | 0.408 | 0.628 | 3.95 | 0.645 | 0.632 | 0.681 | 453 |
| E | control | 034 | 42,108 | 3.97 (3.93) | 3.93 | 0.414 | 0.630 | 3.94 | 0.645 | 0.631 | 0.678 | 558 |
| E | Polish | 033 | 42,108 | 3.87 (3.84) | 3.78 | 0.474 | 0.667 | 3.87 | 0.677 | 0.641 | 0.674 | 200 |
| D | before | 021 | 13,775 | 4.02 (3.98) | 3.98 | 0.347 | 0.543 | 4.24 | 0.544 | 0.728 | 0.718 | 129 |
| D | control | 029 | 13,774 | 4.02 (3.98) | 3.98 | 0.334 | 0.547 | 4.22 | 0.549 | 0.729 | 0.720 | 148 |
| D | control (repeat) | 030 | 13,774 | 4.02 (3.98) | 3.98 | 0.335 | 0.548 | 4.22 | 0.549 | 0.729 | 0.720 | 148 |
| D | Polish | 028 | 13,774 | 4.02 (3.97) | 3.86 | 0.435 | 0.608 | 4.09 | 0.595 | 0.746 | 0.729 | 104 |
| G | before | 032 | 3,999 | 4.29 (4.25) | 4.25 | 0.267 | 0.431 | 4.54 | 0.513 | 0.683 | 0.609 | 80 |
| G | control | 035 | 3,999 | 4.29 (4.24) | 4.17 | 0.241 | 0.413 | 4.83 | 0.506 | 0.686 | 0.608 | 73 |
| G | Polish | 034 | 3,999 | 4.29 (4.29) | 4.16 | 0.322 | 0.461 | 4.41 | 0.558 | 0.698 | 0.638 | 65 |
| I | before | 042 | 2,999 | 4.41 (4.37) | 4.37 | 0.220 | 0.372 | 4.89 | 0.503 | 0.663 | 0.569 | 81 |
| I | control | 045 | 2,999 | 4.41 (4.37) | 4.37 | 0.211 | 0.356 | 5.02 | 0.481 | 0.662 | 0.569 | 75 |
| I | Polish | 044 | 2,999 | 4.47 (4.42) | 4.35 | 0.272 | 0.416 | 4.49 | 0.546 | 0.674 | 0.607 | 58 |
| J | before | 047 | 2,399 | 4.47 (4.47) | 4.47 | 0.177 | 0.344 | 5.14 | 0.468 | 0.643 | 0.531 | 76 |
| J | control | 050 | 2,399 | 4.82 (4.80) | 4.80 | 0.161 | 0.332 | 5.20 | 0.447 | 0.631 | 0.532 | 71 |
| J | Polish | 049 | 2,399 | 4.89 (4.82) | 4.41 | 0.252 | 0.373 | 4.94 | 0.516 | 0.643 | 0.582 | 60 |
| H | before | 037 | 1,999 | 6.81 (6.70) | 6.70 | 0.334 | 0.677 | 6.43 | 0.665 | 0.827 | 0.523 | 61 |
| H | control | 040 | 1,999 | 7.12 (6.98) | 6.96 | 0.298 | 0.648 | 6.60 | 0.654 | 0.824 | 0.519 | 63 |
| H | Polish | 039 | 1,999 | 6.96 (6.92) | 6.25 | 0.338 | 0.630 | 6.48 | 0.645 | 0.825 | 0.569 | 73 |
| K | before | 052 | 1,499 | 6.96 (6.85) | 6.85 | 0.276 | 0.629 | 6.82 | 0.622 | 0.824 | 0.467 | 62 |
| K | control | 055 | 1,499 | 6.96 (6.94) | 6.94 | 0.275 | 0.623 | 6.82 | 0.619 | 0.820 | 0.464 | 72 |
| K | Polish | 054 | 1,499 | 7.64 (7.55) | 6.85 | 0.273 | 0.594 | 6.82 | 0.605 | 0.825 | 0.510 | 44 |
| C | before | 033 | 37,947 | 7.61 (7.46) | 7.46 | 0.556 | 0.849 | 7.42 | 0.669 | 0.867 | 0.664 | 143 |
| C | control | 036 | 37,925 | 7.61 (7.46) | 7.46 | 0.557 | 0.852 | 7.40 | 0.670 | 0.868 | 0.662 | 162 |
| C | Polish | 035 | 37,925 | 6.81 (6.72) | 6.76 | 0.598 | 0.866 | 7.34 | 0.675 | 0.864 | 0.672 | 162 |
| B | before | 022 | 34,393 | 8.64 (8.59) | 8.59 | 0.247 | 0.488 | 12.88 | 0.120 | 0.440 | 0.249 | 142 |
| B | control | 029 | 34,382 | 8.64 (8.50) | 8.54 | 0.250 | 0.488 | 15.52 | 0.117 | 0.442 | 0.247 | 156 |
| B | Polish | 028 | 34,382 | 9.97 (9.73) | 8.51 | 0.247 | 0.438 | 16.04 | 0.123 | 0.422 | 0.254 | 141 |
| A | before | 016 | 22,421 | 8.85 (8.77) | 8.77 | 0.233 | 0.302 | 27.09 | 0.074 | 0.265 | 0.269 | 75 |
| A | control | 062 | 21,957 | 10.39 (10.23) | 10.25 | 0.101 | 0.263 | 26.86 | 0.118 | 0.276 | 0.272 | 71 |
| A | control (repeat) | 063 | 21,957 | 10.87 (10.63) | 10.65 | 0.087 | 0.262 | 26.86 | 0.122 | 0.276 | 0.272 | 72 |
| A | Polish | 061 | 21,957 | 10.39 (10.21) | 10.21 | 0.123 | 0.284 | 27.43 | 0.111 | 0.271 | 0.270 | 70 |

Polish arm minus control (the Polish job's own time and median track rms beside it):

| set | before res. | Polish s | track rms (Å) | fixed near | fixed coarse | map-model near | map-model coarse | CC_mask | fixed-mask res. (Å) |
|---|---|---|---|---|---|---|---|---|---|
| F | 3.06 | 440 | 0.45 | +0.008 | +0.007 | +0.002 | -0.002 | -0.019 | +0.01 |
| E | 3.97 | 571 | 0.42 | +0.059 | +0.037 | +0.032 | +0.010 | -0.004 | -0.15 |
| D | 4.02 | 259 | 0.48 | +0.101 | +0.060 | +0.045 | +0.017 | +0.008 | -0.12 |
| G | 4.29 | 218 | 0.47 | +0.080 | +0.048 | +0.052 | +0.012 | +0.030 | -0.01 |
| I | 4.41 | 193 | 0.46 | +0.061 | +0.060 | +0.065 | +0.013 | +0.039 | -0.02 |
| J | 4.47 | 230 | 0.46 | +0.091 | +0.041 | +0.069 | +0.013 | +0.050 | -0.39 |
| H | 6.81 | 300 | 0.49 | +0.040 | -0.018 | -0.008 | +0.001 | +0.051 | -0.71 |
| K | 6.96 | 224 | 0.49 | -0.002 | -0.029 | -0.014 | +0.004 | +0.046 | -0.09 |
| C | 7.61 | 1412 | 0.47 | +0.041 | +0.014 | +0.005 | -0.003 | +0.010 | -0.70 |
| B | 8.64 | 397 | 0.39 | -0.004 | -0.050 | +0.006 | -0.020 | +0.007 | -0.03 |
| A | 8.85 | 307 | 0.39 | +0.022 | +0.021 | -0.007 | -0.006 | -0.001 | -0.04 |

Run-to-run noise: the repeated control of D was identical to its first run; that of A differed by 0.4 Å in the fixed
mask, 0.014 in the fixed "near" band and 0.004 in the map-model "near" band. One more round of refinement (control
minus before) moved the map-model "near" mean by -0.022 to +0.006 on sets with a fitting model.

## Reading

- 3.97 - 4.47 Å (E, D, G, I, J): Polish gained on every measure that follows the resolution: map-model "near" +0.03 to
  +0.07 (above the -0.022 to +0.006 of a plain extra round), fixed-mask "near" +0.06 to +0.10, map-model FSC 0.5
  0.07 - 0.42 Å finer. These include refinements the old 4 Å limit refused (D at 4.02 Å, G, I, J).
- 6.8 - 8.9 Å (H, K, C, B, A): no gain on the model (map-model "near" -0.014 to +0.006, "coarse" -0.020 to +0.004).
  The fixed-mask "coarse" band fell on H, K and B (-0.018 to -0.050), and B's own-mask resolution went from 8.64 to
  9.97 Å. C (7.6 Å) gained 0.04 in the fixed-mask "near" band and 0.7 Å in the fixed-mask crossing with no gain on the
  model. CC_mask rose by ~0.05 on H and K: the polished maps' low-resolution density fits the model better while
  the FSC near their resolution does not improve. Tracks were of the same size at every resolution (median rms
  0.39 - 0.49 Å), so at these resolutions they are fitted mostly to noise.
- The ~3 Å control (F, EMPIAR-11347, box 248 Å at 1.03 Å/px) did not gain either (+0.002 on the model; CC_mask
  -0.019); polishing gains measured earlier (beta-gal 2.93 -> 2.88 Å at a 340 Å box) were not reproduced on this set.
- The job's own headline resolution (its dynamic mask) did not follow the gains: J's Polish arm read 4.89 Å against the
  control's 4.82 Å while the fixed mask read 4.41 vs 4.80 Å and the model +0.069. Compare polished and unpolished
  refinements in one mask, or against a model.

## Decision

Polish helped at 3.97 - 4.47 Å, including maps the 4 Å limit refused, and did not help at 6.8 Å and coarser, where it
lowered the fixed-mask FSC in the 1.25 - 2 x band on three sets. The conclusion of this test was to move
`PolishSettings.min_resolution_a` from 4 Å to 4.5 Å, the coarsest resolution with a measured gain (4.5 - 6.8 Å was not
measured), and to keep a limit because Polish applies its tracks and weights without a held-out test and on coarser
maps gave no gain and in places a loss; `jobinputs.suggest_next` was to offer Polish after a Refine3D at or below 4.5 Å.
The default in use is the one stated in `PolishSettings` (`celeris/polish.py`).

Scripts and per-arm JSON (FSC curves, map-model curves): kept privately (drive.py, sub.py, score.py,
scores_*.json, jobs_*.json).
