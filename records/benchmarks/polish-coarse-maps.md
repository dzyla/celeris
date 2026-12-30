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

| set | particles of D (requested) | refined | before resolution |
|---|---|---|---|
| G | 4,000 | 3,999 | 4.29 Å |
| I | 3,000 | 2,999 | 4.35 Å |
| J | 2,400 | 2,399 | 4.41 Å |
| H | 2,000 | 1,999 | 6.14 Å |
| K | 1,500 | 1,499 | 6.81 Å |

(No subset landed between 4.41 and 6.14 Å.)

## Results

Run of record: ecf3711c9, one cluster node with four RTX A5000 GPUs (shared; the job seconds below are not
idle-protocol timings), the record's projects, arms and scorer (harness R49_STALE1, part polish); the subsets G-K were
drawn at this commit by the same rule (seed 7). Data: `records/data/polish-coarse-maps.json` (per arm: FSC curves,
map-model curves, docking, the Polish job's tracks and times).

"near" = mean FSC over the shells from 1.25 x to 1 x the before map's fixed-mask resolution, "coarse" = from 2 x to
1.25 x. Fixed mask = the before refinement's `mask.mrc` for every arm of a set. Own-mask resolution = the job's
headline number (its own dynamic mask). Model docking resolution 8 Å (FitModel global search, both hands).

| set | arm | job | particles | own-mask res. (interp.) | fixed-mask res. (interp.) | fixed FSC near | fixed FSC coarse | map-model FSC 0.5 | map-model near | map-model coarse | CC_mask | job s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| F | before | 022 | 32,921 | 3.06 (3.05) | 3.05 | 0.381 | 0.878 | 3.02 | 0.718 | 0.898 | 0.806 | 202 |
| F | control | 051 | 32,897 | 3.06 (3.04) | 3.04 | 0.387 | 0.879 | 3.02 | 0.722 | 0.898 | 0.805 | 318 |
| F | Polish | 050 | 32,897 | 3.06 (3.04) | 3.04 | 0.395 | 0.885 | 3.01 | 0.724 | 0.896 | 0.786 | 340 |
| E | before | 025 | 42,120 | 3.97 (3.94) | 3.94 | 0.401 | 0.628 | 3.95 | 0.645 | 0.632 | 0.681 | 453 |
| E | control | 037 | 42,108 | 3.97 (3.94) | 3.94 | 0.400 | 0.623 | 3.96 | 0.638 | 0.631 | 0.676 | 316 |
| E | Polish | 036 | 42,108 | 3.87 (3.85) | 3.80 | 0.454 | 0.660 | 3.89 | 0.671 | 0.640 | 0.672 | 317 |
| D | before | 021 | 13,775 | 4.02 (3.98) | 3.98 | 0.347 | 0.539 | 4.24 | 0.544 | 0.728 | 0.718 | 129 |
| D | control | 058 | 13,774 | 4.02 (3.98) | 3.98 | 0.337 | 0.542 | 4.22 | 0.550 | 0.728 | 0.720 | 148 |
| D | control (repeat) | 059 | 13,774 | 4.02 (3.98) | 3.98 | 0.337 | 0.542 | 4.22 | 0.550 | 0.728 | 0.720 | 146 |
| D | Polish | 057 | 13,774 | 4.02 (3.97) | 3.86 | 0.438 | 0.601 | 4.09 | 0.593 | 0.747 | 0.729 | 147 |
| G | before | 061 | 3,999 | 4.29 (4.25) | 4.25 | 0.269 | 0.428 | 4.53 | 0.517 | 0.682 | 0.609 | 106 |
| G | control | 064 | 3,999 | 4.18 (4.17) | 4.17 | 0.249 | 0.411 | 4.84 | 0.505 | 0.682 | 0.606 | 100 |
| G | Polish | 063 | 3,999 | 4.35 (4.30) | 4.12 | 0.331 | 0.456 | 4.39 | 0.556 | 0.694 | 0.631 | 106 |
| I | before | 071 | 2,999 | 4.35 (4.35) | 4.35 | 0.220 | 0.370 | 4.86 | 0.497 | 0.656 | 0.572 | 97 |
| I | control | 074 | 2,999 | 4.41 (4.38) | 4.37 | 0.209 | 0.360 | 5.00 | 0.478 | 0.655 | 0.568 | 151 |
| I | Polish | 073 | 2,999 | 4.82 (4.77) | 4.18 | 0.271 | 0.408 | 4.49 | 0.538 | 0.666 | 0.601 | 134 |
| J | before | 076 | 2,399 | 4.41 (4.41) | 4.41 | 0.193 | 0.366 | 5.14 | 0.468 | 0.641 | 0.530 | 147 |
| J | control | 079 | 2,399 | 4.54 (4.53) | 4.54 | 0.175 | 0.338 | 5.21 | 0.448 | 0.634 | 0.530 | 151 |
| J | Polish | 078 | 2,399 | 4.75 (4.74) | 4.36 | 0.257 | 0.365 | 4.99 | 0.510 | 0.648 | 0.581 | 156 |
| H | before | 066 | 1,999 | 6.14 (6.07) | 6.07 | 0.221 | 0.594 | 6.28 | 0.570 | 0.795 | 0.524 | 84 |
| H | control | 069 | 1,999 | 6.96 (6.82) | 6.82 | 0.181 | 0.569 | 6.51 | 0.558 | 0.789 | 0.521 | 83 |
| H | Polish | 068 | 1,999 | 6.81 (6.75) | 5.53 | 0.243 | 0.570 | 6.07 | 0.570 | 0.781 | 0.564 | 85 |
| K | before | 081 | 1,499 | 6.81 (6.78) | 6.78 | 0.270 | 0.601 | 6.80 | 0.614 | 0.818 | 0.466 | 145 |
| K | control | 084 | 1,499 | 6.96 (6.84) | 6.84 | 0.278 | 0.599 | 6.82 | 0.606 | 0.817 | 0.465 | 77 |
| K | Polish | 083 | 1,499 | 6.96 (6.85) | 6.72 | 0.294 | 0.574 | 6.84 | 0.601 | 0.819 | 0.516 | 112 |
| C | before | 033 | 37,947 | 7.61 (7.46) | 7.46 | 0.556 | 0.848 | 7.42 | 0.669 | 0.867 | 0.664 | 143 |
| C | control | 064 | 37,925 | 7.61 (7.46) | 7.46 | 0.559 | 0.851 | 7.40 | 0.670 | 0.868 | 0.662 | 209 |
| C | Polish | 063 | 37,925 | 6.81 (6.77) | 6.79 | 0.598 | 0.865 | 7.35 | 0.675 | 0.864 | 0.672 | 212 |
| B | before | 022 | 34,393 | 8.64 (8.59) | 8.59 | 0.247 | 0.488 | 12.88 | 0.120 | 0.440 | 0.249 | 142 |
| B | control | 032 | 34,382 | 8.64 (8.56) | 8.58 | 0.249 | 0.491 | 15.60 | 0.119 | 0.441 | 0.249 | 197 |
| B | Polish | 031 | 34,382 | 9.97 (9.73) | 8.47 | 0.244 | 0.426 | 16.10 | 0.124 | 0.426 | 0.255 | 162 |
| A | before | 016 | 22,421 | 8.85 (8.77) | 8.77 | 0.233 | 0.302 | 27.08 | 0.075 | 0.264 | 0.269 | 75 |
| A | control | 069 | 21,957 | 10.87 (10.63) | 10.64 | 0.087 | 0.262 | 26.72 | 0.124 | 0.279 | 0.273 | 88 |
| A | control (repeat) | 070 | 21,957 | 10.39 (10.24) | 10.26 | 0.101 | 0.261 | 26.87 | 0.123 | 0.278 | 0.273 | 85 |
| A | Polish | 068 | 21,957 | 10.39 (10.20) | 10.21 | 0.126 | 0.284 | 27.43 | 0.110 | 0.272 | 0.271 | 84 |

Polish arm minus control (the Polish job's own time and median track rms beside it):

| set | before res. | Polish s | track rms (Å) | fixed near | fixed coarse | map-model near | map-model coarse | CC_mask | fixed-mask res. (Å) |
|---|---|---|---|---|---|---|---|---|---|
| F | 3.06 | 290 | 0.45 | +0.008 | +0.006 | +0.002 | -0.002 | -0.019 | +0.00 |
| E | 3.97 | 398 | 0.42 | +0.054 | +0.037 | +0.033 | +0.009 | -0.004 | -0.14 |
| D | 4.02 | 267 | 0.48 | +0.100 | +0.059 | +0.043 | +0.019 | +0.009 | -0.12 |
| G | 4.29 | 233 | 0.47 | +0.081 | +0.045 | +0.051 | +0.011 | +0.025 | -0.04 |
| I | 4.35 | 232 | 0.46 | +0.062 | +0.048 | +0.060 | +0.011 | +0.033 | -0.20 |
| J | 4.41 | 261 | 0.46 | +0.082 | +0.028 | +0.062 | +0.014 | +0.050 | -0.18 |
| H | 6.14 | 235 | 0.48 | +0.061 | +0.002 | +0.012 | -0.008 | +0.043 | -1.29 |
| K | 6.81 | 248 | 0.49 | +0.016 | -0.026 | -0.005 | +0.002 | +0.051 | -0.13 |
| C | 7.61 | 1400 | 0.47 | +0.040 | +0.014 | +0.004 | -0.003 | +0.010 | -0.67 |
| B | 8.64 | 397 | 0.39 | -0.004 | -0.066 | +0.005 | -0.015 | +0.006 | -0.11 |
| A | 8.85 | 225 | 0.39 | +0.038 | +0.022 | -0.014 | -0.007 | -0.002 | -0.43 |

Run-to-run noise: the repeated control of D was identical to its first run; that of A differed by 0.38 Å in the fixed
mask, 0.014 in the fixed "near" band and 0.001 in the map-model "near" band. One more round of refinement (control
minus before) moved the map-model "near" mean by -0.020 to +0.006 on sets with a fitting model.

## Reading

- 3.97 - 4.41 Å (E, D, G, I, J): Polish gained on every measure that follows the resolution: map-model "near" +0.033
  to +0.062 (above the -0.020 to +0.006 of a plain extra round), fixed-mask "near" +0.054 to +0.100, map-model FSC 0.5
  0.07 - 0.51 Å finer.
- 6.14 Å (H): fixed-mask "near" +0.061 and the fixed-mask crossing 1.29 Å finer, map-model FSC 0.5 6.51 -> 6.07 Å,
  map-model "near" +0.012 (just above a plain extra round), "coarse" -0.008.
- 6.8 - 8.9 Å (K, C, B, A): no gain on the model (map-model "near" -0.014 to +0.005, "coarse" -0.015 to +0.002).
  The fixed-mask "coarse" band fell on K and B (-0.026, -0.066), and B's own-mask resolution went from 8.64 to
  9.97 Å. C (7.6 Å) and A gained about 0.04 in the fixed-mask "near" band with no gain on the model; C's map-model
  FSC 0.5 moved from 7.40 to 7.35 Å. CC_mask rose by 0.051 on K while the FSC near its resolution did not improve.
  Tracks were of the same size at every resolution (median rms 0.39 - 0.49 Å).
- The ~3 Å control (F, EMPIAR-11347, box 248 Å at 1.03 Å/px) did not gain (+0.002 on the model; CC_mask -0.019).
- The job's own headline resolution (its dynamic mask) did not follow the gains: J's Polish arm read 4.75 Å against
  the control's 4.54 Å while the fixed mask read 4.36 vs 4.54 Å and the model +0.062. Compare polished and unpolished
  refinements in one mask, or against a model.

## Decision

Polish helped at 3.97 - 4.41 Å and, less clearly, on the one set at 6.14 Å, and did not help at 6.8 Å and coarser,
where it lowered the fixed-mask FSC in the 1.25 - 2 x band on two sets. Polish applies no resolution limit by default
and warns above 4.5 Å that gains are not established (`polish.py`); 4.41 - 6.14 Å was not measured.
`jobinputs.suggest_next` offers Polish after a Refine3D at or below 4.5 Å.

Scripts: the campaign harness R49_STALE1 (polish_drive.py, polish_score.py, polish_table.py).
