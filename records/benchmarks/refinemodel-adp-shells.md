# RefineModel: weighting the B fit's resolution shells (`adp_shells`), and the state of the gap to Servalcat

Follows `refinemodel-servalcat-gap.md` and `refinemodel-bregularisation.md`. Data: `records/data/refinemodel-adp-shells.json`
(per case and arm: free / work FSC, work - free, geometry). Case IDs: E* as in `e4-servalcat-matched-geometry.md`; L01 - L10 the
ten lower-resolution half-map cases of `refinemodel-bregularisation.md`, numbered here by resolution.

## Setup

- Same protocol as the two records above: refined against half map 1 from the same starts, free FSC = Phenix 2.1 mtriage masked
  FSC against half map 2 over 1/(2d) - 1/d, molprobity. This scorer is independent of Celeris' own report, so the change of the
  report's work - free band (2026-12-21, `modelval`: the band now ends at the corrected half-map resolution) does not enter.
- Arms: `m0` = RefineModel at the defaults of main before this change (`adp_atom` 30, flat shells); `shf` = the same with
  `adp_shells` fsc; `shw` = whiten. Servalcat 0.4.142 (`refine_spa_norefmac` defaults; comparator outputs of 2026-12-19, not rerun).
- Development: five cases (E01, E09, E12, E15, E19, the ablation subset of `refinemodel-servalcat-gap.md`) chose fsc over whiten.
  Then the other 11 of the 16 cases and the ten low-resolution cases (not used for any choice) were run once.
- Statistics: median of paired differences, 95 % interval from 10,000 bootstrap resamples of the cases (seed 20261222); up / down
  count differences beyond +-0.003.

## Where the 16-case gap stood (diagnosis)

- The sotacheck's "behind on 13 of 16, mean -0.030" is the one-B-per-residue comparison of 2026-11-30. With `adp_atom` 30 (the
  job default since 2026-12-19) the median difference to Servalcat was -0.001 (-0.009 to +0.010), 6 up / 7 down.
- Main of 2026-12-22 (`m0`): -0.004 (-0.011 to +0.006) against Servalcat, 6 up / 8 down; against the 2026-12-19 runs -0.002
  (-0.004 to -0.001), 0 up / 5 down (a small loss since then, not traced here).
- Geometry is not the cause (as before): RefineModel's median bonds 0.0039 Å, angles 0.79°, clashscore 2.9, Ramachandran outliers
  0.06 % against Servalcat's 0.015 Å, 1.64°, 14.7, 2.3 %. Tightening the B (the regularisation record) lowered the free FSC, so
  overfitting of the B is not the cause either.
- The B fit itself: it maximises the real-space correlation of the model's density with the map low-passed at d. That
  correlation is dominated by the strong low-resolution shells, while the shells near d, where the B values make the difference to
  an FSC, count little. Servalcat's likelihood weighs each shell by its D / S estimate.
- Two runs came out unrefined: `m0` on E08 and `shf` on L09. In both, every weight trial at every level gave the starting
  geometry (E08: bonds 0.0142 Å after the morph, clashscore 16.4; L09: bonds 0.0127 Å at every trial), with no message in the log;
  the L-BFGS calls ended on "non-finite trial; restored checkpoint" after a few iterations without moving the atoms. Rerun on the
  same code and inputs, both refined normally (E08 free FSC 0.7151 against 0.5852 for the failed run). The failure is transient
  and its cause was not found. The tables use the reruns and give the failed runs separately. Since this record, an exception
  in a step is named in the stop reason, a GPU running out of memory is raised instead of being retried as a numerical failure,
  and a level whose minimisation could not move the atoms writes a warning (`modelrefine.stalled`).

## The change: `adp_shells` (RefineModel setting; fsc was the default from 2026-12-22 to 2026-12-27, see the last section)

Before the correlation, the map and the model density are both multiplied per Fourier shell s (inside the existing low-pass band)
by w_s = sqrt(max(0, FSC_s)) / rms|F_s|, F_s the map's coefficients and FSC_s the starting model's (every atom at the initial B)
FSC with the map in that shell (`modelrefine.adp_shell_weights`); shell 0 gets weight 0. whiten = the same without the FSC factor.
Only the B fit changes; coordinates, geometry and the other refinement stages are untouched. `refine_model` called by other jobs
(Structor's refinement) keeps flat shells.

## Free FSC (half map 2)

| comparison | cases | median difference [95 % interval] | up / down |
|---|---|---|---|
| fsc - flat (`shf - m0`), 16 cases (E08: `m0` rerun) | E (2.6 - 3.6 Å) | +0.0088 [+0.0018, +0.0149] | 10 / 3 |
| the same, 5 development cases | | +0.0094 [-0.0062, +0.0286] | 4 / 1 |
| the same, 11 other cases | | +0.0082 [-0.0014, +0.0195] | 6 / 2 |
| whiten - flat, 5 development cases | | +0.0066 [-0.0129, +0.0247] | 3 / 1 |
| fsc - flat, low resolution (L09: `shf` rerun) | L01 - L10 (3.4 - 4.5 Å) | +0.0460 [+0.0103, +0.0836] | 10 / 0 |
| the same without L05 (halves not independent, below) | 9 cases | +0.0434 [+0.0040, +0.0659] | 9 / 0 |
| the same with L09's failed run | L01 - L10 | +0.0460 [+0.0103, +0.0836] | 9 / 1 |
| flat (`m0`) - the regularisation record's control | L01 - L10 | +0.0004 [-0.0081, +0.0031] | 2 / 3 |
| fsc - Servalcat | E, 16 | +0.0059 [-0.0073, +0.0182] | 8 / 6 |
| flat (`m0`) - Servalcat | E, 16 | -0.0039 [-0.0114, +0.0058] | 6 / 8 |

L05's two half maps give the same FSC for every model (work - free 0.000 in every arm), so its "free" FSC is not free; the row
without it is the one to read. The largest low-resolution gain is L06 (0.296 to 0.411). L09's first `shf` run was the unrefined
failure described above (0.544 against 0.570 for flat); its rerun gave 0.573.

## Geometry and work - free (medians)

| arm | bonds Å | angles ° | clashscore | Rama outliers % | work - free, 16 | work - free, low res |
|---|---|---|---|---|---|---|
| flat (`m0`) | 0.0039 | 0.79 | 2.88 | 0.06 | 0.044 | 0.103 |
| fsc (`shf`) | 0.0038 | 0.77 | 2.78 | 0.06 | 0.077 | 0.186 |
| Servalcat | 0.0150 | 1.64 | 14.7 | 2.30 | 0.059 | - |

## Readings

- Weighting the B fit's shells by the starting model's agreement with the map raises the free FSC on 10 of 16 cases at 2.6 -
  3.6 Å (median +0.009, 3 lower) and on 9 of the 9 independent low-resolution cases at 3.4 - 4.5 Å (median +0.043). The
  coordinates are refined as before; the median geometry is within 0.0001 Å and 0.02° of the flat arm's. It is the default.
- Against Servalcat RefineModel now has the higher median free FSC (+0.006, interval -0.007 to +0.018: no difference resolved),
  at its tighter geometry.
- The work - free gap grows (the B values follow the work half's high-resolution shells), as with the B per atom: the free FSC,
  not the gap, is the figure to compare. The gap above is mtriage's over 1/(2d) - 1/d; the report's warning (0.05) reads its
  own wider band, on which the 16-case median stays below 0.05 (next section).
- Not addressed: the small loss of main since 2026-12-19 (-0.002 on 5 cases) and the cause of the two unrefined runs.

## The work - free gap (2026-12-22)

Data `records/data/refinemodel-adp-gap.json`; script `scripts/refinemodel_bfit_variants.py`. With side chains built (the job
default) RefineModel fits the B values last, on the final coordinates, so the coordinates do not depend on the B options: each
option was compared by refitting only the B values (`modelrefine.refine_adp` against half map 1, the job's options plus the
variant's) on one set of coordinates. Refitting with fsc reproduces the job's own B fit: free FSC (Celeris, d - 2 d) within
0.0003 on 30 of the 34 cases, within 0.004 on all but one (L03: 0.012, not traced). Coordinates: the
`shf` runs of this record's 16 + 10 cases, rerun on the CPU; for the restraint's development nine further half-map cases, D01 -
D09 (3.0 - 4.2 Å, not used by `adp_shells` or the B regularisation record), refined at the job defaults. Scores: mtriage free
FSC and work - free as above, and Celeris' own bands. Rule fixed before the held-out runs: a restraint is kept only if no case's
free FSC falls more than 0.003 below fsc's, on the development and on the held-out cases. L05 (halves not independent) is left
out of every statistic.

Where the gap comes from:
- Two bands. The 0.077 is mtriage's over 1/(2d) - 1/d. The report's warning (`modelval.warnings_for`, 0.05) reads
  `work_minus_free_mean` over shell 1 up to the half maps' corrected 0.143 resolution, a wider band in which the gap is
  smaller. On that band the 16-case median goes from 0.022 (flat) to 0.032 (fsc), 2 and 3 of 16 cases above 0.05; on the low-
  resolution cases from 0.063 to 0.071, 5 of 9 above 0.05 in both. The flat B fit already passes 0.05 on half of the cases at
  3.4 - 4.5 Å: the warning's fixed threshold does not scale with resolution.
- Only the B values. The coordinates are the same in both arms. Per shell the gap rises in the outermost shells only
  (median rise over the shells at d - 1.25 d: +0.052 on E, +0.077 on L, +0.058 on D; 1.25 - 1.5 d: +0.005 / +0.026 / +0.011;
  beyond 2 d: 0.000). The weights let the per-atom B values follow the work half near d, which raises its FSC there more than
  the free half's; the free FSC still rises (above). Median B: 63 to 110 Å² (E), 289 to 387 Å² (L).

Restraints tried (development cases D01 - D09; free FSC = mtriage against half map 2):

| variant | free FSC, median | change from fsc: median, min, up / down | mtriage work - free | report gap |
|---|---|---|---|---|
| flat | 0.562 | -0.014, -0.271, 2 / 6 | 0.071 | 0.034 |
| fsc (default) | 0.610 | | 0.100 | 0.048 |
| fsc + `adp_neighbour` 10 | 0.612 | +0.002, 0.000, 1 / 0 | 0.096 | 0.046 |
| fsc + `adp_neighbour` 30 | 0.614 | +0.003, -0.002, 5 / 0 | 0.088 | 0.043 |
| fsc + `adp_neighbour` 100 | 0.614 | +0.004, -0.012, 5 / 1 | 0.073 | 0.036 |
| shell weight FSC / sqrt(1 - FSC²) | (Celeris d - 2 d band: free -0.005 median against fsc, 6 cases lower by more than 0.003) | | | 0.038 |

`adp_neighbour` pulls the B values of bonded and nearby atoms together (`modelrefine.adp_pairs`; off in the job). Weight 100
lowers the gap most but loses 0.012 on one case; 30 was the one chosen for the held-out cases (fixed before they were run).
Tying the shells to the resolution (the FSC / sqrt(1 - FSC²) weight, a likelihood-style weight that falls faster where the
starting model's FSC is low) lowered the gap but also the free FSC, and was dropped (not committed).

Held-out (the 16 + 9 cases of this record; B refit on the `shf` coordinates):

| comparison | cases | free FSC: median difference [95 % interval] | up / down | min |
|---|---|---|---|---|
| fsc - flat | E, 16 | +0.0090 [+0.0012, +0.0136] | 10 / 3 | -0.009 |
| fsc - flat | L, 9 | +0.0377 [+0.0034, +0.0670] | 8 / 0 | +0.002 |
| fsc + neighbour 30 - fsc | E, 16 | +0.0020 [+0.0011, +0.0031] | 5 / 0 | -0.0016 |
| fsc + neighbour 30 - fsc | L, 9 | +0.0037 [+0.0009, +0.0121] | 5 / 0 | -0.0012 |
| fsc + neighbour 30 - flat | E + L, 25 | +0.0128 [+0.0069, +0.0201] | 19 / 1 | -0.004 |

| arm (medians) | mtriage work - free, E / L | cases > 0.05 (mtriage), E / L | report gap, E / L | cases > 0.05 (report), E / L |
|---|---|---|---|---|
| flat | 0.042 / 0.111 | 6 / 9 | 0.022 / 0.063 | 2 / 5 |
| fsc | 0.076 / 0.207 | 13 / 9 | 0.032 / 0.071 | 3 / 5 |
| fsc + neighbour 30 | 0.066 / 0.198 | 11 / 9 | 0.027 / 0.068 | 3 / 5 |

(The fsc - flat rows match the full runs above on E, +0.009, and agree in direction on L: +0.043 and 9 / 0 there.)

Readings:
- The restraint passes the no-worse rule on both sets (no case lower by more than 0.003; 10 of 25 held-out cases higher) and
  takes back about a fifth of the rise of the mean mtriage work - free gap, but it does not bring the gap under 0.05: on mtriage's band not even the flat fit
  is under 0.05 on the low-resolution cases, and on the report's band the median was already under 0.05 at 2.6 - 3.6 Å and the
  same 5 of 9 low-resolution cases stay above it in every arm.
- Proposed here, applied 2026-12-23 (owner; next two sections): `adp_neighbour` 30 as the RefineModel default, and a warning
  threshold that scales with resolution rather than a fixed 0.05 gap. Geometry is unaffected (coordinates fixed).

## `adp_neighbour` 30 as the job default: the job reproduces the measured arm (2026-12-23)

RefineModel at its new defaults (`adp_shells` fsc, `adp_neighbour` 30) was run in full against half map 1 on four of the
held-out cases (CPU, the cases' `shf` starts), and its B values refitted on its own coordinates with
`scripts/refinemodel_bfit_variants.py` (data `records/data/refinemodel-work-free-limit.json`). Celeris' masked FSC
against half map 2 over d - 2d (FSC_free) and the report's work - free:

| case | job's model | B refit, job default | B refit fsc + `adp_neighbour` 30 | recorded fsc + `adp_neighbour` 30 (above) | recorded fsc |
|---|---|---|---|---|---|
| E03 (3.18 Å) | 0.7318 / 0.0091 | 0.7318 / 0.0091 | 0.7318 / 0.0091 | 0.7319 / 0.0091 | 0.7341 / 0.0103 |
| E19 (3.07 Å) | 0.6092 / 0.0652 | 0.6092 / 0.0652 | 0.6092 / 0.0652 | 0.6090 / 0.0648 | 0.6087 / 0.0696 |
| L01 (3.40 Å) | 0.6461 / 0.0735 | 0.6461 / 0.0735 | 0.6461 / 0.0735 | 0.6468 / 0.0754 | 0.6435 / 0.0816 |
| L09 (4.40 Å) | 0.5863 / 0.0863 | 0.5870 / 0.0862 | 0.5870 / 0.0862 | 0.5925 / 0.1041 | 0.6052 / 0.1133 |

(FSC_free d - 2d / report work - free.) The job's B fit is the measured arm: its model equals the refit with the job's options
(to the fourth decimal on E03 / E19 / L01, 0.0007 on L09), and on E03 / E19 / L01 both equal the recorded fsc +
`adp_neighbour` 30 arm within 0.0007 in FSC_free (the coordinates of this run and of the recorded `shf` run agree to that
level on the CPU; L01 differs most). On L09 the coordinates of this
run are not those of the recorded run (flat weights refitted on them: FSC_free 0.5243 against 0.5808 recorded), so its
numbers are not comparable with the record's; on its own coordinates the arms order as fsc + `adp_neighbour` 30 (0.5870)
above fsc (0.5817) above flat (0.5243), where the recorded run had fsc 0.013 above fsc + `adp_neighbour` 30.

## The work - free warning scaled with resolution (2026-12-23)

The report warns when the mean of FSC_work - FSC_free from shell 1 to the half maps' corrected resolution d (the band end,
`work_free_band_a`) exceeds `modelval.work_free_limit(d)` = 0.06 x max(1, d / 3 Å)^3 (0.06 to 3 Å, 0.095 at 3.5 Å,
0.142 at 4 Å, 0.202 at 4.5 Å), written to the report as `work_minus_free_limit`. Before, the limit was 0.05 at every d.
Form: a refinement fits the same number of parameters to fewer Fourier coefficients at a coarser d (their number falls as
d^-3 in a given volume), so the gap of a well-restrained model grows with d. Calibration: on the 16 E cases with flat
shell weights (the arm with the least B freedom) the largest gap / (d / 3 Å)^3 is 0.049 (E19); 0.06 leaves a margin of
about a fifth above it. An exponent of 2 fits the flat cases about as well (largest ratio 0.053, L08); 3 was kept.

Checks (all cases of `records/data/refinemodel-adp-gap.json` but L05, whose halves are not independent; and the runs above):

| arm | cases | flagged with 0.05 | flagged with the scaled limit | smallest margin to the limit |
|---|---|---|---|---|
| flat | 16 E / 9 L (3.4 - 4.5 Å) / 9 D | 2 / 5 / 0 | 0 / 0 / 0 | 0.012 |
| fsc + `adp_neighbour` 30 (the job default) | 16 / 9 / 9 | 3 / 5 / 2 | 0 / 0 / 0 | 0.003 (E19) |
| fsc (the job default before) | 16 / 9 / 9 | 3 / 5 / 4 | 1 / 0 / 0 (E19, 0.070 against 0.068) | |

Overfitted controls (on the four cases above):

| control | E03 | E19 | L01 | L09 |
|---|---|---|---|---|
| job default (as above) | 0.0091 (limit 0.087) | 0.0652 (0.068) | 0.0735 (0.090) | 0.0863 (0.211) |
| B per atom with no restraints (`adp_atom` 0.001, no neighbour pull) refitted on the job's coordinates | 0.0112, FSC_free 0.7318 -> 0.7365 | **0.0734**, FSC_free 0.6092 -> 0.6037 | 0.0846, 0.6461 -> 0.6389 | 0.0874, 0.5863 -> 0.5566 |
| refined with map weight 1000 (geometry nearly off) and the B per atom free | 0.0146, FSC_free 0.7473 | | **0.1133** (limit 0.090), FSC_free 0.6350 | 0.1394 (limit 0.211), FSC_free 0.5933 (recorded default 0.5925) |
| the job's model with waters at noise peaks (10 % of its atoms, 3 - 6 Å from the model) | 0.0117, FSC_free 0.6896 | 0.0656, 0.5960 | | |

(Bold: flagged by the scaled limit. With 0.05 the job default itself is flagged on E19, L01 and L09.)

Readings:
- The scaled limit flags none of the 34 independent restrained refinements of either arm, where 0.05 flagged 7 to 10 of them.
- A refinement whose free FSC fell while the work FSC rose is flagged: L01 with the geometry nearly off (gap +0.040 over the
  default, FSC_free -0.011) and E19 with free B (+0.008, FSC_free -0.006).
- B values with no restraints raise the report's gap by only 0.001 - 0.011 on fixed coordinates: the band runs from shell 1,
  where B changes little; on E03 the free FSC even rose (+0.005), on L01 it fell by 0.007 and on L09 by 0.030 with the gap
  up by 0.011 and 0.001 (the work FSC fell with it), so the gap of a B-only fit is not a clear overfitting signal at any limit that leaves the restrained cases alone. The map-weight-1000 runs on E03 and L09 also kept or raised the
  free FSC (no overfitting there to flag). Waters placed in noise lowered both FSCs (FSC_free -0.04 on E03) and barely moved
  the gap: work - free does not see that kind of error; the free FSC does.
- Not covered: at 4 - 5 Å the only control whose free FSC fell (L09 with free B, -0.030) moved the gap by 0.001 and is not
  flagged; no control there raised the gap, so the limit at 4 - 5 Å (0.14 - 0.28) rests on the restrained cases only.
  The free FSC, not the gap, remains the figure to compare between refinements (the warning says so).

## Flat shells and no neighbour pull as the job default (2026-12-27)

The sections above refit the B values on fixed coordinates and score them with Celeris' or mtriage's FSC. Full RefineModel
runs of the model benchmark (`model-benchmark.md`, section A: 19 EMDB entries, starts `half1_af` = AlphaFold DB models placed
per chain, refined against half map 1 with half map 2 free, and `p1.0` = the deposited model perturbed by 1 Å, refined against
the full map; 34 runs finished in every arm), all at code 1cfcef747 with the B options passed as job settings
(`refinemodel-adp-shells/settings_run.py`), scored by Phenix 2.1-6048 (`scripts/modelrefine_heldout.py score`) and paired by
`refinemodel-adp-shells/compare_defaults.py`. Data: `records/data/refinemodel-adp-shells.json`, key `job_defaults_2026_12_27`.

Medians (free FSC and work - free on the 15 `half1_af` runs, the other columns on all 34):

| arm | free FSC | free CC_mask | CC_mask full map | work - free | MolProbity | clashscore | median B (Å²) |
|---|---|---|---|---|---|---|---|
| flat, `adp_neighbour` 0 (the job default from here) | 0.648 | 0.760 | 0.859 | 0.037 | 1.025 | 1.82 | 63.1 |
| flat, `adp_neighbour` 30 | 0.646 | 0.754 | 0.849 | 0.027 | 1.015 | 1.82 | 57.7 |
| fsc, `adp_neighbour` 30 (the job default before) | 0.640 | 0.741 | 0.832 | 0.066 | 1.02 | 1.80 | 103.3 |
| the benchmark's record run (flat, 0; before the geometry changes of 2026-12-22 / 23) | 0.644 | 0.761 | 0.861 | 0.0375 | 1.14 | 2.58 | 61.4 |

Paired differences, median (range), higher / lower:

| pair | CC_mask full map | work - free | free FSC | MolProbity | clashscore | median B |
|---|---|---|---|---|---|---|
| flat 0 - fsc 30 | +0.021 (-0.021, +0.223), 28 / 6 | -0.019 (-0.049, +0.002), 1 / 14 | -0.011 (-0.070, +0.100), 4 / 11 | 0.00, 11 / 11 | 0.00, 13 / 10 | -38 (-128, +24), 1 / 33 |
| flat 0 - record run | -0.0001, 9 / 22 | +0.0002, 8 / 5 | -0.0002, 6 / 9 | -0.095, 4 / 30 | -0.69, 3 / 31 | +0.1, 20 / 14 |
| flat 30 - flat 0 | -0.007, 1 / 33 | -0.008, 0 / 15 | -0.0006, 7 / 8 | 0.00, 10 / 12 | 0.00, 12 / 13 | -2.8, 3 / 31 |

Arm A of `structor-start.md` (RefineModel of the ModelFromSequence model against the full map, 10 cases), refined again from
the same ModelFromSequence jobs: CC_mask 0.892 (flat, 0) and 0.883 (flat, 30); coverage 0.885 and clashscore 1.5 in both.

Readings:
- In full refinements fsc with the neighbour pull fitted the full map worse (CC_mask -0.021, lower on 28 of 34) with B values
  about 40 Å² higher and a work - free gap nearly twice as large; the free-FSC gain of the fixed-coordinate refits above did
  not carry over to the Phenix-scored full runs (the free FSC was lower on 11 of 15 with flat shells but its median 0.008
  higher, a spread of results rather than a uniform change).
- Flat shells without the pull give back the fit to the map of the benchmark's record run (CC_mask full -0.0001, work - free
  +0.0002, free FSC -0.0002) and keep the gain in geometry made since then (MolProbity -0.10 and clashscore -0.69, lower on 30
  and 31 of 34).
- The neighbour pull on flat shells lowers CC_mask against the full map on 33 of 34 (-0.007) for a smaller gap.
- Applied: RefineModel's defaults are `adp_shells` flat and `adp_neighbour` 0, as refine_model's other
  callers (Structor, FitModel) already had. The fit to the map is that of the earlier default, the geometry gain is kept and
  the work - free gap is the smaller one. `check_adp` now refuses any `adp_neighbour` above 0 with `adp_atom` 0.
