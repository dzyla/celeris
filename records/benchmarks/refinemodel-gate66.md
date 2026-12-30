# RefineModel at gate66 (no stalled minimisations): every model row rerun

gate66 (2f49dd1b7, main) fades a ridden hydrogen's contacts where its placement is singular (`restraints.ride_weights`: the
placing vectors of a flat C-alpha centre; bit-identical where no placing vector is below 0.05). At gate56 (c569a561f) such a
centre could make every weight trial of a level non-finite, so the minimisation kept its checkpoint ("the atoms could not be
moved"). Every manuscript row whose numbers come from RefineModel jobs was run again at 2f49dd1b7 with the inputs, harness
and scorer of its gate56 run (`refinemodel-defaults-gate56.md`); the Phenix and Servalcat models and scores are reused. The
tables give gate56 against gate66. Data: `records/data/paper-vs-rerun-gate66.json` (every number of every row at both
commits, and the stall counts) and one data file per row, written by `refinemodel-gate66/assemble_records.py` in the layout
of the gate56 files. Not a manuscript edit.

## Stalled minimisations

A run counts as stalled when its RefineModel run log was written at the commit and holds "the atoms could not be moved".

| study | gate56 stalled / runs | gate66 stalled / runs |
|---|---|---|
| row 67 model benchmark (arm A) | 1 / 53 (9VNA half1_af) | 0 / 53 |
| M23 Structor start (mfs_ref, afdb_ref) | 0 / 20 | 0 / 20 |
| row 31 ligand refinement | 0 | 0 |
| MR E4 grid of map weights (r9) | 7 / 418 (9VNA 6, 9YPF 1) | 0 / 418 |
| Servalcat comparison, Celeris arm (sv) | 3 / 112 | 0 / 112 |
| MR SN5 sets A - C | 2 / 176 | 0 / 176 |
| blind set 1 | 0 / 276 | 0 / 276 |
| blind set 2 | 0 / 320 | 0 / 320 |
| M25 calibration entry | 0 / 11 | 0 / 11 |
| M11 model leg | 0 / 1 | 0 / 1 |
| all | 13 / 1,387 | 0 / 1,387 |

9VNA half1_af, the entry behind the gate56 stalls: free FSC 0.585 -> 0.714 (row 67), 0.584 -> 0.716 (r9 cw0); the
Servalcat study's arm, which had not stalled, 0.716 -> 0.712.

## Row 67: model benchmark, arm A (RefineModel vs phenix.real_space_refine)

19 EMDB entries, starts `half1_af`, `half1_p1.0`, `p1.0`; 53 RefineModel runs; Phenix 2.1-6048 scoring; Phenix models and
scores reused; arms B - E copied (no RefineModel job). Data: `records/data/model-benchmark-gate66.json`.

| number | gate56 | gate66 |
|---|---|---|
| Rule A: entries passed (primary start) | 16 of 18 | 16 of 18 |
| passed by start: half1_af / half1_p1.0 / p1.0 | 13/15, 13/14, 14/14 | 13/15, 13/14, 14/14 |
| half1_af free FSC: Celeris median; paired difference vs Phenix (better / worse) | 0.637; +0.092 (15 / 0) | 0.648; +0.092 (15 / 0) |
| half1_af free CC_mask: paired difference vs Phenix | +0.074 | +0.074 |
| half1_af work - free: Celeris median; paired difference vs Phenix | 0.037; +0.019 | 0.037; +0.020 |
| half1_af CC_mask full map: Celeris median; paired difference | 0.839; +0.107 | 0.840; +0.107 |
| half1_af MolProbity paired difference; clashscore paired difference (better / worse) | -0.65; -9.54 (14 / 1) | -0.73; -8.27 (13 / 2) |

## M23: Structor start models, arms A (`mfs_ref`) and `afdb_ref`

10 cases; the ModelFromSequence jobs and AlphaFold DB starts of the gate56 run; same scorer. Data:
`records/data/structor-start-gate66.json` (both commits per case).

| number (median over 10 cases) | gate56 | gate66 |
|---|---|---|
| mfs_ref: CC_mask; clashscore; r.m.s.d. to deposited (A) | 0.892; 1.47; 0.604 | 0.892; 1.51; 0.608 |
| afdb_ref: CC_mask; clashscore; r.m.s.d. to deposited (A) | 0.894; 2.20; 0.819 | 0.893; 2.20; 0.829 |
| Structor better than arm A / start better than arm A (cases) | 9 of 10 / 9 of 10 | 9 of 10 / 9 of 10 |

## Row 31: ligand refinement in the template-route map

`modelrefine.refine_model` on the final map of the template-route project. Data: `records/data/ligand-refine-gate66.json`.

| number | gate56 | gate66 |
|---|---|---|
| from p1.0: CC_mask; Q; clashscore | 0.906; 0.574; 1.53 | 0.906; 0.574; 1.68 |
| from p1.0: ligand chain L CC / Q | 0.857 / 0.559 | 0.866 / 0.602 |
| from deposited: CC_mask; Q; clashscore | 0.907; 0.577; 1.56 | 0.907; 0.577; 1.53 |

## MR: held-out model refinement (E4, SN5 sets A - C)

16 EMDB half-map entries (refined against half map 1, scored against half map 2 with Phenix 2.1-6048) and the 36-entry sets
A - C. Data: `records/data/mr-heldout-gate66.json` (rerun against the text), `e4-matched-geometry-gate66.json` (r9),
`model-refine-heldout-gate66.json` (SN5), `refinemodel-servalcat-gap-gate66.json` (sv).

| number (Celeris - Phenix unless stated) | gate56 | gate66 |
|---|---|---|
| defaults: free FSC, median paired difference; Celeris higher | +0.066; 16 of 16 | +0.066; 16 of 16 |
| defaults: work - free FSC, difference (Celeris larger) | +0.022 | +0.022 |
| defaults: free CC_mask, difference; Celeris higher | +0.067; 16 of 16 | +0.067; 16 of 16 |
| defaults: free Q, difference; Celeris higher | +0.017; 14 of 16 | +0.017; 14 of 16 |
| defaults: MolProbity; clashscore, Celeris median | 0.97; 1.99 | 0.96; 1.95 |
| matched geometry: entries matched; free FSC difference | 15; +0.052 (15 higher) | 15; +0.052 (15 higher) |
| matched geometry: work - free FSC difference | +0.017 | +0.018 |
| tolerances doubled: free FSC difference | +0.056 | +0.056 |
| set A (AlphaFold DB starts): free FSC difference; Celeris higher | +0.094; 31 | +0.094; 31 |
| set B (deposited / perturbed): free FSC difference; Celeris higher | +0.047; 61 | +0.047; 62 |
| set C: CC_mask (full map) difference; MolProbity difference | +0.080; -0.73 | +0.080; -0.74 |
| set A: work - free FSC difference | +0.028 | +0.030 |

## Servalcat comparison (record e4-servalcat-matched-geometry)

The 16 cases, inputs, harness and scorer of the gate56 study. Celeris arm refined at 2f49dd1b7; the 128 Servalcat 0.4.142
`refine_spa_norefmac` runs of the gate56 study (default weight and seven fixed weights per case) reused with their scores.
Data: `records/data/servalcat-matched-geometry-gate66.json`.

| number (Celeris - Servalcat, median paired) | gate56 | gate66 |
|---|---|---|
| both at defaults: free FSC; Celeris higher / lower | -0.004; 7 / 9 | -0.003; 7 / 9 |
| both at defaults: work - free FSC; Celeris larger | -0.013; 1 of 16 | -0.014; 1 of 16 |
| both at defaults: work - free, medians Celeris / Servalcat | 0.043 / 0.059 | 0.042 / 0.059 |
| both at defaults: free CC_mask; Celeris higher | +0.017; 15 of 16 | +0.017; 15 of 16 |
| both at defaults: MolProbity; clashscore (Celeris / Servalcat medians) | 0.97 / 2.99; 1.97 / 14.7 | 0.96 / 2.99; 1.89 / 14.7 |
| Celeris at Servalcat's geometry: free FSC; Celeris higher / lower | -0.001; 7 / 9 | -0.000; 8 / 8 |
| Celeris at Servalcat's geometry: work - free FSC | -0.004 | -0.004 |
| Celeris at Servalcat's geometry: free CC_mask | +0.021 | +0.021 |
| Servalcat at Celeris's geometry | no case matched | no case matched |
| Servalcat at the trial nearest Celeris's geometry (exploratory): free FSC | +0.193 (16 of 16) | +0.193 (16 of 16) |

## BLIND: blind RefineModel sets 1 and 2

Every Celeris run refined again at 2f49dd1b7 (set 1: 270 of 270 finished, set 2: 266 of 266, none failed); Phenix and
Servalcat models and scores reused; scored by the blind runs' scorer. Data: `records/data/blind-refinemodel-gate66.json`,
`blind-refinemodel-044-gate66.json`, `blind-refinemodel-2-gate66.json`.

Median paired difference (Celeris - comparator), gate56 -> gate66; entries Celeris higher / lower in brackets.

| set, start | vs | free FSC | work - free | free CC_mask | CC_mask full map |
|---|---|---|---|---|---|
| 1, half_p | Phenix | +0.071 -> +0.071 (35 / 0 both) | +0.030 -> +0.030 | +0.082 -> +0.082 | +0.113 -> +0.114 |
| 1, half_n | Phenix | +0.066 -> +0.068 (33 / 1 both) | +0.031 -> +0.031 | +0.071 -> +0.072 | +0.106 -> +0.108 |
| 1, half_af | Phenix | +0.149 -> +0.150 (33 / 0 both) | +0.032 -> +0.031 | +0.151 -> +0.151 | +0.182 -> +0.182 |
| 1, half_p | Servalcat | -0.014 -> -0.013 (2 / 23 both) | -0.011 -> -0.011 | +0.042 -> +0.042 | +0.032 -> +0.032 |
| 1, half_n | Servalcat | -0.026 (0 / 30) -> -0.024 (0 / 29) | -0.014 -> -0.012 | +0.030 -> +0.030 | +0.024 -> +0.026 |
| 1, half_af | Servalcat | -0.003 -> -0.003 (16 / 14 both) | -0.006 -> -0.006 | +0.059 -> +0.059 | +0.078 -> +0.078 |
| 2, half_p | Phenix | +0.057 -> +0.058 (35 / 0 both) | +0.028 -> +0.028 | +0.065 -> +0.065 | +0.112 -> +0.112 |
| 2, half_n | Phenix | +0.048 -> +0.048 (35 / 0 both) | +0.027 -> +0.027 | +0.054 -> +0.053 | +0.099 -> +0.099 |
| 2, half_af | Phenix | +0.074 -> +0.074 (32 / 0 both) | +0.027 -> +0.027 | +0.104 -> +0.103 | +0.147 -> +0.147 |
| 2, half_p | Servalcat | -0.010 (12 / 19) -> -0.010 (12 / 20) | -0.013 -> -0.013 | +0.034 -> +0.034 | +0.041 -> +0.041 |
| 2, half_n | Servalcat | -0.014 -> -0.014 (4 / 21 both) | -0.013 -> -0.013 | +0.025 -> +0.025 | +0.031 -> +0.031 |
| 2, half_af | Servalcat | +0.005 -> +0.004 (16 / 13 both) | -0.010 -> -0.010 | +0.048 -> +0.047 | +0.056 -> +0.054 |

MolProbity and clashscore differences move by at most 0.05 and 0.25 (set 1 half_p against Phenix -1.01 / -13.06 ->
-0.99 / -13.05). Registered claims on set 1, unchanged from gate56: claim 4 ("not behind Servalcat on the free half")
fails on starts p and n and holds on af; claim 5 (work - free gap not larger than both comparators') holds on every start;
claim 6 holds with no Celeris failure. Set 2 free-half controls (first run / noise control / repeat, free FSC): C01 0.523 /
0.523 / 0.524, C02 0.695 / 0.695 / 0.695, C03 0.691 / 0.691 / 0.692.

## M25 calibration entry and M11 model leg (cluster job 97869)

Data: `records/data/e4-matched-geometry-calibration-gate66.json`, `records/data/live-13508-model-gate66.json`.

| number | gate56 | gate66 |
|---|---|---|
| calibration cw0 (default weight trials): free FSC; bonds (A); angles (deg) | 0.766; 0.0043; 0.77 | 0.766; 0.0043; 0.77 |
| calibration cw0: MolProbity; clashscore | 1.02; 2.42 | 1.01; 2.33 |
| M11: C-alpha r.m.s.d. to PDB 7A4M (A); MolProbity; CC_mask | 0.227; 0.58; 0.860 | 0.227; 0.58; 0.860 |

## M25 run time of the default arm on an idle node (cluster job 98110)

The 16 default runs of `e4-matched-geometry-gate66` (weight 0, the same starts) timed one after the other on one RTX
A5000 of an otherwise idle node (whole-node job; the other three GPUs idle throughout; 4 CPU threads), after one
warm-up run that is not counted. The models are not scored again. Script: `<development scripts>/modelrefine_rerun/rm_time_r9.sh`.
Data: `records/data/e4-matched-geometry-timing-gate66.json`.

| number | shared nodes (scored run) | idle node |
|---|---|---|
| RefineModel default run, median s (16 entries) | 95.15 (mixed RTX 4500 Ada / RTX A5000) | 99.5 (range 49.0 - 142.9) |
| Phenix default run, median s (8 CPU cores, shared workstation, not rerun) | 248.1 | - |
