# RefineModel job defaults (flat shells, no neighbour pull): the model rows rerun at gate56

RefineModel's job defaults changed to `adp_shells` flat and `adp_neighbour` 0 (gate56, c569a561f; measurement and reasons:
`refinemodel-adp-shells.md`, last section). Every manuscript row whose numbers come from RefineModel jobs was run again at
c569a561f with the same inputs, harness and scorer as its run at 1cfcef747; the comparison per row is old (1cfcef747) against
new (gate56). Data: `records/data/paper-vs-rerun-gate56.json` (every number of every row, both commits) and one data file per
row named below. Not a manuscript edit.

## Row 67: model benchmark, arm A (RefineModel vs phenix.real_space_refine)

`model-benchmark.md` section A: 19 EMDB entries, starts `half1_af`, `half1_p1.0`, `p1.0`; 53 RefineModel runs (the same 4
`half1_af` starts missing as before); Phenix 2.1-6048 scoring; the Phenix models and scores reused. Arms B - E (FitModel,
ModelFromSequence, DensityModify, ModelValidate) contain no RefineModel job and were copied from the 1cfcef747 run.
Data: `records/data/model-benchmark-gate56.json`.

| number | 1cfcef747 | gate56 |
|---|---|---|
| Rule A: entries passed (primary start) | 16 of 18 | 16 of 18 |
| passed by start: half1_af / half1_p1.0 / p1.0 | 13/15, 13/14, 13/14 | 13/15, 13/14, 14/14 |
| half1_af free FSC: Celeris median; paired difference vs Phenix | 0.640; +0.105 | 0.637; +0.092 |
| half1_af free CC_mask: paired difference vs Phenix | +0.048 | +0.074 |
| half1_af work - free: Celeris median; paired difference vs Phenix | 0.066; +0.041 | 0.037; +0.019 |
| half1_af CC_mask full map: Celeris median; paired difference | 0.800; +0.054 | 0.839; +0.107 |
| half1_af MolProbity; clashscore paired difference | -0.66; -8.51 | -0.65; -9.54 |
| half1_p1.0 free FSC paired difference; work - free paired difference | +0.061; +0.044 | +0.052; +0.016 |
| half1_p1.0 CC_mask full map paired difference | +0.041 | +0.099 |
| p1.0 CC_mask full map paired difference; MolProbity paired difference | +0.044; -0.81 | +0.066; -0.82 |

## M23: Structor start models, arms A (`mfs_ref`) and `afdb_ref`

`structor-start.md`: 10 cases. Arm A (RefineModel of the ModelFromSequence model) and `afdb_ref` (RefineModel of the
AlphaFold DB start) refined again at gate56 from the same ModelFromSequence jobs and AlphaFold DB starts (the 1cfcef747
projects copied); the other arms are the 1cfcef747 jobs, scored again by the same scorer. Data:
`records/data/structor-start-gate56.json`.

| number (median over 10 cases) | 1cfcef747 | gate56 |
|---|---|---|
| A: CC_mask | 0.869 | 0.892 (higher on 8 of 10) |
| A: coverage; rmsd (Å); clashscore | 0.885; 0.612; 1.50 | 0.885; 0.604; 1.47 |
| A: masked map-model FSC 0.5 (Å) | 3.05 | 3.21 |
| `afdb_ref`: CC_mask; coverage; clashscore | 0.866; 0.906; 2.09 | 0.894; 0.914; 2.20 |
| Structor (B) against A on CC_mask: lower / higher | 7 / 3 | 9 / 1 |
| start-model route (C) against A on CC_mask: lower / higher | 6 / 4 | 9 / 1 |

Structor and the start-model route do not run the RefineModel job; their own numbers are unchanged.

## Row 31: ligand refinement in the template-route map

The LIG bundle's `refine_eval` calls `modelrefine.refine_model` directly, which the job defaults do not reach; it was run
again as a check on the final map of the 1cfcef747 route project. Data: `records/data/ligand-refine-gate56.json`.
CC_mask 0.906 / 0.907 (p1.0 / deposited start) at both commits; clashscore 1.51 -> 1.53 and 1.52 -> 1.56; the ligand's Q on
chain L from the p1.0 start 0.598 -> 0.559 and from the deposited start 0.602 -> 0.603: the run-to-run spread of the GPU
refinement on an unchanged code path.

## MR: held-out model refinement (E4 matched geometry, SN5 sets A - C)

`model-refine-heldout` / E4 and SN5: 16 EMDB half-map entries (refined against half map 1, scored against half map 2 with
Phenix 2.1-6048) and the 36-entry sets A - C. Every Celeris stage (R9 grid of map weights, SN5 sets, the Celeris arm of the
Servalcat comparison) refined again at c569a561f; Phenix models and scores reused from the record; Structor rows (not
RefineModel jobs) not rerun. Data: `records/data/mr-heldout-gate56.json` (rerun against the text) and
`records/data/paper-vs-rerun-gate56.json` row `mr` (1cfcef747 against gate56, 228 numbers).

| number (Celeris - Phenix unless stated) | 1cfcef747 | gate56 |
|---|---|---|
| defaults: free FSC, median paired difference; Celeris higher | +0.078; 16 of 16 | +0.066; 16 of 16 |
| defaults: work - free FSC, difference (Celeris larger) | +0.045 | +0.022 |
| defaults: free CC_mask, difference; Celeris higher | +0.041; 16 of 16 | +0.067; 16 of 16 |
| defaults: free Q, difference; Celeris higher | +0.017; 14 of 16 | +0.017; 14 of 16 |
| defaults: MolProbity; clashscore, Celeris median | 0.96; 1.96 | 0.97; 1.99 |
| matched geometry: entries matched; free FSC difference | 15; +0.086 | 15; +0.052 (15 higher, 0 lower) |
| matched geometry: work - free FSC difference | +0.037 | +0.017 |
| tolerances doubled: free FSC difference | +0.075 | +0.056 |
| set A (AlphaFold DB starts): free FSC difference; Celeris higher | +0.110; 32 | +0.094; 31 |
| set B (deposited / perturbed): free FSC difference; Celeris higher | +0.071; 64 | +0.047; 61 |
| set C: CC_mask (full map) difference | +0.051 | +0.080 |
| set A: work - free FSC difference | +0.045 | +0.028 |

## Servalcat comparison (record e4-servalcat-matched-geometry), both arms run

The same 16 cases, inputs, harness and scorer. Celeris arm refined at c569a561f; Servalcat 0.4.142 `refine_spa_norefmac`
run once in this study (one CPU job, two threads per run, CCP4 7.1 monomer library, ten cycles; default weight and seven
fixed weights with `--no_weight_adjust`), every run logged with its command, version, time and the weight it used in each
cycle. Scripts: `refinemodel-defaults-gate56/servalcat_job.sh`, `refinemodel-defaults-gate56/analyze_sv_live.py`. Data:
`records/data/servalcat-matched-geometry-gate56.json`.

Servalcat's own numbers reproduce the earlier record exactly (free FSC median 0.6303, work - free 0.0585, MolProbity 2.99,
clashscore 14.7). Its automatic weight per case lies between 0.92 and 1.57 (median of the first cycles 1.20); for E12 (9tcc,
start p1.0) it is 1.2465 in all ten cycles. The 1cfcef747 column holds that commit's Celeris arm against the Servalcat rows
of the earlier record.

| number (Celeris - Servalcat, median paired) | 1cfcef747 | gate56 |
|---|---|---|
| both at defaults: free FSC; Celeris higher | +0.007; 9 of 16 | -0.004; 7 of 16 (CI -0.012 to +0.007) |
| both at defaults: work - free FSC; Celeris larger | +0.009; 15 of 16 | -0.013; 1 of 16 |
| both at defaults: free CC_mask; Celeris higher | +0.007; 11 of 16 | +0.017; 15 of 16 |
| both at defaults: free Q; Celeris higher | -0.015; 4 of 16 | -0.013; 4 of 16 |
| both at defaults: MolProbity; clashscore (Celeris / Servalcat medians) | 0.97 / 2.99; 2.0 / 14.7 | 0.97 / 2.99; 2.0 / 14.7 |
| Celeris at Servalcat's geometry: free FSC; Celeris higher | +0.012; 12 of 16 | -0.001; 7 of 16 |
| Celeris at Servalcat's geometry: work - free FSC | +0.016 | -0.004 |
| Celeris at Servalcat's geometry: free CC_mask | +0.014 | +0.021 |
| Servalcat at Celeris's geometry | no case matched | no case matched (every Servalcat trial over the angle limit) |
| Servalcat at the trial nearest Celeris's geometry (exploratory): free FSC | — | +0.193 (16 of 16) |

With flat shells Celeris's work - free gap is smaller than Servalcat's in 15 of 16 cases (median 0.043 against 0.059) and
its free CC_mask higher in 15 of 16, at equal free FSC (difference -0.004, interval across zero) and far tighter geometry.

## BLIND: blind RefineModel sets 1 and 2 (row R50_BLIND)

`blind-refinemodel` sets 1 and 2: every Celeris RefineModel run refined again at c569a561f (set 1: 270 of 270 runs
finished, set 2: 266 of 266; none failed, B33 7 of 7 finished), the Phenix and Servalcat models and scores reused, every
Celeris model scored by the blind runs' scorer. Data: `records/data/blind-refinemodel-gate56.json` and
`records/data/paper-vs-rerun-gate56.json` row `blind` (1522 numbers, both commits).

Median paired difference (Celeris - comparator); entries Celeris higher / lower in brackets.

| set, start | vs | free FSC 1cfcef747 -> gate56 | work - free | free CC_mask | CC_mask full map |
|---|---|---|---|---|---|
| 1, half_p | Phenix | +0.101 -> +0.071 (35 / 0 both) | +0.058 -> +0.030 | +0.054 -> +0.082 | +0.064 -> +0.113 |
| 1, half_n | Phenix | +0.078 -> +0.066 (33 / 1 both) | +0.061 -> +0.031 | +0.040 -> +0.071 | +0.052 -> +0.106 |
| 1, half_af | Phenix | +0.161 -> +0.149 (33 / 0 both) | +0.057 -> +0.032 | +0.110 -> +0.151 | +0.125 -> +0.182 |
| 1, half_p | Servalcat | +0.006 (19 / 6) -> -0.014 (2 / 23) | +0.016 -> -0.011 | +0.014 -> +0.042 | -0.012 -> +0.032 |
| 1, half_n | Servalcat | +0.001 (9 / 14) -> -0.026 (0 / 30) | +0.017 -> -0.014 | +0.004 -> +0.030 | -0.014 -> +0.024 |
| 1, half_af | Servalcat | +0.022 (27 / 1) -> -0.003 (16 / 14) | +0.026 -> -0.006 | +0.031 -> +0.059 | +0.002 -> +0.078 |
| 2, half_p | Phenix | +0.065 -> +0.057 (35 / 0 both) | +0.047 -> +0.028 | +0.044 -> +0.065 | +0.057 -> +0.112 |
| 2, half_n | Phenix | +0.055 -> +0.048 (36 / 0 -> 35 / 0) | +0.048 -> +0.027 | +0.035 -> +0.054 | +0.044 -> +0.099 |
| 2, half_af | Phenix | +0.110 -> +0.074 (32 / 0 both) | +0.049 -> +0.027 | +0.066 -> +0.104 | +0.067 -> +0.147 |
| 2, half_p | Servalcat | +0.005 (17 / 4) -> -0.010 (12 / 19) | +0.015 -> -0.013 | +0.015 -> +0.034 | -0.003 -> +0.041 |
| 2, half_n | Servalcat | -0.001 (11 / 10) -> -0.014 (4 / 21) | +0.018 -> -0.013 | +0.006 -> +0.025 | -0.010 -> +0.031 |
| 2, half_af | Servalcat | +0.014 (22 / 1) -> +0.005 (16 / 13) | +0.017 -> -0.010 | +0.018 -> +0.048 | +0.004 -> +0.056 |

MolProbity and clashscore differences are unchanged within 0.03 and 0.1 on every start (set 1 half_p against Phenix
-1.00 and -13.1 at both commits). Celeris's median time per run on set 1 half_p is 68 s (133 s at 1cfcef747, a
different card mix). With flat shells the gate56 Celeris arm reproduces the registered blind arm (free FSC within 0.001
on every start); against the registered claims, claim 4 ("not behind Servalcat on the free half") fails on starts p and n
as it did for the registered arm and holds on af; claim 5 (work - free gap not larger than both comparators') holds on
every start; claim 6 now holds with no Celeris failure.

## Data files in the layout of the 1cfcef747 records

`refinemodel-defaults-gate56/assemble_records.py` writes, from the gate56 rerun outputs, data files in the layout of the
1cfcef747 records, which the manuscript's number marks read: `e4-matched-geometry-gate56.json` (MR stage r9),
`model-refine-heldout-gate56.json` (MR stage sn5), `refinemodel-servalcat-gap-gate56.json` (MR stage sv),
`blind-refinemodel-044-gate56.json` and `blind-refinemodel-2-gate56.json` (R50_BLIND sets 1 and 2, with the run facts
and the free-half controls). File paths are replaced by `<private>`. The same script applied to the 1cfcef747 outputs
gives the 1cfcef747 records except for the keys it adds.

## M25 calibration entry and the M11 model leg (cluster job 97583)

One LSF job (`<manuscript sources>/short/modelrefine_rerun/g56b_job.sh`, one RTX A5000, 37 min) ran the last two RefineModel
rows at c569a561f with the inputs of their earlier runs.

Calibration entry of SN5 (EMD-82349 / PDB 43WQ, half map 1, perturbed start; the R9 pilot commands of AMC 89772 at
c2948e89c, scored by the E4 scorer with Phenix 2.1-6048; Phenix's own calibration geometry not rerun). Data:
`records/data/e4-matched-geometry-calibration-gate56.json` (same per-tag layout as
`e4-matched-geometry-rc2-calibration-2026-12-14.json`, plus the map weight used, MolProbity and any stalled level; no run
stalled).

| map weight (scan) | c2948e89c: bond / angle / free FSC | gate56: bond / angle / free FSC |
|---|---|---|
| default trials, cdl on | 0.0054 / 0.84 / 0.7450 | 0.0043 / 0.77 / 0.7664 (weight 20 chosen) |
| 0.6, cdl on | 0.0025 / 0.60 / 0.5534 | 0.0025 / 0.61 / 0.6214 |
| 1.25, cdl on | 0.0026 / 0.61 / 0.5783 | 0.0026 / 0.61 / 0.6419 |
| 2.5, cdl on | 0.0026 / 0.62 / 0.6305 | 0.0026 / 0.63 / 0.6810 |
| 5, cdl on | 0.0028 / 0.65 / 0.6823 | 0.0028 / 0.65 / 0.7227 |
| 10, cdl on | 0.0031 / 0.69 / 0.7181 | 0.0032 / 0.70 / 0.7525 |
| 20, cdl on | 0.0043 / 0.77 / 0.7402 | 0.0044 / 0.76 / 0.7686 |
| 40, cdl on | 0.0073 / 0.97 / 0.7490 | 0.0073 / 0.98 / 0.7747 |
| default trials, cdl off | 0.0038 / 1.05 / 0.7371 | 0.0031 / 0.94 / 0.7553 (weight 10 chosen) |
| 2.5, cdl off | 0.0029 / 0.85 / 0.6541 | 0.0029 / 0.85 / 0.7037 |
| 5, cdl off | 0.0029 / 0.88 / 0.6979 | 0.0029 / 0.88 / 0.7377 |

Both scans still meet the protocol's angle tolerance on this entry (Phenix 0.85 deg + 0.10): cdl on 0.61 - 0.70 deg at
weights 0.6 - 10, cdl off 0.85 / 0.88 deg at 2.5 / 5.

M11 model leg (Fig. 1a): RefineModel at its defaults on the ImportMap and Structor jobs of the 44a067e5b leg (the leg's
project copied; the settings that differ from that leg's job are adp_neighbour 30 -> 0 and adp_shells fsc -> flat).
C-alpha r.m.s.d. to the 7A4M assembly 0.227 A over 4,126 pairs, MolProbity 0.58, clashscore 0.21, Ramachandran outliers
0.48 %, CC_mask 0.860 (44a067e5b: 0.227 A, 0.58, 0.21, 0.48 %, 0.860). Data: `records/data/live-13508-model-gate56.json`.

## 9VNA: the stalled minimisation behind 0.584 (E4 r9 against the Servalcat study's Celeris arm)

Same start file (byte-identical), same map, same refinement settings; the Servalcat study's arm (stage sv) set
build_side_chains and validate off, which act after refinement (the r9 run's side-chain step tried 0 residues). The two
runs diverge already in the morph stage's shift field (cycle 2 at 8 A: rms 0.95 vs 0.97 A; r9 on an RTX 4500 Ada, sv on
an RTX A5000). In the r9 run every trial at 6.50, 4.55 and 3.25 A was non-finite (checkpoint restored, weight 0.75 kept),
free FSC 0.5843; the sv run refined normally (weight 20), free FSC 0.7159. On 9VNA at gate56, 6 of the 13 r9 runs from the
half-map start (cw0, cw2.5, cw3.5, cw7, cw10, cw10nocdl; none of the 13 from the full-map start p1.0) and 3 of the 7 sv runs
(cw30, cw65, cw140) had at least one level with non-finite trials; on the other cases 1 of 364 r9 runs (9YPF cw14) and 0 of
105 sv runs. Row 67's stall measurement (rm67_stall.sh, 5 repeats each on
one RTX A5000, 2026-12-25): 1cfcef747 5 of 5 stalled (free FSC 0.612), 687ee0885 0 of 5 (0.728).
The same measurement at c569a561f (cluster job 97584, one RTX A5000, row 67's inputs, 2026-12-28): 1 of 5 repeats stalled
(repeat 1: non-finite trials at all three levels, weight 0.75, free FSC 0.5839, MolProbity 2.45); repeats 2-5 refined
normally (weights 14.1 / 20 / 20 / 20, free FSC 0.7089 / 0.7156 / 0.7156 / 0.7160, MolProbity 1.07-1.22). Same code, card,
inputs and settings: the stall is run-to-run non-determinism of the GPU refinement on this entry, not a setting. A second
set of 5 on an RTX 4500 Ada (cluster job 97585) was running when this was written.
