# RefineModel vs phenix.real_space_refine on 36 held-out EMDB / PDB pairs at both programs' defaults (record model-refine-heldout, Celeris arm run again)

The held-out comparison of record `model-refine-heldout` (36 EMDB / PDB pairs released 2026-09-01 to 2026-11-17, drawn
by a rule fixed before any entry was refined) with the Celeris arm run again at commit daa60cc8a, so that the
comparison at both programs' defaults describes the released defaults. Everything else is that record's: the list, the
five starts per entry, the maps, the resolutions, the Phenix runs, the external scorer and the analysis (sets A, B, C,
paired medians, 10,000 bootstrap resamples of entries, `default_rng(20261117)`). Data file:
`records/data/model-refine-heldout-v040.json` (per-run values as `flow`, `summary`, `by_bin`).

## What was run

- **Celeris**, the `celeris` package at commit `daa60cc8aee7fa01f08b655bf08f07f88f79bcaf`. Each run is one
  RefineModel job through the project queue, at the job's defaults: restraint sigmas equal to the measured spread of the
  restraint library (settings version 7), weight trials to rms bonds 0.010 Å and angles 0.8°, `morph` auto, CDL, peptide
  flips, rotamer search, one B per residue, disulfides from the model's records, and restraints from the PDB Chemical
  Component Dictionary for ligands the library lacks. Two job steps are off, as in `model-refine-heldout`: building side
  chains after the refinement (it would change the atom set, which must match Phenix's for paired scores) and the job's
  own model report (no effect on the model). Command per entry and start:
  ```
  python scripts/model_matched_geometry.py celeris --list <list.json> --data <data> --out <out> --projects <projects> \
      --starts <start> --weights 0 --tag-suffix v040 --settings '{"build_side_chains": false, "validate": false}' <id>
  ```
  176 runs, one GPU each (RTX A5000: 127, RTX 4500 Ada: 49), 4 CPU threads.
- **Phenix 2.1-6048**, not run again: its 176 runs and their external scores are those of `model-refine-heldout`
  (same starts, maps and commands; 162 completed). As a check of the scorer, the 32 Phenix models kept from that run
  were scored again with the same Phenix 2.1-6048 validators: all 448 values (MolProbity score, clashscore,
  Ramachandran outliers and favoured, rotamer outliers, Rama-Z, rms bonds and angles, free FSC, free CC_mask, free Q,
  CC_mask and Q against the full map, Cα RMSD) equal the recorded ones.
- **Scoring** of the new Celeris models: `scripts/modelrefine_heldout.py score` (Phenix 2.1-6048: `phenix.molprobity`,
  `phenix.map_correlations`, cctbx Q-score, `phenix.mtriage`), as in `model-refine-heldout`; analysis:
  `scripts/modelrefine_heldout.py analyze --tag cw0v040 --from-tag phenix`.

## Results

Celeris completed and was scored on 176 of 176 runs; with Phenix's 162, 162 runs on 35 entries are paired, as before.

**Primary endpoint (set A, AlphaFold DB starts refined against half map 1, scored against half map 2):** free FSC
0.555 for Celeris against 0.490 for Phenix, median paired difference +0.044 (95 % interval +0.027 to +0.069, 32 runs
on 32 entries, Celeris higher on 27, lower on 5): a detected difference in Celeris's favour. Free CC_mask +0.043
(+0.027 to +0.078) and free Q +0.029 (+0.025 to +0.057) point the same way.

**From deposited and perturbed starts (set B, half map 1):** free FSC +0.018 (+0.011 to +0.030, 64 runs on 34 entries,
51 higher / 13 lower), free CC_mask +0.015 (+0.006 to +0.028), free Q +0.011 (+0.009 to +0.015). **Full map (set
C):** CC_mask +0.029 (+0.016 to +0.040), Q +0.009 (+0.004 to +0.013), 66 runs on 34 entries.

**Geometry (Phenix's MolProbity):** rms bonds 0.0044 / 0.0046 / 0.0051 Å for Celeris against 0.0040 / 0.0037 /
0.0034 Å for Phenix (sets A / B / C), rms angles 0.87 / 0.88 / 0.88° against 0.74 / 0.78 / 0.76°: Celeris's bond
deviations are 1.1 - 1.5 times Phenix's, its angle deviations 1.1 - 1.2 times. MolProbity score lower for Celeris in
every set (-0.57, -0.63, -0.53; intervals exclude 0; lower on 153 of the 162 paired runs, higher on 7, equal on 2),
clashscore lower (-7.0, -6.1, -5.3), Ramachandran favoured higher (+0.5, +1.7, +1.3 %). Ramachandran outliers: medians
0.11 % (Celeris) and 0.00 % (Phenix); Phenix has fewer in most runs where they differ (Celeris higher in 19 / 36 / 37
runs, lower in 1 / 1 / 1). Rotamer outliers: lower for Celeris by the median (-0.36 to -0.42 %), the intervals reach 0.

**Overfitting:** the work - free FSC gap is larger for Celeris, +0.005 (set A, +0.003 to +0.009) and +0.004 (set B,
+0.002 to +0.008).

**AlphaFold DB starts far from the deposited model:** five starts lie 6 - 21 Å (Cα rms) from the deposited model
(9WTY, 9TXK, 11IB, 27ZK, 9RF3); RefineModel's `morph` stage moves their domains and Phenix's defaults do not (free FSC
0.32 - 0.60 against 0.10 - 0.38). On the 24 AlphaFold DB runs whose start is within 3 Å the median free-FSC difference
is +0.033 (a subset chosen after the first run's results, reported for reading only).

**By resolution (descriptive, 7 - 18 runs a cell):** the free-FSC difference is not detected at 1.8 - 2.5 Å (set A
+0.018, -0.006 to +0.075; set B +0.009, -0.002 to +0.040) nor in set B at 4.0 - 4.5 Å (+0.018, -0.009 to +0.079); it
is detected in the other free-FSC cells.

**Time:** median 97 s per RefineModel job (all runs; one GPU, 4 threads; the job's whole time, reading and writing
included) against 476 s for Phenix (8 cores) on the paired runs of sets B and C. Different machines: not a controlled
speed comparison.

**Reading.** At the defaults of commit daa60cc8a, on 35 structures released after the draw's code was frozen, the models RefineModel
writes fit the half map neither program refined against better than Phenix's, from AlphaFold DB, deposited and perturbed starts alike, with lower
MolProbity and clash scores and bond and angle deviations within 1.5 times Phenix's. Phenix leaves fewer Ramachandran
outliers, and RefineModel fits more of the half map it refines against (a larger work - free gap).

### Flow (runs)

| Set | Starts | Runs planned | Not attempted | Celeris completed | Phenix completed | Celeris scored | Phenix scored | Analysed (both) |
|---|---|---|---|---|---|---|---|---|
| A | half1_af | 36 | 4 | 32 | 32 | 32 | 32 | 32 (32 entries) |
| B | half1_dep, half1_p1.0 | 72 | 0 | 72 | 64 | 72 | 64 | 64 (34 entries) |
| C | dep, p1.0 | 72 | 0 | 72 | 66 | 72 | 66 | 66 (34 entries) |

Failures:

| Run | Program | Reason |
|---|---|---|
| 45ip_p1.0 | Phenix | Bond distance > max_reasonable_bond_distance: 56.7176 > 50: |
| 31ak_p1.0 | Phenix | Unable to determine the linking chiral atoms for atom groups group 1 |
| 31ak_half1_p1.0 | Phenix | Unable to determine the linking chiral atoms for atom groups group 1 |
| 9xha_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_half1_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 50 |
| 9xha_half1_af | both | no AlphaFold DB start (cover 0.0) |
| 9xgx_half1_af | both | no AlphaFold DB start (cover 0.456) |
| 32to_half1_p1.0 | Phenix | Bond distance > max_reasonable_bond_distance: 57.2752 > 50: |
| 9tl5_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9tl5_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9tl5_half1_dep | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9tl5_half1_p1.0 | Phenix | Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 8 |
| 9x9k_half1_p1.0 | Phenix | Bond distance > max_reasonable_bond_distance: 54.8902 > 50: |
| 9rf3_half1_dep | Phenix | exit 1, no message in the log |
| 9v7x_half1_af | both | no AlphaFold DB start (cover 0.0) |
| 9tx4_half1_af | both | no AlphaFold DB start (cover 0.095) |

### A: half 1, AlphaFold DB start: 32 runs on 32 entries

| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |
|---|---|---|---|---|---|---|
| Free FSC (half 2) | 32 | 0.555 | 0.490 | 0.044 | 0.027 to 0.069 | 27 / 5 |
| Free CC_mask (half 2) | 32 | 0.750 | 0.683 | 0.043 | 0.027 to 0.078 | 26 / 6 |
| Free Q (half 2) | 32 | 0.414 | 0.373 | 0.029 | 0.025 to 0.057 | 31 / 1 |
| FSC work - free | 32 | 0.030 | 0.021 | 0.005 | 0.003 to 0.009 | 5 / 26 |
| CC_mask (full map) | 32 | 0.771 | 0.684 | 0.105 | 0.077 to 0.134 | 31 / 1 |
| Q (full map) | 32 | 0.536 | 0.450 | 0.035 | 0.025 to 0.082 | 31 / 1 |
| MolProbity score | 32 | 1.29 | 1.75 | -0.57 | -0.70 to -0.44 | 29 / 2 |
| Clashscore | 32 | 3.81 | 11.07 | -6.98 | -10.20 to -5.20 | 31 / 1 |
| Rama outliers % | 32 | 0.11 | 0.00 | 0.11 | 0.00 to 0.15 | 1 / 19 |
| Rama favoured % | 32 | 98.29 | 97.68 | 0.52 | 0.18 to 0.90 | 24 / 6 |
| Rotamer outliers % | 32 | 1.23 | 1.60 | -0.36 | -0.74 to 0.19 | 20 / 12 |
| Rama-Z (whole) | 32 | 0.12 | 0.99 | -0.82 | -1.23 to -0.46 | - |
| RMS bonds (A) | 32 | 0.0044 | 0.0040 | 0.0006 | -0.0006 to 0.0015 | - |
| RMS angles (deg) | 32 | 0.86 | 0.73 | 0.11 | -0.01 to 0.16 | - |
| CA RMSD to deposited (A) | 32 | 1.81 | 2.03 | -0.13 | -0.32 to -0.06 | - |
| Wall time (s) | 32 | 111 | 337 | -194 | -324 to -108 | 30 / 2 |

### B: half 1, deposited / perturbed: 64 runs on 34 entries

| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |
|---|---|---|---|---|---|---|
| Free FSC (half 2) | 64 | 0.589 | 0.553 | 0.018 | 0.011 to 0.030 | 51 / 13 |
| Free CC_mask (half 2) | 64 | 0.785 | 0.767 | 0.015 | 0.006 to 0.028 | 45 / 19 |
| Free Q (half 2) | 64 | 0.460 | 0.446 | 0.011 | 0.009 to 0.015 | 58 / 6 |
| FSC work - free | 64 | 0.028 | 0.021 | 0.004 | 0.002 to 0.008 | 13 / 50 |
| CC_mask (full map) | 64 | 0.818 | 0.750 | 0.064 | 0.046 to 0.079 | 58 / 6 |
| Q (full map) | 64 | 0.563 | 0.552 | 0.012 | 0.007 to 0.018 | 57 / 7 |
| MolProbity score | 64 | 1.46 | 2.06 | -0.63 | -0.70 to -0.46 | 61 / 2 |
| Clashscore | 64 | 3.70 | 9.80 | -6.12 | -7.87 to -4.64 | 63 / 1 |
| Rama outliers % | 64 | 0.11 | 0.00 | 0.07 | 0.00 to 0.11 | 1 / 36 |
| Rama favoured % | 64 | 97.75 | 95.89 | 1.73 | 1.37 to 2.53 | 63 / 1 |
| Rotamer outliers % | 64 | 1.60 | 2.15 | -0.39 | -0.95 to 0.00 | 39 / 22 |
| Rama-Z (whole) | 64 | -0.24 | -0.34 | 0.08 | -0.43 to 0.39 | - |
| RMS bonds (A) | 64 | 0.0046 | 0.0037 | 0.0008 | 0.0005 to 0.0017 | - |
| RMS angles (deg) | 64 | 0.88 | 0.78 | 0.12 | 0.04 to 0.17 | - |
| CA RMSD to deposited (A) | 64 | 0.40 | 0.34 | 0.04 | 0.00 to 0.06 | - |
| Wall time (s) | 64 | 97 | 476 | -352 | -442 to -251 | 64 / 0 |

### C: full map, deposited / perturbed: 66 runs on 34 entries

| Metric | Runs | Median Celeris | Median Phenix | Median paired difference (C - P) | 95 % CI (entries resampled) | Celeris better / worse |
|---|---|---|---|---|---|---|
| CC_mask (full map) | 66 | 0.844 | 0.804 | 0.029 | 0.016 to 0.040 | 54 / 12 |
| Q (full map) | 66 | 0.586 | 0.572 | 0.009 | 0.004 to 0.013 | 51 / 15 |
| MolProbity score | 66 | 1.33 | 1.86 | -0.53 | -0.64 to -0.44 | 63 / 3 |
| Clashscore | 66 | 2.77 | 8.20 | -5.33 | -6.17 to -3.62 | 64 / 2 |
| Rama outliers % | 66 | 0.11 | 0.00 | 0.09 | 0.00 to 0.13 | 1 / 37 |
| Rama favoured % | 66 | 97.69 | 95.91 | 1.27 | 0.88 to 2.05 | 65 / 0 |
| Rotamer outliers % | 66 | 1.33 | 1.75 | -0.42 | -0.69 to 0.00 | 42 / 20 |
| Rama-Z (whole) | 66 | -0.33 | 0.07 | -0.64 | -1.08 to -0.23 | - |
| RMS bonds (A) | 66 | 0.0051 | 0.0034 | 0.0016 | 0.0010 to 0.0018 | - |
| RMS angles (deg) | 66 | 0.88 | 0.76 | 0.19 | 0.11 to 0.24 | - |
| CA RMSD to deposited (A) | 66 | 0.35 | 0.32 | 0.05 | 0.02 to 0.09 | - |
| Wall time (s) | 66 | 98 | 476 | -380 | -420 to -318 | 66 / 0 |

### By bin (median Celeris / Phenix, paired difference and 95 % CI)

| Bin | Set | Metric | Runs | Celeris / Phenix | Difference | 95 % CI |
|---|---|---|---|---|---|---|
| 1.8-2.5 | A | fsc_h2 | 8 | 0.575 / 0.557 | 0.018 | -0.006 to 0.075 |
| 1.8-2.5 | A | cc_mask_full | 8 | 0.830 / 0.737 | 0.092 | 0.008 to 0.105 |
| 1.8-2.5 | A | q_full | 8 | 0.718 / 0.617 | 0.030 | 0.001 to 0.113 |
| 1.8-2.5 | A | molprobity | 8 | 0.95 / 1.56 | -0.68 | -0.80 to -0.46 |
| 1.8-2.5 | B | fsc_h2 | 15 | 0.647 / 0.620 | 0.009 | -0.002 to 0.040 |
| 1.8-2.5 | B | cc_mask_full | 15 | 0.850 / 0.772 | 0.064 | 0.038 to 0.098 |
| 1.8-2.5 | B | q_full | 15 | 0.743 / 0.730 | 0.009 | 0.003 to 0.019 |
| 1.8-2.5 | B | molprobity | 15 | 0.81 / 1.47 | -0.67 | -0.73 to -0.53 |
| 1.8-2.5 | C | cc_mask_full | 14 | 0.858 / 0.848 | 0.009 | -0.005 to 0.033 |
| 1.8-2.5 | C | q_full | 14 | 0.747 / 0.745 | 0.001 | -0.001 to 0.012 |
| 1.8-2.5 | C | molprobity | 14 | 0.81 / 1.50 | -0.66 | -0.75 to -0.51 |
| 2.5-3.2 | A | fsc_h2 | 8 | 0.547 / 0.490 | 0.052 | 0.020 to 0.103 |
| 2.5-3.2 | A | cc_mask_full | 8 | 0.821 / 0.720 | 0.112 | 0.036 to 0.125 |
| 2.5-3.2 | A | q_full | 8 | 0.558 / 0.485 | 0.050 | 0.034 to 0.174 |
| 2.5-3.2 | A | molprobity | 8 | 1.10 / 1.79 | -0.56 | -1.04 to -0.39 |
| 2.5-3.2 | B | fsc_h2 | 17 | 0.557 / 0.538 | 0.017 | 0.007 to 0.029 |
| 2.5-3.2 | B | cc_mask_full | 17 | 0.829 / 0.774 | 0.050 | 0.022 to 0.084 |
| 2.5-3.2 | B | q_full | 17 | 0.581 / 0.568 | 0.013 | 0.003 to 0.021 |
| 2.5-3.2 | B | molprobity | 17 | 1.37 / 2.22 | -0.80 | -0.93 to -0.59 |
| 2.5-3.2 | C | cc_mask_full | 18 | 0.836 / 0.835 | 0.012 | -0.004 to 0.030 |
| 2.5-3.2 | C | q_full | 18 | 0.607 / 0.609 | 0.009 | 0.001 to 0.015 |
| 2.5-3.2 | C | molprobity | 18 | 1.29 / 1.86 | -0.56 | -0.66 to -0.49 |
| 3.2-4.0 | A | fsc_h2 | 9 | 0.570 / 0.523 | 0.059 | 0.014 to 0.173 |
| 3.2-4.0 | A | cc_mask_full | 9 | 0.733 / 0.671 | 0.077 | 0.031 to 0.225 |
| 3.2-4.0 | A | q_full | 9 | 0.452 / 0.457 | 0.025 | 0.016 to 0.158 |
| 3.2-4.0 | A | molprobity | 9 | 1.45 / 1.97 | -0.54 | -0.70 to -0.22 |
| 3.2-4.0 | B | fsc_h2 | 15 | 0.625 / 0.602 | 0.028 | 0.020 to 0.050 |
| 3.2-4.0 | B | cc_mask_full | 15 | 0.819 / 0.746 | 0.061 | 0.031 to 0.094 |
| 3.2-4.0 | B | q_full | 15 | 0.559 / 0.538 | 0.011 | 0.006 to 0.020 |
| 3.2-4.0 | B | molprobity | 15 | 1.56 / 2.20 | -0.65 | -0.79 to -0.46 |
| 3.2-4.0 | C | cc_mask_full | 16 | 0.853 / 0.810 | 0.031 | 0.024 to 0.049 |
| 3.2-4.0 | C | q_full | 16 | 0.576 / 0.565 | 0.014 | 0.010 to 0.019 |
| 3.2-4.0 | C | molprobity | 16 | 1.39 / 2.04 | -0.56 | -0.78 to -0.38 |
| 4.0-4.5 | A | fsc_h2 | 7 | 0.323 / 0.245 | 0.053 | 0.036 to 0.158 |
| 4.0-4.5 | A | cc_mask_full | 7 | 0.727 / 0.510 | 0.150 | 0.105 to 0.234 |
| 4.0-4.5 | A | q_full | 7 | 0.242 / 0.187 | 0.037 | 0.023 to 0.108 |
| 4.0-4.5 | A | molprobity | 7 | 1.76 / 2.02 | -0.26 | -0.71 to 0.14 |
| 4.0-4.5 | B | fsc_h2 | 17 | 0.373 / 0.368 | 0.018 | -0.009 to 0.079 |
| 4.0-4.5 | B | cc_mask_full | 17 | 0.758 / 0.681 | 0.075 | 0.021 to 0.101 |
| 4.0-4.5 | B | q_full | 17 | 0.294 / 0.291 | 0.016 | 0.005 to 0.023 |
| 4.0-4.5 | B | molprobity | 17 | 1.90 / 2.18 | -0.32 | -0.57 to -0.06 |
| 4.0-4.5 | C | cc_mask_full | 18 | 0.787 / 0.719 | 0.057 | 0.040 to 0.146 |
| 4.0-4.5 | C | q_full | 18 | 0.325 / 0.304 | 0.009 | -0.006 to 0.022 |
| 4.0-4.5 | C | molprobity | 18 | 1.77 / 2.14 | -0.22 | -0.64 to -0.08 |

## Repeat with Celeris 0.4.4 (commit 1cfcef747)

The Celeris arm of the same 36 pairs and 176 planned runs, run again at commit 1cfcef747 (the code of release 0.4.4; the
RefineModel job defaults of that commit, per-atom B factors `adp_atom` 30, side-chain building after refinement and the model
report off as the protocol states) on one NVIDIA RTX A5000 and four CPU threads per run (cluster GPU job 96745, scoring
96746-96749); the Phenix 2.1-6048 arm is that of the protocol's runs (not rerun). Data: `records/data/model-refine-heldout-044.json`
(same schema). Paired runs as above: 32 (A), 64 (B) and 66 (C), 162 in all.

| set | measure | n | Celeris / Phenix | median paired difference (CI) | Celeris better / worse |
|---|---|---|---|---|---|
| A | fsc_h2 | 32 | 0.608 / 0.491 | +0.110 (+0.084 to +0.133) | 32 / 0 |
| A | fsc_work_minus_free | 32 | 0.076 / 0.021 | +0.045 (+0.032 to +0.071) | 0 / 31 |
| A | cc_mask_h2 | 32 | 0.785 / 0.683 | +0.063 (+0.046 to +0.098) | 32 / 0 |
| A | cc_mask_full | 32 | 0.761 / 0.685 | +0.077 (+0.048 to +0.121) | 31 / 1 |
| A | bond | 32 | 0.0039 / 0.0040 | +0.0005 (-0.0012 to +0.0007) |  |
| A | angle | 32 | 0.790 / 0.735 | +0.045 (-0.100 to +0.080) |  |
| A | molprobity | 32 | 1.075 / 1.750 | -0.700 (-0.795 to -0.600) | 31 / 1 |
| A | seconds | 32 | 65.4 / 336.6 | -247.5 (-375.6 to -181.8) | 32 / 0 |
| B | fsc_h2 | 64 | 0.630 / 0.553 | +0.071 (+0.047 to +0.083) | 64 / 0 |
| B | fsc_work_minus_free | 64 | 0.076 / 0.021 | +0.053 (+0.035 to +0.069) | 0 / 63 |
| B | cc_mask_h2 | 64 | 0.798 / 0.768 | +0.030 (+0.023 to +0.038) | 61 / 3 |
| B | cc_mask_full | 64 | 0.788 / 0.750 | +0.041 (+0.030 to +0.053) | 60 / 4 |
| B | bond | 64 | 0.0042 / 0.0037 | +0.0005 (-0.0001 to +0.0007) |  |
| B | angle | 64 | 0.800 / 0.780 | +0.050 (-0.020 to +0.110) |  |
| B | molprobity | 64 | 1.135 / 2.060 | -0.855 (-0.940 to -0.740) | 64 / 0 |
| B | seconds | 64 | 61.3 / 476.3 | -415.1 (-489.1 to -313.7) | 64 / 0 |
| C | cc_mask_full | 66 | 0.867 / 0.804 | +0.051 (+0.035 to +0.068) | 65 / 1 |
| C | bond | 66 | 0.0042 / 0.0034 | +0.0006 (+0.0003 to +0.0010) |  |
| C | angle | 66 | 0.810 / 0.755 | +0.100 (+0.030 to +0.140) |  |
| C | molprobity | 66 | 1.115 / 1.865 | -0.750 (-0.830 to -0.660) | 65 / 0 |
| C | seconds | 66 | 57.8 / 475.8 | -408.8 (-495.2 to -374.4) | 66 / 0 |

- Free FSC from AlphaFold DB starts (A): 0.608 against 0.491, +0.110 (+0.084 to +0.133), higher on 32 of 32 (above: 0.555
  against 0.490, +0.044, higher on 27). On the 24 starts within 3 A of the deposited model +0.088 (above: +0.033).
- Work - free FSC larger for Celeris by 0.045 (0.032 to 0.071) from AlphaFold DB starts, on 31 of 32, and by 0.053 (0.035 to
  0.069) from deposited or perturbed starts against half map 1, on 63 of 64 (above: 0.005 and 0.004).
- Bond and angle medians 1.0 - 1.2 and 1.0 - 1.1 times Phenix's over the three sets (above: 1.1 - 1.5 and 1.1 - 1.2). MolProbity
  score lower on 160 of the 162 paired runs, higher on 1, equal on 1. Ramachandran outliers more than Phenix in 13 (A), 30 (B) and
  28 (C) runs, fewer in 3, 2 and 1 (medians 0.05 against 0.00 % in A).
- Times (A, medians): 65.4 s on one RTX A5000 against Phenix's recorded 336.6 s (8 cores, other machine).
