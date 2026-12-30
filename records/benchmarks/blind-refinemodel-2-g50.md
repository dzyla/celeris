# RefineModel of the 0.4.4 release code on the second blind set (entries seen): the Celeris arms

**Label: blind set 2, Celeris arms rerun at the 0.4.4 release code (1cfcef747; entries seen).** This is not a blind
result. It repeats the Celeris arms of `records/benchmarks/blind-refinemodel-2.md` (protocol
`<development docs>/blind-refinemodel-protocol-2.md`, 40 entries C01 - C40) and of their rerun
`records/benchmarks/blind-refinemodel-2-wc.md` (commit ab3e78176) with the code of the release, commit
`1cfcef74755ed6aa78f756fd84a2f3601617fb1f`, every RefineModel default (settings read back from each job.json: `rama_weight`
4.0, `target_angles_deg` 0.7, `target_bonds_a` 0.01, `adp_atom` 30 on 266 of 266 runs; L1 and L2 as registered).
Nothing was tuned on these entries. The registered record stays the benchmark's result; this page replaces the -2-wc
page as the source of the release's numbers.

What reran: the 266 Celeris runs (40 entries; p, n, af, full map from p), the 24 + 24 L1 / L2 runs of the registered
secondary comparison and the free-half control (C01 - C03: h1 from p with half map 2 replaced by noise, and an unchanged
repeat), each on one cluster RTX 4500 Ada; 266 of 266 finished (median 117 s per run). Reused, not rerun: the Phenix and
Servalcat models, their scores and failures (every weight), the start and deposited-model scores and the wwPDB data of
the registered run. Scorer: the first blind run's code (cec21658c, Phenix 2.1-6048 tools), unchanged.

Data: `records/data/blind-refinemodel-2-g50.json` (same fields as `records/data/blind-refinemodel-2-wc.json`;
`rerun_commit`, `label`, `run_notes`, `control` with the free FSC of the control runs, `runinfo`). Harness:
`scripts/blind_refinemodel2.py` (commands celeris, score, analyze2), tables below by `scripts/blind_refinemodel2_record.py`.

Free-half control: free FSC (h1 runs from p, scored against half map 2) of the first run, the noise run and the repeat:
C01 0.5836 / 0.5836 / 0.5836, C02 0.7012 / 0.7014 / 0.7015, C03 0.6924 / 0.6924 / 0.6925 (largest difference 0.0002).

## The registered claims (protocol 2, section 6)

| claim | start | Celeris - comparator (median, 95 % interval; entries higher / lower) | reading |
|---|---|---|---|
| 1 free FSC above Phenix | p | +0.065 (+0.061 to +0.090; 35 higher, 0 lower of 35) | holds |
| 1 free FSC above Phenix | n | +0.055 (+0.049 to +0.086; 36 higher, 0 lower of 36) | holds |
| 1 free FSC above Phenix | af | +0.110 (+0.060 to +0.141; 32 higher, 0 lower of 32) | holds |
| 2 MolProbity score and clashscore below Phenix | p | MolProbity -1.02 (-1.13 to -0.90; 0 higher, 36 lower of 36); clashscore -13.1 (-15.2 to -10.8; 0 higher, 36 lower of 36) | holds |
| 2 MolProbity score and clashscore below Phenix | n | MolProbity -0.93 (-1.04 to -0.76; 0 higher, 37 lower of 37); clashscore -8.2 (-9.8 to -6.5; 0 higher, 37 lower of 37) | holds |
| 2 MolProbity score and clashscore below Phenix | af | MolProbity -0.72 (-0.80 to -0.57; 1 higher, 31 lower of 32); clashscore -7.5 (-9.9 to -6.5; 1 higher, 31 lower of 32) | holds |
| 3 geometry inside the limits (entries outside) | p | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 1, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 10, angles > 2 deg 7, Rama out > 0.5 % and above start 8, clashscore above start 0 | descriptive |
| 3 geometry inside the limits (entries outside) | n | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 8, angles > 2 deg 9, Rama out > 0.5 % and above start 6, clashscore above start 0 | descriptive |
| 3 geometry inside the limits (entries outside) | af | Celeris: bonds > 0.02 A 1, angles > 2 deg 2, Rama out > 0.5 % and above start 4, clashscore above start 3; Phenix: bonds > 0.02 A 2, angles > 2 deg 0, Rama out > 0.5 % and above start 2, clashscore above start 12; Servalcat: bonds > 0.02 A 10, angles > 2 deg 3, Rama out > 0.5 % and above start 33, clashscore above start 15 | descriptive |
| 3 geometry inside the limits (entries outside) | full | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 2, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 9, angles > 2 deg 18, Rama out > 0.5 % and above start 6, clashscore above start 0 | descriptive |
| 4 not behind Servalcat on the free half | p | +0.005 (+0.001 to +0.014; 17 higher, 4 lower of 34) | holds |
| 4 not behind Servalcat on the free half | n | -0.001 (-0.003 to +0.005; 11 higher, 10 lower of 34) | holds |
| 4 not behind Servalcat on the free half | af | +0.014 (+0.007 to +0.025; 22 higher, 1 lower of 33) | holds |
| 5 no overfitting (work - free) | p | vs Phenix +0.047 (+0.041 to +0.067; 35 higher, 0 lower of 35); vs Servalcat +0.015 (+0.005 to +0.018; 29 higher, 5 lower of 34) | holds |
| 5 no overfitting (work - free) | n | vs Phenix +0.048 (+0.041 to +0.066; 36 higher, 0 lower of 36); vs Servalcat +0.018 (+0.007 to +0.020; 30 higher, 4 lower of 34) | counts against |
| 5 no overfitting (work - free) | af | vs Phenix +0.049 (+0.044 to +0.063; 32 higher, 0 lower of 32); vs Servalcat +0.017 (+0.011 to +0.019; 29 higher, 4 lower of 33) | holds |
| 6 it runs (failed refinements) | all | Celeris 0, Phenix 11, Servalcat 12 | holds |
| 7 C-alphas within 1 A of deposited, above Phenix | af | +0.049 (+0.019 to +0.119; 28 higher, 4 lower of 32) | holds |
| 8 full-map models against the deposited models | full | worse than deposited on 2 (clashscore), 28 (Rama outliers), 39 (rotamer outliers) of 40; Q-score -0.019 (-0.030 to -0.009; 7 higher, 32 lower of 39) | counts against: Ramachandran outliers, rotamer outliers |

## Free FSC and geometry per program (medians over entries)

**p, half maps** (40 entries; failures Celeris 0, Phenix 4, Servalcat 4)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.431 | - | 0.375 | 0.2167 | 13.37 | 6.88 | 76.92 | -6.27 | 18.62 | 370.41 | - | 4.77 | - |
| Celeris | 0.664 | 0.068 | 0.492 | 0.0037 | 0.81 | 0.11 | 97.55 | -0.13 | 2.39 | 2.69 | - | 1.44 | 130 |
| Phenix | 0.587 | 0.022 | 0.483 | 0.0065 | 1.20 | 0.15 | 94.43 | -1.22 | 3.02 | 15.83 | - | 2.42 | 433 |
| Servalcat | 0.644 | 0.062 | 0.493 | 0.0167 | 1.87 | 4.81 | 79.25 | -6.40 | 18.55 | 27.30 | - | 3.60 | 137 |

**n, half maps** (40 entries; failures Celeris 0, Phenix 3, Servalcat 4)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.457 | - | 0.397 | 0.2162 | 13.37 | 6.88 | 76.92 | -6.27 | 14.84 | 303.14 | - | 4.60 | - |
| Celeris | 0.679 | 0.070 | 0.516 | 0.0040 | 0.80 | 0.07 | 97.92 | 0.07 | 0.78 | 2.50 | - | 1.15 | 121 |
| Phenix | 0.605 | 0.023 | 0.495 | 0.0042 | 0.90 | 0.03 | 95.66 | -0.65 | 2.11 | 10.33 | - | 2.06 | 461 |
| Servalcat | 0.672 | 0.063 | 0.514 | 0.0157 | 1.85 | 4.96 | 80.39 | -6.29 | 13.84 | 18.20 | - | 3.35 | 105 |

**af, half maps** (33 entries; failures Celeris 0, Phenix 1, Servalcat 0)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.392 | - | 0.320 | 0.0137 | 1.70 | 0.14 | 97.88 | -0.03 | 0.23 | 16.07 | - | 1.86 | - |
| Celeris | 0.659 | 0.075 | 0.472 | 0.0041 | 0.79 | 0.06 | 98.45 | 0.63 | 0.99 | 3.00 | - | 1.12 | 106 |
| Phenix | 0.553 | 0.019 | 0.395 | 0.0042 | 0.78 | 0.01 | 97.15 | 0.63 | 1.66 | 10.85 | - | 1.80 | 414 |
| Servalcat | 0.639 | 0.056 | 0.452 | 0.0136 | 1.65 | 2.63 | 86.17 | -5.89 | 11.25 | 14.98 | - | 3.15 | 114 |

**p, primary map** (40 entries)

| | cc_mask_full | q_full | emringer | bond | angle | rama_out | rot_out | clash | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.617 | 0.410 | 0.62 | 0.2167 | 13.37 | 6.88 | 18.62 | 370.41 | 4.77 | - |
| Celeris | 0.853 | 0.560 | 2.41 | 0.0037 | 0.81 | 0.14 | 2.29 | 2.10 | 1.28 | 122 |
| Phenix | 0.811 | 0.562 | 1.65 | 0.0063 | 1.23 | 0.16 | 2.93 | 13.31 | 2.33 | 446 |
| Servalcat | 0.775 | 0.592 | 1.73 | 0.0152 | 2.00 | 5.26 | 18.48 | 32.66 | 3.66 | 134 |

## Paired differences, every metric (half maps)

**p**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.065 (+0.061 to +0.090; 35 higher, 0 lower of 35) | +0.005 (+0.001 to +0.014; 17 higher, 4 lower of 34) | +0.067 (+0.047 to +0.089; 32 higher, 0 lower of 32) |
| free_cc_mask | +0.044 (+0.037 to +0.056; 36 higher, 0 lower of 36) | +0.015 (+0.013 to +0.018; 27 higher, 1 lower of 35) | +0.026 (+0.021 to +0.033; 29 higher, 2 lower of 33) |
| free_q | +0.011 (+0.006 to +0.016; 29 higher, 7 lower of 36) | -0.012 (-0.022 to -0.008; 6 higher, 29 lower of 35) | +0.025 (+0.020 to +0.030; 31 higher, 2 lower of 33) |
| work_minus_free | +0.047 (+0.041 to +0.067; 35 higher, 0 lower of 35) | +0.015 (+0.005 to +0.018; 29 higher, 5 lower of 34) | +0.040 (+0.036 to +0.044; 32 higher, 0 lower of 32) |
| cc_mask_full | +0.057 (+0.044 to +0.065; 35 higher, 0 lower of 36) | -0.003 (-0.023 to +0.014; 15 higher, 17 lower of 35) | +0.065 (+0.060 to +0.076; 33 higher, 0 lower of 33) |
| q_full | +0.010 (+0.007 to +0.016; 30 higher, 6 lower of 36) | -0.038 (-0.041 to -0.029; 0 higher, 35 lower of 35) | +0.046 (+0.040 to +0.052; 33 higher, 0 lower of 33) |
| molprobity | -1.02 (-1.13 to -0.90; 0 higher, 36 lower of 36) | -2.19 (-2.26 to -2.02; 0 higher, 36 lower of 36) | +1.13 (+1.03 to +1.22; 33 higher, 0 lower of 33) |
| clash | -13.08 (-15.15 to -10.78; 0 higher, 36 lower of 36) | -24.15 (-29.27 to -22.77; 0 higher, 36 lower of 36) | +11.16 (+8.97 to +12.97; 30 higher, 3 lower of 33) |
| rama_out | +0.00 (-0.05 to +0.06; 17 higher, 14 lower of 36) | -4.67 (-5.82 to -3.21; 0 higher, 36 lower of 36) | +4.20 (+3.48 to +5.75; 33 higher, 0 lower of 33) |
| rama_z | +1.40 (+1.05 to +1.54; 34 higher, 2 lower of 36) | +6.15 (+5.44 to +6.33; 36 higher, 0 lower of 36) | -4.75 (-5.55 to -3.85; 0 higher, 33 lower of 33) |
| rot_out | -0.77 (-1.11 to -0.08; 12 higher, 24 lower of 36) | -15.98 (-16.76 to -14.08; 0 higher, 36 lower of 36) | +14.71 (+13.93 to +16.18; 33 higher, 0 lower of 33) |
| cbeta | -3.00 (-4.25 to -1.50; 5 higher, 29 lower of 36) | -13.75 (-16.50 to -11.00; 0 higher, 36 lower of 36) | +10.50 (+8.50 to +14.00; 33 higher, 0 lower of 33) |
| cablam_out | no pair | no pair | no pair |
| bond | -0.0026 (-0.0037 to -0.0018; 1 higher, 35 lower of 36) | -0.0130 (-0.0146 to -0.0111; 0 higher, 36 lower of 36) | +0.0091 (+0.0078 to +0.0115; 32 higher, 1 lower of 33) |
| angle | -0.40 (-0.48 to -0.32; 2 higher, 34 lower of 36) | -1.06 (-1.11 to -1.02; 0 higher, 36 lower of 36) | +0.69 (+0.62 to +0.76; 33 higher, 0 lower of 33) |
| ca_rmsd | -0.09 (-0.12 to -0.05; 3 higher, 33 lower of 36) | -0.02 (-0.05 to +0.04; 15 higher, 21 lower of 36) | -0.10 (-0.15 to -0.04; 8 higher, 25 lower of 33) |
| ca_within1 | +0.040 (+0.033 to +0.051; 31 higher, 5 lower of 36) | +0.004 (-0.007 to +0.016; 21 higher, 15 lower of 36) | +0.048 (+0.028 to +0.061; 26 higher, 7 lower of 33) |
| chi1_same | +0.057 (+0.048 to +0.069; 36 higher, 0 lower of 36) | +0.067 (+0.057 to +0.081; 35 higher, 1 lower of 36) | -0.013 (-0.022 to -0.001; 11 higher, 22 lower of 33) |
| scrambled_recovered_of_all | -0.161 (-0.187 to -0.118; 0 higher, 36 lower of 36) | +0.247 (+0.222 to +0.284; 36 higher, 0 lower of 36) | -0.431 (-0.464 to -0.380; 0 higher, 33 lower of 33) |
| seconds | -300.20 (-408.85 to -219.53; 0 higher, 36 lower of 36) | -16.23 (-50.23 to +33.05; 16 higher, 20 lower of 36) | -237.90 (-366.93 to -197.75; 0 higher, 33 lower of 33) |

**n**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.055 (+0.049 to +0.086; 36 higher, 0 lower of 36) | -0.001 (-0.003 to +0.005; 11 higher, 10 lower of 34) | +0.060 (+0.044 to +0.095; 33 higher, 0 lower of 33) |
| free_cc_mask | +0.035 (+0.026 to +0.044; 37 higher, 0 lower of 37) | +0.006 (+0.001 to +0.014; 20 higher, 4 lower of 35) | +0.025 (+0.021 to +0.034; 32 higher, 2 lower of 34) |
| free_q | +0.012 (+0.008 to +0.015; 31 higher, 6 lower of 37) | -0.012 (-0.016 to -0.007; 5 higher, 30 lower of 35) | +0.023 (+0.018 to +0.025; 32 higher, 2 lower of 34) |
| work_minus_free | +0.048 (+0.041 to +0.066; 36 higher, 0 lower of 36) | +0.018 (+0.007 to +0.020; 30 higher, 4 lower of 34) | +0.041 (+0.038 to +0.046; 33 higher, 0 lower of 33) |
| cc_mask_full | +0.044 (+0.039 to +0.054; 36 higher, 0 lower of 37) | -0.010 (-0.026 to +0.004; 11 higher, 20 lower of 35) | +0.060 (+0.053 to +0.069; 34 higher, 0 lower of 34) |
| q_full | +0.013 (+0.008 to +0.021; 31 higher, 6 lower of 37) | -0.031 (-0.038 to -0.022; 0 higher, 35 lower of 35) | +0.041 (+0.035 to +0.046; 34 higher, 0 lower of 34) |
| molprobity | -0.93 (-1.04 to -0.76; 0 higher, 37 lower of 37) | -2.17 (-2.32 to -1.99; 0 higher, 36 lower of 36) | +1.24 (+1.01 to +1.46; 34 higher, 0 lower of 34) |
| clash | -8.22 (-9.84 to -6.54; 0 higher, 37 lower of 37) | -15.45 (-17.70 to -13.09; 0 higher, 36 lower of 36) | +7.42 (+4.05 to +9.97; 31 higher, 3 lower of 34) |
| rama_out | +0.01 (+0.00 to +0.05; 19 higher, 9 lower of 37) | -4.65 (-5.28 to -3.08; 0 higher, 36 lower of 36) | +4.71 (+3.11 to +5.45; 34 higher, 0 lower of 34) |
| rama_z | +1.00 (+0.52 to +1.44; 30 higher, 7 lower of 37) | +6.19 (+5.69 to +6.36; 36 higher, 0 lower of 36) | -4.98 (-6.26 to -4.25; 0 higher, 34 lower of 34) |
| rot_out | -1.29 (-1.61 to -0.92; 2 higher, 35 lower of 37) | -12.87 (-14.23 to -10.21; 0 higher, 36 lower of 36) | +11.27 (+8.93 to +13.10; 34 higher, 0 lower of 34) |
| cbeta | +0.00 (+0.00 to +0.00; 5 higher, 6 lower of 37) | -9.00 (-11.50 to -7.00; 0 higher, 36 lower of 36) | +8.50 (+7.00 to +12.50; 34 higher, 0 lower of 34) |
| cablam_out | no pair | no pair | no pair |
| bond | +0.0001 (-0.0005 to +0.0003; 21 higher, 16 lower of 37) | -0.0111 (-0.0129 to -0.0089; 0 higher, 36 lower of 36) | +0.0111 (+0.0093 to +0.0124; 34 higher, 0 lower of 34) |
| angle | -0.09 (-0.13 to -0.04; 8 higher, 28 lower of 37) | -1.05 (-1.14 to -0.98; 0 higher, 36 lower of 36) | +1.01 (+0.93 to +1.08; 34 higher, 0 lower of 34) |
| ca_rmsd | -0.03 (-0.09 to -0.02; 8 higher, 29 lower of 37) | -0.02 (-0.08 to +0.03; 15 higher, 20 lower of 36) | -0.04 (-0.09 to +0.03; 13 higher, 21 lower of 34) |
| ca_within1 | +0.021 (+0.006 to +0.036; 30 higher, 7 lower of 37) | +0.009 (-0.001 to +0.015; 23 higher, 13 lower of 36) | +0.011 (+0.002 to +0.028; 24 higher, 10 lower of 34) |
| chi1_same | +0.110 (+0.101 to +0.136; 37 higher, 0 lower of 37) | +0.033 (+0.014 to +0.043; 30 higher, 6 lower of 36) | +0.096 (+0.075 to +0.102; 33 higher, 1 lower of 34) |
| scrambled_recovered_of_all | no pair | no pair | no pair |
| seconds | -321.85 (-369.00 to -239.55; 0 higher, 37 lower of 37) | +11.82 (+3.20 to +29.60; 24 higher, 12 lower of 36) | -288.43 (-357.80 to -238.10; 0 higher, 34 lower of 34) |

**af**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.110 (+0.060 to +0.141; 32 higher, 0 lower of 32) | +0.014 (+0.007 to +0.025; 22 higher, 1 lower of 33) | +0.089 (+0.051 to +0.105; 32 higher, 0 lower of 32) |
| free_cc_mask | +0.066 (+0.041 to +0.107; 32 higher, 0 lower of 32) | +0.017 (+0.010 to +0.050; 25 higher, 1 lower of 33) | +0.042 (+0.027 to +0.051; 28 higher, 3 lower of 32) |
| free_q | +0.020 (+0.015 to +0.036; 28 higher, 4 lower of 32) | -0.007 (-0.010 to +0.004; 13 higher, 20 lower of 33) | +0.030 (+0.021 to +0.047; 30 higher, 2 lower of 32) |
| work_minus_free | +0.049 (+0.044 to +0.063; 32 higher, 0 lower of 32) | +0.017 (+0.011 to +0.019; 29 higher, 4 lower of 33) | +0.039 (+0.029 to +0.042; 31 higher, 1 lower of 32) |
| cc_mask_full | +0.067 (+0.047 to +0.128; 32 higher, 0 lower of 32) | +0.004 (-0.019 to +0.013; 16 higher, 15 lower of 33) | +0.079 (+0.067 to +0.097; 31 higher, 1 lower of 32) |
| q_full | +0.023 (+0.016 to +0.043; 25 higher, 7 lower of 32) | -0.024 (-0.028 to -0.012; 9 higher, 24 lower of 33) | +0.056 (+0.040 to +0.066; 31 higher, 1 lower of 32) |
| molprobity | -0.72 (-0.80 to -0.57; 1 higher, 31 lower of 32) | -1.91 (-2.03 to -1.82; 0 higher, 33 lower of 33) | +1.28 (+1.10 to +1.45; 31 higher, 1 lower of 32) |
| clash | -7.48 (-9.95 to -6.47; 1 higher, 31 lower of 32) | -11.05 (-13.58 to -8.90; 1 higher, 32 lower of 33) | +3.83 (+1.75 to +5.62; 23 higher, 9 lower of 32) |
| rama_out | +0.00 (+0.00 to +0.00; 10 higher, 9 lower of 32) | -2.37 (-3.09 to -1.99; 1 higher, 32 lower of 33) | +2.25 (+1.95 to +3.13; 32 higher, 0 lower of 32) |
| rama_z | +0.02 (-0.31 to +0.41; 16 higher, 16 lower of 32) | +6.25 (+5.99 to +6.51; 33 higher, 0 lower of 33) | -6.29 (-7.03 to -5.36; 0 higher, 32 lower of 32) |
| rot_out | -0.47 (-0.84 to +0.01; 11 higher, 21 lower of 32) | -9.89 (-11.85 to -7.41; 1 higher, 32 lower of 33) | +8.72 (+7.81 to +11.65; 32 higher, 0 lower of 32) |
| cbeta | +0.00 (+0.00 to +0.00; 4 higher, 9 lower of 32) | -2.00 (-4.00 to -2.00; 4 higher, 28 lower of 33) | +2.00 (+2.00 to +3.50; 24 higher, 5 lower of 32) |
| cablam_out | no pair | no pair | no pair |
| bond | -0.0002 (-0.0011 to +0.0006; 15 higher, 17 lower of 32) | -0.0094 (-0.0129 to -0.0078; 0 higher, 33 lower of 33) | +0.0085 (+0.0066 to +0.0123; 30 higher, 2 lower of 32) |
| angle | +0.02 (-0.05 to +0.07; 18 higher, 14 lower of 32) | -0.84 (-0.87 to -0.78; 2 higher, 31 lower of 33) | +0.79 (+0.65 to +0.89; 30 higher, 2 lower of 32) |
| ca_rmsd | -0.19 (-0.60 to -0.07; 4 higher, 28 lower of 32) | -0.02 (-0.19 to +0.01; 14 higher, 18 lower of 33) | -0.12 (-0.19 to -0.03; 6 higher, 26 lower of 32) |
| ca_within1 | +0.049 (+0.019 to +0.119; 28 higher, 4 lower of 32) | -0.000 (-0.009 to +0.034; 16 higher, 17 lower of 33) | +0.048 (+0.025 to +0.096; 28 higher, 4 lower of 32) |
| chi1_same | +0.039 (+0.026 to +0.056; 28 higher, 4 lower of 32) | +0.041 (+0.031 to +0.052; 30 higher, 3 lower of 33) | +0.001 (-0.013 to +0.026; 17 higher, 15 lower of 32) |
| scrambled_recovered_of_all | no pair | no pair | no pair |
| seconds | -294.68 (-379.50 to -237.70; 0 higher, 32 lower of 32) | -14.60 (-22.15 to -0.65; 11 higher, 22 lower of 33) | -260.95 (-339.35 to -213.57; 0 higher, 32 lower of 32) |

## By resolution stratum and content (free FSC, half maps; primary map: CC_mask)

| arm | group | entries | Celeris - Phenix | Celeris - Servalcat |
|---|---|---|---|---|
| half_p | 2.5-3.0 | 8 | +0.063 (+0.037 to +0.090; 8 higher, 0 lower of 8) | -0.001 (-0.006 to +0.016; 1 higher, 2 lower of 6) |
| half_p | 3.0-3.5 | 20 | +0.058 (+0.046 to +0.065; 16 higher, 0 lower of 16) | +0.008 (+0.001 to +0.014; 9 higher, 1 lower of 16) |
| half_p | 3.5-4.5 | 12 | +0.133 (+0.116 to +0.146; 11 higher, 0 lower of 11) | +0.014 (-0.001 to +0.024; 7 higher, 1 lower of 12) |
| half_p | protein only | 15 | +0.065 (+0.061 to +0.126; 13 higher, 0 lower of 13) | +0.007 (-0.001 to +0.017; 7 higher, 0 lower of 14) |
| half_p | nucleic acid | 5 | +0.083 (+0.037 to +0.205; 5 higher, 0 lower of 5) | +0.006 (-0.007 to +0.030; 3 higher, 1 lower of 5) |
| half_p | glycans | 7 | +0.111 (+0.060 to +0.159; 6 higher, 0 lower of 6) | +0.015 (-0.005 to +0.030; 3 higher, 1 lower of 5) |
| half_p | ligands | 22 | +0.065 (+0.053 to +0.083; 19 higher, 0 lower of 19) | +0.004 (-0.003 to +0.016; 7 higher, 4 lower of 17) |
| half_n | 2.5-3.0 | 8 | +0.059 (+0.033 to +0.086; 8 higher, 0 lower of 8) | -0.005 (-0.017 to +0.004; 1 higher, 3 lower of 6) |
| half_n | 3.0-3.5 | 20 | +0.048 (+0.043 to +0.055; 16 higher, 0 lower of 16) | -0.000 (-0.003 to +0.003; 3 higher, 3 lower of 16) |
| half_n | 3.5-4.5 | 12 | +0.121 (+0.104 to +0.147; 12 higher, 0 lower of 12) | +0.008 (-0.011 to +0.014; 7 higher, 4 lower of 12) |
| half_n | protein only | 15 | +0.069 (+0.042 to +0.122; 14 higher, 0 lower of 14) | -0.001 (-0.007 to +0.010; 6 higher, 4 lower of 14) |
| half_n | nucleic acid | 5 | +0.078 (+0.033 to +0.188; 5 higher, 0 lower of 5) | +0.002 (-0.016 to +0.038; 1 higher, 2 lower of 5) |
| half_n | glycans | 7 | +0.100 (+0.055 to +0.151; 6 higher, 0 lower of 6) | +0.009 (-0.018 to +0.020; 3 higher, 1 lower of 5) |
| half_n | ligands | 22 | +0.055 (+0.048 to +0.078; 19 higher, 0 lower of 19) | -0.002 (-0.007 to +0.003; 3 higher, 6 lower of 17) |
| half_af | 2.5-3.0 | 6 | +0.091 (+0.041 to +0.155; 6 higher, 0 lower of 6) | +0.009 (-0.035 to +0.054; 3 higher, 1 lower of 6) |
| half_af | 3.0-3.5 | 16 | +0.048 (+0.047 to +0.107; 15 higher, 0 lower of 15) | +0.011 (+0.002 to +0.026; 11 higher, 0 lower of 16) |
| half_af | 3.5-4.5 | 11 | +0.149 (+0.116 to +0.219; 11 higher, 0 lower of 11) | +0.024 (+0.002 to +0.075; 8 higher, 0 lower of 11) |
| half_af | protein only | 11 | +0.116 (+0.048 to +0.170; 11 higher, 0 lower of 11) | +0.007 (-0.001 to +0.059; 6 higher, 0 lower of 11) |
| half_af | nucleic acid | 4 | +0.072 (+0.051 to +0.151; 3 higher, 0 lower of 3) | +0.023 (-0.001 to +0.030; 3 higher, 0 lower of 4) |
| half_af | glycans | 6 | +0.139 (+0.045 to +0.302; 6 higher, 0 lower of 6) | +0.020 (+0.005 to +0.169; 5 higher, 0 lower of 6) |
| half_af | ligands | 19 | +0.094 (+0.048 to +0.163; 18 higher, 0 lower of 18) | +0.014 (+0.002 to +0.030; 13 higher, 1 lower of 19) |
| full_p | 2.5-3.0 | 8 | +0.051 (+0.020 to +0.057; 8 higher, 0 lower of 8) | +0.124 (+0.008 to +0.273; 5 higher, 0 lower of 6) |
| full_p | 3.0-3.5 | 20 | +0.038 (+0.032 to +0.062; 16 higher, 1 lower of 17) | +0.069 (+0.010 to +0.151; 14 higher, 2 lower of 17) |
| full_p | 3.5-4.5 | 12 | +0.096 (+0.074 to +0.167; 12 higher, 0 lower of 12) | +0.072 (+0.018 to +0.147; 10 higher, 2 lower of 12) |
| full_p | protein only | 15 | +0.085 (+0.054 to +0.102; 15 higher, 0 lower of 15) | +0.130 (+0.024 to +0.252; 12 higher, 2 lower of 15) |
| full_p | nucleic acid | 5 | +0.057 (+0.018 to +0.114; 5 higher, 0 lower of 5) | +0.050 (+0.010 to +0.232; 5 higher, 0 lower of 5) |
| full_p | glycans | 7 | +0.062 (+0.033 to +0.147; 6 higher, 0 lower of 6) | +0.052 (+0.012 to +0.166; 5 higher, 0 lower of 5) |
| full_p | ligands | 22 | +0.049 (+0.032 to +0.062; 18 higher, 1 lower of 19) | +0.052 (+0.012 to +0.143; 14 higher, 2 lower of 17) |

## Against the deposited models (full-map models from p; local tools)

| metric | Celeris - deposited | Phenix - deposited | Servalcat - deposited | local tools - published report (deposited) |
|---|---|---|---|---|
| clash | -4.07 (-6.07 to -2.75; 2 higher, 38 lower of 40) | +6.20 (+4.04 to +8.83; 35 higher, 2 lower of 37) | +24.11 (+20.68 to +27.98; 35 higher, 1 lower of 36) | -0.06 (-0.08 to -0.01; 7 higher, 26 lower of 40) |
| rama_out | +0.10 (+0.06 to +0.14; 28 higher, 4 lower of 40) | +0.11 (+0.09 to +0.17; 26 higher, 4 lower of 37) | +4.96 (+3.22 to +6.04; 36 higher, 0 lower of 36) | +0.00 (+0.00 to +0.00; 0 higher, 2 lower of 40) |
| rot_out | +1.89 (+1.52 to +2.27; 39 higher, 1 lower of 40) | +2.43 (+1.99 to +2.85; 33 higher, 3 lower of 37) | +17.57 (+16.62 to +18.77; 36 higher, 0 lower of 36) | +0.00 (+0.00 to +0.00; 1 higher, 0 lower of 40) |
| molprobity | -0.32 (-0.43 to -0.21; 5 higher, 35 lower of 40) | +0.69 (+0.50 to +0.86; 36 higher, 1 lower of 37) | +1.96 (+1.78 to +2.20; 36 higher, 0 lower of 36) | - |
| q_full | -0.019 (-0.030 to -0.009; 7 higher, 32 lower of 39) | -0.023 (-0.037 to -0.011; 3 higher, 34 lower of 37) | +0.007 (-0.002 to +0.017; 22 higher, 13 lower of 35) | +0.101 (+0.095 to +0.103; 39 higher, 0 lower of 39) |
| emringer | -0.20 (-0.41 to +0.03; 15 higher, 24 lower of 39) | -0.76 (-1.03 to -0.29; 4 higher, 33 lower of 37) | -0.69 (-0.93 to -0.51; 3 higher, 32 lower of 35) | - |
| cc_mask_full | +0.040 (+0.035 to +0.065; 36 higher, 3 lower of 39) | -0.008 (-0.025 to +0.005; 14 higher, 23 lower of 37) | -0.006 (-0.053 to +0.025; 17 higher, 18 lower of 35) | - |
| d_fsc_model_05 | -0.09 (-0.17 to -0.05; 5 higher, 33 lower of 38) | +0.03 (+0.00 to +0.05; 23 higher, 10 lower of 36) | -0.07 (-0.14 to -0.04; 7 higher, 27 lower of 34) | - |
| rama_z | +0.35 (-0.26 to +1.34; 24 higher, 16 lower of 40) | -0.50 (-1.30 to +0.15; 16 higher, 21 lower of 37) | -4.89 (-5.79 to -3.34; 0 higher, 36 lower of 36) | - |
| bond | -0.0018 (-0.0026 to -0.0011; 6 higher, 34 lower of 40) | +0.0005 (-0.0019 to +0.0034; 20 higher, 17 lower of 37) | +0.0086 (+0.0072 to +0.0109; 36 higher, 0 lower of 36) | - |
| angle | -0.21 (-0.28 to -0.17; 1 higher, 39 lower of 40) | +0.10 (-0.06 to +0.31; 22 higher, 15 lower of 37) | +0.94 (+0.80 to +1.02; 36 higher, 0 lower of 36) | - |

## Failures

- C07 half_p Phenix: h2: exit 1, no message in the log
- C18 half_p Phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 92; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 92
- C18 half_n Phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 92; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 92
- C18 full_p Phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 92
- C20 half_p Servalcat: h1: Error: Provide restraint cif file(s) for X9T; h2: Error: Provide restraint cif file(s) for X9T
- C20 half_n Servalcat: h1: Error: Provide restraint cif file(s) for X9T; h2: Error: Provide restraint cif file(s) for X9T
- C20 full_p Servalcat: Error: Provide restraint cif file(s) for X9T
- C22 half_p Servalcat: h1: Error: Provide restraint cif file(s) for YQ1; h2: Error: Provide restraint cif file(s) for YQ1
- C22 half_n Servalcat: h1: Error: Provide restraint cif file(s) for YQ1; h2: Error: Provide restraint cif file(s) for YQ1
- C22 full_p Servalcat: Error: Provide restraint cif file(s) for YQ1
- C27 half_af Phenix: h2: Bond distance > max_reasonable_bond_distance: 68.8171 > 50:
- C37 half_p Servalcat: h1: Error: Provide restraint cif file(s) for 8Z9; h2: Error: Provide restraint cif file(s) for 8Z9
- C37 half_n Servalcat: h1: Error: Provide restraint cif file(s) for 8Z9; h2: Error: Provide restraint cif file(s) for 8Z9
- C37 full_p Servalcat: Error: Provide restraint cif file(s) for 8Z9
- C39 half_p Phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2
- C39 half_p Servalcat: h1: Error: Provide restraint cif file(s) for ABU; h2: Error: Provide restraint cif file(s) for ABU
- C39 half_n Phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2
- C39 half_n Servalcat: h1: Error: Provide restraint cif file(s) for ABU; h2: Error: Provide restraint cif file(s) for ABU
- C39 full_p Phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 2
- C39 full_p Servalcat: Error: Provide restraint cif file(s) for ABU
- C40 half_p Phenix: h1: Unknown chemical element type: "HETATM16526 UNK UNX A 802 .*. X "; h2: Unknown chemical element type: "HETATM16526 UNK UNX A 802 .*. X "
- C40 half_n Phenix: h1: Unknown chemical element type: "HETATM16526 UNK UNX A 802 .*. X "; h2: Unknown chemical element type: "HETATM16526 UNK UNX A 802 .*. X "
- C40 full_p Phenix: Unknown chemical element type: "HETATM16526 UNK UNX A 802 .*. X "

## Free-half control (Celeris, h1 from p; half map 2 replaced by noise, and an unchanged repeat)

| case | noise run: largest / rms displacement (A) | repeat: largest / rms (A) |
|---|---|---|
| C01 | 0.000 / 0.0000 | 0.000 / 0.0000 |
| C02 | 7.620 / 0.1740 | 7.090 / 0.1570 |
| C03 | 0.019 / 0.0025 | 0.023 / 0.0047 |

## Secondary: free FSC against geometry (12 entries, start p, half maps)

Entries: C01, C02, C03, C04, C06, C08, C10, C13, C14, C18, C19, C21. Geometry-matched Servalcat point (closest median rms bonds to Celeris's default): Servalcat w x 0.2.

| point | failed | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0 | 0.674 | 0.061 | 0.472 | 0.0036 | 0.81 | 0.21 | -0.27 | 2.46 | 2.98 | - | 1.48 | 123 |
| Celeris L1 | 0 | 0.674 | 0.064 | 0.490 | 0.0052 | 0.99 | 0.62 | -2.27 | 3.73 | 4.28 | - | 2.04 | 143 |
| Celeris L2 | 0 | 0.667 | 0.060 | 0.482 | 0.0068 | 1.15 | 1.24 | -3.51 | 3.34 | 4.35 | - | 2.11 | 139 |
| Servalcat | 0 | 0.656 | 0.056 | 0.497 | 0.0135 | 1.83 | 5.56 | -6.19 | 17.90 | 32.93 | - | 3.62 | 183 |
| Servalcat w x 0.5 | 0 | 0.644 | 0.045 | 0.485 | 0.0114 | 1.46 | 3.23 | -6.07 | 11.46 | 14.20 | - | 3.15 | 106 |
| Servalcat w x 0.2 | 0 | 0.603 | 0.030 | 0.462 | 0.0080 | 1.27 | 2.56 | -6.27 | 6.12 | 5.11 | - | 2.55 | 101 |
| Servalcat w x 0.05 | 0 | 0.485 | 0.016 | 0.370 | 0.0081 | 1.21 | 2.54 | -6.51 | 3.46 | 2.11 | - | 2.08 | 104 |
| Phenix | 1 | 0.553 | 0.019 | 0.469 | 0.0063 | 1.24 | 0.21 | -2.07 | 3.94 | 17.23 | - | 2.56 | 454 |

| point | free FSC - Celeris default | free FSC - Servalcat default | bonds - Celeris default | clashscore - Celeris default |
|---|---|---|---|---|
| Celeris | - | +0.005 (-0.001 to +0.020; 6 higher, 1 lower of 12) | - | - |
| Celeris L1 | +0.004 (-0.001 to +0.007; 5 higher, 2 lower of 12) | +0.010 (+0.004 to +0.021; 9 higher, 1 lower of 12) | +0.0014 (+0.0011 to +0.0021; 12 higher, 0 lower of 12) | +0.8 (+0.6 to +1.4; 12 higher, 0 lower of 12) |
| Celeris L2 | -0.003 (-0.013 to +0.004; 3 higher, 4 lower of 12) | +0.003 (-0.009 to +0.017; 4 higher, 4 lower of 12) | +0.0031 (+0.0023 to +0.0039; 12 higher, 0 lower of 12) | +1.2 (+0.8 to +1.6; 12 higher, 0 lower of 12) |
| Servalcat | -0.005 (-0.020 to +0.001; 1 higher, 6 lower of 12) | - | +0.0100 (+0.0073 to +0.0152; 12 higher, 0 lower of 12) | +30.0 (+23.8 to +32.6; 12 higher, 0 lower of 12) |
| Servalcat w x 0.5 | -0.032 (-0.039 to -0.020; 0 higher, 12 lower of 12) | -0.021 (-0.025 to -0.013; 0 higher, 11 lower of 12) | +0.0077 (+0.0053 to +0.0105; 12 higher, 0 lower of 12) | +9.7 (+9.1 to +13.7; 12 higher, 0 lower of 12) |
| Servalcat w x 0.2 | -0.068 (-0.099 to -0.054; 0 higher, 12 lower of 12) | -0.062 (-0.085 to -0.044; 0 higher, 12 lower of 12) | +0.0046 (+0.0034 to +0.0087; 12 higher, 0 lower of 12) | +2.4 (+0.3 to +2.8; 9 higher, 3 lower of 12) |
| Servalcat w x 0.05 | -0.172 (-0.244 to -0.142; 0 higher, 12 lower of 12) | -0.164 (-0.228 to -0.128; 0 higher, 12 lower of 12) | +0.0045 (+0.0036 to +0.0066; 12 higher, 0 lower of 12) | -0.5 (-1.9 to +0.2; 3 higher, 9 lower of 12) |
| Phenix | -0.090 (-0.133 to -0.062; 0 higher, 11 lower of 11) | -0.095 (-0.120 to -0.052; 0 higher, 11 lower of 11) | +0.0024 (+0.0014 to +0.0047; 11 higher, 0 lower of 11) | +15.2 (+13.3 to +17.4; 11 higher, 0 lower of 11) |

## Entries

| case | EMDB | PDB | resolution (A) | atoms | box | content | free FSC p: start / Celeris / Phenix / Servalcat |
|---|---|---|---|---|---|---|---|
| C01 | EMD-13200 | 7P5J | 4.0 | 6250 | 220 | glycans, ligands | 0.417 / 0.584 / 0.451 / 0.553 |
| C02 | EMD-4983 | 6RQJ | 3.5 | 14971 | 288 | glycans | 0.480 / 0.701 / 0.568 / 0.685 |
| C03 | EMD-34095 | 7YTY | 3.5 | 7608 | 384 | protein only | 0.470 / 0.697 / 0.581 / 0.701 |
| C04 | EMD-34746 | 8HGS | 3.81 | 10080 | 384 | glycans, ligands | 0.376 / 0.702 / 0.518 / 0.678 |
| C05 | EMD-33169 | 7XF5 | 3.9 | 9640 | 256 | protein only | 0.372 / 0.616 / 0.448 / 0.618 |
| C06 | EMD-16120 | 8BMP | 3.2 | 7794 | 256 | ligands | 0.493 / 0.681 / 0.626 / 0.672 |
| C07 | EMD-28552 | 8ERC | 3.7 | 3510 | 240 | protein only | 0.309 / 0.603 / FAILED / 0.581 |
| C08 | EMD-35145 | 8I38 | 2.9 | 8122 | 280 | protein only | 0.327 / 0.603 / 0.526 / 0.601 |
| C09 | EMD-27494 | 8DL0 | 4.1 | 10377 | 256 | protein only | 0.308 / 0.371 / 0.317 / 0.369 |
| C10 | EMD-22642 | 7K24 | 2.9 | 13750 | 300 | protein only | 0.435 / 0.706 / 0.645 / 0.709 |
| C11 | EMD-23019 | 7KSL | 3.5 | 18306 | 160 | ligands | 0.515 / 0.748 / 0.604 / 0.748 |
| C12 | EMD-17152 | 8OSG | 3.8 | 14536 | 288 | ligands | 0.447 / 0.582 / 0.513 / 0.588 |
| C13 | EMD-35631 | 8IP4 | 2.7 | 12933 | 260 | ligands | 0.350 / 0.667 / 0.602 / 0.639 |
| C14 | EMD-14582 | 7ZAY | 2.8 | 9339 | 320 | glycans, ligands | 0.312 / 0.557 / 0.467 / 0.562 |
| C15 | EMD-25524 | 7SYF | 4.2 | 11108 | 156 | protein only | 0.331 / 0.551 / 0.405 / 0.539 |
| C16 | EMD-42435 | 8UOP | 3.8 | 6644 | 214 | protein only | 0.069 / 0.210 / 0.083 / 0.099 |
| C17 | EMD-15635 | 8AT6 | 3.7 | 12583 | 320 | protein only | 0.407 / 0.657 / 0.524 / 0.633 |
| C18 | EMD-17581 | 8PB9 | 3.3 | 12265 | 200 | ligands | 0.397 / 0.728 / FAILED / 0.729 |
| C19 | EMD-29040 | 8FF5 | 3.13 | 27124 | 256 | nucleic acid | 0.318 / 0.568 / 0.362 / 0.554 |
| C20 | EMD-28793 | 8F1C | 2.92 | 12932 | 288 | ligands | 0.439 / 0.715 / 0.678 / FAILED |
| C21 | EMD-30400 | 7CM3 | 3.1 | 12418 | 240 | glycans, ligands | 0.359 / 0.607 / 0.553 / 0.606 |
| C22 | EMD-29605 | 8FZ7 | 2.88 | 16971 | 256 | ligands | 0.431 / 0.739 / 0.678 / FAILED |
| C23 | EMD-22263 | 6XMT | 3.3 | 8324 | 256 | ligands | 0.450 / 0.671 / 0.626 / 0.655 |
| C24 | EMD-36120 | 8J9Z | 3.13 | 12154 | 300 | protein only | 0.513 / 0.710 / 0.649 / 0.700 |
| C25 | EMD-16197 | 8BR2 | 2.9 | 15574 | 204 | nucleic acid, ligands | 0.514 / 0.770 / 0.641 / 0.777 |
| C26 | EMD-15614 | 8ASD | 2.6 | 15531 | 320 | nucleic acid, ligands | 0.407 / 0.658 / 0.621 / 0.654 |
| C27 | EMD-22330 | 7JGS | 3.2 | 21743 | 300 | nucleic acid, ligands | 0.439 / 0.658 / 0.575 / 0.651 |
| C28 | EMD-14050 | 7QKS | 3.1 | 9339 | 288 | ligands | 0.448 / 0.691 / 0.638 / 0.686 |
| C29 | EMD-35076 | 8HXC | 3.12 | 17374 | 320 | protein only | - / - / - / - |
| C30 | EMD-16332 | 8BYS | 3.28 | 7406 | 300 | protein only | 0.471 / 0.662 / 0.616 / 0.649 |
| C31 | EMD-15293 | 8AA4 | 3.1 | 13616 | 360 | protein only | 0.500 / 0.735 / 0.674 / 0.716 |
| C32 | EMD-12882 | 7OGK | 3.4 | 14731 | 240 | nucleic acid | 0.456 / 0.650 / 0.587 / 0.620 |
| C33 | EMD-991 | 6LVE | 3.1 | 27696 | 320 | protein only | 0.471 / 0.718 / 0.652 / 0.722 |
| C34 | EMD-13467 | 7PKB | 3.2 | 8175 | 360 | ligands | 0.511 / 0.776 / 0.702 / 0.779 |
| C35 | EMD-15045 | 8A02 | 3.2 | 5511 | 200 | protein only | 0.424 / 0.627 / 0.582 / 0.622 |
| C36 | EMD-29028 | 8FEI | 3.0 | 5189 | 320 | ligands | 0.386 / 0.593 / 0.560 / 0.601 |
| C37 | EMD-24968 | 7SB3 | 3.3 | 29451 | 340 | glycans, ligands | 0.431 / 0.710 / 0.644 / FAILED |
| C38 | EMD-26978 | 8CT2 | 3.1 | 7464 | 344 | ligands | 0.465 / 0.654 / 0.618 / 0.638 |
| C39 | EMD-13290 | 7PBD | 3.04 | 14822 | 320 | glycans, ligands | 0.397 / 0.665 / FAILED / FAILED |
| C40 | EMD-94 | 6GYO | 3.4 | 17540 | 220 | ligands | - / - / FAILED / - |

