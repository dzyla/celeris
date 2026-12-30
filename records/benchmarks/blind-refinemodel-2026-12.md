# RefineModel on 40 EMDB entries drawn by hash, against phenix.real_space_refine and Servalcat, with the wwPDB validation numbers

Protocol (written and pushed before the draw): `<development docs>/blind-refinemodel-protocol.md`, with two amendments made before
the pool was ordered and two deviations (below). Harness: `scripts/blind_refinemodel.py`, `scripts/blind_refinemodel_onedep.py`.
Data: `records/data/blind-refinemodel-2026-12.json` (case IDs B01 - B40; every number of this page), `records/data/blind-refinemodel-selection.json`
(the draw: every entry walked, taken or passed over with the reason; it maps the case IDs to the public EMDB / PDB entries),
`records/data/blind-refinemodel-exclusion.json` (ids excluded as named before). Celeris at commit
`cec21658c47944143d330d6805f6612d793fed4b`; nothing was rerun on a later commit, no entry was removed, nothing was tuned on
these entries. Two Celeris arms are reported: the registered one (the commit's defaults, `rama_weight` 8) and a second one
added afterwards that differs in `rama_weight` 4 only (deviation 1; called r4 here).

## Summary

- **Against Phenix, free half map.** Celeris's free-half FSC is higher on every entry both programs finished: p
  +0.071 (+0.057 to +0.087; 34 higher, 0 lower of 34), n +0.064 (+0.052 to +0.079; 33 higher, 0 lower of 33), af +0.148 (+0.103 to +0.178; 32 higher, 0 lower of 32). MolProbity score p -0.92 (-1.01 to -0.82; 1 higher, 33 lower of 34),
  clashscore p -10.9 (-12.2 to -10.0; 0 higher, 34 lower of 34).
- **Against Servalcat, free half map: behind.** p -0.018 (-0.029 to -0.006; 2 higher, 23 lower of 34), n -0.022 (-0.041 to -0.017; 0 higher, 30 lower of 34), af -0.004 (-0.011 to +0.011; 14 higher, 16 lower of 34). The registered
  claim "not behind Servalcat on the free half" fails on p and on n. Servalcat's models at its defaults keep much of the
  start's geometry errors (p: median bond rms 0.0191 A, Ramachandran outliers 6.03 %,
  rotamer outliers 19.39 %, clashscore 35.91; Celeris 0.0038 A,
  0.04 %, 2.98 %, 4.66), so the two programs sit at different
  points of the fit / geometry trade; the free FSC alone is still Servalcat's.
- **Ramachandran Z.** The registered arm's Rama-Z is above 2 on 10 (p), 16 (n)
  and 21 (af) entries (medians 1.52, 1.93, 2.24; deposited models
  -0.1 over the same entries): a backbone pushed further into the favoured regions than deposited structures are. With `rama_weight` 4 the
  counts are 0, 0, 0 (medians -0.10, 0.20, 0.45).
- **Second arm (r4, post hoc).** Free FSC r4 - registered: p +0.002 (+0.001 to +0.003; 5 higher, 2 lower of 39), n +0.001 (+0.000 to +0.001; 0 higher, 1 lower of 39), af +0.001 (+0.001 to +0.002; 6 higher, 2 lower of 34). Against Phenix p
  +0.072 (+0.060 to +0.090; 34 higher, 0 lower of 34); against Servalcat p -0.015 (-0.026 to -0.005; 2 higher, 22 lower of 34), n -0.021 (-0.039 to -0.015; 0 higher, 28 lower of 34), af -0.001 (-0.008 to +0.013; 15 higher, 14 lower of 34).
- **Failures (entries of 40; af of 35).** p: celeris 1, celeris_r4 1, phenix 5, servalcat 5; n: celeris 1, celeris_r4 1, phenix 6, servalcat 5; af: celeris 1, celeris_r4 1, phenix 2, servalcat 0; full: celeris 1, celeris_r4 1, phenix 7, servalcat 5.
  Celeris fails on one entry (B33, all its runs): the validation report after the refinement runs out of GPU memory, the
  refined model is on disk but the job ends failed. The comparators fail on ligands they have no dictionary for (none was
  given to any program), Phenix also on four exploded minimisations and one time limit.
- **Deposited models (full-map arm from the p start; registered claim 8).** Celeris - deposited: clashscore -3.30 (-4.86 to -2.19; 3 higher, 36 lower of 39),
  Ramachandran outliers +0.00 (+0.00 to +0.04; 15 higher, 8 lower of 39), rotamer outliers +2.05 (+1.69 to +2.36; 36 higher, 3 lower of 39) %, Q-score
  -0.026 (-0.029 to -0.021; 2 higher, 37 lower of 39). Rotamer outliers are higher than the deposited model's on more than half of the entries and
  the Q-score is lower by more than 0.02: both count against us as registered. The start had a fifth of its chi1 angles turned;
  Celeris puts 0.31 of them back (Phenix 0.47, Servalcat 0.02).
- **Free-half control.** The registered criterion fails as written on one of three entries; repeats of the unchanged run
  differ from each other as much, and models refined with the free half replaced by noise score the same free FSC as the
  real runs (within 0.004). No use of the free half is seen; RefineModel is not reproducible run to run at the coordinate level.

## What was run

- **Draw.** RCSB search (single-particle EM, 2.5 - 4.5 A, 2,000 - 30,000 atoms, a protein entity, released before 2026-06-01):
  20,190 PDB entries linking 20,138 EMDB maps, ordered by SHA-256 of `EMD-<id>` + a salt ending in the commit under test.
  258 entries were walked to take 40. Passed over: 141 named in an earlier benchmark, development set or record (the
  exclusion list is deliberately wide: it holds 7,455 EMDB ids and 171,766 words that look like PDB ids), 21 traces (under 5
  atoms per residue), 19 without half maps, 14 whose half maps' mean correlates under 0.5 with the primary map, 13 with a
  box over 400 voxels, 5 with half maps on another grid, 2 with five-letter residue names, 2 from the same study as an entry
  already taken, 1 with several models. No check read a refinement result.
- **Entries.** 2.6 - 4.35 A (median 3.3), 3,357 - 27,809 atoms, boxes 192 - 400; 7 with nucleic acid, 4 with glycans, 32 with
  ligands, 7 protein only; released 2017 - 2026. Table at the end.
- **Starts.** p: the deposited model (first conformer, no hydrogens) with 1.0 A smooth + 0.15 A per-atom noise and a fifth of
  its chi1 angles turned by +-120 degrees (proline and cysteine left out); n: the noise alone (the earlier benchmarks' start);
  af: AlphaFold DB models placed per chain on the deposited C-alphas (35 of the 40 entries have one covering at least half
  of the protein residues).
- **Runs.** Each program on half map 1 alone and on half map 2 alone from p, n and af, and on the primary map from p: 270
  refinements per program. Celeris: RefineModel jobs at their defaults (only `model`, `resolution_a`, `use_half` set), one
  job per GPU (RTX PRO 4500 Blackwell, 32 GB), four at a time. Phenix 2.1-6048 `phenix.real_space_refine` defaults, nproc 8.
  Servalcat 0.4.142 `refine_spa_norefmac` defaults (`--map <half>`; `--halfmaps` on the full-map arm), CCP4 7.1 monomer
  library. No program got ligand dictionaries or any per-entry option. CPU nodes were shared and oversubscribed (up to 64
  Phenix processes on 32 cores): times are descriptive only.
- **Second Celeris arm (r4).** The same 270 runs with the one setting `rama_weight` 4, added after the registered runs
  (deviation 1), on RTX 4500 Ada cards (24 GB).
- **Scores.** One scorer for every model (Phenix 2.1-6048 molprobity, map_correlations, mtriage, emringer; cctbx Q-score;
  C-alpha distances and chi1 angles from coordinates). Free FSC = mtriage's masked model-map FSC against the half map the
  refinement did not see, mean over 1/(2d) to 1/d; per entry the mean of the two directions.
- **Statistics.** Median of the paired differences over entries both programs finished, 95 % interval from 10,000 bootstrap
  resamples of entries; "higher / lower" counts entries (for FSC and CC beyond +-0.005).

## The registered claims (protocol section 6), read on the registered arm

Amendment 1 reads claims 1, 2, 4 and 5 on the p and the n start; af is reported beside them. The same reading for the r4 arm follows each line (post hoc).

| claim | start | registered arm | reading | r4 arm (post hoc) | reading |
|---|---|---|---|---|---|
| 1 free FSC above Phenix | p | +0.071 (+0.057 to +0.087; 34 higher, 0 lower of 34) | holds | +0.072 (+0.060 to +0.090; 34 higher, 0 lower of 34) | holds |
| 1 free FSC above Phenix | n | +0.064 (+0.052 to +0.079; 33 higher, 0 lower of 33) | holds | +0.067 (+0.054 to +0.079; 33 higher, 0 lower of 33) | holds |
| 1 free FSC above Phenix | af | +0.148 (+0.103 to +0.178; 32 higher, 0 lower of 32) | holds | +0.150 (+0.101 to +0.180; 32 higher, 0 lower of 32) | holds |
| 2 MolProbity score and clashscore below Phenix | p | MolProbity -0.92 (-1.01 to -0.82; 1 higher, 33 lower of 34); clashscore -10.9 (-12.2 to -10.0; 0 higher, 34 lower of 34) | holds | MolProbity -0.85 (-0.93 to -0.72; 2 higher, 32 lower of 34); clashscore -10.9 (-12.2 to -9.9; 0 higher, 34 lower of 34) | holds |
| 2 MolProbity score and clashscore below Phenix | n | MolProbity -0.78 (-0.96 to -0.68; 1 higher, 32 lower of 33); clashscore -6.9 (-8.3 to -5.7; 0 higher, 33 lower of 33) | holds | MolProbity -0.68 (-0.85 to -0.62; 1 higher, 32 lower of 33); clashscore -7.0 (-8.3 to -5.8; 0 higher, 33 lower of 33) | holds |
| 2 MolProbity score and clashscore below Phenix | af | MolProbity -0.63 (-0.72 to -0.45; 0 higher, 32 lower of 32); clashscore -8.7 (-10.4 to -7.6; 0 higher, 32 lower of 32) | holds | MolProbity -0.59 (-0.70 to -0.45; 0 higher, 32 lower of 32); clashscore -8.5 (-10.1 to -7.4; 0 higher, 32 lower of 32) | holds |
| 3 geometry inside the limits (entries outside) | p | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 | counted | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 | counted |
|  | p | Phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 |  | Servalcat: bonds > 0.02 A 16, angles > 2 deg 12, Rama outliers > 0.5 % and above the start 10, clashscore above the start 0 |  |
| 3 geometry inside the limits (entries outside) | n | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 | counted | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 | counted |
|  | n | Phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 |  | Servalcat: bonds > 0.02 A 12, angles > 2 deg 9, Rama outliers > 0.5 % and above the start 9, clashscore above the start 0 |  |
| 3 geometry inside the limits (entries outside) | af | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 5, clashscore above the start 7 | counted | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 5, clashscore above the start 7 | counted |
|  | af | Phenix: bonds > 0.02 A 5, angles > 2 deg 4, Rama outliers > 0.5 % and above the start 6, clashscore above the start 16 |  | Servalcat: bonds > 0.02 A 11, angles > 2 deg 2, Rama outliers > 0.5 % and above the start 35, clashscore above the start 19 |  |
| 3 geometry inside the limits (entries outside) | full | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 | counted | bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 | counted |
|  | full | Phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start 0, clashscore above the start 0 |  | Servalcat: bonds > 0.02 A 13, angles > 2 deg 24, Rama outliers > 0.5 % and above the start 9, clashscore above the start 0 |  |
| 4 not behind Servalcat on the free half | p | -0.018 (-0.029 to -0.006; 2 higher, 23 lower of 34) | FAILS | -0.015 (-0.026 to -0.005; 2 higher, 22 lower of 34) | FAILS |
| 4 not behind Servalcat on the free half | n | -0.022 (-0.041 to -0.017; 0 higher, 30 lower of 34) | FAILS | -0.021 (-0.039 to -0.015; 0 higher, 28 lower of 34) | FAILS |
| 4 not behind Servalcat on the free half | af | -0.004 (-0.011 to +0.011; 14 higher, 16 lower of 34) | holds | -0.001 (-0.008 to +0.013; 15 higher, 14 lower of 34) | holds |
| 5 no overfitting (work - free FSC) | p | work - free against Phenix +0.026 (+0.017 to +0.044; 34 higher, 0 lower of 34), against Servalcat -0.012 (-0.016 to -0.008; 6 higher, 28 lower of 34) | holds (gap not larger than both comparators') | work - free against Phenix +0.026 (+0.018 to +0.045; 34 higher, 0 lower of 34), against Servalcat -0.012 (-0.016 to -0.007; 6 higher, 28 lower of 34) | holds (gap not larger than both comparators') |
| 5 no overfitting (work - free FSC) | n | work - free against Phenix +0.029 (+0.019 to +0.046; 33 higher, 0 lower of 33), against Servalcat -0.013 (-0.017 to -0.008; 5 higher, 29 lower of 34) | holds (gap not larger than both comparators') | work - free against Phenix +0.030 (+0.020 to +0.047; 33 higher, 0 lower of 33), against Servalcat -0.013 (-0.017 to -0.008; 5 higher, 29 lower of 34) | holds (gap not larger than both comparators') |
| 5 no overfitting (work - free FSC) | af | work - free against Phenix +0.028 (+0.017 to +0.044; 32 higher, 0 lower of 32), against Servalcat -0.008 (-0.015 to -0.003; 9 higher, 24 lower of 34) | holds (gap not larger than both comparators') | work - free against Phenix +0.029 (+0.018 to +0.045; 32 higher, 0 lower of 32), against Servalcat -0.006 (-0.014 to -0.001; 11 higher, 23 lower of 34) | holds (gap not larger than both comparators') |
| 5 free-half control | B01 - B03 | criterion as written: B01 pass, B02 pass (maximum; its rms is larger), B03 fail | FAILS as written; see "Free-half control" | not run | - |
| 6 it runs | all | Celeris fails on 1 entry (B33; 7 of 270 runs), Phenix on 5 / 6 / 2 / 7 (p / n / af / full), Servalcat on 5 / 5 / 0 / 5 | holds (fewer failures than either); the one failure counts | r4 fails on 1 / 1 / 1 / 1 | - |
| 7 from a predicted model, share of C-alphas within 1 A of the deposited model above Phenix | af | +0.107 (+0.045 to +0.186; 29 higher, 3 lower of 32) | holds | +0.107 (+0.045 to +0.197; 29 higher, 3 lower of 32) | holds |
| 8 full-map models against the deposited models | full | worse than the deposited model on 3 (clashscore), 15 (Ramachandran outliers), 36 (rotamer outliers) of 39 entries; Q-score -0.026 (-0.029 to -0.021; 2 higher, 37 lower of 39) | counts against: rotamer outliers, Q-score | worse than the deposited model on 4 (clashscore), 24 (Ramachandran outliers), 36 (rotamer outliers) of 39 entries; Q-score -0.023 (-0.026 to -0.019; 3 higher, 36 lower of 39) | counts against: Ramachandran outliers, rotamer outliers, Q-score |

Reading notes. Claim 1's earlier number was +0.041 from the n-type start; here it is larger on every start. Claim 5: Celeris's
work - free gap is larger than Phenix's and smaller than Servalcat's, in step with how closely each program fits the work
half (work FSC highest for Servalcat, lowest for Phenix). Claim 8 compares a model refined from a damaged start (1 A
displacements, a fifth of the chi1 angles turned) with the authors' final model; it is read as registered.

## Where we lose

Every metric where the interval of the paired difference lies on the comparator's side (Rama-Z, work FSC and run time are discussed apart):

| arm | Celeris arm | ahead | metric | Celeris - comparator |
|---|---|---|---|---|
| p | registered | phenix | scrambled_recovered_of_all | -0.164 (-0.202 to -0.137; 1 higher, 33 lower of 34) |
| p | r4 | phenix | scrambled_recovered_of_all | -0.162 (-0.202 to -0.141; 0 higher, 34 lower of 34) |
| p | registered | servalcat | free_fsc | -0.018 (-0.029 to -0.006; 2 higher, 23 lower of 34) |
| p | registered | servalcat | free_q | -0.019 (-0.020 to -0.011; 4 higher, 30 lower of 34) |
| p | registered | servalcat | q_full | -0.038 (-0.044 to -0.027; 0 higher, 34 lower of 34) |
| p | registered | servalcat | d_fsc_model_05 | +0.082 (+0.060 to +0.116; 25 higher, 9 lower of 34) |
| p | registered | servalcat | d_fsc_model_0143 | +0.011 (+0.004 to +0.015; 20 higher, 4 lower of 34) |
| p | r4 | servalcat | free_fsc | -0.015 (-0.026 to -0.005; 2 higher, 22 lower of 34) |
| p | r4 | servalcat | free_q | -0.014 (-0.018 to -0.009; 2 higher, 32 lower of 34) |
| p | r4 | servalcat | q_full | -0.036 (-0.039 to -0.026; 0 higher, 34 lower of 34) |
| p | r4 | servalcat | d_fsc_model_05 | +0.080 (+0.064 to +0.115; 25 higher, 9 lower of 34) |
| p | r4 | servalcat | d_fsc_model_0143 | +0.010 (+0.005 to +0.013; 21 higher, 4 lower of 34) |
| n | registered | phenix | bond | +0.0006 (+0.0001 to +0.0008; 23 higher, 10 lower of 33) |
| n | r4 | phenix | bond | +0.0004 (+0.0001 to +0.0008; 23 higher, 10 lower of 33) |
| n | registered | servalcat | free_fsc | -0.022 (-0.041 to -0.017; 0 higher, 30 lower of 34) |
| n | registered | servalcat | free_q | -0.015 (-0.018 to -0.011; 1 higher, 33 lower of 34) |
| n | registered | servalcat | q_full | -0.035 (-0.043 to -0.026; 0 higher, 34 lower of 34) |
| n | registered | servalcat | d_fsc_model_05 | +0.076 (+0.045 to +0.120; 25 higher, 9 lower of 34) |
| n | registered | servalcat | d_fsc_model_0143 | +0.009 (+0.006 to +0.013; 23 higher, 3 lower of 34) |
| n | r4 | servalcat | free_fsc | -0.021 (-0.039 to -0.015; 0 higher, 28 lower of 34) |
| n | r4 | servalcat | free_q | -0.014 (-0.017 to -0.009; 3 higher, 31 lower of 34) |
| n | r4 | servalcat | q_full | -0.033 (-0.042 to -0.026; 0 higher, 34 lower of 34) |
| n | r4 | servalcat | d_fsc_model_05 | +0.068 (+0.044 to +0.124; 25 higher, 9 lower of 34) |
| n | r4 | servalcat | d_fsc_model_0143 | +0.009 (+0.004 to +0.015; 22 higher, 3 lower of 34) |
| af | registered | servalcat | q_full | -0.019 (-0.032 to -0.009; 7 higher, 27 lower of 34) |
| af | r4 | servalcat | q_full | -0.015 (-0.029 to -0.008; 8 higher, 26 lower of 34) |
| full | registered | phenix | scrambled_recovered_of_all | -0.160 (-0.174 to -0.128; 0 higher, 33 lower of 33) |
| full | r4 | phenix | scrambled_recovered_of_all | -0.169 (-0.174 to -0.137; 0 higher, 33 lower of 33) |
| full | registered | servalcat | q_full | -0.029 (-0.039 to -0.025; 1 higher, 33 lower of 34) |
| full | registered | servalcat | fsc_full | -0.022 (-0.035 to -0.011; 8 higher, 24 lower of 34) |
| full | registered | servalcat | d_fsc_model_05 | +0.049 (+0.033 to +0.066; 25 higher, 8 lower of 34) |
| full | r4 | servalcat | q_full | -0.030 (-0.036 to -0.020; 1 higher, 33 lower of 34) |
| full | r4 | servalcat | fsc_full | -0.024 (-0.036 to -0.009; 8 higher, 24 lower of 34) |
| full | r4 | servalcat | d_fsc_model_05 | +0.049 (+0.029 to +0.067; 25 higher, 8 lower of 34) |

- **Servalcat fits the free half better** from the perturbed starts (table), at every resolution bin and for every content class
  (tables below). From predicted starts the two are level in the median and the entries split.
- **Phenix repairs more of the turned chi1 angles**: -0.164 (-0.202 to -0.137; 1 higher, 33 lower of 34) of the turned side chains back within 30 degrees (Celeris median
  0.27, Phenix 0.44). Celeris keeps more of the untouched ones (share of all chi1 within 30 degrees of the deposited
  model is higher for Celeris), so the loss is specific to side chains that start in the wrong rotamer.
- **Side chains from an undamaged start move slightly away from the deposited ones**: chi1 agreement, Celeris - its n start
  -0.016 (-0.024 to -0.002; 13 higher, 26 lower of 39); Phenix and Servalcat lose more.
- **Against the deposited models** (full-map arm): more rotamer outliers and a lower Q-score and EMRinger score than the authors'
  models; fewer clashes, higher CC_mask and model-map FSC.
- **From predicted starts** the registered arm leaves the clashscore above the start's on 7 entries and Ramachandran
  outliers above 0.5 % and above the start's on 5; rotamer outliers rise against the predicted start
  (+0.85 (+0.63 to +1.30; 33 higher, 1 lower of 34) %).
- **Rama-Z too high** on the registered arm (summary); the r4 arm is the answer to it and is post hoc here.
- **One entry fails** (B33) where both comparators' failures are about ligands; on B33 Phenix and Servalcat run (Phenix's
  full-map run hits the 6 h limit).
- **Run time**: Servalcat is faster than Celeris in the median on CPU alone (p: 81.3 s against 119.0 s on a GPU; nodes shared,
  descriptive only).

## Rama-Z

Whole-model Rama-Z from phenix.molprobity (Sobolev et al. 2020: |Z| > 3 improbable, 2 - 3 possible, < 2 expected). Median over the entries each program finished; entries above 2 / below -2.

| arm | start | deposited | Celeris | Celeris r4 | Phenix | Servalcat |
|---|---|---|---|---|---|---|
| p | -6.51 | -0.23 (1 / 11 of 40) | 1.52 (10 / 0) | -0.10 (0 / 0) | -1.25 (0 / 11) | -6.61 (0 / 35) |
| n | -6.51 | -0.23 (1 / 11 of 40) | 1.93 (16 / 0) | 0.20 (0 / 0) | -0.44 (0 / 6) | -6.25 (0 / 35) |
| af | 0.24 | -0.23 (1 / 11 of 40) | 2.24 (21 / 0) | 0.45 (0 / 2) | 0.65 (1 / 0) | -6.18 (0 / 35) |
| full | -6.51 | -0.23 (1 / 11 of 40) | 1.42 (2 / 0) | -0.46 (0 / 0) | -1.28 (0 / 7) | -6.68 (0 / 35) |

Per entry in the tables below ("Per entry: Rama-Z").

## The second Celeris arm (rama_weight 4)

Added on 2026-12-21 after the registered runs (deviation 1 in the protocol, pushed before any r4 score existed). The release
changes the default from 8 to 4 on evidence from outside this benchmark. When the arm was added, the benchmark's author had
seen of the registered arm only the failures, run times and the free-half control; no paired table, Rama-Z or geometry number.
The arm ran on RTX 4500 Ada cards (24 GB), the registered arm on RTX PRO 4500 Blackwell cards (32 GB). These entries are
not unseen for any later change.

With the lower weight the free FSC is unchanged within 0.003, Rama-Z falls by about 1.6 to the deposited models' range, the share
of favoured residues falls by about 1 point and Ramachandran outliers rise by +0.11 (+0.07 to +0.14; 31 higher, 0 lower of 39) points (p); against the
deposited models the r4 full-map models have more Ramachandran outliers on 24 of 39 entries (registered arm 15),
which counts against it under claim 8. Every reading of claims 1 - 7 is the same for both arms. B33 fails in both.

r4 - registered arm, paired:

| metric | p | n | af |
|---|---|---|---|
| free_fsc | +0.002 (+0.001 to +0.003; 5 higher, 2 lower of 39) | +0.001 (+0.000 to +0.001; 0 higher, 1 lower of 39) | +0.001 (+0.001 to +0.002; 6 higher, 2 lower of 34) |
| work_minus_free | +0.00 (+0.00 to +0.00; 32 higher, 7 lower of 39) | +0.00 (+0.00 to +0.00; 31 higher, 8 lower of 39) | +0.00 (+0.00 to +0.00; 30 higher, 4 lower of 34) |
| free_cc_mask | +0.001 (+0.000 to +0.001; 0 higher, 0 lower of 39) | +0.001 (+0.000 to +0.001; 0 higher, 0 lower of 39) | +0.001 (+0.000 to +0.002; 5 higher, 0 lower of 34) |
| free_q | +0.002 (+0.001 to +0.003; 34 higher, 5 lower of 39) | +0.001 (+0.001 to +0.002; 36 higher, 3 lower of 39) | +0.002 (+0.001 to +0.004; 29 higher, 5 lower of 34) |
| emringer | +0.09 (+0.01 to +0.13; 27 higher, 12 lower of 39) | +0.07 (+0.03 to +0.14; 30 higher, 9 lower of 39) | +0.03 (-0.06 to +0.09; 20 higher, 14 lower of 34) |
| molprobity | +0.07 (+0.01 to +0.10; 26 higher, 13 lower of 39) | +0.03 (+0.00 to +0.10; 25 higher, 9 lower of 39) | +0.02 (-0.01 to +0.06; 19 higher, 15 lower of 34) |
| clash | +0.10 (-0.03 to +0.28; 25 higher, 14 lower of 39) | +0.05 (-0.04 to +0.18; 23 higher, 15 lower of 39) | +0.03 (-0.09 to +0.17; 19 higher, 14 lower of 34) |
| rama_out | +0.11 (+0.07 to +0.14; 31 higher, 0 lower of 39) | +0.04 (+0.00 to +0.10; 21 higher, 1 lower of 39) | +0.04 (+0.00 to +0.10; 19 higher, 2 lower of 34) |
| rama_fav | -1.14 (-1.27 to -0.92; 0 higher, 39 lower of 39) | -1.10 (-1.24 to -0.85; 0 higher, 39 lower of 39) | -0.67 (-0.78 to -0.53; 1 higher, 33 lower of 34) |
| rama_z | -1.63 (-1.71 to -1.55; 0 higher, 39 lower of 39) | -1.64 (-1.75 to -1.56; 0 higher, 39 lower of 39) | -1.75 (-1.88 to -1.66; 0 higher, 34 lower of 34) |
| rot_out | -0.28 (-0.39 to -0.17; 8 higher, 31 lower of 39) | -0.10 (-0.21 to -0.01; 7 higher, 27 lower of 39) | -0.06 (-0.17 to +0.03; 13 higher, 21 lower of 34) |
| bond | +0.0000 (-0.0001 to +0.0000; 11 higher, 17 lower of 39) | +0.0000 (-0.0001 to +0.0000; 13 higher, 16 lower of 39) | +0.0000 (-0.0001 to +0.0001; 13 higher, 13 lower of 34) |
| angle | -0.01 (-0.01 to -0.01; 10 higher, 26 lower of 39) | -0.01 (-0.01 to +0.00; 11 higher, 25 lower of 39) | +0.00 (-0.01 to +0.01; 14 higher, 15 lower of 34) |
| ca_within1 | +0.00 (+0.00 to +0.01; 28 higher, 10 lower of 39) | +0.00 (+0.00 to +0.00; 25 higher, 9 lower of 39) | +0.00 (+0.00 to +0.00; 24 higher, 9 lower of 34) |
| chi1_same | +0.00 (-0.00 to +0.00; 22 higher, 17 lower of 39) | +0.00 (+0.00 to +0.00; 30 higher, 9 lower of 39) | +0.00 (-0.00 to +0.00; 19 higher, 15 lower of 34) |

## Free-half control

Registered: on B01 - B03 the h1 run from the p start is repeated unchanged (rep) and with half map 2 replaced by noise of the
same radial spectrum (ctl); "the two models must be identical within the run-to-run reproducibility", read as ctl against the
first run no further than rep against the first run. Coordinates (maximum / rms displacement, A):

| case | rep - first run | ctl - first run | as written |
|---|---|---|---|
| B01 | 4.109 / 0.1037 | 4.107 / 0.0982 | pass |
| B02 | 7.467 / 0.1595 | 6.507 / 0.1683 | pass on the maximum, rms larger |
| B03 | 0.077 / 0.0124 | 0.277 / 0.0205 | FAIL |

Read as written, the control fails on B03 (and on B02 by the rms). Post hoc, to find out whether that is a use of the free
half or the noise of the test: two more repeats and two more controls per entry (other noise seeds). Unchanged repeats
differ from the first run by 0.06 - 7.5 A maximum and 0.009 - 0.16 A rms (B03: 0.077, 0.063 and 2.83 A), the controls by 0.28 - 7.3 A
and 0.02 - 0.20 A: the single-repeat criterion cannot separate the two. The free-half FSC of the control models, scored against
the real half map 2 they never had:

| case | first run and 3 repeats (free FSC) | 3 controls, half 2 = noise (free FSC) |
|---|---|---|
| B01 | 0.6816 - 0.6822 | 0.6818 - 0.6823 |
| B02 | 0.4809 - 0.4816 | 0.4811 - 0.4828 |
| B03 | 0.6775 - 0.6778 | 0.6775 - 0.6810 |

A program that read the free half would score lower without it; the controls score the same or higher. The code path agrees
(`use_half` selects one map as the target of the refinement and of the side-chain stage). What the control does show is that
RefineModel's result is not reproducible run to run: the same input gives models up to several A apart at single atoms (rms
0.01 - 0.16 A), with free FSC equal within 0.001. The first runs were on Blackwell cards, repeats and controls on Ada cards.

## Comparison with the wwPDB validation numbers

- **Published reports of the deposited entries** (validation XML of each entry) against the local tools on the same deposited
  model: clashscore -0.04 (-0.09 to -0.01; 5 higher, 26 lower of 40), Ramachandran outliers +0.00 (+0.00 to +0.00; 0 higher, 1 lower of 40), rotamer outliers +0.00 (+0.00 to +0.00; 2 higher, 2 lower of 40): the local MolProbity
  reproduces the reports. Q-score local - report +0.091 (+0.087 to +0.100; 40 higher, 0 lower of 40): the local Q-score (cctbx implementation, primary map) is not on
  the reports' scale, so Q-scores are compared only within the local tool.
- **Official reports for the refined models**: the anonymous OneDep validation service (model only, deviation 2) returned a
  report for every full-map model of the registered arms that exists: 39 Celeris, 33 Phenix and 35 Servalcat (107 uploads, one
  at a time, 60 s apart; the r4 models were not sent). It runs MolProbity, bond / angle RMSZ and percentiles for a model
  without an EMDB entry, no map analysis. Its numbers match the local ones (per-entry table below).
- **Refined - deposited, official numbers** (entries with a report): Celeris clashscore -3.03 (-5.00 to -2.41; 3 higher, 36 lower of 39), rotamer outliers
  +2.10 (+1.74 to +2.42; 36 higher, 3 lower of 39), bonds RMSZ +0.05 (+0.02 to +0.08; 28 higher, 11 lower of 39), angles RMSZ +0.13 (+0.05 to +0.17; 31 higher, 8 lower of 39);
  Phenix clashscore +7.03 (+6.36 to +8.31; 33 higher, 0 lower of 33), rotamer outliers +2.64 (+1.95 to +3.20; 28 higher, 5 lower of 33); Servalcat clashscore
  +32.25 (+27.53 to +35.53; 35 higher, 0 lower of 35), rotamer outliers +19.15 (+17.09 to +22.08; 35 higher, 0 lower of 35).
- **Refined - deposited, local tools, all entries**:

| metric | Celeris | Celeris r4 | Phenix | Servalcat |
|---|---|---|---|---|
| clash | -3.30 (-4.86 to -2.19; 3 higher, 36 lower of 39) | -3.17 (-4.66 to -1.75; 4 higher, 35 lower of 39) | +6.98 (+6.38 to +8.25; 33 higher, 0 lower of 33) | +32.42 (+27.60 to +35.51; 35 higher, 0 lower of 35) |
| rama_out | +0.00 (+0.00 to +0.04; 15 higher, 8 lower of 39) | +0.08 (+0.00 to +0.13; 24 higher, 1 lower of 39) | +0.18 (+0.09 to +0.30; 27 higher, 2 lower of 33) | +6.37 (+5.15 to +7.46; 35 higher, 0 lower of 35) |
| rot_out | +2.05 (+1.69 to +2.36; 36 higher, 3 lower of 39) | +1.95 (+1.60 to +2.21; 36 higher, 2 lower of 39) | +2.69 (+1.93 to +3.20; 28 higher, 5 lower of 33) | +19.15 (+17.20 to +22.14; 35 higher, 0 lower of 35) |
| molprobity | -0.21 (-0.35 to -0.09; 7 higher, 31 lower of 39) | -0.14 (-0.23 to -0.02; 13 higher, 26 lower of 39) | +0.70 (+0.54 to +0.81; 32 higher, 1 lower of 33) | +1.99 (+1.88 to +2.17; 35 higher, 0 lower of 35) |
| rama_z | +1.68 (+1.02 to +1.95; 34 higher, 5 lower of 39) | -0.18 (-0.67 to +0.29; 19 higher, 20 lower of 39) | -0.80 (-1.49 to -0.51; 10 higher, 23 lower of 33) | -5.59 (-6.82 to -4.84; 0 higher, 35 lower of 35) |
| bond | -0.0012 (-0.0017 to -0.0007; 4 higher, 34 lower of 39) | -0.0012 (-0.0020 to -0.0008; 5 higher, 34 lower of 39) | +0.0012 (-0.0005 to +0.0018; 21 higher, 12 lower of 33) | +0.0132 (+0.0099 to +0.0150; 34 higher, 1 lower of 35) |
| angle | -0.19 (-0.30 to -0.17; 2 higher, 35 lower of 39) | -0.21 (-0.32 to -0.18; 2 higher, 36 lower of 39) | +0.14 (+0.07 to +0.18; 23 higher, 9 lower of 33) | +0.96 (+0.90 to +1.12; 35 higher, 0 lower of 35) |
| q_full | -0.026 (-0.029 to -0.021; 2 higher, 37 lower of 39) | -0.023 (-0.026 to -0.019; 3 higher, 36 lower of 39) | -0.036 (-0.041 to -0.031; 0 higher, 33 lower of 33) | +0.006 (-0.004 to +0.019; 23 higher, 12 lower of 35) |
| emringer | -0.41 (-0.65 to -0.12; 9 higher, 30 lower of 39) | -0.30 (-0.46 to -0.11; 12 higher, 27 lower of 39) | -0.63 (-0.96 to -0.54; 1 higher, 32 lower of 33) | -0.37 (-0.61 to -0.23; 4 higher, 31 lower of 35) |
| cc_mask_full | +0.066 (+0.052 to +0.087; 39 higher, 0 lower of 39) | +0.067 (+0.052 to +0.088; 39 higher, 0 lower of 39) | -0.030 (-0.037 to -0.020; 6 higher, 27 lower of 33) | -0.002 (-0.071 to +0.020; 16 higher, 19 lower of 35) |
| fsc_full | +0.075 (+0.052 to +0.090; 37 higher, 2 lower of 39) | +0.078 (+0.053 to +0.092; 37 higher, 2 lower of 39) | -0.043 (-0.053 to -0.030; 6 higher, 27 lower of 33) | +0.088 (+0.069 to +0.105; 34 higher, 1 lower of 35) |
| d_fsc_model_05 | -0.037 (-0.061 to -0.007; 9 higher, 29 lower of 39) | -0.035 (-0.062 to -0.009; 9 higher, 29 lower of 39) | +0.067 (+0.054 to +0.084; 27 higher, 5 lower of 33) | -0.095 (-0.126 to -0.064; 3 higher, 32 lower of 35) |

Every refined model here starts from the damaged p start, so "worse than deposited" on rotamers and Q-score measures what the
refinement did not repair; "better" on clashes, CC_mask and FSC includes fitting B-factors per atom to the same map the
score uses.

## Failures

Every failed run is listed under "Failures" in the tables. By cause:

- **Celeris, B33 (all 7 runs, both arms unless the table says otherwise).** The refinement finishes and writes its model; the
  validation report that follows runs out of GPU memory (it asks for about 20 GiB more on the 32 GB cards of the registered
  arm, 11 - 14 GiB more on the 24 GB cards of the r4 arm) and the job ends failed (`modelval.report` -> `map_model_cc`
  -> `_near_atoms` -> `_near_chunks`, called from `modelrefine.py`). B33 has the finest sampling of the set (0.385 A per pixel, box 384, 9,857 atoms;
  `modelval.py` lines 2084 / 2089 at the commit under test). Counted as a Celeris failure in every table; not fixed here and not rerun.
- **Phenix.** 25 runs (entries with ligands): "unknown nonbonded energy type symbols" - no restraints for a ligand; 4 runs:
  "Bond distance > max_reasonable_bond_distance" (the minimisation diverged, 3 of them from the p start's turned side
  chains or a predicted start); 1 run over the 6 h limit (B33 full map).
- **Servalcat.** 25 runs: "Provide restraint cif file(s)" for a ligand missing from the CCP4 7.1 monomer library; a current
  library would hold some of them.
- A user of either comparator would supply the ligand dictionaries; the protocol gave none to any program. Celeris holds
  unknown ligands with self-restraints from their starting geometry and so runs on these entries; this difference is part of the
  failure counts and of which entries enter the paired medians.

## What this does not show

- **Not a test from scratch.** Two of the three starts are the deposited model with damage we chose (1 A, turned chi1); the
  third is a predicted model placed with the deposited C-alphas. Nothing here says how any program does from a model built
  by hand or by a model builder, with register errors or missing parts.
- **Defaults only.** One setting list per program, no ligand dictionaries, no weight scan, no second macro-cycle. Phenix and
  Servalcat users tune weights; Servalcat's poor geometry here is its default restraint weight from a badly distorted start
  ; whether a tighter weight or a regularised start changes the ranking was not tested. The comparison is of
  defaults, not of what each program can reach.
- **The free half map is not independent of the work half** beyond the noise: both come from the same particles and
  alignment, and the deposited model (the source of two starts) was refined by its authors against the full map, so every
  start carries information from both halves. This is the same for all three programs, so paired differences stand; the
  absolute free FSC is optimistic.
- **Masked model-map FSC and Q-score reward B-factors and atom positions together**; a program that fits B per atom more
  freely gains FSC without better coordinates. No coordinate-only truth exists on these entries; distance to the deposited
  model is reported but the deposited model is not the truth.
- **Selection.** 2.5 - 4.5 A, 2,000 - 30,000 atoms, box up to 400, half maps deposited and consistent with the primary map (14
  entries were passed over because their half maps' mean correlated under 0.5 with a post-processed primary map), not named
  in any earlier record (the exclusion list removes 57 % of the pool, most of it by words that merely look like PDB ids).
  Larger complexes, lower resolution, and entries without half maps are not represented. 32 of 40 entries have ligands.
- **Forty entries, one draw.** Intervals are over entries; an effect under about 0.01 in FSC is not resolved, and the breakdowns by
  resolution and content (4 - 20 entries) are descriptive.
- **Run to run.** Celeris runs are not bit-reproducible (control section); each case was run once. The differences seen
  between repeats (free FSC within 0.001) are far below the paired differences reported.
- **Timing** was taken on shared, oversubscribed nodes and on two GPU types; it is not a speed benchmark.
- **The official validation service** was used for geometry only; no official Q-score, atom inclusion or FSC exists for the
  refined models.
- **The r4 arm is not blind** in the sense of the protocol: it was added after the registered arm had run, for a reason
  stated before its scores existed.
- **A shake-down entry** outside the draw (named in the exclusion list) was run before the draw to test the harness; its
  numbers were seen and led to amendment 1 (proline and cysteine left out of the chi1 turning; the n start added).

## Deviations from the protocol

1. Amendment 1 (before the draw): chi1 turning leaves out proline and cysteine; the n start is added and claims 1, 2, 4, 5 are
   read on p and n. Reason: on the shake-down entry the turning moved proline ring atoms, and Phenix failed or converged
   poorly from the turned start.
2. Amendment 2 (before the draw): the exclusion scan skips whole-archive catalogue files (they would have excluded every entry).
3. Deviation 1 (2026-12-21): the r4 arm, above.
4. Deviation 2: OneDep receives the model only (the service runs no map analysis for a model without an EMDB entry). It was
   run serially with 60 s between submissions under a generic client string, with no contact details; every upload is
   logged (107 uploads: every existing full-map model of the three registered arms; the r4 models were not sent).
5. Free-half control: the registered criterion fails as written on B03; the extra repeats, controls and the free-FSC reading
   are post hoc (control section).
6. Two Phenix models (B25, af start) were scored in a separate small job after their score worker ended without a result;
   same scorer, same command.
7. The per-entry scorer has no CaBLAM column (phenix.molprobity did not print it in the parsed form); the metric is absent for
   every program.
8. B04's d_FSC_model(0.5) reads about 52 A for every model and the deposited one (the masked model-map FSC of that map
   dips under 0.5 at low resolution); the value is kept as computed and enters the medians of every program alike.
9. The Celeris arms ran on two GPU types (registered: 32 GB Blackwell; r4, repeats and controls: 24 GB Ada).
10. Commit trailers on this branch name two assistant models (the first commit as asked, later ones as the tool set them).

## Free FSC by resolution and content (descriptive)

Median paired difference of the free FSC (entries higher / lower of n).

| arm | class | entries | Celeris - Phenix | Celeris - Servalcat | r4 - Phenix | r4 - Servalcat |
|---|---|---|---|---|---|---|
| p | 2.5-3.0 | 8 | +0.048 (7 / 0 of 7) | -0.018 (0 / 5 of 7) | +0.052 (7 / 0 of 7) | -0.012 (0 / 5 of 7) |
| p | 3.0-3.5 | 20 | +0.071 (16 / 0 of 16) | -0.013 (1 / 9 of 15) | +0.070 (16 / 0 of 16) | -0.013 (1 / 9 of 15) |
| p | 3.5-4.5 | 12 | +0.096 (11 / 0 of 11) | -0.028 (1 / 9 of 12) | +0.098 (11 / 0 of 11) | -0.026 (1 / 8 of 12) |
| p | protein only | 8 | +0.071 (7 / 0 of 7) | -0.029 (0 / 6 of 7) | +0.074 (7 / 0 of 7) | -0.026 (0 / 6 of 7) |
| p | nucleic acid | 7 | +0.070 (4 / 0 of 4) | -0.009 (1 / 4 of 7) | +0.070 (4 / 0 of 4) | -0.007 (1 / 4 of 7) |
| p | glycans | 4 | +0.071 (4 / 0 of 4) | -0.015 (0 / 3 of 4) | +0.072 (4 / 0 of 4) | -0.011 (0 / 3 of 4) |
| p | ligands | 32 | +0.071 (27 / 0 of 27) | -0.013 (2 / 17 of 27) | +0.071 (27 / 0 of 27) | -0.010 (2 / 16 of 27) |
| n | 2.5-3.0 | 8 | +0.039 (7 / 0 of 7) | -0.017 (0 / 6 of 7) | +0.038 (7 / 0 of 7) | -0.017 (0 / 5 of 7) |
| n | 3.0-3.5 | 20 | +0.060 (15 / 0 of 15) | -0.020 (0 / 13 of 15) | +0.060 (15 / 0 of 15) | -0.019 (0 / 13 of 15) |
| n | 3.5-4.5 | 12 | +0.084 (11 / 0 of 11) | -0.042 (0 / 11 of 12) | +0.088 (11 / 0 of 11) | -0.040 (0 / 10 of 12) |
| n | protein only | 8 | +0.064 (6 / 0 of 6) | -0.041 (0 / 7 of 7) | +0.066 (6 / 0 of 6) | -0.039 (0 / 7 of 7) |
| n | nucleic acid | 7 | +0.064 (4 / 0 of 4) | -0.039 (0 / 6 of 7) | +0.065 (4 / 0 of 4) | -0.034 (0 / 5 of 7) |
| n | glycans | 4 | +0.061 (4 / 0 of 4) | -0.022 (0 / 4 of 4) | +0.062 (4 / 0 of 4) | -0.021 (0 / 4 of 4) |
| n | ligands | 32 | +0.064 (27 / 0 of 27) | -0.019 (0 / 23 of 27) | +0.067 (27 / 0 of 27) | -0.019 (0 / 21 of 27) |
| af | 2.5-3.0 | 6 | +0.114 (6 / 0 of 6) | -0.009 (1 / 4 of 6) | +0.118 (6 / 0 of 6) | -0.007 (1 / 4 of 6) |
| af | 3.0-3.5 | 18 | +0.118 (17 / 0 of 17) | -0.004 (7 / 8 of 17) | +0.119 (17 / 0 of 17) | -0.003 (7 / 8 of 17) |
| af | 3.5-4.5 | 11 | +0.191 (9 / 0 of 9) | +0.020 (6 / 4 of 11) | +0.217 (9 / 0 of 9) | +0.023 (7 / 2 of 11) |
| af | protein only | 6 | +0.080 (3 / 0 of 3) | -0.018 (0 / 4 of 5) | +0.085 (3 / 0 of 3) | -0.008 (0 / 3 of 5) |
| af | nucleic acid | 6 | +0.106 (6 / 0 of 6) | -0.011 (1 / 4 of 6) | +0.105 (6 / 0 of 6) | -0.015 (1 / 4 of 6) |
| af | glycans | 3 | +0.374 (3 / 0 of 3) | +0.173 (3 / 0 of 3) | +0.396 (3 / 0 of 3) | +0.174 (3 / 0 of 3) |
| af | ligands | 29 | +0.158 (29 / 0 of 29) | -0.003 (14 / 12 of 29) | +0.164 (29 / 0 of 29) | +0.008 (15 / 11 of 29) |

## Entries

The public EMDB / PDB entry behind each case ID, its title and its hash are in `records/data/blind-refinemodel-selection.json`.

| case | resolution A | atoms | box | A/px | released | content | predicted start (cover) | chi1 turned of |
|---|---|---|---|---|---|---|---|---|
| B01 | 3.2 | 8677 | 256 | 1.06 | 2022-12-07 | ligands | yes (0.79) | 172 of 860 |
| B02 | 3.17 | 5127 | 256 | 0.832 | 2024-11-06 | nucleic acid, ligands | yes (1.00) | 94 of 472 |
| B03 | 2.83 | 3357 | 256 | 0.752 | 2023-12-27 | ligands | yes (1.00) | 63 of 317 |
| B04 | 3.4 | 8977 | 260 | 1.058 | 2024-07-17 | ligands | yes (0.99) | 185 of 926 |
| B05 | 3.6 | 11564 | 384 | 0.92 | 2024-06-26 | protein only | yes (1.00) | 237 of 1186 |
| B06 | 3.7 | 13265 | 384 | 0.889 | 2022-12-21 | glycans, ligands | yes (0.99) | 250 of 1254 |
| B07 | 3.67 | 25045 | 294 | 1.096 | 2025-08-06 | ligands | yes (1.00) | 503 of 2517 |
| B08 | 2.86 | 6389 | 400 | 0.76 | 2025-11-05 | ligands | yes (1.00) | 125 of 626 |
| B09 | 3.47 | 15464 | 256 | 1.4 | 2026-05-06 | ligands | yes (0.99) | 304 of 1524 |
| B10 | 4.13 | 24212 | 256 | 1.08 | 2024-08-21 | ligands | yes (1.00) | 306 of 1532 |
| B11 | 3.3 | 10398 | 256 | 1.071 | 2025-10-01 | protein only | yes (0.99) | 214 of 1073 |
| B12 | 3.25 | 9170 | 256 | 0.83 | 2024-01-03 | ligands | yes (0.99) | 183 of 917 |
| B13 | 3.36 | 18706 | 264 | 1.06 | 2025-07-23 | nucleic acid, ligands | yes (1.00) | 308 of 1540 |
| B14 | 4.3 | 11089 | 300 | 0.85 | 2023-07-05 | ligands | yes (0.97) | 223 of 1116 |
| B15 | 3.45 | 5489 | 256 | 1.072 | 2025-08-20 | ligands | yes (0.69) | 92 of 460 |
| B16 | 3.81 | 14019 | 272 | 1.0742 | 2025-11-12 | ligands | yes (0.99) | 272 of 1360 |
| B17 | 4.35 | 12370 | 256 | 1.071 | 2024-06-05 | ligands | yes (0.97) | 244 of 1222 |
| B18 | 3.49 | 9235 | 336 | 0.82 | 2025-03-12 | nucleic acid, ligands | yes (1.00) | 113 of 566 |
| B19 | 3.3 | 24950 | 320 | 1.08 | 2024-06-12 | glycans, ligands | yes (0.79) | 495 of 2475 |
| B20 | 3.23 | 17213 | 400 | 0.85 | 2023-10-25 | protein only | no | 350 of 1750 |
| B21 | 3.1 | 27809 | 384 | 0.832 | 2024-04-24 | nucleic acid, ligands | yes (1.00) | 531 of 2655 |
| B22 | 3.08 | 8789 | 192 | 1.3866669 | 2023-05-10 | ligands | yes (0.80) | 175 of 875 |
| B23 | 2.9 | 22402 | 320 | 1.04622 | 2023-04-05 | ligands | yes (1.00) | 435 of 2176 |
| B24 | 2.91 | 12001 | 360 | 0.69 | 2025-01-22 | glycans, ligands | no | 238 of 1191 |
| B25 | 2.6 | 19893 | 360 | 1.1 | 2023-08-09 | nucleic acid, ligands | yes (0.99) | 341 of 1706 |
| B26 | 2.7 | 19124 | 384 | 0.832 | 2024-04-17 | ligands | yes (0.98) | 396 of 1980 |
| B27 | 3.1 | 8586 | 192 | 1.014 | 2023-12-06 | protein only | yes (0.77) | 166 of 831 |
| B28 | 2.71 | 8594 | 300 | 0.83 | 2025-07-30 | protein only | yes (0.59) | 156 of 781 |
| B29 | 3.53 | 15563 | 280 | 1.059 | 2026-01-28 | nucleic acid, ligands | yes (0.98) | 195 of 977 |
| B30 | 4.0 | 10976 | 256 | 1.04 | 2026-03-04 | protein only | yes (0.99) | 230 of 1151 |
| B31 | 3.2 | 13961 | 256 | 1.31 | 2024-01-17 | ligands | yes (0.98) | 284 of 1422 |
| B32 | 3.97 | 21652 | 256 | 1.5125 | 2025-10-01 | protein only | no | 455 of 2278 |
| B33 | 3.49 | 9857 | 384 | 0.38542 | 2017-02-22 | protein only | yes (1.00) | 192 of 964 |
| B34 | 3.2 | 7372 | 256 | 1.087 | 2024-07-10 | glycans, ligands | yes (1.00) | 145 of 729 |
| B35 | 2.8 | 5661 | 324 | 0.8750666 | 2025-12-24 | nucleic acid, ligands | no | 94 of 473 |
| B36 | 3.6 | 9578 | 384 | 0.832 | 2023-08-30 | ligands | yes (1.00) | 197 of 989 |
| B37 | 3.3 | 23304 | 288 | 0.685 | 2023-04-19 | ligands | yes (0.99) | 476 of 2382 |
| B38 | 3.1 | 9153 | 300 | 0.834 | 2024-01-17 | ligands | no | 187 of 936 |
| B39 | 3.26 | 17745 | 320 | 0.8349999 | 2021-09-22 | ligands | yes (1.00) | 360 of 1804 |
| B40 | 3.85 | 9672 | 240 | 1.012 | 2018-06-13 | ligands | yes (1.00) | 190 of 954 |

## Tables


### Half-map arm, perturbed and scrambled start (p) (40 entries; failures: celeris 1, phenix 5, servalcat 5, celeris_r4 1)


celeris - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6471 | 0.5694 | +0.0712 (+0.0568 to +0.0874) | 34 / 0 | 1 / 5 |
| work_fsc | 34 | 0.6893 | 0.5910 | +0.1042 (+0.0828 to +0.1273) | 34 / 0 | 1 / 5 |
| work_minus_free | 34 | 0.05 | 0.02 | +0.03 (+0.02 to +0.04) | 34 / 0 | 1 / 5 |
| free_cc_mask | 34 | 0.8571 | 0.7641 | +0.0810 (+0.0631 to +0.0919) | 34 / 0 | 1 / 5 |
| free_q | 34 | 0.4741 | 0.4669 | +0.0109 (+0.0069 to +0.0144) | 29 / 5 | 1 / 5 |
| cc_mask_full | 34 | 0.8178 | 0.7132 | +0.1119 (+0.1011 to +0.1300) | 34 / 0 | 1 / 5 |
| q_full | 34 | 0.5184 | 0.5079 | +0.0089 (+0.0030 to +0.0143) | 26 / 8 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.5857 | 3.6705 | -0.1217 (-0.2044 to -0.0830) | 1 / 32 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.1652 | 3.1658 | +0.0020 (-0.0092 to +0.0080) | 14 / 11 | 1 / 5 |
| emringer | 34 | 1.60 | 1.12 | +0.40 (+0.27 to +0.55) | 30 / 4 | 1 / 5 |
| molprobity | 34 | 1.54 | 2.48 | -0.92 (-1.01 to -0.82) | 1 / 33 | 1 / 5 |
| clash | 34 | 4.31 | 16.09 | -10.90 (-12.16 to -9.96) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.06 | 0.19 | -0.14 (-0.19 to -0.08) | 3 / 28 | 1 / 5 |
| rama_fav | 34 | 98.65 | 93.67 | +4.96 (+4.46 to +5.45) | 34 / 0 | 1 / 5 |
| rama_z | 34 | 1.51 | -1.35 | +2.77 (+2.61 to +3.04) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 2.92 | 3.25 | -0.33 (-1.01 to +0.25) | 13 / 21 | 1 / 5 |
| cbeta | 34 | 0.75 | 3.50 | -2.50 (-4.50 to -1.25) | 4 / 26 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0038 | 0.0065 | -0.0025 (-0.0029 to -0.0014) | 3 / 30 | 1 / 5 |
| angle | 34 | 0.83 | 1.22 | -0.40 (-0.51 to -0.31) | 2 / 32 | 1 / 5 |
| ca_rmsd | 34 | 0.60 | 0.71 | -0.09 (-0.15 to -0.08) | 1 / 33 | 1 / 5 |
| ca_within1 | 34 | 0.93 | 0.87 | +0.05 (+0.03 to +0.07) | 34 / 0 | 1 / 5 |
| ca_within3 | 34 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 17 / 3 | 1 / 5 |
| chi1_same | 34 | 0.80 | 0.73 | +0.07 (+0.06 to +0.07) | 34 / 0 | 1 / 5 |
| scrambled_recovered_of_all | 34 | 0.27 | 0.44 | -0.16 (-0.20 to -0.14) | 1 / 33 | 1 / 5 |
| seconds | 34 | 117.33 | 492.12 | -356.80 (-465.10 to -308.40) | 0 / 34 | 1 / 5 |

celeris - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6385 | 0.6586 | -0.0179 (-0.0290 to -0.0062) | 2 / 23 | 1 / 5 |
| work_fsc | 34 | 0.6805 | 0.7141 | -0.0314 (-0.0449 to -0.0171) | 3 / 29 | 1 / 5 |
| work_minus_free | 34 | 0.06 | 0.07 | -0.01 (-0.02 to -0.01) | 6 / 28 | 1 / 5 |
| free_cc_mask | 34 | 0.8618 | 0.8075 | +0.0418 (+0.0305 to +0.0537) | 33 / 0 | 1 / 5 |
| free_q | 34 | 0.4306 | 0.4485 | -0.0187 (-0.0198 to -0.0109) | 4 / 30 | 1 / 5 |
| cc_mask_full | 34 | 0.8178 | 0.7929 | +0.0288 (+0.0211 to +0.0471) | 28 / 3 | 1 / 5 |
| q_full | 34 | 0.4787 | 0.5152 | -0.0385 (-0.0445 to -0.0268) | 0 / 34 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.6313 | 3.5798 | +0.0820 (+0.0605 to +0.1155) | 25 / 9 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.2470 | 3.2455 | +0.0105 (+0.0045 to +0.0150) | 20 / 4 | 1 / 5 |
| emringer | 34 | 1.40 | 1.40 | +0.09 (+0.00 to +0.18) | 23 / 11 | 1 / 5 |
| molprobity | 34 | 1.61 | 3.76 | -2.04 (-2.15 to -1.89) | 0 / 34 | 1 / 5 |
| clash | 34 | 4.73 | 36.01 | -30.50 (-32.42 to -22.97) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.04 | 5.91 | -5.88 (-7.22 to -4.94) | 0 / 34 | 1 / 5 |
| rama_fav | 34 | 98.65 | 77.41 | +21.47 (+19.73 to +23.86) | 34 / 0 | 1 / 5 |
| rama_z | 34 | 1.50 | -6.54 | +7.72 (+7.40 to +8.31) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 3.06 | 19.08 | -15.79 (-16.91 to -14.12) | 0 / 34 | 1 / 5 |
| cbeta | 34 | 0.25 | 17.25 | -16.75 (-24.00 to -10.50) | 1 / 33 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0038 | 0.0190 | -0.0153 (-0.0169 to -0.0118) | 0 / 34 | 1 / 5 |
| angle | 34 | 0.84 | 1.97 | -1.08 (-1.16 to -1.05) | 0 / 34 | 1 / 5 |
| ca_rmsd | 34 | 0.61 | 0.69 | -0.07 (-0.09 to -0.04) | 8 / 26 | 1 / 5 |
| ca_within1 | 34 | 0.93 | 0.91 | +0.02 (+0.01 to +0.04) | 28 / 6 | 1 / 5 |
| ca_within3 | 34 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 17 / 2 | 1 / 5 |
| chi1_same | 34 | 0.80 | 0.73 | +0.07 (+0.06 to +0.07) | 34 / 0 | 1 / 5 |
| scrambled_recovered_of_all | 34 | 0.26 | 0.02 | +0.23 (+0.20 to +0.26) | 34 / 0 | 1 / 5 |
| seconds | 34 | 120.03 | 80.08 | +34.65 (+20.35 to +49.25) | 30 / 4 | 1 / 5 |

celeris_r4 - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6497 | 0.5694 | +0.0717 (+0.0602 to +0.0896) | 34 / 0 | 1 / 5 |
| work_fsc | 34 | 0.6923 | 0.5910 | +0.1092 (+0.0845 to +0.1374) | 34 / 0 | 1 / 5 |
| work_minus_free | 34 | 0.05 | 0.02 | +0.03 (+0.02 to +0.04) | 34 / 0 | 1 / 5 |
| free_cc_mask | 34 | 0.8591 | 0.7641 | +0.0815 (+0.0647 to +0.0925) | 34 / 0 | 1 / 5 |
| free_q | 34 | 0.4780 | 0.4669 | +0.0131 (+0.0083 to +0.0168) | 30 / 4 | 1 / 5 |
| cc_mask_full | 34 | 0.8200 | 0.7132 | +0.1119 (+0.1031 to +0.1307) | 34 / 0 | 1 / 5 |
| q_full | 34 | 0.5268 | 0.5079 | +0.0120 (+0.0079 to +0.0176) | 28 / 6 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.5905 | 3.6705 | -0.1285 (-0.2220 to -0.0810) | 0 / 32 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.1655 | 3.1658 | +0.0005 (-0.0105 to +0.0035) | 10 / 12 | 1 / 5 |
| emringer | 34 | 1.76 | 1.12 | +0.51 (+0.37 to +0.65) | 29 / 5 | 1 / 5 |
| molprobity | 34 | 1.69 | 2.48 | -0.85 (-0.93 to -0.72) | 2 / 32 | 1 / 5 |
| clash | 34 | 4.68 | 16.09 | -10.90 (-12.20 to -9.95) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.16 | 0.19 | +0.00 (-0.10 to +0.07) | 14 / 16 | 1 / 5 |
| rama_fav | 34 | 97.56 | 93.67 | +3.88 (+3.40 to +4.22) | 34 / 0 | 1 / 5 |
| rama_z | 34 | -0.12 | -1.35 | +1.26 (+0.80 to +1.50) | 31 / 3 | 1 / 5 |
| rot_out | 34 | 2.71 | 3.25 | -0.70 (-1.10 to -0.04) | 11 / 23 | 1 / 5 |
| cbeta | 34 | 1.00 | 3.50 | -2.75 (-4.00 to -1.00) | 5 / 26 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0038 | 0.0065 | -0.0024 (-0.0029 to -0.0014) | 4 / 30 | 1 / 5 |
| angle | 34 | 0.82 | 1.22 | -0.43 (-0.51 to -0.32) | 1 / 33 | 1 / 5 |
| ca_rmsd | 34 | 0.57 | 0.71 | -0.12 (-0.15 to -0.08) | 0 / 34 | 1 / 5 |
| ca_within1 | 34 | 0.94 | 0.87 | +0.06 (+0.04 to +0.08) | 34 / 0 | 1 / 5 |
| ca_within3 | 34 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 17 / 3 | 1 / 5 |
| chi1_same | 34 | 0.80 | 0.73 | +0.06 (+0.06 to +0.07) | 34 / 0 | 1 / 5 |
| scrambled_recovered_of_all | 34 | 0.26 | 0.44 | -0.16 (-0.20 to -0.14) | 0 / 34 | 1 / 5 |
| seconds | 34 | 307.00 | 492.12 | -167.68 (-219.20 to -99.85) | 4 / 30 | 1 / 5 |

celeris_r4 - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6407 | 0.6586 | -0.0153 (-0.0260 to -0.0053) | 2 / 22 | 1 / 5 |
| work_fsc | 34 | 0.6807 | 0.7141 | -0.0277 (-0.0411 to -0.0169) | 2 / 27 | 1 / 5 |
| work_minus_free | 34 | 0.06 | 0.07 | -0.01 (-0.02 to -0.01) | 6 / 28 | 1 / 5 |
| free_cc_mask | 34 | 0.8629 | 0.8075 | +0.0400 (+0.0316 to +0.0545) | 33 / 0 | 1 / 5 |
| free_q | 34 | 0.4313 | 0.4485 | -0.0139 (-0.0176 to -0.0095) | 2 / 32 | 1 / 5 |
| cc_mask_full | 34 | 0.8200 | 0.7929 | +0.0296 (+0.0231 to +0.0470) | 30 / 2 | 1 / 5 |
| q_full | 34 | 0.4815 | 0.5152 | -0.0359 (-0.0394 to -0.0260) | 0 / 34 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.6275 | 3.5798 | +0.0803 (+0.0635 to +0.1145) | 25 / 9 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.2462 | 3.2455 | +0.0103 (+0.0050 to +0.0135) | 21 / 4 | 1 / 5 |
| emringer | 34 | 1.50 | 1.40 | +0.15 (+0.01 to +0.26) | 24 / 10 | 1 / 5 |
| molprobity | 34 | 1.69 | 3.76 | -2.06 (-2.16 to -1.84) | 0 / 34 | 1 / 5 |
| clash | 34 | 4.90 | 36.01 | -30.69 (-32.80 to -22.89) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.18 | 5.91 | -5.70 (-7.02 to -4.66) | 0 / 34 | 1 / 5 |
| rama_fav | 34 | 97.62 | 77.41 | +20.45 (+18.32 to +22.84) | 34 / 0 | 1 / 5 |
| rama_z | 34 | -0.17 | -6.54 | +6.05 (+5.84 to +6.49) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 2.72 | 19.08 | -16.09 (-17.20 to -14.48) | 0 / 34 | 1 / 5 |
| cbeta | 34 | 0.75 | 17.25 | -16.50 (-24.00 to -10.50) | 1 / 33 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0038 | 0.0190 | -0.0149 (-0.0169 to -0.0120) | 0 / 34 | 1 / 5 |
| angle | 34 | 0.82 | 1.97 | -1.10 (-1.16 to -1.06) | 0 / 34 | 1 / 5 |
| ca_rmsd | 34 | 0.60 | 0.69 | -0.08 (-0.10 to -0.05) | 9 / 25 | 1 / 5 |
| ca_within1 | 34 | 0.94 | 0.91 | +0.02 (+0.01 to +0.04) | 28 / 6 | 1 / 5 |
| ca_within3 | 34 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 17 / 2 | 1 / 5 |
| chi1_same | 34 | 0.80 | 0.73 | +0.07 (+0.06 to +0.08) | 34 / 0 | 1 / 5 |
| scrambled_recovered_of_all | 34 | 0.25 | 0.02 | +0.23 (+0.19 to +0.26) | 34 / 0 | 1 / 5 |
| seconds | 34 | 307.00 | 80.08 | +232.15 (+165.15 to +302.00) | 34 / 0 | 1 / 5 |

celeris_r4 - celeris (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | celeris | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 39 | 0.6581 | 0.6549 | +0.0017 (+0.0005 to +0.0026) | 5 / 2 | 0 / 0 |
| work_fsc | 39 | 0.6836 | 0.6863 | +0.0023 (+0.0012 to +0.0034) | 7 / 2 | 0 / 0 |
| work_minus_free | 39 | 0.05 | 0.05 | +0.00 (+0.00 to +0.00) | 32 / 7 | 0 / 0 |
| free_cc_mask | 39 | 0.8566 | 0.8567 | +0.0006 (+0.0001 to +0.0008) | 0 / 0 | 0 / 0 |
| free_q | 39 | 0.4693 | 0.4676 | +0.0020 (+0.0010 to +0.0025) | 34 / 5 | 0 / 0 |
| cc_mask_full | 39 | 0.8192 | 0.8161 | +0.0015 (+0.0009 to +0.0020) | 3 / 0 | 0 / 0 |
| q_full | 39 | 0.5213 | 0.5103 | +0.0031 (+0.0020 to +0.0038) | 35 / 4 | 0 / 0 |
| d_fsc_model_05 | 39 | 3.6030 | 3.5900 | -0.0035 (-0.0070 to -0.0005) | 6 / 16 | 0 / 0 |
| d_fsc_model_0143 | 39 | 3.2200 | 3.2180 | -0.0005 (-0.0015 to +0.0000) | 3 / 4 | 0 / 0 |
| emringer | 39 | 1.60 | 1.61 | +0.09 (+0.01 to +0.13) | 27 / 12 | 0 / 0 |
| molprobity | 39 | 1.65 | 1.59 | +0.07 (+0.01 to +0.10) | 26 / 13 | 0 / 0 |
| clash | 39 | 4.68 | 4.66 | +0.10 (-0.03 to +0.28) | 25 / 14 | 0 / 0 |
| rama_out | 39 | 0.15 | 0.04 | +0.11 (+0.07 to +0.14) | 31 / 0 | 0 / 0 |
| rama_fav | 39 | 97.69 | 98.67 | -1.14 (-1.27 to -0.92) | 0 / 39 | 0 / 0 |
| rama_z | 39 | -0.10 | 1.52 | -1.63 (-1.71 to -1.55) | 0 / 39 | 0 / 0 |
| rot_out | 39 | 2.70 | 2.98 | -0.28 (-0.39 to -0.17) | 8 / 31 | 0 / 0 |
| cbeta | 39 | 0.50 | 0.50 | +0.00 (+0.00 to +0.00) | 11 / 10 | 0 / 0 |
| cablam_out | 0 | - | - | - | - | 0 / 0 |
| bond | 39 | 0.0039 | 0.0038 | +0.0000 (-0.0001 to +0.0000) | 11 / 17 | 0 / 0 |
| angle | 39 | 0.82 | 0.83 | -0.01 (-0.01 to -0.01) | 10 / 26 | 0 / 0 |
| ca_rmsd | 39 | 0.58 | 0.60 | -0.01 (-0.01 to -0.00) | 7 / 31 | 0 / 0 |
| ca_within1 | 39 | 0.94 | 0.93 | +0.00 (+0.00 to +0.01) | 28 / 10 | 0 / 0 |
| ca_within3 | 39 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 1 / 1 | 0 / 0 |
| chi1_same | 39 | 0.80 | 0.80 | +0.00 (-0.00 to +0.00) | 22 / 17 | 0 / 0 |
| scrambled_recovered_of_all | 39 | 0.25 | 0.26 | -0.00 (-0.01 to +0.00) | 11 / 24 | 0 / 0 |
| seconds | 39 | 302.30 | 119.00 | +199.05 (+170.15 to +246.30) | 39 / 0 | 0 / 0 |

Against the start each program was given (free FSC on the half arms, CC_mask on the full arm):

- celeris: +0.1991 (+0.1883 to +0.2266), higher in 39, lower in 0 of 39
- phenix: +0.1262 (+0.1058 to +0.1386), higher in 32, lower in 3 of 35
- servalcat: +0.2054 (+0.1754 to +0.2401), higher in 35, lower in 0 of 35
- celeris_r4: +0.2020 (+0.1906 to +0.2308), higher in 39, lower in 0 of 39

Entries outside the limits of the protocol's section 6.3: celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 10, Rama-Z < -2 0; phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 11; servalcat: bonds > 0.02 A 16, angles > 2 deg 12, Rama outliers > 0.5 % and above the start's 10, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 35; celeris_r4: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 0

### Half-map arm, perturbed start (n) (40 entries; failures: celeris 1, phenix 6, servalcat 5, celeris_r4 1)


celeris - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 33 | 0.6730 | 0.5975 | +0.0644 (+0.0520 to +0.0788) | 33 / 0 | 1 / 6 |
| work_fsc | 33 | 0.7217 | 0.6147 | +0.1129 (+0.0737 to +0.1224) | 33 / 0 | 1 / 6 |
| work_minus_free | 33 | 0.05 | 0.02 | +0.03 (+0.02 to +0.05) | 33 / 0 | 1 / 6 |
| free_cc_mask | 33 | 0.8731 | 0.7836 | +0.0708 (+0.0534 to +0.0783) | 33 / 0 | 1 / 6 |
| free_q | 33 | 0.4952 | 0.4808 | +0.0144 (+0.0108 to +0.0185) | 31 / 2 | 1 / 6 |
| cc_mask_full | 33 | 0.8421 | 0.7348 | +0.1064 (+0.0930 to +0.1156) | 33 / 0 | 1 / 6 |
| q_full | 33 | 0.5532 | 0.5221 | +0.0140 (+0.0123 to +0.0171) | 30 / 3 | 1 / 6 |
| d_fsc_model_05 | 33 | 3.5505 | 3.6460 | -0.0955 (-0.1770 to -0.0380) | 3 / 30 | 1 / 6 |
| d_fsc_model_0143 | 33 | 3.1625 | 3.1630 | +0.0005 (-0.0020 to +0.0035) | 10 / 10 | 1 / 6 |
| emringer | 33 | 2.17 | 1.32 | +0.85 (+0.51 to +0.98) | 29 / 4 | 1 / 6 |
| molprobity | 33 | 1.27 | 2.12 | -0.78 (-0.96 to -0.68) | 1 / 32 | 1 / 6 |
| clash | 33 | 4.05 | 10.97 | -6.92 (-8.30 to -5.73) | 0 / 33 | 1 / 6 |
| rama_out | 33 | 0.04 | 0.00 | +0.00 (+0.00 to +0.03) | 13 / 9 | 1 / 6 |
| rama_fav | 33 | 98.90 | 95.71 | +3.29 (+2.98 to +4.03) | 33 / 0 | 1 / 6 |
| rama_z | 33 | 1.84 | -0.47 | +2.43 (+2.19 to +2.65) | 33 / 0 | 1 / 6 |
| rot_out | 33 | 1.11 | 2.19 | -1.07 (-1.29 to -0.70) | 6 / 27 | 1 / 6 |
| cbeta | 33 | 0.00 | 0.00 | +0.00 (+0.00 to +0.00) | 9 / 10 | 1 / 6 |
| cablam_out | 0 | - | - | - | - | 1 / 6 |
| bond | 33 | 0.0042 | 0.0037 | +0.0006 (+0.0001 to +0.0008) | 23 / 10 | 1 / 6 |
| angle | 33 | 0.82 | 0.89 | -0.07 (-0.10 to -0.03) | 9 / 24 | 1 / 6 |
| ca_rmsd | 33 | 0.50 | 0.63 | -0.09 (-0.12 to -0.05) | 2 / 31 | 1 / 6 |
| ca_within1 | 33 | 0.96 | 0.92 | +0.04 (+0.03 to +0.06) | 30 / 3 | 1 / 6 |
| ca_within3 | 33 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 4 / 2 | 1 / 6 |
| chi1_same | 33 | 0.93 | 0.81 | +0.11 (+0.10 to +0.13) | 33 / 0 | 1 / 6 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 6 |
| seconds | 33 | 109.20 | 466.20 | -339.10 (-444.70 to -281.70) | 0 / 33 | 1 / 6 |

celeris - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6604 | 0.6832 | -0.0222 (-0.0406 to -0.0167) | 0 / 30 | 1 / 5 |
| work_fsc | 34 | 0.6979 | 0.7464 | -0.0349 (-0.0459 to -0.0243) | 1 / 33 | 1 / 5 |
| work_minus_free | 34 | 0.06 | 0.07 | -0.01 (-0.02 to -0.01) | 5 / 29 | 1 / 5 |
| free_cc_mask | 34 | 0.8661 | 0.8180 | +0.0263 (+0.0198 to +0.0488) | 33 / 1 | 1 / 5 |
| free_q | 34 | 0.4519 | 0.4673 | -0.0149 (-0.0179 to -0.0106) | 1 / 33 | 1 / 5 |
| cc_mask_full | 34 | 0.8398 | 0.7919 | +0.0240 (+0.0190 to +0.0374) | 28 / 3 | 1 / 5 |
| q_full | 34 | 0.4991 | 0.5404 | -0.0347 (-0.0432 to -0.0260) | 0 / 34 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.5987 | 3.4950 | +0.0760 (+0.0455 to +0.1200) | 25 / 9 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.2443 | 3.2415 | +0.0090 (+0.0060 to +0.0135) | 23 / 3 | 1 / 5 |
| emringer | 34 | 2.00 | 1.86 | +0.13 (+0.01 to +0.20) | 23 / 11 | 1 / 5 |
| molprobity | 34 | 1.30 | 3.56 | -2.05 (-2.25 to -1.90) | 0 / 34 | 1 / 5 |
| clash | 34 | 4.25 | 26.00 | -20.73 (-25.21 to -13.73) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.04 | 5.43 | -5.41 (-6.62 to -4.62) | 0 / 34 | 1 / 5 |
| rama_fav | 34 | 98.89 | 77.57 | +21.14 (+17.84 to +22.79) | 34 / 0 | 1 / 5 |
| rama_z | 34 | 1.90 | -6.22 | +8.02 (+7.81 to +8.65) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 1.15 | 14.86 | -13.73 (-15.65 to -11.85) | 0 / 34 | 1 / 5 |
| cbeta | 34 | 0.00 | 12.25 | -11.50 (-16.00 to -6.00) | 1 / 33 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0041 | 0.0170 | -0.0133 (-0.0141 to -0.0115) | 0 / 34 | 1 / 5 |
| angle | 34 | 0.83 | 1.93 | -1.08 (-1.14 to -1.02) | 0 / 34 | 1 / 5 |
| ca_rmsd | 34 | 0.53 | 0.63 | -0.07 (-0.10 to -0.04) | 7 / 27 | 1 / 5 |
| ca_within1 | 34 | 0.96 | 0.94 | +0.02 (+0.01 to +0.03) | 25 / 9 | 1 / 5 |
| ca_within3 | 34 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 16 / 1 | 1 / 5 |
| chi1_same | 34 | 0.92 | 0.90 | +0.03 (+0.03 to +0.04) | 31 / 3 | 1 / 5 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 5 |
| seconds | 34 | 103.83 | 79.47 | +17.75 (+8.00 to +31.55) | 27 / 7 | 1 / 5 |

celeris_r4 - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 33 | 0.6730 | 0.5975 | +0.0674 (+0.0538 to +0.0791) | 33 / 0 | 1 / 6 |
| work_fsc | 33 | 0.7197 | 0.6147 | +0.1139 (+0.0761 to +0.1234) | 33 / 0 | 1 / 6 |
| work_minus_free | 33 | 0.05 | 0.02 | +0.03 (+0.02 to +0.05) | 33 / 0 | 1 / 6 |
| free_cc_mask | 33 | 0.8740 | 0.7836 | +0.0717 (+0.0534 to +0.0777) | 33 / 0 | 1 / 6 |
| free_q | 33 | 0.4980 | 0.4808 | +0.0166 (+0.0126 to +0.0188) | 31 / 2 | 1 / 6 |
| cc_mask_full | 33 | 0.8434 | 0.7348 | +0.1075 (+0.0942 to +0.1141) | 33 / 0 | 1 / 6 |
| q_full | 33 | 0.5558 | 0.5221 | +0.0166 (+0.0139 to +0.0195) | 30 / 3 | 1 / 6 |
| d_fsc_model_05 | 33 | 3.5570 | 3.6460 | -0.1010 (-0.1765 to -0.0380) | 3 / 30 | 1 / 6 |
| d_fsc_model_0143 | 33 | 3.1615 | 3.1630 | +0.0005 (-0.0015 to +0.0045) | 10 / 8 | 1 / 6 |
| emringer | 33 | 2.26 | 1.32 | +0.90 (+0.62 to +1.06) | 29 / 4 | 1 / 6 |
| molprobity | 33 | 1.31 | 2.12 | -0.68 (-0.85 to -0.62) | 1 / 32 | 1 / 6 |
| clash | 33 | 4.07 | 10.97 | -7.04 (-8.28 to -5.79) | 0 / 33 | 1 / 6 |
| rama_out | 33 | 0.11 | 0.00 | +0.07 (+0.00 to +0.12) | 21 / 4 | 1 / 6 |
| rama_fav | 33 | 97.82 | 95.71 | +2.33 (+1.98 to +2.83) | 33 / 0 | 1 / 6 |
| rama_z | 33 | 0.20 | -0.47 | +0.96 (+0.35 to +1.10) | 27 / 6 | 1 / 6 |
| rot_out | 33 | 0.99 | 2.19 | -1.16 (-1.42 to -0.84) | 5 / 28 | 1 / 6 |
| cbeta | 33 | 0.00 | 0.00 | +0.00 (+0.00 to +0.00) | 7 / 10 | 1 / 6 |
| cablam_out | 0 | - | - | - | - | 1 / 6 |
| bond | 33 | 0.0041 | 0.0037 | +0.0004 (+0.0001 to +0.0008) | 23 / 10 | 1 / 6 |
| angle | 33 | 0.81 | 0.89 | -0.07 (-0.11 to -0.03) | 9 / 24 | 1 / 6 |
| ca_rmsd | 33 | 0.50 | 0.63 | -0.10 (-0.13 to -0.06) | 2 / 31 | 1 / 6 |
| ca_within1 | 33 | 0.96 | 0.92 | +0.04 (+0.03 to +0.06) | 30 / 3 | 1 / 6 |
| ca_within3 | 33 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 4 / 4 | 1 / 6 |
| chi1_same | 33 | 0.93 | 0.81 | +0.11 (+0.10 to +0.13) | 33 / 0 | 1 / 6 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 6 |
| seconds | 33 | 277.50 | 466.20 | -157.55 (-300.85 to -119.05) | 3 / 30 | 1 / 6 |

celeris_r4 - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6611 | 0.6832 | -0.0215 (-0.0386 to -0.0146) | 0 / 28 | 1 / 5 |
| work_fsc | 34 | 0.6996 | 0.7464 | -0.0336 (-0.0428 to -0.0251) | 1 / 33 | 1 / 5 |
| work_minus_free | 34 | 0.06 | 0.07 | -0.01 (-0.02 to -0.01) | 5 / 29 | 1 / 5 |
| free_cc_mask | 34 | 0.8658 | 0.8180 | +0.0272 (+0.0204 to +0.0496) | 33 / 1 | 1 / 5 |
| free_q | 34 | 0.4541 | 0.4673 | -0.0136 (-0.0168 to -0.0088) | 3 / 31 | 1 / 5 |
| cc_mask_full | 34 | 0.8410 | 0.7919 | +0.0259 (+0.0210 to +0.0391) | 28 / 3 | 1 / 5 |
| q_full | 34 | 0.5017 | 0.5404 | -0.0335 (-0.0416 to -0.0261) | 0 / 34 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.5972 | 3.4950 | +0.0678 (+0.0440 to +0.1245) | 25 / 9 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.2410 | 3.2415 | +0.0095 (+0.0042 to +0.0145) | 22 / 3 | 1 / 5 |
| emringer | 34 | 2.19 | 1.86 | +0.17 (+0.08 to +0.31) | 25 / 9 | 1 / 5 |
| molprobity | 34 | 1.35 | 3.56 | -1.99 (-2.23 to -1.86) | 0 / 34 | 1 / 5 |
| clash | 34 | 4.38 | 26.00 | -20.44 (-25.09 to -13.77) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.10 | 5.43 | -5.35 (-6.62 to -4.62) | 0 / 34 | 1 / 5 |
| rama_fav | 34 | 97.78 | 77.57 | +20.36 (+16.45 to +21.84) | 34 / 0 | 1 / 5 |
| rama_z | 34 | 0.20 | -6.22 | +6.45 (+6.00 to +6.78) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 1.12 | 14.86 | -13.93 (-15.95 to -11.96) | 0 / 34 | 1 / 5 |
| cbeta | 34 | 0.00 | 12.25 | -11.50 (-16.00 to -6.00) | 0 / 34 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0041 | 0.0170 | -0.0133 (-0.0140 to -0.0115) | 0 / 34 | 1 / 5 |
| angle | 34 | 0.81 | 1.93 | -1.10 (-1.15 to -1.03) | 0 / 34 | 1 / 5 |
| ca_rmsd | 34 | 0.53 | 0.63 | -0.07 (-0.09 to -0.05) | 8 / 26 | 1 / 5 |
| ca_within1 | 34 | 0.96 | 0.94 | +0.02 (+0.01 to +0.04) | 27 / 7 | 1 / 5 |
| ca_within3 | 34 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 15 / 2 | 1 / 5 |
| chi1_same | 34 | 0.93 | 0.90 | +0.03 (+0.03 to +0.04) | 31 / 3 | 1 / 5 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 5 |
| seconds | 34 | 262.73 | 79.47 | +170.72 (+131.65 to +233.65) | 34 / 0 | 1 / 5 |

celeris_r4 - celeris (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | celeris | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 39 | 0.6730 | 0.6730 | +0.0006 (+0.0001 to +0.0014) | 0 / 1 | 0 / 0 |
| work_fsc | 39 | 0.7187 | 0.7194 | +0.0011 (+0.0006 to +0.0022) | 2 / 1 | 0 / 0 |
| work_minus_free | 39 | 0.05 | 0.05 | +0.00 (+0.00 to +0.00) | 31 / 8 | 0 / 0 |
| free_cc_mask | 39 | 0.8612 | 0.8613 | +0.0006 (+0.0001 to +0.0008) | 0 / 0 | 0 / 0 |
| free_q | 39 | 0.4903 | 0.4890 | +0.0013 (+0.0008 to +0.0018) | 36 / 3 | 0 / 0 |
| cc_mask_full | 39 | 0.8387 | 0.8381 | +0.0012 (+0.0007 to +0.0017) | 0 / 0 | 0 / 0 |
| q_full | 39 | 0.5558 | 0.5532 | +0.0020 (+0.0013 to +0.0026) | 35 / 4 | 0 / 0 |
| d_fsc_model_05 | 39 | 3.5570 | 3.5505 | +0.0000 (-0.0015 to +0.0005) | 6 / 8 | 0 / 0 |
| d_fsc_model_0143 | 39 | 3.2065 | 3.2045 | +0.0000 (+0.0000 to +0.0000) | 4 / 3 | 0 / 0 |
| emringer | 39 | 2.26 | 2.17 | +0.07 (+0.03 to +0.14) | 30 / 9 | 0 / 0 |
| molprobity | 39 | 1.30 | 1.27 | +0.03 (+0.00 to +0.10) | 25 / 9 | 0 / 0 |
| clash | 39 | 4.07 | 4.05 | +0.05 (-0.04 to +0.18) | 23 / 15 | 0 / 0 |
| rama_out | 39 | 0.09 | 0.04 | +0.04 (+0.00 to +0.10) | 21 / 1 | 0 / 0 |
| rama_fav | 39 | 97.84 | 98.91 | -1.10 (-1.24 to -0.85) | 0 / 39 | 0 / 0 |
| rama_z | 39 | 0.20 | 1.93 | -1.64 (-1.75 to -1.56) | 0 / 39 | 0 / 0 |
| rot_out | 39 | 0.99 | 1.11 | -0.10 (-0.21 to -0.01) | 7 / 27 | 0 / 0 |
| cbeta | 39 | 0.00 | 0.00 | +0.00 (+0.00 to +0.00) | 4 / 10 | 0 / 0 |
| cablam_out | 0 | - | - | - | - | 0 / 0 |
| bond | 39 | 0.0042 | 0.0043 | +0.0000 (-0.0001 to +0.0000) | 13 / 16 | 0 / 0 |
| angle | 39 | 0.81 | 0.83 | -0.01 (-0.01 to +0.00) | 11 / 25 | 0 / 0 |
| ca_rmsd | 39 | 0.50 | 0.50 | -0.00 (-0.01 to -0.00) | 11 / 26 | 0 / 0 |
| ca_within1 | 39 | 0.96 | 0.96 | +0.00 (+0.00 to +0.00) | 25 / 9 | 0 / 0 |
| ca_within3 | 39 | 1.00 | 1.00 | +0.00 (+0.00 to +0.00) | 0 / 4 | 0 / 0 |
| chi1_same | 39 | 0.93 | 0.93 | +0.00 (+0.00 to +0.00) | 30 / 9 | 0 / 0 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 0 / 0 |
| seconds | 39 | 256.55 | 100.20 | +161.45 (+134.25 to +198.35) | 39 / 0 | 0 / 0 |

Against the start each program was given (free FSC on the half arms, CC_mask on the full arm):

- celeris: +0.1863 (+0.1701 to +0.2072), higher in 38, lower in 1 of 39
- phenix: +0.1169 (+0.0862 to +0.1318), higher in 30, lower in 4 of 34
- servalcat: +0.1962 (+0.1704 to +0.2334), higher in 35, lower in 0 of 35
- celeris_r4: +0.1868 (+0.1699 to +0.2071), higher in 38, lower in 0 of 39

Entries outside the limits of the protocol's section 6.3: celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 16, Rama-Z < -2 0; phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 6; servalcat: bonds > 0.02 A 12, angles > 2 deg 9, Rama outliers > 0.5 % and above the start's 9, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 35; celeris_r4: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 0

### Half-map arm, predicted start (af) (35 entries; failures: celeris 1, phenix 2, servalcat 0, celeris_r4 1)


celeris - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 32 | 0.6367 | 0.4826 | +0.1480 (+0.1034 to +0.1778) | 32 / 0 | 1 / 2 |
| work_fsc | 32 | 0.6805 | 0.5065 | +0.1768 (+0.1409 to +0.2156) | 32 / 0 | 1 / 2 |
| work_minus_free | 32 | 0.05 | 0.02 | +0.03 (+0.02 to +0.04) | 32 / 0 | 1 / 2 |
| free_cc_mask | 32 | 0.8230 | 0.6882 | +0.1454 (+0.1094 to +0.1697) | 32 / 0 | 1 / 2 |
| free_q | 32 | 0.4377 | 0.3749 | +0.0477 (+0.0203 to +0.0848) | 31 / 1 | 1 / 2 |
| cc_mask_full | 32 | 0.8050 | 0.5992 | +0.1810 (+0.1595 to +0.2286) | 32 / 0 | 1 / 2 |
| q_full | 32 | 0.4724 | 0.4165 | +0.0601 (+0.0214 to +0.1032) | 30 / 2 | 1 / 2 |
| d_fsc_model_05 | 32 | 3.6265 | 3.9745 | -0.3498 (-1.0870 to -0.2210) | 2 / 29 | 1 / 2 |
| d_fsc_model_0143 | 32 | 3.2268 | 3.3125 | -0.0475 (-0.1775 to -0.0105) | 3 / 24 | 1 / 2 |
| emringer | 32 | 2.01 | 1.15 | +0.78 (+0.31 to +1.00) | 30 / 2 | 1 / 2 |
| molprobity | 32 | 1.19 | 1.82 | -0.63 (-0.72 to -0.45) | 0 / 32 | 1 / 2 |
| clash | 32 | 3.28 | 12.24 | -8.65 (-10.39 to -7.59) | 0 / 32 | 1 / 2 |
| rama_out | 32 | 0.00 | 0.03 | +0.00 (-0.04 to +0.00) | 8 / 13 | 1 / 2 |
| rama_fav | 32 | 99.24 | 97.54 | +1.80 (+1.23 to +2.21) | 31 / 1 | 1 / 2 |
| rama_z | 32 | 2.25 | 0.62 | +1.56 (+1.50 to +1.79) | 32 / 0 | 1 / 2 |
| rot_out | 32 | 1.29 | 1.47 | -0.10 (-0.53 to +0.48) | 15 / 16 | 1 / 2 |
| cbeta | 32 | 0.00 | 0.00 | +0.00 (-0.50 to +0.00) | 5 / 12 | 1 / 2 |
| cablam_out | 0 | - | - | - | - | 1 / 2 |
| bond | 32 | 0.0040 | 0.0043 | -0.0003 (-0.0011 to +0.0001) | 12 / 20 | 1 / 2 |
| angle | 32 | 0.78 | 0.79 | -0.02 (-0.11 to +0.04) | 14 / 18 | 1 / 2 |
| ca_rmsd | 32 | 1.62 | 3.09 | -0.60 (-0.90 to -0.25) | 4 / 28 | 1 / 2 |
| ca_within1 | 32 | 0.81 | 0.68 | +0.11 (+0.05 to +0.19) | 29 / 3 | 1 / 2 |
| ca_within3 | 32 | 0.95 | 0.89 | +0.07 (+0.02 to +0.11) | 28 / 3 | 1 / 2 |
| chi1_same | 32 | 0.69 | 0.64 | +0.04 (+0.03 to +0.05) | 30 / 2 | 1 / 2 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 2 |
| seconds | 32 | 107.95 | 415.38 | -341.18 (-436.02 to -255.45) | 0 / 32 | 1 / 2 |

celeris - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6267 | 0.6291 | -0.0043 (-0.0106 to +0.0105) | 14 / 16 | 1 / 0 |
| work_fsc | 34 | 0.6805 | 0.6914 | -0.0140 (-0.0217 to +0.0001) | 10 / 21 | 1 / 0 |
| work_minus_free | 34 | 0.06 | 0.06 | -0.01 (-0.01 to -0.00) | 9 / 24 | 1 / 0 |
| free_cc_mask | 34 | 0.8230 | 0.7612 | +0.0564 (+0.0486 to +0.0994) | 33 / 0 | 1 / 0 |
| free_q | 34 | 0.4236 | 0.4336 | -0.0038 (-0.0084 to +0.0038) | 13 / 21 | 1 / 0 |
| cc_mask_full | 34 | 0.8030 | 0.7136 | +0.0759 (+0.0506 to +0.0940) | 32 / 1 | 1 / 0 |
| q_full | 34 | 0.4676 | 0.5211 | -0.0187 (-0.0322 to -0.0089) | 7 / 27 | 1 / 0 |
| d_fsc_model_05 | 34 | 3.6590 | 3.6630 | +0.0192 (-0.3355 to +0.0600) | 18 / 16 | 1 / 0 |
| d_fsc_model_0143 | 34 | 3.2633 | 3.2500 | +0.0008 (-0.0045 to +0.0067) | 12 / 11 | 1 / 0 |
| emringer | 34 | 1.92 | 1.78 | +0.19 (+0.09 to +0.23) | 26 / 8 | 1 / 0 |
| molprobity | 34 | 1.21 | 3.27 | -1.85 (-1.99 to -1.74) | 0 / 34 | 1 / 0 |
| clash | 34 | 3.67 | 22.20 | -16.91 (-23.09 to -11.13) | 0 / 34 | 1 / 0 |
| rama_out | 34 | 0.00 | 3.09 | -3.09 (-3.32 to -2.23) | 0 / 34 | 1 / 0 |
| rama_fav | 34 | 99.24 | 85.61 | +13.46 (+12.11 to +14.30) | 34 / 0 | 1 / 0 |
| rama_z | 34 | 2.24 | -6.18 | +8.28 (+7.86 to +8.79) | 34 / 0 | 1 / 0 |
| rot_out | 34 | 1.35 | 10.45 | -9.16 (-10.68 to -7.17) | 1 / 32 | 1 / 0 |
| cbeta | 34 | 0.00 | 4.00 | -2.75 (-4.00 to -1.25) | 5 / 26 | 1 / 0 |
| cablam_out | 0 | - | - | - | - | 1 / 0 |
| bond | 34 | 0.0040 | 0.0155 | -0.0114 (-0.0131 to -0.0106) | 0 / 34 | 1 / 0 |
| angle | 34 | 0.79 | 1.73 | -0.89 (-0.94 to -0.81) | 0 / 34 | 1 / 0 |
| ca_rmsd | 34 | 1.62 | 2.74 | -0.31 (-0.78 to -0.06) | 8 / 26 | 1 / 0 |
| ca_within1 | 34 | 0.79 | 0.79 | +0.01 (-0.01 to +0.03) | 20 / 14 | 1 / 0 |
| ca_within3 | 34 | 0.95 | 0.91 | +0.02 (+0.00 to +0.07) | 24 / 9 | 1 / 0 |
| chi1_same | 34 | 0.69 | 0.64 | +0.04 (+0.02 to +0.04) | 32 / 2 | 1 / 0 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 0 |
| seconds | 34 | 108.78 | 77.42 | +25.10 (+16.95 to +32.00) | 29 / 5 | 1 / 0 |

celeris_r4 - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 32 | 0.6381 | 0.4826 | +0.1500 (+0.1013 to +0.1799) | 32 / 0 | 1 / 2 |
| work_fsc | 32 | 0.6818 | 0.5065 | +0.1686 (+0.1409 to +0.2271) | 32 / 0 | 1 / 2 |
| work_minus_free | 32 | 0.05 | 0.02 | +0.03 (+0.02 to +0.04) | 32 / 0 | 1 / 2 |
| free_cc_mask | 32 | 0.8253 | 0.6882 | +0.1452 (+0.1102 to +0.1683) | 32 / 0 | 1 / 2 |
| free_q | 32 | 0.4401 | 0.3749 | +0.0490 (+0.0216 to +0.0913) | 32 / 0 | 1 / 2 |
| cc_mask_full | 32 | 0.8097 | 0.5992 | +0.1830 (+0.1604 to +0.2255) | 32 / 0 | 1 / 2 |
| q_full | 32 | 0.4774 | 0.4165 | +0.0621 (+0.0220 to +0.1123) | 31 / 1 | 1 / 2 |
| d_fsc_model_05 | 32 | 3.6162 | 3.9745 | -0.3580 (-1.1930 to -0.2220) | 3 / 29 | 1 / 2 |
| d_fsc_model_0143 | 32 | 3.2323 | 3.3125 | -0.0527 (-0.1625 to -0.0135) | 2 / 24 | 1 / 2 |
| emringer | 32 | 2.15 | 1.15 | +0.77 (+0.33 to +0.98) | 30 / 2 | 1 / 2 |
| molprobity | 32 | 1.21 | 1.82 | -0.59 (-0.70 to -0.45) | 0 / 32 | 1 / 2 |
| clash | 32 | 3.58 | 12.24 | -8.52 (-10.12 to -7.39) | 0 / 32 | 1 / 2 |
| rama_out | 32 | 0.10 | 0.03 | +0.00 (+0.00 to +0.09) | 14 / 9 | 1 / 2 |
| rama_fav | 32 | 98.56 | 97.54 | +0.82 (+0.59 to +1.69) | 28 / 4 | 1 / 2 |
| rama_z | 32 | 0.45 | 0.62 | -0.18 (-0.39 to -0.02) | 11 / 21 | 1 / 2 |
| rot_out | 32 | 1.22 | 1.47 | -0.17 (-0.57 to +0.39) | 13 / 19 | 1 / 2 |
| cbeta | 32 | 0.00 | 0.00 | +0.00 (-1.26 to +0.00) | 2 / 14 | 1 / 2 |
| cablam_out | 0 | - | - | - | - | 1 / 2 |
| bond | 32 | 0.0040 | 0.0043 | -0.0002 (-0.0010 to +0.0002) | 14 / 18 | 1 / 2 |
| angle | 32 | 0.80 | 0.79 | -0.05 (-0.12 to +0.04) | 14 / 18 | 1 / 2 |
| ca_rmsd | 32 | 1.60 | 3.09 | -0.52 (-0.91 to -0.21) | 5 / 27 | 1 / 2 |
| ca_within1 | 32 | 0.81 | 0.68 | +0.11 (+0.04 to +0.20) | 29 / 3 | 1 / 2 |
| ca_within3 | 32 | 0.95 | 0.89 | +0.06 (+0.02 to +0.11) | 28 / 2 | 1 / 2 |
| chi1_same | 32 | 0.69 | 0.64 | +0.04 (+0.03 to +0.05) | 29 / 2 | 1 / 2 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 2 |
| seconds | 32 | 289.25 | 415.38 | -148.43 (-219.35 to -86.55) | 4 / 28 | 1 / 2 |

celeris_r4 - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6294 | 0.6291 | -0.0010 (-0.0076 to +0.0130) | 15 / 14 | 1 / 0 |
| work_fsc | 34 | 0.6818 | 0.6914 | -0.0097 (-0.0189 to +0.0076) | 12 / 19 | 1 / 0 |
| work_minus_free | 34 | 0.06 | 0.06 | -0.01 (-0.01 to -0.00) | 11 / 23 | 1 / 0 |
| free_cc_mask | 34 | 0.8253 | 0.7612 | +0.0575 (+0.0503 to +0.1004) | 33 / 0 | 1 / 0 |
| free_q | 34 | 0.4260 | 0.4336 | -0.0014 (-0.0071 to +0.0080) | 16 / 18 | 1 / 0 |
| cc_mask_full | 34 | 0.8065 | 0.7136 | +0.0780 (+0.0509 to +0.0940) | 32 / 1 | 1 / 0 |
| q_full | 34 | 0.4731 | 0.5211 | -0.0155 (-0.0291 to -0.0075) | 8 / 26 | 1 / 0 |
| d_fsc_model_05 | 34 | 3.6475 | 3.6630 | +0.0158 (-0.2870 to +0.0460) | 19 / 15 | 1 / 0 |
| d_fsc_model_0143 | 34 | 3.2700 | 3.2500 | +0.0005 (-0.0040 to +0.0070) | 12 / 10 | 1 / 0 |
| emringer | 34 | 2.09 | 1.78 | +0.21 (+0.08 to +0.33) | 25 / 9 | 1 / 0 |
| molprobity | 34 | 1.24 | 3.27 | -1.84 (-2.00 to -1.64) | 0 / 34 | 1 / 0 |
| clash | 34 | 3.74 | 22.20 | -17.23 (-22.86 to -11.16) | 0 / 34 | 1 / 0 |
| rama_out | 34 | 0.10 | 3.09 | -2.83 (-3.31 to -2.12) | 1 / 33 | 1 / 0 |
| rama_fav | 34 | 98.56 | 85.61 | +12.47 (+11.18 to +13.62) | 34 / 0 | 1 / 0 |
| rama_z | 34 | 0.45 | -6.18 | +6.30 (+5.98 to +7.12) | 34 / 0 | 1 / 0 |
| rot_out | 34 | 1.24 | 10.45 | -9.15 (-10.85 to -7.25) | 1 / 33 | 1 / 0 |
| cbeta | 34 | 0.00 | 4.00 | -3.25 (-6.00 to -2.25) | 2 / 28 | 1 / 0 |
| cablam_out | 0 | - | - | - | - | 1 / 0 |
| bond | 34 | 0.0040 | 0.0155 | -0.0112 (-0.0140 to -0.0103) | 0 / 34 | 1 / 0 |
| angle | 34 | 0.80 | 1.73 | -0.89 (-0.95 to -0.85) | 0 / 34 | 1 / 0 |
| ca_rmsd | 34 | 1.60 | 2.74 | -0.24 (-0.66 to -0.02) | 8 / 26 | 1 / 0 |
| ca_within1 | 34 | 0.79 | 0.79 | +0.01 (-0.00 to +0.03) | 20 / 14 | 1 / 0 |
| ca_within3 | 34 | 0.95 | 0.91 | +0.02 (+0.00 to +0.07) | 25 / 7 | 1 / 0 |
| chi1_same | 34 | 0.69 | 0.64 | +0.04 (+0.02 to +0.05) | 32 / 2 | 1 / 0 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 1 / 0 |
| seconds | 34 | 289.25 | 77.42 | +180.22 (+135.95 to +237.50) | 34 / 0 | 1 / 0 |

celeris_r4 - celeris (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | celeris | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| free_fsc | 34 | 0.6294 | 0.6267 | +0.0011 (+0.0006 to +0.0021) | 6 / 2 | 0 / 0 |
| work_fsc | 34 | 0.6818 | 0.6805 | +0.0018 (+0.0012 to +0.0039) | 10 / 2 | 0 / 0 |
| work_minus_free | 34 | 0.06 | 0.06 | +0.00 (+0.00 to +0.00) | 30 / 4 | 0 / 0 |
| free_cc_mask | 34 | 0.8253 | 0.8230 | +0.0007 (+0.0004 to +0.0016) | 5 / 0 | 0 / 0 |
| free_q | 34 | 0.4260 | 0.4236 | +0.0019 (+0.0012 to +0.0037) | 29 / 5 | 0 / 0 |
| cc_mask_full | 34 | 0.8065 | 0.8030 | +0.0015 (+0.0005 to +0.0027) | 6 / 2 | 0 / 0 |
| q_full | 34 | 0.4731 | 0.4676 | +0.0027 (+0.0013 to +0.0050) | 29 / 5 | 0 / 0 |
| d_fsc_model_05 | 34 | 3.6475 | 3.6590 | -0.0045 (-0.0115 to -0.0000) | 7 / 17 | 0 / 0 |
| d_fsc_model_0143 | 34 | 3.2700 | 3.2633 | -0.0003 (-0.0015 to +0.0003) | 6 / 8 | 0 / 0 |
| emringer | 34 | 2.09 | 1.92 | +0.03 (-0.06 to +0.09) | 20 / 14 | 0 / 0 |
| molprobity | 34 | 1.24 | 1.21 | +0.02 (-0.01 to +0.06) | 19 / 15 | 0 / 0 |
| clash | 34 | 3.74 | 3.67 | +0.03 (-0.09 to +0.17) | 19 / 14 | 0 / 0 |
| rama_out | 34 | 0.10 | 0.00 | +0.04 (+0.00 to +0.10) | 19 / 2 | 0 / 0 |
| rama_fav | 34 | 98.56 | 99.24 | -0.67 (-0.78 to -0.53) | 1 / 33 | 0 / 0 |
| rama_z | 34 | 0.45 | 2.24 | -1.75 (-1.88 to -1.66) | 0 / 34 | 0 / 0 |
| rot_out | 34 | 1.24 | 1.35 | -0.06 (-0.17 to +0.03) | 13 / 21 | 0 / 0 |
| cbeta | 34 | 0.00 | 0.00 | +0.00 (+0.00 to +0.00) | 2 / 9 | 0 / 0 |
| cablam_out | 0 | - | - | - | - | 0 / 0 |
| bond | 34 | 0.0040 | 0.0040 | +0.0000 (-0.0001 to +0.0001) | 13 / 13 | 0 / 0 |
| angle | 34 | 0.80 | 0.79 | +0.00 (-0.01 to +0.01) | 14 / 15 | 0 / 0 |
| ca_rmsd | 34 | 1.60 | 1.62 | -0.00 (-0.01 to +0.00) | 14 / 20 | 0 / 0 |
| ca_within1 | 34 | 0.79 | 0.79 | +0.00 (+0.00 to +0.00) | 24 / 9 | 0 / 0 |
| ca_within3 | 34 | 0.95 | 0.95 | +0.00 (-0.00 to +0.00) | 15 / 16 | 0 / 0 |
| chi1_same | 34 | 0.69 | 0.69 | +0.00 (-0.00 to +0.00) | 19 / 15 | 0 / 0 |
| scrambled_recovered_of_all | 0 | - | - | - | - | 0 / 0 |
| seconds | 34 | 289.25 | 108.78 | +174.35 (+116.90 to +211.75) | 34 / 0 | 0 / 0 |

Against the start each program was given (free FSC on the half arms, CC_mask on the full arm):

- celeris: +0.2682 (+0.2278 to +0.3501), higher in 34, lower in 0 of 34
- phenix: +0.1170 (+0.1099 to +0.1677), higher in 32, lower in 1 of 33
- servalcat: +0.2551 (+0.2364 to +0.3045), higher in 34, lower in 1 of 35
- celeris_r4: +0.2710 (+0.2291 to +0.3436), higher in 34, lower in 0 of 34

Entries outside the limits of the protocol's section 6.3: celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 5, clashscore above the start's 7, Rama-Z > 2 21, Rama-Z < -2 0; phenix: bonds > 0.02 A 5, angles > 2 deg 4, Rama outliers > 0.5 % and above the start's 6, clashscore above the start's 16, Rama-Z > 2 1, Rama-Z < -2 0; servalcat: bonds > 0.02 A 11, angles > 2 deg 2, Rama outliers > 0.5 % and above the start's 35, clashscore above the start's 19, Rama-Z > 2 0, Rama-Z < -2 35; celeris_r4: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 5, clashscore above the start's 7, Rama-Z > 2 0, Rama-Z < -2 2

### Full-map arm, perturbed and scrambled start (p) (40 entries; failures: celeris 1, phenix 7, servalcat 5, celeris_r4 1)


celeris - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| cc_mask_full | 33 | 0.8826 | 0.7830 | +0.0985 (+0.0856 to +0.1141) | 33 / 0 | 0 / 6 |
| q_full | 33 | 0.5345 | 0.5184 | +0.0071 (+0.0017 to +0.0159) | 25 / 8 | 0 / 6 |
| fsc_full | 33 | 0.7605 | 0.6287 | +0.1075 (+0.0909 to +0.1305) | 33 / 0 | 0 / 6 |
| d_fsc_model_05 | 33 | 3.4720 | 3.5870 | -0.1150 (-0.1290 to -0.0920) | 2 / 31 | 0 / 6 |
| d_fsc_model_0143 | 33 | 3.1560 | 3.1700 | -0.0040 (-0.0110 to +0.0010) | 8 / 16 | 0 / 6 |
| emringer | 33 | 1.82 | 1.33 | +0.56 (+0.21 to +0.68) | 24 / 9 | 0 / 6 |
| molprobity | 33 | 1.49 | 2.46 | -0.95 (-1.05 to -0.82) | 1 / 32 | 0 / 6 |
| clash | 33 | 3.81 | 13.88 | -10.23 (-11.75 to -9.41) | 0 / 33 | 0 / 6 |
| rama_out | 33 | 0.07 | 0.28 | -0.18 (-0.23 to -0.09) | 5 / 25 | 0 / 6 |
| rama_fav | 33 | 98.62 | 93.80 | +4.65 (+4.04 to +5.43) | 33 / 0 | 0 / 6 |
| rama_z | 33 | 1.42 | -1.28 | +2.38 (+2.27 to +2.75) | 33 / 0 | 0 / 6 |
| rot_out | 33 | 2.67 | 3.28 | -0.35 (-0.79 to +0.27) | 13 / 20 | 0 / 6 |
| cbeta | 33 | 1.00 | 3.00 | -2.00 (-4.00 to -1.00) | 5 / 24 | 0 / 6 |
| cablam_out | 0 | - | - | - | - | 0 / 6 |
| bond | 33 | 0.0038 | 0.0058 | -0.0021 (-0.0025 to -0.0013) | 2 / 31 | 0 / 6 |
| angle | 33 | 0.82 | 1.18 | -0.38 (-0.41 to -0.28) | 0 / 33 | 0 / 6 |
| ca_rmsd | 33 | 0.53 | 0.68 | -0.16 (-0.19 to -0.08) | 2 / 31 | 0 / 6 |
| chi1_same | 33 | 0.82 | 0.78 | +0.05 (+0.04 to +0.06) | 33 / 0 | 0 / 6 |
| scrambled_recovered_of_all | 33 | 0.31 | 0.47 | -0.16 (-0.17 to -0.13) | 0 / 33 | 0 / 6 |
| seconds | 33 | 112.20 | 488.70 | -399.40 (-489.90 to -356.90) | 0 / 33 | 0 / 6 |

celeris - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| cc_mask_full | 34 | 0.8781 | 0.7431 | +0.1269 (+0.0713 to +0.1555) | 32 / 1 | 1 / 5 |
| q_full | 34 | 0.5202 | 0.5448 | -0.0294 (-0.0386 to -0.0252) | 1 / 33 | 1 / 5 |
| fsc_full | 34 | 0.7498 | 0.7695 | -0.0221 (-0.0355 to -0.0115) | 8 / 24 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.5610 | 3.4760 | +0.0485 (+0.0330 to +0.0655) | 25 / 8 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.2025 | 3.2440 | +0.0040 (+0.0000 to +0.0090) | 15 / 6 | 1 / 5 |
| emringer | 34 | 1.70 | 1.42 | +0.14 (+0.03 to +0.33) | 23 / 11 | 1 / 5 |
| molprobity | 34 | 1.54 | 3.85 | -2.24 (-2.37 to -2.14) | 0 / 34 | 1 / 5 |
| clash | 34 | 4.12 | 40.49 | -36.88 (-39.62 to -32.73) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.06 | 6.35 | -6.30 (-6.78 to -4.94) | 0 / 34 | 1 / 5 |
| rama_fav | 34 | 98.67 | 76.59 | +21.91 (+18.91 to +24.61) | 34 / 0 | 1 / 5 |
| rama_z | 34 | 1.38 | -6.62 | +7.65 (+7.03 to +7.99) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 2.79 | 19.86 | -16.82 (-19.25 to -15.01) | 0 / 34 | 1 / 5 |
| cbeta | 34 | 1.00 | 25.50 | -24.50 (-28.00 to -18.00) | 0 / 34 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0038 | 0.0179 | -0.0137 (-0.0160 to -0.0116) | 0 / 34 | 1 / 5 |
| angle | 34 | 0.82 | 2.10 | -1.22 (-1.26 to -1.13) | 0 / 34 | 1 / 5 |
| ca_rmsd | 34 | 0.53 | 0.61 | -0.07 (-0.11 to -0.03) | 5 / 28 | 1 / 5 |
| chi1_same | 34 | 0.82 | 0.74 | +0.08 (+0.08 to +0.09) | 34 / 0 | 1 / 5 |
| scrambled_recovered_of_all | 34 | 0.31 | 0.02 | +0.28 (+0.26 to +0.31) | 34 / 0 | 1 / 5 |
| seconds | 34 | 110.05 | 101.15 | +7.65 (-4.10 to +16.20) | 20 / 13 | 1 / 5 |

celeris_r4 - phenix (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | phenix | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| cc_mask_full | 33 | 0.8837 | 0.7830 | +0.0998 (+0.0888 to +0.1151) | 33 / 0 | 0 / 6 |
| q_full | 33 | 0.5364 | 0.5184 | +0.0103 (+0.0051 to +0.0178) | 26 / 7 | 0 / 6 |
| fsc_full | 33 | 0.7617 | 0.6287 | +0.1094 (+0.0910 to +0.1333) | 33 / 0 | 0 / 6 |
| d_fsc_model_05 | 33 | 3.4710 | 3.5870 | -0.1160 (-0.1240 to -0.0860) | 2 / 31 | 0 / 6 |
| d_fsc_model_0143 | 33 | 3.1560 | 3.1700 | -0.0060 (-0.0120 to +0.0000) | 8 / 17 | 0 / 6 |
| emringer | 33 | 1.78 | 1.33 | +0.59 (+0.24 to +0.77) | 30 / 3 | 0 / 6 |
| molprobity | 33 | 1.58 | 2.46 | -0.84 (-0.92 to -0.71) | 2 / 31 | 0 / 6 |
| clash | 33 | 3.68 | 13.88 | -10.18 (-11.29 to -9.51) | 0 / 33 | 0 / 6 |
| rama_out | 33 | 0.14 | 0.28 | -0.08 (-0.15 to +0.00) | 8 / 18 | 0 / 6 |
| rama_fav | 33 | 97.51 | 93.80 | +3.49 (+2.99 to +4.38) | 33 / 0 | 0 / 6 |
| rama_z | 33 | -0.38 | -1.28 | +0.81 (+0.44 to +1.29) | 27 / 6 | 0 / 6 |
| rot_out | 33 | 2.69 | 3.28 | -0.37 (-0.84 to +0.00) | 11 / 20 | 0 / 6 |
| cbeta | 33 | 1.00 | 3.00 | -2.00 (-4.00 to -1.00) | 4 / 26 | 0 / 6 |
| cablam_out | 0 | - | - | - | - | 0 / 6 |
| bond | 33 | 0.0037 | 0.0058 | -0.0022 (-0.0025 to -0.0013) | 2 / 31 | 0 / 6 |
| angle | 33 | 0.80 | 1.18 | -0.39 (-0.43 to -0.31) | 0 / 33 | 0 / 6 |
| ca_rmsd | 33 | 0.52 | 0.68 | -0.16 (-0.19 to -0.10) | 1 / 32 | 0 / 6 |
| chi1_same | 33 | 0.82 | 0.78 | +0.05 (+0.04 to +0.06) | 33 / 0 | 0 / 6 |
| scrambled_recovered_of_all | 33 | 0.30 | 0.47 | -0.17 (-0.17 to -0.14) | 0 / 33 | 0 / 6 |
| seconds | 33 | 289.60 | 488.70 | -219.50 (-278.50 to -151.80) | 3 / 30 | 0 / 6 |

celeris_r4 - servalcat (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | servalcat | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| cc_mask_full | 34 | 0.8786 | 0.7431 | +0.1274 (+0.0685 to +0.1565) | 32 / 1 | 1 / 5 |
| q_full | 34 | 0.5236 | 0.5448 | -0.0304 (-0.0362 to -0.0203) | 1 / 33 | 1 / 5 |
| fsc_full | 34 | 0.7489 | 0.7695 | -0.0242 (-0.0363 to -0.0087) | 8 / 24 | 1 / 5 |
| d_fsc_model_05 | 34 | 3.5640 | 3.4760 | +0.0485 (+0.0290 to +0.0670) | 25 / 8 | 1 / 5 |
| d_fsc_model_0143 | 34 | 3.2060 | 3.2440 | +0.0035 (+0.0000 to +0.0100) | 15 / 5 | 1 / 5 |
| emringer | 34 | 1.73 | 1.42 | +0.32 (+0.12 to +0.42) | 27 / 7 | 1 / 5 |
| molprobity | 34 | 1.64 | 3.85 | -2.15 (-2.28 to -2.02) | 0 / 34 | 1 / 5 |
| clash | 34 | 4.08 | 40.49 | -36.87 (-39.23 to -33.03) | 0 / 34 | 1 / 5 |
| rama_out | 34 | 0.14 | 6.35 | -6.12 (-6.62 to -4.79) | 0 / 34 | 1 / 5 |
| rama_fav | 34 | 97.53 | 76.59 | +21.04 (+17.87 to +23.27) | 34 / 0 | 1 / 5 |
| rama_z | 34 | -0.49 | -6.62 | +6.00 (+5.35 to +6.25) | 34 / 0 | 1 / 5 |
| rot_out | 34 | 2.75 | 19.86 | -16.95 (-19.39 to -15.27) | 0 / 34 | 1 / 5 |
| cbeta | 34 | 0.00 | 25.50 | -25.00 (-28.00 to -18.00) | 0 / 33 | 1 / 5 |
| cablam_out | 0 | - | - | - | - | 1 / 5 |
| bond | 34 | 0.0037 | 0.0179 | -0.0138 (-0.0159 to -0.0115) | 0 / 34 | 1 / 5 |
| angle | 34 | 0.81 | 2.10 | -1.21 (-1.27 to -1.15) | 0 / 34 | 1 / 5 |
| ca_rmsd | 34 | 0.52 | 0.61 | -0.08 (-0.12 to -0.04) | 6 / 28 | 1 / 5 |
| chi1_same | 34 | 0.82 | 0.74 | +0.08 (+0.07 to +0.09) | 34 / 0 | 1 / 5 |
| scrambled_recovered_of_all | 34 | 0.30 | 0.02 | +0.27 (+0.25 to +0.30) | 34 / 0 | 1 / 5 |
| seconds | 34 | 286.70 | 101.15 | +170.75 (+131.40 to +215.80) | 34 / 0 | 1 / 5 |

celeris_r4 - celeris (median of paired differences, 95 % bootstrap interval; higher / lower = entries):

| metric | n | celeris_r4 | celeris | difference (95 % interval) | higher / lower | failed alone first / second |
|---|---|---|---|---|---|---|
| cc_mask_full | 39 | 0.8791 | 0.8788 | +0.0009 (+0.0004 to +0.0012) | 0 / 0 | 0 / 0 |
| q_full | 39 | 0.5364 | 0.5345 | +0.0027 (+0.0019 to +0.0033) | 32 / 7 | 0 / 0 |
| fsc_full | 39 | 0.7606 | 0.7605 | +0.0010 (-0.0004 to +0.0019) | 1 / 1 | 0 / 0 |
| d_fsc_model_05 | 39 | 3.4400 | 3.4380 | +0.0000 (-0.0010 to +0.0000) | 3 / 8 | 0 / 0 |
| d_fsc_model_0143 | 39 | 3.1640 | 3.1640 | +0.0000 (+0.0000 to +0.0000) | 2 / 2 | 0 / 0 |
| emringer | 39 | 1.80 | 1.82 | +0.14 (+0.02 to +0.22) | 28 / 11 | 0 / 0 |
| molprobity | 39 | 1.56 | 1.49 | +0.08 (+0.04 to +0.12) | 32 / 6 | 0 / 0 |
| clash | 39 | 3.72 | 3.81 | +0.06 (-0.07 to +0.25) | 22 / 15 | 0 / 0 |
| rama_out | 39 | 0.13 | 0.05 | +0.08 (+0.04 to +0.14) | 26 / 1 | 0 / 0 |
| rama_fav | 39 | 97.59 | 98.73 | -1.11 (-1.24 to -0.97) | 0 / 39 | 0 / 0 |
| rama_z | 39 | -0.46 | 1.42 | -1.64 (-1.77 to -1.53) | 0 / 39 | 0 / 0 |
| rot_out | 39 | 2.69 | 2.61 | -0.01 (-0.15 to +0.07) | 15 / 20 | 0 / 0 |
| cbeta | 39 | 0.00 | 1.00 | +0.00 (-1.00 to +0.00) | 6 / 16 | 0 / 0 |
| cablam_out | 0 | - | - | - | - | 0 / 0 |
| bond | 39 | 0.0038 | 0.0038 | +0.0000 (+0.0000 to +0.0000) | 7 / 10 | 0 / 0 |
| angle | 39 | 0.80 | 0.82 | -0.01 (-0.02 to -0.01) | 5 / 26 | 0 / 0 |
| ca_rmsd | 39 | 0.52 | 0.53 | -0.01 (-0.01 to -0.00) | 6 / 30 | 0 / 0 |
| chi1_same | 39 | 0.82 | 0.82 | +0.00 (-0.00 to +0.00) | 16 / 19 | 0 / 0 |
| scrambled_recovered_of_all | 39 | 0.30 | 0.31 | -0.01 (-0.01 to -0.00) | 9 / 26 | 0 / 0 |
| seconds | 39 | 283.80 | 108.60 | +176.70 (+141.80 to +197.20) | 39 / 0 | 0 / 0 |

Against the start each program was given (free FSC on the half arms, CC_mask on the full arm):

- celeris: +0.2692 (+0.2505 to +0.2830), higher in 39, lower in 0 of 39
- phenix: +0.1562 (+0.1406 to +0.1778), higher in 33, lower in 0 of 33
- servalcat: +0.1329 (+0.1226 to +0.1829), higher in 33, lower in 1 of 35
- celeris_r4: +0.2702 (+0.2521 to +0.2838), higher in 39, lower in 0 of 39

Entries outside the limits of the protocol's section 6.3: celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 2, Rama-Z < -2 0; phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 7; servalcat: bonds > 0.02 A 13, angles > 2 deg 24, Rama outliers > 0.5 % and above the start's 9, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 35; celeris_r4: bonds > 0.02 A 0, angles > 2 deg 0, Rama outliers > 0.5 % and above the start's 0, clashscore above the start's 0, Rama-Z > 2 0, Rama-Z < -2 0

### Per entry: free FSC (mean of the two directions), half-map arms

| case | res A | atoms | content | start p | Celeris p | Phenix p | Servalcat p | start n | Celeris n | Phenix n | Servalcat n | start af | Celeris af | Phenix af | Servalcat af |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | 3.2 | 8677 | ligands | 0.4861 | 0.6808 | 0.6408 | FAILED | 0.5268 | 0.7131 | 0.6586 | FAILED | 0.4468 | 0.6738 | 0.5638 | 0.6832 |
| B02 | 3.17 | 5127 | nucleic acid, ligands | 0.3584 | 0.4742 | FAILED | 0.4833 | 0.3880 | 0.4847 | FAILED | 0.5294 | 0.2151 | 0.4070 | 0.3035 | 0.4158 |
| B03 | 2.83 | 3357 | ligands | 0.3859 | 0.6771 | 0.6566 | 0.6947 | 0.4144 | 0.7002 | 0.6898 | 0.7174 | 0.5678 | 0.7042 | 0.6905 | 0.7119 |
| B04 | 3.4 | 8977 | ligands | 0.4745 | 0.6652 | 0.5920 | 0.6651 | 0.5147 | 0.6848 | 0.6163 | 0.6851 | 0.2672 | 0.6714 | 0.4819 | 0.6480 |
| B05 | 3.6 | 11564 | protein only | 0.3661 | 0.5652 | 0.4536 | 0.5640 | 0.4058 | 0.5783 | 0.4673 | 0.5865 | 0.3353 | 0.5786 | FAILED | 0.5836 |
| B06 | 3.7 | 13265 | glycans, ligands | 0.4637 | 0.6586 | 0.5691 | 0.6752 | 0.5024 | 0.6677 | 0.5889 | 0.6879 | 0.0673 | 0.6603 | 0.2350 | 0.4871 |
| B07 | 3.67 | 25045 | ligands | 0.4405 | 0.6119 | 0.5154 | 0.6124 | 0.4723 | 0.6174 | 0.5329 | 0.6235 | 0.1845 | 0.6004 | 0.3787 | 0.5793 |
| B08 | 2.86 | 6389 | ligands | 0.3978 | 0.6712 | 0.6488 | 0.6831 | 0.4221 | 0.7022 | 0.6640 | 0.7096 | 0.4400 | 0.6845 | 0.6575 | 0.6951 |
| B09 | 3.47 | 15464 | ligands | 0.4301 | 0.6777 | FAILED | 0.6784 | 0.4714 | 0.6961 | FAILED | 0.7127 | 0.1758 | 0.6021 | 0.3724 | 0.6157 |
| B10 | 4.13 | 24212 | ligands | 0.3509 | 0.4676 | 0.3711 | 0.4951 | 0.3896 | 0.4715 | 0.3970 | 0.5140 | 0.1683 | 0.4433 | 0.2522 | 0.4228 |
| B11 | 3.3 | 10398 | protein only | 0.3935 | 0.6085 | 0.5270 | 0.6336 | 0.4273 | 0.6285 | 0.5487 | 0.6606 | 0.4249 | 0.6297 | 0.5503 | 0.6546 |
| B12 | 3.25 | 9170 | ligands | 0.4601 | 0.6729 | FAILED | FAILED | 0.4970 | 0.6915 | FAILED | FAILED | 0.4474 | 0.6811 | 0.6059 | 0.6848 |
| B13 | 3.36 | 18706 | nucleic acid, ligands | 0.4245 | 0.5991 | 0.5314 | 0.5999 | 0.4572 | 0.6133 | 0.5534 | 0.6230 | 0.4543 | 0.5906 | 0.5444 | 0.5933 |
| B14 | 4.3 | 11089 | ligands | 0.3615 | 0.4448 | 0.3183 | 0.5171 | 0.3949 | 0.4710 | 0.3548 | 0.5315 | 0.1704 | 0.2901 | 0.1421 | 0.3034 |
| B15 | 3.45 | 5489 | ligands | 0.4734 | 0.6601 | 0.6169 | 0.6787 | 0.5070 | 0.6790 | 0.6365 | 0.6981 | 0.2640 | 0.6579 | 0.4801 | 0.6448 |
| B16 | 3.81 | 14019 | ligands | 0.4691 | 0.6683 | 0.5749 | 0.6744 | 0.5112 | 0.6860 | 0.5975 | 0.7038 | 0.1593 | 0.5519 | 0.2626 | 0.4638 |
| B17 | 4.35 | 12370 | ligands | 0.2858 | 0.2998 | 0.2559 | 0.3411 | 0.3194 | 0.3135 | 0.2757 | 0.3568 | 0.1569 | 0.2840 | 0.1966 | 0.3051 |
| B18 | 3.49 | 9235 | nucleic acid, ligands | 0.3974 | 0.5660 | 0.4432 | 0.6016 | 0.4235 | 0.5735 | 0.4648 | 0.6214 | 0.3717 | 0.6012 | 0.4832 | 0.6321 |
| B19 | 3.3 | 24950 | glycans, ligands | 0.3906 | 0.5964 | 0.5254 | 0.5949 | 0.4169 | 0.6067 | 0.5383 | 0.6151 | 0.0039 | 0.4241 | 0.0498 | -0.0532 |
| B20 | 3.23 | 17213 | protein only | 0.4366 | 0.6152 | 0.5697 | 0.6704 | 0.4677 | 0.6272 | 0.6067 | 0.6858 | no arm | no arm | no arm | no arm |
| B21 | 3.1 | 27809 | nucleic acid, ligands | 0.4788 | 0.6952 | 0.6226 | 0.6529 | 0.5136 | 0.7093 | 0.6406 | 0.7098 | 0.3572 | 0.7003 | 0.6116 | 0.6869 |
| B22 | 3.08 | 8789 | ligands | 0.3977 | 0.6242 | 0.5363 | FAILED | 0.4343 | 0.6730 | 0.5768 | FAILED | 0.3977 | 0.6238 | 0.4905 | 0.6372 |
| B23 | 2.9 | 22402 | ligands | 0.4434 | 0.6788 | 0.6250 | FAILED | 0.4701 | 0.6965 | 0.6577 | FAILED | 0.3710 | 0.6865 | 0.5384 | 0.6895 |
| B24 | 2.91 | 12001 | glycans, ligands | 0.4105 | 0.6377 | 0.5894 | 0.6673 | 0.4406 | 0.6668 | 0.6245 | 0.7049 | no arm | no arm | no arm | no arm |
| B25 | 2.6 | 19893 | nucleic acid, ligands | 0.3949 | 0.6664 | FAILED | 0.7050 | 0.4160 | 0.6843 | FAILED | 0.7234 | 0.3237 | 0.6089 | 0.4362 | 0.6221 |
| B26 | 2.7 | 19124 | ligands | 0.3953 | 0.6393 | 0.4737 | 0.6386 | 0.4162 | 0.6541 | 0.4859 | 0.6545 | 0.3718 | 0.6438 | 0.4527 | 0.6361 |
| B27 | 3.1 | 8586 | protein only | 0.4259 | 0.6226 | 0.5521 | 0.6408 | 0.4594 | 0.6428 | FAILED | 0.6632 | 0.4210 | 0.6164 | 0.5309 | 0.6261 |
| B28 | 2.71 | 8594 | protein only | 0.4101 | 0.7047 | 0.6480 | 0.7461 | 0.4279 | 0.7156 | 0.6714 | 0.7612 | 0.4190 | 0.6835 | 0.6034 | 0.7125 |
| B29 | 3.53 | 15563 | nucleic acid, ligands | 0.4859 | 0.5204 | FAILED | 0.5677 | 0.5168 | 0.5331 | FAILED | 0.5806 | 0.2956 | 0.5159 | 0.4078 | 0.5339 |
| B30 | 4.0 | 10976 | protein only | 0.3881 | 0.4551 | 0.2666 | 0.5474 | 0.4436 | 0.4728 | 0.3051 | 0.5764 | 0.2170 | 0.3972 | FAILED | 0.4154 |
| B31 | 3.2 | 13961 | ligands | 0.4790 | 0.7285 | 0.6171 | 0.7533 | 0.5219 | 0.7512 | 0.6344 | 0.7778 | 0.1862 | 0.6444 | 0.2373 | 0.5078 |
| B32 | 3.97 | 21652 | protein only | 0.4286 | 0.5392 | 0.4677 | 0.5682 | 0.4708 | 0.5454 | 0.4975 | 0.5860 | no arm | no arm | no arm | no arm |
| B33 | 3.49 | 9857 | protein only | 0.4010 | FAILED | 0.4511 | 0.5396 | 0.4468 | FAILED | 0.4674 | 0.5635 | 0.1300 | FAILED | 0.3196 | 0.4681 |
| B34 | 3.2 | 7372 | glycans, ligands | 0.4197 | 0.6841 | 0.6135 | 0.6972 | 0.4487 | 0.6994 | 0.6457 | 0.7234 | 0.3460 | 0.6962 | 0.5387 | 0.6488 |
| B35 | 2.8 | 5661 | nucleic acid, ligands | 0.4368 | 0.6885 | 0.6633 | 0.6855 | 0.4694 | 0.7055 | 0.6804 | 0.7106 | no arm | no arm | no arm | no arm |
| B36 | 3.6 | 9578 | ligands | 0.4374 | 0.6605 | 0.5569 | 0.6519 | 0.4869 | 0.6746 | 0.5792 | 0.6745 | 0.2874 | 0.6714 | 0.4963 | 0.6472 |
| B37 | 3.3 | 23304 | ligands | 0.4666 | 0.6549 | 0.5898 | 0.7031 | 0.5001 | 0.6746 | 0.6226 | 0.7238 | 0.5101 | 0.6568 | 0.6240 | 0.6936 |
| B38 | 3.1 | 9153 | ligands | 0.4117 | 0.6767 | 0.6297 | 0.6750 | 0.4398 | 0.6917 | 0.6569 | 0.6993 | no arm | no arm | no arm | no arm |
| B39 | 3.26 | 17745 | ligands | 0.4627 | 0.7001 | 0.6439 | FAILED | 0.5069 | 0.7141 | 0.6601 | FAILED | 0.2848 | 0.6922 | 0.5293 | 0.6855 |
| B40 | 3.85 | 9672 | ligands | 0.5061 | 0.5959 | 0.5220 | 0.6643 | 0.5497 | 0.6046 | 0.5402 | 0.6813 | -0.0039 | 0.4695 | 0.0299 | 0.0115 |

### Per entry: Rama-Z (whole, phenix.molprobity; half-map arms: mean of the two runs)

| case | deposited | start p | C p | C r4 p | P p | S p | start n | C n | C r4 n | P n | S n | start af | C af | C r4 af | P af | S af | C full | C r4 full | P full | S full |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | -3.17 | -6.56 | 1.97 | 0.17 | -2.17 | FAILED | -6.56 | 1.94 | 0.20 | -1.58 | FAILED | 0.52 | 2.59 | 0.91 | 1.05 | -5.44 | 1.61 | -0.33 | -1.79 | FAILED |
| B02 | -0.37 | -6.77 | 1.02 | -0.65 | FAILED | -6.83 | -6.77 | 1.99 | 0.33 | FAILED | -6.86 | -1.87 | 1.95 | 0.31 | 0.19 | -5.91 | 1.33 | -0.55 | FAILED | -7.02 |
| B03 | 1.38 | -6.66 | 1.50 | 0.23 | 0.52 | -4.75 | -6.66 | 2.17 | 0.57 | 1.05 | -4.61 | -0.33 | 1.78 | 0.12 | 1.47 | -4.40 | 1.51 | 0.16 | 0.59 | -4.16 |
| B04 | -0.10 | -7.14 | 1.21 | -0.66 | -1.25 | -7.14 | -7.14 | 1.50 | -0.65 | -0.08 | -7.08 | 0.03 | 2.16 | 0.16 | 1.79 | -6.70 | -0.12 | -1.80 | -1.39 | -6.92 |
| B05 | -1.03 | -6.50 | 0.62 | -0.93 | -2.23 | -6.79 | -6.50 | 0.81 | -0.91 | -1.55 | -7.02 | -1.64 | 2.16 | 0.36 | FAILED | -6.79 | 0.01 | -1.56 | -2.00 | -6.91 |
| B06 | 0.22 | -6.84 | 1.10 | -0.88 | -1.46 | -7.33 | -6.84 | 1.31 | -0.87 | -0.56 | -7.33 | -1.13 | 2.25 | 0.09 | 1.04 | -6.81 | 0.38 | -1.74 | -1.27 | -7.36 |
| B07 | 0.70 | -6.79 | 1.20 | -0.73 | -1.48 | -6.75 | -6.79 | 1.61 | -0.29 | -0.64 | -6.64 | -0.31 | 2.25 | -0.24 | 0.52 | -6.22 | 1.50 | -0.51 | -1.03 | -6.68 |
| B08 | 0.54 | -5.23 | 2.13 | 0.42 | -0.58 | -4.84 | -5.23 | 2.39 | 0.46 | 0.24 | -4.90 | 0.82 | 1.98 | 0.15 | 0.42 | -4.70 | 1.97 | 0.30 | -0.01 | -4.44 |
| B09 | 2.37 | -7.02 | 3.00 | 1.18 | FAILED | -7.31 | -7.02 | 3.25 | 1.14 | FAILED | -7.15 | 1.15 | 1.98 | 0.07 | 0.93 | -6.83 | 1.72 | -0.83 | FAILED | -7.19 |
| B10 | 1.67 | -6.93 | 1.49 | -0.30 | -0.26 | -7.34 | -6.93 | 2.27 | 1.04 | 0.09 | -7.47 | 0.94 | 1.78 | 1.27 | -0.82 | -7.07 | 1.41 | -0.20 | -0.02 | -7.58 |
| B11 | 0.88 | -6.22 | 1.50 | -0.21 | -0.95 | -6.85 | -6.22 | 1.93 | -0.10 | -0.57 | -6.83 | -0.15 | 2.35 | 0.43 | 0.80 | -6.69 | 0.90 | -1.17 | -0.78 | -7.09 |
| B12 | 1.40 | -6.47 | 2.39 | 0.78 | FAILED | FAILED | -6.47 | 2.67 | 1.00 | FAILED | FAILED | 0.75 | 3.11 | 1.37 | 0.97 | -5.55 | 1.53 | -0.67 | FAILED | FAILED |
| B13 | -0.41 | -6.04 | 1.54 | -0.34 | -2.17 | -6.19 | -6.04 | 1.56 | -0.20 | -1.29 | -6.12 | -0.36 | 2.31 | 0.17 | 0.60 | -5.74 | 1.54 | 0.01 | -1.76 | -6.27 |
| B14 | 1.78 | -6.45 | 1.58 | 0.08 | -1.19 | -6.73 | -6.45 | 2.19 | 0.74 | -0.24 | -6.48 | 0.24 | 1.59 | 0.03 | 0.27 | -5.94 | 1.56 | 0.11 | -1.01 | -6.96 |
| B15 | -0.02 | -6.23 | 1.99 | 0.35 | -0.57 | -6.61 | -6.23 | 2.23 | 0.67 | -0.14 | -6.20 | -0.26 | 2.24 | 0.58 | 0.72 | -7.16 | 1.78 | 0.01 | -0.55 | -6.56 |
| B16 | 0.21 | -6.93 | 1.21 | -0.40 | -1.06 | -7.12 | -6.93 | 1.59 | -0.38 | -0.46 | -7.29 | 0.96 | 0.72 | -0.93 | -1.10 | -6.75 | 1.26 | -0.46 | -1.30 | -7.17 |
| B17 | -4.31 | -6.54 | 0.03 | -1.27 | -3.60 | -7.26 | -6.54 | 0.58 | -0.64 | -3.18 | -7.30 | 0.08 | 2.58 | 1.23 | 0.35 | -6.22 | 0.19 | -1.05 | -3.53 | -7.24 |
| B18 | 0.35 | -6.91 | 1.25 | -0.30 | -2.21 | -7.15 | -6.91 | 1.83 | 0.20 | -1.27 | -7.10 | -0.06 | 2.21 | 0.77 | 0.65 | -6.53 | 1.41 | 0.07 | -1.79 | -7.04 |
| B19 | -3.00 | -6.12 | 0.26 | -1.37 | -2.92 | -6.22 | -6.12 | 0.48 | -0.95 | -2.75 | -6.14 | -0.38 | -0.74 | -2.54 | -1.70 | -4.87 | -0.27 | -1.38 | -2.98 | -6.28 |
| B20 | -0.54 | -5.66 | 1.41 | -0.06 | -1.50 | -5.76 | -5.66 | 1.76 | 0.20 | -1.35 | -5.64 | no arm | no arm | no arm | no arm | no arm | 1.14 | -0.51 | -1.05 | -5.38 |
| B21 | 0.75 | -5.81 | 1.58 | -0.11 | -1.46 | -5.92 | -5.81 | 1.92 | 0.30 | -0.42 | -6.00 | 0.24 | 2.34 | 0.48 | 0.39 | -5.58 | 1.77 | 0.13 | -1.36 | -6.10 |
| B22 | -5.16 | -6.91 | 2.26 | 0.43 | -2.71 | FAILED | -6.91 | 2.25 | 0.61 | -2.33 | FAILED | 0.73 | 2.79 | 0.79 | 0.77 | -5.47 | 1.89 | 0.31 | -3.11 | FAILED |
| B23 | -0.08 | -5.84 | 2.39 | 0.70 | -0.55 | FAILED | -5.84 | 2.63 | 1.27 | 0.23 | FAILED | 0.13 | 2.63 | 1.00 | 0.36 | -5.06 | 1.76 | -0.02 | -0.57 | FAILED |
| B24 | 0.45 | -5.57 | 1.65 | 0.33 | -1.65 | -4.78 | -5.57 | 1.52 | 0.09 | -1.02 | -4.58 | no arm | no arm | no arm | no arm | no arm | 1.62 | 0.26 | -1.69 | -4.36 |
| B25 | -2.06 | -5.77 | 1.25 | -0.26 | FAILED | -4.38 | -5.77 | 1.93 | 0.52 | FAILED | -4.26 | -0.23 | 1.54 | 0.46 | -0.62 | -4.27 | 1.04 | -0.47 | FAILED | -4.20 |
| B26 | 1.31 | -5.71 | 2.11 | 0.52 | -0.50 | -5.29 | -5.71 | 2.12 | 0.35 | 0.30 | -5.25 | 0.41 | 2.44 | 0.56 | 1.40 | -4.81 | 2.30 | 0.51 | -0.45 | -5.06 |
| B27 | -2.23 | -6.38 | 1.79 | 0.04 | -1.46 | -5.87 | -6.38 | 1.87 | 0.06 | FAILED | -5.94 | 0.33 | 2.40 | 0.32 | 0.52 | -5.83 | 1.48 | -0.65 | -1.51 | -5.66 |
| B28 | -0.63 | -5.93 | 2.12 | -0.06 | -0.54 | -4.75 | -5.93 | 2.38 | 0.46 | -0.11 | -4.49 | 0.42 | 2.54 | 0.61 | 0.74 | -4.64 | 1.77 | -0.51 | -0.53 | -4.38 |
| B29 | -2.06 | -6.11 | 2.26 | 0.70 | FAILED | -6.46 | -6.11 | 2.77 | 1.19 | FAILED | -6.25 | -1.23 | 2.73 | 0.97 | 0.91 | -6.17 | 2.36 | 0.76 | FAILED | -6.76 |
| B30 | -1.81 | -7.13 | -0.03 | -1.21 | -2.68 | -7.51 | -7.13 | 0.38 | -0.81 | -2.16 | -7.59 | 0.68 | 1.89 | 0.81 | FAILED | -6.42 | 0.18 | -0.90 | -2.61 | -7.40 |
| B31 | 1.44 | -6.23 | 1.60 | -0.12 | -0.43 | -6.21 | -6.23 | 2.20 | 0.20 | 0.33 | -5.90 | 0.69 | -0.05 | -2.21 | -1.64 | -6.45 | 1.32 | -0.19 | -0.33 | -6.15 |
| B32 | -2.47 | -7.24 | -0.28 | -1.67 | -3.19 | -7.59 | -7.24 | 0.29 | -1.00 | -2.54 | -7.65 | no arm | no arm | no arm | no arm | no arm | -0.76 | -1.74 | -3.03 | -7.77 |
| B33 | -2.72 | -6.83 | FAILED | FAILED | -0.86 | -7.17 | -6.83 | FAILED | FAILED | -0.22 | -7.07 | -0.01 | FAILED | FAILED | 2.03 | -6.29 | FAILED | FAILED | FAILED | -7.26 |
| B34 | 0.93 | -6.40 | 1.98 | 0.29 | -0.79 | -6.33 | -6.40 | 2.91 | 1.26 | 0.25 | -6.04 | 0.64 | 2.77 | 1.13 | 1.23 | -6.27 | 1.68 | 0.11 | -0.70 | -6.35 |
| B35 | -0.43 | -5.16 | 1.52 | 0.00 | -0.79 | -4.48 | -5.16 | 1.17 | -0.58 | -0.32 | -4.50 | no arm | no arm | no arm | no arm | no arm | 1.34 | -0.19 | FAILED | -4.45 |
| B36 | -1.51 | -6.78 | 2.15 | 0.78 | -1.02 | -7.06 | -6.78 | 2.46 | 1.31 | -0.24 | -6.82 | 0.84 | 2.97 | 1.06 | 1.48 | -6.60 | 1.10 | -0.69 | -1.28 | -6.94 |
| B37 | -2.63 | -6.53 | 1.11 | -0.36 | -2.42 | -5.92 | -6.53 | 1.21 | -0.20 | -1.97 | -5.85 | -0.68 | 1.83 | 0.12 | 0.51 | -5.38 | 0.96 | -0.73 | -2.51 | -5.97 |
| B38 | -0.67 | -6.64 | 2.27 | 0.47 | 0.61 | -6.31 | -6.64 | 2.72 | 1.04 | 1.49 | -6.02 | no arm | no arm | no arm | no arm | no arm | 1.64 | -0.38 | 0.43 | -6.21 |
| B39 | 0.61 | -6.75 | 1.33 | -0.29 | -0.75 | FAILED | -6.75 | 1.84 | 0.41 | 0.10 | FAILED | 1.11 | 2.58 | 0.97 | 1.13 | -6.19 | 1.42 | -0.06 | -0.34 | FAILED |
| B40 | -6.53 | -7.42 | 0.40 | -0.98 | -3.95 | -7.31 | -7.42 | 1.00 | -0.56 | -2.96 | -7.06 | 0.28 | 1.68 | -0.06 | 0.22 | -7.70 | 0.32 | -1.17 | -3.65 | -7.40 |

### Per entry: validation sliders against the primary map (full-map arm; deposited model: published report / local tools)

| case | clashscore dep (wwPDB / local) | C | P | S | Rama outliers % dep (wwPDB / local) | C | P | S | rotamer outliers % dep (wwPDB / local) | C | P | S | Q dep (wwPDB / local) | C | P | S | EMRinger dep | C | P | S | d FSC 0.5 dep | C | P | S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | 8.80 / 8.67 | 3.81 | 13.22 | FAILED | 0.00 / 0.00 | 0.09 | 0.09 | FAILED | 0.65 / 0.65 | 2.67 | 3.46 | FAILED | 0.528 / 0.633 | 0.583 | 0.566 | FAILED | 3.01 | 2.15 | 1.59 | FAILED | 3.29 | 3.31 | 3.36 | FAILED |
| B02 | 10.61 / 10.41 | 4.80 | FAILED | 37.53 | 0.00 / 0.00 | 0.00 | FAILED | 6.37 | 0.20 / 0.20 | 3.48 | FAILED | 16.77 | 0.418 / 0.503 | 0.477 | FAILED | 0.511 | 1.61 | 1.49 | FAILED | 1.70 | 3.45 | 3.41 | FAILED | 3.39 |
| B03 | 4.66 / 4.53 | 2.57 | 11.49 | 40.04 | 0.00 / 0.00 | 0.24 | 0.00 | 2.17 | 2.07 / 2.07 | 1.78 | 5.92 | 13.91 | 0.592 / 0.705 | 0.669 | 0.686 | 0.699 | 3.52 | 3.74 | 2.96 | 3.84 | 2.96 | 2.94 | 2.93 | 2.90 |
| B04 | 11.66 / 11.72 | 2.35 | 17.87 | 43.30 | 0.00 / 0.00 | 0.09 | 0.28 | 6.33 | 0.44 / 0.41 | 3.81 | 3.91 | 22.66 | 0.496 / 0.588 | 0.556 | 0.518 | 0.567 | 1.84 | 1.61 | 1.33 | 1.33 | 51.64 | 51.69 | 51.79 | 51.73 |
| B05 | 14.12 / 14.03 | 4.63 | 17.87 | 43.19 | 0.00 / 0.00 | 0.21 | 0.41 | 6.66 | 0.40 / 0.40 | 4.81 | 3.75 | 17.65 | 0.389 / 0.476 | 0.458 | 0.439 | 0.424 | 0.95 | 1.15 | 0.74 | 0.30 | 3.98 | 3.88 | 4.18 | 3.96 |
| B06 | 6.86 / 6.86 | 3.04 | 13.44 | 39.50 | 0.06 / 0.06 | 0.00 | 0.66 | 7.81 | 0.00 / 0.00 | 2.23 | 2.88 | 25.40 | 0.407 / 0.493 | 0.499 | 0.458 | 0.527 | 1.59 | 1.65 | 0.98 | 1.22 | 3.93 | 3.81 | 3.99 | 3.78 |
| B07 | 5.30 / 5.24 | 4.71 | 11.62 | 25.02 | 0.03 / 0.03 | 0.13 | 0.29 | 6.91 | 1.52 / 1.52 | 2.86 | 2.56 | 23.78 | 0.440 / 0.536 | 0.512 | 0.489 | 0.542 | 1.05 | 1.40 | 0.73 | 1.03 | 3.98 | 3.93 | 4.05 | 3.88 |
| B08 | 4.76 / 4.68 | 1.89 | 8.65 | 26.32 | 0.00 / 0.00 | 0.00 | 0.51 | 3.09 | 0.00 / 0.00 | 1.75 | 4.43 | 13.29 | 0.542 / 0.644 | 0.615 | 0.620 | 0.636 | 3.31 | 3.14 | 2.47 | 3.15 | 3.00 | 2.96 | 2.95 | 2.90 |
| B09 | 9.87 / 9.77 | 3.66 | FAILED | 35.79 | 0.00 / 0.00 | 0.00 | FAILED | 5.75 | 0.25 / 0.25 | 2.37 | FAILED | 16.29 | 0.442 / 0.529 | 0.528 | FAILED | 0.548 | 1.35 | 1.93 | FAILED | 1.13 | 75.55 | 75.70 | FAILED | 75.37 |
| B10 | 8.53 / 8.44 | 7.11 | 11.00 | 58.17 | 0.00 / 0.00 | 0.17 | 0.39 | 13.03 | 0.98 / 0.96 | 5.60 | 0.06 | 26.14 | 0.318 / 0.391 | 0.377 | 0.380 | 0.442 | 0.26 | 0.24 | 1.39 | 0.59 | 6.08 | 4.44 | 6.08 | 4.40 |
| B11 | 11.13 / 11.13 | 3.13 | 15.97 | 47.34 | 0.08 / 0.08 | 0.00 | 0.16 | 7.54 | 0.26 / 0.26 | 3.11 | 3.46 | 15.74 | 0.437 / 0.524 | 0.489 | 0.485 | 0.529 | 2.06 | 1.27 | 1.52 | 1.54 | 3.48 | 3.39 | 3.52 | 3.32 |
| B12 | 5.05 / 5.60 | 2.10 | FAILED | FAILED | 0.00 / 0.00 | 0.00 | FAILED | FAILED | 0.10 / 0.10 | 2.19 | FAILED | FAILED | 0.512 / 0.615 | 0.594 | FAILED | FAILED | 2.74 | 1.97 | FAILED | FAILED | 3.42 | 3.38 | FAILED | FAILED |
| B13 | 10.35 / 10.32 | 5.26 | 17.30 | 44.63 | 0.00 / 0.00 | 0.05 | 0.42 | 6.50 | 0.06 / 0.06 | 1.72 | 3.87 | 22.20 | 0.400 / 0.491 | 0.475 | 0.474 | 0.516 | 1.95 | 1.51 | 1.63 | 1.36 | 3.79 | 3.75 | 3.92 | 3.48 |
| B14 | 10.62 / 10.66 | 6.68 | 19.19 | 44.14 | 0.00 / 0.00 | 0.07 | 0.30 | 10.82 | 3.53 / 3.53 | 3.93 | 0.00 | 20.19 | 0.261 / 0.327 | 0.327 | 0.326 | 0.381 | 0.82 | 0.27 | 0.43 | 0.55 | 5.65 | 4.43 | 4.85 | 4.38 |
| B15 | 4.75 / 4.75 | 1.86 | 13.88 | 47.13 | 0.00 / 0.00 | 0.00 | 0.27 | 6.62 | 0.00 / 0.00 | 2.60 | 2.33 | 24.42 | 0.496 / 0.598 | 0.569 | 0.570 | 0.600 | 3.10 | 1.82 | 2.17 | 2.74 | 3.57 | 3.60 | 3.65 | 3.52 |
| B16 | 14.34 / 14.23 | 4.11 | 21.80 | 40.49 | 0.21 / 0.21 | 0.11 | 0.70 | 8.83 | 0.35 / 0.35 | 3.56 | 4.05 | 19.50 | 0.412 / 0.503 | 0.475 | 0.471 | 0.514 | 1.15 | 1.59 | 0.85 | 1.37 | 48.76 | 48.76 | 48.80 | 48.91 |
| B17 | 15.15 / 14.91 | 11.78 | 20.06 | 76.67 | 0.00 / 0.00 | 0.07 | 0.07 | 12.68 | 1.66 / 1.66 | 5.39 | 0.00 | 26.55 | 0.164 / 0.204 | 0.166 | 0.159 | 0.222 | 0.26 | 0.14 | 0.22 | 0.03 | 7.03 | 4.29 | 7.29 | 6.10 |
| B18 | 14.51 / 14.51 | 9.08 | 22.76 | 71.32 | 0.29 / 0.29 | 0.00 | 0.29 | 10.66 | 0.16 / 0.16 | 3.40 | 2.75 | 22.65 | 0.302 / 0.377 | 0.375 | 0.362 | 0.410 | 1.26 | 0.59 | 0.65 | -0.05 | 3.96 | 3.98 | 4.33 | 3.65 |
| B19 | 4.99 / 4.95 | 4.66 | 14.52 | 33.21 | 0.10 / 0.10 | 0.13 | 0.19 | 5.66 | 0.00 / 0.00 | 2.21 | 3.20 | 17.22 | 0.417 / 0.506 | 0.495 | 0.481 | 0.536 | 1.67 | 1.37 | 1.04 | 1.06 | 3.62 | 3.53 | 3.62 | 3.36 |
| B20 | 4.92 / 4.89 | 1.67 | 6.30 | 38.88 | 0.00 / 0.00 | 0.00 | 0.09 | 5.15 | 0.27 / 0.27 | 1.53 | 3.28 | 27.09 | 0.545 / 0.648 | 0.617 | 0.613 | 0.640 | 2.89 | 3.30 | 2.34 | 2.78 | 3.35 | 3.34 | 3.42 | 3.29 |
| B21 | 9.08 / 8.90 | 4.76 | 17.47 | 41.32 | 0.00 / 0.00 | 0.00 | 0.30 | 4.94 | 5.49 / 5.49 | 3.44 | 3.83 | 22.69 | 0.471 / 0.570 | 0.534 | 0.534 | 0.576 | 1.92 | 1.75 | 1.18 | 1.67 | 3.20 | 3.07 | 3.27 | 3.09 |
| B22 | 5.27 / 4.93 | 2.74 | 17.84 | FAILED | 0.00 / 0.00 | 0.00 | 0.09 | FAILED | 0.32 / 0.32 | 2.10 | 5.19 | FAILED | 0.506 / 0.604 | 0.520 | 0.540 | FAILED | 3.19 | 1.86 | 1.48 | FAILED | 3.28 | 3.31 | 3.42 | FAILED |
| B23 | 2.82 / 2.78 | 1.97 | 12.15 | FAILED | 0.03 / 0.03 | 0.00 | 0.37 | FAILED | 0.74 / 0.74 | 2.20 | 3.43 | FAILED | 0.575 / 0.682 | 0.660 | 0.644 | FAILED | 4.16 | 3.33 | 2.68 | FAILED | 3.02 | 3.01 | 3.08 | FAILED |
| B24 | 5.78 / 5.57 | 4.16 | 12.33 | 21.15 | 0.00 / 0.00 | 0.14 | 0.14 | 1.73 | 0.70 / 0.78 | 2.73 | 2.65 | 15.19 | 0.489 / 0.601 | 0.578 | 0.559 | 0.594 | 3.46 | 2.49 | 2.47 | 2.83 | 3.16 | 3.22 | 3.27 | 3.00 |
| B25 | 13.04 / 12.89 | 4.01 | FAILED | 40.49 | 0.00 / 0.00 | 0.09 | FAILED | 2.32 | 2.71 / 2.76 | 4.33 | FAILED | 16.62 | 0.512 / 0.598 | 0.589 | FAILED | 0.617 | 2.99 | 2.99 | FAILED | 2.66 | 2.74 | 2.68 | FAILED | 2.61 |
| B26 | 7.03 / 6.95 | 4.12 | 14.93 | 21.95 | 0.00 / 0.00 | 0.00 | 0.17 | 2.05 | 2.40 / 2.40 | 3.21 | 2.68 | 17.31 | 0.505 / 0.609 | 0.580 | 0.570 | 0.602 | 3.39 | 2.75 | 1.86 | 2.29 | 2.87 | 2.59 | 3.07 | 2.80 |
| B27 | 7.89 / 7.89 | 2.56 | 13.20 | 42.45 | 0.27 / 0.18 | 0.18 | 0.00 | 6.81 | 0.00 / 0.00 | 2.61 | 3.46 | 23.41 | 0.522 / 0.627 | 0.580 | 0.563 | 0.623 | 2.60 | 2.19 | 1.31 | 2.15 | 3.31 | 3.31 | 3.44 | 3.24 |
| B28 | 7.09 / 7.03 | 1.85 | 7.22 | 17.56 | 0.00 / 0.00 | 0.00 | 0.18 | 1.86 | 0.59 / 0.59 | 1.10 | 2.35 | 15.06 | 0.555 / 0.641 | 0.606 | 0.600 | 0.628 | 3.97 | 3.16 | 2.95 | 3.33 | 3.15 | 2.09 | 3.04 | 3.12 |
| B29 | 2.44 / 2.41 | 5.06 | FAILED | 44.81 | 0.08 / 0.08 | 0.00 | FAILED | 8.59 | 0.00 / 0.00 | 2.05 | FAILED | 18.72 | 0.303 / 0.373 | 0.363 | FAILED | 0.403 | 1.50 | 1.00 | FAILED | 0.88 | 3.75 | 3.86 | FAILED | 3.64 |
| B30 | 14.71 / 14.67 | 7.71 | 21.81 | 59.72 | 0.82 / 0.82 | 0.59 | 0.82 | 14.32 | 0.00 / 0.00 | 3.89 | 3.00 | 20.44 | 0.308 / 0.381 | 0.371 | 0.369 | 0.399 | 1.02 | 0.43 | 0.57 | 0.59 | 4.22 | 4.16 | 4.29 | 4.11 |
| B31 | 5.71 / 5.60 | 4.62 | 14.85 | 37.30 | 0.06 / 0.06 | 0.06 | 0.36 | 4.98 | 0.20 / 0.20 | 2.56 | 2.16 | 19.54 | 0.462 / 0.558 | 0.546 | 0.525 | 0.553 | 1.76 | 2.10 | 1.04 | 1.46 | 3.53 | 3.47 | 3.59 | 3.47 |
| B32 | 14.39 / 14.34 | 7.79 | 17.45 | 65.71 | 0.22 / 0.22 | 0.89 | 0.67 | 17.34 | 1.98 / 1.98 | 4.30 | 3.93 | 25.34 | 0.377 / 0.461 | 0.433 | 0.416 | 0.466 | 0.64 | 0.56 | 0.49 | 0.43 | 4.29 | 4.21 | 4.33 | 4.11 |
| B33 | 0.67 / 0.67 | FAILED | FAILED | 47.41 | 0.00 / 0.00 | FAILED | FAILED | 8.29 | 0.00 / 0.00 | FAILED | FAILED | 27.91 | 0.396 / 0.486 | FAILED | FAILED | 0.532 | 2.42 | FAILED | FAILED | 1.39 | 4.01 | FAILED | FAILED | 3.89 |
| B34 | 5.32 / 5.32 | 2.02 | 12.13 | 37.42 | 0.00 / 0.00 | 0.00 | 0.43 | 4.52 | 0.38 / 0.38 | 2.28 | 3.68 | 21.42 | 0.513 / 0.617 | 0.605 | 0.546 | 0.630 | 2.01 | 2.15 | 1.04 | 1.84 | 3.36 | 3.34 | 3.46 | 3.27 |
| B35 | 4.08 / 4.08 | 2.13 | FAILED | 26.31 | 0.00 / 0.00 | 0.00 | FAILED | 3.03 | 0.00 / 0.00 | 2.57 | FAILED | 14.15 | 0.545 / 0.623 | 0.597 | FAILED | 0.606 | 5.10 | 4.44 | FAILED | 3.91 | 3.00 | 2.05 | FAILED | 3.00 |
| B36 | 4.23 / 4.13 | 2.89 | 13.42 | 42.76 | 0.00 / 0.00 | 0.00 | 0.08 | 7.76 | 0.48 / 0.48 | 2.98 | 2.30 | 18.52 | 0.421 / 0.510 | 0.482 | 0.467 | 0.500 | 2.86 | 2.04 | 0.90 | 0.90 | 3.72 | 3.69 | 3.80 | 3.64 |
| B37 | 5.76 / 5.74 | 4.43 | 13.34 | 24.70 | 0.17 / 0.17 | 0.24 | 0.35 | 4.54 | 0.53 / 0.53 | 2.22 | 3.88 | 20.79 | 0.500 / 0.608 | 0.572 | 0.578 | 0.619 | 2.74 | 2.27 | 1.50 | 1.88 | 3.44 | 3.44 | 3.52 | 3.36 |
| B38 | 0.38 / 0.38 | 1.67 | 9.94 | 23.76 | 0.00 / 0.00 | 0.00 | 0.18 | 2.23 | 0.00 / 0.00 | 1.53 | 1.93 | 18.92 | 0.535 / 0.641 | 0.620 | 0.624 | 0.646 | 4.37 | 2.66 | 1.91 | 2.63 | 3.20 | 3.20 | 3.23 | 3.14 |
| B39 | 2.21 / 2.66 | 2.92 | 11.81 | FAILED | 0.05 / 0.05 | 0.09 | 0.05 | FAILED | 0.79 / 0.79 | 1.74 | 1.79 | FAILED | 0.481 / 0.583 | 0.547 | 0.511 | FAILED | 2.75 | 1.82 | 1.02 | FAILED | 3.33 | 3.32 | 3.43 | FAILED |
| B40 | 6.80 / 6.85 | 3.37 | 15.12 | 43.52 | 0.23 / 0.23 | 0.08 | 0.00 | 6.09 | 5.57 / 5.57 | 4.40 | 4.50 | 26.10 | 0.424 / 0.517 | 0.475 | 0.486 | 0.522 | 1.60 | 1.24 | 1.41 | 1.38 | 3.89 | 3.89 | 3.92 | 3.86 |

### Per entry: official wwPDB validation numbers (deposited entry: published report; refined models: OneDep validation service)

| case | clashscore dep | C | P | S | Rama outliers % dep | C | P | S | rotamer outliers % dep | C | P | S | bonds RMSZ dep | C | P | S | angles RMSZ dep | C | P | S |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B01 | 8.80 | 3.71 | 13.36 | - | 0.00 | 0.09 | 0.09 | - | 0.65 | 2.67 | 3.46 | - | 0.15 | 0.20 | 0.24 | - | 0.30 | 0.51 | 0.61 | - |
| B02 | 10.61 | 4.70 | - | 37.83 | 0.00 | 0.00 | - | 6.37 | 0.20 | 3.48 | - | 16.77 | 0.19 | 0.44 | - | 2.33 | 0.41 | 0.77 | - | 2.05 |
| B03 | 4.66 | 2.87 | 11.49 | 40.19 | 0.00 | 0.24 | 0.00 | 2.17 | 2.07 | 1.78 | 5.92 | 13.91 | 0.16 | 0.18 | 0.23 | 0.67 | 0.42 | 0.47 | 0.58 | 1.24 |
| B04 | 11.66 | 2.35 | 17.92 | 43.08 | 0.00 | 0.09 | 0.28 | 6.33 | 0.44 | 3.91 | 3.81 | 22.66 | 0.12 | 0.21 | 0.31 | 0.62 | 0.31 | 0.50 | 0.72 | 1.20 |
| B05 | 14.12 | 4.72 | 17.83 | 43.19 | 0.00 | 0.21 | 0.41 | 6.66 | 0.40 | 5.20 | 3.75 | 17.65 | 0.12 | 0.20 | 0.27 | 3.08 | 0.31 | 0.51 | 0.73 | 2.02 |
| B06 | 6.86 | 3.15 | 13.59 | 39.50 | 0.06 | 0.00 | 0.66 | 7.81 | 0.00 | 2.16 | 3.02 | 25.32 | 0.13 | 0.20 | 0.64 | 1.01 | 0.31 | 0.49 | 0.96 | 1.41 |
| B07 | 5.30 | 4.75 | 11.66 | 25.02 | 0.03 | 0.13 | 0.29 | 6.91 | 1.52 | 2.89 | 2.52 | 23.71 | 0.13 | 0.21 | 0.24 | 0.83 | 0.31 | 0.48 | 0.69 | 1.36 |
| B08 | 4.76 | 1.89 | 8.65 | 26.32 | 0.00 | 0.00 | 0.51 | 3.09 | 0.00 | 1.75 | 4.58 | 13.29 | 0.10 | 0.16 | 0.27 | 0.67 | 0.33 | 0.50 | 0.75 | 1.28 |
| B09 | 9.87 | 3.69 | - | 35.92 | 0.00 | 0.00 | - | 5.75 | 0.25 | 2.31 | - | 16.29 | 0.17 | 0.23 | - | 0.66 | 0.30 | 0.49 | - | 1.25 |
| B10 | 8.53 | 7.19 | 11.00 | 58.24 | 0.00 | 0.17 | 0.39 | 13.03 | 0.98 | 5.55 | 0.00 | 26.26 | 0.14 | 0.26 | 0.22 | 1.59 | 0.28 | 0.59 | 0.66 | 1.46 |
| B11 | 11.13 | 3.18 | 16.02 | 47.58 | 0.08 | 0.00 | 0.16 | 7.54 | 0.26 | 3.20 | 3.46 | 15.66 | 0.18 | 0.20 | 0.27 | 0.63 | 0.37 | 0.50 | 0.66 | 1.24 |
| B12 | 5.05 | 2.12 | - | - | 0.00 | 0.00 | - | - | 0.10 | 2.40 | - | - | 0.15 | 0.20 | - | - | 0.34 | 0.47 | - | - |
| B13 | 10.35 | 5.35 | 17.38 | 44.49 | 0.00 | 0.05 | 0.42 | 6.50 | 0.06 | 1.84 | 3.81 | 22.14 | 0.14 | 0.47 | 0.42 | 0.78 | 0.33 | 0.76 | 0.81 | 1.30 |
| B14 | 10.62 | 6.63 | 19.43 | 44.53 | 0.00 | 0.07 | 0.30 | 10.79 | 3.53 | 3.85 | 0.00 | 20.35 | 0.20 | 0.19 | 0.27 | 1.14 | 0.37 | 0.48 | 0.69 | 1.36 |
| B15 | 4.75 | 1.86 | 13.97 | 47.23 | 0.00 | 0.00 | 0.27 | 6.62 | 0.00 | 2.60 | 2.33 | 24.03 | 0.28 | 0.20 | 0.23 | 0.67 | 0.54 | 0.47 | 0.69 | 1.40 |
| B16 | 14.34 | 4.18 | 21.83 | 40.56 | 0.21 | 0.11 | 0.70 | 8.83 | 0.35 | 3.63 | 4.05 | 19.50 | 0.16 | 0.21 | 0.35 | 0.79 | 0.38 | 0.51 | 0.77 | 1.20 |
| B17 | 15.15 | 12.23 | 20.19 | 77.00 | 0.00 | 0.07 | 0.07 | 12.68 | 1.66 | 5.47 | 0.00 | 26.63 | 0.39 | 0.27 | 0.22 | 1.53 | 0.62 | 0.64 | 0.65 | 1.46 |
| B18 | 14.51 | 9.14 | 22.82 | 71.56 | 0.29 | 0.00 | 0.29 | 10.66 | 0.16 | 3.40 | 2.75 | 22.49 | 0.19 | 0.30 | 0.28 | 0.93 | 0.37 | 0.61 | 0.75 | 1.40 |
| B19 | 4.99 | 4.56 | 14.56 | 33.37 | 0.10 | 0.13 | 0.19 | 5.66 | 0.00 | 2.32 | 3.20 | 17.22 | 0.19 | 0.21 | 0.24 | 0.83 | 0.49 | 0.54 | 0.64 | 1.25 |
| B20 | 4.92 | 1.70 | 6.30 | 38.97 | 0.00 | 0.00 | 0.09 | 5.15 | 0.27 | 1.59 | 3.28 | 27.09 | 0.13 | 0.18 | 0.20 | 1.23 | 0.33 | 0.47 | 0.56 | 2.00 |
| B21 | 9.08 | 4.80 | 17.51 | 41.33 | 0.00 | 0.00 | 0.30 | 4.94 | 5.49 | 3.44 | 3.83 | 22.58 | 0.12 | 0.32 | 0.38 | 0.86 | 0.25 | 0.61 | 0.79 | 1.46 |
| B22 | 5.27 | 2.86 | 17.96 | - | 0.00 | 0.00 | 0.09 | - | 0.32 | 2.00 | 5.19 | - | 0.36 | 0.19 | 0.53 | - | 0.52 | 0.51 | 0.82 | - |
| B23 | 2.82 | 2.06 | 12.17 | - | 0.03 | 0.00 | 0.37 | - | 0.74 | 2.29 | 3.38 | - | 0.16 | 0.21 | 0.40 | - | 0.44 | 0.48 | 0.81 | - |
| B24 | 5.78 | 4.21 | 12.29 | 21.19 | 0.00 | 0.14 | 0.14 | 1.73 | 0.70 | 2.80 | 2.65 | 15.26 | 0.12 | 0.19 | 0.28 | 0.68 | 0.32 | 0.45 | 0.67 | 1.20 |
| B25 | 13.04 | 4.01 | - | 40.57 | 0.00 | 0.09 | - | 2.32 | 2.71 | 4.28 | - | 16.51 | 0.28 | 0.39 | - | 1.23 | 0.59 | 0.71 | - | 1.42 |
| B26 | 7.03 | 4.12 | 15.06 | 21.97 | 0.00 | 0.00 | 0.17 | 2.05 | 2.40 | 3.26 | 2.68 | 17.40 | 0.12 | 0.23 | 0.24 | 0.76 | 0.21 | 0.48 | 0.67 | 1.29 |
| B27 | 7.89 | 2.73 | 13.08 | 42.56 | 0.27 | 0.18 | 0.09 | 6.89 | 0.00 | 2.50 | 3.34 | 23.41 | 0.18 | 0.20 | 0.26 | 0.75 | 0.45 | 0.49 | 0.70 | 1.39 |
| B28 | 7.09 | 1.85 | 7.22 | 17.44 | 0.00 | 0.00 | 0.18 | 1.86 | 0.59 | 1.21 | 2.24 | 15.06 | 0.51 | 0.18 | 0.21 | 0.78 | 0.52 | 0.47 | 0.58 | 1.26 |
| B29 | 2.44 | 5.16 | - | 44.99 | 0.08 | 0.00 | - | 8.59 | 0.00 | 2.14 | - | 18.72 | 0.38 | 0.28 | - | 2.06 | 0.75 | 0.64 | - | 1.57 |
| B30 | 14.71 | 7.89 | 21.81 | 59.86 | 0.82 | 0.59 | 0.82 | 14.32 | 0.00 | 3.81 | 3.00 | 20.44 | 0.15 | 0.24 | 0.22 | 1.06 | 0.44 | 0.57 | 0.70 | 1.44 |
| B31 | 5.71 | 4.66 | 14.85 | 37.26 | 0.06 | 0.06 | 0.36 | 4.98 | 0.20 | 2.62 | 2.16 | 19.41 | 0.11 | 0.25 | 0.30 | 0.66 | 0.29 | 0.53 | 0.72 | 1.35 |
| B32 | 14.39 | 7.95 | 17.61 | 65.83 | 0.22 | 0.89 | 0.67 | 17.34 | 1.98 | 4.38 | 3.93 | 25.18 | 0.13 | 0.24 | 0.27 | 0.89 | 0.33 | 0.61 | 0.80 | 1.49 |
| B33 | 0.67 | - | - | 47.52 | 0.00 | - | - | 8.29 | 0.00 | - | - | 27.91 | 0.57 | - | - | 0.70 | 0.89 | - | - | 1.35 |
| B34 | 5.32 | 2.29 | 12.13 | 37.28 | 0.00 | 0.00 | 0.43 | 4.52 | 0.38 | 2.28 | 3.42 | 21.29 | 0.12 | 0.20 | 0.34 | 0.79 | 0.31 | 0.45 | 0.77 | 1.38 |
| B35 | 4.08 | 2.04 | - | 26.40 | 0.00 | 0.00 | - | 3.03 | 0.00 | 2.57 | - | 13.97 | 0.27 | 0.26 | - | 0.95 | 0.46 | 0.52 | - | 1.28 |
| B36 | 4.23 | 3.15 | 13.53 | 42.96 | 0.00 | 0.00 | 0.08 | 7.76 | 0.48 | 2.98 | 2.30 | 18.52 | 0.45 | 0.22 | 0.24 | 0.72 | 0.51 | 0.50 | 0.77 | 1.31 |
| B37 | 5.76 | 4.34 | 13.36 | 24.82 | 0.17 | 0.24 | 0.35 | 4.54 | 0.53 | 2.27 | 3.92 | 20.87 | 0.16 | 0.21 | 0.28 | 0.67 | 0.46 | 0.49 | 0.71 | 1.20 |
| B38 | 0.38 | 1.78 | 10.00 | 23.82 | 0.00 | 0.00 | 0.18 | 2.23 | 0.00 | 1.63 | 1.93 | 19.02 | 1.01 | 0.20 | 0.30 | 0.62 | 1.16 | 0.47 | 0.73 | 1.26 |
| B39 | 2.21 | 3.15 | 11.68 | - | 0.05 | 0.09 | 0.05 | - | 0.79 | 1.79 | 1.85 | - | 0.45 | 0.23 | 0.21 | - | 0.51 | 0.48 | 0.68 | - |
| B40 | 6.80 | 3.37 | 15.12 | 43.77 | 0.23 | 0.08 | 0.00 | 6.09 | 5.57 | 4.59 | 4.59 | 26.20 | 0.51 | 0.20 | 0.25 | 1.13 | 0.75 | 0.50 | 0.69 | 1.39 |

### Refined full-map models against the deposited models (paired; local tools, and the official numbers where obtained)

| comparison | metric | n | refined | deposited | difference (95 % interval) | higher / lower |
|---|---|---|---|---|---|---|
| celeris-deposited | clash | 39 | 3.810 | 6.860 | -3.300 (-4.860 to -2.190) | 3 / 36 |
| celeris-deposited | rama_out | 39 | 0.050 | 0.000 | +0.000 (+0.000 to +0.040) | 15 / 8 |
| celeris-deposited | rot_out | 39 | 2.610 | 0.380 | +2.050 (+1.690 to +2.360) | 36 / 3 |
| celeris-deposited | molprobity | 39 | 1.490 | 1.740 | -0.210 (-0.350 to -0.090) | 7 / 31 |
| celeris-deposited | q_full | 39 | 0.534 | 0.570 | -0.026 (-0.029 to -0.021) | 2 / 37 |
| celeris-deposited | emringer | 39 | 1.823 | 2.008 | -0.410 (-0.646 to -0.123) | 9 / 30 |
| celeris-deposited | cc_mask_full | 39 | 0.879 | 0.809 | +0.066 (+0.052 to +0.087) | 39 / 0 |
| celeris-deposited | fsc_full | 39 | 0.760 | 0.682 | +0.075 (+0.052 to +0.090) | 37 / 2 |
| celeris-deposited | d_fsc_model_05 | 39 | 3.438 | 3.483 | -0.037 (-0.061 to -0.007) | 9 / 29 |
| celeris-deposited | rama_z | 39 | 1.420 | -0.100 | +1.680 (+1.020 to +1.950) | 34 / 5 |
| celeris-deposited | bond | 39 | 0.004 | 0.005 | -0.001 (-0.002 to -0.001) | 4 / 34 |
| celeris-deposited | angle | 39 | 0.820 | 1.010 | -0.190 (-0.300 to -0.170) | 2 / 35 |
| phenix-deposited | clash | 33 | 13.880 | 6.860 | +6.980 (+6.380 to +8.250) | 33 / 0 |
| phenix-deposited | rama_out | 33 | 0.280 | 0.000 | +0.180 (+0.090 to +0.300) | 27 / 2 |
| phenix-deposited | rot_out | 33 | 3.280 | 0.410 | +2.690 (+1.930 to +3.200) | 28 / 5 |
| phenix-deposited | molprobity | 33 | 2.460 | 1.740 | +0.700 (+0.540 to +0.810) | 32 / 1 |
| phenix-deposited | q_full | 33 | 0.518 | 0.570 | -0.036 (-0.041 to -0.031) | 0 / 33 |
| phenix-deposited | emringer | 33 | 1.330 | 2.008 | -0.634 (-0.965 to -0.538) | 1 / 32 |
| phenix-deposited | cc_mask_full | 33 | 0.783 | 0.810 | -0.030 (-0.037 to -0.020) | 6 / 27 |
| phenix-deposited | fsc_full | 33 | 0.629 | 0.678 | -0.043 (-0.053 to -0.030) | 6 / 27 |
| phenix-deposited | d_fsc_model_05 | 33 | 3.587 | 3.533 | +0.067 (+0.054 to +0.084) | 27 / 5 |
| phenix-deposited | rama_z | 33 | -1.280 | -0.080 | -0.800 (-1.490 to -0.510) | 10 / 23 |
| phenix-deposited | bond | 33 | 0.006 | 0.005 | +0.001 (-0.001 to +0.002) | 21 / 12 |
| phenix-deposited | angle | 33 | 1.180 | 1.010 | +0.140 (+0.070 to +0.180) | 23 / 9 |
| servalcat-deposited | clash | 35 | 40.490 | 6.950 | +32.420 (+27.600 to +35.510) | 35 / 0 |
| servalcat-deposited | rama_out | 35 | 6.370 | 0.000 | +6.370 (+5.150 to +7.460) | 35 / 0 |
| servalcat-deposited | rot_out | 35 | 20.190 | 0.350 | +19.150 (+17.200 to +22.140) | 35 / 0 |
| servalcat-deposited | molprobity | 35 | 3.860 | 1.740 | +1.990 (+1.880 to +2.170) | 35 / 0 |
| servalcat-deposited | q_full | 35 | 0.542 | 0.529 | +0.006 (-0.004 to +0.019) | 23 / 12 |
| servalcat-deposited | emringer | 35 | 1.389 | 1.919 | -0.370 (-0.613 to -0.229) | 4 / 31 |
| servalcat-deposited | cc_mask_full | 35 | 0.742 | 0.786 | -0.002 (-0.071 to +0.020) | 16 / 19 |
| servalcat-deposited | fsc_full | 35 | 0.767 | 0.675 | +0.088 (+0.069 to +0.105) | 34 / 1 |
| servalcat-deposited | d_fsc_model_05 | 35 | 3.481 | 3.618 | -0.095 (-0.126 to -0.064) | 3 / 32 |
| servalcat-deposited | rama_z | 35 | -6.680 | -0.370 | -5.590 (-6.820 to -4.840) | 0 / 35 |
| servalcat-deposited | bond | 35 | 0.018 | 0.005 | +0.013 (+0.010 to +0.015) | 34 / 1 |
| servalcat-deposited | angle | 35 | 2.090 | 1.010 | +0.960 (+0.900 to +1.120) | 35 / 0 |
| celeris_r4-deposited | clash | 39 | 3.720 | 6.860 | -3.170 (-4.660 to -1.750) | 4 / 35 |
| celeris_r4-deposited | rama_out | 39 | 0.130 | 0.000 | +0.080 (+0.000 to +0.130) | 24 / 1 |
| celeris_r4-deposited | rot_out | 39 | 2.690 | 0.380 | +1.950 (+1.600 to +2.210) | 36 / 2 |
| celeris_r4-deposited | molprobity | 39 | 1.560 | 1.740 | -0.140 (-0.230 to -0.020) | 13 / 26 |
| celeris_r4-deposited | q_full | 39 | 0.536 | 0.570 | -0.023 (-0.026 to -0.019) | 3 / 36 |
| celeris_r4-deposited | emringer | 39 | 1.804 | 2.008 | -0.302 (-0.456 to -0.107) | 12 / 27 |
| celeris_r4-deposited | cc_mask_full | 39 | 0.879 | 0.809 | +0.067 (+0.052 to +0.088) | 39 / 0 |
| celeris_r4-deposited | fsc_full | 39 | 0.761 | 0.682 | +0.078 (+0.053 to +0.092) | 37 / 2 |
| celeris_r4-deposited | d_fsc_model_05 | 39 | 3.440 | 3.483 | -0.035 (-0.062 to -0.009) | 9 / 29 |
| celeris_r4-deposited | rama_z | 39 | -0.460 | -0.100 | -0.180 (-0.670 to +0.290) | 19 / 20 |
| celeris_r4-deposited | bond | 39 | 0.004 | 0.005 | -0.001 (-0.002 to -0.001) | 5 / 34 |
| celeris_r4-deposited | angle | 39 | 0.800 | 1.010 | -0.210 (-0.320 to -0.180) | 2 / 36 |
| local_tools-published_report (deposited model) | clash | 40 | 6.855 | 6.830 | -0.040 (-0.085 to -0.010) | 5 / 26 |
| local_tools-published_report (deposited model) | rama_out | 40 | 0.000 | 0.000 | +0.000 (+0.000 to +0.000) | 0 / 1 |
| local_tools-published_report (deposited model) | rot_out | 40 | 0.365 | 0.365 | +0.000 (+0.000 to +0.000) | 2 / 2 |
| local_tools-published_report (deposited model) | q_full | 40 | 0.564 | 0.467 | +0.091 (+0.087 to +0.100) | 40 / 0 |
| official: celeris-deposited | clash | 39 | 3.710 | 6.860 | -3.030 (-5.000 to -2.410) | 3 / 36 |
| official: celeris-deposited | rama_out | 39 | 0.050 | 0.000 | +0.000 (+0.000 to +0.040) | 15 / 9 |
| official: celeris-deposited | rot_out | 39 | 2.620 | 0.380 | +2.100 (+1.740 to +2.420) | 36 / 3 |
| official: celeris-deposited | bonds_rmsz | 39 | 0.210 | 0.160 | +0.050 (+0.020 to +0.080) | 28 / 11 |
| official: celeris-deposited | angles_rmsz | 39 | 0.500 | 0.370 | +0.130 (+0.050 to +0.170) | 31 / 8 |
| official: phenix-deposited | clash | 33 | 13.970 | 6.860 | +7.030 (+6.360 to +8.310) | 33 / 0 |
| official: phenix-deposited | rama_out | 33 | 0.280 | 0.000 | +0.180 (+0.090 to +0.300) | 27 / 2 |
| official: phenix-deposited | rot_out | 33 | 3.280 | 0.440 | +2.640 (+1.950 to +3.200) | 28 / 5 |
| official: phenix-deposited | bonds_rmsz | 33 | 0.270 | 0.160 | +0.090 (+0.070 to +0.150) | 26 / 7 |
| official: phenix-deposited | angles_rmsz | 33 | 0.700 | 0.370 | +0.320 (+0.260 to +0.390) | 31 / 2 |
| official: servalcat-deposited | clash | 35 | 40.570 | 7.030 | +32.250 (+27.530 to +35.530) | 35 / 0 |
| official: servalcat-deposited | rama_out | 35 | 6.370 | 0.000 | +6.370 (+5.150 to +7.460) | 35 / 0 |
| official: servalcat-deposited | rot_out | 35 | 20.350 | 0.350 | +19.150 (+17.090 to +22.080) | 35 / 0 |
| official: servalcat-deposited | bonds_rmsz | 35 | 0.790 | 0.160 | +0.640 (+0.560 to +0.740) | 34 / 1 |
| official: servalcat-deposited | angles_rmsz | 35 | 1.360 | 0.370 | +0.940 (+0.830 to +1.001) | 35 / 0 |

### Failures

- B01 half_p servalcat: h1: Error: Provide restraint cif file(s) for EID; h2: Error: Provide restraint cif file(s) for EID
- B01 half_n servalcat: h1: Error: Provide restraint cif file(s) for EID; h2: Error: Provide restraint cif file(s) for EID
- B01 full_p servalcat: Error: Provide restraint cif file(s) for EID
- B02 half_p phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 51; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy ty
- B02 half_n phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 51; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy ty
- B02 full_p phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 51
- B05 half_af phenix: h1: Bond distance > max_reasonable_bond_distance: 55.5137 > 50:
- B09 half_p phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 188; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy t
- B09 half_n phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 188; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy t
- B09 full_p phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 188
- B12 half_p phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 138; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy t
- B12 half_p servalcat: h1: Error: Provide restraint cif file(s) for MG3,JSG; h2: Error: Provide restraint cif file(s) for JSG,MG3
- B12 half_n phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 138; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy t
- B12 half_n servalcat: h1: Error: Provide restraint cif file(s) for MG3,JSG; h2: Error: Provide restraint cif file(s) for JSG,MG3
- B12 full_p phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 138
- B12 full_p servalcat: Error: Provide restraint cif file(s) for MG3,JSG
- B22 half_p servalcat: h1: Error: Provide restraint cif file(s) for KNF; h2: Error: Provide restraint cif file(s) for KNF
- B22 half_n servalcat: h1: Error: Provide restraint cif file(s) for KNF; h2: Error: Provide restraint cif file(s) for KNF
- B22 full_p servalcat: Error: Provide restraint cif file(s) for KNF
- B23 half_p servalcat: h1: Error: Provide restraint cif file(s) for XBC; h2: Error: Provide restraint cif file(s) for XBC
- B23 half_n servalcat: h1: Error: Provide restraint cif file(s) for XBC; h2: Error: Provide restraint cif file(s) for XBC
- B23 full_p servalcat: Error: Provide restraint cif file(s) for XBC
- B25 half_p phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 26; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy ty
- B25 half_n phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 26; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy ty
- B25 full_p phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 26
- B27 half_n phenix: h2: Bond distance > max_reasonable_bond_distance: 60.5897 > 50:
- B29 half_p phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 31; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy ty
- B29 half_n phenix: h1: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 31; h2: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy ty
- B29 full_p phenix: Fatal problems interpreting model file: Number of atoms with unknown nonbonded energy type symbols: 31
- B30 half_af phenix: h2: Bond distance > max_reasonable_bond_distance: 69.3412 > 50:
- B33 half_p celeris: h1: JobFailed: 002_refinemodel_h1_p failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 21.32 GiB. GPU 0 has a total capacity of 31.37 GiB of which 6.80 GiB is free. Including non-PyTorch 
- B33 half_p celeris_r4: h1: JobFailed: 002_refinemodel_h1_p failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 10.93 GiB. GPU 0 has a total capacity of 23.53 GiB of which 9.88 GiB is free. Including non-PyTorch 
- B33 half_n celeris: h1: JobFailed: 005_refinemodel_h1_n failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 20.89 GiB. GPU 0 has a total capacity of 31.37 GiB of which 6.88 GiB is free. Including non-PyTorch 
- B33 half_n celeris_r4: h1: JobFailed: 005_refinemodel_h1_n failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 10.93 GiB. GPU 0 has a total capacity of 23.53 GiB of which 9.90 GiB is free. Including non-PyTorch 
- B33 half_af celeris: h1: JobFailed: 007_refinemodel_h1_af failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 19.37 GiB. GPU 0 has a total capacity of 31.37 GiB of which 8.46 GiB is free. Including non-PyTorch
- B33 half_af celeris_r4: h1: JobFailed: 007_refinemodel_h1_af failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 10.24 GiB. GPU 0 has a total capacity of 23.53 GiB of which 10.78 GiB is free. Including non-PyTorc
- B33 full_p celeris: JobFailed: 004_refinemodel_full_p failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 13.60 GiB. GPU 0 has a total capacity of 31.37 GiB of which 14.24 GiB is free. Including non-PyTorch m
- B33 full_p phenix: timeout after 21600 s
- B33 full_p celeris_r4: JobFailed: 004_refinemodel_full_p failed: OutOfMemoryError: CUDA out of memory. Tried to allocate 13.60 GiB. GPU 0 has a total capacity of 23.53 GiB of which 6.54 GiB is free. Including non-PyTorch me
- B35 full_p phenix: Bond distance > max_reasonable_bond_distance: 70.2359 > 50:
- B39 half_p servalcat: h1: Error: Provide restraint cif file(s) for XPJ,6IY; h2: Error: Provide restraint cif file(s) for 6IY,XPJ
- B39 half_n servalcat: h1: Error: Provide restraint cif file(s) for XPJ,6IY; h2: Error: Provide restraint cif file(s) for 6IY,XPJ
- B39 full_p servalcat: Error: Provide restraint cif file(s) for XPJ,6IY

