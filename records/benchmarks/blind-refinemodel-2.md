# RefineModel on a second blind set of 40 EMDB entries, against phenix.real_space_refine and Servalcat, with a geometry-matched comparison

Protocol (written and pushed before the exclusion scan, the draw and any refinement): `<development docs>/blind-refinemodel-protocol-2.md`,
with amendment 1 (scan skips, before the pool was ordered). Harness: `scripts/blind_refinemodel2.py` (imports the first
benchmark's `scripts/blind_refinemodel.py` for starts, runs and the scorer), tables by `scripts/blind_refinemodel2_record.py`.
Data: `records/data/blind-refinemodel-2.json` (case IDs C01 - C40; every number of this page, the control and the run facts),
`records/data/blind-refinemodel-2-selection.json` (the draw: every entry walked, taken or passed over with the reason; it maps
the case IDs to the public EMDB / PDB entries), `records/data/blind-refinemodel-2-exclusion.json`. Figure:
`records/figures/blind-refinemodel-2/tradeoff.svg`.

Code under test: Celeris at commit `3ba277f267f1d2c4808b3d95e0c646cd69a60b72`, every RefineModel default
(settings read back from each job.json: `rama_weight` 4.0, `target_angles_deg` 0.7, `target_bonds_a` 0.01, `adp_atom` 30 on
266 of 266 jobs). Comparators: Phenix 2.1-6048 `phenix.real_space_refine` defaults; Servalcat 0.4.142 `refine_spa_norefmac`
defaults, CCP4 7.1 monomer library. Scorer: the first blind run's code (`cec21658c`), unchanged. No entry was removed and
nothing was tuned on these entries. No result was read before the protocol, the entry list and the seed were pushed
(commits `82ac1a75b`, `6fda87fa0`, `a0211b5f9`). The primary tables were read once while the last secondary Celeris runs (L2)
were finishing; nothing in the harness, settings or analysis changed afterwards.

## Summary

- **Against Phenix, free half map (claim 1 holds on every start).** p +0.057 (+0.045 to +0.067; 35 higher, 0 lower of 35),
  n +0.047 (+0.043 to +0.059; 35 higher, 0 lower of 36), af +0.074 (+0.063 to +0.104; 32 higher, 0 lower of 32). MolProbity
  score p -0.91 (-0.99 to -0.73; 0 higher, 36 lower of 36), clashscore p -11.4 (-13.0 to -9.0; 0 higher, 36 lower of 36).
  The medians are smaller than on the first blind set (+0.071 / +0.068 / +0.152 at 0.4.4); no entry is lower.
- **Against Servalcat, free half map (claim 4).** p -0.010 (-0.028 to +0.004; 11 higher, 19 lower of 34): holds (the interval
  includes zero; on the first set it failed). n -0.014 (-0.033 to -0.002; 4 higher, 21 lower of 34): FAILS, as on the first
  set. af +0.004 (-0.012 to +0.012; 16 higher, 13 lower of 33): holds, as on the first set.
- **Geometry per program (p, half maps, medians).** rms bonds / angles / Ramachandran outliers / rotamer outliers /
  clashscore / MolProbity: Celeris 0.0037 A / 0.81 deg / 0.12 % / 2.59 % / 3.88 / 1.55; Phenix 0.0065 / 1.20 / 0.15 / 3.02 /
  15.83 / 2.42; Servalcat 0.0167 / 1.87 / 4.81 / 18.55 / 27.30 / 3.60 (start 0.2167 / 13.37 / 6.88 / 18.62 / 370 / 4.77).
  Servalcat - Celeris: rotamer outliers +15.7 points, Ramachandran outliers +4.7, clashscore +23.1 on 36 of 36 entries.
- **Secondary (registered, 12 entries, p): free FSC against geometry.** On the subset Servalcat's default leads Celeris's by
  +0.018 (-0.005 to +0.033; 7 higher, 3 lower of 12): the interval includes zero, so by the registered reading there is no
  edge on the subset to attribute and the curves are described only. Tightening Servalcat's restraints (weight x 0.5, 0.2,
  0.05 of its automatic weight) lowers its free FSC from 0.656 to 0.644, 0.603 and 0.485 while its rms bonds fall only from
  0.0135 to 0.0114, 0.0080 and 0.0081 A. At the registered geometry-matched point (x 0.2; bonds still twice Celeris's 0.0037)
  Servalcat - Celeris is -0.051 (-0.066 to -0.031; 0 higher, 12 lower of 12). Loosening Celeris (L1: `rama_weight` 2,
  `target_angles_deg` 1.0) raises its free FSC by +0.004 (+0.0003 to +0.0067; 5 higher, 2 lower of 12) at a cost of +0.0016 A
  bonds, +1.5 clashscore, Ramachandran outliers 0.20 -> 0.70 % and Rama-Z -0.17 -> -2.21; L2 changes it by -0.004 (-0.013 to
  +0.004). Along these weights Servalcat's free FSC moves 0.17, Celeris's 0.015.
- **Failures.** Celeris 0 of 266 refinements (and 0 of the 54 secondary and control runs); Phenix 17 of 266 (ligand or element
  types its tools cannot type: 15; a bond over 50 A: 1; exit without a message: 1); Servalcat 20 of 266 (no restraint
  dictionary for four ligands; no dictionary was given to any program, as registered).
- **Deposited models (claim 8, full-map arm from p).** Celeris - deposited: clashscore -2.77 (-4.51 to -1.85; 5 higher, 35
  lower of 40), Ramachandran outliers +0.06 (+0.00 to +0.12; 24 higher, 3 lower of 40), rotamer outliers +1.85 (+1.39 to
  +1.98; 39 higher, 1 lower of 40) points, Q-score -0.018 (-0.028 to -0.009; 7 higher, 32 lower of 39). Counts against us on
  Ramachandran and rotamer outliers (more than half of the entries worse); the Q-score is within the registered 0.02.
- **Free-half control passes as written** on C01 - C03: the model refined with half map 2 replaced by noise is no further from
  the first run than the unchanged repeat (C01 identical to the repeat), and its free FSC equals the first run's within 0.0015.

## What was run

- **Pool and draw.** The Structor training lists (`train` 650 + `train_ext` 2,315 entries) intersected with the first run's
  RCSB pool: 2,398 EMDB ids, ordered by SHA-256 of `EMD-<id>` + the salt `celeris-blind-refinemodel-2|3ba277f26...`. 260
  entries were walked to take 40 (strata 2.5 - 3.0 / 3.0 - 3.5 / 3.5 - 4.5 A: 8 / 20 / 12). Passed over: 111 whose stratum
  was full, 45 without half maps, 19 named in the first blind set, a model-refinement record or work folder (exclusion list
  1,286 EMDB ids, 18,990 PDB-id-shaped words), 17 traces, 14 whose half maps correlate under 0.5 with the map, 5 sharing a
  30 % sequence cluster with the first set or an entry taken, 4 with half maps off the map's grid, 2 linking several maps,
  2 with several models, 1 non-cubic map. No check read a refinement result.
- **Entries.** 2.6 - 4.2 A (median 3.2), 3,510 - 29,451 atoms (median 12,342), boxes 156 - 384; 22 with ligands, 7 with
  glycans, 5 with nucleic acid, 15 protein only; released 2019 - 2023. Table at the end.
- **Starts and maps.** As the first protocol: p (1.0 A smooth + 0.15 A per-atom noise, a fifth of the chi1 angles turned),
  n (the noise alone), af (AlphaFold DB models placed per chain; 33 of 40 entries). Each program on h1 and h2 alone from p, n,
  af, and on the primary map from p: 266 refinements per program.
- **Compute.** cluster job. Celeris: one GPU per job, three jobs at a time, many refinements per job: RTX PRO 4500 Blackwell
  32 GB (214 primary runs) and RTX A5000 24 GB (52). Two GPU jobs that landed on an 11 GB RTX 2080 Ti node were stopped
  within 3 min before writing any model and resubmitted; no run of this page comes from them. Phenix and Servalcat on
  shared CPU nodes (4 workers per job). Median run time per refinement (p, half maps): Celeris 129 s, Phenix 433 s,
  Servalcat 137 s; descriptive only (shared nodes, mixed cards). Totals: Celeris 11.3 GPU-h (primary) + 3.1 (secondary,
  control); Phenix 33.1 CPU-job-h; Servalcat 9.8 + 2.9. Wall clock from the first refinement to the last score: 5.7 h.
- **Scores.** One scorer for every model (Phenix 2.1-6048 molprobity, map_correlations, mtriage, emringer; cctbx Q-score;
  C-alpha and chi1 comparisons with the deposited model). Free FSC = mtriage's masked model-map FSC against the half map the
  refinement did not see, mean over 1/(2d) to 1/d, per entry the mean of h1 and h2. Two entries have no free FSC for any
  program: C29 (mtriage refuses models with about 5 % of atoms at occupancy 0, inherited from the deposited model) and C40
  (the tools refuse an `UNX` atom with element `X`; no map-based score at all). They enter the geometry pairs only.
- **Statistics.** Median of paired differences over entries both programs finished, 95 % interval from 10,000 bootstrap
  resamples of entries (seed 20261220); "higher / lower" counts entries (FSC and CC beyond +-0.005).
- **Secondary.** C01 C02 C03 C04 C06 C08 C10 C13 C14 C18 C19 C21 (the first four per stratum), start p, h1 and h2. Servalcat
  with `--weight` f x its automatic weight from the default run (0.84 - 1.94; median 1.21) and `--no_weight_adjust`,
  f = 0.5 / 0.2 / 0.05; Celeris L1 and L2 (settings read back from job.json on 24 of 24 runs each). 120 more refinements,
  none failed. Phenix's point is its primary run (C18 failed).

## The registered claims, with the first blind set's verdicts

| claim | start | this set: Celeris - comparator | reading | first set, registered run (cec21658c) | first set at 0.4.4 (entries seen) |
|---|---|---|---|---|---|
| 1 free FSC above Phenix | p | +0.057 (+0.045 to +0.067; 35 higher, 0 lower of 35) | holds | +0.071, holds | +0.071, holds |
| 1 free FSC above Phenix | n | +0.047 (+0.043 to +0.059; 35 higher, 0 lower of 36) | holds | +0.064, holds | +0.068, holds |
| 1 free FSC above Phenix | af | +0.074 (+0.063 to +0.104; 32 higher, 0 lower of 32) | holds | +0.148, holds | +0.152, holds |
| 2 MolProbity and clashscore below Phenix | p / n / af | MolProbity -0.91 / -0.76 / -0.64, clashscore -11.4 / -7.3 / -6.7 (every interval below zero) | holds | holds | holds |
| 3 geometry limits (Celeris entries outside) | p / n / af / full | bonds > 0.02 A: 1 / 1 / 0 / 1 (C38); angles > 2 deg: 0; Rama out above start: 0 / 0 / 4 / 0; clashscore above start: 0 / 0 / 5 / 0 | counted | 0 / 0 / 0 / 0 bonds; af 5 Rama, 7 clash | af 5 Rama, 8 clash |
| 4 not behind Servalcat on the free half | p | -0.010 (-0.028 to +0.004; 11 higher, 19 lower of 34) | holds | -0.018, FAILS | -0.014, FAILS |
| 4 not behind Servalcat on the free half | n | -0.014 (-0.033 to -0.002; 4 higher, 21 lower of 34) | FAILS | -0.022, FAILS | -0.020, FAILS |
| 4 not behind Servalcat on the free half | af | +0.004 (-0.012 to +0.012; 16 higher, 13 lower of 33) | holds | -0.004, holds | +0.001, holds |
| 5 no overfitting (work - free) | p / n / af | vs Phenix +0.028 / +0.027 / +0.027 (above zero), vs Servalcat -0.013 / -0.013 / -0.010 (below zero) | holds (gap not larger than both comparators') | holds | holds |
| 5 free-half control | C01 - C03 | noise run no further than the repeat on all three (max and rms) | passes as written | FAILS as written (B03) | FAILS as written (B02, B03) |
| 6 it runs | all | Celeris 0, Phenix 11, Servalcat 12 (entry-arms failed) | holds | holds (1 Celeris failure, B33) | holds, no Celeris failure |
| 7 C-alphas within 1 A, above Phenix | af | +0.054 (+0.020 to +0.141; 30 higher, 2 lower of 32) | holds | +0.107, holds | +0.107, holds |
| 8 full-map models against the deposited models | full | worse on 5 (clashscore), 24 (Rama outliers), 39 (rotamer outliers) of 40; Q-score -0.018 (-0.028 to -0.009) | counts against: Ramachandran outliers, rotamer outliers | counts against: rotamer outliers, Q-score | counts against: Ramachandran outliers, rotamer outliers, Q-score |

Changed verdicts against the first set at 0.4.4: claim 4 on p (FAILS -> holds; the median moved from -0.014 to -0.010 and the
interval now reaches +0.004), the free-half control (FAILS as written -> passes as written) and claim 8 (the Q-score no longer
counts against us: -0.018 against -0.022). Claim 1 holds everywhere with smaller medians; claim 4 on n fails on both sets.

Claim 3, C38: the deposited model holds S-palmitoyl cysteines (`P1L`, residue 87 of four chains) that RefineModel's restraints
do not cover; from the perturbed start Celeris leaves bonds in them up to 4.2 A (135 sigma), which alone raises the entry's
rms bonds to 0.043 A (p; Phenix 0.0054, Servalcat 0.0161). From the af start (plain cysteines) the entry is at 0.0039 A.

## Free-half control

C01 - C03, h1 from p, rerun once unchanged (rep) and once with half map 2 replaced by Gaussian noise of its mean and variance
(ctl). Displacement against the first run (largest / rms, A) and free FSC against the real half map 2:

| case | ctl - first run | rep - first run | free FSC: first run / ctl / rep |
|---|---|---|---|
| C01 | 1.530 / 0.0331 | 1.530 / 0.0331 | 0.5197 / 0.5199 / 0.5199 |
| C02 | 4.886 / 0.1219 | 6.229 / 0.1537 | 0.6940 / 0.6940 / 0.6941 |
| C03 | 3.104 / 0.0864 | 4.969 / 0.1421 | 0.6948 / 0.6934 / 0.6933 |

All on RTX PRO 4500 Blackwell cards. As on the first set, an unchanged repeat moves single atoms by several A (here 1.5 -
6.2 A, rms 0.03 - 0.15 A); the control models score as the repeats do.

## The secondary comparison: is Servalcat's free-FSC edge bought with geometry?

Registered reading (protocol 2, section 7): the matched point is Servalcat x 0.2 (median bonds 0.0080 A, the closest of the
grid to Celeris's 0.0037; x 0.05 gives 0.0081). Because the default Servalcat - Celeris interval on the 12 entries includes zero
(+0.018, -0.005 to +0.033), the registered rule says "no edge on the subset; the curves are described only". Described:

- Servalcat's free FSC falls monotonically as its restraints tighten (0.656 -> 0.644 -> 0.603 -> 0.485), and so does its
  work - free gap (0.056 -> 0.045 -> 0.030 -> 0.016). Its rotamer outliers (17.9 -> 3.5 %) and clashscore (32.9 -> 2.1)
  follow the weight; its Ramachandran outliers stay at 2.5 - 5.6 % and Rama-Z at -6.1 to -6.5 at every weight, and its bond
  rms does not go below 0.008 A.
- At every tightened weight Servalcat's free FSC is below Celeris's default: x 0.5 -0.007 (-0.025 to +0.013), x 0.2 -0.051
  (-0.066 to -0.031; 12 of 12 lower), x 0.05 -0.151 (-0.201 to -0.115; 12 of 12 lower).
- Celeris's free FSC barely moves with its geometry: L1 +0.004 (+0.0003 to +0.0067; interval above zero, so by the registered
  rule loosening buys Celeris some free fit too, at +0.0016 A bonds, +1.5 clashscore, Ramachandran outliers 0.20 -> 0.70 %,
  MolProbity 1.64 -> 2.12), L2 -0.004 (-0.013 to +0.004).
- Read together with the primary set: Servalcat's free-FSC lead over Celeris is at most 0.014 (n) and is significant on one
  start of three, while its geometry is looser on every entry; on the 12-entry subset, giving Servalcat geometry closer to
  Celeris's (still twice its bond rms) puts it 0.05 below Celeris. Twelve entries give wide intervals; this is descriptive
  evidence, not a claim of the release.

![free FSC against rms bonds and clashscore per program and weight](../figures/blind-refinemodel-2/tradeoff.svg)

## Where we lose

Every metric where the interval of the paired difference lies on the comparator's side (Rama-Z, work - free and run time
apart; `q_full` is the Q-score against the primary map, which for half-map models includes the half they were refined in):

| arm | ahead | metric | Celeris - comparator |
|---|---|---|---|
| p | Phenix | scrambled_recovered_of_all | -0.151 (-0.190 to -0.119; 0 higher, 36 lower of 36) |
| p | Servalcat | free_q | -0.014 (-0.020 to -0.005; 7 higher, 28 lower of 35) |
| p | Servalcat | q_full | -0.035 (-0.044 to -0.028; 0 higher, 35 lower of 35) |
| p | Servalcat | d_fsc_model_05 | +0.04 (+0.02 to +0.08; 25 higher, 5 lower of 34) |
| p | Servalcat | d_fsc_model_0143 | +0.01 (+0.00 to +0.01; 19 higher, 4 lower of 34) |
| n | Servalcat | free_fsc | -0.014 (-0.033 to -0.002; 4 higher, 21 lower of 34) |
| n | Servalcat | free_q | -0.011 (-0.016 to -0.007; 5 higher, 30 lower of 35) |
| n | Servalcat | q_full | -0.029 (-0.037 to -0.025; 0 higher, 35 lower of 35) |
| n | Servalcat | d_fsc_model_05 | +0.04 (+0.01 to +0.07; 25 higher, 7 lower of 34) |
| n | Servalcat | d_fsc_model_0143 | +0.01 (+0.00 to +0.02; 19 higher, 4 lower of 34) |
| af | Servalcat | q_full | -0.022 (-0.027 to -0.012; 9 higher, 24 lower of 33) |
| af | Servalcat | d_fsc_model_05 | +0.02 (+0.01 to +0.05; 22 higher, 10 lower of 33) |
| full | Phenix | scrambled_recovered_of_all | -0.137 (-0.179 to -0.089; 1 higher, 35 lower of 37) |
| full | Servalcat | q_full | -0.022 (-0.032 to -0.018; 3 higher, 32 lower of 35) |
| full | Servalcat | d_fsc_model_05 | +0.03 (+0.01 to +0.06; 23 higher, 9 lower of 34) |

- Servalcat leads on the free-half Q-score and the Q-score against the primary map on every start; Celeris leads on the
  free-half CC_mask (p +0.035, n +0.025, af +0.047, all intervals above zero), so which program "fits the free half better"
  depends on the measure: FSC and Q weight high-resolution detail and atom-centred density, which Servalcat's looser
  geometry and per-atom B values follow more closely.
- From the p start Phenix puts back more of the turned chi1 angles (fraction recovered -0.151 against Phenix, 0 higher of
  36); Celeris puts back more than Servalcat (+0.250).
- Against the deposited models (claim 8) rotamer outliers are higher on 39 of 40 entries and Ramachandran outliers on 24.
- C38: S-palmitoyl cysteine bonds left unrestrained (above).

## What this does not show

- The refined models were not sent to the OneDep service (registered; the local tools give the same geometry).
- Two entries (C29, C40) have no free FSC for any program (scorer refusals, above); the free-FSC pairs therefore hold 32 - 36
  entries.
- No program got ligand dictionaries; the 37 comparator failures are ligand / element typing and say nothing about the
  refinement itself. Celeris's handling of the same ligands is geometric only (C38).
- The secondary comparison is 12 entries from one start, with Servalcat's weight scaled but its other defaults kept; a
  different restraint scheme (for example Servalcat's own Ramachandran or torsion options) was not tried.
- Run times are descriptive: shared nodes, two GPU models, CPU jobs with four workers each.

## Tables

### The registered claims (protocol 2, section 6), as computed

| claim | start | Celeris - comparator (median, 95 % interval; entries higher / lower) | reading |
|---|---|---|---|
| 1 free FSC above Phenix | p | +0.057 (+0.045 to +0.067; 35 higher, 0 lower of 35) | holds |
| 1 free FSC above Phenix | n | +0.047 (+0.043 to +0.059; 35 higher, 0 lower of 36) | holds |
| 1 free FSC above Phenix | af | +0.074 (+0.063 to +0.104; 32 higher, 0 lower of 32) | holds |
| 2 MolProbity score and clashscore below Phenix | p | MolProbity -0.91 (-0.99 to -0.73; 0 higher, 36 lower of 36); clashscore -11.4 (-13.0 to -9.0; 0 higher, 36 lower of 36) | holds |
| 2 MolProbity score and clashscore below Phenix | n | MolProbity -0.76 (-0.86 to -0.62; 0 higher, 37 lower of 37); clashscore -7.3 (-8.7 to -5.2; 0 higher, 37 lower of 37) | holds |
| 2 MolProbity score and clashscore below Phenix | af | MolProbity -0.64 (-0.73 to -0.47; 0 higher, 32 lower of 32); clashscore -6.7 (-10.8 to -5.8; 0 higher, 32 lower of 32) | holds |
| 3 geometry inside the limits (entries outside) | p | Celeris: bonds > 0.02 A 1, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 1, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 10, angles > 2 deg 7, Rama out > 0.5 % and above start 8, clashscore above start 0 | descriptive |
| 3 geometry inside the limits (entries outside) | n | Celeris: bonds > 0.02 A 1, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 8, angles > 2 deg 9, Rama out > 0.5 % and above start 6, clashscore above start 0 | descriptive |
| 3 geometry inside the limits (entries outside) | af | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 4, clashscore above start 5; Phenix: bonds > 0.02 A 2, angles > 2 deg 0, Rama out > 0.5 % and above start 2, clashscore above start 12; Servalcat: bonds > 0.02 A 10, angles > 2 deg 3, Rama out > 0.5 % and above start 33, clashscore above start 15 | descriptive |
| 3 geometry inside the limits (entries outside) | full | Celeris: bonds > 0.02 A 1, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 2, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 9, angles > 2 deg 18, Rama out > 0.5 % and above start 6, clashscore above start 0 | descriptive |
| 4 not behind Servalcat on the free half | p | -0.010 (-0.028 to +0.004; 11 higher, 19 lower of 34) | holds |
| 4 not behind Servalcat on the free half | n | -0.014 (-0.033 to -0.002; 4 higher, 21 lower of 34) | FAILS |
| 4 not behind Servalcat on the free half | af | +0.004 (-0.012 to +0.012; 16 higher, 13 lower of 33) | holds |
| 5 no overfitting (work - free) | p | vs Phenix +0.028 (+0.020 to +0.033; 35 higher, 0 lower of 35); vs Servalcat -0.013 (-0.017 to -0.008; 4 higher, 30 lower of 34) | holds (gap not larger than both comparators') |
| 5 no overfitting (work - free) | n | vs Phenix +0.027 (+0.021 to +0.034; 36 higher, 0 lower of 36); vs Servalcat -0.013 (-0.016 to -0.008; 4 higher, 30 lower of 34) | holds (gap not larger than both comparators') |
| 5 no overfitting (work - free) | af | vs Phenix +0.027 (+0.022 to +0.037; 32 higher, 0 lower of 32); vs Servalcat -0.010 (-0.012 to -0.004; 6 higher, 27 lower of 33) | holds (gap not larger than both comparators') |
| 6 it runs (failed refinements) | all | Celeris 0, Phenix 11, Servalcat 12 | holds |
| 7 C-alphas within 1 A of deposited, above Phenix | af | +0.054 (+0.020 to +0.141; 30 higher, 2 lower of 32) | holds |
| 8 full-map models against the deposited models | full | worse than deposited on 5 (clashscore), 24 (Rama outliers), 39 (rotamer outliers) of 40; Q-score -0.018 (-0.028 to -0.009; 7 higher, 32 lower of 39) | counts against: Ramachandran outliers, rotamer outliers |

### Free FSC and geometry per program (medians over entries)

**p, half maps** (40 entries; failures Celeris 0, Phenix 4, Servalcat 4)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.431 | - | 0.375 | 0.2167 | 13.37 | 6.88 | 76.92 | -6.27 | 18.62 | 370.41 | - | 4.77 | - |
| Celeris | 0.662 | 0.050 | 0.492 | 0.0037 | 0.81 | 0.12 | 97.72 | -0.01 | 2.59 | 3.88 | - | 1.55 | 129 |
| Phenix | 0.587 | 0.022 | 0.483 | 0.0065 | 1.20 | 0.15 | 94.43 | -1.22 | 3.02 | 15.83 | - | 2.42 | 433 |
| Servalcat | 0.644 | 0.062 | 0.493 | 0.0167 | 1.87 | 4.81 | 79.25 | -6.40 | 18.55 | 27.30 | - | 3.60 | 137 |

**n, half maps** (40 entries; failures Celeris 0, Phenix 3, Servalcat 4)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.457 | - | 0.397 | 0.2162 | 13.37 | 6.88 | 76.92 | -6.27 | 14.84 | 303.14 | - | 4.60 | - |
| Celeris | 0.677 | 0.050 | 0.516 | 0.0042 | 0.81 | 0.07 | 97.95 | 0.03 | 0.77 | 3.90 | - | 1.24 | 111 |
| Phenix | 0.605 | 0.023 | 0.495 | 0.0042 | 0.90 | 0.03 | 95.66 | -0.65 | 2.11 | 10.33 | - | 2.06 | 461 |
| Servalcat | 0.672 | 0.063 | 0.514 | 0.0157 | 1.85 | 4.96 | 80.39 | -6.29 | 13.84 | 18.20 | - | 3.35 | 105 |

**af, half maps** (33 entries; failures Celeris 0, Phenix 1, Servalcat 0)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.392 | - | 0.320 | 0.0137 | 1.70 | 0.14 | 97.88 | -0.03 | 0.23 | 16.07 | - | 1.86 | - |
| Celeris | 0.657 | 0.050 | 0.475 | 0.0040 | 0.79 | 0.03 | 98.49 | 0.49 | 1.07 | 4.01 | - | 1.23 | 132 |
| Phenix | 0.553 | 0.019 | 0.395 | 0.0042 | 0.78 | 0.01 | 97.15 | 0.63 | 1.66 | 10.85 | - | 1.80 | 414 |
| Servalcat | 0.639 | 0.056 | 0.452 | 0.0136 | 1.65 | 2.63 | 86.17 | -5.89 | 11.25 | 14.98 | - | 3.15 | 114 |

**p, primary map** (40 entries)

| | cc_mask_full | q_full | emringer | bond | angle | rama_out | rot_out | clash | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.617 | 0.410 | 0.62 | 0.2167 | 13.37 | 6.88 | 18.62 | 370.41 | 4.77 | - |
| Celeris | 0.872 | 0.560 | 2.40 | 0.0037 | 0.81 | 0.14 | 2.04 | 3.22 | 1.41 | 122 |
| Phenix | 0.811 | 0.562 | 1.65 | 0.0063 | 1.23 | 0.16 | 2.93 | 13.31 | 2.33 | 446 |
| Servalcat | 0.775 | 0.592 | 1.73 | 0.0152 | 2.00 | 5.26 | 18.48 | 32.66 | 3.66 | 134 |

### Paired differences, every metric (half maps)

**p**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.057 (+0.045 to +0.067; 35 higher, 0 lower of 35) | -0.010 (-0.028 to +0.004; 11 higher, 19 lower of 34) | +0.067 (+0.047 to +0.089; 32 higher, 0 lower of 32) |
| free_cc_mask | +0.065 (+0.056 to +0.079; 36 higher, 0 lower of 36) | +0.035 (+0.029 to +0.047; 35 higher, 0 lower of 35) | +0.026 (+0.021 to +0.033; 29 higher, 2 lower of 33) |
| free_q | +0.012 (+0.008 to +0.016; 30 higher, 6 lower of 36) | -0.014 (-0.020 to -0.005; 7 higher, 28 lower of 35) | +0.025 (+0.020 to +0.030; 31 higher, 2 lower of 33) |
| work_minus_free | +0.028 (+0.020 to +0.033; 35 higher, 0 lower of 35) | -0.013 (-0.017 to -0.008; 4 higher, 30 lower of 34) | +0.040 (+0.036 to +0.044; 32 higher, 0 lower of 32) |
| cc_mask_full | +0.110 (+0.096 to +0.128; 35 higher, 0 lower of 36) | +0.041 (+0.025 to +0.050; 31 higher, 1 lower of 35) | +0.065 (+0.060 to +0.076; 33 higher, 0 lower of 33) |
| q_full | +0.011 (+0.007 to +0.017; 31 higher, 5 lower of 36) | -0.035 (-0.044 to -0.028; 0 higher, 35 lower of 35) | +0.046 (+0.040 to +0.052; 33 higher, 0 lower of 33) |
| molprobity | -0.91 (-0.99 to -0.73; 0 higher, 36 lower of 36) | -1.95 (-2.12 to -1.87; 0 higher, 36 lower of 36) | +1.13 (+1.03 to +1.22; 33 higher, 0 lower of 33) |
| clash | -11.38 (-13.05 to -9.02; 0 higher, 36 lower of 36) | -23.10 (-26.61 to -20.68; 0 higher, 36 lower of 36) | +11.16 (+8.97 to +12.97; 30 higher, 3 lower of 33) |
| rama_out | +0.02 (-0.05 to +0.09; 18 higher, 15 lower of 36) | -4.67 (-5.75 to -3.19; 0 higher, 36 lower of 36) | +4.20 (+3.48 to +5.75; 33 higher, 0 lower of 33) |
| rama_z | +1.30 (+1.03 to +1.54; 35 higher, 1 lower of 36) | +6.03 (+5.36 to +6.34; 36 higher, 0 lower of 36) | -4.75 (-5.55 to -3.85; 0 higher, 33 lower of 33) |
| rot_out | -0.53 (-1.13 to -0.08; 12 higher, 24 lower of 36) | -15.70 (-16.62 to -13.93; 0 higher, 36 lower of 36) | +14.71 (+13.93 to +16.18; 33 higher, 0 lower of 33) |
| cbeta | -3.00 (-4.25 to -1.00; 4 higher, 29 lower of 36) | -14.00 (-17.00 to -10.50; 0 higher, 36 lower of 36) | +10.50 (+8.50 to +14.00; 33 higher, 0 lower of 33) |
| cablam_out | no pair | no pair | no pair |
| bond | -0.0028 (-0.0037 to -0.0018; 1 higher, 35 lower of 36) | -0.0131 (-0.0146 to -0.0105; 1 higher, 35 lower of 36) | +0.0091 (+0.0078 to +0.0115; 32 higher, 1 lower of 33) |
| angle | -0.40 (-0.47 to -0.34; 2 higher, 33 lower of 36) | -1.06 (-1.12 to -1.01; 0 higher, 36 lower of 36) | +0.69 (+0.62 to +0.76; 33 higher, 0 lower of 33) |
| ca_rmsd | -0.08 (-0.12 to -0.05; 5 higher, 31 lower of 36) | -0.03 (-0.06 to +0.04; 16 higher, 20 lower of 36) | -0.10 (-0.15 to -0.04; 8 higher, 25 lower of 33) |
| ca_within1 | +0.040 (+0.032 to +0.051; 30 higher, 6 lower of 36) | +0.006 (-0.013 to +0.013; 22 higher, 14 lower of 36) | +0.048 (+0.028 to +0.061; 26 higher, 7 lower of 33) |
| chi1_same | +0.057 (+0.046 to +0.068; 36 higher, 0 lower of 36) | +0.065 (+0.057 to +0.078; 35 higher, 1 lower of 36) | -0.013 (-0.022 to -0.001; 11 higher, 22 lower of 33) |
| scrambled_recovered_of_all | -0.151 (-0.190 to -0.119; 0 higher, 36 lower of 36) | +0.250 (+0.227 to +0.291; 36 higher, 0 lower of 36) | -0.431 (-0.464 to -0.380; 0 higher, 33 lower of 33) |
| seconds | -280.02 (-380.17 to -186.55; 1 higher, 35 lower of 36) | +12.07 (-37.95 to +29.85; 21 higher, 15 lower of 36) | -237.90 (-366.93 to -197.75; 0 higher, 33 lower of 33) |

**n**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.047 (+0.043 to +0.059; 35 higher, 0 lower of 36) | -0.014 (-0.033 to -0.002; 4 higher, 21 lower of 34) | +0.060 (+0.044 to +0.095; 33 higher, 0 lower of 33) |
| free_cc_mask | +0.054 (+0.045 to +0.073; 37 higher, 0 lower of 37) | +0.025 (+0.021 to +0.037; 31 higher, 0 lower of 35) | +0.025 (+0.021 to +0.034; 32 higher, 2 lower of 34) |
| free_q | +0.012 (+0.010 to +0.015; 33 higher, 4 lower of 37) | -0.011 (-0.016 to -0.007; 5 higher, 30 lower of 35) | +0.023 (+0.018 to +0.025; 32 higher, 2 lower of 34) |
| work_minus_free | +0.027 (+0.021 to +0.034; 36 higher, 0 lower of 36) | -0.013 (-0.016 to -0.008; 4 higher, 30 lower of 34) | +0.041 (+0.038 to +0.046; 33 higher, 0 lower of 33) |
| cc_mask_full | +0.099 (+0.093 to +0.121; 36 higher, 0 lower of 37) | +0.030 (+0.023 to +0.053; 30 higher, 3 lower of 35) | +0.060 (+0.053 to +0.069; 34 higher, 0 lower of 34) |
| q_full | +0.013 (+0.008 to +0.018; 32 higher, 5 lower of 37) | -0.029 (-0.037 to -0.025; 0 higher, 35 lower of 35) | +0.041 (+0.035 to +0.046; 34 higher, 0 lower of 34) |
| molprobity | -0.76 (-0.86 to -0.62; 0 higher, 37 lower of 37) | -1.96 (-2.17 to -1.86; 0 higher, 36 lower of 36) | +1.24 (+1.01 to +1.46; 34 higher, 0 lower of 34) |
| clash | -7.31 (-8.67 to -5.25; 0 higher, 37 lower of 37) | -14.01 (-16.66 to -11.97; 0 higher, 36 lower of 36) | +7.42 (+4.05 to +9.97; 31 higher, 3 lower of 34) |
| rama_out | +0.04 (+0.00 to +0.05; 21 higher, 8 lower of 37) | -4.59 (-5.39 to -3.06; 0 higher, 36 lower of 36) | +4.71 (+3.11 to +5.45; 34 higher, 0 lower of 34) |
| rama_z | +0.84 (+0.53 to +1.21; 29 higher, 8 lower of 37) | +6.07 (+5.69 to +6.26; 36 higher, 0 lower of 36) | -4.98 (-6.26 to -4.25; 0 higher, 34 lower of 34) |
| rot_out | -1.39 (-1.61 to -0.92; 3 higher, 34 lower of 37) | -12.73 (-13.93 to -9.99; 0 higher, 36 lower of 36) | +11.27 (+8.93 to +13.10; 34 higher, 0 lower of 34) |
| cbeta | +0.00 (+0.00 to +0.00; 6 higher, 7 lower of 37) | -8.50 (-11.00 to -7.00; 0 higher, 36 lower of 36) | +8.50 (+7.00 to +12.50; 34 higher, 0 lower of 34) |
| cablam_out | no pair | no pair | no pair |
| bond | +0.0001 (-0.0003 to +0.0004; 21 higher, 16 lower of 37) | -0.0109 (-0.0129 to -0.0087; 1 higher, 35 lower of 36) | +0.0111 (+0.0093 to +0.0124; 34 higher, 0 lower of 34) |
| angle | -0.07 (-0.10 to -0.01; 11 higher, 25 lower of 37) | -1.05 (-1.12 to -0.99; 0 higher, 36 lower of 36) | +1.01 (+0.93 to +1.08; 34 higher, 0 lower of 34) |
| ca_rmsd | -0.05 (-0.09 to -0.02; 8 higher, 29 lower of 37) | -0.03 (-0.08 to +0.05; 15 higher, 21 lower of 36) | -0.04 (-0.09 to +0.03; 13 higher, 21 lower of 34) |
| ca_within1 | +0.020 (+0.007 to +0.035; 29 higher, 7 lower of 37) | +0.010 (+0.001 to +0.017; 25 higher, 11 lower of 36) | +0.011 (+0.002 to +0.028; 24 higher, 10 lower of 34) |
| chi1_same | +0.108 (+0.101 to +0.136; 37 higher, 0 lower of 37) | +0.031 (+0.014 to +0.043; 30 higher, 6 lower of 36) | +0.096 (+0.075 to +0.102; 33 higher, 1 lower of 34) |
| scrambled_recovered_of_all | no pair | no pair | no pair |
| seconds | -324.70 (-386.50 to -241.20; 2 higher, 35 lower of 37) | +3.52 (-13.90 to +36.90; 18 higher, 18 lower of 36) | -288.43 (-357.80 to -238.10; 0 higher, 34 lower of 34) |

**af**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.074 (+0.063 to +0.104; 32 higher, 0 lower of 32) | +0.004 (-0.012 to +0.012; 16 higher, 13 lower of 33) | +0.089 (+0.051 to +0.105; 32 higher, 0 lower of 32) |
| free_cc_mask | +0.104 (+0.078 to +0.146; 32 higher, 0 lower of 32) | +0.047 (+0.032 to +0.092; 32 higher, 0 lower of 33) | +0.042 (+0.027 to +0.051; 28 higher, 3 lower of 32) |
| free_q | +0.024 (+0.016 to +0.046; 30 higher, 2 lower of 32) | -0.006 (-0.010 to +0.002; 15 higher, 18 lower of 33) | +0.030 (+0.021 to +0.047; 30 higher, 2 lower of 32) |
| work_minus_free | +0.027 (+0.022 to +0.037; 32 higher, 0 lower of 32) | -0.010 (-0.012 to -0.004; 6 higher, 27 lower of 33) | +0.039 (+0.029 to +0.042; 31 higher, 1 lower of 32) |
| cc_mask_full | +0.147 (+0.109 to +0.192; 32 higher, 0 lower of 32) | +0.055 (+0.031 to +0.070; 32 higher, 1 lower of 33) | +0.079 (+0.067 to +0.097; 31 higher, 1 lower of 32) |
| q_full | +0.027 (+0.018 to +0.060; 27 higher, 5 lower of 32) | -0.022 (-0.027 to -0.012; 9 higher, 24 lower of 33) | +0.056 (+0.040 to +0.066; 31 higher, 1 lower of 32) |
| molprobity | -0.64 (-0.73 to -0.47; 0 higher, 32 lower of 32) | -1.81 (-1.91 to -1.67; 0 higher, 33 lower of 33) | +1.28 (+1.10 to +1.45; 31 higher, 1 lower of 32) |
| clash | -6.66 (-10.77 to -5.78; 0 higher, 32 lower of 32) | -10.62 (-12.88 to -8.70; 1 higher, 32 lower of 33) | +3.83 (+1.75 to +5.62; 23 higher, 9 lower of 32) |
| rama_out | +0.00 (+0.00 to +0.00; 10 higher, 10 lower of 32) | -2.39 (-3.09 to -2.00; 0 higher, 33 lower of 33) | +2.25 (+1.95 to +3.13; 32 higher, 0 lower of 32) |
| rama_z | +0.08 (-0.39 to +0.36; 17 higher, 15 lower of 32) | +6.08 (+5.93 to +6.27; 33 higher, 0 lower of 33) | -6.29 (-7.03 to -5.36; 0 higher, 32 lower of 32) |
| rot_out | -0.32 (-0.92 to +0.05; 11 higher, 21 lower of 32) | -9.79 (-11.97 to -8.36; 0 higher, 33 lower of 33) | +8.72 (+7.81 to +11.65; 32 higher, 0 lower of 32) |
| cbeta | +0.00 (-0.50 to +0.00; 1 higher, 11 lower of 32) | -2.50 (-4.00 to -2.00; 1 higher, 30 lower of 33) | +2.00 (+2.00 to +3.50; 24 higher, 5 lower of 32) |
| cablam_out | no pair | no pair | no pair |
| bond | -0.0001 (-0.0010 to +0.0004; 14 higher, 17 lower of 32) | -0.0095 (-0.0134 to -0.0079; 0 higher, 33 lower of 33) | +0.0085 (+0.0066 to +0.0123; 30 higher, 2 lower of 32) |
| angle | +0.02 (-0.10 to +0.06; 18 higher, 14 lower of 32) | -0.83 (-0.86 to -0.77; 0 higher, 33 lower of 33) | +0.79 (+0.65 to +0.89; 30 higher, 2 lower of 32) |
| ca_rmsd | -0.19 (-0.56 to -0.07; 4 higher, 27 lower of 32) | -0.02 (-0.19 to +0.00; 14 higher, 19 lower of 33) | -0.12 (-0.19 to -0.03; 6 higher, 26 lower of 32) |
| ca_within1 | +0.054 (+0.020 to +0.141; 30 higher, 2 lower of 32) | -0.001 (-0.010 to +0.035; 16 higher, 17 lower of 33) | +0.048 (+0.025 to +0.096; 28 higher, 4 lower of 32) |
| chi1_same | +0.038 (+0.028 to +0.060; 27 higher, 5 lower of 32) | +0.042 (+0.031 to +0.053; 31 higher, 2 lower of 33) | +0.001 (-0.013 to +0.026; 17 higher, 15 lower of 32) |
| scrambled_recovered_of_all | no pair | no pair | no pair |
| seconds | -287.00 (-363.52 to -223.28; 1 higher, 31 lower of 32) | +0.40 (-33.20 to +18.90; 17 higher, 16 lower of 33) | -260.95 (-339.35 to -213.57; 0 higher, 32 lower of 32) |

### By resolution stratum and content (free FSC, half maps; primary map: CC_mask)

| arm | group | entries | Celeris - Phenix | Celeris - Servalcat |
|---|---|---|---|---|
| half_p | 2.5-3.0 | 8 | +0.048 (+0.028 to +0.067; 8 higher, 0 lower of 8) | -0.030 (-0.039 to +0.016; 1 higher, 4 lower of 6) |
| half_p | 3.0-3.5 | 20 | +0.048 (+0.038 to +0.057; 16 higher, 0 lower of 16) | -0.000 (-0.019 to +0.010; 7 higher, 7 lower of 16) |
| half_p | 3.5-4.5 | 12 | +0.115 (+0.065 to +0.125; 11 higher, 0 lower of 11) | -0.015 (-0.030 to +0.003; 3 higher, 8 lower of 12) |
| half_p | protein only | 15 | +0.056 (+0.036 to +0.088; 13 higher, 0 lower of 13) | -0.019 (-0.035 to +0.003; 4 higher, 9 lower of 14) |
| half_p | nucleic acid | 5 | +0.084 (+0.037 to +0.164; 5 higher, 0 lower of 5) | +0.004 (-0.031 to +0.024; 2 higher, 2 lower of 5) |
| half_p | glycans | 7 | +0.071 (+0.053 to +0.148; 6 higher, 0 lower of 6) | -0.008 (-0.028 to +0.010; 2 higher, 3 lower of 5) |
| half_p | ligands | 22 | +0.059 (+0.038 to +0.067; 19 higher, 0 lower of 19) | -0.008 (-0.028 to +0.007; 5 higher, 9 lower of 17) |
| half_n | 2.5-3.0 | 8 | +0.042 (+0.033 to +0.060; 8 higher, 0 lower of 8) | -0.033 (-0.041 to -0.000; 1 higher, 5 lower of 6) |
| half_n | 3.0-3.5 | 20 | +0.043 (+0.030 to +0.047; 16 higher, 0 lower of 16) | -0.003 (-0.018 to +0.001; 2 higher, 7 lower of 16) |
| half_n | 3.5-4.5 | 12 | +0.105 (+0.059 to +0.119; 11 higher, 0 lower of 12) | -0.017 (-0.047 to -0.005; 1 higher, 9 lower of 12) |
| half_n | protein only | 15 | +0.043 (+0.033 to +0.083; 13 higher, 0 lower of 14) | -0.016 (-0.043 to -0.006; 2 higher, 10 lower of 14) |
| half_n | nucleic acid | 5 | +0.076 (+0.033 to +0.148; 5 higher, 0 lower of 5) | -0.008 (-0.039 to +0.033; 1 higher, 3 lower of 5) |
| half_n | glycans | 7 | +0.059 (+0.049 to +0.142; 6 higher, 0 lower of 6) | -0.012 (-0.043 to +0.003; 0 higher, 3 lower of 5) |
| half_n | ligands | 22 | +0.047 (+0.040 to +0.060; 19 higher, 0 lower of 19) | -0.012 (-0.034 to +0.000; 1 higher, 10 lower of 17) |
| half_af | 2.5-3.0 | 6 | +0.091 (+0.044 to +0.139; 6 higher, 0 lower of 6) | +0.008 (-0.030 to +0.037; 3 higher, 2 lower of 6) |
| half_af | 3.0-3.5 | 16 | +0.046 (+0.034 to +0.075; 15 higher, 0 lower of 15) | +0.005 (-0.018 to +0.011; 8 higher, 7 lower of 16) |
| half_af | 3.5-4.5 | 11 | +0.129 (+0.068 to +0.225; 11 higher, 0 lower of 11) | +0.003 (-0.044 to +0.034; 5 higher, 4 lower of 11) |
| half_af | protein only | 11 | +0.068 (+0.043 to +0.138; 11 higher, 0 lower of 11) | +0.002 (-0.044 to +0.034; 4 higher, 5 lower of 11) |
| half_af | nucleic acid | 4 | +0.066 (+0.025 to +0.094; 3 higher, 0 lower of 3) | -0.006 (-0.027 to +0.020; 2 higher, 2 lower of 4) |
| half_af | glycans | 6 | +0.104 (+0.040 to +0.265; 6 higher, 0 lower of 6) | +0.008 (-0.023 to +0.131; 4 higher, 2 lower of 6) |
| half_af | ligands | 19 | +0.077 (+0.041 to +0.139; 18 higher, 0 lower of 18) | +0.007 (-0.012 to +0.020; 10 higher, 7 lower of 19) |
| full_p | 2.5-3.0 | 8 | +0.064 (+0.025 to +0.089; 8 higher, 0 lower of 8) | +0.142 (+0.031 to +0.284; 6 higher, 0 lower of 6) |
| full_p | 3.0-3.5 | 20 | +0.065 (+0.052 to +0.086; 17 higher, 0 lower of 17) | +0.111 (+0.049 to +0.164; 17 higher, 0 lower of 17) |
| full_p | 3.5-4.5 | 12 | +0.122 (+0.095 to +0.202; 12 higher, 0 lower of 12) | +0.086 (+0.055 to +0.173; 11 higher, 1 lower of 12) |
| full_p | protein only | 15 | +0.097 (+0.062 to +0.136; 15 higher, 0 lower of 15) | +0.163 (+0.061 to +0.267; 14 higher, 1 lower of 15) |
| full_p | nucleic acid | 5 | +0.083 (+0.019 to +0.147; 5 higher, 0 lower of 5) | +0.111 (+0.017 to +0.233; 5 higher, 0 lower of 5) |
| full_p | glycans | 7 | +0.099 (+0.059 to +0.165; 6 higher, 0 lower of 6) | +0.097 (+0.048 to +0.183; 5 higher, 0 lower of 5) |
| full_p | ligands | 22 | +0.067 (+0.057 to +0.086; 19 higher, 0 lower of 19) | +0.070 (+0.049 to +0.152; 17 higher, 0 lower of 17) |

### Against the deposited models (full-map models from p; local tools)

| metric | Celeris - deposited | Phenix - deposited | Servalcat - deposited | local tools - published report (deposited) |
|---|---|---|---|---|
| clash | -2.77 (-4.51 to -1.85; 5 higher, 35 lower of 40) | +6.20 (+4.04 to +8.83; 35 higher, 2 lower of 37) | +24.11 (+20.68 to +27.98; 35 higher, 1 lower of 36) | -0.06 (-0.08 to -0.01; 7 higher, 26 lower of 40) |
| rama_out | +0.06 (+0.00 to +0.12; 24 higher, 3 lower of 40) | +0.11 (+0.09 to +0.17; 26 higher, 4 lower of 37) | +4.96 (+3.22 to +6.04; 36 higher, 0 lower of 36) | +0.00 (+0.00 to +0.00; 0 higher, 2 lower of 40) |
| rot_out | +1.85 (+1.39 to +1.98; 39 higher, 1 lower of 40) | +2.43 (+1.99 to +2.85; 33 higher, 3 lower of 37) | +17.57 (+16.62 to +18.77; 36 higher, 0 lower of 36) | +0.00 (+0.00 to +0.00; 1 higher, 0 lower of 40) |
| molprobity | -0.18 (-0.28 to -0.07; 11 higher, 29 lower of 40) | +0.69 (+0.50 to +0.86; 36 higher, 1 lower of 37) | +1.96 (+1.78 to +2.20; 36 higher, 0 lower of 36) | - |
| q_full | -0.018 (-0.028 to -0.009; 7 higher, 32 lower of 39) | -0.023 (-0.037 to -0.011; 3 higher, 34 lower of 37) | +0.007 (-0.002 to +0.017; 22 higher, 13 lower of 35) | +0.101 (+0.095 to +0.103; 39 higher, 0 lower of 39) |
| emringer | -0.18 (-0.47 to +0.05; 15 higher, 24 lower of 39) | -0.76 (-1.03 to -0.29; 4 higher, 33 lower of 37) | -0.69 (-0.93 to -0.51; 3 higher, 32 lower of 35) | - |
| cc_mask_full | +0.066 (+0.057 to +0.087; 38 higher, 1 lower of 39) | -0.008 (-0.025 to +0.005; 14 higher, 23 lower of 37) | -0.006 (-0.053 to +0.025; 17 higher, 18 lower of 35) | - |
| d_fsc_model_05 | -0.02 (-0.07 to -0.00; 13 higher, 25 lower of 38) | +0.03 (+0.00 to +0.05; 23 higher, 10 lower of 36) | -0.07 (-0.14 to -0.04; 7 higher, 27 lower of 34) | - |
| rama_z | +0.39 (-0.36 to +1.33; 24 higher, 16 lower of 40) | -0.50 (-1.30 to +0.15; 16 higher, 21 lower of 37) | -4.89 (-5.79 to -3.34; 0 higher, 36 lower of 36) | - |
| bond | -0.0018 (-0.0027 to -0.0010; 6 higher, 33 lower of 40) | +0.0005 (-0.0019 to +0.0034; 20 higher, 17 lower of 37) | +0.0086 (+0.0072 to +0.0109; 36 higher, 0 lower of 36) | - |
| angle | -0.22 (-0.27 to -0.17; 1 higher, 38 lower of 40) | +0.10 (-0.06 to +0.31; 22 higher, 15 lower of 37) | +0.94 (+0.80 to +1.02; 36 higher, 0 lower of 36) | - |

### Failures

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

### Free-half control (Celeris, h1 from p; half map 2 replaced by noise, and an unchanged repeat)

| case | noise run: largest / rms displacement (A) | repeat: largest / rms (A) |
|---|---|---|
| C01 | 1.530 / 0.0331 | 1.530 / 0.0331 |
| C02 | 4.886 / 0.1219 | 6.229 / 0.1537 |
| C03 | 3.104 / 0.0864 | 4.969 / 0.1421 |

### Secondary: free FSC against geometry (12 entries, start p, half maps)

Entries: C01, C02, C03, C04, C06, C08, C10, C13, C14, C18, C19, C21. Geometry-matched Servalcat point (closest median rms bonds to Celeris's default): Servalcat w x 0.2.

| point | failed | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0 | 0.668 | 0.039 | 0.474 | 0.0037 | 0.81 | 0.20 | -0.17 | 2.63 | 4.32 | - | 1.64 | 126 |
| Celeris L1 | 0 | 0.669 | 0.041 | 0.489 | 0.0053 | 0.98 | 0.70 | -2.21 | 3.53 | 5.80 | - | 2.12 | 150 |
| Celeris L2 | 0 | 0.654 | 0.042 | 0.485 | 0.0062 | 1.08 | 1.26 | -3.39 | 3.31 | 5.69 | - | 2.20 | 208 |
| Servalcat | 0 | 0.656 | 0.056 | 0.497 | 0.0135 | 1.83 | 5.56 | -6.19 | 17.90 | 32.93 | - | 3.62 | 183 |
| Servalcat w x 0.5 | 0 | 0.644 | 0.045 | 0.485 | 0.0114 | 1.46 | 3.23 | -6.07 | 11.46 | 14.20 | - | 3.15 | 106 |
| Servalcat w x 0.2 | 0 | 0.603 | 0.030 | 0.462 | 0.0080 | 1.27 | 2.56 | -6.27 | 6.12 | 5.11 | - | 2.55 | 101 |
| Servalcat w x 0.05 | 0 | 0.485 | 0.016 | 0.370 | 0.0081 | 1.21 | 2.54 | -6.51 | 3.46 | 2.11 | - | 2.08 | 104 |
| Phenix | 1 | 0.553 | 0.019 | 0.469 | 0.0063 | 1.24 | 0.21 | -2.07 | 3.94 | 17.23 | - | 2.56 | 454 |

| point | free FSC - Celeris default | free FSC - Servalcat default | bonds - Celeris default | clashscore - Celeris default |
|---|---|---|---|---|
| Celeris | - | -0.018 (-0.033 to +0.005; 3 higher, 7 lower of 12) | - | - |
| Celeris L1 | +0.004 (+0.000 to +0.007; 5 higher, 2 lower of 12) | -0.009 (-0.035 to +0.009; 5 higher, 6 lower of 12) | +0.0016 (+0.0009 to +0.0023; 11 higher, 0 lower of 12) | +1.5 (+0.9 to +1.8; 12 higher, 0 lower of 12) |
| Celeris L2 | -0.004 (-0.013 to +0.004; 2 higher, 6 lower of 12) | -0.020 (-0.043 to -0.001; 2 higher, 8 lower of 12) | +0.0023 (+0.0016 to +0.0041; 12 higher, 0 lower of 12) | +1.0 (+0.8 to +1.7; 11 higher, 1 lower of 12) |
| Servalcat | +0.018 (-0.005 to +0.033; 7 higher, 3 lower of 12) | - | +0.0097 (+0.0073 to +0.0150; 12 higher, 0 lower of 12) | +28.4 (+23.1 to +30.6; 12 higher, 0 lower of 12) |
| Servalcat w x 0.5 | -0.007 (-0.025 to +0.013; 5 higher, 6 lower of 12) | -0.021 (-0.025 to -0.013; 0 higher, 11 lower of 12) | +0.0077 (+0.0050 to +0.0106; 12 higher, 0 lower of 12) | +8.3 (+7.6 to +12.6; 12 higher, 0 lower of 12) |
| Servalcat w x 0.2 | -0.051 (-0.066 to -0.031; 0 higher, 12 lower of 12) | -0.062 (-0.085 to -0.044; 0 higher, 12 lower of 12) | +0.0046 (+0.0038 to +0.0086; 12 higher, 0 lower of 12) | +0.8 (-1.7 to +2.2; 7 higher, 5 lower of 12) |
| Servalcat w x 0.05 | -0.151 (-0.201 to -0.115; 0 higher, 12 lower of 12) | -0.164 (-0.228 to -0.128; 0 higher, 12 lower of 12) | +0.0044 (+0.0039 to +0.0065; 12 higher, 0 lower of 12) | -2.2 (-4.0 to -0.8; 1 higher, 11 lower of 12) |
| Phenix | -0.067 (-0.125 to -0.044; 0 higher, 11 lower of 11) | -0.095 (-0.120 to -0.052; 0 higher, 11 lower of 11) | +0.0024 (+0.0013 to +0.0048; 11 higher, 0 lower of 11) | +13.8 (+12.0 to +15.9; 11 higher, 0 lower of 11) |

### Entries

| case | EMDB | PDB | resolution (A) | atoms | box | content | free FSC p: start / Celeris / Phenix / Servalcat |
|---|---|---|---|---|---|---|---|
| C01 | EMD-13200 | 7P5J | 4.0 | 6250 | 220 | glycans, ligands | 0.417 / 0.525 / 0.451 / 0.553 |
| C02 | EMD-4983 | 6RQJ | 3.5 | 14971 | 288 | glycans | 0.480 / 0.694 / 0.568 / 0.685 |
| C03 | EMD-34095 | 7YTY | 3.5 | 7608 | 384 | protein only | 0.470 / 0.699 / 0.581 / 0.701 |
| C04 | EMD-34746 | 8HGS | 3.81 | 10080 | 384 | glycans, ligands | 0.376 / 0.688 / 0.518 / 0.678 |
| C05 | EMD-33169 | 7XF5 | 3.9 | 9640 | 256 | protein only | 0.372 / 0.564 / 0.448 / 0.618 |
| C06 | EMD-16120 | 8BMP | 3.2 | 7794 | 256 | ligands | 0.493 / 0.674 / 0.626 / 0.672 |
| C07 | EMD-28552 | 8ERC | 3.7 | 3510 | 240 | protein only | 0.309 / 0.551 / FAILED / 0.581 |
| C08 | EMD-35145 | 8I38 | 2.9 | 8122 | 280 | protein only | 0.327 / 0.562 / 0.526 / 0.601 |
| C09 | EMD-27494 | 8DL0 | 4.1 | 10377 | 256 | protein only | 0.308 / 0.338 / 0.317 / 0.369 |
| C10 | EMD-22642 | 7K24 | 2.9 | 13750 | 300 | protein only | 0.435 / 0.671 / 0.645 / 0.709 |
| C11 | EMD-23019 | 7KSL | 3.5 | 18306 | 160 | ligands | 0.515 / 0.738 / 0.604 / 0.748 |
| C12 | EMD-17152 | 8OSG | 3.8 | 14536 | 288 | ligands | 0.447 / 0.577 / 0.513 / 0.588 |
| C13 | EMD-35631 | 8IP4 | 2.7 | 12933 | 260 | ligands | 0.350 / 0.667 / 0.602 / 0.639 |
| C14 | EMD-14582 | 7ZAY | 2.8 | 9339 | 320 | glycans, ligands | 0.312 / 0.535 / 0.467 / 0.562 |
| C15 | EMD-25524 | 7SYF | 4.2 | 11108 | 156 | protein only | 0.331 / 0.520 / 0.405 / 0.539 |
| C16 | EMD-42435 | 8UOP | 3.8 | 6644 | 214 | protein only | 0.069 / 0.171 / 0.083 / 0.099 |
| C17 | EMD-15635 | 8AT6 | 3.7 | 12583 | 320 | protein only | 0.407 / 0.589 / 0.524 / 0.633 |
| C18 | EMD-17581 | 8PB9 | 3.3 | 12265 | 200 | ligands | 0.397 / 0.669 / FAILED / 0.729 |
| C19 | EMD-29040 | 8FF5 | 3.13 | 27124 | 256 | nucleic acid | 0.318 / 0.526 / 0.362 / 0.554 |
| C20 | EMD-28793 | 8F1C | 2.92 | 12932 | 288 | ligands | 0.439 / 0.706 / 0.678 / FAILED |
| C21 | EMD-30400 | 7CM3 | 3.1 | 12418 | 240 | glycans, ligands | 0.359 / 0.598 / 0.553 / 0.606 |
| C22 | EMD-29605 | 8FZ7 | 2.88 | 16971 | 256 | ligands | 0.431 / 0.736 / 0.678 / FAILED |
| C23 | EMD-22263 | 6XMT | 3.3 | 8324 | 256 | ligands | 0.450 / 0.664 / 0.626 / 0.655 |
| C24 | EMD-36120 | 8J9Z | 3.13 | 12154 | 300 | protein only | 0.513 / 0.707 / 0.649 / 0.700 |
| C25 | EMD-16197 | 8BR2 | 2.9 | 15574 | 204 | nucleic acid, ligands | 0.514 / 0.746 / 0.641 / 0.777 |
| C26 | EMD-15614 | 8ASD | 2.6 | 15531 | 320 | nucleic acid, ligands | 0.407 / 0.658 / 0.621 / 0.654 |
| C27 | EMD-22330 | 7JGS | 3.2 | 21743 | 300 | nucleic acid, ligands | 0.439 / 0.659 / 0.575 / 0.651 |
| C28 | EMD-14050 | 7QKS | 3.1 | 9339 | 288 | ligands | 0.448 / 0.684 / 0.638 / 0.686 |
| C29 | EMD-35076 | 8HXC | 3.12 | 17374 | 320 | protein only | - / - / - / - |
| C30 | EMD-16332 | 8BYS | 3.28 | 7406 | 300 | protein only | 0.471 / 0.662 / 0.616 / 0.649 |
| C31 | EMD-15293 | 8AA4 | 3.1 | 13616 | 360 | protein only | 0.500 / 0.730 / 0.674 / 0.716 |
| C32 | EMD-12882 | 7OGK | 3.4 | 14731 | 240 | nucleic acid | 0.456 / 0.644 / 0.587 / 0.620 |
| C33 | EMD-991 | 6LVE | 3.1 | 27696 | 320 | protein only | 0.471 / 0.703 / 0.652 / 0.722 |
| C34 | EMD-13467 | 7PKB | 3.2 | 8175 | 360 | ligands | 0.511 / 0.736 / 0.702 / 0.779 |
| C35 | EMD-15045 | 8A02 | 3.2 | 5511 | 200 | protein only | 0.424 / 0.606 / 0.582 / 0.622 |
| C36 | EMD-29028 | 8FEI | 3.0 | 5189 | 320 | ligands | 0.386 / 0.572 / 0.560 / 0.601 |
| C37 | EMD-24968 | 7SB3 | 3.3 | 29451 | 340 | glycans, ligands | 0.431 / 0.706 / 0.644 / FAILED |
| C38 | EMD-26978 | 8CT2 | 3.1 | 7464 | 344 | ligands | 0.465 / 0.653 / 0.618 / 0.638 |
| C39 | EMD-13290 | 7PBD | 3.04 | 14822 | 320 | glycans, ligands | 0.397 / 0.662 / FAILED / FAILED |
| C40 | EMD-94 | 6GYO | 3.4 | 17540 | 220 | ligands | - / - / FAILED / - |

