# RefineModel with the continuous map weight on the second blind set (entries seen): rerun of the Celeris arms

**Label: blind set 2, Celeris arms rerun with RefineModel's continuous map weight (entries seen).** This is not a blind
result. It repeats the Celeris arms of `records/benchmarks/blind-refinemodel-2.md` (protocol
`<development docs>/blind-refinemodel-protocol-2.md`, 40 entries C01 - C40) with one change, RefineModel's map weight chosen
continuously from its weight trials (`records/benchmarks/refinemodel-weight-continuous.md`; developed on the development
entries only, nothing tuned on these entries). The registered record stays the benchmark's result; this page reports the
rerun beside it in the same format.

Data: `records/data/blind-refinemodel-2-wc.json` (same fields as `records/data/blind-refinemodel-2.json`; `rerun_commit`,
`label` and `run_notes` say what changed). Harness: `scripts/blind_refinemodel2.py` (commands celeris, score, analyze2,
control), tables below by `scripts/blind_refinemodel2_record.py`. Figure: `records/figures/blind-refinemodel-2-wc/tradeoff.svg`.

## What was run

- **Same as the registered run:** entries, starts (p, n, af), maps, the job route (`ImportMap`, then `RefineModel` with
  only `model`, `resolution_a` and `use_half` set; L1 / L2 of the secondary comparison with their two settings), the scorer
  (the first blind run's code `cec21658c` and Phenix 2.1-6048 tools), the statistics and the free-half control (C01 - C03).
- **Changed:** Celeris at `ab3e781768196af66a8dfeef9617c491310517fc` (0.4.4 + the continuous map weight in the form that
  ships), every other RefineModel default unchanged; settings read back from each job.json (`rama_weight` 4.0,
  `target_angles_deg` 0.7, `target_bonds_a` 0.01, `adp_atom` 30 on 266 of 266 jobs). Runs: 266 primary, 24 L1, 24 L2,
  3 + 3 control, 0 failed. GPUs: RTX A6000 (266 primary and the control), RTX PRO 4500 Blackwell (24 L1, 24 L2); run times
  are descriptive and not comparable with the registered run's cards.
- **Reused, not rerun:** every Phenix and Servalcat model (all weights), their scores and failures, the start and
  deposited-model scores and the wwPDB numbers.
- **Scoring:** every model by the first blind run's scorer; 80 of the 266 primary models were scored on a second machine
  with the same scorer code and Phenix build (one model scored on both machines gave identical values).
- **Free-half control:** first run, noise run and repeat on the same GPU model. Free FSC first / noise run / repeat:
  C01 0.5240 / 0.5242 / 0.5248, C02 0.6940 / 0.6942 / 0.6942, C03 0.6927 / 0.6906 / 0.6926: the noise run scores no
  higher than the repeat on any case (C02 equal).

## Against the registered run and the earlier rerun

This rerun replaces an earlier rerun of the same arms at `62f1d6144` (an earlier form of the continuous weight). Free FSC,
Celeris - comparator (median of paired differences over entries both finished; registered / earlier rerun / this rerun):
against Phenix p +0.057 / +0.056 / +0.057, n +0.047 / +0.047 / +0.047, af +0.074 / +0.072 / +0.072; against Servalcat
p -0.010 / -0.011 / -0.011, n -0.014 / -0.013 / -0.013, af +0.004 / +0.004 / +0.004. Every claim keeps its reading in all
three (claim 4 n FAILS in all three).

The map weight differs from the earlier rerun on 85 of 266 primary runs (38 higher, 47 lower). Celeris arm, this rerun -
earlier rerun, per entry (median of paired differences, 95 % interval from 10,000 bootstrap resamples, seed 20261220;
entries higher / lower / equal at the shown rounding):

| arm | metric | earlier rerun (median) | this rerun (median) | this - earlier (median, 95 %) | higher / lower / equal of n |
|---|---|---|---|---|---|
| half_p | free_fsc | 0.661 | 0.660 | +0.000 (-0.000 to +0.000) | 10 / 12 / 16 of 38 |
| half_p | work_minus_free | 0.049 | 0.050 | +0.000 (-0.000 to +0.000) | 5 / 9 / 24 of 38 |
| half_p | cc_mask_full | 0.826 | 0.825 | +0.000 (-0.000 to +0.000) | 11 / 9 / 19 of 39 |
| half_p | molprobity | 1.54 | 1.54 | -0.00 (-0.02 to +0.01) | 15 / 18 / 7 of 40 |
| half_p | clash | 3.9 | 3.9 | -0.0 (-0.1 to +0.0) | 14 / 17 / 9 of 40 |
| half_p | rama_z | 0.00 | -0.02 | +0.01 (-0.01 to +0.03) | 22 / 16 / 2 of 40 |
| half_n | free_fsc | 0.677 | 0.677 | -0.000 (-0.000 to +0.000) | 6 / 10 / 22 of 38 |
| half_n | work_minus_free | 0.050 | 0.050 | -0.000 (-0.000 to +0.000) | 2 / 8 / 28 of 38 |
| half_n | cc_mask_full | 0.844 | 0.841 | -0.000 (-0.000 to +0.000) | 3 / 8 / 28 of 39 |
| half_n | molprobity | 1.23 | 1.23 | +0.00 (-0.01 to +0.01) | 17 / 14 / 9 of 40 |
| half_n | clash | 3.5 | 3.3 | -0.0 (-0.1 to +0.1) | 14 / 15 / 11 of 40 |
| half_n | rama_z | 0.08 | 0.05 | +0.01 (-0.01 to +0.02) | 21 / 16 / 3 of 40 |
| half_af | free_fsc | 0.657 | 0.657 | -0.000 (-0.000 to +0.000) | 4 / 9 / 20 of 33 |
| half_af | work_minus_free | 0.050 | 0.049 | -0.000 (-0.001 to +0.000) | 3 / 12 / 18 of 33 |
| half_af | cc_mask_full | 0.830 | 0.830 | -0.000 (-0.000 to +0.000) | 6 / 10 / 17 of 33 |
| half_af | molprobity | 1.23 | 1.22 | -0.01 (-0.03 to +0.02) | 13 / 18 / 2 of 33 |
| half_af | clash | 3.8 | 3.6 | -0.1 (-0.4 to +0.0) | 11 / 17 / 5 of 33 |
| half_af | rama_z | 0.48 | 0.67 | +0.05 (+0.03 to +0.19) | 25 / 7 / 1 of 33 |
| full_p | cc_mask_full | 0.872 | 0.873 | +0.000 (-0.000 to +0.001) | 14 / 7 / 18 of 39 |
| full_p | molprobity | 1.38 | 1.41 | +0.00 (-0.01 to +0.01) | 16 / 19 / 5 of 40 |
| full_p | clash | 3.1 | 3.1 | +0.0 (-0.1 to +0.0) | 14 / 14 / 12 of 40 |
| full_p | rama_z | -0.12 | -0.23 | -0.03 (-0.06 to -0.01) | 11 / 27 / 2 of 40 |

The two reruns ran on different GPU models (earlier rerun: RTX PRO 4000 Blackwell for the primary runs), and a run
repeated on the same GPU model also changes (the control's repeat below), so these differences include run-to-run
variation as well as the weight.

## Preprint text this rerun changes

Numbers of the preprint (main text, Fig. 4h, Supplementary Note 5 and its figure) quoted from the registered run's
Celeris arms, and their values here. Claim readings are unchanged (claim 4 still FAILS from n only).

- Free FSC against Phenix: af +0.074 -> +0.072; intervals p (+0.045 to +0.067) -> (+0.045 to +0.068), n (+0.043 to
  +0.059) -> (+0.042 to +0.061); p +0.057 and n +0.047 and the counts unchanged. MolProbity lower by 0.91, 0.76, 0.64 ->
  0.94, 0.79, 0.68.
- Against Servalcat: p -0.010 (-0.028 to +0.004) -> -0.011 (-0.027 to +0.004); n -0.014 (-0.033 to -0.002) -> -0.013
  (-0.037 to -0.002); af +0.004 (-0.012 to +0.012) -> +0.004 (-0.013 to +0.012). "Within a median of 0.014 of
  Servalcat" -> 0.013.
- Geometry from p (Celeris): Ramachandran outliers 0.12 -> 0.15 %, rotamer outliers 2.6 -> 2.5 %; bonds 0.0037 A and
  clashscore 3.9 unchanged. The Celeris model at 0.044 A (C38, S-palmitoyl cysteines) is now at 0.0037 A; the largest
  Celeris bond r.m.s.d. from p is 0.0085 A, so the caption's sentence about it no longer applies.
- Against the deposited models (full map, p): clashscore -2.8 (lower on 35 of 40) -> -3.3 (37 of 40); rotamer outliers
  +1.9 (higher on 39 of 40) -> +1.8 (38 of 40); Q-score -0.018 -> -0.019.
- Free-half control: the noise run's free FSC is within 0.0021 of the first run (was 0.0015); on C03 the noise run
  moved further from the first run than the repeat did (7.26 / 0.285 A against 2.36 / 0.091 A, maximum / rms).
- Restraint-weight comparison (12 entries): Celeris default point 0.0037 A / 0.668 -> 0.0036 A / 0.667; at the
  geometry-matched weight Servalcat is 0.051 (-0.066 to -0.031) -> 0.052 (-0.065 to -0.031) below Celeris, lower on 12 of
  12; Servalcat at its defaults above Celeris by +0.018 (-0.005 to +0.033) -> +0.018 (-0.007 to +0.037). L1 raises the
  free FSC by 0.004 -> 0.002 and Ramachandran outliers 0.20 -> 0.70 % becomes 0.24 -> 0.72 %; Celeris moves by 0.015 ->
  0.026 along its weights (L2 0.654 -> 0.643). Servalcat's points are unchanged.

## The registered claims (protocol 2, section 6)

| claim | start | Celeris - comparator (median, 95 % interval; entries higher / lower) | reading |
|---|---|---|---|
| 1 free FSC above Phenix | p | +0.057 (+0.045 to +0.068; 35 higher, 0 lower of 35) | holds |
| 1 free FSC above Phenix | n | +0.047 (+0.042 to +0.061; 35 higher, 0 lower of 36) | holds |
| 1 free FSC above Phenix | af | +0.072 (+0.063 to +0.104; 32 higher, 0 lower of 32) | holds |
| 2 MolProbity score and clashscore below Phenix | p | MolProbity -0.94 (-1.02 to -0.74; 0 higher, 36 lower of 36); clashscore -12.0 (-13.9 to -9.4; 0 higher, 36 lower of 36) | holds |
| 2 MolProbity score and clashscore below Phenix | n | MolProbity -0.79 (-0.91 to -0.63; 0 higher, 37 lower of 37); clashscore -7.5 (-9.1 to -5.4; 0 higher, 37 lower of 37) | holds |
| 2 MolProbity score and clashscore below Phenix | af | MolProbity -0.68 (-0.73 to -0.49; 0 higher, 32 lower of 32); clashscore -6.8 (-10.5 to -6.2; 0 higher, 32 lower of 32) | holds |
| 3 geometry inside the limits (entries outside) | p | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 1, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 10, angles > 2 deg 7, Rama out > 0.5 % and above start 8, clashscore above start 0 | descriptive |
| 3 geometry inside the limits (entries outside) | n | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 8, angles > 2 deg 9, Rama out > 0.5 % and above start 6, clashscore above start 0 | descriptive |
| 3 geometry inside the limits (entries outside) | af | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 3, clashscore above start 5; Phenix: bonds > 0.02 A 2, angles > 2 deg 0, Rama out > 0.5 % and above start 2, clashscore above start 12; Servalcat: bonds > 0.02 A 10, angles > 2 deg 3, Rama out > 0.5 % and above start 33, clashscore above start 15 | descriptive |
| 3 geometry inside the limits (entries outside) | full | Celeris: bonds > 0.02 A 0, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Phenix: bonds > 0.02 A 2, angles > 2 deg 0, Rama out > 0.5 % and above start 0, clashscore above start 0; Servalcat: bonds > 0.02 A 9, angles > 2 deg 18, Rama out > 0.5 % and above start 6, clashscore above start 0 | descriptive |
| 4 not behind Servalcat on the free half | p | -0.011 (-0.027 to +0.004; 11 higher, 20 lower of 34) | holds |
| 4 not behind Servalcat on the free half | n | -0.013 (-0.037 to -0.002; 4 higher, 21 lower of 34) | FAILS |
| 4 not behind Servalcat on the free half | af | +0.004 (-0.013 to +0.012; 16 higher, 13 lower of 33) | holds |
| 5 no overfitting (work - free) | p | vs Phenix +0.026 (+0.021 to +0.033; 35 higher, 0 lower of 35); vs Servalcat -0.013 (-0.018 to -0.008; 4 higher, 30 lower of 34) | holds (gap not larger than both comparators') |
| 5 no overfitting (work - free) | n | vs Phenix +0.027 (+0.021 to +0.035; 36 higher, 0 lower of 36); vs Servalcat -0.012 (-0.016 to -0.009; 4 higher, 30 lower of 34) | holds (gap not larger than both comparators') |
| 5 no overfitting (work - free) | af | vs Phenix +0.027 (+0.022 to +0.037; 32 higher, 0 lower of 32); vs Servalcat -0.010 (-0.013 to -0.006; 6 higher, 27 lower of 33) | holds (gap not larger than both comparators') |
| 6 it runs (failed refinements) | all | Celeris 0, Phenix 11, Servalcat 12 | holds |
| 7 C-alphas within 1 A of deposited, above Phenix | af | +0.055 (+0.020 to +0.141; 29 higher, 3 lower of 32) | holds |
| 8 full-map models against the deposited models | full | worse than deposited on 3 (clashscore), 24 (Rama outliers), 38 (rotamer outliers) of 40; Q-score -0.019 (-0.028 to -0.009; 7 higher, 32 lower of 39) | counts against: Ramachandran outliers, rotamer outliers |

## Free FSC and geometry per program (medians over entries)

**p, half maps** (40 entries; failures Celeris 0, Phenix 4, Servalcat 4)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.431 | - | 0.375 | 0.2167 | 13.37 | 6.88 | 76.92 | -6.27 | 18.62 | 370.41 | - | 4.77 | - |
| Celeris | 0.660 | 0.050 | 0.493 | 0.0037 | 0.80 | 0.15 | 97.71 | -0.02 | 2.50 | 3.87 | - | 1.54 | 62 |
| Phenix | 0.587 | 0.022 | 0.483 | 0.0065 | 1.20 | 0.15 | 94.43 | -1.22 | 3.02 | 15.83 | - | 2.42 | 433 |
| Servalcat | 0.644 | 0.062 | 0.493 | 0.0167 | 1.87 | 4.81 | 79.25 | -6.40 | 18.55 | 27.30 | - | 3.60 | 137 |

**n, half maps** (40 entries; failures Celeris 0, Phenix 3, Servalcat 4)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.457 | - | 0.397 | 0.2162 | 13.37 | 6.88 | 76.92 | -6.27 | 14.84 | 303.14 | - | 4.60 | - |
| Celeris | 0.677 | 0.050 | 0.514 | 0.0040 | 0.80 | 0.07 | 97.96 | 0.05 | 0.73 | 3.35 | - | 1.23 | 56 |
| Phenix | 0.605 | 0.023 | 0.495 | 0.0042 | 0.90 | 0.03 | 95.66 | -0.65 | 2.11 | 10.33 | - | 2.06 | 461 |
| Servalcat | 0.672 | 0.063 | 0.514 | 0.0157 | 1.85 | 4.96 | 80.39 | -6.29 | 13.84 | 18.20 | - | 3.35 | 105 |

**af, half maps** (33 entries; failures Celeris 0, Phenix 1, Servalcat 0)

| | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_fav | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.392 | - | 0.320 | 0.0137 | 1.70 | 0.14 | 97.88 | -0.03 | 0.23 | 16.07 | - | 1.86 | - |
| Celeris | 0.657 | 0.049 | 0.476 | 0.0040 | 0.78 | 0.03 | 98.45 | 0.67 | 1.08 | 3.63 | - | 1.22 | 53 |
| Phenix | 0.553 | 0.019 | 0.395 | 0.0042 | 0.78 | 0.01 | 97.15 | 0.63 | 1.66 | 10.85 | - | 1.80 | 414 |
| Servalcat | 0.639 | 0.056 | 0.452 | 0.0136 | 1.65 | 2.63 | 86.17 | -5.89 | 11.25 | 14.98 | - | 3.15 | 114 |

**p, primary map** (40 entries)

| | cc_mask_full | q_full | emringer | bond | angle | rama_out | rot_out | clash | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|
| start | 0.617 | 0.410 | 0.62 | 0.2167 | 13.37 | 6.88 | 18.62 | 370.41 | 4.77 | - |
| Celeris | 0.873 | 0.560 | 2.34 | 0.0037 | 0.80 | 0.14 | 2.12 | 3.12 | 1.41 | 55 |
| Phenix | 0.811 | 0.562 | 1.65 | 0.0063 | 1.23 | 0.16 | 2.93 | 13.31 | 2.33 | 446 |
| Servalcat | 0.775 | 0.592 | 1.73 | 0.0152 | 2.00 | 5.26 | 18.48 | 32.66 | 3.66 | 134 |

## Paired differences, every metric (half maps)

**p**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.057 (+0.045 to +0.068; 35 higher, 0 lower of 35) | -0.011 (-0.027 to +0.004; 11 higher, 20 lower of 34) | +0.067 (+0.047 to +0.089; 32 higher, 0 lower of 32) |
| free_cc_mask | +0.064 (+0.056 to +0.078; 36 higher, 0 lower of 36) | +0.035 (+0.028 to +0.046; 35 higher, 0 lower of 35) | +0.026 (+0.021 to +0.033; 29 higher, 2 lower of 33) |
| free_q | +0.010 (+0.006 to +0.017; 30 higher, 6 lower of 36) | -0.013 (-0.021 to -0.008; 6 higher, 29 lower of 35) | +0.025 (+0.020 to +0.030; 31 higher, 2 lower of 33) |
| work_minus_free | +0.026 (+0.021 to +0.033; 35 higher, 0 lower of 35) | -0.013 (-0.018 to -0.008; 4 higher, 30 lower of 34) | +0.040 (+0.036 to +0.044; 32 higher, 0 lower of 32) |
| cc_mask_full | +0.112 (+0.096 to +0.128; 35 higher, 0 lower of 36) | +0.041 (+0.024 to +0.052; 31 higher, 1 lower of 35) | +0.065 (+0.060 to +0.076; 33 higher, 0 lower of 33) |
| q_full | +0.009 (+0.006 to +0.016; 31 higher, 5 lower of 36) | -0.038 (-0.043 to -0.028; 0 higher, 35 lower of 35) | +0.046 (+0.040 to +0.052; 33 higher, 0 lower of 33) |
| molprobity | -0.94 (-1.02 to -0.74; 0 higher, 36 lower of 36) | -2.02 (-2.15 to -1.90; 0 higher, 36 lower of 36) | +1.13 (+1.03 to +1.22; 33 higher, 0 lower of 33) |
| clash | -11.97 (-13.87 to -9.39; 0 higher, 36 lower of 36) | -23.04 (-27.99 to -20.64; 0 higher, 36 lower of 36) | +11.16 (+8.97 to +12.97; 30 higher, 3 lower of 33) |
| rama_out | +0.04 (-0.05 to +0.10; 19 higher, 15 lower of 36) | -4.65 (-5.82 to -3.19; 0 higher, 36 lower of 36) | +4.20 (+3.48 to +5.75; 33 higher, 0 lower of 33) |
| rama_z | +1.43 (+1.09 to +1.57; 35 higher, 1 lower of 36) | +6.15 (+5.50 to +6.43; 36 higher, 0 lower of 36) | -4.75 (-5.55 to -3.85; 0 higher, 33 lower of 33) |
| rot_out | -0.57 (-1.07 to -0.04; 9 higher, 26 lower of 36) | -16.08 (-16.61 to -13.96; 0 higher, 36 lower of 36) | +14.71 (+13.93 to +16.18; 33 higher, 0 lower of 33) |
| cbeta | -3.00 (-4.25 to -1.00; 4 higher, 29 lower of 36) | -13.75 (-17.25 to -10.50; 0 higher, 36 lower of 36) | +10.50 (+8.50 to +14.00; 33 higher, 0 lower of 33) |
| cablam_out | no pair | no pair | no pair |
| bond | -0.0027 (-0.0037 to -0.0020; 0 higher, 36 lower of 36) | -0.0131 (-0.0151 to -0.0112; 0 higher, 36 lower of 36) | +0.0091 (+0.0078 to +0.0115; 32 higher, 1 lower of 33) |
| angle | -0.41 (-0.49 to -0.34; 0 higher, 36 lower of 36) | -1.08 (-1.11 to -1.03; 0 higher, 36 lower of 36) | +0.69 (+0.62 to +0.76; 33 higher, 0 lower of 33) |
| ca_rmsd | -0.08 (-0.11 to -0.05; 5 higher, 31 lower of 36) | -0.01 (-0.06 to +0.05; 16 higher, 19 lower of 36) | -0.10 (-0.15 to -0.04; 8 higher, 25 lower of 33) |
| ca_within1 | +0.039 (+0.032 to +0.052; 30 higher, 6 lower of 36) | +0.003 (-0.015 to +0.013; 20 higher, 16 lower of 36) | +0.048 (+0.028 to +0.061; 26 higher, 7 lower of 33) |
| chi1_same | +0.059 (+0.046 to +0.068; 36 higher, 0 lower of 36) | +0.066 (+0.059 to +0.079; 35 higher, 1 lower of 36) | -0.013 (-0.022 to -0.001; 11 higher, 22 lower of 33) |
| scrambled_recovered_of_all | -0.163 (-0.193 to -0.118; 0 higher, 36 lower of 36) | +0.249 (+0.218 to +0.277; 36 higher, 0 lower of 36) | -0.431 (-0.464 to -0.380; 0 higher, 33 lower of 33) |
| seconds | -372.57 (-475.40 to -283.32; 0 higher, 36 lower of 36) | -87.10 (-111.01 to -28.90; 3 higher, 33 lower of 36) | -237.90 (-366.93 to -197.75; 0 higher, 33 lower of 33) |

**n**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.047 (+0.042 to +0.061; 35 higher, 0 lower of 36) | -0.013 (-0.037 to -0.002; 4 higher, 21 lower of 34) | +0.060 (+0.044 to +0.095; 33 higher, 0 lower of 33) |
| free_cc_mask | +0.053 (+0.045 to +0.072; 37 higher, 0 lower of 37) | +0.025 (+0.021 to +0.037; 31 higher, 0 lower of 35) | +0.025 (+0.021 to +0.034; 32 higher, 2 lower of 34) |
| free_q | +0.011 (+0.008 to +0.016; 31 higher, 6 lower of 37) | -0.011 (-0.018 to -0.007; 5 higher, 30 lower of 35) | +0.023 (+0.018 to +0.025; 32 higher, 2 lower of 34) |
| work_minus_free | +0.027 (+0.021 to +0.035; 36 higher, 0 lower of 36) | -0.012 (-0.016 to -0.009; 4 higher, 30 lower of 34) | +0.041 (+0.038 to +0.046; 33 higher, 0 lower of 33) |
| cc_mask_full | +0.099 (+0.088 to +0.121; 36 higher, 0 lower of 37) | +0.031 (+0.021 to +0.052; 30 higher, 3 lower of 35) | +0.060 (+0.053 to +0.069; 34 higher, 0 lower of 34) |
| q_full | +0.011 (+0.008 to +0.018; 31 higher, 6 lower of 37) | -0.030 (-0.040 to -0.020; 0 higher, 35 lower of 35) | +0.041 (+0.035 to +0.046; 34 higher, 0 lower of 34) |
| molprobity | -0.79 (-0.91 to -0.63; 0 higher, 37 lower of 37) | -2.04 (-2.21 to -1.88; 0 higher, 36 lower of 36) | +1.24 (+1.01 to +1.46; 34 higher, 0 lower of 34) |
| clash | -7.46 (-9.11 to -5.39; 0 higher, 37 lower of 37) | -14.25 (-16.89 to -12.14; 0 higher, 36 lower of 36) | +7.42 (+4.05 to +9.97; 31 higher, 3 lower of 34) |
| rama_out | +0.04 (+0.00 to +0.06; 22 higher, 8 lower of 37) | -4.60 (-5.24 to -3.06; 0 higher, 36 lower of 36) | +4.71 (+3.11 to +5.45; 34 higher, 0 lower of 34) |
| rama_z | +0.90 (+0.54 to +1.34; 30 higher, 7 lower of 37) | +6.08 (+5.67 to +6.30; 36 higher, 0 lower of 36) | -4.98 (-6.26 to -4.25; 0 higher, 34 lower of 34) |
| rot_out | -1.33 (-1.55 to -0.89; 3 higher, 34 lower of 37) | -12.76 (-14.04 to -10.26; 0 higher, 36 lower of 36) | +11.27 (+8.93 to +13.10; 34 higher, 0 lower of 34) |
| cbeta | +0.00 (+0.00 to +0.00; 5 higher, 7 lower of 37) | -8.50 (-11.00 to -7.00; 0 higher, 36 lower of 36) | +8.50 (+7.00 to +12.50; 34 higher, 0 lower of 34) |
| cablam_out | no pair | no pair | no pair |
| bond | +0.0001 (-0.0004 to +0.0004; 20 higher, 17 lower of 37) | -0.0111 (-0.0129 to -0.0090; 0 higher, 36 lower of 36) | +0.0111 (+0.0093 to +0.0124; 34 higher, 0 lower of 34) |
| angle | -0.07 (-0.12 to -0.03; 9 higher, 27 lower of 37) | -1.07 (-1.11 to -0.99; 0 higher, 36 lower of 36) | +1.01 (+0.93 to +1.08; 34 higher, 0 lower of 34) |
| ca_rmsd | -0.03 (-0.09 to -0.01; 9 higher, 28 lower of 37) | -0.04 (-0.08 to +0.03; 15 higher, 21 lower of 36) | -0.04 (-0.09 to +0.03; 13 higher, 21 lower of 34) |
| ca_within1 | +0.016 (+0.005 to +0.037; 29 higher, 8 lower of 37) | +0.010 (-0.001 to +0.018; 24 higher, 12 lower of 36) | +0.011 (+0.002 to +0.028; 24 higher, 10 lower of 34) |
| chi1_same | +0.108 (+0.100 to +0.135; 37 higher, 0 lower of 37) | +0.032 (+0.013 to +0.043; 30 higher, 6 lower of 36) | +0.096 (+0.075 to +0.102; 33 higher, 1 lower of 34) |
| scrambled_recovered_of_all | no pair | no pair | no pair |
| seconds | -395.80 (-427.90 to -288.50; 0 higher, 37 lower of 37) | -48.30 (-66.25 to -29.00; 4 higher, 32 lower of 36) | -288.43 (-357.80 to -238.10; 0 higher, 34 lower of 34) |

**af**

| metric | Celeris - Phenix | Celeris - Servalcat | Servalcat - Phenix |
|---|---|---|---|
| free_fsc | +0.072 (+0.063 to +0.104; 32 higher, 0 lower of 32) | +0.004 (-0.013 to +0.012; 16 higher, 13 lower of 33) | +0.089 (+0.051 to +0.105; 32 higher, 0 lower of 32) |
| free_cc_mask | +0.104 (+0.078 to +0.146; 32 higher, 0 lower of 32) | +0.046 (+0.032 to +0.092; 32 higher, 0 lower of 33) | +0.042 (+0.027 to +0.051; 28 higher, 3 lower of 32) |
| free_q | +0.022 (+0.015 to +0.045; 30 higher, 2 lower of 32) | -0.006 (-0.010 to +0.001; 13 higher, 20 lower of 33) | +0.030 (+0.021 to +0.047; 30 higher, 2 lower of 32) |
| work_minus_free | +0.027 (+0.022 to +0.037; 32 higher, 0 lower of 32) | -0.010 (-0.013 to -0.006; 6 higher, 27 lower of 33) | +0.039 (+0.029 to +0.042; 31 higher, 1 lower of 32) |
| cc_mask_full | +0.147 (+0.108 to +0.191; 32 higher, 0 lower of 32) | +0.053 (+0.032 to +0.070; 32 higher, 1 lower of 33) | +0.079 (+0.067 to +0.097; 31 higher, 1 lower of 32) |
| q_full | +0.025 (+0.015 to +0.060; 27 higher, 5 lower of 32) | -0.022 (-0.027 to -0.012; 9 higher, 24 lower of 33) | +0.056 (+0.040 to +0.066; 31 higher, 1 lower of 32) |
| molprobity | -0.68 (-0.73 to -0.49; 0 higher, 32 lower of 32) | -1.80 (-1.94 to -1.67; 0 higher, 33 lower of 33) | +1.28 (+1.10 to +1.45; 31 higher, 1 lower of 32) |
| clash | -6.84 (-10.46 to -6.20; 0 higher, 32 lower of 32) | -11.01 (-13.61 to -8.77; 1 higher, 32 lower of 33) | +3.83 (+1.75 to +5.62; 23 higher, 9 lower of 32) |
| rama_out | +0.00 (+0.00 to +0.00; 10 higher, 9 lower of 32) | -2.42 (-3.09 to -1.98; 0 higher, 33 lower of 33) | +2.25 (+1.95 to +3.13; 32 higher, 0 lower of 32) |
| rama_z | +0.17 (-0.24 to +0.58; 19 higher, 13 lower of 32) | +6.21 (+6.05 to +6.53; 33 higher, 0 lower of 33) | -6.29 (-7.03 to -5.36; 0 higher, 32 lower of 32) |
| rot_out | -0.37 (-0.98 to +0.11; 13 higher, 19 lower of 32) | -9.83 (-11.98 to -8.31; 1 higher, 32 lower of 33) | +8.72 (+7.81 to +11.65; 32 higher, 0 lower of 32) |
| cbeta | +0.00 (-0.50 to +0.00; 2 higher, 11 lower of 32) | -2.50 (-4.00 to -2.00; 2 higher, 30 lower of 33) | +2.00 (+2.00 to +3.50; 24 higher, 5 lower of 32) |
| cablam_out | no pair | no pair | no pair |
| bond | -0.0001 (-0.0012 to +0.0005; 13 higher, 18 lower of 32) | -0.0095 (-0.0138 to -0.0078; 0 higher, 33 lower of 33) | +0.0085 (+0.0066 to +0.0123; 30 higher, 2 lower of 32) |
| angle | +0.02 (-0.11 to +0.05; 17 higher, 15 lower of 32) | -0.83 (-0.89 to -0.81; 0 higher, 33 lower of 33) | +0.79 (+0.65 to +0.89; 30 higher, 2 lower of 32) |
| ca_rmsd | -0.19 (-0.62 to -0.06; 4 higher, 27 lower of 32) | -0.02 (-0.19 to +0.01; 14 higher, 19 lower of 33) | -0.12 (-0.19 to -0.03; 6 higher, 26 lower of 32) |
| ca_within1 | +0.055 (+0.020 to +0.141; 29 higher, 3 lower of 32) | +0.000 (-0.008 to +0.035; 17 higher, 16 lower of 33) | +0.048 (+0.025 to +0.096; 28 higher, 4 lower of 32) |
| chi1_same | +0.039 (+0.027 to +0.060; 28 higher, 4 lower of 32) | +0.040 (+0.032 to +0.053; 30 higher, 3 lower of 33) | +0.001 (-0.013 to +0.026; 17 higher, 15 lower of 32) |
| scrambled_recovered_of_all | no pair | no pair | no pair |
| seconds | -355.95 (-431.35 to -286.55; 0 higher, 32 lower of 32) | -68.55 (-81.45 to -57.40; 1 higher, 32 lower of 33) | -260.95 (-339.35 to -213.57; 0 higher, 32 lower of 32) |

## By resolution stratum and content (free FSC, half maps; primary map: CC_mask)

| arm | group | entries | Celeris - Phenix | Celeris - Servalcat |
|---|---|---|---|---|
| half_p | 2.5-3.0 | 8 | +0.043 (+0.028 to +0.068; 8 higher, 0 lower of 8) | -0.033 (-0.040 to +0.014; 1 higher, 4 lower of 6) |
| half_p | 3.0-3.5 | 20 | +0.049 (+0.039 to +0.057; 16 higher, 0 lower of 16) | +0.001 (-0.021 to +0.010; 7 higher, 7 lower of 16) |
| half_p | 3.5-4.5 | 12 | +0.111 (+0.064 to +0.125; 11 higher, 0 lower of 11) | -0.015 (-0.030 to -0.000; 3 higher, 9 lower of 12) |
| half_p | protein only | 15 | +0.056 (+0.037 to +0.085; 13 higher, 0 lower of 13) | -0.018 (-0.034 to -0.001; 4 higher, 10 lower of 14) |
| half_p | nucleic acid | 5 | +0.080 (+0.035 to +0.155; 5 higher, 0 lower of 5) | +0.002 (-0.042 to +0.025; 1 higher, 2 lower of 5) |
| half_p | glycans | 7 | +0.072 (+0.053 to +0.148; 6 higher, 0 lower of 6) | -0.009 (-0.027 to +0.010; 2 higher, 3 lower of 5) |
| half_p | ligands | 22 | +0.053 (+0.039 to +0.068; 19 higher, 0 lower of 19) | -0.009 (-0.027 to +0.006; 5 higher, 9 lower of 17) |
| half_n | 2.5-3.0 | 8 | +0.040 (+0.026 to +0.061; 8 higher, 0 lower of 8) | -0.041 (-0.043 to -0.000; 1 higher, 5 lower of 6) |
| half_n | 3.0-3.5 | 20 | +0.043 (+0.031 to +0.047; 16 higher, 0 lower of 16) | -0.003 (-0.024 to +0.001; 2 higher, 7 lower of 16) |
| half_n | 3.5-4.5 | 12 | +0.107 (+0.061 to +0.119; 11 higher, 0 lower of 12) | -0.015 (-0.048 to -0.005; 1 higher, 9 lower of 12) |
| half_n | protein only | 15 | +0.043 (+0.029 to +0.087; 13 higher, 0 lower of 14) | -0.020 (-0.047 to -0.006; 2 higher, 10 lower of 14) |
| half_n | nucleic acid | 5 | +0.074 (+0.034 to +0.146; 5 higher, 0 lower of 5) | -0.007 (-0.043 to +0.033; 1 higher, 3 lower of 5) |
| half_n | glycans | 7 | +0.060 (+0.049 to +0.141; 6 higher, 0 lower of 6) | -0.012 (-0.042 to +0.003; 0 higher, 3 lower of 5) |
| half_n | ligands | 22 | +0.047 (+0.040 to +0.061; 19 higher, 0 lower of 19) | -0.012 (-0.037 to -0.001; 1 higher, 10 lower of 17) |
| half_af | 2.5-3.0 | 6 | +0.091 (+0.044 to +0.139; 6 higher, 0 lower of 6) | +0.008 (-0.030 to +0.038; 3 higher, 2 lower of 6) |
| half_af | 3.0-3.5 | 16 | +0.046 (+0.033 to +0.074; 15 higher, 0 lower of 15) | +0.005 (-0.020 to +0.010; 8 higher, 7 lower of 16) |
| half_af | 3.5-4.5 | 11 | +0.134 (+0.068 to +0.225; 11 higher, 0 lower of 11) | +0.004 (-0.044 to +0.039; 5 higher, 4 lower of 11) |
| half_af | protein only | 11 | +0.068 (+0.043 to +0.137; 11 higher, 0 lower of 11) | +0.003 (-0.044 to +0.039; 4 higher, 5 lower of 11) |
| half_af | nucleic acid | 4 | +0.065 (+0.025 to +0.094; 3 higher, 0 lower of 3) | -0.006 (-0.027 to +0.020; 2 higher, 2 lower of 4) |
| half_af | glycans | 6 | +0.104 (+0.040 to +0.273; 6 higher, 0 lower of 6) | +0.009 (-0.024 to +0.140; 4 higher, 2 lower of 6) |
| half_af | ligands | 19 | +0.077 (+0.040 to +0.139; 18 higher, 0 lower of 18) | +0.007 (-0.013 to +0.020; 10 higher, 7 lower of 19) |
| full_p | 2.5-3.0 | 8 | +0.065 (+0.026 to +0.089; 8 higher, 0 lower of 8) | +0.140 (+0.033 to +0.285; 6 higher, 0 lower of 6) |
| full_p | 3.0-3.5 | 20 | +0.065 (+0.053 to +0.086; 17 higher, 0 lower of 17) | +0.112 (+0.048 to +0.164; 17 higher, 0 lower of 17) |
| full_p | 3.5-4.5 | 12 | +0.122 (+0.095 to +0.202; 12 higher, 0 lower of 12) | +0.085 (+0.055 to +0.172; 11 higher, 1 lower of 12) |
| full_p | protein only | 15 | +0.097 (+0.060 to +0.136; 15 higher, 0 lower of 15) | +0.163 (+0.062 to +0.266; 14 higher, 1 lower of 15) |
| full_p | nucleic acid | 5 | +0.083 (+0.023 to +0.149; 5 higher, 0 lower of 5) | +0.112 (+0.021 to +0.233; 5 higher, 0 lower of 5) |
| full_p | glycans | 7 | +0.098 (+0.060 to +0.163; 6 higher, 0 lower of 6) | +0.098 (+0.048 to +0.181; 5 higher, 0 lower of 5) |
| full_p | ligands | 22 | +0.067 (+0.057 to +0.087; 19 higher, 0 lower of 19) | +0.069 (+0.048 to +0.151; 17 higher, 0 lower of 17) |

## Against the deposited models (full-map models from p; local tools)

| metric | Celeris - deposited | Phenix - deposited | Servalcat - deposited | local tools - published report (deposited) |
|---|---|---|---|---|
| clash | -3.27 (-4.75 to -2.12; 3 higher, 37 lower of 40) | +6.20 (+4.04 to +8.83; 35 higher, 2 lower of 37) | +24.11 (+20.68 to +27.98; 35 higher, 1 lower of 36) | -0.06 (-0.08 to -0.01; 7 higher, 26 lower of 40) |
| rama_out | +0.07 (+0.00 to +0.12; 24 higher, 4 lower of 40) | +0.11 (+0.09 to +0.17; 26 higher, 4 lower of 37) | +4.96 (+3.22 to +6.04; 36 higher, 0 lower of 36) | +0.00 (+0.00 to +0.00; 0 higher, 2 lower of 40) |
| rot_out | +1.79 (+1.50 to +2.12; 38 higher, 2 lower of 40) | +2.43 (+1.99 to +2.85; 33 higher, 3 lower of 37) | +17.57 (+16.62 to +18.77; 36 higher, 0 lower of 36) | +0.00 (+0.00 to +0.00; 1 higher, 0 lower of 40) |
| molprobity | -0.20 (-0.28 to -0.09; 10 higher, 30 lower of 40) | +0.69 (+0.50 to +0.86; 36 higher, 1 lower of 37) | +1.96 (+1.78 to +2.20; 36 higher, 0 lower of 36) | - |
| q_full | -0.019 (-0.028 to -0.009; 7 higher, 32 lower of 39) | -0.023 (-0.037 to -0.011; 3 higher, 34 lower of 37) | +0.007 (-0.002 to +0.017; 22 higher, 13 lower of 35) | +0.101 (+0.095 to +0.103; 39 higher, 0 lower of 39) |
| emringer | -0.21 (-0.43 to +0.00; 14 higher, 25 lower of 39) | -0.76 (-1.03 to -0.29; 4 higher, 33 lower of 37) | -0.69 (-0.93 to -0.51; 3 higher, 32 lower of 35) | - |
| cc_mask_full | +0.066 (+0.056 to +0.086; 38 higher, 1 lower of 39) | -0.008 (-0.025 to +0.005; 14 higher, 23 lower of 37) | -0.006 (-0.053 to +0.025; 17 higher, 18 lower of 35) | - |
| d_fsc_model_05 | -0.02 (-0.07 to -0.00; 13 higher, 25 lower of 38) | +0.03 (+0.00 to +0.05; 23 higher, 10 lower of 36) | -0.07 (-0.14 to -0.04; 7 higher, 27 lower of 34) | - |
| rama_z | +0.32 (-0.29 to +1.35; 23 higher, 17 lower of 40) | -0.50 (-1.30 to +0.15; 16 higher, 21 lower of 37) | -4.89 (-5.79 to -3.34; 0 higher, 36 lower of 36) | - |
| bond | -0.0017 (-0.0027 to -0.0010; 5 higher, 34 lower of 40) | +0.0005 (-0.0019 to +0.0034; 20 higher, 17 lower of 37) | +0.0086 (+0.0072 to +0.0109; 36 higher, 0 lower of 36) | - |
| angle | -0.22 (-0.28 to -0.18; 0 higher, 39 lower of 40) | +0.10 (-0.06 to +0.31; 22 higher, 15 lower of 37) | +0.94 (+0.80 to +1.02; 36 higher, 0 lower of 36) | - |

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
| C01 | 4.025 / 0.1033 | 4.005 / 0.1037 |
| C02 | 7.451 / 0.1867 | 7.449 / 0.2371 |
| C03 | 7.256 / 0.2854 | 2.362 / 0.0905 |

## Secondary: free FSC against geometry (12 entries, start p, half maps)

Entries: C01, C02, C03, C04, C06, C08, C10, C13, C14, C18, C19, C21. Geometry-matched Servalcat point (closest median rms bonds to Celeris's default): Servalcat w x 0.2.

| point | failed | free_fsc | work_minus_free | free_q | bond | angle | rama_out | rama_z | rot_out | clash | cablam_out | molprobity | seconds |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Celeris | 0 | 0.667 | 0.038 | 0.471 | 0.0036 | 0.81 | 0.24 | -0.16 | 2.60 | 4.34 | - | 1.67 | 57 |
| Celeris L1 | 0 | 0.669 | 0.042 | 0.492 | 0.0055 | 0.99 | 0.72 | -2.20 | 3.60 | 5.49 | - | 2.12 | 62 |
| Celeris L2 | 0 | 0.643 | 0.043 | 0.481 | 0.0068 | 1.09 | 1.21 | -3.44 | 3.54 | 6.01 | - | 2.18 | 63 |
| Servalcat | 0 | 0.656 | 0.056 | 0.497 | 0.0135 | 1.83 | 5.56 | -6.19 | 17.90 | 32.93 | - | 3.62 | 183 |
| Servalcat w x 0.5 | 0 | 0.644 | 0.045 | 0.485 | 0.0114 | 1.46 | 3.23 | -6.07 | 11.46 | 14.20 | - | 3.15 | 106 |
| Servalcat w x 0.2 | 0 | 0.603 | 0.030 | 0.462 | 0.0080 | 1.27 | 2.56 | -6.27 | 6.12 | 5.11 | - | 2.55 | 101 |
| Servalcat w x 0.05 | 0 | 0.485 | 0.016 | 0.370 | 0.0081 | 1.21 | 2.54 | -6.51 | 3.46 | 2.11 | - | 2.08 | 104 |
| Phenix | 1 | 0.553 | 0.019 | 0.469 | 0.0063 | 1.24 | 0.21 | -2.07 | 3.94 | 17.23 | - | 2.56 | 454 |

| point | free FSC - Celeris default | free FSC - Servalcat default | bonds - Celeris default | clashscore - Celeris default |
|---|---|---|---|---|
| Celeris | - | -0.018 (-0.037 to +0.007; 4 higher, 8 lower of 12) | - | - |
| Celeris L1 | +0.005 (+0.001 to +0.010; 5 higher, 1 lower of 12) | -0.009 (-0.033 to +0.010; 5 higher, 6 lower of 12) | +0.0019 (+0.0011 to +0.0022; 12 higher, 0 lower of 12) | +1.4 (+0.9 to +1.6; 12 higher, 0 lower of 12) |
| Celeris L2 | -0.005 (-0.012 to +0.007; 5 higher, 6 lower of 12) | -0.021 (-0.041 to -0.001; 2 higher, 7 lower of 12) | +0.0033 (+0.0019 to +0.0039; 12 higher, 0 lower of 12) | +1.1 (+0.8 to +1.4; 12 higher, 0 lower of 12) |
| Servalcat | +0.018 (-0.007 to +0.037; 8 higher, 4 lower of 12) | - | +0.0098 (+0.0073 to +0.0154; 12 higher, 0 lower of 12) | +28.3 (+23.0 to +30.9; 12 higher, 0 lower of 12) |
| Servalcat w x 0.5 | -0.007 (-0.025 to +0.016; 5 higher, 6 lower of 12) | -0.021 (-0.025 to -0.013; 0 higher, 11 lower of 12) | +0.0078 (+0.0053 to +0.0109; 12 higher, 0 lower of 12) | +8.2 (+7.5 to +12.6; 12 higher, 0 lower of 12) |
| Servalcat w x 0.2 | -0.052 (-0.065 to -0.031; 0 higher, 12 lower of 12) | -0.062 (-0.085 to -0.044; 0 higher, 12 lower of 12) | +0.0045 (+0.0037 to +0.0086; 12 higher, 0 lower of 12) | +0.8 (-1.2 to +2.1; 7 higher, 5 lower of 12) |
| Servalcat w x 0.05 | -0.150 (-0.197 to -0.117; 0 higher, 12 lower of 12) | -0.164 (-0.228 to -0.128; 0 higher, 12 lower of 12) | +0.0046 (+0.0039 to +0.0065; 12 higher, 0 lower of 12) | -1.8 (-3.9 to -1.0; 1 higher, 11 lower of 12) |
| Phenix | -0.068 (-0.125 to -0.043; 0 higher, 11 lower of 11) | -0.095 (-0.120 to -0.052; 0 higher, 11 lower of 11) | +0.0024 (+0.0013 to +0.0052; 11 higher, 0 lower of 11) | +13.9 (+11.9 to +15.8; 11 higher, 0 lower of 11) |

## Entries

| case | EMDB | PDB | resolution (A) | atoms | box | content | free FSC p: start / Celeris / Phenix / Servalcat |
|---|---|---|---|---|---|---|---|
| C01 | EMD-13200 | 7P5J | 4.0 | 6250 | 220 | glycans, ligands | 0.417 / 0.526 / 0.451 / 0.553 |
| C02 | EMD-4983 | 6RQJ | 3.5 | 14971 | 288 | glycans | 0.480 / 0.694 / 0.568 / 0.685 |
| C03 | EMD-34095 | 7YTY | 3.5 | 7608 | 384 | protein only | 0.470 / 0.692 / 0.581 / 0.701 |
| C04 | EMD-34746 | 8HGS | 3.81 | 10080 | 384 | glycans, ligands | 0.376 / 0.688 / 0.518 / 0.678 |
| C05 | EMD-33169 | 7XF5 | 3.9 | 9640 | 256 | protein only | 0.372 / 0.563 / 0.448 / 0.618 |
| C06 | EMD-16120 | 8BMP | 3.2 | 7794 | 256 | ligands | 0.493 / 0.678 / 0.626 / 0.672 |
| C07 | EMD-28552 | 8ERC | 3.7 | 3510 | 240 | protein only | 0.309 / 0.552 / FAILED / 0.581 |
| C08 | EMD-35145 | 8I38 | 2.9 | 8122 | 280 | protein only | 0.327 / 0.563 / 0.526 / 0.601 |
| C09 | EMD-27494 | 8DL0 | 4.1 | 10377 | 256 | protein only | 0.308 / 0.338 / 0.317 / 0.369 |
| C10 | EMD-22642 | 7K24 | 2.9 | 13750 | 300 | protein only | 0.435 / 0.671 / 0.645 / 0.709 |
| C11 | EMD-23019 | 7KSL | 3.5 | 18306 | 160 | ligands | 0.515 / 0.736 / 0.604 / 0.748 |
| C12 | EMD-17152 | 8OSG | 3.8 | 14536 | 288 | ligands | 0.447 / 0.577 / 0.513 / 0.588 |
| C13 | EMD-35631 | 8IP4 | 2.7 | 12933 | 260 | ligands | 0.350 / 0.666 / 0.602 / 0.639 |
| C14 | EMD-14582 | 7ZAY | 2.8 | 9339 | 320 | glycans, ligands | 0.312 / 0.535 / 0.467 / 0.562 |
| C15 | EMD-25524 | 7SYF | 4.2 | 11108 | 156 | protein only | 0.331 / 0.520 / 0.405 / 0.539 |
| C16 | EMD-42435 | 8UOP | 3.8 | 6644 | 214 | protein only | 0.069 / 0.169 / 0.083 / 0.099 |
| C17 | EMD-15635 | 8AT6 | 3.7 | 12583 | 320 | protein only | 0.407 / 0.585 / 0.524 / 0.633 |
| C18 | EMD-17581 | 8PB9 | 3.3 | 12265 | 200 | ligands | 0.397 / 0.668 / FAILED / 0.729 |
| C19 | EMD-29040 | 8FF5 | 3.13 | 27124 | 256 | nucleic acid | 0.318 / 0.518 / 0.362 / 0.554 |
| C20 | EMD-28793 | 8F1C | 2.92 | 12932 | 288 | ligands | 0.439 / 0.707 / 0.678 / FAILED |
| C21 | EMD-30400 | 7CM3 | 3.1 | 12418 | 240 | glycans, ligands | 0.359 / 0.597 / 0.553 / 0.606 |
| C22 | EMD-29605 | 8FZ7 | 2.88 | 16971 | 256 | ligands | 0.431 / 0.727 / 0.678 / FAILED |
| C23 | EMD-22263 | 6XMT | 3.3 | 8324 | 256 | ligands | 0.450 / 0.665 / 0.626 / 0.655 |
| C24 | EMD-36120 | 8J9Z | 3.13 | 12154 | 300 | protein only | 0.513 / 0.706 / 0.649 / 0.700 |
| C25 | EMD-16197 | 8BR2 | 2.9 | 15574 | 204 | nucleic acid, ligands | 0.514 / 0.735 / 0.641 / 0.777 |
| C26 | EMD-15614 | 8ASD | 2.6 | 15531 | 320 | nucleic acid, ligands | 0.407 / 0.656 / 0.621 / 0.654 |
| C27 | EMD-22330 | 7JGS | 3.2 | 21743 | 300 | nucleic acid, ligands | 0.439 / 0.655 / 0.575 / 0.651 |
| C28 | EMD-14050 | 7QKS | 3.1 | 9339 | 288 | ligands | 0.448 / 0.684 / 0.638 / 0.686 |
| C29 | EMD-35076 | 8HXC | 3.12 | 17374 | 320 | protein only | - / - / - / - |
| C30 | EMD-16332 | 8BYS | 3.28 | 7406 | 300 | protein only | 0.471 / 0.662 / 0.616 / 0.649 |
| C31 | EMD-15293 | 8AA4 | 3.1 | 13616 | 360 | protein only | 0.500 / 0.730 / 0.674 / 0.716 |
| C32 | EMD-12882 | 7OGK | 3.4 | 14731 | 240 | nucleic acid | 0.456 / 0.644 / 0.587 / 0.620 |
| C33 | EMD-991 | 6LVE | 3.1 | 27696 | 320 | protein only | 0.471 / 0.703 / 0.652 / 0.722 |
| C34 | EMD-13467 | 7PKB | 3.2 | 8175 | 360 | ligands | 0.511 / 0.737 / 0.702 / 0.779 |
| C35 | EMD-15045 | 8A02 | 3.2 | 5511 | 200 | protein only | 0.424 / 0.606 / 0.582 / 0.622 |
| C36 | EMD-29028 | 8FEI | 3.0 | 5189 | 320 | ligands | 0.386 / 0.569 / 0.560 / 0.601 |
| C37 | EMD-24968 | 7SB3 | 3.3 | 29451 | 340 | glycans, ligands | 0.431 / 0.707 / 0.644 / FAILED |
| C38 | EMD-26978 | 8CT2 | 3.1 | 7464 | 344 | ligands | 0.465 / 0.656 / 0.618 / 0.638 |
| C39 | EMD-13290 | 7PBD | 3.04 | 14822 | 320 | glycans, ligands | 0.397 / 0.659 / FAILED / FAILED |
| C40 | EMD-94 | 6GYO | 3.4 | 17540 | 220 | ligands | - / - / FAILED / - |

