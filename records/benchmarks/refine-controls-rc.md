# Refine3D controls: parts A and B of refine-controls repeated with one code version

Measured at commit d69c56e0b; the code this measurement runs is identical at the 0.4.4 release commit (checked by diff of the modules it calls).

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Repeat of the Celeris runs of records/benchmarks/refine-controls.md (amendment 7's run set, labels `rf_*`, code
c354d7f1) with one code version, commit d69c56e0b009a0b13e8ae11ebfa6706830f0d465, label prefix `rx`. Protocol, arms, seeds, starts, conditions, replaced stacks, project
copies, fixed masks, scorer and reading rules are those of refine-controls.md and its amendments, unchanged; the harness
is scripts/refine_controls.py at d69c56e0b (identical in function to the one used for `rf_*`: only comments and the
`relion` subcommand's queue options differ). The other programs (cryoSPARC v5.0.6 NU and homogeneous refinement,
RELION 5.0.1 with a mask, with Blush, plain, and SIDESPLITTER 1.3) were not run again: their recorded maps were
measured and scored again with this code, as amendment 7 (a) did with the frozen code. The readings below are made on
the `rx_*` runs; the `rf_*` results stay in refine-controls.md as they were.

## What ran

- Parts A (noise substitution beyond 1.25 x the reference resolution, A1; pure noise, A2) and B (map-start comparison
  with NU refinement, Blush and SIDESPLITTER): every Celeris run of amendment 7 - per local-regularisation set H1 - H5
  the 13 part-B runs (on / off / rd seed 0 and on / off seeds 1, 2 from Celeris's ab initio poses; on / off seeds 1 - 3
  from the 30 Å start map alone), on / off / rd with phases replaced past c, on / off / rd on pure noise and `onmap` on
  pure noise; on each of the two sets of the refinement comparison (EMPIAR-12180 SiR, EMPIAR-10722 CNGA1; started from the deposited map at 30 Å as in the protocol) on / off / rd on the original,
  phase-replaced and pure-noise particles; the conditional arms (insertion "best" on H1, H5, SiR, CNGA1; late rescues
  off on SiR, CNGA1; SiR also on the phase-replaced particles). 126 refinements, every one finished (none failed after
  its one allowed repeat; runs interrupted by a host move are listed under Deviations).
- Not repeated: the diagnosis arms of amendment 6 (half2turn, aligncap30, masknone: research switches, not in the
  paper) and the relion_postprocess check of part B (ppB); A3 (Celeris's corrected FSC against relion_postprocess) is
  measured inside `measure` where RELION was available (every case).
- Bundle: <work>/bundles/R3R4 on the cluster (mk_tasks.py, job.sh, submit.sh, cfg_rx.json,
  tasks/*.json, logs/<group>/queue.jsonl with every task's host, GPU, seconds and exit code; submitted.txt = every
  submission, move and kill with its time).

## Cards

Every run of a group on one host, one GPU per run (the group's runs side by side); cards by model:

| Group | Runs | Card |
|---|---|---|
| H1 | the 13 part-B runs, phase / noise on / off / rd, `on` insertion "best" on pure noise | RTX 4500 Ada; `onmap` on pure noise on an RTX A5000 (first host; moved, see Deviations) |
| H2, H5 | every run of the two sets | RTX PRO 4500 Blackwell |
| H3 | the 13 part-B runs | RTX PRO 4500 Blackwell |
| H3 | phase / noise runs (and `onmap` on pure noise) | RTX 4500 Ada |
| H4 | every run (part B on one host, phase / noise on a second host with the same card) | RTX A5000 |
| SiR, CNGA1 | every run, conditional arms included | RTX 4500 Ada |
| measurements and scores | every `measure`, `score`, `refit`, `scoreext`, `extrelion` | RTX 4500 Ada / RTX PRO 4500 Blackwell (H2, H5) |

Times are not a measure of this protocol and are not reported here (they are in the task logs).

## Final results (runs `rx_*`, d69c56e0b; the protocol's reading)

Every run, measurement and score finished; no run failed (runs interrupted by the host moves below were run again from
the start and the interrupted jobs, never finished, are not read: the harness reads the newest finished job of a label).

#### Reading of part A (registered criteria)

- A1 (phase-randomised): 20 of 21 runs pass. SiR `off` fails (c) only: 3 of the 80 shells k_c + 3 .. 0.95 Nyquist above
  3 sigma_k (allowed: 2 %, one shell), at 3.35, 2.66 and 2.29 Å (FSC 0.023 - 0.027 against 3 sigma_k 0.016 - 0.023); it
  passes (a) and (b). SiR `on` passes (1 shell above 3 sigma_k, at 2.35 Å). Inflation d_true - d_t over the 21 runs:
  -0.07 to 0.00 Å (-2.1 to +0.2 shells). The defaults (`on`) pass A1 on all seven sets.
- A2 (pure noise, arms `on` / `off` / `rd`): 9 of 21 runs pass - H1 `off`; H2 `on`, `off`; H3 and H4 every arm. Fail:
  H1 `on` (7.96 Å reported, limit 8.98 Å: (a); structure curve (b) mean 0.054, (c) 0.021) and `rd` (8.14 Å; (a), (b)
  mean 0.064); H2 `rd` (start-map curve (b): max 0.107); H5 every arm (start-map curve (b): max 0.340 / 0.205 / 0.398);
  SiR every arm (22.25 Å reported, limit 24.5 Å: (a); structure (b) max 0.685 - 0.698, (c) 0.049 - 0.077) and CNGA1
  every arm (20.26 Å, limit 24.3 Å: (a); structure (b) max 0.178 - 0.191).
- Workflow reading ("passes the null controls" = every set passes A1 and A2): `on` does not pass (A2 fails on H1, H5,
  SiR, CNGA1); `off` does not pass (A2 fails on H5, SiR, CNGA1; A1 fails on SiR); `rd` does not pass (A2 fails on H1,
  H2, H5, SiR, CNGA1).
- `onmap` (descriptive): no pass on H1 - H5; reported 20.59, 24.52, 23.13, 22.97, 45.00 Å.
- Mask-corrected structure curve (descriptive): mean -0.438 (SiR) and -0.092 (CNGA1) for `on`.
- Conditional arms (descriptive; `on` with one setting changed): none removes `on`'s failure. Insertion "best": H1 pure
  noise 8.14 Å, still (a), structure curve (b) mean 0.056, max 0.086, (c) 0.021 - it does not pass (b) or (c); H5
  13.33 Å, start curve (b) not met; SiR 22.25 Å, CNGA1 20.26 Å; SiR phase-replaced 3.55 Å, passes A1. Late rescues off:
  SiR 22.25 Å, CNGA1 20.26 Å (as `on`); SiR phase-replaced 3.55 Å, passes A1.
- Half-set record: "unknown" on every pure-noise run except the four H1 runs from poses (the three arms and insertion
  "best": "verified", shared reference 11.5 Å).

#### Reading of part B (fixed placement, the protocol's reading; per-map placement the registered secondary one)

Celeris from the 30 Å map alone (`rx_onmap`) against NU, Blush, SIDESPLITTER: higher than NU on 3 (H3 - H5), within the
floor on 2 (H1, H2); higher than Blush on 3 (H1, H3, H4), within the floor on 2 (H2: D +0.169, F 0.183; H5: D +0.044,
F 0.986); higher than SIDESPLITTER on 5. Seed-order rule: NU higher on 3, lower on 1 (H2), neither on 1 (H1); Blush and
SIDESPLITTER higher on all five. Per-map placement: NU higher on 3, lower on 1 (H2), within on 1 (H1); Blush higher on
3, lower on 1 (H2), within on 1 (H5); SIDESPLITTER higher on 4, within on 1 (H2). Every count is the same as in the
frozen-code runs (`rf_*`).

#### A1 noise substitution (phase-randomised past c)

| Case | Arm | c (Å) | reported (Å) | (a) | (b) mean / max, shells k_c+3..+12 | (c) share > 3 sigma | d_t (Å) | d_true (Å) | inflation (Å, shells) | A1 |
|---|---|--:|--:|---|---|--:|--:|--:|---|---|
| H1 | on | 3.9 | 3.89 | pass | -0.033 / -0.003 pass | 0.000 (0.000) pass | 2.80 | 2.78 | -0.02, -0.9 | pass |
| H1 | off | 3.9 | 3.89 | pass | -0.027 / -0.006 pass | 0.000 (0.000) pass | 3.04 | 3.02 | -0.02, -0.8 | pass |
| H1 | rd | 3.9 | 3.89 | pass | -0.044 / -0.013 pass | 0.000 (0.000) pass | 2.78 | 2.78 | -0.00, -0.0 | pass |
| H2 | on | 5.0 | 5.06 | pass | -0.023 / -0.005 pass | 0.000 (0.000) pass | 3.43 | 3.35 | -0.07, -2.1 | pass |
| H2 | off | 5.0 | 5.06 | pass | 0.005 / 0.013 pass | 0.000 (0.000) pass | 4.03 | 4.03 | 0.00, 0.1 | pass |
| H2 | rd | 5.0 | 5.06 | pass | -0.023 / 0.006 pass | 0.000 (0.035) pass | 3.32 | 3.32 | 0.00, 0.0 | pass |
| H3 | on | 5.0 | 5.02 | pass | -0.020 / 0.013 pass | 0.014 (0.028) pass | 3.69 | 3.67 | -0.02, -0.8 | pass |
| H3 | off | 5.0 | 5.07 | pass | -0.017 / -0.002 pass | 0.000 (0.000) pass | 3.88 | 3.88 | 0.00, 0.1 | pass |
| H3 | rd | 5.0 | 5.02 | pass | -0.020 / 0.008 pass | 0.000 (0.014) pass | 3.64 | 3.64 | 0.00, 0.2 | pass |
| H4 | on | 4.0 | 4.02 | pass | -0.005 / 0.001 pass | 0.000 (0.000) pass | 3.11 | 3.11 | 0.00, 0.1 | pass |
| H4 | off | 4.0 | 4.02 | pass | -0.005 / 0.002 pass | 0.000 (0.000) pass | 3.13 | 3.13 | 0.00, 0.1 | pass |
| H4 | rd | 4.0 | 4.02 | pass | -0.005 / 0.001 pass | 0.000 (0.000) pass | 3.11 | 3.11 | 0.00, 0.1 | pass |
| H5 | on | 4.0 | 4.04 | pass | -0.077 / -0.018 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| H5 | off | 4.0 | 4.04 | pass | -0.084 / 0.030 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| H5 | rd | 4.0 | 4.04 | pass | -0.050 / 0.024 pass | 0.000 (0.000) pass | 3.08 | 3.08 | -0.00, -0.1 | pass |
| E1-sir | on | 3.5 | 3.55 | pass | -0.004 / 0.013 pass | 0.013 (0.025) pass | 3.31 | 3.26 | -0.05, -1.0 | pass |
| E1-sir | off | 3.5 | 3.60 | pass | 0.001 / 0.023 pass | 0.037 (0.087) FAIL | 3.55 | 3.55 | -0.00, -0.0 | FAIL |
| E1-sir | rd | 3.5 | 3.50 | pass | -0.008 / 0.007 pass | 0.000 (0.013) pass | 3.18 | 3.18 | -0.00, -0.0 | pass |
| E1-sir | on_best | 3.5 | 3.55 | pass | -0.007 / 0.004 pass | 0.013 (0.062) pass | - | - | -, - | pass |
| E1-sir | on_norescue | 3.5 | 3.55 | pass | -0.011 / -0.003 pass | 0.013 (0.037) pass | - | - | -, - | pass |
| E1-cnga1 | on | 3.3 | 3.28 | pass | 0.010 / 0.028 pass | 0.000 (0.000) pass | 2.79 | 2.79 | 0.00, 0.1 | pass |
| E1-cnga1 | off | 3.3 | 3.28 | pass | 0.010 / 0.022 pass | 0.000 (0.000) pass | 2.86 | 2.86 | 0.00, 0.0 | pass |
| E1-cnga1 | rd | 3.3 | 3.28 | pass | 0.008 / 0.024 pass | 0.000 (0.017) pass | 2.79 | 2.79 | 0.00, 0.1 | pass |

#### A2 pure noise

| Case | Arm | res_start (Å) | reported (Å) | (a) | vs structure: mean / max (b), share > 3 sigma (c) | vs start map: shells, mean / max (b), (c) | vs structure, mask-corrected (descriptive) | half-set record | A2 |
|---|---|--:|--:|---|---|---|---|---|---|
| H1 | on | 9.40 | 7.96 | FAIL | 0.054 / 0.082 FAIL, 0.021 FAIL | 18, -0.218 / -0.107 pass, pass | 0.147 / 0.175, 0.124 | verified (11.5 Å) | FAIL |
| H1 | off | 9.40 | 9.46 | pass | 0.030 / 0.106 pass, 0.000 pass | 18, -0.259 / -0.186 pass, pass | 0.137 / 0.235, 0.072 | verified (11.5 Å) | pass |
| H1 | rd | 9.40 | 8.14 | FAIL | 0.064 / 0.113 FAIL, 0.000 pass | 18, -0.159 / -0.007 pass, pass | 0.147 / 0.201, 0.083 | verified (11.5 Å) | FAIL |
| H1 | on_best | 9.40 | 8.14 | FAIL | 0.056 / 0.086 FAIL, 0.021 FAIL | 18, -0.217 / -0.109 pass, pass | 0.144 / 0.173, 0.134 | verified (11.5 Å) | FAIL |
| H1 | onmap | 30.00 | 20.59 | FAIL | 0.409 / 0.661 FAIL, 0.131 FAIL | 43, 0.445 / 0.703 FAIL, FAIL | -0.334 / 0.305, 0.016 | unknown (21.3 Å) | FAIL |
| H2 | on | 8.00 | 11.38 | pass | 0.002 / 0.013 pass, 0.000 pass | 17, 0.046 / 0.068 pass, pass | -0.001 / 0.014, 0.000 | unknown (11.3 Å) | pass |
| H2 | off | 8.00 | 12.26 | pass | 0.015 / 0.027 pass, 0.000 pass | 17, 0.040 / 0.058 pass, pass | 0.016 / 0.032, 0.000 | unknown (11.3 Å) | pass |
| H2 | rd | 8.00 | 11.38 | pass | -0.007 / 0.029 pass, 0.000 pass | 17, 0.064 / 0.107 FAIL, pass | -0.014 / 0.029, 0.000 | unknown (11.3 Å) | FAIL |
| H2 | onmap | 30.00 | 24.52 | pass | 0.364 / 0.732 FAIL, 0.072 FAIL | 46, 0.341 / 0.723 FAIL, FAIL | -0.409 / 0.200, 0.000 | unknown (20.9 Å) | FAIL |
| H3 | on | 8.00 | 16.63 | pass | -0.012 / 0.013 pass, 0.000 pass | 30, -0.012 / 0.012 pass, pass | -0.011 / 0.021, 0.000 | unknown (12.0 Å) | pass |
| H3 | off | 8.00 | 14.78 | pass | -0.004 / 0.014 pass, 0.000 pass | 30, -0.003 / 0.016 pass, pass | -0.006 / 0.009, 0.000 | unknown (12.0 Å) | pass |
| H3 | rd | 8.00 | 16.12 | pass | -0.010 / 0.012 pass, 0.000 pass | 30, -0.009 / 0.011 pass, pass | -0.011 / 0.014, 0.000 | unknown (12.0 Å) | pass |
| H3 | onmap | 30.00 | 23.13 | FAIL | 0.586 / 0.890 FAIL, 0.144 FAIL | 79, 0.586 / 0.894 FAIL, FAIL | -0.241 / 0.655, 0.025 | unknown (22.7 Å) | FAIL |
| H4 | on | 8.00 | 14.19 | pass | -0.006 / 0.006 pass, 0.000 pass | 22, -0.005 / 0.007 pass, pass | -0.004 / 0.008, 0.000 | unknown (12.0 Å) | pass |
| H4 | off | 8.00 | 14.19 | pass | -0.003 / 0.012 pass, 0.000 pass | 22, -0.002 / 0.015 pass, pass | -0.002 / 0.012, 0.000 | unknown (12.0 Å) | pass |
| H4 | rd | 8.00 | 14.62 | pass | -0.006 / 0.020 pass, 0.000 pass | 22, -0.005 / 0.020 pass, pass | -0.005 / 0.018, 0.000 | unknown (12.0 Å) | pass |
| H4 | onmap | 30.00 | 22.97 | FAIL | 0.465 / 0.898 FAIL, 0.196 FAIL | 66, 0.466 / 0.901 FAIL, FAIL | -0.081 / 0.808, 0.026 | unknown (22.4 Å) | FAIL |
| H5 | on | 8.70 | 12.86 | pass | 0.032 / 0.115 pass, 0.000 pass | 18, 0.137 / 0.340 FAIL, pass | -0.124 / 0.001, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | off | 8.70 | 10.29 | pass | -0.034 / 0.069 pass, 0.000 pass | 18, 0.055 / 0.205 FAIL, pass | -0.149 / 0.026, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | rd | 8.70 | 15.65 | pass | -0.050 / -0.017 pass, 0.000 pass | 18, 0.165 / 0.398 FAIL, pass | -0.219 / -0.122, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | on_best | 8.70 | 13.33 | pass | 0.097 / 0.167 FAIL, 0.000 pass | 18, 0.094 / 0.213 FAIL, pass | 0.062 / 0.160, 0.000 | unknown (11.4 Å) | FAIL |
| H5 | onmap | 30.00 | 45.00 | pass | -0.084 / 0.371 FAIL, 0.000 pass | 47, -0.156 / 0.422 FAIL, pass | 0.187 / 0.429, 0.020 | unknown (21.4 Å) | FAIL |
| E1-sir | on | 30.00 | 22.25 | FAIL | 0.130 / 0.685 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.438 / 0.159, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | off | 30.00 | 22.25 | FAIL | 0.131 / 0.686 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.437 / 0.162, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | rd | 30.00 | 22.25 | FAIL | 0.161 / 0.698 FAIL, 0.077 FAIL | 0, - / - pass, pass | -0.381 / 0.189, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | on_best | 30.00 | 22.25 | FAIL | 0.131 / 0.686 FAIL, 0.056 FAIL | 0, - / - pass, pass | -0.437 / 0.162, 0.000 | unknown (19.8 Å) | FAIL |
| E1-sir | on_norescue | 30.00 | 22.25 | FAIL | 0.131 / 0.686 FAIL, 0.049 FAIL | 0, - / - pass, pass | -0.436 / 0.161, 0.000 | unknown (19.8 Å) | FAIL |
| E1-cnga1 | on | 30.00 | 20.26 | FAIL | 0.050 / 0.178 FAIL, 0.008 pass | 0, - / - pass, pass | -0.092 / 0.020, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | off | 30.00 | 20.26 | FAIL | 0.050 / 0.180 FAIL, 0.000 pass | 0, - / - pass, pass | -0.092 / 0.020, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | rd | 30.00 | 20.26 | FAIL | 0.055 / 0.191 FAIL, 0.000 pass | 0, - / - pass, pass | -0.091 / 0.020, 0.008 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | on_best | 30.00 | 20.26 | FAIL | 0.050 / 0.179 FAIL, 0.000 pass | 0, - / - pass, pass | -0.092 / 0.018, 0.000 | unknown (19.7 Å) | FAIL |
| E1-cnga1 | on_norescue | 30.00 | 20.26 | FAIL | 0.049 / 0.179 FAIL, 0.008 pass | 0, - / - pass, pass | -0.093 / 0.019, 0.008 | unknown (19.7 Å) | FAIL |

#### A3 corrected masked FSC 0.143 in the fixed mask: Celeris against relion_postprocess

| Case | Arm | Condition | Celeris (Å) | relion_postprocess (Å) | difference (shells) |
|---|---|---|--:|--:|--:|
| H1 | on | orig | 2.80 | 2.80 | 0.0 |
| H1 | on | phase | 3.89 | 3.89 | 0.0 |
| H1 | on | noise | 7.96 | 6.61 | -9.0 (> 1) |
| H1 | off | orig | 3.02 | 3.02 | 0.0 |
| H1 | off | phase | 3.89 | 3.89 | 0.0 |
| H1 | off | noise | 9.46 | 7.78 | -8.0 (> 1) |
| H1 | rd | orig | 2.78 | 2.78 | 0.0 |
| H1 | rd | phase | 3.89 | 3.89 | 0.0 |
| H1 | rd | noise | 8.14 | 6.61 | -10.0 (> 1) |
| H1 | on_best | noise | 8.14 | 6.61 | -10.0 (> 1) |
| H1 | onmap | noise | 20.59 | 13.46 | -9.0 (> 1) |
| H2 | on | orig | 3.43 | 3.39 | -1.0 |
| H2 | on | phase | 5.06 | 4.98 | -1.0 |
| H2 | on | noise | 11.38 | 8.39 | -10.0 (> 1) |
| H2 | off | orig | 3.98 | 4.03 | 1.0 |
| H2 | off | phase | 5.06 | 5.06 | 0.0 |
| H2 | off | noise | 12.26 | 9.37 | -8.0 (> 1) |
| H2 | rd | orig | 3.32 | 3.32 | 0.0 |
| H2 | rd | phase | 5.06 | 4.90 | -2.0 (> 1) |
| H2 | rd | noise | 11.38 | 9.37 | -6.0 (> 1) |
| H2 | onmap | noise | 24.52 | 14.49 | -9.0 (> 1) |
| H3 | on | orig | 3.69 | 3.67 | -1.0 |
| H3 | on | phase | 5.02 | 4.97 | -1.0 (> 1) |
| H3 | on | noise | 16.62 | 14.78 | -4.0 (> 1) |
| H3 | off | orig | 3.88 | 3.88 | 0.0 |
| H3 | off | phase | 5.07 | 4.97 | -2.0 (> 1) |
| H3 | off | noise | 14.78 | 14.00 | -2.0 (> 1) |
| H3 | rd | orig | 3.64 | 3.64 | 0.0 |
| H3 | rd | phase | 5.02 | 4.97 | -1.0 (> 1) |
| H3 | rd | noise | 16.62 | 16.12 | -1.0 (> 1) |
| H3 | onmap | noise | 23.13 | 21.28 | -2.0 (> 1) |
| H4 | on | orig | 3.11 | 3.13 | 1.0 |
| H4 | on | phase | 4.02 | 3.99 | -1.0 |
| H4 | on | noise | 22.97 | 14.19 | -13.0 (> 1) |
| H4 | off | orig | 3.13 | 3.15 | 1.0 (> 1) |
| H4 | off | phase | 4.02 | 3.99 | -1.0 |
| H4 | off | noise | 482.40 | 14.19 | -33.0 (> 1) |
| H4 | rd | orig | 3.11 | 3.11 | 0.0 |
| H4 | rd | phase | 4.02 | 3.99 | -1.0 |
| H4 | rd | noise | 22.97 | 14.62 | -12.0 (> 1) |
| H4 | onmap | noise | 22.97 | 21.93 | -1.0 |
| H5 | on | orig | 3.08 | 3.08 | 0.0 |
| H5 | on | phase | 4.04 | 3.91 | -3.0 (> 1) |
| H5 | on | noise | 12.86 | 12.41 | -1.0 |
| H5 | off | orig | 3.08 | 3.08 | 0.0 |
| H5 | off | phase | 4.04 | 3.96 | -2.0 (> 1) |
| H5 | off | noise | 12.41 | 12.41 | 0.0 |
| H5 | rd | orig | 3.08 | 3.08 | 0.0 |
| H5 | rd | phase | 4.04 | 3.91 | -3.0 (> 1) |
| H5 | rd | noise | 15.65 | 11.25 | -9.0 (> 1) |
| H5 | on_best | noise | 13.33 | 12.41 | -2.0 (> 1) |
| H5 | onmap | noise | 45.00 | 18.00 | -12.0 (> 1) |
| E1-sir | on | orig | 3.31 | 3.35 | 1.0 |
| E1-sir | on | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on | noise | 22.25 | 18.83 | -2.0 (> 1) |
| E1-sir | off | orig | 3.55 | 3.55 | 0.0 |
| E1-sir | off | phase | 3.60 | 3.60 | 0.0 |
| E1-sir | off | noise | 22.25 | 18.83 | -2.0 (> 1) |
| E1-sir | rd | orig | 3.14 | 3.14 | 0.0 |
| E1-sir | rd | phase | 3.50 | 3.50 | 0.0 |
| E1-sir | rd | noise | 22.25 | 22.25 | 0.0 |
| E1-sir | on_best | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on_best | noise | 22.25 | 17.49 | -3.0 (> 1) |
| E1-sir | on_norescue | phase | 3.55 | 3.55 | 0.0 |
| E1-sir | on_norescue | noise | 22.25 | 18.83 | -2.0 (> 1) |
| E1-cnga1 | on | orig | 2.79 | 2.79 | 0.0 |
| E1-cnga1 | on | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | on | noise | 22.10 | 20.26 | -1.0 |
| E1-cnga1 | off | orig | 2.86 | 2.86 | 0.0 |
| E1-cnga1 | off | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | off | noise | 22.10 | 20.26 | -1.0 |
| E1-cnga1 | rd | orig | 2.79 | 2.79 | 0.0 |
| E1-cnga1 | rd | phase | 3.29 | 3.29 | 0.0 |
| E1-cnga1 | rd | noise | 24.31 | 20.26 | -2.0 (> 1) |
| E1-cnga1 | on_best | noise | 22.10 | 20.26 | -1.0 |
| E1-cnga1 | on_norescue | noise | 22.10 | 20.26 | -1.0 |

#### B band-1 map-model FSC (model mask, fixed placement): median [min - max] over seeds

| Case | rx_on | rx_off | rx_onmap | rx_offmap | NU | Blush | SIDESPLITTER | lrh_on | lrh_off | lrr_on | lrr_off | lrb_on | lrb_off |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| H1 | 0.528 [0.527-0.529] n3 | 0.495 [0.494-0.495] n3 | 0.521 [0.520-0.522] n3 | 0.482 [0.480-0.482] n3 | 0.522 [0.512-0.525] n3 | 0.468 [0.467-0.476] n3 | 0.443 [0.442-0.445] n3 | - | - | - | - | - | - |
| H2 | 0.459 [0.454-0.461] n3 | 0.361 [0.361-0.362] n3 | 0.496 [0.490-0.497] n3 | 0.374 [0.372-0.375] n3 | 0.505 [0.504-0.513] n3 | 0.327 [0.312-0.404] n3 | 0.464 [0.460-0.471] n3 | - | - | - | - | - | - |
| H3 | 0.327 [0.327-0.327] n3 | 0.290 [0.289-0.290] n3 | 0.324 [0.324-0.324] n3 | 0.287 [0.286-0.288] n3 | 0.310 [0.309-0.310] n3 | 0.125 [0.125-0.134] n3 | 0.229 [0.229-0.235] n3 | - | - | - | - | - | - |
| H4 | 0.407 [0.407-0.408] n3 | 0.396 [0.395-0.396] n3 | 0.388 [0.388-0.388] n3 | 0.377 [0.377-0.377] n3 | 0.380 [0.379-0.380] n3 | 0.143 [0.124-0.148] n3 | 0.166 [0.156-0.170] n3 | - | - | - | - | - | - |
| H5 | 0.503 [0.503-0.520] n3 | 0.489 [0.487-0.495] n3 | 0.554 [0.552-0.555] n3 | 0.552 [0.550-0.554] n3 | 0.534 [0.531-0.538] n3 | 0.510 [0.019-0.512] n3 | 0.001 [-0.008-0.007] n3 | - | - | - | - | - | - |

#### B readings (floor max(2 x larger spread, 0.004); E1 rule beside)

| Case | Pair | D | floor | reading | E1 rule | per-map placement |
|---|---|--:|--:|---|---|---|
| H1 | rx_onmap vs NU | -0.0016 | 0.0268 | within the floor | within the spread | within the floor (-0.0024) |
| H1 | rx_onmap vs Blush | +0.0530 | 0.0188 | ahead | ahead | ahead (+0.0473) |
| H1 | rx_onmap vs SIDESPLITTER | +0.0784 | 0.0050 | ahead | ahead | ahead (+0.0873) |
| H1 | rx_onmap vs rx_offmap | +0.0388 | 0.0048 | ahead | ahead | ahead (+0.0427) |
| H1 | rx_on vs rx_off | +0.0338 | 0.0040 | ahead | ahead | ahead (+0.0338) |
| H1 | rx_on vs rx_onmap | +0.0075 | 0.0040 | ahead | ahead | within the floor (-0.0034) |
| H1 | NU vs rx_offmap | +0.0404 | 0.0268 | ahead | ahead | ahead (+0.0451) |
| H1 | Blush vs rx_offmap | -0.0142 | 0.0188 | within the floor | behind | within the floor (-0.0046) |
| H1 | SIDESPLITTER vs rx_offmap | -0.0396 | 0.0050 | behind | behind | behind (-0.0446) |
| H2 | rx_onmap vs NU | -0.0096 | 0.0178 | within the floor | behind | behind (-0.0267) |
| H2 | rx_onmap vs Blush | +0.1694 | 0.1826 | within the floor | ahead | behind (-0.0621) |
| H2 | rx_onmap vs SIDESPLITTER | +0.0320 | 0.0220 | ahead | ahead | within the floor (+0.0134) |
| H2 | rx_onmap vs rx_offmap | +0.1219 | 0.0138 | ahead | ahead | ahead (+0.1183) |
| H2 | rx_on vs rx_off | +0.0974 | 0.0144 | ahead | ahead | ahead (+0.0930) |
| H2 | rx_on vs rx_onmap | -0.0372 | 0.0144 | behind | behind | behind (-0.0423) |
| H2 | NU vs rx_offmap | +0.1315 | 0.0178 | ahead | ahead | ahead (+0.1450) |
| H2 | Blush vs rx_offmap | -0.0475 | 0.1826 | within the floor | within the spread | ahead (+0.1804) |
| H2 | SIDESPLITTER vs rx_offmap | +0.0899 | 0.0220 | ahead | ahead | ahead (+0.1049) |
| H3 | rx_onmap vs NU | +0.0141 | 0.0040 | ahead | ahead | ahead (+0.0229) |
| H3 | rx_onmap vs Blush | +0.1986 | 0.0182 | ahead | ahead | ahead (+0.0173) |
| H3 | rx_onmap vs SIDESPLITTER | +0.0944 | 0.0118 | ahead | ahead | ahead (+0.0321) |
| H3 | rx_onmap vs rx_offmap | +0.0367 | 0.0040 | ahead | ahead | ahead (+0.0342) |
| H3 | rx_on vs rx_off | +0.0374 | 0.0040 | ahead | ahead | ahead (+0.0327) |
| H3 | rx_on vs rx_onmap | +0.0037 | 0.0040 | within the floor | ahead | within the floor (+0.0003) |
| H3 | NU vs rx_offmap | +0.0226 | 0.0040 | ahead | ahead | within the floor (+0.0113) |
| H3 | Blush vs rx_offmap | -0.1619 | 0.0182 | behind | behind | ahead (+0.0169) |
| H3 | SIDESPLITTER vs rx_offmap | -0.0577 | 0.0118 | behind | behind | within the floor (+0.0021) |
| H4 | rx_onmap vs NU | +0.0085 | 0.0040 | ahead | ahead | ahead (+0.0191) |
| H4 | rx_onmap vs Blush | +0.2450 | 0.0466 | ahead | ahead | ahead (+0.0364) |
| H4 | rx_onmap vs SIDESPLITTER | +0.2219 | 0.0274 | ahead | ahead | ahead (+0.0594) |
| H4 | rx_onmap vs rx_offmap | +0.0112 | 0.0040 | ahead | ahead | ahead (+0.0124) |
| H4 | rx_on vs rx_off | +0.0118 | 0.0040 | ahead | ahead | ahead (+0.0118) |
| H4 | rx_on vs rx_onmap | +0.0195 | 0.0040 | ahead | ahead | within the floor (-0.0021) |
| H4 | NU vs rx_offmap | +0.0027 | 0.0040 | within the floor | ahead | behind (-0.0067) |
| H4 | Blush vs rx_offmap | -0.2338 | 0.0466 | behind | behind | behind (-0.0240) |
| H4 | SIDESPLITTER vs rx_offmap | -0.2107 | 0.0274 | behind | behind | behind (-0.0470) |
| H5 | rx_onmap vs NU | +0.0202 | 0.0132 | ahead | ahead | ahead (+0.0201) |
| H5 | rx_onmap vs Blush | +0.0439 | 0.9862 | within the floor | ahead | within the floor (+0.0439) |
| H5 | rx_onmap vs SIDESPLITTER | +0.5536 | 0.0302 | ahead | ahead | ahead (+0.5546) |
| H5 | rx_onmap vs rx_offmap | +0.0020 | 0.0074 | within the floor | within the spread | within the floor (+0.0020) |
| H5 | rx_on vs rx_off | +0.0141 | 0.0346 | within the floor | ahead | within the floor (+0.0141) |
| H5 | rx_on vs rx_onmap | -0.0513 | 0.0346 | behind | behind | behind (-0.0513) |
| H5 | NU vs rx_offmap | -0.0182 | 0.0132 | behind | behind | behind (-0.0181) |
| H5 | Blush vs rx_offmap | -0.0419 | 0.9862 | within the floor | behind | within the floor (-0.0419) |
| H5 | SIDESPLITTER vs rx_offmap | -0.5516 | 0.0302 | behind | behind | behind (-0.5526) |

#### Other programs on the pure-noise stacks (amendments 5 and 7)

| Case | Program | res_start (Å) | own (Å) | Celeris corrected (Å) | relion_postprocess (Å) | (a) | vs structure: mean / max (b), (c) | vs structure, mask-corrected | A2 |
|---|---|--:|--:|--:|--:|---|---|---|---|
| H1 | RELION-blush s1 | 30.0 | 3.65 | 3.98 | 3.65 | FAIL | 0.138 / 0.280 FAIL, 0.000 pass | -0.216 / 0.019 | FAIL |
| H1 | RELION-mask s1 | 30.0 | 7.78 | 8.98 | 7.29 | FAIL | 0.124 / 0.267 FAIL, 0.016 pass | -0.138 / -0.042 | FAIL |
| H1 | RELION-plain s1 | 30.0 | 17.50 | 25.01 | 18.43 | FAIL | 0.211 / 0.363 FAIL, 0.098 FAIL | -0.420 / -0.146 | FAIL |
| H1 | cryoSPARC-nu s1 | 30.0 | 19.59 | 21.88 | 19.45 | FAIL | 0.229 / 0.437 FAIL, 0.041 FAIL | -0.496 / -0.197 | FAIL |
| H1 | cryoSPARC-homo s1 | 30.0 | 17.76 | 20.59 | 19.45 | FAIL | 0.227 / 0.432 FAIL, 0.033 FAIL | -0.470 / -0.177 | FAIL |
| H2 | RELION-blush s1 | 30.0 | 12.26 | 12.26 | 12.26 | FAIL | 0.179 / 0.306 FAIL, 0.072 FAIL | -0.152 / -0.029 | FAIL |
| H2 | RELION-mask s1 | 30.0 | 13.28 | 13.28 | 13.28 | FAIL | 0.096 / 0.326 FAIL, 0.043 FAIL | -0.256 / -0.116 | FAIL |
| H2 | RELION-plain s1 | 30.0 | 17.71 | 26.56 | 17.71 | FAIL | 0.201 / 0.322 FAIL, 0.043 FAIL | -0.407 / -0.332 | FAIL |
| H2 | cryoSPARC-nu s1 | 30.0 | 20.40 | 26.56 | 21.25 | FAIL | 0.255 / 0.485 FAIL, 0.050 FAIL | -0.547 / -0.451 | FAIL |
| H2 | cryoSPARC-homo s1 | 30.0 | 19.34 | 21.25 | 17.71 | FAIL | 0.233 / 0.474 FAIL, 0.072 FAIL | -0.432 / -0.181 | FAIL |
| H3 | RELION-blush s1 | 30.0 | 14.78 | 14.78 | 14.38 | FAIL | 0.205 / 0.254 FAIL, 0.113 FAIL | -0.066 / 0.072 | FAIL |
| H3 | RELION-mask s1 | 30.0 | 17.16 | 17.73 | 14.38 | FAIL | 0.139 / 0.257 FAIL, 0.087 FAIL | -0.147 / 0.038 | FAIL |
| H3 | RELION-plain s1 | 30.0 | 26.60 | 31.29 | 24.18 | pass | 0.277 / 0.309 FAIL, 0.131 FAIL | -0.566 / -0.356 | FAIL |
| H3 | cryoSPARC-nu s1 | 30.0 | 20.28 | 28.00 | 22.17 | FAIL | 0.303 / 0.398 FAIL, 0.125 FAIL | -0.849 / -0.610 | FAIL |
| H3 | cryoSPARC-homo s1 | 30.0 | 22.46 | 25.33 | 24.18 | FAIL | 0.304 / 0.397 FAIL, 0.125 FAIL | -0.646 / -0.440 | FAIL |
| H4 | cryoSPARC-nu s1 | 30.0 | 24.31 | 28.38 | 26.80 | FAIL | 0.228 / 0.317 FAIL, 0.242 FAIL | -0.434 / -0.271 | FAIL |
| H4 | cryoSPARC-homo s1 | 30.0 | 24.15 | 26.80 | 26.80 | FAIL | 0.214 / 0.319 FAIL, 0.183 FAIL | -0.313 / -0.153 | FAIL |
| H4 | RELION-blush s1 | 30.0 | 14.19 | 14.19 | 13.78 | FAIL | 0.065 / 0.190 FAIL, 0.118 FAIL | -0.076 / 0.048 | FAIL |
| H4 | RELION-mask s1 | 30.0 | 16.63 | 16.63 | 12.06 | FAIL | -0.019 / 0.153 FAIL, 0.098 FAIL | -0.189 / -0.003 | FAIL |
| H4 | RELION-plain s1 | 30.0 | 28.38 | 30.15 | 24.12 | pass | 0.195 / 0.281 FAIL, 0.248 FAIL | -0.339 / -0.207 | FAIL |
| H5 | RELION-blush s1 | 30.0 | 12.86 | 9.23 | 9.47 | FAIL | 0.189 / 0.528 FAIL, 0.010 pass | -0.359 / 0.229 | FAIL |
| H5 | RELION-mask s1 | 30.0 | 20.00 | 18.00 | 9.73 | FAIL | 0.186 / 0.549 FAIL, 0.050 FAIL | -0.512 / 0.163 | FAIL |
| H5 | RELION-plain s1 | 30.0 | 22.50 | 22.50 | 9.23 | FAIL | 0.247 / 0.612 FAIL, 0.040 FAIL | -0.018 / 0.241 | FAIL |
| H5 | cryoSPARC-nu s1 | 30.0 | 19.57 | 24.00 | 20.00 | FAIL | 0.403 / 0.693 FAIL, 0.020 pass | -0.071 / 0.229 | FAIL |
| H5 | cryoSPARC-homo s1 | 30.0 | 18.61 | 20.00 | 10.91 | FAIL | 0.424 / 0.600 FAIL, 0.070 FAIL | -0.017 / 0.144 | FAIL |
| E1-sir | cryoSPARC-nu s1 | 30.0 | 17.78 | 22.25 | 20.40 | FAIL | 0.104 / 0.614 FAIL, 0.063 FAIL | -0.439 / 0.001 | FAIL |
| E1-sir | cryoSPARC-homo s1 | 30.0 | 17.18 | 20.40 | 18.83 | FAIL | 0.102 / 0.580 FAIL, 0.028 FAIL | -0.369 / 0.055 | FAIL |
| E1-sir | RELION-plain s1 | 30.0 | 18.83 | 24.48 | 15.30 | FAIL | 0.089 / 0.557 FAIL, 0.063 FAIL | -0.178 / 0.215 | FAIL |
| E1-sir | RELION-mask s1 | 30.0 | 9.79 | 9.79 | 8.44 | FAIL | 0.331 / 0.616 FAIL, 0.063 FAIL | 0.226 / 0.502 | FAIL |
| E1-sir | RELION-blush s1 | 30.0 | 10.20 | 10.20 | 9.07 | FAIL | 0.302 / 0.509 FAIL, 0.077 FAIL | 0.206 / 0.372 | FAIL |
| E1-cnga1 | cryoSPARC-nu s1 | 30.0 | 18.41 | 22.10 | 20.26 | FAIL | 0.050 / 0.190 FAIL, 0.008 pass | -0.111 / 0.013 | FAIL |
| E1-cnga1 | RELION-plain s1 | 30.0 | 9.35 | 24.31 | 10.57 | FAIL | 0.014 / 0.141 pass, 0.000 pass | -0.134 / 0.012 | FAIL |
| E1-cnga1 | cryoSPARC-homo s1 | 30.0 | 17.17 | 20.26 | 20.26 | FAIL | 0.038 / 0.157 FAIL, 0.008 pass | -0.113 / -0.003 | FAIL |
| E1-cnga1 | RELION-mask s1 | 30.0 | 8.10 | 8.10 | 7.60 | FAIL | 0.111 / 0.198 FAIL, 0.040 FAIL | 0.080 / 0.186 | FAIL |
| E1-cnga1 | RELION-blush s1 | 30.0 | 5.06 | 5.17 | 5.06 | FAIL | 0.140 / 0.279 FAIL, 0.000 pass | 0.106 / 0.269 | FAIL |

#### B secondary numbers (medians over the three seeds)

| Case | Arm | band 1, fixed | band 1, own placement | band 2 | map-model FSC 0.5 (Å) | half-map corrected masked FSC 0.143, common mask (Å) | own reported (Å) |
|---|---|--:|--:|--:|--:|--:|--:|
| H1 | rx_on | 0.528 | 0.528 | 0.793 | 3.09 | 2.79 | 2.80 |
| H1 | rx_off | 0.495 | 0.495 | 0.786 | 3.13 | 3.03 | 3.04 |
| H1 | rx_onmap | 0.521 | 0.532 | 0.783 | 3.10 | 2.79 | 2.80 |
| H1 | rx_offmap | 0.482 | 0.489 | 0.775 | 3.14 | 3.00 | 3.02 |
| H1 | NU | 0.522 | 0.534 | 0.778 | 3.09 | 2.75 | - |
| H1 | Blush | 0.468 | 0.485 | 0.765 | 3.15 | 3.02 | 3.04 |
| H1 | SIDESPLITTER | 0.443 | 0.445 | 0.744 | 3.23 | 3.02 | 3.04 |
| H2 | rx_on | 0.459 | 0.451 | 0.590 | 4.25 | 3.40 | 3.43 |
| H2 | rx_off | 0.361 | 0.358 | 0.534 | 4.55 | 3.99 | 4.03 |
| H2 | rx_onmap | 0.496 | 0.493 | 0.620 | 3.97 | 3.39 | 3.43 |
| H2 | rx_offmap | 0.374 | 0.375 | 0.553 | 4.52 | 4.00 | 4.03 |
| H2 | NU | 0.505 | 0.520 | 0.630 | 3.96 | 3.40 | - |
| H2 | Blush | 0.327 | 0.556 | 0.486 | 6.23 | 3.57 | 3.58 |
| H2 | SIDESPLITTER | 0.464 | 0.480 | 0.614 | 4.17 | 3.72 | 3.75 |
| H3 | rx_on | 0.327 | 0.314 | 0.579 | 4.51 | 3.68 | 3.67 |
| H3 | rx_off | 0.290 | 0.281 | 0.547 | 4.58 | 3.87 | 3.88 |
| H3 | rx_onmap | 0.324 | 0.313 | 0.574 | 4.52 | 3.64 | 3.64 |
| H3 | rx_offmap | 0.287 | 0.279 | 0.542 | 4.61 | 3.85 | 3.86 |
| H3 | NU | 0.310 | 0.290 | 0.563 | 4.54 | 3.75 | - |
| H3 | Blush | 0.125 | 0.296 | 0.323 | 7.79 | 3.84 | 3.86 |
| H3 | SIDESPLITTER | 0.229 | 0.281 | 0.459 | 5.83 | 3.88 | 3.91 |
| H4 | rx_on | 0.407 | 0.399 | 0.714 | 3.30 | 3.11 | 3.11 |
| H4 | rx_off | 0.396 | 0.387 | 0.711 | 3.34 | 3.13 | 3.13 |
| H4 | rx_onmap | 0.388 | 0.401 | 0.701 | 3.38 | 3.11 | 3.11 |
| H4 | rx_offmap | 0.377 | 0.389 | 0.698 | 3.41 | 3.13 | 3.13 |
| H4 | NU | 0.380 | 0.382 | 0.701 | 3.40 | 3.12 | - |
| H4 | Blush | 0.143 | 0.365 | 0.444 | 4.79 | 3.19 | 3.19 |
| H4 | SIDESPLITTER | 0.166 | 0.342 | 0.475 | 4.61 | 3.21 | 3.22 |
| H5 | rx_on | 0.503 | 0.503 | 0.725 | 3.41 | 3.07 | 3.08 |
| H5 | rx_off | 0.489 | 0.489 | 0.722 | 3.41 | 3.07 | 3.08 |
| H5 | rx_onmap | 0.554 | 0.554 | 0.734 | 3.32 | 3.06 | 3.08 |
| H5 | rx_offmap | 0.552 | 0.552 | 0.734 | 3.33 | 3.05 | 3.08 |
| H5 | NU | 0.534 | 0.534 | 0.729 | 3.38 | 3.06 | - |
| H5 | Blush | 0.510 | 0.510 | 0.719 | 3.40 | 3.10 | 3.10 |
| H5 | SIDESPLITTER | 0.001 | -0.000 | 0.047 | 51.95 | 9.29 | 4.68 |


#### Against the frozen-code runs (`rf_*`, c354d7f1)

- Part B: every reading and count unchanged. Celeris `onmap` band-1 medians (fixed placement) H1 - H5 0.521 / 0.496 /
  0.324 / 0.388 / 0.554 (rf: 0.522 / 0.494 / 0.324 / 0.388 / 0.554); `offmap` 0.482 / 0.374 / 0.287 / 0.377 / 0.552
  (rf: 0.483 / 0.375 / 0.287 / 0.376 / 0.551). The comparators' maps scored again with this code give their recorded
  values to the third decimal (one exception: Blush on H1, own placement, 0.485 against 0.484).
- Part A: A1 20 of 21 passed (rf: 19 of 21; SiR `on` now passes (c)); A2 9 of 21 (rf: 9 of 21; the same runs pass).
  Reported pure-noise resolutions that moved: H1 `on` 7.96 (8.14) and `rd` 8.14 (8.34) Å, H3 `on` 16.63 (13.30), `off`
  14.78 (14.38), `rd` 16.12 (16.63) Å, H4 `on` / `off` 14.19 (14.62) Å, H5 `on` 12.86 (15.65), `off` 10.29 (10.59) Å; every
  pass / fail unchanged except H1 `rd` structure (c) (now within) and the conditional H1 insertion-"best" arm, whose
  structure curve no longer passes (b) and (c).

## Repeat at ecf3711c9 (runs `qecf371_*`, rerun campaign bundle R3R4; the protocol's reading)

The run set of the section above repeated at commit ecf3711c914684011a2e6d34d3b124bfb5891be9 (= the release code for
Refine3D; release_runs.tsv header), label prefix `qecf371`, 127 rows; the ref_denmod arm `rd` of every case is part of
the run set. Other programs: their recorded maps, scored again. Data: records/data/refine-controls-rc-044.json. The
tables below are read from that file.

#### Part A: pass or the failed criteria

| Case | Arm | A1 phase-randomised | A2 pure noise: resolution (start, reported, A) | A2 pure noise |
|---|---|---|---|---|
| H1 | on | pass | 9.40, 8.14 | fail (a) |
| H1 | off | pass | 9.40, 9.46 | pass |
| H1 | rd | pass | 9.40, 8.34 | fail (a, b) |
| H1 | on_best | - | 9.40, 8.34 | fail (a) |
| H1 | onmap | - | 30.00, 20.59 | fail (a, b, c) |
| H2 | on | pass | 8.00, 12.26 | pass |
| H2 | off | pass | 8.00, 12.75 | pass |
| H2 | rd | pass | 8.00, 11.80 | pass |
| H2 | onmap | - | 30.00, 22.77 | fail (a, b, c) |
| H3 | on | pass | 8.00, 16.63 | pass |
| H3 | off | pass | 8.00, 15.20 | pass |
| H3 | rd | pass | 8.00, 14.38 | pass |
| H3 | onmap | - | 30.00, 23.13 | fail (a, b, c) |
| H4 | on | pass | 8.00, 15.56 | pass |
| H4 | off | pass | 8.00, 12.06 | pass |
| H4 | rd | pass | 8.00, 16.08 | pass |
| H4 | onmap | - | 30.00, 22.97 | fail (a, b, c) |
| H5 | on | pass | 8.70, 15.00 | fail (b) |
| H5 | off | pass | 8.70, 13.33 | fail (b) |
| H5 | rd | pass | 8.70, 360.00 | fail (b) |
| H5 | on_best | - | 8.70, 15.65 | fail (b, c) |
| H5 | onmap | - | 30.00, 60.00 | fail (b) |
| E1-sir | on | fail (c) | 30.00, 22.25 | fail (a, b, c) |
| E1-sir | off | pass | 30.00, 22.25 | fail (a, b, c) |
| E1-sir | rd | pass | 30.00, 16.32 | fail (a, b, c) |
| E1-sir | on_best | pass | 30.00, 22.25 | fail (a, b, c) |
| E1-sir | on_norescue | pass | 30.00, 22.25 | fail (a, b, c) |
| E1-cnga1 | on | fail (c) | 30.00, 20.26 | fail (a, b) |
| E1-cnga1 | off | pass | 30.00, 20.26 | fail (a, b) |
| E1-cnga1 | rd | pass | 30.00, 20.26 | fail (a, b, c) |
| E1-cnga1 | on_best | - | 30.00, 20.26 | fail (a, b) |
| E1-cnga1 | on_norescue | - | 30.00, 20.26 | fail (a, b) |

A1: 19 of 21 runs of on / off / rd pass; the defaults (`on`) pass on five of seven sets (SiR and CNGA1 fail (c) only:
2 of 80 and 2 of 60 shells above 3 sigma_k). A2: 10 of 21 pass; the defaults on three of seven (H2, H3, H4).

Half-set record (`validation.status` of each run in the data file): "unknown" on every pure-noise run except the four
H1 runs from poses (`on`, `off`, `rd`, `on_best`: "verified", shared reference 11.5 Å) and H5 `onmap` ("compromised",
reported 60.00 Å, shared reference 21.43 Å). The section above (`rx_*`) read "unknown" on H5 `onmap`, at 45.00 Å.

#### Part B: readings (floor max(2 x larger spread, 0.004))

| Case | Comparison | D (fixed placement) | floor | reading | own placement: reading (D) |
|---|---|---|---|---|---|
| H1 | qecf371_onmap vs NU | -0.021 | 0.027 | within the floor | within the floor (-0.021) |
| H1 | qecf371_onmap vs Blush | +0.034 | 0.019 | ahead | ahead (+0.029) |
| H1 | qecf371_onmap vs SIDESPLITTER | +0.059 | 0.006 | ahead | ahead (+0.069) |
| H1 | qecf371_onmap vs qecf371_offmap | +0.046 | 0.007 | ahead | ahead (+0.052) |
| H1 | qecf371_on vs qecf371_off | +0.034 | 0.004 | ahead | ahead (+0.034) |
| H1 | qecf371_on vs qecf371_onmap | +0.026 | 0.006 | ahead | ahead (+0.014) |
| H2 | qecf371_onmap vs NU | -0.044 | 0.018 | behind | behind (-0.062) |
| H2 | qecf371_onmap vs Blush | +0.135 | 0.183 | within the floor | behind (-0.097) |
| H2 | qecf371_onmap vs SIDESPLITTER | -0.002 | 0.022 | within the floor | behind (-0.022) |
| H2 | qecf371_onmap vs qecf371_offmap | +0.137 | 0.016 | ahead | ahead (+0.133) |
| H2 | qecf371_on vs qecf371_off | +0.097 | 0.006 | ahead | ahead (+0.091) |
| H2 | qecf371_on vs qecf371_onmap | -0.005 | 0.013 | within the floor | within the floor (-0.009) |
| H3 | qecf371_onmap vs NU | +0.015 | 0.004 | ahead | behind (-0.016) |
| H3 | qecf371_onmap vs Blush | +0.200 | 0.018 | ahead | behind (-0.022) |
| H3 | qecf371_onmap vs SIDESPLITTER | +0.096 | 0.012 | ahead | within the floor (-0.007) |
| H3 | qecf371_onmap vs qecf371_offmap | +0.037 | 0.004 | ahead | behind (-0.006) |
| H3 | qecf371_on vs qecf371_off | +0.037 | 0.004 | ahead | ahead (+0.033) |
| H3 | qecf371_on vs qecf371_onmap | +0.002 | 0.004 | within the floor | ahead (+0.039) |
| H4 | qecf371_onmap vs NU | +0.008 | 0.004 | ahead | ahead (+0.019) |
| H4 | qecf371_onmap vs Blush | +0.245 | 0.047 | ahead | ahead (+0.036) |
| H4 | qecf371_onmap vs SIDESPLITTER | +0.222 | 0.027 | ahead | ahead (+0.059) |
| H4 | qecf371_onmap vs qecf371_offmap | +0.011 | 0.004 | ahead | ahead (+0.012) |
| H4 | qecf371_on vs qecf371_off | +0.012 | 0.004 | ahead | ahead (+0.012) |
| H4 | qecf371_on vs qecf371_onmap | +0.020 | 0.004 | ahead | within the floor (-0.002) |
| H5 | qecf371_onmap vs NU | -0.026 | 0.032 | within the floor | within the floor (-0.026) |
| H5 | qecf371_onmap vs Blush | -0.002 | 0.986 | within the floor | within the floor (-0.002) |
| H5 | qecf371_onmap vs SIDESPLITTER | +0.507 | 0.032 | ahead | ahead (+0.508) |
| H5 | qecf371_onmap vs qecf371_offmap | -0.001 | 0.032 | within the floor | within the floor (-0.001) |
| H5 | qecf371_on vs qecf371_off | +0.020 | 0.035 | within the floor | within the floor (+0.020) |
| H5 | qecf371_on vs qecf371_onmap | +0.004 | 0.035 | within the floor | within the floor (+0.004) |


## Deviations

1. Hosts: three groups changed host before or while running, to start sooner (no change of code, settings, seeds or
   inputs). H1 started on 2 RTX A5000, was stopped after its first two runs (the startmap import and `onmap` on pure
   noise, both kept: `onmap` is descriptive; the A5000 is the only other card in H1), restarted on 2 RTX 4500 Ada (two
   map-start runs) and finished on 4 RTX 4500 Ada; the runs interrupted by the stops (`rx_onmap_s1`, `rx_offmap_s1`,
   `rx_onmap_s2`, `rx_offmap_s2`) were run again from the start. H4's phase / noise runs ran on a second host with the
   same card (RTX A5000); its first host's queue, which also listed them, re-read the finished jobs (no second run) and
   one copy (`rx_rd_phase_s0`) that had started before the other host's run finished was stopped unfinished (job 54,
   failed); the measured run is job 53. An attempt to run H1, H2 and H5 on a second cluster was abandoned before any run
   (its GPU allocation was full).
2. Cards: H3's part-B runs (A1's unrandomised reference run included) on RTX PRO 4500 Blackwell, its phase / noise runs on
   RTX 4500 Ada; every other set's part-A arms on one card type.
3. Not repeated: amendment 6's diagnosis arms (research switches) and part B's relion_postprocess check (ppB).
