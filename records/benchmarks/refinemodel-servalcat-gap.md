# RefineModel against Servalcat on the E4 half-map cases: where the free-half gap came from

Post hoc, follows `e4-servalcat-matched-geometry.md`. Data: `records/data/refinemodel-servalcat-gap.json`. Case IDs as there.

## Setup

- Same cases, starts, scorer and statistic as `e4-servalcat-matched-geometry.md` (refined against half map 1, scored against half
  map 2: Phenix 2.1-6048 mtriage masked FSC over 1/(2d) - 1/d, molprobity). Servalcat 0.4.142, `refine_spa_norefmac`, default
  ten cycles, comparator only. Celeris: this branch, RefineModel at its defaults (its own weight trials; nothing uses half map 2).
- Ablations on five cases (E01, E09, E12, E15, E19), one change at a time; then the 16 cases for the chosen change.
- Servalcat's target with one map: Fourier-space likelihood with D and S per shell estimated from the model against that same map,
  one isotropic B per atom with neighbour restraints, weight adjusted until the bond rms Z is in 0.5 - 1.0. No other half enters.

## Findings (five-case ablations, free FSC; medians of the five unless a case is named)

| change | free FSC | geometry (bond A / angle deg / Rama outliers % / clash) |
|---|---|---|
| Celeris default (weight trials) | 0.596 | 0.0044 / 0.85 / 0.10 / 2.5 |
| Celeris fixed map weight 45, 65, 95, 210 | E15 0.803, 0.805, 0.806, 0.806 (default 0.798); E01 0.610, 0.610, 0.613, 0.608 (0.605) | bonds 0.0074 / 0.0097 / 0.0149 / 0.0322 A; angles 1.2 / 1.4 / 1.8 / 3.0 deg |
| Servalcat default | 0.624 | 0.0133 / 1.65 / 2.34 / 17.5 |
| Servalcat, B per atom not refined (`--adp fix`) | E15 0.731 (default 0.845), E01 0.582 (0.637) | 0.0089 / 1.48 / 1.48 / 12.6 |
| Celeris default coordinates with Servalcat's B per atom (`--fix_xyz`) | 0.610 (E15 0.818, E01 0.611) | 0.0048 / 1.22 / 0.10 / 2.5 |
| Celeris, weight 65 + B per atom (penalty 30) | E15 0.832, E01 0.643 (same weight, B per residue: 0.805, 0.610) | unchanged (0.0097 / 1.42) |
| Celeris, weight trials + B per atom (penalty 10 / 30) | E15 0.824 / 0.827, E01 0.647 / 0.648 (default 0.798, 0.605) | 0.0044 - 0.0046 / 0.86 - 0.87 / 0.04 / 1.5 - 1.9 |

Reading: (b) geometry is not the cause: Celeris at weights that give geometry looser than Servalcat's (bonds 0.0149 A, angles 1.8 deg)
gains 0.003 - 0.016 in free FSC and stays 0.03 below. (a, e) The target form and weight are not the main cause either. (c) ADP is:
Celeris wrote one B per residue; with one B per atom, restrained to its residue's (side chains apart from the backbone), the free FSC
rises 0.03 at unchanged geometry and the work - free gap rises from 0.020 to 0.046, i.e. the model-map FSC was limited by the B model
(which Phenix's mtriage scores through the model map), not by the coordinates. Servalcat without B refinement drops 0.05 - 0.11.

## 16 cases, free FSC (half 2), `adp_atom` 30 against 0, and against Servalcat

| comparison | n | median paired difference | 95 % interval (10,000 bootstrap, seed 20261130) | higher / lower (+-0.005) |
|---|---|---|---|---|
| Celeris with B per atom - Celeris defaults | 14 | +0.0284 | +0.0237 to +0.0315 | 14 / 0 |
| Celeris with B per atom - Servalcat | 16 | -0.0011 | -0.0080 to +0.0100 | 6 / 6 |
| Celeris defaults - Servalcat (re-measured) | 14 | -0.0277 | -0.0373 to -0.0215 | 2 / 11 |

(Two control runs, E19 and E10, were not scored at the time of writing; the comparison with Servalcat covers all 16.)
Medians over the cases, B per atom / defaults / Servalcat: free FSC 0.650 / 0.633 / 0.630; work - free 0.046 / 0.020 / 0.059; bonds
0.0047 / 0.0049 / 0.0150 A; angles 0.85 / 0.845 / 1.64 deg; Ramachandran outliers 0.085 / 0.035 / 2.3 %; clashscore 3.2 / 3.2 / 14.7;
Rama-Z -0.36 / -0.37 / -5.99; rotamer outliers 1.4 / 1.3 / 8.9 %.

## What remains

- Work - free is still 0.011 below Servalcat's (intervals exclude 0): its fit of the work half stays tighter, at looser geometry.
- Six cases remain below Servalcat by more than 0.005 (largest E19 -0.027, E15 -0.018); a Fourier-space per-shell weighting of
  the map term was not tried.
- Geometry against Phenix (audit item A2) is not touched by this change.

## Overfit and B checks (five cases E01, E09, E12, E15, E19)

- Refinement length: 300 iterations per level against 100 (the default) gives the same free FSC to within 0.001, work - free
  to within 0.002, bonds, angles and Ramachandran outliers unchanged, with and without B per atom (E01 0.648 / 0.648, E12 0.562 /
  0.562, E15 0.827 / 0.828, E19 0.524 / 0.524; E09 not scored at 300). The refinement has converged at 100; nothing drifts.
- Penalty strength (10 / 30 / 100, weight trials): free FSC within 0.006 of each other (E01 0.647 / 0.648 / 0.641, E12 0.559 / 0.562 /
  0.559). Per-atom |log(B / residue mean B)|, median over the five cases: 0.4 - 0.8 / 0.28 - 0.47 / 0.15 - 0.24 (Servalcat 0.01 - 0.09).
  95th percentile at 30: 0.8 - 1.5 (B up to 2.5 - 4.5 times the residue's). Atoms at the bound (B >= 0.9 x 999): 0.2 - 8.4 % at 30
  against 0.5 - 11.2 % without B per atom (E19 has 8.6 % of residues near the bound in both): the bound is not reached more often.
  B per atom at 30 is looser than Servalcat's; 100 is closer for 0.001 - 0.006 free FSC.
- The job's own warning "FSC_work above FSC_free by more than 0.05" now fires on 2 of 16 cases (E12, E19), on none before. Work -
  free was 0.046 (Servalcat 0.059) with free FSC higher, i.e. the extra work-half fit is B variation that the free half also sees.
- Run time: B per atom triples the ADP iterations (about 1.0 - 1.9 times the job's refinement time in the runs, on a shared cluster).

## Repeat with Celeris 0.4.4 (commit 1cfcef747)

RefineModel at the job defaults of commit 1cfcef747 (the code of release 0.4.4; per-atom B factors, `adp_atom` 30; tag cw0 of the
rerun's stage sv) on one NVIDIA RTX A5000 per run (cluster GPU job 96740, scoring 96741-96744), on the same 16 cases and starts,
against the Servalcat 0.4.142 runs above (not rerun). Data: `records/data/refinemodel-servalcat-gap-044.json` (median over cases,
median of the paired differences, 95 % percentile bootstrap over cases, 10,000 resamples). The `adp_atom` 0 arm was not rerun.

| at the defaults (16) | Celeris | Servalcat | median paired difference (CI) | Celeris higher / lower |
|---|---|---|---|---|
| fsc_h2 | 0.6544 | 0.6303 | +0.0066 (-0.0023 to +0.0199) | 9 / 7 |
| fsc_work_minus_free | 0.0671 | 0.0585 | +0.0093 (+0.0034 to +0.0141) | 15 / 1 |
| cc_mask_h2 | 0.7732 | 0.7327 | +0.0070 (-0.0026 to +0.0223) | 11 / 5 |
| q_h2 | 0.4843 | 0.4935 | -0.0148 (-0.0221 to -0.0026) | 4 / 12 |
| bond | 0.0037 | 0.0150 | -0.0109 (-0.0121 to -0.0077) | 0 / 16 |
| angle | 0.775 | 1.640 | -0.895 (-1.050 to -0.750) | 0 / 16 |
| clash | 2.01 | 14.74 | -12.55 (-16.99 to -9.31) | 0 / 16 |
| rot_out | 0.81 | 8.88 | -8.23 (-10.95 to -7.45) | 0 / 16 |
| rama_out | 0.015 | 2.300 | -2.270 (-3.155 to -1.410) | 0 / 16 |
| rama_z | 0.35 | -5.99 | +5.98 (+5.04 to +6.73) | 16 / 0 |
| molprobity | 0.970 | 2.990 | -2.025 (-2.220 to -1.825) | 0 / 16 |

- Free FSC at the defaults: no difference detected (Celeris higher by more than 0.005 on 8, lower by more than 0.005 on 3). The work - free gap is larger for
  Celeris on 15 of 16 cases (the per-atom runs above: 0.046 against 0.059, smaller on 14 of 16).
- At Servalcat's geometry (Celeris's map weight matched to it): free FSC +0.0120 (+0.0011 to +0.0221), higher on 12 / lower on 4; work - free +0.0156 (+0.0116 to +0.0264), larger on 15 of 16.
- Against the stage-r9 defaults of record e4-matched-geometry-rc2 (same settings, separate runs): free FSC within 0.002 on 15 of 16
  cases; E08 (EMD-65205) 0.727 here against 0.612 there (default weight search: map weight 20 here, 0.75 there).
