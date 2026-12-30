# RefineModel vs phenix.real_space_refine at matched geometry, and from a predicted model, with restraint sigmas at the measured spread

The E4 protocol (`e4-matched-geometry.md`, pre-registration records/data/e4-matched-geometry-prereg.json with two
amendments) with every Celeris arm run at commit c2948e89c: restraint sigmas = the measured
spread (was 1.5 x), the weight trials' angle limit 0.8 deg (was 1.0), unknown (UNK) residues restrained as alanine, and
model files that name the restraints they were refined with (REMARK 3 / _refine.pdbx_stereochemistry_target_values),
so phenix.molprobity measures Celeris's CDL-refined models against the CDL targets as it measures Phenix's. Phenix arms
(Phenix 2.1-6048) as E4 ran them; same inputs, scorer, matching rule and bootstrap. Data:
`records/data/e4-matched-geometry-rc2-2026-12-14.json` (analyze record) and
`records/data/e4-matched-geometry-rc2-calibration-2026-12-14.json` (the calibration entry). The run of the same
protocol with the earlier restraint library and trial limit is `e4-matched-geometry-rc.md`.

## Half-map arm (primary), free FSC (Celeris - Phenix): median paired difference (95 % bootstrap), higher / lower

| half-map arm | E4 (348ada74) | RC1 (d69c56e0b) | RC2 (c2948e89c) |
|---|---|---|---|
| matched (protocol) | 14 | +0.0190 (+0.0042 to +0.0857), 11 / 3, ahead | 5 | -0.0056 (-0.0156 to +0.3084), 2 / 3, not decided: 11 of 16 entries unmatched (more than a third) | 15 | +0.0211 (+0.0107 to +0.0792), 12 / 3, ahead |
| tolerances doubled | 15 | +0.0213 (+0.0157 to +0.0975), 13 / 2, ahead | 8 | +0.0171 (+0.0092 to +0.0991), 7 / 1, ahead | 16 | +0.0187 (+0.0107 to +0.0729), 13 / 3, ahead |
| matched or nearest (post hoc) | 16 | +0.0190 (+0.0034 to +0.0720), 12 / 4, ahead | 16 | +0.0021 (-0.0156 to +0.0550), 8 / 8, tied (no detectable difference) | 16 | +0.0187 (+0.0023 to +0.0660), 12 / 4, ahead |
| both at defaults | 16 | +0.0398 (+0.0257 to +0.0837), 16 / 0, ahead | 16 | +0.0421 (+0.0264 to +0.0827), 16 / 0, ahead | 16 | +0.0412 (+0.0242 to +0.0808), 16 / 0, ahead |

Verdict under the pre-registered rule: **ahead** (15 of 16 cases matched; E4: 14 of 16, ahead).

## Both programs at their defaults (16 cases)

| at the defaults (16) | Celeris RC2 | Phenix | difference (CI) | higher / lower |
|---|---|---|---|---|
| fsc_h2 | 0.6213 | 0.5315 | +0.0412 (+0.0242 to +0.0808) | 16 / 0 |
| cc_mask_h2 | 0.7495 | 0.688 | +0.0272 (+0.0126 to +0.0622) | 14 / 2 |
| q_h2 | 0.4993 | 0.4486 | +0.0234 (+0.015 to +0.0344) | 16 / 0 |
| fsc_work_minus_free | 0.0221 | 0.0156 | +0.0058 (+0.0027 to +0.0092) | 14 / 2 |
| cc_mask_full | 0.8316 | 0.7324 | +0.0801 (+0.0606 to +0.1115) | 16 / 0 |
| bond | 0.0047 | 0.0037 | +0.0011 (-0.0023 to +0.0024) | 10 / 6 |
| angle | 0.86 | 0.825 | +0.09 (+0.0 to +0.135) | 11 / 4 |
| clash | 3.205 | 9.875 | -6.94 (-9.17 to -4.96) | 1 / 15 |
| molprobity | 1.19 | 1.895 | -0.535 (-0.92 to -0.29) | 1 / 15 |
| rama_fav | 98.43 | 97.595 | +0.79 (+0.49 to +1.18) | 15 / 1 |
| rama_out | 0.085 | 0.0 | +0.0 (-0.015 to +0.05) | 5 / 4 |
| rot_out | 1.375 | 2.005 | -0.835 (-1.27 to +0.42) | 5 / 10 |
| rama_z | -0.335 | 0.43 | -0.695 (-1.611 to -0.23) | 2 / 14 |
| seconds | 152.3 | 248.1 | -154.15 (-212.6 to -83.05) | 0 / 16 |

Angle / bond rmsd as phenix.molprobity reads the files (both on the CDL targets). On one yardstick for every model
(Phenix 2.1-6048's restraints, standard residues): CDL 0.856 vs 0.822 deg, 0.0046 vs 0.0037 A; fixed targets 1.217 vs
1.081 deg, 0.0050 vs 0.0046 A. Side-chain angles alone 0.87 vs 1.07 deg (at d69c56e0b: 1.29 vs 0.91).

## At the matched points (15 cases)

| at the matched points | Celeris RC2 | Phenix | difference (CI) | higher / lower |
|---|---|---|---|---|
| fsc_h2 | 0.597 | 0.531 | +0.0211 (+0.0107 to +0.0792) | 12 / 3 |
| cc_mask_h2 | 0.7631 | 0.6889 | +0.0121 (+0.0015 to +0.0599) | 11 / 4 |
| q_h2 | 0.4999 | 0.4609 | +0.0118 (-0.0016 to +0.0231) | 11 / 4 |
| fsc_work_minus_free | 0.0164 | 0.0134 | -0.0012 (-0.0049 to +0.0006) | 5 / 10 |
| cc_mask_full | 0.8105 | 0.7254 | +0.0686 (+0.0492 to +0.0946) | 15 / 0 |
| bond | 0.0031 | 0.0036 | -0.0005 (-0.0063 to +0.0001) | 4 / 10 |
| angle | 0.8 | 0.82 | +0.06 (+0.02 to +0.1) | 12 / 3 |
| clash | 2.64 | 11.17 | -8.8 (-10.94 to -4.06) | 0 / 14 |
| molprobity | 1.05 | 1.86 | -0.8 (-1.11 to -0.49) | 0 / 14 |
| rot_out | 0.31 | 1.89 | -1.53 (-2.29 to -1.24) | 0 / 14 |
| rama_z | 1.48 | 0.59 | +0.96 (+0.67 to +1.46) | 13 / 1 |
| seconds | 138.6 | 234.0 | -156.2 (-196.8875 to -56.5) | 0 / 15 |

## Per case

| EMDB | PDB | class | default angle C / P | default free FSC C / P | matched (scan, weight, diff) |
|---|---|---|---|---|---|
| 55790 | 9TCC | symmetric | 0.83 / 0.83 | 0.5306 / 0.5062 | cdl off w5 -0.0037 tied |
| 59280 | 32ZB | symmetric | 0.86 / 0.87 | 0.4372 / 0.3882 | cdl off w10 +0.0137 ahead |
| 78594 | 37XD | symmetric | 0.83 / 0.87 | 0.423 / 0.4085 | cdl off w10 +0.0107 ahead |
| 66161 | 9WQ7 | protein-DNA | 0.88 / 0.82 | 0.6118 / 0.531 | cdl off w7 +0.0660 ahead |
| 65908 | 9WDW | protein-DNA | 1.04 / 0.91 | 0.7178 / 0.6839 | none |
| 69684 | 24ND | protein-RNA | 0.86 / 0.85 | 0.5968 / 0.5881 | cdl off w10 +0.0023 tied |
| 73296 | 9YPF | protein-RNA | 0.79 / 0.67 | 0.6359 / 0.532 | cdl off w3.5 +0.0841 ahead |
| 63852 | 9U4O | glycoprotein | 0.84 / 0.66 | 0.6876 / 0.6203 | cdl off w1.8 +0.0347 ahead |
| 62474 | 9KOF | modified residue + ligand | 0.91 / 0.89 | 0.4851 / 0.3749 | cdl off w10 +0.0971 ahead |
| 65205 | 9VNA | membrane | 0.84 / 1.93 | 0.683 / 0.368 | cdl off w10 +0.3001 ahead |
| 59066 | 32QB | membrane | 0.79 / 0.64 | 0.6308 / 0.5026 | cdl off w2.5 +0.0792 ahead |
| 54064 | 9RMK | membrane | 0.86 / 0.61 | 0.6477 / 0.6224 | cdl on w14 +0.0211 ahead |
| 67627 | 21FJ | soluble | 0.88 / 0.98 | 0.645 / 0.6314 | cdl off w5 -0.0223 behind |
| 66675 | 9XA3 | soluble | 0.93 / 0.81 | 0.5111 / 0.4827 | cdl off w10 +0.0163 ahead |
| 72099 | 9Q0M | soluble | 0.9 / 0.77 | 0.7976 / 0.7907 | cdl on w14 -0.0010 tied |
| 53967 | 9RHE | soluble | 0.83 / 0.61 | 0.6049 / 0.5565 | cdl on w10 +0.0471 ahead |

## Full-map arm (secondary) and predicted-model arm

Full map, CC_mask: 10 of 14 matched, +0.019 (+0.004 to +0.046), ahead (E4: 8 of 14, not decided); doubled tolerances
11 cases +0.015 (+0.010 to +0.031), ahead; at the defaults 14 / 0, +0.026 (+0.013 to +0.033).
From AlphaFold DB predictions (15 entries): within 3 A 0.907 vs 0.795, +0.020 (0.000 to +0.842), 10 / 4, no
difference detected (as E4); within 1 A 0.861 vs 0.460, +0.280 (+0.153 to +0.695); MolProbity 0.99 vs 1.61, clashscore
2.1 vs 6.3 (8 entries with both models); Celeris 242 s vs Phenix 7,099 s wall (13 entries). Secondary route (FitModel +
RefineModel) 0.939 within 3 A, +0.032 (0.000 to +0.366).

## Calibration entry (one public entry outside the list; Phenix 0.0036 A / 0.85 deg, free FSC 0.7043)

At the defaults 0.0054 A / 0.84 deg, free FSC 0.7450. cdl on at fixed weights 0.6 - 10: angles 0.60 - 0.69 deg (CDL
yardstick); cdl off weight 2.5 / 5: 0.0029 A / 0.85 deg and 0.0029 A / 0.88 deg (fixed yardstick).

## How it was run

A cluster: 10 single GPUs (RTX 4500 Ada, RTX PRO 4500 Blackwell, RTX A5000), the half-map tasks first; external scoring by
Phenix 2.1-6048 on CPU nodes. Wall times are as measured on shared nodes (scoring beside the runs on some nodes) and
not a controlled comparison.

## Repeat with Celeris 0.4.4 (commit 1cfcef747)

The same protocol, cases, starts, scorer, matching rule and bootstrap, with every Celeris arm run again at commit 1cfcef747
(the code of release 0.4.4) on one NVIDIA RTX A5000 per run (four CPU threads; cluster jobs 96735-96739); the Phenix 2.1-6048
arms are those of the runs above (not rerun). RefineModel at the job defaults of this commit: per-atom B factors (`adp_atom` 30;
the runs above fitted one B factor per residue) and a weight-trial angle limit of 0.7 deg (0.8 above). Data:
`records/data/e4-matched-geometry-044.json` (analyze record, same schema).

| half-map arm (free FSC) | n | median paired difference (95 % bootstrap), higher / lower | verdict |
|---|---|---|---|
| matched (protocol) | 15 | +0.0857 (+0.0440 to +0.1149), 15 / 0 | ahead |
| tolerances doubled | 16 | +0.0746 (+0.0474 to +0.1220), 16 / 0 | ahead |
| matched or nearest (post hoc) | 16 | +0.0767 (+0.0440 to +0.1149), 16 / 0 | ahead |
| both at defaults | 16 | +0.0782 (+0.0478 to +0.1273), 16 / 0 | ahead |

| measure | defaults: Celeris / Phenix | difference (CI) | higher / lower | matched (15): Celeris / Phenix | difference (CI) | higher / lower |
|---|---|---|---|---|---|---|
| fsc_h2 | 0.6468 / 0.5315 | +0.0782 (+0.0478 to +0.1273) | 16 / 0 | 0.6533 / 0.5320 | +0.0857 (+0.0440 to +0.1149) | 15 / 0 |
| cc_mask_h2 | 0.7354 / 0.6880 | +0.0405 (+0.0282 to +0.0847) | 16 / 0 | 0.7820 / 0.6889 | +0.0351 (+0.0251 to +0.0813) | 14 / 1 |
| q_h2 | 0.4840 / 0.4486 | +0.0165 (+0.0080 to +0.0292) | 14 / 2 | 0.5009 / 0.4609 | +0.0079 (-0.0004 to +0.0242) | 11 / 4 |
| fsc_work_minus_free | 0.0672 / 0.0156 | +0.0452 (+0.0309 to +0.0663) | 16 / 0 | 0.0638 / 0.0134 | +0.0368 (+0.0285 to +0.0616) | 15 / 0 |
| cc_mask_full | 0.8016 / 0.7324 | +0.0570 (+0.0421 to +0.1074) | 15 / 1 | 0.7951 / 0.7393 | +0.0470 (+0.0229 to +0.1103) | 14 / 1 |
| bond | 0.0039 / 0.0037 | +0.0003 (-0.0029 to +0.0011) | 9 / 6 | 0.0031 / 0.0038 | -0.0005 (-0.0063 to -0.0001) | 4 / 11 |
| angle | 0.780 / 0.825 | -0.035 (-0.080 to +0.080) | 7 / 9 | 0.840 / 0.820 | +0.070 (+0.020 to +0.100) | 12 / 3 |
| clash | 1.96 / 9.88 | -8.40 (-11.58 to -5.40) | 1 / 15 | 1.92 / 8.58 | -7.89 (-13.56 to -4.54) | 0 / 15 |
| molprobity | 0.960 / 1.895 | -0.740 (-0.990 to -0.600) | 1 / 15 | 0.960 / 1.860 | -0.890 (-1.260 to -0.680) | 0 / 15 |
| rot_out | 0.79 / 2.01 | -0.91 (-1.74 to -0.20) | 3 / 13 | 0.37 / 1.89 | -1.51 (-2.22 to -0.85) | 1 / 14 |
| rama_z | 0.205 / 0.430 | +0.135 (-0.740 to +0.260) | 9 / 7 | 1.320 / 0.590 | +1.050 (+0.550 to +1.210) | 13 / 2 |
| seconds | 106.3 / 248.1 | -161.1 (-246.2 to -90.2) | 0 / 16 | 75.8 / 234.0 | -180.1 (-270.0 to -103.2) | 0 / 15 |

- Work - free FSC: larger for Celeris on all 16 cases at the defaults (median 0.067 against 0.016) and on all 15 matched
  cases (0.064 against 0.013). In the runs above it was 0.022 against 0.016 at the defaults: with per-atom B factors the
  models fit more of the noise of half map 1, while the free FSC rose (median +0.078 against Phenix, was +0.041).
- Matched (15 of 16): 11 in the cdl-off scan (weights 2.5 - 10), four in the cdl-on scan (10, 14); every matched case ahead
  by the per-case rule. Unmatched: E12 (EMD-55790, perturbed start), bonds above Phenix's + 0.001 A at all 12 weights. With the
  tolerances doubled all 16 matched, all ahead. By class every matched case is ahead.
- Full-map arm (CC_mask, 14 cases): 10 matched, +0.0479 (+0.0175 to +0.0831), 8 / 2, ahead; doubled 10 matched, +0.0440 (+0.0197 to +0.0831);
  defaults +0.0460 (+0.0154 to +0.0603), 12 / 2. Unmatched: E13, E07, E15 (bonds above the tolerance at every
  weight of both scans; closest excess 1.5, 1.3 and 2.4 tolerances) and E04 (angles; 1.2). The ligand cases of the runs above
  (E06 matched here) no longer limit the arm.
- From a predicted model (15 entries): ModelFromSequence + RefineModel within 3 A 0.9069 against Phenix 0.7950, +0.0203 (+0.0000 to +0.8376), tied (no detectable difference); FitModel + RefineModel 0.9388, +0.0321 (+0.0000 to +0.3638). Post hoc real_space_refine of Phenix's models (7 entries with a
  ModelFromSequence model): CC_mask 0.780 against Celeris's 0.868.
- Separate runs with the same settings (stage sv, record refinemodel-servalcat-gap, data file refinemodel-servalcat-gap-044)
  agree with the defaults here within 0.002 free FSC on 15 of 16 cases; on E08 (EMD-65205) the default weight search ended at
  map weight 0.75 here (free FSC 0.612, angle r.m.s.d. 1.88 deg) and at 20 there (0.727, 0.76 deg).
- Times (medians): Celeris at its defaults 106.3 s on one RTX A5000, the six-weight cdl-off scan 473.8 s; Phenix 248.1 s (recorded, 8 cores, other machine).
- Not rerun: the calibration entry (`e4-matched-geometry-rc2-calibration-2026-12-14.json`).
