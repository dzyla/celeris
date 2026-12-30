# Density modification, second held-out test (H2): where the gap to Phenix sits, extrapolated shells, held-out result (2026-12-21)

Records:
- `denmod-heldout-2-protocol.json`: the pre-registration, committed and pushed before any held-out download.
- `denmod-heldout-2-dev.json`: the default arm (base) on the 15 development entries and the three E8 entries Phenix
  led (seen before), rerun at commit ecf3711c9; the diagnosis and candidate arms of sections 1-3 are in its git history.
- `denmod-heldout-2.json`: the held-out results, default arm rerun at commit ecf3711c9 (next section); the candidate
  arms C1 / C2 of section 4 are in its git history.

Reference: Terwilliger et al. 2020, Nat Methods 17:923, doi 10.1038/s41592-020-0914-9. Only the paper and the run
logs of our own resolve_cryo_em runs were read, no Phenix source.

M1 = mean map-model FSC against an independent X-ray model in the model mask, band res .. res - 0.6 A (Celeris:
map_unsharpened; Phenix: denmod_map). M1_amp = M1 with every map on the input's amplitude profile. Q = mean
per-residue Q of the delivered map (Celeris map.mrc, Phenix denmod_map); local loss = share of residues whose Q is
below the input map's by more than 0.05.

## Rerun of the default arm at commit ecf3711c9 (the values the paper cites)

Record `records/data/denmod-heldout-2.json` now holds this rerun: the default arm (`scripts/denmod_independent.py score` and
`scripts/denmod_gap.py --amp --q --q-full`, plus the DensityModify job on every entry) at commit ecf3711c9 on one NVIDIA RTX
4500 Ada (cluster job 96523). Phenix resolve_cryo_em 2.1-6048 was not rerun: its outputs from the runs below (same deposited
half maps) were rescored at the commit, and its times are those runs'. The selection, protocol and deviations are those of
section 4. Sections 1-6 describe the original runs (default at bd66951354, candidates C1 / C2); at ecf3711c9 the maps of
seven entries score as before and h2_303 (EMD-45064) differently. The Celeris seconds of the rerun were measured on a
shared node (six job slots) and are not the times of section 5.

| case | entry (X-ray) | reported / input res (A) | M1 input / default / Phenix | M1_amp default / Phenix | default - Phenix M1 (raw / amp) | Q input / default / Phenix | FSC_cv (A) | seconds (shared node) |
|---|---|---|---|---|---|---|---|---|
| h2_101 | EMD-62942 (6HZW) | 2.87 / 3.13 | 0.295 / 0.395 / 0.402 | 0.400 / 0.401 | -0.007 level / -0.001 level | 0.465 / 0.459 / 0.463 | 2.764 | 24.15 |
| h2_104 | EMD-13470 (3PVN) | 2.8 / 2.84 | 0.186 / 0.408 / 0.364 | 0.434 / 0.367 | +0.044 ahead / +0.067 ahead | 0.533 / 0.525 / 0.527 | 2.572 | 42.65 |
| h2_202 | EMD-28896 (5KDO) | 3.1 / 3.29 | 0.144 / 0.195 / 0.215 | 0.217 / 0.220 | -0.020 behind / -0.003 level | 0.263 / 0.258 / 0.269 | 3.152 | 22.35 |
| h2_205 | EMD-15786 (5VRH) | 3.0 / 3.20 | 0.234 / 0.355 / 0.353 | 0.372 / 0.357 | +0.002 level / +0.015 ahead | 0.499 / 0.484 / 0.498 | 3.097 | 13.46 |
| h2_302 | EMD-75216 (4Z4D) | 3.6 / 3.83 | 0.193 / 0.269 / 0.284 | 0.316 / 0.287 | -0.015 behind / +0.029 ahead | 0.311 / 0.307 / 0.309 | 3.486 | 11.15 |
| h2_303 | EMD-45064 (6CGM) | 3.82 / 3.51 | 0.178 / 0.276 / 0.232 | 0.301 / 0.242 | +0.043 ahead / +0.059 ahead | 0.441 / 0.436 / 0.432 | 3.328 | 15.37 |
| h2_306 | EMD-27264 (8D58) | 3.72 / 3.98 | 0.360 / 0.419 / 0.471 | 0.463 / 0.464 | -0.052 behind / -0.001 level | 0.379 / 0.375 / 0.391 | 3.586 | 2.98 |
| h2_509 | EMD-41800 (1TZY) | 3.8 / 3.81 | 0.447 / 0.541 / 0.569 | 0.563 / 0.566 | -0.028 behind / -0.003 level | 0.415 / 0.408 / 0.443 | 3.373 | 15.28 |

M1 of the default above the input's on 8 of 8 entries (by 0.051 to 0.222). Against Phenix (+-0.01):
ahead 2, level 2, behind 4; amplitude-matched ahead 4, level 4, behind 0. Q of the delivered map
0.003-0.015 below the input's; Phenix's Q higher on 7 of 8. h2_303 (EMD-45064) against the original default run:
M1 0.263 -> 0.276, M1_amp 0.287 -> 0.301, Q 0.437 -> 0.436, FSC_cv 3.371 -> 3.328 A. h2_104 (EMD-13470): FSC_cv 2.572 A in the
rerun (the script's value), where section 4 lists 3.071 A; its maps score as before.

## 1. Where the gap sits (diagnosis; development entries and the three E8 entries Phenix led)

M1 sub-bands, 0.4.4 default minus Phenix / extrapolate minus Phenix (negative: Phenix ahead):

| entry | res (A) | 10-6 | 6-res | res..-0.2 | -0.2..-0.4 | -0.4..-0.6 |
|---|---|---|---|---|---|---|
| aldolase (E6) | 3.24 | +0.008 / +0.008 | +0.004 / +0.004 | +0.024 / +0.024 | +0.024 / +0.024 | +0.028 / +0.028 |
| AcrB (E6) | 4.04 | -0.003 / -0.003 | -0.009 / -0.009 | -0.026 / -0.026 | -0.033 / -0.033 | -0.034 / -0.034 |
| haemoglobin (E6) | 4.01 | +0.004 / +0.004 | -0.009 / -0.009 | +0.007 / +0.007 | -0.001 / -0.001 | -0.013 / -0.013 |
| GroEL (E6) | 3.15 | +0.001 / +0.001 | +0.001 / +0.001 | -0.003 / -0.003 | +0.003 / +0.003 | -0.029 / -0.029 |
| catalase (E6) | 3.58 | -0.022 / -0.022 | -0.012 / -0.012 | -0.002 / -0.001 | -0.018 / -0.018 | +0.023 / +0.030 |
| EMD-42593 | 2.17 | +0.008 / +0.008 | +0.026 / +0.026 | +0.142 / +0.144 | +0.014 / +0.139 | - |
| EMD-66565 | 2.24 | +0.002 / +0.002 | +0.010 / +0.010 | +0.076 / +0.077 | +0.011 / -0.002 | +0.009 / +0.066 |
| EMD-45780 | 3.25 | +0.012 / +0.012 | +0.011 / +0.011 | +0.036 / +0.036 | +0.043 / +0.043 | +0.038 / +0.038 |
| EMD-43827 | 3.68 | +0.004 / +0.004 | -0.031 / -0.031 | -0.056 / -0.056 | -0.032 / -0.032 | -0.021 / -0.021 |
| EMD-47879 | 3.21 | +0.003 / +0.003 | +0.014 / +0.014 | +0.036 / +0.037 | +0.177 / +0.180 | +0.233 / +0.251 |
| EMD-64756 | 3.86 | -0.033 / -0.033 | -0.026 / -0.026 | -0.023 / -0.023 | +0.026 / +0.026 | +0.112 / +0.113 |
| EMD-53561 | 3.93 | -0.013 / -0.013 | -0.008 / -0.008 | -0.042 / -0.042 | -0.073 / -0.073 | -0.072 / -0.072 |
| EMD-73503 | 4.82 | -0.010 / -0.010 | -0.061 / -0.061 | -0.080 / -0.079 | -0.078 / -0.077 | -0.054 / -0.055 |
| EMD-55132 | 4.12 | +0.001 / +0.001 | -0.004 / -0.004 | +0.013 / +0.013 | +0.026 / +0.026 | +0.012 / +0.012 |
| CB1-Gi (EMPIAR-10288) | 3.81 | +0.004 / +0.004 | +0.009 / +0.009 | -0.016 / -0.016 | -0.012 / -0.010 | -0.061 / -0.049 |
| SHMT2 EMD-18436 (E8, seen) | 3.04 | +0.008 / +0.007 | +0.009 / +0.008 | +0.018 / +0.028 | -0.053 / +0.021 | -0.155 / +0.017 |
| alpha-hemolysin EMD-67646 (E8, seen) | 3.90 | +0.014 / +0.014 | +0.002 / +0.002 | -0.040 / -0.034 | -0.061 / -0.041 | -0.078 / +0.000 |
| CTP synthase EMD-42611 (E8, seen) | 4.05 | -0.026 / -0.026 | -0.020 / -0.020 | -0.049 / -0.045 | -0.054 / -0.052 | -0.046 / -0.033 |

Two different gaps:

- **Past res - 0.2 A on fine maps** (SHMT2 -0.053 / -0.155 in the last two sub-bands, alpha-hemolysin -0.061 /
  -0.078). Below the resolution the default is level or ahead (SHMT2 6 A-res +0.009). The default's modified halves
  stop at the shells the other half verifies; Phenix keeps its modified map there (its log: the final map weights the
  density-modified average ~0.98 past the resolution). Extrapolate closes it: SHMT2 band 0.252 -> 0.341 (Phenix
  0.320), alpha-hemolysin 0.365 -> 0.399 (0.421; amplitude-matched 0.431 vs 0.420), EMD-42593 0.310 -> 0.366,
  EMD-66565 0.149 -> 0.168.
- **Coarse maps, every shell from 10 A** (EMD-73503 6 A-res -0.061, EMD-53561, AcrB, CTP synthase -0.026 / -0.020
  at 10-6 / 6 A-res). Not the shells past res - 0.4 A, not the mask (solvent-mask-as-protein and split off: mixed,
  +-0.01), and not the amplitudes (amplitude-matched still behind: AcrB 0.449 vs 0.476, EMD-53561 0.323 vs 0.355,
  EMD-73503 0.296 vs 0.314, CTP synthase 0.343 vs 0.378). Prior choice explains two of them: prior auto took the self
  prior on EMD-53561 (selection score 0.1098 vs 0.1070 library; M1 0.296 vs 0.314) and EMD-55132 (0.0608 vs 0.0594;
  0.315 vs 0.339). No margin on the score fixes both without losing EMD-66565, where self is right by 0.0015 (0.149
  vs 0.076 library). The rest is modification content at coarse resolution; no change was made for it.
- Raw Phenix leads on EMD-43827 and CB1-Gi are amplitude: amplitude-matched the default is ahead or level
  (0.351 vs 0.335; 0.448 vs 0.446).

## 2. What changed (branch exp/denmod-solid; celeris/denmod.py only; ref_denmod and refinement untouched)

- The cross-validated FSC, the reported resolution and prior auto's selection score are read from each half combined
  without the modelled shells (b108190e3). In 0.4.4 extrapolate moved the reported resolution (EMD-43827
  3.507 -> 3.563 A, catalase 3.302 -> 3.251 A); now the crossing is identical to extrapolate off on all 18 entries and
  in all 150 calibration runs.
- extrapolate_filter: the final map's filter continues past its cut, through the measured shells by the smoothed
  cross-validated FSC and through the modelled shells by the modelled FSC capped at the last measured value, with the
  B-factor held at the cut (90a8401ab, 4fcafb9e4). Without the hold EMD-73503 Q fell 0.226 -> 0.151.
- Between halves only per-shell quantities (FSC curves and fits across shells), as before. This departs from
  denmod-heldout.md section 13 ("no combination that takes the modified map in shells the other half cannot confirm,
  and no extension past the resolution") only for the settings under test; the reported resolution still comes from
  verified shells only.
- Tests: tests/test_denmod_ml.py (3 new or rewritten: extrapolated shells never move the reported FSC; the filter
  fills measured shells and caps the model; it only adds shells past the cut). CPU: test_denmod_ml / test_denmod /
  test_denmod_memory / test_denmod_directional 88 passed, 5 skipped.

## 3. Candidate on the development entries and phantoms

| entry | res (A) | M1 default / C1 / Phenix | M1_amp default / C1 / Phenix | Q input / default / C2 / Phenix | local loss default / C2 | FSC_cv (A), all arms |
|---|---|---|---|---|---|---|
| aldolase (E6) | 3.24 | 0.499 / 0.499 / 0.474 | 0.505 / 0.505 / 0.473 | 0.490 / 0.486 / 0.486 / - | 4 / 4 % | identical (2.98) |
| AcrB (E6) | 4.04 | 0.444 / 0.444 / 0.474 | 0.449 / 0.449 / 0.476 | 0.340 / 0.330 / 0.342 / - | 6 / 10 % | identical (3.58) |
| haemoglobin (E6) | 4.01 | 0.200 / 0.200 / 0.203 | 0.213 / 0.213 / 0.202 | 0.213 / 0.202 / 0.202 / - | 13 / 13 % | identical (3.88) |
| GroEL (E6) | 3.15 | 0.258 / 0.258 / 0.270 | 0.262 / 0.262 / 0.268 | 0.401 / 0.405 / 0.401 / - | 7 / 13 % | identical (2.90) |
| catalase (E6) | 3.58 | 0.428 / 0.430 / 0.427 | 0.474 / 0.474 / 0.424 | 0.493 / 0.492 / 0.503 / - | 0 / 1 % | identical (3.30) |
| EMD-42593 | 2.17 | 0.310 / 0.366 / 0.224 | 0.313 / 0.367 / 0.250 | 0.647 / 0.656 / 0.661 / 0.649 | 0 / 1 % | identical (2.13) |
| EMD-66565 | 2.24 | 0.149 / 0.168 / 0.121 | 0.153 / 0.172 / 0.134 | 0.703 / 0.705 / 0.711 / 0.703 | 2 / 3 % | identical (2.35) |
| EMD-45780 | 3.25 | 0.455 / 0.455 / 0.416 | 0.458 / 0.458 / 0.420 | 0.552 / 0.549 / 0.549 / 0.551 | 2 / 2 % | identical (3.02) |
| EMD-43827 | 3.68 | 0.298 / 0.298 / 0.335 | 0.351 / 0.351 / 0.335 | 0.441 / 0.439 / 0.441 / 0.436 | 2 / 8 % | identical (3.51) |
| EMD-47879 | 3.21 | 0.351 / 0.359 / 0.199 | 0.327 / 0.330 / 0.177 | 0.465 / 0.462 / 0.464 / 0.443 | 5 / 7 % | identical (3.02) |
| EMD-64756 | 3.86 | 0.376 / 0.376 / 0.337 | 0.396 / 0.396 / 0.319 | 0.403 / 0.399 / 0.403 / 0.393 | 4 / 8 % | identical (4.01) |
| EMD-53561 | 3.93 | 0.296 / 0.296 / 0.359 | 0.323 / 0.323 / 0.355 | 0.354 / 0.351 / 0.356 / 0.344 | 3 / 8 % | identical (3.59) |
| EMD-73503 | 4.82 | 0.309 / 0.309 / 0.381 | 0.296 / 0.296 / 0.314 | 0.227 / 0.226 / 0.244 / 0.225 | 7 / 25 % | identical (5.50) |
| EMD-55132 | 4.12 | 0.315 / 0.315 / 0.298 | 0.325 / 0.325 / 0.287 | 0.401 / 0.400 / 0.400 / 0.382 | 0 / 0 % | identical (4.05) |
| CB1-Gi (EMPIAR-10288) | 3.81 | 0.428 / 0.434 / 0.460 | 0.448 / 0.449 / 0.446 | 0.423 / 0.422 / 0.423 / 0.395 | 5 / 9 % | identical (3.35) |
| SHMT2 EMD-18436 (E8, seen) | 3.04 | 0.252 / 0.339 / 0.320 | 0.278 / 0.364 / 0.322 | 0.496 / 0.490 / 0.496 / 0.496 | 4 / 5 % | identical (2.83) |
| alpha-hemolysin EMD-67646 (E8, seen) | 3.90 | 0.365 / 0.399 / 0.421 | 0.392 / 0.431 / 0.420 | 0.445 / 0.446 / 0.452 / 0.456 | 0 / 1 % | identical (3.73) |
| CTP synthase EMD-42611 (E8, seen) | 4.05 | 0.329 / 0.336 / 0.379 | 0.343 / 0.343 / 0.378 | 0.293 / 0.287 / 0.296 / 0.297 | 3 / 10 % | identical (4.14) |

Calibration phantoms (scripts/denmod_calibration.py, 10 conditions x 15 runs): candidate settings (extrapolate +
extrapolate_filter) give the same FSC_cv crossing as the default in 150 of 150 runs; the pure-noise phantom's true
full-map FSC past shell 4 is max 0.007, mean 0.000 in both; truncated-at-8 A: past-8 A true full-map FSC 0.003 vs
0.001, cross-validated FSC 0.000 in both.

## 4. Held-out test H2 (pre-registered; protocol and two amendments committed before the downloads they cover)

Selection: 55 entries checked in the pre-registered order; 8 passed. 27 failed check 3 (masked half maps: solvent
sd < 0.2 x inside) and 20 check 4 (docked X-ray fit < 0.3, mostly an X-ray model of one subunit in a larger
complex). B4 (4.2-4.8 A) is empty: every one of the 25 entries the rule keeps in that pool failed check 3 or 4
(amendment 1 extended its list). Amendment 2 extended B3; one of its 15 entries passed. The set has 8 entries
(B1 2, B2 2, B3 3, B3x 1), 3 of them coarser than 3.6 A, short of the 10 / 5 planned; coarse deposits with
unmasked half maps and an X-ray model covering the map are rare. Deviation: Phenix ran on h2_101 before the set was
fixed (output not read; repeated after).

Arms: default = 0.4.4 bd66951354; C1 = extrapolate; C2 = extrapolate + extrapolate_filter (candidate code, denmod.py
as b108190e3); Phenix resolve_cryo_em 2.1-6048 with the reported resolution and sequence.

| case | entry (X-ray) | reported / input res (A) | M1 input / default / C1 / Phenix | M1_amp default / C1 / Phenix | Q input / default / C2 / Phenix | local loss default / C2 / Phenix | M3 excess default / C1 | FSC_cv default = C1 = C2 (A) |
|---|---|---|---|---|---|---|---|---|
| h2_101 | EMD-62942 (6HZW) | 2.87 / 3.13 | 0.295 / 0.395 / 0.395 / 0.402 | 0.400 / 0.400 / 0.401 | 0.465 / 0.459 / 0.459 / 0.463 | 3.4 / 3.4 / 26.5 % | 0.024 / 0.024 | 2.764 (yes) |
| h2_104 | EMD-13470 (3PVN) | 2.8 / 2.84 | 0.186 / 0.408 / 0.408 / 0.364 | 0.434 / 0.434 / 0.367 | 0.533 / 0.525 / 0.531 / 0.527 | 4.4 / 9.1 / 20.5 % | 0.028 / 0.028 | 3.071 (yes) |
| h2_202 | EMD-28896 (5KDO) | 3.1 / 3.29 | 0.144 / 0.195 / 0.196 / 0.215 | 0.217 / 0.217 / 0.220 | 0.263 / 0.258 / 0.257 / 0.269 | 8.5 / 14.6 / 27.7 % | -0.034 / -0.034 | 3.152 (yes) |
| h2_205 | EMD-15786 (5VRH) | 3.0 / 3.20 | 0.234 / 0.355 / 0.357 / 0.353 | 0.372 / 0.375 / 0.357 | 0.499 / 0.484 / 0.488 / 0.498 | 5.5 / 4.9 / 15.9 % | 0.019 / 0.018 | 3.097 (yes) |
| h2_302 | EMD-75216 (4Z4D) | 3.6 / 3.83 | 0.193 / 0.269 / 0.269 / 0.284 | 0.316 / 0.317 / 0.287 | 0.311 / 0.307 / 0.307 / 0.309 | 7.5 / 11.6 / 21.3 % | -0.057 / -0.057 | 3.486 (yes) |
| h2_303 | EMD-45064 (6CGM) | 3.82 / 3.51 | 0.178 / 0.263 / 0.309 / 0.232 | 0.287 / 0.350 / 0.242 | 0.441 / 0.437 / 0.442 / 0.432 | 3.2 / 3.4 / 15.5 % | 0.075 / 0.089 | 3.371 (yes) |
| h2_306 | EMD-27264 (8D58) | 3.72 / 3.98 | 0.360 / 0.419 / 0.425 / 0.471 | 0.463 / 0.464 / 0.464 | 0.379 / 0.375 / 0.382 / 0.391 | 2.7 / 2.9 / 16.7 % | -0.050 / -0.051 | 3.586 (yes) |
| h2_509 | EMD-41800 (1TZY) | 3.8 / 3.81 | 0.447 / 0.541 / 0.542 / 0.569 | 0.563 / 0.564 / 0.566 | 0.415 / 0.408 / 0.437 / 0.443 | 6.5 / 10.5 / 10.5 % | 0.000 / 0.000 | 3.373 (yes) |

| case | C1 - default M1 | C2 - default Q | C2 new local-loss flag | default - Phenix M1 (raw / amp) | C1 - Phenix M1 (raw / amp) | default - input M1 / Q | seconds default / C1 / C2 / Phenix wall (CPU) |
|---|---|---|---|---|---|---|---|
| h2_101 | +0.000 (no change) | +0.0000 | no | -0.007 level / -0.001 level | -0.007 level / -0.001 level | +0.100 / -0.0060 | 12.39 / 12.59 / 21.84 / 182.2 (167.9) |
| h2_104 | -0.000 (no change) | +0.0061 | no | +0.044 ahead / +0.067 ahead | +0.044 ahead / +0.067 ahead | +0.222 / -0.0082 | 24.18 / 24.87 / 43.59 / 226.1 (210.5) |
| h2_202 | +0.001 (no change) | -0.0008 | yes | -0.020 behind / -0.003 level | -0.020 behind / -0.003 level | +0.051 / -0.0053 | 12.87 / 13.83 / 23.32 / 72.8 (63.2) |
| h2_205 | +0.003 (no change) | +0.0039 | no | +0.002 level / +0.015 ahead | +0.004 level / +0.018 ahead | +0.121 / -0.0151 | 7.66 / 7.95 / 13.42 / 48.6 (41.7) |
| h2_302 | +0.000 (no change) | +0.0001 | yes | -0.015 behind / +0.029 ahead | -0.015 behind / +0.029 ahead | +0.076 / -0.0036 | 6.08 / 6.43 / 11.13 / 55.8 (47.7) |
| h2_303 | +0.046 (improved) | +0.0050 | no | +0.031 ahead / +0.044 ahead | +0.077 ahead / +0.107 ahead | +0.086 / -0.0032 | 9.06 / 13.2 / 22.88 / 46.5 (39.1) |
| h2_306 | +0.005 (no change) | +0.0070 | no | -0.052 behind / -0.001 level | -0.046 behind / -0.001 level | +0.059 / -0.0034 | 1.5 / 1.61 / 3.17 / 21.7 (18.7) |
| h2_509 | +0.001 (no change) | +0.0285 | yes | -0.028 behind / -0.003 level | -0.027 behind / -0.002 level | +0.093 / -0.0069 | 9.06 / 9.64 / 16.18 / 63.7 (59.2) |

Verdict by the pre-registered rule:
- **C1 not adopted.** M1 improved on 1 of 8 entries (h2_303 +0.046), no change on 7, no regression; FSC_cv crossing
  identical in all 8. On h2_303 C1's omit excess is 0.089, an M3 flag (the default's is 0.075, also flagged).
- **C2 not adopted.** Q of map.mrc never below the default by 0.01 (-0.001 .. +0.029), but the local-loss share
  rises above 10 % on 3 entries where the default stays below (h2_202 8.5 -> 14.6 %, h2_302 7.5 -> 11.6 %, h2_509
  6.5 -> 10.5 %), the same pattern as on the development entries (GroEL, EMD-73503).
- **The default stays** (extrapolate and extrapolate_filter off). This record is the second held-out test of the
  shipped default.

C1 changed M1 by more than 0.006 only on h2_303. Its modelled shells start where each half's verifiable shells
end; on 7 of 8 entries FSC_cv already reaches finer than the input's crossing, and on development / E8 entries it
acted mainly on SHMT2, alpha-hemolysin, EMD-42593 and EMD-66565.

Default against the input (E8 reading): M1 improved on 8 of 8 (+0.051 .. +0.222). Q of map.mrc below the input's on
all 8 (-0.003 .. -0.015; h2_205 -0.015 is a Q regression by the E8 margin); local-loss share 2.7-8.5 %.
M3: no flag on 7 of 8; h2_303 flagged (raw omit composite 0.075 above the input's; 6 A low-pass +0.022).

Default against Phenix (per entry, +-0.01): M1 ahead 2 (h2_104 +0.044, h2_303 +0.031), level 2, behind 4
(h2_202 -0.020, h2_302 -0.015, h2_306 -0.052, h2_509 -0.028). On one amplitude profile (M1_amp): ahead 4
(+0.015 .. +0.067), level 4, behind 0: on H2 the raw differences are the amplitude profile of the final map, not
the modified content. Q of the delivered map: Phenix higher on 7 of 8 (by 0.002 .. 0.034; h2_303 0.005 lower), and Phenix's local-loss
share is 10.5-27.7 % against the default's 2.7-8.5 %.

## 5. Times

| | Celeris DensityModify (default) | Phenix resolve_cryo_em |
|---|---|---|
| hardware | one NVIDIA RTX 4500 Ada | AMD EPYC 9174F, nproc 8 (CPU time ~ wall: one core busy most of the run) |
| per entry, H2 | 1.5-24.2 s (median 9.1 s) | 21.7-226.1 s wall (median 59.8 s) |
| ratio per entry | | 5.1-14.7 x (median 8.1 x) |

C1 adds 2-46 % (h2_303 9.1 -> 13.2 s); C2 (each half also combined without the modelled shells, for the reported
FSC and the filter) takes 1.75-2.5 x the default.

## 6. Decision

- The 0.4.4 default stands; second held-out test of it: M1 above the input on 8 of 8, level with or ahead of Phenix
  amplitude-matched on 8 of 8, 5-15 x faster. One M3 flag (h2_303) and Q of map.mrc slightly below the input's on all
  8 are the open findings.
- The gap to Phenix on the development and E8 entries has two parts (section 1): past res - 0.2 A on fine maps, where
  extrapolate closes it but rarely acts on fresh entries, and coarse maps, where Phenix's modified content is better
  in every shell from 10 A and amplitude-matching does not remove it. Nothing here closes the second part.
- The research settings keep the fixes of section 2 (reported resolution unchanged by modelled shells; B held at
  the cut) on branch exp/denmod-solid; defaults unchanged, ref_denmod and refinement untouched. Merging them is a
  separate call: they change only extrapolate / extrapolate_filter, which stay off.
- This departs from nothing in denmod-heldout.md section 13 for the shipped default; the candidate that would have
  departed from it (modified map in shells the other half cannot confirm) was not adopted.
