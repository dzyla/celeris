# E1 addendum at the final code (R1): Celeris Refine3D at the release defaults on the nine E1 sets (2026-12)

Question: the same as records/benchmarks/heldout-refine-current.md, repeated with the refinement code of commit bd66951354: how
do the Refine3D defaults do on the nine sets of the held-out refinement test (E1)? Only the Celeris arm is run again;
the RELION and cryoSPARC maps are E1's and the RELION-mask addendum's, reused as they are and scored again together with
the new maps.

Protocol: records/benchmarks/heldout-refine-current.md, section 1 (inputs, run command, seeds, scorer, reading rules,
failure rule), unchanged, with the deviation below. E1: records/benchmarks/heldout-refine.md, data
records/data/heldout-refine.json. RELION-mask addendum: records/benchmarks/heldout-refine-relion-mask.md, data
records/data/heldout-refine-relion-mask.json.

## Code, environment, compute

- Celeris: commit bd66951354c7ea7eca40089f23f981f889342ad8 (the refinement path of this measurement). Every Refine3D setting at its
  default; `split_seed` = the seed.
- Python 3.12.13, PyTorch 2.12.0+cu130 (CUDA 13.0): the environment of heldout-refine-current.md.
- Scorer: E1's, scripts/heldout_refine.py `score` and scripts/csbench_score.py at bf89342f, relion_postprocess of
  RELION 5.0.1. Common mask and docked-once placement from E1's 27 protocol maps (`mask_from`), as before.
- Compute: one LSF job (2026-12-22, 04:09-08:06) holding the four RTX 4500 Ada GPUs of one cluster node; the 27
  refinements (9 sets x seeds 1, 2, 3) ran four at a time, one GPU each, with the scoring of finished sets on the same
  node. Refine3D job seconds (summary `seconds`) are the times below.

Deviation from heldout-refine-current.md: all runs on one card type (RTX 4500 Ada) instead of each seed on the card type
of its E1 run; scores are unaffected.

## Results in brief

All 27 runs finished at the first attempt; no set was left out. Refine3D time 547-2,693 s per refinement (9-45 min;
EMPIAR-10482 shortest, EMPIAR-10253 longest), four refinements at a time on one node of RTX 4500 Ada GPUs.

Six sets not used to select any default (10470, 12708, 10722, 10166, 10482, 10253):
- against cryoSPARC NU (rule 1): Celeris higher on 4 (12708, 10166, 10482, 10253), within the spread on 10470 (median
  difference +0.023 docked once, +0.016 per map; NU seed 3 per map 0.671 against Celeris 0.669), 10722 not read.
- against RELION best configured (rule 2): higher on 4 (12708, 10722, 10482, 10253), within the spread on 10470,
  within the floor on 10166 (higher by rule 1).
- against RELION at GUI defaults: higher on all 6 under both rules.
EMPIAR-10309 (development set of the map-start recovery): higher than cryoSPARC NU (+0.244 docked once, +0.374 per
map), within the spread of RELION at GUI defaults (median 0.251 against 0.238; +0.013 / +0.047, floor 0.069), lower than
RELION mask (0.251 against 0.325; -0.074 / -0.078).
The map-start recovery (annealed multi-basin search, run only when the poses are undecided at its first search) ran
on 10309 and 10253 (every seed; the run logs say so) and was switched off by its gate on the other seven sets.
Development sets (12180, 11797): against cryoSPARC NU cryoSPARC higher by rule 1 on both, within the floor by rule 2;
against RELION best configured higher on 12180, within the spread on 11797.

Control: 276 band-1 values of earlier maps rescored against the RELION-mask addendum's record. Outside 10470 the
largest difference is 0.0004 docked once and 0.0013 per map; on 10470 every map scores 0.008-0.010 higher docked once
(the docked-once placement of this scoring) and differs by up to 0.020 per map.

Data: records/data/heldout-refine-rc-2026-12.json (rows and scores, as written by `scripts/heldout_current.py
record`; md5 4404d7daaa34f4a154e98b217d96dd67), heldout-refine-rc-2026-12_summary.json (per-set values, verdicts,
times, tallies, control). The tables below are the record table written by `scripts/heldout_current.py table`.

## Per set (seeds 1-3)


### 10470 yeast fatty acid synthase, 2.6 MDa (D3; band 1 3.62-2.9 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.683 / 0.683 / 0.683 | 0.683 | 0.000 | 0.669 / 0.669 / 0.669 | 0.893 / 0.893 / 0.893 | 2.98 / 2.98 / 2.98 | 2.95 / 2.95 / 2.95 | 1121 / 1117 / 1092 |
| cryoSPARC NU | 0.660 / 0.662 / 0.660 | 0.660 | 0.002 | 0.652 / 0.653 / 0.671 | 0.880 / 0.881 / 0.879 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 1032 / 1092 / 1088 |
| RELION 5, GUI defaults | 0.636 / 0.637 / 0.634 | 0.636 | 0.004 | 0.638 / 0.631 / 0.627 | 0.883 / 0.884 / 0.881 | 3.03 / 3.03 / 3.03 | 2.98 / 3.00 / 3.00 | 3354 / 3372 / 3252 |
| RELION 5 with mask | 0.652 / 0.647 / 0.649 | 0.649 | 0.004 | 0.642 / 0.637 / 0.640 | 0.889 / 0.888 / 0.889 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 9649 / 5739 / 7789 |
| RELION 5 with mask and Blush | 0.663 / 0.668 / 0.671 | 0.668 | 0.007 | 0.650 / 0.656 / 0.669 | 0.893 / 0.894 / 0.894 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 8458 / 13281 / 14453 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: within the spread / within the spread (median difference +0.023 once, +0.016 per map, floor 0.004); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.047 once, +0.038 per map, floor 0.007); Celeris vs RELION 5 best configured: within the spread / within the spread (median difference +0.015 once, +0.013 per map, floor 0.015)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 12708 ROOL RNA nanocage, 1.7 MDa (D4; band 1 3.88-3.1 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.237 / 0.237 / 0.237 | 0.237 | 0.000 | 0.238 / 0.238 / 0.237 | 0.589 / 0.589 / 0.589 | 3.85 / 3.85 / 3.85 | 3.66 / 3.69 / 3.58 | 784 / 787 / 788 |
| cryoSPARC NU | 0.233 / 0.233 / 0.234 | 0.233 | 0.001 | 0.231 / 0.233 / 0.233 | 0.591 / 0.590 / 0.591 | 3.85 / 3.85 / 3.85 | 3.69 / 3.69 / 3.69 | 2227 / 1242 / 2531 |
| RELION 5, GUI defaults | 0.173 / 0.171 / 0.171 | 0.171 | 0.002 | 0.177 / 0.175 / 0.175 | 0.554 / 0.551 / 0.553 | 4.13 / 4.13 / 4.13 | 3.88 / 3.91 / 3.91 | 1592 / 1764 / 1729 |
| RELION 5 with mask | 0.205 / 0.204 / 0.204 | 0.204 | 0.001 | 0.207 / 0.205 / 0.206 | 0.569 / 0.569 / 0.570 | 3.91 / 3.91 / 3.91 | 3.85 / 3.82 / 3.85 | 6453 / 5445 / 3092 |
| RELION 5 with mask and Blush | 0.232 / 0.232 / 0.232 | 0.232 | 0.001 | 0.230 / 0.230 / 0.231 | 0.596 / 0.596 / 0.596 | 3.85 / 3.85 / 3.85 | 3.69 / 3.71 / 3.69 | 7218 / 5768 / 13988 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: Celeris current ahead / Celeris current ahead (median difference +0.004 once, +0.005 per map, floor 0.001); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.066 once, +0.062 per map, floor 0.004); Celeris vs RELION 5 best configured: Celeris current ahead / Celeris current ahead (median difference +0.005 once, +0.007 per map, floor 0.001)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 10722 human CNGA1 channel, apo (C4; band 1 3.25-2.6 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.519 / 0.518 / 0.517 | 0.518 | 0.003 | 0.527 / 0.526 / 0.524 | 0.856 / 0.855 / 0.855 | 2.73 / 2.73 / 2.73 | 2.79 / 2.76 / 2.76 | 949 / 971 / 958 |
| cryoSPARC NU | -0.074 / -0.074 / -0.074 | -0.074 | 0.000 | -0.074 / -0.074 / -0.073 | 0.112 / 0.111 / 0.111 | 4.26 / 4.26 / 4.26 | 3.24 / 3.24 / 3.24 | 916 / 805 / 827 |
| RELION 5, GUI defaults | 0.391 / 0.390 / 0.392 | 0.391 | 0.002 | 0.396 / 0.392 / 0.392 | 0.827 / 0.830 / 0.833 | 2.83 / 2.79 / 2.83 | 2.96 / 2.96 / 2.96 | 7668 / 7046 / 8525 |
| RELION 5 with mask | 0.420 / 0.412 / 0.405 | 0.412 | 0.015 | 0.424 / 0.416 / 0.412 | 0.838 / 0.836 / 0.831 | 2.76 / 2.79 / 2.83 | 2.96 / 2.96 / 2.89 | 17527 / 9410 / 18438 |
| RELION 5 with mask and Blush | 0.403 / 0.392 / 0.404 | 0.403 | 0.012 | 0.442 / 0.439 / 0.434 | 0.810 / 0.799 / 0.818 | 2.86 / 2.86 / 2.83 | 2.89 / 2.93 / 2.89 | 20053 / 15228 / 27591 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: not read / not read; Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.127 once, +0.134 per map, floor 0.005); Celeris vs RELION 5 best configured: Celeris current ahead / Celeris current ahead (median difference +0.105 once, +0.110 per map, floor 0.029)

Best configured RELION arm on this set (higher median): RELION mask.

### 10309 adenosine A2A receptor - mini-Gs - Nb35, 137 kDa (C1; band 1 5.14-4.11 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.233 / 0.251 / 0.268 | 0.251 | 0.035 | 0.369 / 0.384 / 0.420 | 0.325 / 0.344 / 0.348 | 9.44 / 8.92 / 8.92 | 4.34 / 4.34 / 4.22 | 658 / 658 / 621 |
| cryoSPARC NU | 0.036 / -0.005 / 0.007 | 0.007 | 0.041 | 0.044 / -0.003 / 0.010 | 0.129 / 0.046 / 0.059 | 11.46 / 13.38 / 13.38 | 7.29 / 9.44 / 9.44 | 301 / 160 / 140 |
| RELION 5, GUI defaults | 0.238 / 0.236 / 0.252 | 0.238 | 0.016 | 0.337 / 0.336 / 0.362 | 0.442 / 0.467 / 0.457 | 7.64 / 7.64 / 7.30 | 4.72 / 4.72 / 4.72 | 3762 / 5038 / 2968 |
| RELION 5 with mask | 0.327 / 0.325 / 0.315 | 0.325 | 0.011 | 0.468 / 0.462 / 0.462 | 0.497 / 0.499 / 0.493 | 6.98 / 6.17 / 6.98 | 4.46 / 4.46 / 4.46 | 20873 / 17427 / 13218 |
| RELION 5 with mask and Blush | 0.031 / 0.033 / 0.023 | 0.031 | 0.009 | 0.024 / 0.032 / 0.029 | 0.062 / 0.060 / 0.057 | 16.05 / 16.05 / 16.05 | 3.82 / 3.73 / 3.65 | 34156 / 76897 / 79908 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: Celeris current ahead / Celeris current ahead (median difference +0.244 once, +0.374 per map, floor 0.081); Celeris vs RELION 5, GUI defaults: within the spread / within the spread (median difference +0.013 once, +0.047 per map, floor 0.069); Celeris vs RELION 5 best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.074 once, -0.078 per map, floor 0.069)

Best configured RELION arm on this set (higher median): RELION mask.

### 10166 human 26S proteasome with oprozomib (C1; band 1 4.75-3.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.559 / 0.557 / 0.558 | 0.558 | 0.002 | 0.558 / 0.557 / 0.557 | 0.693 / 0.693 / 0.693 | 4.06 / 4.06 / 4.06 | 3.92 / 3.92 / 3.92 | 1960 / 1955 / 1919 |
| cryoSPARC NU | 0.493 / 0.480 / 0.481 | 0.481 | 0.012 | 0.493 / 0.481 / 0.481 | 0.677 / 0.672 / 0.671 | 4.18 / 4.22 / 4.22 | 4.06 / 4.10 / 4.10 | 868 / 672 / 672 |
| RELION 5, GUI defaults | 0.284 / 0.291 / 0.296 | 0.291 | 0.012 | 0.352 / 0.354 / 0.351 | 0.524 / 0.534 / 0.541 | 6.47 / 6.37 / 6.37 | 4.45 / 4.35 / 4.45 | 27218 / 26944 / 29342 |
| RELION 5 with mask | 0.422 / 0.418 / 0.414 | 0.418 | 0.008 | 0.450 / 0.449 / 0.451 | 0.621 / 0.618 / 0.614 | 4.31 / 4.31 / 4.35 | 4.18 / 4.18 / 4.14 | 62994 / 105035 / 112297 |
| RELION 5 with mask and Blush | 0.455 / 0.472 / 0.448 | 0.455 | 0.025 | 0.536 / 0.530 / 0.535 | 0.617 / 0.633 / 0.612 | 4.27 / 4.18 / 4.27 | 4.03 / 4.03 / 4.03 | 166166 / 136662 / 138281 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: Celeris current ahead / Celeris current ahead (median difference +0.077 once, +0.076 per map, floor 0.025); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.267 once, +0.205 per map, floor 0.024); Celeris vs RELION 5 best configured: Celeris current ahead / within the floor (median difference +0.103 once, +0.022 per map, floor 0.049)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 10482 ISWI - nucleosome, ADP-BeF (crosslinked) (C1; band 1 4.21-3.37 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.431 / 0.434 / 0.432 | 0.432 | 0.003 | 0.429 / 0.432 / 0.430 | 0.793 / 0.793 / 0.794 | 3.78 / 3.78 / 3.78 | 3.78 / 3.78 / 3.78 | 547 / 563 / 560 |
| cryoSPARC NU | 0.362 / 0.363 / 0.374 | 0.363 | 0.012 | 0.362 / 0.363 / 0.374 | 0.784 / 0.784 / 0.792 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.89 | 332 / 316 / 373 |
| RELION 5, GUI defaults | 0.319 / 0.318 / 0.320 | 0.319 | 0.002 | 0.318 / 0.319 / 0.318 | 0.741 / 0.739 / 0.744 | 3.95 / 3.95 / 3.95 | 4.01 / 4.01 / 4.01 | 2611 / 2361 / 1884 |
| RELION 5 with mask | 0.365 / 0.367 / 0.367 | 0.367 | 0.002 | 0.367 / 0.368 / 0.367 | 0.766 / 0.766 / 0.768 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.95 | 8683 / 15009 / 13002 |
| RELION 5 with mask and Blush | 0.394 / 0.391 / 0.393 | 0.393 | 0.002 | 0.401 / 0.403 / 0.400 | 0.776 / 0.771 / 0.776 | 3.83 / 3.83 / 3.83 | 3.83 / 3.83 / 3.83 | 17872 / 7292 / 20168 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: Celeris current ahead / Celeris current ahead (median difference +0.070 once, +0.067 per map, floor 0.023); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.114 once, +0.112 per map, floor 0.006); Celeris vs RELION 5 best configured: Celeris current ahead / Celeris current ahead (median difference +0.039 once, +0.029 per map, floor 0.006)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 10253 TRPV5 W583A in nanodiscs (C1; band 1 3.5-2.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.294 / 0.299 / 0.300 | 0.299 | 0.007 | 0.305 / 0.308 / 0.309 | 0.741 / 0.740 / 0.743 | 3.31 / 3.31 / 3.31 | 3.31 / 3.31 / 3.31 | 2686 / 2640 / 2693 |
| cryoSPARC NU | 0.193 / 0.190 / 0.185 | 0.190 | 0.007 | 0.195 / 0.192 / 0.194 | 0.666 / 0.661 / 0.654 | 3.52 / 3.52 / 3.52 | 3.39 / 3.39 / 3.39 | 472 / 452 / 420 |
| RELION 5, GUI defaults | 0.053 / 0.036 / 0.036 | 0.036 | 0.017 | 0.061 / 0.067 / 0.065 | 0.307 / 0.266 / 0.252 | 7.97 / 8.22 / 8.22 | 3.99 / 3.99 / 3.99 | 9877 / 9609 / 11308 |
| RELION 5 with mask | 0.084 / 0.074 / 0.079 | 0.079 | 0.010 | 0.124 / 0.118 / 0.124 | 0.417 / 0.396 / 0.400 | 6.61 / 6.95 / 6.78 | 3.62 / 3.62 / 3.66 | 25225 / 25682 / 17383 |
| RELION 5 with mask and Blush | 0.080 / 0.079 / 0.078 | 0.079 | 0.003 | 0.121 / 0.125 / 0.123 | 0.451 / 0.444 / 0.445 | 6.78 / 6.95 / 6.78 | 3.62 / 3.62 / 3.62 | 22528 / 31194 / 28954 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: Celeris current ahead / Celeris current ahead (median difference +0.108 once, +0.114 per map, floor 0.015); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.262 once, +0.243 per map, floor 0.034); Celeris vs RELION 5 best configured: Celeris current ahead / Celeris current ahead (median difference +0.220 once, +0.184 per map, floor 0.019)

Best configured RELION arm on this set (higher median): RELION mask.

### 12180 sulfite reductase minimal dimer, 124 kDa (C1; band 1 3.47-2.78 A) - development data (the change was chosen on this set)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.256 / 0.257 / 0.257 | 0.257 | 0.001 | 0.254 / 0.255 / 0.255 | 0.817 / 0.815 / 0.816 | 3.35 / 3.35 / 3.35 | 3.31 / 3.31 / 3.22 | 706 / 720 / 703 |
| cryoSPARC NU | 0.267 / 0.259 / 0.258 | 0.259 | 0.009 | 0.269 / 0.267 / 0.265 | 0.834 / 0.819 / 0.820 | 3.31 / 3.35 / 3.35 | 3.18 / 3.18 / 3.18 | 822 / 812 / 807 |
| RELION 5, GUI defaults | 0.043 / 0.047 / 0.047 | 0.047 | 0.004 | 0.052 / 0.053 / 0.050 | 0.476 / 0.477 / 0.476 | 4.08 / 4.08 / 4.08 | 3.83 / 3.89 / 3.83 | 5531 / 4319 / 5813 |
| RELION 5 with mask | 0.111 / 0.107 / 0.113 | 0.111 | 0.005 | 0.145 / 0.145 / 0.140 | 0.580 / 0.577 / 0.607 | 3.82 / 3.82 / 3.77 | 3.60 / 3.55 / 3.55 | 5642 / 9597 / 9246 |
| RELION 5 with mask and Blush | 0.132 / 0.120 / 0.136 | 0.132 | 0.016 | 0.165 / 0.162 / 0.165 | 0.672 / 0.637 / 0.683 | 3.60 / 3.65 / 3.55 | 3.45 / 3.45 / 3.45 | 6737 / 7842 / 7193 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: cryoSPARC ahead / within the floor (median difference -0.002 once, -0.012 per map, floor 0.019); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.210 once, +0.203 per map, floor 0.007); Celeris vs RELION 5 best configured: Celeris current ahead / Celeris current ahead (median difference +0.125 once, +0.091 per map, floor 0.031)

Best configured RELION arm on this set (higher median): RELION mask Blush.

### 11797 E. coli RNA polymerase elongation complex, untilted collection (C1; band 1 3.88-3.1 A) - development data (the change was chosen on this set)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris | 0.160 / 0.160 / 0.166 | 0.160 | 0.006 | 0.165 / 0.170 / 0.167 | 0.364 / 0.375 / 0.385 | 9.25 / 8.35 / 8.35 | 3.75 / 3.70 / 3.75 | 904 / 918 / 885 |
| cryoSPARC NU | 0.182 / 0.196 / 0.185 | 0.185 | 0.013 | 0.184 / 0.195 / 0.188 | 0.397 / 0.399 / 0.401 | 8.09 / 9.25 / 8.09 | 3.55 / 3.45 / 3.55 | 461 / 363 / 444 |
| RELION 5, GUI defaults | 0.133 / 0.121 / 0.118 | 0.121 | 0.014 | 0.135 / 0.121 / 0.120 | 0.302 / 0.290 / 0.289 | 10.79 / 10.79 / 10.79 | 3.70 / 3.70 / 3.75 | 5329 / 3904 / 3888 |
| RELION 5 with mask | 0.147 / 0.151 / 0.155 | 0.151 | 0.008 | 0.176 / 0.182 / 0.184 | 0.346 / 0.339 / 0.352 | 10.36 / 10.36 / 10.36 | 3.65 / 3.60 / 3.65 | 6024 / 9264 / 6014 |
| RELION 5 with mask and Blush | 0.138 / 0.142 / 0.148 | 0.142 | 0.010 | 0.177 / 0.177 / 0.179 | 0.324 / 0.336 / 0.332 | 10.36 / 10.36 / 10.36 | 3.65 / 3.65 / 3.65 | 15329 / 16408 / 15101 |

Reading (rule 1 = frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris vs cryoSPARC NU: cryoSPARC ahead / within the floor (median difference -0.025 once, -0.020 per map, floor 0.026); Celeris vs RELION 5, GUI defaults: Celeris current ahead / Celeris current ahead (median difference +0.039 once, +0.047 per map, floor 0.029); Celeris vs RELION 5 best configured: within the spread / within the spread (median difference +0.009 once, -0.015 per map, floor 0.017)

Best configured RELION arm on this set (higher median): RELION mask.

### Across sets

not used to choose the change (7 sets):
- Celeris vs cryoSPARC NU: rule 1 Celeris current ahead 5, not read 1, within the spread 1; rule 2 Celeris current ahead 5, not read 1, within the spread 1
- Celeris vs RELION 5, GUI defaults: rule 1 Celeris current ahead 6, within the spread 1; rule 2 Celeris current ahead 6, within the spread 1
- Celeris vs RELION 5 best configured: rule 1 Celeris current ahead 5, RELION best configured ahead 1, within the spread 1; rule 2 Celeris current ahead 4, RELION best configured ahead 1, within the floor 1, within the spread 1
development (sir, rnap0):
- Celeris vs cryoSPARC NU: rule 1 cryoSPARC ahead 2; rule 2 within the floor 2
- Celeris vs RELION 5, GUI defaults: rule 1 Celeris current ahead 2; rule 2 Celeris current ahead 2
- Celeris vs RELION 5 best configured: rule 1 Celeris current ahead 1, within the spread 1; rule 2 Celeris current ahead 1, within the spread 1
