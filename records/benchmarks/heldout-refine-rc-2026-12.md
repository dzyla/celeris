# E1 addendum at the 0.4.0 release candidate: Celeris Refine3D at the release defaults on the nine E1 sets (2026-12)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Question: the same as records/benchmarks/heldout-refine-current.md, repeated with the release candidate's code: how do
the Refine3D defaults that Celeris 0.4.0 ships do on the nine sets of the held-out refinement test (E1)? Only the
Celeris arm is run again; the RELION and cryoSPARC maps are E1's and the RELION-mask addendum's, reused as they are and
scored again together with the new maps.

Protocol: records/benchmarks/heldout-refine-current.md, section 1 (inputs, run command, seeds, scorer, reading rules,
failure rule), unchanged, with the deviations below. E1: records/benchmarks/heldout-refine.md, data
records/data/heldout-refine.json. RELION-mask addendum: records/benchmarks/heldout-refine-relion-mask.md, data
records/data/heldout-refine-relion-mask.json.

## Code, environment, compute

- Celeris: commit 6b68eb8ee232b7db2c5eb5518f85b2bd893ac462 (release branch). The release branch's refinement code is
  unchanged since for these runs (the one later change in celeris/jobs_refine3d.py concerns user-supplied mask files,
  which these runs do not use). Every Refine3D setting at its default; `split_seed` = the seed.
- Python 3.12.13, PyTorch 2.12.0+cu130 (CUDA 13.0): the environment of heldout-refine-current.md.
- Scorer: E1's, scripts/heldout_refine.py `score` and scripts/csbench_score.py at bf89342f, relion_postprocess of
  RELION 5.0.1. Common mask and docked-once placement from E1's 27 protocol maps (`mask_from`), as before.
- Compute: one LSF job holding the four RTX 4500 Ada GPUs of one cluster node; the 27 refinements (9 sets x seeds
  1, 2, 3) ran four at a time, one GPU each, with the scoring of finished sets on the same node. EMPIAR-10309 seeds 4,
  5, 6 (the protocol's note: six seeds on this set) ran in a second job on another node with the same card
  type, three at a time. Refine3D job seconds (summary `seconds`) are the times below.

Deviations from heldout-refine-current.md: (1) all runs on one card type (RTX 4500 Ada) instead of each seed on the
card type of its E1 run; scores are unaffected, and the per-seed time ratios new / old below therefore compare
different cards where E1 used an RTX PRO 4500 Blackwell; (2) six seeds on EMPIAR-10309 instead of three; the tables
and verdicts use seeds 1-3 as the protocol fixes them, and seeds 4-6 are reported apart (last section).

## Results in brief

All 30 runs finished at the first attempt; no set was left out. Refine3D time 605-2,742 s per refinement (10-46 min;
EMPIAR-10482 shortest, EMPIAR-10253 longest), four refinements at a time on one node of RTX 4500 Ada GPUs.

Seven sets not used to select the defaults, by rule 2 (rule 1 where it differs):
- against cryoSPARC NU: Celeris higher on 6 (10470, 12708, 10309, 10166, 10482, 10253), 10722 not read; the same
  under rule 1.
- against RELION best configured: higher on 4 (12708, 10722, 10482, 10253), within the floor on 2 (10470, 10166;
  higher by rule 1), lower on 1 (10309: RELION mask median 0.325 against 0.270).
- against RELION at GUI defaults: higher on 7 under both rules (10309 by rule 2 at a median difference of +0.032
  against a floor of 0.032).
The map-start recovery (annealed multi-basin search, run only when the poses are undecided at its first search) ran
on 10309 and 10253 (every seed; the run logs say so) and was switched off by its gate on the other seven sets.
Development sets (12180, 11797): against cryoSPARC NU within the spread on 12180, within the floor on 11797 (cryoSPARC
higher by rule 1); against RELION best configured higher on 12180, within the spread on 11797.

Data: records/data/heldout-refine-rc-2026-12.json (rows and scores), heldout-refine-rc-2026-12_summary.json (per-set
values, verdicts, times, tallies, control); EMPIAR-10309 seeds 4-6: heldout-refine-rc-a2a-seeds456-2026-12.json and
_summary.json.
The tables below are the record table written by `scripts/heldout_current.py table` ("Celeris current" = the release
candidate; "Celeris" = the tag bench-2026-11-27). Its label "0.4 development code" is the release candidate.

## Per set (seeds 1-3)

### 10470 yeast fatty acid synthase, 2.6 MDa (D3; band 1 3.62-2.9 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.664 / 0.664 / 0.664 | 0.664 | 0.000 | 0.656 / 0.657 / 0.657 | 0.885 / 0.885 / 0.885 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 532 / 319 / 316 |
| Celeris, release defaults (0.4 development code) | 0.675 / 0.674 / 0.674 | 0.674 | 0.000 | 0.669 / 0.669 / 0.669 | 0.887 / 0.887 / 0.887 | 2.98 / 2.98 / 2.98 | 2.95 / 2.95 / 2.95 | 1180 / 1165 / 1152 |
| cryoSPARC NU (E1) | 0.651 / 0.652 / 0.650 | 0.651 | 0.002 | 0.659 / 0.653 / 0.659 | 0.873 / 0.874 / 0.873 | 3.00 / 3.00 / 3.00 | 2.95 / 2.95 / 2.95 | 1032 / 1092 / 1088 |
| RELION 5, GUI defaults (E1) | 0.628 / 0.630 / 0.626 | 0.628 | 0.004 | 0.627 / 0.631 / 0.627 | 0.877 / 0.878 / 0.875 | 3.03 / 3.03 / 3.03 | 2.98 / 3.00 / 3.00 | 3354 / 3372 / 3252 |
| RELION 5 mask (addendum) | 0.644 / 0.640 / 0.641 | 0.641 | 0.004 | 0.641 / 0.648 / 0.640 | 0.883 / 0.883 / 0.883 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 9649 / 5739 / 7789 |
| RELION 5 mask + Blush (addendum) | 0.655 / 0.660 / 0.663 | 0.660 | 0.007 | 0.651 / 0.666 / 0.658 | 0.887 / 0.888 / 0.888 | 3.00 / 3.00 / 3.00 | 2.98 / 2.98 / 2.98 | 8458 / 13281 / 14453 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.011 once, +0.012 per map, floor 0.001); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.024 once, +0.010 per map, floor 0.003); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.046 once, +0.042 per map, floor 0.007); Celeris current vs RELION best configured: Celeris current ahead / within the floor (median difference +0.015 once, +0.011 per map, floor 0.015); Celeris vs cryoSPARC: within the spread / within the spread (median difference +0.013 once, -0.002 per map, floor 0.003); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.035 once, +0.030 per map, floor 0.007); Celeris vs RELION best configured: within the spread / within the spread (median difference +0.004 once, -0.001 per map, floor 0.015)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 532 -> 1180 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.22); seed 2 319 -> 1165 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.66); seed 3 316 -> 1152 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.64); ratio of medians over the 1 seeds on the same card type: x2.22.

### 12708 ROOL RNA nanocage, 1.7 MDa (D4; band 1 3.88-3.1 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.226 / 0.226 / 0.225 | 0.226 | 0.001 | 0.225 / 0.225 / 0.225 | 0.584 / 0.584 / 0.584 | 3.88 / 3.88 / 3.88 | 3.69 / 3.71 / 3.74 | 257 / 248 / 251 |
| Celeris, release defaults (0.4 development code) | 0.237 / 0.237 / 0.237 | 0.237 | 0.000 | 0.237 / 0.238 / 0.237 | 0.589 / 0.589 / 0.589 | 3.85 / 3.85 / 3.85 | 3.66 / 3.69 / 3.58 | 988 / 1010 / 1006 |
| cryoSPARC NU (E1) | 0.233 / 0.233 / 0.234 | 0.233 | 0.001 | 0.232 / 0.231 / 0.233 | 0.591 / 0.590 / 0.591 | 3.85 / 3.85 / 3.85 | 3.69 / 3.69 / 3.69 | 2227 / 1242 / 2531 |
| RELION 5, GUI defaults (E1) | 0.173 / 0.171 / 0.171 | 0.171 | 0.002 | 0.177 / 0.175 / 0.175 | 0.554 / 0.551 / 0.553 | 4.13 / 4.13 / 4.13 | 3.88 / 3.91 / 3.91 | 1592 / 1764 / 1729 |
| RELION 5 mask (addendum) | 0.205 / 0.204 / 0.204 | 0.204 | 0.001 | 0.207 / 0.206 / 0.207 | 0.569 / 0.569 / 0.570 | 3.91 / 3.91 / 3.91 | 3.85 / 3.82 / 3.85 | 6453 / 5445 / 3092 |
| RELION 5 mask + Blush (addendum) | 0.232 / 0.232 / 0.232 | 0.232 | 0.001 | 0.229 / 0.229 / 0.230 | 0.596 / 0.596 / 0.596 | 3.85 / 3.85 / 3.85 | 3.69 / 3.71 / 3.69 | 7218 / 5768 / 13988 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.011 once, +0.012 per map, floor 0.003); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.004 once, +0.005 per map, floor 0.001); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.066 once, +0.062 per map, floor 0.004); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.005 once, +0.008 per map, floor 0.001); Celeris vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.007 once, -0.007 per map, floor 0.003); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.054 once, +0.050 per map, floor 0.004); Celeris vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.006 once, -0.004 per map, floor 0.003)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 257 -> 988 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.84); seed 2 248 -> 1010 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x4.08); seed 3 251 -> 1006 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x4.00); ratio of medians over the 0 seeds on the same card type: x-.

### 10722 human CNGA1 channel, apo (C4; band 1 3.25-2.6 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.460 / 0.461 / 0.461 | 0.461 | 0.001 | 0.468 / 0.470 / 0.470 | 0.847 / 0.846 / 0.847 | 2.76 / 2.76 / 2.73 | 2.86 / 2.86 / 2.89 | 305 / 564 / 560 |
| Celeris, release defaults (0.4 development code) | 0.519 / 0.518 / 0.517 | 0.518 | 0.002 | 0.527 / 0.526 / 0.525 | 0.855 / 0.855 / 0.854 | 2.70 / 2.73 / 2.73 | 2.79 / 2.76 / 2.76 | 1072 / 1044 / 1046 |
| cryoSPARC NU (E1) | -0.074 / -0.074 / -0.074 | -0.074 | 0.000 | -0.074 / -0.074 / -0.073 | 0.112 / 0.111 / 0.111 | 4.26 / 4.26 / 4.26 | 3.24 / 3.24 / 3.24 | 916 / 805 / 827 |
| RELION 5, GUI defaults (E1) | 0.391 / 0.390 / 0.392 | 0.391 | 0.002 | 0.396 / 0.392 / 0.392 | 0.827 / 0.830 / 0.833 | 2.83 / 2.79 / 2.83 | 2.96 / 2.96 / 2.96 | 7668 / 7046 / 8525 |
| RELION 5 mask (addendum) | 0.420 / 0.412 / 0.405 | 0.412 | 0.015 | 0.424 / 0.416 / 0.412 | 0.838 / 0.836 / 0.831 | 2.76 / 2.79 / 2.83 | 2.96 / 2.96 / 2.89 | 17527 / 9410 / 18438 |
| RELION 5 mask + Blush (addendum) | 0.403 / 0.392 / 0.404 | 0.403 | 0.012 | 0.442 / 0.439 / 0.434 | 0.810 / 0.799 / 0.818 | 2.86 / 2.86 / 2.83 | 2.89 / 2.93 / 2.89 | 20053 / 15228 / 27591 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.057 once, +0.056 per map, floor 0.004); Celeris current vs cryoSPARC: not read / not read; Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.127 once, +0.134 per map, floor 0.004); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.106 once, +0.110 per map, floor 0.029); Celeris vs cryoSPARC: not read / not read; Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.070 once, +0.077 per map, floor 0.004); Celeris vs RELION best configured: Celeris ahead / Celeris ahead (median difference +0.049 once, +0.054 per map, floor 0.029)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 305 -> 1072 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.52); seed 2 564 -> 1044 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.85); seed 3 560 -> 1046 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.87); ratio of medians over the 2 seeds on the same card type: x1.86.

### 10309 adenosine A2A receptor - mini-Gs - Nb35, 137 kDa (C1; band 1 5.14-4.11 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.010 / 0.007 / 0.002 | 0.007 | 0.008 | 0.004 / 0.007 / 0.002 | 0.042 / 0.036 / 0.028 | 12.35 / 12.35 / 12.35 | 10.03 / 10.03 / 8.92 | 97 / 140 / 139 |
| Celeris, release defaults (0.4 development code) | 0.261 / 0.270 / 0.270 | 0.270 | 0.009 | 0.401 / 0.423 / 0.410 | 0.364 / 0.350 / 0.353 | 8.45 / 8.92 / 8.92 | 4.34 / 4.34 / 4.22 | 716 / 718 / 708 |
| cryoSPARC NU (E1) | 0.036 / -0.005 / 0.007 | 0.007 | 0.041 | 0.044 / -0.003 / 0.010 | 0.129 / 0.046 / 0.059 | 11.46 / 13.38 / 13.38 | 7.29 / 9.44 / 9.44 | 301 / 160 / 140 |
| RELION 5, GUI defaults (E1) | 0.238 / 0.236 / 0.252 | 0.238 | 0.016 | 0.337 / 0.336 / 0.362 | 0.442 / 0.467 / 0.457 | 7.64 / 7.64 / 7.30 | 4.72 / 4.72 / 4.72 | 3762 / 5038 / 2968 |
| RELION 5 mask (addendum) | 0.327 / 0.325 / 0.315 | 0.325 | 0.011 | 0.468 / 0.462 / 0.462 | 0.497 / 0.499 / 0.493 | 6.98 / 6.17 / 6.98 | 4.46 / 4.46 / 4.46 | 20873 / 17427 / 13218 |
| RELION 5 mask + Blush (addendum) | 0.031 / 0.033 / 0.023 | 0.031 | 0.009 | 0.023 / 0.032 / 0.029 | 0.062 / 0.060 / 0.057 | 16.05 / 16.05 / 16.05 | 3.82 / 3.73 / 3.65 | 34156 / 76897 / 79908 |
| Celeris main 1dd9c9fb (E1 extra arm; not read) | 0.245 / 0.240 / 0.256 | 0.245 | 0.016 | 0.378 / 0.372 / 0.400 | 0.313 / 0.311 / 0.328 | 9.44 / 9.44 / 8.92 | 4.22 / 4.34 / 4.34 | 626 / 627 / 596 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.263 once, +0.406 per map, floor 0.018); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.263 once, +0.400 per map, floor 0.081); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.032 once, +0.073 per map, floor 0.032); Celeris current vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.055 once, -0.052 per map, floor 0.022); Celeris vs cryoSPARC: within the spread / within the spread (median difference +0.001 once, -0.006 per map, floor 0.081); Celeris vs RELION: RELION ahead / RELION ahead (median difference -0.230 once, -0.333 per map, floor 0.032); Celeris vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.317 once, -0.458 per map, floor 0.022)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 97 -> 716 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x7.40); seed 2 140 -> 718 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x5.14); seed 3 139 -> 708 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x5.10); ratio of medians over the 3 seeds on the same card type: x5.16.

### 10166 human 26S proteasome with oprozomib (C1; band 1 4.75-3.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.515 / 0.516 / 0.515 | 0.515 | 0.000 | 0.511 / 0.514 / 0.511 | 0.681 / 0.681 / 0.681 | 4.10 / 4.10 / 4.10 | 4.03 / 4.06 / 4.03 | 1066 / 590 / 583 |
| Celeris, release defaults (0.4 development code) | 0.558 / 0.558 / 0.557 | 0.558 | 0.001 | 0.558 / 0.557 / 0.557 | 0.693 / 0.693 / 0.693 | 4.06 / 4.06 / 4.06 | 3.92 / 3.92 / 3.95 | 2128 / 2141 / 2136 |
| cryoSPARC NU (E1) | 0.493 / 0.480 / 0.481 | 0.481 | 0.012 | 0.493 / 0.481 / 0.481 | 0.677 / 0.672 / 0.671 | 4.18 / 4.22 / 4.22 | 4.06 / 4.10 / 4.10 | 868 / 672 / 672 |
| RELION 5, GUI defaults (E1) | 0.284 / 0.291 / 0.296 | 0.291 | 0.012 | 0.352 / 0.354 / 0.351 | 0.524 / 0.534 / 0.541 | 6.47 / 6.37 / 6.37 | 4.45 / 4.35 / 4.45 | 27218 / 26944 / 29342 |
| RELION 5 mask (addendum) | 0.422 / 0.418 / 0.414 | 0.418 | 0.008 | 0.450 / 0.449 / 0.451 | 0.621 / 0.618 / 0.614 | 4.31 / 4.31 / 4.35 | 4.18 / 4.18 / 4.14 | 62994 / 105035 / 112297 |
| RELION 5 mask + Blush (addendum) | 0.455 / 0.472 / 0.448 | 0.455 | 0.025 | 0.536 / 0.530 / 0.535 | 0.617 / 0.633 / 0.612 | 4.27 / 4.18 / 4.27 | 4.03 / 4.03 / 4.03 | 166166 / 136662 / 138281 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.042 once, +0.046 per map, floor 0.002); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.077 once, +0.076 per map, floor 0.025); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.267 once, +0.205 per map, floor 0.024); Celeris current vs RELION best configured: Celeris current ahead / within the floor (median difference +0.103 once, +0.022 per map, floor 0.049); Celeris vs cryoSPARC: Celeris ahead / Celeris ahead (median difference +0.035 once, +0.030 per map, floor 0.025); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.224 once, +0.160 per map, floor 0.024); Celeris vs RELION best configured: within the spread / within the spread (median difference +0.061 once, -0.024 per map, floor 0.049)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 1066 -> 2128 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.00); seed 2 590 -> 2141 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.63); seed 3 583 -> 2136 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.67); ratio of medians over the 1 seeds on the same card type: x2.00.

### 10482 ISWI - nucleosome, ADP-BeF (crosslinked) (C1; band 1 4.21-3.37 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.398 / 0.399 / 0.398 | 0.398 | 0.002 | 0.396 / 0.398 / 0.396 | 0.784 / 0.784 / 0.784 | 3.83 / 3.83 / 3.83 | 3.89 / 3.83 / 3.89 | 177 / 256 / 252 |
| Celeris, release defaults (0.4 development code) | 0.431 / 0.434 / 0.433 | 0.433 | 0.003 | 0.429 / 0.432 / 0.431 | 0.793 / 0.793 / 0.794 | 3.78 / 3.78 / 3.78 | 3.78 / 3.78 / 3.78 | 605 / 620 / 610 |
| cryoSPARC NU (E1) | 0.362 / 0.363 / 0.374 | 0.363 | 0.012 | 0.362 / 0.363 / 0.374 | 0.784 / 0.784 / 0.792 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.89 | 332 / 316 / 373 |
| RELION 5, GUI defaults (E1) | 0.319 / 0.318 / 0.320 | 0.319 | 0.002 | 0.318 / 0.319 / 0.318 | 0.741 / 0.739 / 0.744 | 3.95 / 3.95 / 3.95 | 4.01 / 4.01 / 4.01 | 2611 / 2361 / 1884 |
| RELION 5 mask (addendum) | 0.365 / 0.367 / 0.367 | 0.367 | 0.002 | 0.367 / 0.368 / 0.367 | 0.766 / 0.766 / 0.768 | 3.89 / 3.89 / 3.89 | 3.89 / 3.89 / 3.95 | 8683 / 15009 / 13002 |
| RELION 5 mask + Blush (addendum) | 0.394 / 0.391 / 0.393 | 0.393 | 0.002 | 0.401 / 0.403 / 0.400 | 0.776 / 0.771 / 0.776 | 3.83 / 3.83 / 3.83 | 3.83 / 3.83 / 3.83 | 17872 / 7292 / 20168 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.034 once, +0.035 per map, floor 0.006); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.070 once, +0.068 per map, floor 0.023); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.114 once, +0.113 per map, floor 0.006); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.040 once, +0.029 per map, floor 0.006); Celeris vs cryoSPARC: Celeris ahead / Celeris ahead (median difference +0.036 once, +0.033 per map, floor 0.023); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.080 once, +0.078 per map, floor 0.004); Celeris vs RELION best configured: within the spread / within the spread (median difference +0.005 once, -0.005 per map, floor 0.005)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 177 -> 605 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.41); seed 2 256 -> 620 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.42); seed 3 252 -> 610 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.42); ratio of medians over the 2 seeds on the same card type: x2.42.

### 10253 TRPV5 W583A in nanodiscs (C1; band 1 3.5-2.8 A)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.237 / 0.239 / 0.237 | 0.237 | 0.002 | 0.252 / 0.253 / 0.253 | 0.712 / 0.713 / 0.711 | 3.39 / 3.39 / 3.39 | 3.35 / 3.35 / 3.39 | 352 / 352 / 270 |
| Celeris, release defaults (0.4 development code) | 0.294 / 0.297 / 0.299 | 0.297 | 0.005 | 0.306 / 0.305 / 0.307 | 0.740 / 0.740 / 0.741 | 3.31 / 3.31 / 3.31 | 3.31 / 3.27 / 3.31 | 2742 / 2724 / 2690 |
| cryoSPARC NU (E1) | 0.193 / 0.190 / 0.185 | 0.190 | 0.007 | 0.195 / 0.192 / 0.194 | 0.666 / 0.661 / 0.654 | 3.52 / 3.52 / 3.52 | 3.39 / 3.39 / 3.39 | 472 / 452 / 420 |
| RELION 5, GUI defaults (E1) | 0.053 / 0.036 / 0.036 | 0.036 | 0.017 | 0.061 / 0.067 / 0.065 | 0.307 / 0.266 / 0.252 | 7.97 / 8.22 / 8.22 | 3.99 / 3.99 / 3.99 | 9877 / 9609 / 11308 |
| RELION 5 mask (addendum) | 0.084 / 0.074 / 0.079 | 0.079 | 0.010 | 0.124 / 0.118 / 0.124 | 0.417 / 0.396 / 0.400 | 6.61 / 6.95 / 6.78 | 3.62 / 3.62 / 3.66 | 25225 / 25682 / 17383 |
| RELION 5 mask + Blush (addendum) | 0.080 / 0.079 / 0.078 | 0.079 | 0.003 | 0.121 / 0.125 / 0.123 | 0.451 / 0.444 / 0.445 | 6.78 / 6.95 / 6.78 | 3.62 / 3.62 / 3.62 | 22528 / 31194 / 28954 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.060 once, +0.054 per map, floor 0.010); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.107 once, +0.112 per map, floor 0.015); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.261 once, +0.242 per map, floor 0.034); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.218 once, +0.183 per map, floor 0.019); Celeris vs cryoSPARC: Celeris ahead / Celeris ahead (median difference +0.047 once, +0.058 per map, floor 0.015); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.201 once, +0.188 per map, floor 0.034); Celeris vs RELION best configured: Celeris ahead / Celeris ahead (median difference +0.158 once, +0.129 per map, floor 0.019)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 352 -> 2742 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x7.79); seed 2 352 -> 2724 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x7.74); seed 3 270 -> 2690 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x9.97); ratio of medians over the 0 seeds on the same card type: x-.

### 12180 sulfite reductase minimal dimer, 124 kDa (C1; band 1 3.47-2.78 A) - development data (the change was chosen on this set)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.210 / 0.209 / 0.201 | 0.209 | 0.009 | 0.209 / 0.211 / 0.199 | 0.782 / 0.779 / 0.783 | 3.45 / 3.45 / 3.45 | 3.35 / 3.35 / 3.40 | 366 / 367 / 431 |
| Celeris, release defaults (0.4 development code) | 0.262 / 0.258 / 0.258 | 0.258 | 0.004 | 0.259 / 0.256 / 0.256 | 0.817 / 0.816 / 0.817 | 3.35 / 3.35 / 3.35 | 3.35 / 3.31 / 3.35 | 825 / 821 / 782 |
| cryoSPARC NU (E1) | 0.267 / 0.259 / 0.258 | 0.259 | 0.009 | 0.269 / 0.267 / 0.265 | 0.834 / 0.819 / 0.820 | 3.31 / 3.35 / 3.35 | 3.18 / 3.18 / 3.18 | 822 / 812 / 807 |
| RELION 5, GUI defaults (E1) | 0.043 / 0.047 / 0.047 | 0.047 | 0.004 | 0.052 / 0.053 / 0.050 | 0.476 / 0.477 / 0.476 | 4.08 / 4.08 / 4.08 | 3.83 / 3.89 / 3.83 | 5531 / 4319 / 5813 |
| RELION 5 mask (addendum) | 0.111 / 0.107 / 0.113 | 0.111 | 0.005 | 0.145 / 0.145 / 0.140 | 0.580 / 0.577 / 0.607 | 3.82 / 3.82 / 3.77 | 3.60 / 3.55 / 3.55 | 5642 / 9597 / 9246 |
| RELION 5 mask + Blush (addendum) | 0.132 / 0.120 / 0.136 | 0.132 | 0.016 | 0.165 / 0.162 / 0.165 | 0.672 / 0.637 / 0.683 | 3.60 / 3.65 / 3.55 | 3.45 / 3.45 / 3.45 | 6737 / 7842 / 7193 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.049 once, +0.047 per map, floor 0.019); Celeris current vs cryoSPARC: within the spread / within the spread (median difference -0.001 once, -0.011 per map, floor 0.019); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.211 once, +0.204 per map, floor 0.008); Celeris current vs RELION best configured: Celeris current ahead / Celeris current ahead (median difference +0.127 once, +0.091 per map, floor 0.031); Celeris vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.050 once, -0.058 per map, floor 0.019); Celeris vs RELION: Celeris ahead / Celeris ahead (median difference +0.162 once, +0.157 per map, floor 0.019); Celeris vs RELION best configured: Celeris ahead / Celeris ahead (median difference +0.077 once, +0.045 per map, floor 0.031)

Best configured RELION arm on this set (higher median): RELION mask Blush.

Time, new / old (Refine3D job seconds): seed 1 366 -> 825 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.25); seed 2 367 -> 821 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x2.24); seed 3 431 -> 782 s (RTX 4500 Ada Generation -> RTX 4500 Ada Generation, x1.81); ratio of medians over the 3 seeds on the same card type: x2.24.

Check against refine-po-small-2026-11 (adopted defaults, quick scorer): 0.258 / 0.258 / 0.256; here 0.262 / 0.258 / 0.258 (differences +0.004 / +0.000 / +0.002).

### 11797 E. coli RNA polymerase elongation complex, untilted collection (C1; band 1 3.88-3.1 A) - development data (the change was chosen on this set)

| Program | Band 1, common mask, docked once (seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.146 / 0.147 / 0.144 | 0.146 | 0.003 | 0.148 / 0.162 / 0.154 | 0.343 / 0.364 / 0.359 | 10.36 / 9.25 / 10.36 | 3.75 / 3.75 / 3.87 | 317 / 276 / 276 |
| Celeris, release defaults (0.4 development code) | 0.160 / 0.169 / 0.164 | 0.164 | 0.009 | 0.168 / 0.184 / 0.167 | 0.367 / 0.388 / 0.382 | 8.35 / 8.35 / 8.35 | 3.75 / 3.75 / 3.70 | 986 / 915 / 924 |
| cryoSPARC NU (E1) | 0.182 / 0.196 / 0.185 | 0.185 | 0.013 | 0.184 / 0.195 / 0.188 | 0.397 / 0.399 / 0.401 | 8.09 / 9.25 / 8.09 | 3.55 / 3.45 / 3.55 | 461 / 363 / 444 |
| RELION 5, GUI defaults (E1) | 0.133 / 0.121 / 0.118 | 0.121 | 0.014 | 0.135 / 0.121 / 0.120 | 0.302 / 0.290 / 0.289 | 10.79 / 10.79 / 10.79 | 3.70 / 3.70 / 3.75 | 5329 / 3904 / 3888 |
| RELION 5 mask (addendum) | 0.147 / 0.151 / 0.155 | 0.151 | 0.008 | 0.176 / 0.182 / 0.184 | 0.346 / 0.339 / 0.352 | 10.36 / 10.36 / 10.36 | 3.65 / 3.60 / 3.65 | 6024 / 9264 / 6014 |
| RELION 5 mask + Blush (addendum) | 0.138 / 0.142 / 0.148 | 0.142 | 0.010 | 0.177 / 0.177 / 0.179 | 0.324 / 0.336 / 0.332 | 10.36 / 10.36 / 10.36 | 3.65 / 3.65 / 3.65 | 15329 / 16408 / 15101 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / within the floor (median difference +0.018 once, +0.014 per map, floor 0.018); Celeris current vs cryoSPARC: cryoSPARC ahead / within the floor (median difference -0.021 once, -0.019 per map, floor 0.026); Celeris current vs RELION: Celeris current ahead / Celeris current ahead (median difference +0.044 once, +0.048 per map, floor 0.029); Celeris current vs RELION best configured: within the spread / within the spread (median difference +0.014 once, -0.014 per map, floor 0.018); Celeris vs cryoSPARC: cryoSPARC ahead / cryoSPARC ahead (median difference -0.039 once, -0.034 per map, floor 0.026); Celeris vs RELION: Celeris ahead / within the floor (median difference +0.025 once, +0.033 per map, floor 0.029); Celeris vs RELION best configured: RELION best configured ahead / within the floor (median difference -0.005 once, -0.028 per map, floor 0.017)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): seed 1 317 -> 986 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.11); seed 2 276 -> 915 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.31); seed 3 276 -> 924 s (RTX PRO 4500 Blackwell -> RTX 4500 Ada Generation, x3.34); ratio of medians over the 0 seeds on the same card type: x-.

Check against refine-po-small-2026-11 (adopted defaults, quick scorer): 0.157 / 0.154 / 0.154; here 0.160 / 0.169 / 0.164 (differences +0.003 / +0.015 / +0.010).

### Across sets

not used to choose the change (7 sets):
- Celeris current vs Celeris: rule 1 Celeris current ahead 7; rule 2 Celeris current ahead 7
- Celeris current vs cryoSPARC: rule 1 Celeris current ahead 6, not read 1; rule 2 Celeris current ahead 6, not read 1
- Celeris current vs RELION: rule 1 Celeris current ahead 7; rule 2 Celeris current ahead 7
- Celeris current vs RELION best configured: rule 1 Celeris current ahead 6, RELION best configured ahead 1; rule 2 Celeris current ahead 4, RELION best configured ahead 1, within the floor 2
- Celeris vs cryoSPARC: rule 1 Celeris ahead 3, cryoSPARC ahead 1, not read 1, within the spread 2; rule 2 Celeris ahead 3, cryoSPARC ahead 1, not read 1, within the spread 2
- Celeris vs RELION: rule 1 Celeris ahead 6, RELION ahead 1; rule 2 Celeris ahead 6, RELION ahead 1
- Celeris vs RELION best configured: rule 1 Celeris ahead 2, RELION best configured ahead 2, within the spread 3; rule 2 Celeris ahead 2, RELION best configured ahead 2, within the spread 3
development (sir, rnap0):
- Celeris current vs Celeris: rule 1 Celeris current ahead 2; rule 2 Celeris current ahead 1, within the floor 1
- Celeris current vs cryoSPARC: rule 1 cryoSPARC ahead 1, within the spread 1; rule 2 within the floor 1, within the spread 1
- Celeris current vs RELION: rule 1 Celeris current ahead 2; rule 2 Celeris current ahead 2
- Celeris current vs RELION best configured: rule 1 Celeris current ahead 1, within the spread 1; rule 2 Celeris current ahead 1, within the spread 1
- Celeris vs cryoSPARC: rule 1 cryoSPARC ahead 2; rule 2 cryoSPARC ahead 2
- Celeris vs RELION: rule 1 Celeris ahead 2; rule 2 Celeris ahead 1, within the floor 1
- Celeris vs RELION best configured: rule 1 Celeris ahead 1, RELION best configured ahead 1; rule 2 Celeris ahead 1, within the floor 1

Control (earlier maps rescored against the RELION-mask addendum's record): 276 band-1 values; largest difference 0.0164; 6 above 0.002: fas RELION seed 1 per map -0.0106; fas RELION seed 2 per map -0.0092; fas cryoSPARC seed 3 per map +0.0078; fas RELION mask Blush seed 1 per map -0.0164; fas RELION mask Blush seed 2 per map +0.0100; fas RELION mask seed 2 per map +0.0105

### EMPIAR-10309 seeds 4, 5, 6 (release candidate; other arms as above)

#### 10309 adenosine A2A receptor - mini-Gs - Nb35, 137 kDa (C1; band 1 5.14-4.11 A)

| Program | Band 1, common mask, docked once (Celeris current: seeds 4 / 5 / 6; other arms seeds 1 / 2 / 3) | median | spread | docked per map | Band 2 | Map-model FSC 0.5 (A) | relion_postprocess common mask (A) | Time per run (s) |
|---|---|---|---|---|---|---|---|---|
| Celeris, tag bench-2026-11-27 (E1) | 0.010 / 0.007 / 0.002 | 0.007 | 0.008 | 0.004 / 0.007 / 0.002 | 0.042 / 0.036 / 0.028 | 12.35 / 12.35 / 12.35 | 10.03 / 10.03 / 8.92 | 97 / 140 / 139 |
| Celeris, release defaults (0.4 development code) | 0.263 / 0.274 / 0.253 | 0.263 | 0.021 | 0.420 / 0.415 / 0.375 | 0.346 / 0.338 / 0.329 | 9.44 / 8.92 / 9.44 | 4.34 / 4.34 / 4.46 | 657 / 656 / 671 |
| cryoSPARC NU (E1) | 0.036 / -0.005 / 0.007 | 0.007 | 0.041 | 0.044 / -0.003 / 0.010 | 0.129 / 0.046 / 0.059 | 11.46 / 13.38 / 13.38 | 7.29 / 9.44 / 9.44 | 301 / 160 / 140 |
| RELION 5, GUI defaults (E1) | 0.238 / 0.236 / 0.252 | 0.238 | 0.016 | 0.337 / 0.336 / 0.362 | 0.442 / 0.467 / 0.457 | 7.64 / 7.64 / 7.30 | 4.72 / 4.72 / 4.72 | 3762 / 5038 / 2968 |
| RELION 5 mask (addendum) | 0.327 / 0.325 / 0.315 | 0.325 | 0.011 | 0.468 / 0.462 / 0.462 | 0.497 / 0.499 / 0.493 | 6.98 / 6.17 / 6.98 | 4.46 / 4.46 / 4.46 | 20873 / 17427 / 13218 |
| RELION 5 mask + Blush (addendum) | 0.031 / 0.033 / 0.023 | 0.031 | 0.009 | 0.024 / 0.032 / 0.029 | 0.062 / 0.060 / 0.057 | 16.05 / 16.05 / 16.05 | 3.82 / 3.73 / 3.65 | 34156 / 76897 / 79908 |
| Celeris main 1dd9c9fb (E1 extra arm; not read) | 0.245 / 0.240 / 0.256 | 0.245 | 0.016 | 0.378 / 0.372 / 0.400 | 0.313 / 0.311 / 0.328 | 9.44 / 9.44 / 8.92 | 4.22 / 4.34 / 4.34 | 626 / 627 / 596 |

Reading (rule 1 = E1's frozen rule / rule 2 = with the 2x-seed-spread floor): Celeris current vs Celeris: Celeris current ahead / Celeris current ahead (median difference +0.255 once, +0.411 per map, floor 0.041); Celeris current vs cryoSPARC: Celeris current ahead / Celeris current ahead (median difference +0.256 once, +0.405 per map, floor 0.081); Celeris current vs RELION: Celeris current ahead / within the floor (median difference +0.025 once, +0.078 per map, floor 0.041); Celeris current vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.062 once, -0.047 per map, floor 0.041); Celeris vs cryoSPARC: within the spread / within the spread (median difference +0.001 once, -0.006 per map, floor 0.081); Celeris vs RELION: RELION ahead / RELION ahead (median difference -0.230 once, -0.333 per map, floor 0.032); Celeris vs RELION best configured: RELION best configured ahead / RELION best configured ahead (median difference -0.317 once, -0.458 per map, floor 0.022)

Best configured RELION arm on this set (higher median): RELION mask.

Time, new / old (Refine3D job seconds): ; ratio of medians over the 0 seeds on the same card type: x-.

Six seeds of the release candidate on EMPIAR-10309 (seeds 1-3 above, 4-6 here), band 1 in the common mask: docked once
0.261 / 0.270 / 0.270 / 0.263 / 0.274 / 0.253, median 0.266, range 0.253-0.274; docked per map 0.401 / 0.423 / 0.410 /
0.420 / 0.415 / 0.375, median 0.413, range 0.375-0.423. Every seed is below every RELION-mask seed (0.315-0.327 docked
once, 0.462-0.468 per map) and above every RELION GUI-default seed (0.236-0.252, 0.336-0.362) and every cryoSPARC NU
seed. Seeds 4-6 alone read against RELION at GUI defaults "within the floor" by rule 2 (median difference +0.025
against a floor of 0.041); the protocol's reading uses seeds 1-3. Times of seeds 4-6: 657 / 657 / 671 s.
