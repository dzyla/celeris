# Correctness suite, movies to map: three public entries of 100 movies each, run a second time

The movies-to-map part of `correctness-suite.md` repeated unchanged: the panel's default arm (`scripts/panel_run.py run
panel.json ID --arms default`, as the first run's job script), three public entries of 100 movies each, symmetry and particle
diameter stated, the 2D classes chosen by the Live rule (<= 10 A, relaxed to 15 / 20 A when fewer than 3 classes pass).
Correct = map-model FSC 0.5 within 2 x the reported resolution and finer than 12 A (the panel's rule, written before the runs).
The first run's job script also asked each map-model FSC 0.5 to be at most 10 % coarser than on 2026-12-02 (10025 2.79,
10028 4.46, 10097 4.60 A); that is checked as well. The round trips, FSC parity, noise controls and regression guard of the
record were not part of this rerun (round trips: record interop-roundtrip-rc).

## Run

- Code: commit d69c56e0b.
- Hardware: the cluster's LSF GPU queue, one LSF job per entry, one NVIDIA RTX A5000 (24 GB) held exclusively, 8 cores, 64 GB,
  all three on one 4-GPU node beside the beta-gal set of `auto-chain-rc.md` (the first run: the same node type, three jobs on
  one node). Started 07:51 MST.

## Results

| Case | Symmetry | Particles | Reported (A) | Map-model FSC 0.5 (A) | First run (A) | CC_mask | Wall time (s) | Reading |
|---|---|---|---|---|---|---|---|---|
| m1 (EMPIAR-10025, T20S) | D7 | 48,433 | 2.67 | 2.781 | 2.79 | 0.82 | 2,180 | correct |
| m2 (EMPIAR-10028, 80S ribosome) | C1 | 7,977 | 4.16 | 4.398 | 4.41 | 0.78 | 2,311 | correct |
| m3 (EMPIAR-10097, HA trimer, tilted collection) | C3 | 72,294 | 3.42 | 4.544 | 3.75 | 0.74 | 3,060 | correct |

3 of 3 correct; each also within 10 % of its 2026-12-02 value. m2's Live rule was relaxed to 15 A (fewer than 3 classes passed
at 10 A), as in the first run; no other intervention, no failure or wait. m3 reads 4.544 A against the first run's 3.75 A
(2026-12-02: 4.60 A): within the rule (1.33 x the reported 3.42 A). Deposited map against the route's map, masked FSC 0.5:
m1 2.98 A, m2 4.16 A.

## Files

Cluster: `<work>/suite/EMPIAR-100{25,28,97}.json` and projects, logs `<work>/logs/suite_*`.
Here: `data/r6_summary.json` ("suite").

## Repeat at 1cfcef747 (the 0.4.4 code)

The three movies-to-map cases run again with the package at commit 1cfcef747, one RTX A5000 each, the same driver and
reading (data: records/data/auto-chain-rc-044/r6_summary.json, key `suite`). All three correct:

| case | particles | reported (A) | mm (A) | CC_mask | wall (s) |
|---|---|---|---|---|---|
| EMPIAR-10025 (D7) | 45,933 | 2.69 | 2.786 | 0.821 | 1,941 |
| EMPIAR-10028 (C1; Live's rule relaxed to 15 A) | 8,656 | 4.07 | 4.372 | 0.783 | 1,986 |
| EMPIAR-10097 (C3; run at c1b648145, below) | 70,347 | 3.32 | 3.586 | 0.801 | 2,779 |

### EMPIAR-10097 at c1b648145 (the release code)

This entry's MotionCtf estimates the gain from the movies, and gate63 changed that estimate's background, so the case was
run again at c1b648145 (LSF 97744, one RTX A5000, the same driver and reading); its row above is from that run. At
1cfcef747 it gave 66,761 particles, 3.29 A, map-model FSC 0.5 3.377 A, CC_mask 0.853, 2,964 s. Still correct.
