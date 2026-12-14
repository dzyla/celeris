# Movies to a map without a class choice: the protocol run again at the 0.4.0 release candidate

The protocol of `auto-chain.md` (section 1, with its amendments) repeated unchanged on the release branch: the same five
sets, the same stated values, the same shared stages and the six routes (A, B1, B2, B3, R, C), the same scorer and pass rule,
the same driver (`scripts/autochain_run.py run SET`), one run per route and set. The post hoc readings of `auto-chain.md`
section 2 (the 10444 curves read from 20 A inward; amendment 1, the loosened rule of `auto-chain-rescore-relion.md`) were
applied the same way, after the runs, and decide nothing here either. The RELION 5 arm of the rescore was not run again: its
rows are those of the first run.

## Run

- Code: the 0.4.0 release candidate d69c56e0b (the release branch head on 2026-12-13); the driver, scorer and rescore at the same commit.
- Hardware: the cluster's LSF GPU queue, one LSF job per set (all routes and the scoring inside it), one NVIDIA RTX A5000
  (24 GB) held exclusively, 8 cores, 64 GB - as the first run. Four sets ran at once on one 4-GPU node (10444, 10028, 10345,
  T20S) and beta-gal on a second node of the same type beside the three correctness-suite cases (`correctness-suite-rc.md`);
  the first run had at most three jobs per node. Started 07:51, last set ended 10:32 MST.
- Post hoc job (one RTX A5000): the 10444 curves (every final map, `curves.py` of the first run with the paths changed), the
  amendment-1 rescore of every final map with the deposited-map calibration rows, and the verdicts with the first run's RELION
  rows.
- Compute: LSF run time of the five set jobs 26,222 s = 7.3 GPU-hours (the jobs' own time 6.2 GPU-hours); the post hoc
  job 4.6 h on one GPU, mostly the rescore.
- Interventions: none in the shared stages of any set; the Live rule of route R was relaxed to 15 A on 10028 and to 20 A on
  10345 (as in the first run). No job failed or waited in any route.

## Results

`res` = the job's corrected masked FSC 0.143; `mm` = map-model FSC 0.5 against the deposited model; `vs EMDB` = masked FSC
0.5 of the deposited map aligned onto the route's map; wall = the route's own jobs (s). Shared stages 302 / 499 / 907 / 838 /
899 s (beta-gal / T20S / 10028 / 10345 / 10444). First run's `mm` in brackets.

### beta-gal (24 movies; 6,191 extracted; human reference 3.129 A; ref for Q = 2.985 A, route C)

| route | particles | res | mm | CC_mask | vs EMDB | wall | U C Q | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 6,163 | 2.93 | 2.973 (2.981) | 0.771 | 3.02 | 566 | yes yes yes | pass |
| B1 | 5,460 | 2.93 | 2.975 (2.981) | 0.767 | 3.02 | 465 | yes yes yes | pass |
| B2 | 4,443 | 2.93 | 2.974 (2.980) | 0.754 | 3.02 | 441 | yes yes yes | pass |
| B3 | 5,465 | 2.93 | 2.976 (2.982) | 0.768 | 3.02 | 427 | yes yes yes | pass |
| R | 3,157 | 3.16 | 3.146 (3.010) | 0.681 | 3.16 | 388 | yes yes yes | pass |
| C | 5,088 | 2.99 | 2.985 (2.996) | 0.759 | 3.02 | 471 | yes yes yes | pass |

### T20S (20 movies; 13,294 extracted; ref 3.084 A, route C)

| route | particles | res | mm | CC_mask | vs EMDB | wall | U C Q | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 12,946 | 2.94 | 2.989 (2.977) | 0.807 | 3.18 | 464 | yes yes yes | pass |
| B1 | 2,211 | 3.38 | 3.370 (3.317) | 0.743 | 3.61 | 336 | yes yes yes (3.370 <= 3.392) | pass |
| B2 | 7,891 | 2.85 | 2.962 (2.961) | 0.815 | 3.13 | 371 | yes yes yes | pass |
| B3 | 11,094 | 2.96 | 2.978 (2.973) | 0.809 | 3.18 | 396 | yes yes yes | pass |
| R | 8,887 | 2.96 | 3.100 (3.091) | 0.804 | 3.21 | 393 | yes yes yes | pass |
| C | 9,747 | 2.96 | 3.084 (3.041) | 0.806 | 3.18 | 430 | yes yes yes | pass |

### EMPIAR-10028 (100 movies; 13,855 extracted; ref 4.156 A, route C)

| route | particles | res | mm | CC_mask | vs EMDB | wall | U C Q | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 13,770 | 3.89 | 4.103 (4.095) | 0.800 | 3.94 | 1,250 | yes yes yes | pass |
| B1 | 12,571 | 3.89 | 4.095 (4.105) | 0.800 | 3.94 | 652 | yes yes yes | pass |
| B2 | 11,704 | 3.89 | 4.107 (4.101) | 0.801 | 3.94 | 533 | yes yes yes | pass |
| B3 | 12,520 | 3.89 | 4.092 (4.116) | 0.800 | 3.94 | 638 | no (R's map: rule relaxed to 15 A) | fail U |
| R | 7,977 | 4.16 | 4.402 (4.403) | 0.779 | 4.16 | 1,120 | no (rule relaxed to 15 A) | fail U |
| C | 11,153 | 3.94 | 4.156 (4.141) | 0.797 | 3.97 | 1,202 | yes yes yes | pass |

### EMPIAR-10345 (100 movies, bin 2; 35,611 extracted; ref 7.256 A, route C; Q limit 7.982 A)

| route | particles | res | mm | CC_mask | vs EMDB | wall | U C Q | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 34,813 | 7.45 | 8.063 (7.854) | 0.487 | 9.01 | 520 | yes yes **no** (8.063 > 7.982) | **fail Q** |
| B1 | 14,753 | 4.56 | 4.629 (4.473) | 0.590 | 5.16 | 396 | yes yes yes | pass |
| B2 | 9,237 | 6.35 | 7.020 (6.231) | 0.490 | 7.75 | 198 | yes yes yes | pass |
| B3 | 13,179 | 9.93 | 9.518 (5.099) | 0.320 | 10.47 | 308 | no (R's map: rule relaxed to 20 A); Q no | fail U, Q |
| R | 18,330 | 19.37 | 13.328, global fit (10.254) | 0.259 | 24.21 | 387 | no (relaxed to 20 A); C no (> 12 A); Q no | fail U, C, Q |
| C | 5,850 | 7.04 | 7.256 (7.215) | 0.453 | 7.60 | 370 | yes yes yes | pass |

Route A missed the quality condition by 0.08 A against route C's map (the first run passed it by 0.08 A against C's 7.215 A,
limit 7.937 A). The Sieve kept 9,237 (first run 15,042) and gave 7.020 A; the decoy classes kept 42 % of A's particles and
gave 4.629 A. Route R's start map from the 20-A rule was poor (InitialModel and Refine3D flagged `mask_correlates`; map 19.4 A,
correlation with the deposited map at 8 A 0.52 in the rescore: a different fold), and B3, which starts from it, reached 9.5 A.

### EMPIAR-10444 (100 movies; 84,758 extracted)

| route | particles | res | mm (rule) | mm 20-> (post hoc) | CC_mask | vs EMDB | wall | verdict |
|---|---|---|---|---|---|---|---|---|
| A | 80,952 | 3.43 | 101.7 (global fit) | 7.689 | 0.461 | 3.78 | 1,802 | fail C |
| B1 | 33,572 | 3.28 | 7.662 (dock) | 7.775 | 0.476 | 5.43 | 672 | fail C |
| B2 | 79,816 | 3.21 | 101.1 (global fit) | 7.603 | 0.471 | 3.73 | 1,547 | fail C |
| B3 | 36,376 | 3.25 | 7.597 (dock) | 7.688 | 0.481 | 5.24 | 1,023 | fail C |
| R | 53,092 | 3.40 | 102.9 (global fit) | 7.708 | 0.467 | 149.4 | 1,421 | fail C |
| C | 80,933 | 3.36 | 102.8 (global fit) | 7.662 | 0.451 | 3.69 | 1,904 | fail C |

As in the first run, every map's map-model FSC dips to 0.45-0.49 at the 100 and 75 A shells (B1 0.74 / 0.58, B3 0.81 / 0.64)
and is 0.77-0.93 from 60 to 33 A; read from 20 A inward the six maps cross at 7.60-7.78 A, 2.2-2.4 x the reported
3.21-3.43 A. Refine3D flagged `anisotropy` on every route (cFAR 0.011-0.037); InitialModel / Refine3D of A, B2 and C flagged
`class_check`. Route B3's U holds here (R had no intervention on this set).

### Verdict under the pre-registered rule

| route | beta-gal | T20S | 10028 | 10345 | 10444 | passes (first run) |
|---|---|---|---|---|---|---|
| A | pass | pass | pass | fail Q | fail C | 3 / 5 (4 / 5) |
| B1 | pass | pass | pass | pass | fail C | 4 / 5 (4 / 5) |
| B2 | pass | pass | pass | pass | fail C | 4 / 5 (4 / 5) |
| B3 | pass | pass | fail U | fail U, Q | fail C | 2 / 5 (2 / 5) |
| R (comparator) | pass | pass | fail U | fail U, C, Q | fail C | 2 / 5 (2 / 5) |
| C (comparator) | pass | pass | pass | pass | fail C | 4 / 5 (4 / 5) |

No candidate passes on all five sets, so by the decision rule no workflow is proposed (as in the first run). Route A gave a
correct map (U and C) on 4 of 5 sets without intervention, as before; it passed 3 of 5 because its 10345 map is 0.08 A
outside the quality margin of route C's.

Movies to a sharpened map by route A (shared stages + A): beta-gal 14.5 min, T20S 16.0, 10028 35.9, 10345 22.6, 10444 45.0
min (first run 11.5 / 14.9 / 35.8 / 22.6 / 43.1; four jobs per node here against at most three). B2 adds 7.3 / 6.2 / 8.9 /
3.3 / 25.8 min.

## Post hoc: amendment 1 (loosened rule), RELION rows of the first run

Right fold = correlation >= 0.7 with the deposited map at 8 A in the model mask; map-model FSC 0.5 from 20 A inward <= 2.5 x
reported, no 12-A limit; lowered class limits count as flags; Q within 1.05 x the best correct comparator at its Nyquist.

| set | A | B1 | B2 | B3 | R | C |
|---|---|---|---|---|---|---|
| beta-gal | pass | pass | pass | pass | pass | pass |
| T20S | pass | pass | pass | pass | pass | pass |
| 10028 | pass | pass | pass | pass | pass | pass |
| 10345 | pass | pass | pass | pass | fail C, Q (13.33 A, cc8 0.52) | pass |
| 10444 | pass (7.689 A, 2.24 x) | pass (7.662, 2.34 x) | pass (7.603, 2.37 x) | pass (7.597, 2.34 x) | pass (7.708, 2.27 x) | pass (7.662, 2.28 x) |

Under this rule every route except R passes all five sets (first run: every route). RELION's rows (first run, not rerun):
right fold on beta-gal (3.509 A) and 10028 (4.994 A), a different fold on the other three. The deposited 10444 map scored the
same way reads 2.666 A. B1 on 10444 reads 7.662 A by the rescore and 7.775 A by the curves reading (first run 6.84 / 7.54 A).

## Files

On the cluster: `<work>/bundles/` (run_chain.sh, run_suite.sh, post.sh, submit.sh), results
`<work>/{chain,rep,rescore}`. Here: `data/r6_summary.json` (every route's numbers), `data/verdicts.json`
and `data/report.md` (the driver's report), `data/curves_10444.json`, `data/rescore_verdicts.{md,json}`,
`data/rescore_table.md`.
