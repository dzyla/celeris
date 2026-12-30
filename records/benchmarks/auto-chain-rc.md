# Movies to a map without a class choice on five public sets: the protocol run a second time, six routes

The protocol of `auto-chain.md` (section 1, with its amendments) repeated unchanged with the code named below: the same five
sets, the same stated values, the same shared stages and the six routes (A, B1, B2, B3, R, C), the same scorer and pass rule,
the same driver (`scripts/autochain_run.py run SET`), one run per route and set. The post hoc readings of `auto-chain.md`
section 2 (the 10444 curves read from 20 A inward; amendment 1, the loosened rule of `auto-chain-rescore-relion.md`) were
applied the same way, after the runs, and decide nothing here either. The RELION 5 arm of the rescore was not run again: its
rows are those of the first run.

## Run

- Code: commit d69c56e0b (2026-12-13); the driver, scorer and rescore at the same commit.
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

## Repeat at 1cfcef747 (the 0.4.4 code)

The same five sets, routes, driver, scorer and pass rule, run again with the package at commit 1cfcef747; one LSF job per set
on one RTX A5000 (24 GB) of one 4-GPU node, the three correctness-suite cases on the same node type. Data:
records/data/auto-chain-rc-044/ (r6_summary.json, verdicts.json, rescore_verdicts.json with the first run's RELION rows,
curves_10444.json). No job failed or waited; the Live rule of route R was relaxed to 15 A on 10028 and to 20 A on 10345.

Route A, time = shared stages + route A (min): beta-gal (EMPIAR-10204) 13.4; T20S (EMPIAR-10025) 19.2; EMPIAR-10028 32.5; EMPIAR-10345 26.7; EMPIAR-10444 248.7.
The five set jobs: 54,575 s = 15.2 GPU-hours (the jobs' own 14.6).
On EMPIAR-10444 the InitialModel jobs of routes A, C and R took 13,638, 13,145 and 3,950 s (they ran to 3.5 A at 1.42 A/px).
Refine3D's anisotropy check on EMPIAR-10444 (cFAR): A 0.17, B1 0.02, B2 0.15, R 0.09, B3 0.01, C 0.13.
Post hoc job (10444 curves, rescore with the deposited-map rows, verdicts; one TITAN RTX, 24 GB, on a node of the same queue): 3,229 s.

| set | route | particles | res | mm | CC_mask | vs EMDB | wall (s) | U C Q | verdict | amendment-1 rescore (cc8 / mm from 20 A: verdict) |
|---|---|---|---|---|---|---|---|---|---|---|
| beta-gal (EMPIAR-10204) | A | 6,050 | 2.93 | 2.971 (dock) | 0.7713 | 3.02 | 615 | yes yes yes | pass | 0.9792 / 2.971: pass |
|  | B1 | 5,080 | 2.93 | 2.98 (dock) | 0.7614 | 3.02 | 399 | yes yes yes | pass | 0.9799 / 2.98: pass |
|  | B2 | 5,138 | 2.93 | 2.97 (dock) | 0.7669 | 2.99 | 361 | yes yes yes | pass | 0.9802 / 2.97: pass |
|  | B3 | 5,042 | 2.93 | 2.982 (dock) | 0.7616 | 3.02 | 418 | yes yes yes | pass | 0.9796 / 2.982: pass |
|  | R | 2,175 | 3.29 | 3.273 (dock) | 0.6003 | 3.32 | 348 | yes yes yes | pass | 0.974 / 3.273: pass |
|  | C | 4,790 | 2.97 | 2.997 (dock) | 0.749 | 3.02 | 567 | yes yes yes | pass | 0.9794 / 2.997: pass |
| T20S (EMPIAR-10025) | A | 12,374 | 2.94 | 2.975 (dock) | 0.8069 | 3.16 | 712 | yes yes yes | pass | 0.9755 / 2.968: pass |
|  | B1 | 1,418 | 3.61 | 3.604 (dock) | 0.6908 | 3.83 | 270 | yes yes no | fail Q | 0.9617 / 3.593: pass |
|  | B2 | 8,911 | 2.91 | 2.96 (dock) | 0.814 | 3.13 | 225 | yes yes yes | pass | 0.9773 / 2.96: pass |
|  | B3 | 2,981 | 3.32 | 3.333 (dock) | 0.756 | 3.54 | 275 | yes yes no | fail Q | 0.9706 / 3.312: pass |
|  | R | 8,642 | 2.96 | 3.099 (dock) | 0.8038 | 3.21 | 551 | yes yes yes | pass | 0.9759 / 3.093: pass |
|  | C | 10,133 | 2.96 | 2.982 (dock) | 0.8068 | 3.18 | 599 | yes yes yes | pass | 0.9759 / 2.976: pass |
| EMPIAR-10028 | A | 13,747 | 3.94 | 4.094 (dock) | 0.8002 | 3.94 | 1,183 | yes yes yes | pass | 0.9475 / 4.096: pass |
|  | B1 | 12,407 | 3.92 | 4.113 (dock) | 0.7999 | 3.94 | 1,460 | yes yes yes | pass | 0.9482 / 4.122: pass |
|  | B2 | 11,675 | 3.94 | 4.1 (dock) | 0.8009 | 3.94 | 493 | yes yes yes | pass | 0.9495 / 4.102: pass |
|  | B3 | 12,406 | 3.92 | 4.118 (dock) | 0.7992 | 3.94 | 1,458 | no yes yes | fail U | 0.9483 / 4.118: pass |
|  | R | 8,656 | 4.07 | 4.363 (dock) | 0.7835 | 4.1 | 1,074 | no yes yes | fail U | 0.9447 / 4.363: pass |
|  | C | 11,661 | 3.97 | 4.134 (dock) | 0.7987 | 3.97 | 1,130 | yes yes yes | pass | 0.9481 / 4.134: pass |
| EMPIAR-10345 | A | 29,472 | 20.39 | 13.64 (fitmodel) | 0.287 | 48.42 | 923 | yes no no | fail C, Q | 0.4872 / 13.639: fail C, Q |
|  | B1 | 12,915 | 22.79 | 13.692 (fitmodel) | 0.2015 | 48.42 | 328 | yes no no | fail C, Q | 0.4809 / 13.694: fail C, Q |
|  | B2 | 28,812 | 20.39 | 13.623 (fitmodel) | 0.2878 | 48.42 | 219 | yes no no | fail C, Q | 0.491 / 13.623: fail C, Q |
|  | B3 | 12,955 | 22.79 | 14.12 (fitmodel) | 0.1597 | 43.04 | 364 | no no no | fail U, C, Q | 0.4706 / 19.674: fail C, Q |
|  | R | 27,798 | 20.39 | 16.489 (fitmodel) | 0.2174 | 38.74 | 826 | no no no | fail U, C, Q | 0.4678 / 19.648: fail C, Q |
|  | C | 12,612 | 5.1 | 6.054 (dock) | 0.5481 | 6.15 | 637 | yes yes yes | pass | 0.9612 / 6.049: pass |
| EMPIAR-10444 | A | 58,249 | 3.21 | 7.542 (dock) | 0.5995 | 3.43 | 14,142 | yes no no | fail C, Q | 0.8822 / 7.542: pass |
|  | B1 | 16,699 | 3.47 | 7.664 (dock) | 0.4388 | 5.98 | 604 | yes no no | fail C, Q | 0.7891 / 7.664: pass |
|  | B2 | 58,098 | 3.21 | 7.473 (dock) | 0.599 | 3.4 | 903 | yes no no | fail C, Q | 0.8884 / 6.768: pass |
|  | B3 | 23,354 | 3.25 | 6.413 (dock) | 0.6397 | 3.32 | 727 | yes yes yes | pass | 0.9384 / 6.413: pass |
|  | R | 42,215 | 3.15 | 6.397 (dock) | 0.6808 | 3.43 | 4,374 | yes no no | fail C, Q | 0.9345 / 6.397: pass |
|  | C | 59,193 | 3.15 | 6.429 (dock) | 0.6211 | 3.32 | 14,016 | yes no no | fail C, Q | 0.8823 / 6.429: pass |

Passed (rule written before the runs): A 3 / 5, B1 2 / 5, B2 3 / 5, B3 2 / 5, R 2 / 5, C 4 / 5.
Route A failed on EMPIAR-10345 (initial model from every classified particle 19.4 A, refined map reported 20.4 A, map-model
FSC 0.5 13.6 A after a global fit, correlation with the deposited map at 8 A 0.49) and on EMPIAR-10444 (7.54 A, 2.35 times
the reported 3.21 A). Correctness suite (one RTX A5000): EMPIAR-10025 2.69 / 2.786 A, CC_mask 0.8208, 1,941 s; EMPIAR-10028 4.07 / 4.372 A, CC_mask 0.7833, 1,986 s; EMPIAR-10097 3.29 / 3.377 A, CC_mask 0.8525, 2,964 s.

Under the loosened rule of amendment 1 (rescore, the first run's RELION rows): A 4 / 5, B1 4 / 5, B2 4 / 5, B3 4 / 5, R 4 / 5, C 5 / 5 (EMPIAR-10345: only route C has the right fold).

## EMPIAR-10444 routes R and B3 at 44a067e5b

At 44a067e5b the InitialModel shift range of route R's input on EMPIAR-10444 changes (classes centred off their
particles are left out of the percentile: 56.2 -> 17.9 A; records/benchmarks/initialmodel-runs.md), and route B3 starts
from route R's map, so both were run again: one LSF job (97080) with routes R, A and B3 at 44a067e5b on one RTX A5000
(24 GB), the same driver, scorer and pass rule; post hoc curves and amendment-1 rescore in job 97118. Routes A, B1, B2
and C of the manuscript stay those of the 1cfcef747 job above (their code is unchanged). Data: r6_summary.json (routes
R and B3 replaced, the earlier ones under routes_1cfcef747), curves_10444.json (jobs 9 and 15 in place of 18 and 21),
rescore_verdicts.json (R and B3), r6_10444_044.json (the job's three routes and the replaced values).

| route | particles | res | mm | CC_mask | vs EMDB | wall (s) | U C Q | verdict | amendment-1 rescore (cc8 / mm from 20 A: verdict) |
|---|---|---|---|---|---|---|---|---|---|
| R | 49,933 | 3.11 | 3.19 (dock) | 0.662 | 3.28 | 3,419 | yes yes yes | pass | 0.9235 / 3.19: pass |
| A | 59,401 | 3.18 | 6.462 (dock) | 0.6398 | 3.28 | 13,806 | yes no no | fail C, Q | 0.8773 / 6.462: pass |
| B3 | 27,775 | 3.25 | 6.559 (dock) | 0.6438 | 3.40 | 546 | yes no no | fail C, Q | 0.9267 / 6.559: pass |

Route R passes this set (it did not at 1cfcef747: 3.15 / 6.397 A); B3 fails the correctness rule at the boundary (6.559
against twice 3.25 = 6.50 A). With routes A, B1, B2 and C of the 1cfcef747 job, R passes 3 of 5 sets and B3 1 of 5.
Refine3D's anisotropy check (cFAR): R 0.07, A 0.15, B3 0.01; the six routes quoted (R and B3 from this job): 0.01-0.17.
Curves (fitted model at 8 A): route R's map-model FSC is 0.718 at the 75-A shell and crosses 0.5 at 3.199 A read from 20 A.

## Does the 44a067e5b shift rule change the other sets' routes? (gate55 check)

The only change between 1cfcef747 and 44a067e5b that reaches these chains is InitialModel's shift range (classes
centred off their particles left out of the percentile when they hold more than a tenth of the particles and the other
particles sit within a tenth of the mask). Applied with the 44a067e5b code (jobs_initial.auto_shift_a) to the stored
input of every InitialModel of the 1cfcef747 chain projects - its classes, its max_particles draw by its own seed, its
mask diameter - the rule gives the range each job recorded on all 12 InitialModels of beta-gal, T20S, EMPIAR-10028 and
EMPIAR-10345 (data: gate55_check.json; script ISR044/gate55_check.py, AMC 97177, CPU). Off-centre classes exist on four
of them (T20S 1-4 classes, 3.8-7.8 % of the particles; EMPIAR-10345 9 and 14 classes, 14.6 and 17.7 %; beta-gal 2 classes,
5.0 %), but there the other particles' 90th percentile (28.1-37.6 A) exceeds a tenth of the mask (24.4 A), so the rule
keeps them. On EMPIAR-10444 the check reproduces the one change known: route R's InitialModel 56.2 -> 17.9 A (8 classes,
13,014 of 52,233 particles left out); routes A and C keep 56.2 A. The routes of the four other sets therefore run the
same InitialModel inputs at 44a067e5b, and their 1cfcef747 results are kept.
