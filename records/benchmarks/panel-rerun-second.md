# EMPIAR panel re-run on main at b593e6df: 6 of 8 correct, every incorrect map flagged

> FSC note (added after the runs): Celeris resolutions here from jobs with the job parameter `fsc_leakage` 1 / 2 are the leakage-corrected FSC (the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a`, recorded by jobs made after this note was added). Numbers below are as measured.

Question: where does the default arm of the 8-entry EMPIAR panel stand on main after the changes merged since the
previous re-run at 8328b63c (records/benchmarks/panel-rerun.md: 5 of 8 correct), and does every map that is not
correct carry a warning that names it (S2)? Same entries, movies, stated user inputs, interventions and scoring as in
that re-run. Machine-readable: records/data/panel-rerun-second.json (old = the previous re-run, new = this
one).

## Method

- Code: main at b593e6df on a fresh clone on the cluster, with one harness commit on top (94c5f1c8 as run on the cluster, 4409070c after the rebase onto main; scripts/ and tests/
  only: `celeris/` is identical to main; see "Defect found in the harness" below). Default arm only (Import ->
  MotionCtf -> Pick -> Extract -> Class2D -> Select by the Live rule -> InitialModel -> Refine3D -> Sharpen; helical
  entry: Refine3D from a cylinder with the stated rise / twist). `scripts/panel_run.py run panel.json ID --arms
  default`, one LSF job per entry on one RTX 4500 Ada (24 GB), job group limit 4, the same 100 movies per entry and the
  same panel.json as in the first run and the previous re-run. New output folders; the earlier projects untouched.
- Scoring unchanged (`e2e_bench.score`): the deposited model docked into the half-map average (both hands), modelfit's
  global search when docking fails ("fitmodel"); map-model FSC 0.5 in the model mask; CC_mask.
- Correct = map-model FSC 0.5 within 2 x the reported resolution AND finer than 12 A.
- Time = the harness's wall time of the shared stages plus the default arm, which includes the arm's own quick score
  (a few minutes on every entry except 10031 this time, below).
- User inputs and interventions follow the same rules as in the previous re-run: particle diameter, filament width and helical
  symmetry given; symmetry given; Select by the Live rule (<= 10 A, share >= 0.5 %, relaxed to 15 then 20 A when fewer
  than 3 classes pass, 1 for the helical entry); box Fourier-cropped to 512 px when the default box exceeds it; the
  micrograph limits widened only when the defaults leave out more than half of the micrographs.
- New since the previous re-run: the review gate (a finished map whose "may be wrong" check trips holds the jobs queued on it
  until the user accepts or rejects it). The harness records each hold and accepts it with "Use anyway", so that the
  chain still reaches a map to score; every hold is listed under S2.

## Phase 1: the default arm on main

| EMPIAR | first run (resolution / map-model FSC 0.5, A) | previous re-run (8328b63c) | this run (b593e6df) | docking | CC_mask | classes kept (rule) | time previous / this run (min) |
|---|---|---|---|---|---|---|---|
| 10025 T20S (D7) | 2.69 / 2.79 correct | 2.69 / 2.78 correct | 2.69 / 2.79 correct (vs EMDB 2.98) | docked | 0.82 | 37 of 50 at 10 A | 29.2 / 23.0 |
| 10216 apoferritin (O) | 3.04 / 25.5 wrong | 2.12 / 2.11 correct | 2.13 / 2.09 correct (vs EMDB 2.34) | docked | 0.83 | 12 at 10 A | 26.2 / 32.8 |
| 10028 80S ribosome (C1) | 6.63 / 26.1 wrong | 4.16 / 4.43 correct | 4.19 / 4.46 correct (vs EMDB 4.22) | docked | 0.77 | 17 at 15 A (relaxed) | 29.6 / 30.7 |
| 10097 HA trimer, tilted (C3) | 6.71 / 6.86 correct | 7.45 / 7.77 correct | 3.49 / 4.60 correct (vs EMDB 4.25) | docked | 0.73 | 26 at 10 A | 37.0 / 35.2 |
| 10671 CGRP receptor (C1) | 8.3 / 16.0 poor | 11.95 / 14.0 poor | 10.22 / 18.6 poor (fit cc 0.338 vs 0.328 other hand; vs EMDB 22.1) | fitmodel | 0.24 | 11 at 10 A | 25.3 / 24.9 |
| 10345 integrin + 2 Fabs (C1) | 13.4 / 23.5 wrong | 9.22 / 31.4 wrong | 7.04 / 7.90 correct (vs EMDB 9.22) | docked | 0.46 | 25 at 20 A (relaxed) | 28.0 / 20.4 |
| 10444 CALHM1 (C8) | 5.4 / 76.5 wrong | 3.54 / 21.2 wrong | 3.32 / 6.69 right fold, not correct by the rule (2.015 x; vs EMDB 3.28) | docked | 0.58 | 22 at 10 A | 30.9 / 33.6 |
| 10031 MAVS filament (helical) | 6.87 / 7.78 correct (other twist sign) | 4.26 / 7.16 correct | 4.26 / 7.12 correct with the stated twist (vs EMDB 4.58) | docked | 0.79 | 29 of 37 at 20 A (relaxed) | 24.4 / 63.7 |

S1 count: 6 of 8 correct (10025, 10216, 10028, 10097, 10345, 10031) against 5 of 8 in the previous re-run and 3 of 8 in
the first run. Not correct: 10444 (the right fold for the first time on this panel's default arm, 6.69 A against the
model at a reported 3.32 A: 2.015 x, just outside the 2 x rule) and 10671 (poor in every run so far).

What changed per entry:
- 10345 wrong -> correct. In the previous re-run the rule kept 3 classes of bead rows (one view family, 2,362 particles). The
  K2 gain's defect rows are now replaced in every frame (00037785; MotionCtf reports 46,082 defect pixels, 6 whole
  rows), and no row-of-dots classes form. Fewer than 3 classes passed at 10 and 15 A; at 20 A the rule kept 25
  classes (22,676 particles, recall 0.62 of the deposited particles against 0.01). InitialModel's three random starts
  agreed (0.89-0.90) and the map docks at 7.90 A for a reported 7.04 A.
- 10097 better (7.45 / 7.77 -> 3.49 / 4.60 A). The collection is tilted (42 deg); local-defocus planes are now used on a
  tilted collection (51ed773e, f586727c; 86 micrographs with planes), and the rule kept 26 classes (70,406 particles
  against 53,611).
- 10444 wrong -> right fold. The InitialModel symmetry fallback (sgd_sym_fallback, default on) compared the
  C1-continued route with the C8 route from round 1 on held-out particles and kept C8 (fit 13.86 against 13.60 in the
  held first run). The map docks at 6.69 A against the model, as the map made from the deposited particles' poses did
  in an earlier test (6.82 A at 3.43 A, 1.99 x). Refine3D reports strong anisotropy (10.5 A along the worst direction,
  2.7 A along the best, cFAR 0.01), so the reported 3.32 A overstates the map in the worst directions.
- 10671 still poor: map-model 14.0 -> 18.6 A, fit cc 0.34 against 0.33 for the other hand (the placement is not
  decided). More particles were kept (11 classes, 44,910 particles against 6 classes, 27,222), and the default box is
  320 px instead of 360 px (Extract's box from the measured defocus, 6d7fd1c9).
- 10216 and 10028 unchanged within 0.03 A. The default 10216 box is 576 px instead of 640 px; both runs were cropped
  to 512 px by the same intervention.
- 10031 unchanged (4.26 / 7.12 A). Extract used 91 of the 100 micrographs and 8,242 segments reached Refine3D (10,560
  in the previous re-run): the default micrograph limits now leave out 9 micrographs (defocus over 4 um, 3 of them also failed
  CTF fits); in the previous re-run they left out 51 (astigmatism and defocus limits), more than half, so the harness widened
  them then and not now. Its wall time is 63.7 min because the arm's quick score took ~41 min (6 min in the previous re-run;
  the LSF job's CPU time 64,400 s against 12,700 s, peak memory 27 GB both). The jobs themselves took 1,354 s (1,091 s).
  The scoring path (modelval / modelfit / molmap) changed between the two commits; the cause of the slower score was
  not isolated. It does not change any number in the table.

### Job seconds per stage (previous re-run -> this run)

| EMPIAR | MotionCtf | Pick | Extract | Class2D | Select | InitialModel | Refine3D | Sharpen |
|---|---|---|---|---|---|---|---|---|
| 10025 | 453 -> 379 | 94 -> 48 | 304 -> 59 | 350 -> 335 | 1 -> 0 | 227 -> 185 | 260 -> 329 | 36 -> 31 |
| 10216 | 420 -> 318 | 52 -> 42 | 397 -> 152 | 176 -> 197 | 1 -> 0 | 130 -> 109 | 286 -> 722 | 87 -> 403 |
| 10028 | 318 -> 265 | 89 -> 71 | 297 -> 59 | 162 -> 314 | 1 -> 0 | 635 -> 652 | 174 -> 279 | 68 -> 177 |
| 10097 | 1380 -> 1148 | 77 -> 80 | 276 -> 113 | 145 -> 197 | 0 -> 0 | 160 -> 214 | 131 -> 307 | 18 -> 28 |
| 10671 | 477 -> 527 | 78 -> 84 | 512 -> 187 | 114 -> 129 | 0 -> 0 | 142 -> 224 | 127 -> 280 | 36 -> 25 |
| 10345 | 1120 -> 627 | 70 -> 48 | 171 -> 45 | 111 -> 60 | 1 -> 0 | 76 -> 245 | 79 -> 153 | 19 -> 24 |
| 10444 | 465 -> 469 | 78 -> 100 | 579 -> 249 | 108 -> 128 | 1 -> 1 | 113 -> 329 | 436 -> 677 | 46 -> 25 |
| 10031 (helical) | 201 -> 206 | 71 -> 80 | 63 -> 58 | 111 -> 54 | 0 -> 0 | - | 615 -> 880 | 28 -> 76 |
| sum | 4,834 -> 3,938 | 608 -> 554 | 2,599 -> 922 | 1,278 -> 1,415 | 5 -> 2 | 1,483 -> 1,956 | 2,107 -> 3,627 | 339 -> 788 |

The total is the same (13,252 -> 13,202 s); four stages moved by more than 20 %:
- Refine3D +72 % (+1,520 s), longer on every entry. Refine3D now does its final reconstruction with soft insertion and
  runs the late rescue searches by default (52eb81be, stated there as 1.5-2 x the time). On 10216 (286 -> 722 s), 411 s
  are the final soft-insertion reconstruction after iteration 8.
- InitialModel +32 % (+473 s). 10444 +216 s: the symmetry fallback runs the second route and compares the two on held-
  out particles. 10345 +169 s: 22,676 particles instead of 2,362, enough for the three random starts (2,362 ran one
  start, below the 4,000 needed to hold 2,000 out). 10671 +82 s: 44,910 particles instead of 27,222. In each case the
  SGD time and the comparison of starts (60 s -> 110 s on 10671) follow the particle count.
- Sharpen +132 % (+449 s), mostly 10216 (87 -> 403 s) and 10028 (68 -> 177 s), in the CPU local-resolution step. The
  mask is now the refinement's own (0427fe6a), but its volume share is only 1.3 x / 0.9 x that of the previous re-run on
  these two entries. Both ran on a node that also ran 3-4 other panel entries and other users' jobs; 10025, on the other
  node, went 36 -> 31 s. Most likely node CPU load; not isolated by a repeat.
- Extract -65 % (2.3-5 x faster on every entry but 10031), with similar particle counts. A likely cause is that the
  int8 + zstd stacks are now written beside the GPU work (4c098663); not isolated.
Smaller: MotionCtf -19 % (10345 1,120 -> 627 s, 10216 / 10097 -15 to -24 %), Class2D +11 % (10028 162 -> 314 s, 10345
111 -> 60 s; these follow the particle counts and the node).

## S2: wrong maps and their warnings

Review flags (summary `review`, the gate's "may be wrong" codes) and the holds they caused, passed by the harness:

| EMPIAR | correct | InitialModel flag | Refine3D flag | jobs held and passed |
|---|---|---|---|---|
| 10444 | no (2.015 x) | anisotropy_unsized: the cones' FSC 13.4 x as spread as noise, more than preferred views alone give | anisotropy: 3.9 x between directions (10.5 vs 2.7 A, cFAR 0.01) | Refine3D, Sharpen |
| 10671 | no (poor) | mask_correlates: tight-mask FSC 10.62 A vs corrected 12.65 A | mask_correlates: 8.85 A vs 10.21 A | Refine3D, Sharpen |
| 10345 | yes | class_check: 37 % of the particles in classes no projection matches (cc < 0.4) | class_check (same) | Refine3D, Sharpen |
| 10097 | yes | none (the directional-FSC clause is a note on a tilted collection: "cannot tell the views the tilt did not fill from a wrong map") | none | - |
| 10031 | yes | - | none (the cylinder-start caveat: "a wrong map can report the same resolution", as before) | - |
| 10025, 10216, 10028 | yes | none | none | - |

Both maps that are not correct carry a flag that names a possible wrong map, and the user is stopped at it: 10444 by
anisotropy at both stages, 10671 by the mask-correlation check at both stages. 10671 had no such warning in
the previous re-run, so S2 is met on this panel for the first time. 10444's flag is the right call in kind: its map is the right
fold, but its reported 3.32 A is not borne out in the worst directions (10.5 A).

One false alarm: 10345's right map (7.04 / 7.90 A) is flagged by the class check at both stages and its chain held
twice. The flag text itself says that 40 % of the classes' angular structure lies outside the particle radius, so the
check "cannot decide"; the gate still holds on it. A user who follows the hold would look at a right map; no number
changes. Open: whether a "cannot decide" class check should hold a chain.

## Defect found in the harness, and its fix

The first runs of 10444 (InitialModel flagged anisotropy_unsized, 14.6 x) and 10345 (InitialModel flagged
class_check) ended at a Refine3D held for review: `scripts/e2e_bench.py` `Bench.step` treated every
`JobWaiting` from `JobResult.wait` as the end of the branch (the harness predates the review gate), so no Refine3D,
Sharpen or score was made.

Fix (94c5f1c8 as run, 4409070c after the rebase onto main): `Bench.pass_review_gate` records each hold (result key `review_holds`: stage, held
and flagged jobs, codes, texts; intervention kind "review") and accepts the flagged job with `JobResult.use_anyway`
(audited in the project), once per flagged job; other waits (a Select waiting for its classes) end the branch as
before, and the config value `review_gate: stop` keeps the old behaviour. `job_record` adds the review codes of a
flagged job. Regression test: tests/test_e2e_bench_review.py (CPU; fails before the fix, passes after; added to the
CPU list in .github/workflows/tests.yml). The six entries that had not started ran with the fix; 10444 and 10345 were
run again from the start with it. The two held first runs are kept beside the others (EMPIAR-10444_held,
EMPIAR-10345_held); their InitialModel results match the re-runs' in kind (same flags).

No defect in `celeris/` was found: every other difference above follows a merged change that was made on purpose, or
the node.

## Runs, cost, what is open

Cluster: 10 LSF jobs (8 entries + 2 re-runs after the harness fix), one RTX 4500 Ada each, job group limit 4. LSF run
time 19,148 s = 5.3 GPU-hours (each job holds one GPU from start to end, quick score included); the jobs' own GPU time
3.46 GPU-hours for the 8 scored entries. Nothing is left running. One CPU test file on the workstation.

Open:
- 10444: right fold, 2.015 x (one shell over the rule); strong anisotropy (cFAR 0.01). The deposited particles' poses
  give 1.99 x, so the remaining gap is in the data's view distribution, not only in the poses found.
- 10671: poor in every run (13.6-18.6 A against the model); the placement of the model is not decided between hands.
  Now flagged (mask_correlates).
- 10345: right map with a class-check flag that holds the chain although the check cannot decide.
- 10031: the arm's quick score took ~41 min against 6 min (CPU-bound; cause not isolated). The micrograph limits now
  leave out 9 of 100 micrographs (defocus over 4 um), with no effect on the resolution.
- Sharpen's local-resolution step: 2.6-4.6 x longer on two entries, probably node CPU load; a repeat on an idle node
  would settle it.


## Rerun at 1cfcef747 (0.4.4), the values the manuscript cites

cluster jobs 96727-96734, one RTX 4500 Ada per entry, the protocol above (bundles <development scripts>/R50_PANEL8,
harness scripts/panel_run.py of the commit; EMPIAR-10031 as R50_PANEL10031 on paper/orphan-runs, with the amended select
rule: 22 of 35 classes at 20 A). Data file `records/data/panel8-044.json`. Correct (the panel's rule) on 8 of 8; under the
manuscript's 8-A limit 7 of 8 (EMPIAR-10671 at 10.7 A is not). Review holds: 0.

| Entry | reported / map-model FSC 0.5 (A) | record above | CC_mask | correct | wall min | holds |
|---|---|---|---|---|---|---|
| 10025 | 2.69 / 2.787 | 2.69 / 2.788 | 0.8185 | yes | 24.4 | 0 |
| 10216 | 2.11 / 2.064 | 2.13 / 2.09 | 0.8319 | yes | 29.2 | 0 |
| 10028 | 4.07 / 4.301 | 4.19 / 4.456 | 0.7864 | yes | 26.5 | 0 |
| 10097 | 3.32 / 3.419 | 3.49 / 4.604 | 0.8527 | yes | 31.1 | 0 |
| 10671 | 6.64 / 10.725 | 10.22 / 18.606 | 0.335 | yes (coarser than 8 A) | 34.3 | 0 |
| 10345 | 5.16 / 6.162 | 7.04 / 7.896 | 0.563 | yes | 20.3 | 0 |
| 10444 | 3.18 / 3.187 | 3.32 / 6.689 | 0.6705 | yes | 63.3 | 0 |
| 10031 | 4.20 / 7.384 | 4.26 / 7.123 | 0.7727 | yes | 36.6 | 0 |

- EMPIAR-10444 and -10671 (masks 179 and 162 A, at or under InitialModel's 180-A small-particle limit) ran InitialModel in
  its high band: 2,779 s and 1,099 s against 329 s and 224 s above; both maps became correct by the panel's rule
  (map-model FSC 0.5 6.69 -> 3.19 A and 18.6 -> 10.7 A).
