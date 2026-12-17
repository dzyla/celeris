# EMPIAR panel re-run on current main (2026-11-21): first-try correctness and the remaining InitialModel failures

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Post-fix rerun (2026-11-27): Phase 1 was run again at bf535b1b, after the 2026-11-25 refinement mask fix (1767a42a),
with a fix-only Refine3D arm; the tables below are the 2026-11-21 runs as recorded, the current values are in "Post-fix
rerun (bf535b1b, 2026-11-27)" at the end (postfix-rerun.md). The Celeris times were not re-measured on current code.

Question: the 2026-11-13 run of the eight-entry panel gave a correct map from movies
on default settings on 3 of 8 entries; many InitialModel / Extract / Class2D changes have merged since. Where does the
default arm stand on main now, and which InitialModel failures remain?

This is step 2 of the development plan (single-particle route: the wrong-map warning and first-try
correctness). Status: Phase 1 complete (all 8 entries). Phase 2 (diagnosis and fix contrasts) in progress below. Machine-readable:
records/data/panel-rerun.json.

## Method

- Code: main at 8328b63c, a fresh clone on the cluster. Default arm only (Import -> MotionCtf -> Pick -> Extract ->
  Class2D -> Select by the Live rule -> InitialModel -> Refine3D -> Sharpen; helical entry: Refine3D from a cylinder
  with the stated rise / twist, the other twist sign when that map does not dock). `scripts/panel_run.py run ...
  --arms default`, one LSF job per entry on one RTX 4500 Ada (24 GB), the same 100 movies, panel.json and stated
  user inputs as on 2026-11-13. No purge (particle stacks kept for the diagnosis below). New output folders; the
  2026-11-13 projects untouched.
- Scoring as on 2026-11-13 (`e2e_bench.score`): the deposited model docked into the half-map average (both hands),
  modelfit's global search when docking fails ("fitmodel"); map-model FSC 0.5 in the model mask; CC_mask.
- Correct = map-model FSC 0.5 within 2 x the reported resolution AND finer than 12 A (abinitio_panel.RIGHT_A). The
  12 A bound reproduces every 2026-11-13 call (10671 at 16.0 / 8.3 A and 10345 at 23.5 / 13.4 A pass the 2 x rule
  alone but were judged poor / wrong there).
- Time = wall time of the shared stages (Import, MotionCtf, Pick) plus the default arm, scoring excluded. The
  2026-11-13 runs also ran the tm and deposited arms in the same job, so only these two parts are comparable.
- S2: the warnings of the arm's InitialModel, Refine3D and Sharpen jobs (stage records = the job summaries). A
  warning counts as naming a wrong map only when it says so: the class check ("the map may be wrong: ...") or the
  duplicates warning ("... the reported resolution can look fine on a wrong map"); the two are reported apart.
  Anisotropy / preferred-orientation warnings are listed but do not count.

## Phase 1: the default arm on main

| EMPIAR | 2026-11-13 (resolution / map-model FSC 0.5, A) | 2026-11-21 (resolution / map-model, A) | CC_mask | classes kept (rule) | time 11-13 / 11-21 (min) |
|---|---|---|---|---|---|
| 10025 T20S (D7) | 2.69 / 2.79 correct | 2.69 / 2.78 correct (docked; vs EMDB 2.98) | 0.83 | 36 of 50 at 10 A | 22.0 / 29.2 |
| 10216 apoferritin (O) | 3.04 / 25.5 wrong | 2.12 / 2.11 correct (docked, mean FSC 8-3.5 A 0.90; vs EMDB 2.36) | 0.84 | 8 at 10 A | 24.1 / 26.2 |
| 10028 80S ribosome (C1) | 6.63 / 26.1 wrong | 4.16 / 4.43 correct (docked; vs EMDB 4.19) | 0.78 | 13 at 15 A (relaxed) | 21.7 / 29.6 |
| 10097 HA trimer, tilted (C3) | 6.71 / 6.86 correct | 7.45 / 7.77 correct (docked; vs EMDB 7.29) | 0.63 | 15 at 10 A | 30.5 / 37.0 |
| 10671 CGRP receptor (C1) | 8.3 / 16.0 poor | 11.95 / 14.0 poor (fitmodel, fit cc 0.41 vs 0.35; vs EMDB 17.6) | 0.20 | 6 at 10 A | 19.3 / 25.3 |
| 10345 integrin + 2 Fabs (C1) | 13.4 / 23.5 wrong | 9.22 / 31.4 wrong (fitmodel, fit cc 0.29 vs 0.29; vs EMDB 77.5) | 0.11 | 3 at 10 A | 26.0 / 28.0 |
| 10444 CALHM1 (C8) | 5.4 / 76.5 wrong | 3.54 / 21.2 wrong (fitmodel; fit cc 0.43 vs 0.30 other hand; vs EMDB 39.8) | 0.30 | 15 at 10 A | 23.1 / 30.9 |
| 10031 MAVS filament (helical) | 6.87 / 7.78 correct only with the other twist sign (an intervention); stated twist 8.89 / 12.9 | 4.26 / 7.16 correct with the STATED twist, no twist intervention (docked, mean FSC 0.31; vs EMDB 4.38) | 0.80 | 39 at 15 A (relaxed) | 35.3 / 24.4 |

S1 count: 5 of 8 correct (10025, 10216, 10028, 10097, 10031) against 3 of 8 on 2026-11-13, and 10031 no longer needs
the other twist sign. Still not correct: 10444 (wrong map at a reported 3.54 A), 10345 (wrong, 3 classes passed the
rule at 10 A), 10671 (poor: map-model 14.0 A, 2 x rule passed, 12 A bound not).

Times are 3-9 min longer per entry than on 2026-11-13 for the same stages. Per stage (job seconds from both runs'
stage records, queue waits 0-7 s; 11-13 -> 11-21):

| EMPIAR | MotionCtf | Pick | Extract | Class2D | Select | InitialModel | Refine3D | Sharpen |
|---|---|---|---|---|---|---|---|---|
| 10025 | 397 -> 453 | 99 -> 94 | 108 -> 304 | 333 -> 350 | 1 -> 1 | 96 -> 227 | 233 -> 260 | 32 -> 36 |
| 10216 | 493 -> 420 | 48 -> 52 | 168 -> 397 | 195 -> 176 | 0 -> 1 | 76 -> 130 | 351 -> 286 | 92 -> 87 |
| 10028 | 377 -> 318 | 150 -> 89 | 155 -> 297 | 183 -> 162 | 0 -> 1 | 121 -> 635 | 175 -> 174 | 94 -> 68 |
| 10097 | 1230 -> 1380 | 104 -> 77 | 122 -> 276 | 150 -> 145 | 0 -> 0 | 65 -> 160 | 122 -> 131 | 14 -> 18 |
| 10671 | 497 -> 477 | 55 -> 78 | 239 -> 512 | 118 -> 114 | 0 -> 0 | 57 -> 142 | 132 -> 127 | 37 -> 36 |
| 10345 | 1082 -> 1120 | 49 -> 70 | 69 -> 171 | 161 -> 111 | 0 -> 1 | 59 -> 76 | 85 -> 79 | 30 -> 19 |
| 10444 | 434 -> 465 | 74 -> 78 | 243 -> 579 | 179 -> 108 | 0 -> 1 | 61 -> 113 | 318 -> 436 | 55 -> 46 |
| 10031 (helical) | 202 -> 201 | 67 -> 71 | 44 -> 63 | 86 -> 111 | 0 -> 0 | - | 148 -> 615 | 23 -> 28 |
| sum | 4712 -> 4834 | 646 -> 608 | 1148 -> 2599 | 1406 -> 1278 | 3 -> 5 | 535 -> 1483 | 1564 -> 2107 | 377 -> 338 |

Three stages grew, ~2,900 s over the eight entries (~6 min each):
- Extract +1,451 s (2.3 x on every entry). The particle counts are the same (10444: 86,845 both runs); the stacks are now
  int8 + zstd (`particle_format` int8-zstd, the default for new projects since 421270eb on 2026-11-19; the 11-13 jobs
  wrote MRC stacks: no particle_format key). The extraction step per movie: 2.0 -> 4.8 s on 10444 (the job's
  stage_s_per_movie; 3 jobs on one node in both runs). The codec is the visible difference; not isolated by a run with
  MRC stacks.
- InitialModel +948 s: the particle start with three random starts (start auto = particles since 46ad23ea, 2026-11-14)
  instead of the class route on 11-13; 10028 alone +514 s (three C1 starts of 80 SGD rounds and the agreement choice).
  This is the change that made 10216 and 10028 correct.
- Refine3D on 10031 +467 s: three random starts of the helical cylinder now ("3 random starts were tried, the
  best-fitting one kept" in its warning); it is also why the stated twist now docks without the other-sign intervention.
Everything else is level within noise (MotionCtf +2.6 %, Class2D -9 %). Interventions recorded as before: the particle
diameter (all), the 10031 filament width and its micrograph limits (51 of 100 left out by the defocus / astigmatism
defaults), the select rule relaxed to 15 A (10028, 10031).

InitialModel on main started from the particles (start auto, three random starts; held-out fit chose on 10216 / 10444,
agreement on 10028); duplicates removed at the draw: 34 (10216), 1 (10028), 92 (10444).

### S2 (wrong maps and their warnings): fails on all three

| EMPIAR | class check (kept cc_nonradial, threshold 0.6) | duplicates warning | other warnings on the final map |
|---|---|---|---|
| 10444 | 0.65 (InitialModel) / 0.69 (Refine3D): passes | none | anisotropy (sphericity 0.78, cFAR 0.01, 12.5 A worst vs 3.0 A best, "preferred orientation") |
| 10345 | passes (no warning) | none | narrow views (8 % of directions occupied, busiest 10 % hold 99 %), SCF 0.04, anisotropy 13 x noise |
| 10671 | passes (no warning) | none | tight-mask / mask-correction warnings only |

The correct maps read 0.70 / 0.72 (10216) and 0.90 / 0.90 (10028) on the class check, so it does not separate 10444
from 10216. Every half-set record reads "verified" (shown as "Half sets kept apart"). The only wrong-map wording on any
2026-11-21 map is the helical caveat on 10031 (correct): "started from a featureless cylinder: a wrong map can report
the same resolution". On 2026-11-13 the three "flags" on wrong maps (10216, 10028, 10444) were the duplicates warning
only; the duplicates now removed at the draw no longer reach its threshold.

### S2 candidate: a wrong-map clause on extreme directional-FSC anisotropy (analysis started, nothing changed)

Features of every scored Refine3D map of the panel work (the 2026-11-13 / 11-21 panel projects and the 2026-11-14..16
ab initio arms: 368 maps, 198 wrong / 170 right by the rule above) against right / wrong. Separation (AUC; the
threshold with no right map flagged, and how many wrong maps it catches):

| feature (job summary) | AUC | zero-false-alarm threshold | wrong maps caught |
|---|---|---|---|
| directional FSC anisotropy (worst / best cone resolution; measured on 73 wrong / 118 right) | 0.96 | > 2.35 | 62 / 73 |
| band spread of the cones' FSC (band_sd) | 0.85 | > 0.25 | 69 / 198 |
| worst-cone resolution / global resolution | 0.79 | > 3.66 | 22 / 198 |
| class check cc_nonradial (low = bad) | 0.69 | < 0.556 | 22 / 188 |

Per entry, anisotropy: right maps 1.03-1.13 (10025, 10216), 1.18-1.86 (10028), 1.29-2.05 (10097 tilted), 2.35 (the one
right 10444 map, the deposited particles at their poses); wrong maps 1.8-8.0 (10025 / 10216 / 10028 / 10671), 1.1-5.9
(10444, median 3.8). Today's wrong 10444 map: 4.21. The right 10444 / 10097 maps sit at 2.0-2.35 (preferred views), so
a clause would have to sit above ~2.4 and would still miss the 10444 wrong maps with anisotropy 1.1-2.4.

## Phase 2: W2(a) diagnosis and the two engine values on the panel (main 8328b63c)

Each arm = InitialModel (the user's symmetry) -> Refine3D (the dashboard's suggestion) -> score, in copies of the
re-run projects (the panel's harness, not in the repository; engine values through `CELERIS_SGD`). Cells: Refine3D resolution /
map-model FSC 0.5 (A); "X" = not correct by the rule; "fold" = map-model finer than 12 A but coarser than 2 x the
reported resolution (the right fold, poses still partly wrong). Seed 0 of the default = the Phase 1 run.

| EMPIAR | default | eta_end 0.1 | batch_end 3000 | user-like classes | every extracted particle | Live rule at 15 A | start from classes |
|---|---|---|---|---|---|---|---|
| 10025 | 2.69 / 2.8; 2.69 / 2.8; 2.69 / 2.8 | 2.74 / 2.8; 2.69 / 2.8; 2.69 / 2.8 | 2.69 / 2.8; 2.71 / 2.8; 2.69 / 2.8 | - | - | - | - |
| 10216 | 2.12 / 2.1; 2.11 / 2.1; 2.13 / 2.1 | 2.13 / 2.1; 2.12 / 2.1; 2.12 / 2.1 | 2.12 / 2.1; 2.13 / 2.1; 2.13 / 2.1 | - | - | - | - |
| 10028 | 4.16 / 4.4; 4.25 / 4.4; 4.19 / 4.4 | 4.19 / 4.4; 4.19 / 4.5; 4.19 / 4.5 | 4.19 / 4.4; 4.19 / 4.4; 4.19 / 4.4 | - | - | - | - |
| 10097 | 7.45 / 7.8; 5.50 / 8.0; 6.33 / 8.5 | 5.88 / 10.4; 5.50 / 8.0; 7.62 / 7.8 | 5.24 / 8.5; 7.98 / 8.0; 6.45 / 8.3 | - | - | - | - |
| 10671 | 11.95 / 14.0 X; 10.67 / 16.1 X; 10.67 / 13.6 X; 10.67 / 14.2 X; 11.07 / 14.5 X | 11.07 / 14.3 X; 9.96 / 16.8 X; 9.96 / 18.3 X | 11.49 / 17.1 X; 8.08 / 16.5 X; 10.67 / 16.4 X | 8.54 / 14.6 X; 8.79 / 14.9 X | 7.86 / 14.8 X; 7.47 / 14.0 X | - | 8.08 / 16.9 X |
| 10345 | 9.22 / 31.4 X; 9.68 / 33.6 X; 10.76 / 31.6 X; 9.68 / 32.1 X; 9.01 / 30.7 X | 9.93 / 31.6 X; 10.19 / 29.7 X; 10.47 / 31.2 X | 10.19 / 32.7 X; 9.93 / 31.8 X; 9.93 / 31.7 X | 6.57 / 7.1; 17.61 / 22.9 X | 11.39 / 11.4; 12.91 / 12.3 X | 13.36 / 19.7 X; 12.91 / 23.9 X; 11.74 / 16.9 X | 12.50 / 31.2 X |
| 10444 | 3.54 / 21.2 X; 3.58 / 22.1 X; 3.58 / 22.0 X; 3.46 / 22.3 X; 3.43 / 22.0 X | 3.29 / 7.9 fold; 3.50 / 22.3 X; 3.75 / 21.9 X | 3.39 / 8.0 fold; 3.46 / 21.4 X; 3.71 / 21.9 X | 3.62 / 27.3 X; 4.43 / 27.3 X | 3.79 / 43.6 X | - | 3.71 / 94.7 X |

10671's and 10444's default column holds seeds 1 and 2 twice (two jobs: the diagnosis and the contrast, same settings; they agree within 0.1-2.5 A). One 10097 batch_end seed-0 InitialModel failed at once with "CUDA device busy or unavailable" (the previous arm's scoring process still held the exclusive-process GPU) and was run again in a job of its own (5.24 / 8.5 A).

Reading:
- 10444 (C8 channel in a micelle): wrong in 5 of 5 default runs (21.2-22.3 A against the model at a reported
  3.4-3.6 A); a user-like class choice (27.3 A, 2 seeds), every extracted particle (43.6 A) and the class start
  (94.7 A) are wrong too. So it is not the class choice, the duplicates or the start route: the SGD stage itself (as
  the 2026-11-14..16 runs found). eta_end 0.1 and batch_end 3000 each reach the right fold in 1 of 3 seeds (7.9 / 8.0
  A against the model, both at seed 0), the other two wrong; neither is correct by the rule (map-model 2.4 x the
  reported resolution).
- 10345 (integrin with two Fabs): the Live rule at 10 A keeps 3 classes (6.4 % of the particles) of one family of
  views (8.5 % of directions occupied). Wrong from them in 5 of 5 default runs and with either engine value (29.7-33.6
  A); right from the user-like choice (6 centred classes, 5,744 particles: 6.57 / 7.1 A, correct, 1 of 2 seeds; seed 1
  22.9 A) and from every extracted particle (11.4 / 12.3 A, the right fold in 2 of 2, one correct by the rule). The
  rule relaxed to 15 A (10 classes) does not fix it (19.7 / 23.9 / 16.9 A, 3 seeds). The cause is the selection of
  one view family; a rule on resolution and share alone cannot see it.
- 10671 (small membrane receptor, C1): 13.6-18.3 A against the model in every arm (default 5 runs 13.6-16.1; user-like
  14.6 / 14.9; every particle 14.0 / 14.8; classes 16.9; eta_end 14.3-18.3; batch_end 16.4-17.1). The reported
  resolution follows the input (7.5-12 A) but the map-model figure does not: no arm reaches the 10.3-10.5 A that
  Refine3D gives from a cryoSPARC ab initio map of the same particles (spec 19.3). Both engine values are worse here.
- The right entries stay right with both values (10025, 10216, 10028, 10097: every seed correct, map-model within
  0.1 A of the default except 10097 eta_end seed 0, 10.4 vs 7.8-8.5 A).
- Cost: batch_end 3000 doubles the InitialModel time (10028 609 -> 1,316 s, 10216 124 -> 251 s, 10025 252 -> 475 s
  mean per run); eta_end 0.1 costs nothing.

Decision: neither value becomes a default. Each moves 10444 from 0 / 5 to 1 / 3 at the right fold and to 0 / 3
correct, leaves 10345 and 10671 wrong (10671 worse with both), and loses on a stress case (eta_end: both CB1 cases;
batch_end: two HCN1 seeds); batch_end also doubles the ab initio time. Recorded, not kept (no code change).

## Phase 2: wrong-map warnings (S2) on the branch

Two clauses (text only; maps and poses unchanged; numbers after all Phase 2 runs: 452 scored maps with view coverage,
of them 239 with measured cones), each judged on every scored Refine3D map of the panel runs (the
11-13 / 11-21 panel projects, the 11-14..16 ab initio arms, the 11-21 W2 / fix arms; right / wrong by the rule above):

| commit | clause | wrong maps flagged | right maps flagged | today's default panel maps |
|---|---|---|---|---|
| 83140281 | measured cones' 0.143 resolutions differ by > 2.5 x (`ANISO_WRONG`) | 82 / 94 measured | 0 / 145 (highest 2.35: 10444's deposited particles; 2.26 / 2.05 tilted 10097; CB1-Gi guard 2.10) | 10444 (4.21) |
| 344db4eb | < 15 % of directions occupied and > 90 % of particles in the busiest 10 % (`VIEWS_WRONG_OCC` / `_TOP`) | 14 / 245 (9 of 233 before the last fix arms were scored; records/data/panel-rerun-s2-features.json) | 0 / 207 (lowest 0.32 occupied; CB1-Gi guard 0.28) | 10345 (8.5 % / 99.4 %) |
| both | | 96 / 245 | 0 / 207 | 10444, 10345 |

Still unflagged: 10671 (11.95 A reported, 14.0 A against the model: the map-model figure is 1.17 x its own
resolution, a poor map whose resolution is not misleading rather than a confident wrong one; anisotropy 1.84, 55 %
of directions occupied, class check 0.90). The maturity plan's exit for step 2 (every wrong panel map warns) is
therefore not met for 10671; no feature in the job summaries separates it (all right maps of 10028 / 10097 overlap
its values).
The anisotropy clause's margin on right maps is narrow: 2.35 (10444's deposited particles) and 2.26 (a 10097
batch_end run) against the 2.5 threshold, so a right map of a strongly preferred-view set may still be flagged; a
right map of the 16-entry panel (S6) crossing it would mean raising the threshold or dropping the clause.

Regression guard at the branch code with both S2 clauses (9361f831; scripts/regression_guard.py, the six cases on
one RTX A5000 of the cluster, results in a file of its own): bgal 0.5293 (baseline 0.5292), T20S 0.6242 (0.6242),
HCN1 0.6700 (0.6707), HCN1 LocalRefine 0.4128 (0.4126), CB1 0.5886 (0.5841, "better"), INX-6 0.4742 (0.4741): all
ok - expected, as the clauses change warning text only. The guard sets' own maps sit inside both clauses' margins
(anisotropy 1.05-1.17, CB1 1.32-2.10; occupied 0.28-1.0), so none of them warns.

## Phase 2: stress cases for the two engine values (workstation, main 8328b63c)

`scripts/abinitio_particles_eval.py` (80 rounds to 10 A, 3 starts, loaded to 8 A; values through `CELERIS_SGD`), FSC
0.5 (A) of the InitialModel map against the set's refined map, seeds 0-5; the conditions of the ab initio spec 18.3.

| condition | default | eta_end 0.1 | batch_end 3000 |
|---|---|---|---|
| CB1 + noise x 4 | 19.1 / 13.0 / 16.5 / 14.6 / 12.4 / 19.1 | 27.5 / 17.7 / 19.1 / 22.5 / 19.1 / 24.8 (worse on 6 of 6) | 15.5 / 14.6 / 13.8 / 15.5 / 11.8 / 19.1 (mean 15.1 vs 15.8) |
| CB1 + 50 % junk | 11.3 / 14.6 / 10.8 / 11.3 / 10.8 / 11.3 | 17.7 / 13.8 / 10.8 / 14.6 / 13.8 / 13.8 (worse on 4) | 13.8 / 11.3 / 11.3 / 10.3 / 10.8 / 10.8 (mean 11.4 vs 11.7) |
| HCN1 C4 + 50 % junk + noise x 2 | 25.6 / 15.8 / 25.6 / 15.8 / 15.8 / 16.6 (2 at the 25.6 A failure) | 20.8 / 23.8 / 16.6 / 16.6 / 16.6 / 16.6 (no 25.6) | 25.6 / 25.6 / 25.6 / 15.8 / 15.8 / 25.6 (4 failures) |
| ab initio time per seed (s) | 27-47 | 27-47 | 44-57 (1.3-2 x) |

Neither value is better on every condition: eta_end 0.1 loses on both CB1 cases (as on 2026-11-14), batch_end 3000
loses two HCN1 seeds. By the program's rule (an average gain must not hide a regression on a required case) neither
can become a default on this evidence, whatever the panel shows.

## Runs, cost, what is open

Cluster (LSF, one bundled job per entry or per experiment, RTX 4500 Ada / A5000): 8 Phase 1 jobs; W2 diagnosis 3 jobs
(10444; 10345 + 10671; 10345 at 15 A); the engine-value contrast 3 jobs + 1 repeat; the regression guard 1; one job
killed before it started (submitted with one entry by a quoting error). About 17 GPU-hours for the 80 Phase 2 arms (InitialModel + Refine3D + scoring, summed arm wall time). Stress cases
on a workstation GPU (~40 min). Projects kept (not purged) for the next step; nothing of 2026-11-13 changed.

What was wrong per entry and what is open:
- 10444: the SGD stage of InitialModel (not the class choice, duplicates or start route). No engine value tried here
  or on 2026-11-14..16 makes it correct; both tried here are recorded, not kept. Open: the C1 SGD's objective
  prefers the wrong map (spec 19.5); the candidates there (the user's symmetry from round 1, an envelope tighter than
  the particle sphere) were tried on a branch only from cryoSPARC's map; next is a contrast of starts scored by the
  wrong-map features above (anisotropy of a quick refinement per start) instead of held-out fit.
- 10345: the Live rule's selection (3 classes of one view family). A user-like centred choice or every extracted
  particle gives the right fold; the rule at 15 A does not. Open: a selection rule that sees view coverage (e.g. the
  class check's view spread, or relaxing when the kept classes hold < 10 % of the particles) - a Live default, to be
  measured on the panel and the Live replays, not changed on this one entry.
  Measured in a follow-up selection study (2026-11-21): the 3 classes are bead rows autoselect flags as lines; of four candidates
  only autoselect's choice on a one-family set gave the right map (2 of 3 seeds, and the Live replay), and it missed
  the 10671 guard by 0.17 A - no default change.
- 10671: poor in every arm (13.6-18.3 A against the model); 10.3-10.5 A is reachable from a cryoSPARC ab initio map of
  the same particles (spec 19.3). Open, and not flagged by either clause.
- S2: met for 10444 and 10345 on the branch (83140281, 344db4eb); not for 10671.

## Post-fix rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map and adds a second leakage
correction to the corrected masked FSC; every Phase 1 / Phase 2 map above predates it. Two arms at bf535b1b on the
cluster (RTX 4500 Ada for 10025, 10216, 10028, 10097 as on 11-21; RTX PRO 4500 Blackwell 32 GB for 10671, 10345, 10444,
10031), scored as above:
- Full route: the Phase 1 command (`panel_run.py run panel.json ID --arms default`, same panel.json, 100 movies, stated
  inputs, no purge, fresh projects). Every upstream stage reruns, and the harness's Select also leaves out classes at
  one detector position (07a8f28c, the Live rule, since 8328b63c), so old -> new holds every change merged between
  8328b63c and bf535b1b, not the fix alone. 10345's select rule relaxed to 20 A (27 classes).
- Fix-only: one Refine3D per non-helical entry in the 11-21 project, same input (the InitialModel job) and settings;
  scoring in separate jobs (the in-job scoring child found the Exclusive_Process GPU busy).

The Phase 1 table above stays as the historical run; the values here are the current ones.

| EMPIAR | 11-21 (8328b63c) | Full route (bf535b1b) | Fix-only Refine3D (bf535b1b) |
|---|---|---|---|
| 10025 T20S | 2.69 / 2.78 correct | 2.71 / 2.78 correct (CC_mask 0.83, 37 classes) | 2.69 / 2.78 correct |
| 10216 apoferritin | 2.12 / 2.11 correct | 2.15 / 2.15 correct (0.83) | 2.12 / 2.11 correct |
| 10028 80S | 4.16 / 4.43 correct | 4.16 / 4.44 correct (0.77) | 4.16 / 4.40 correct |
| 10097 HA, tilted | 7.45 / 7.77 correct | 3.42 / 4.55 correct (0.73; Select 68.6k vs 54.0k particles, InitialModel 5.88 vs 8.18 A) | 7.29 / 8.39 correct |
| 10671 CGRP receptor | 11.95 / 14.0 poor | 12.45 / 14.1 poor (fit cc 0.39 vs 0.35) | 11.95 / 14.06 poor |
| 10345 integrin + 2 Fabs | 9.22 / 31.4 wrong | 19.37 / 20.7 poor (2 x rule passed, 12 A bound not) | 9.68 / 31.0 wrong |
| 10444 CALHM1 | 3.54 / 21.2 wrong | 3.43 / 7.21 wrong by the 2 x rule (7.21 > 6.86; fit cc 0.60 vs 0.36 other hand; 8-5 A band 0.45; one run, near the line) | 3.43 / 21.2 wrong |
| 10031 MAVS (helical) | 4.26 / 7.16 correct | 4.38 / 7.04 correct | - |

S1: still 5 of 8 correct. The fix alone keeps all seven non-helical verdicts and moves the reported resolution by
-0.16..+0.46 A and the map-model FSC 0.5 by -0.36..+0.62 A.

S2 (warnings of InitialModel / Refine3D / Sharpen, full route): each of the three maps that are not correct carries a
warning that says "the map may be wrong": 10345 from the class check (InitialModel and Refine3D), 10444 from the
anisotropy clause of the directional FSC (Refine3D; sphericity 0.81, 4.2 x), 10671 from the same clause (InitialModel
and Refine3D). On 11-21 none of the three had one. By this record's S2 rule (class check or duplicates warning only):
1 of 3 (10345). Correct maps: 10031 (helical) carries "the helical symmetry may be wrong" (cFAR 0.33), a false alarm
on a correct map; 10097 a tilted-data note; 10028 anisotropy / view warnings without the "may be wrong" clause.
Fix-only: 10345's Refine3D says "narrow range of views: the map may be wrong", 10671's "anisotropic resolution: the
map may be wrong"; 10444's anisotropy warning carries the same clause ("the map may be wrong - its resolution differs 4.4 x between directions").

Not rerun: Phase 2 (engine values, the S2 clause counts 96 / 245 and 0 / 207, the feature AUCs), the stress cases and
the regression-guard row; they predate the fix. Times (Phase 1 per entry, stage times): not a speed protocol; the Celeris times were not re-measured on current code. Details: postfix-rerun.md (section G).
