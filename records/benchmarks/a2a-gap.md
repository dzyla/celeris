# Refine3D behind RELION 5 with a solvent mask on a2a and rool: diagnosis, change, held-out test

> Status: the code under test was not merged; part 1 at f506f0c8
> (amended to 6a7bdf88), failed; part 2 (A alone) at 9b4eb57b, failed. "The commit that adds this file" below means
> f506f0c8 on that branch.

Code under test: from main 201d0ffe. E1 addendum (records/benchmarks/heldout-refine-relion-mask.md):
RELION 5 best configured was ahead of Celeris on two E1 sets by band-1 map-model FSC (common mask, docked once, median
of 3 seeds), a2a (EMPIAR-10309, A2A - mini-Gs - Nb35 in a micelle, 137 kDa, C1, 128k particles, box 150 at 1.07 A)
RELION mask 0.325 against Celeris main about 0.25, and rool (EMPIAR-12708, RNA cage, D4, 31,656 particles, box 400
at 1.29 A) RELION mask + Blush 0.232 against 0.225. These two sets are development data here; the other seven E1 sets
and the regression guard cases are held out (section 3).

Scorer for the development runs: a quick copy of E1's dock-once measurement (the E1 reference frame and common mask,
the model docked once into the mean of E1's matched-B protocol maps, each new map aligned to the reference by
csbench_score's rule). It reproduces the addendum's values: a2a Celeris main 0.2446 / 0.2401 / 0.2542 (record 0.245 /
0.240 / 0.256), RELION mask 0.3264 / 0.3248 / 0.3153 (0.327 / 0.325 / 0.315); rool every arm to 0.001. Poses against
the deposited ones: the per-particle angle after removing one frame rotation (both hands tried; for rool the smallest
over the D4 copies). Celeris runs: the E1 driver's inputs (prep particles, 30 A start map, symmetry, diameter),
split_seed = seed, cluster RTX 4500 Ada / RTX A5000 nodes and workstation RTX PRO 4000 cards (each arm's host noted
where it matters).

## 1. Diagnosis

### a2a

Main 201d0ffe, seeds 1 / 2 / 3: band 1 0.2685 / 0.268 / 0.2734 (newer than the addendum's "Celeris main" 1dd9c9fb,
0.245), band 2 (8.22-5.14 A) 0.367 / 0.353 / 0.354 against RELION mask 0.497 / 0.499 / 0.493. Poses: 41 / 41 / 42 %
of the particles > 30 deg from the deposited poses (median 17 deg); RELION 5 at defaults (no mask) 17 % (median 6.3
deg). Per shell (seed 1 against RELION mask seed 1): map-model FSC lower from 16 A to 5.7 A (0.68 vs 0.77 at 13 A,
0.29 vs 0.47 at 5.7 A), the raw half-map FSC in the common mask lower over the same shells (0.37 vs 0.68 at 7.3 A)
and higher at 4.7-4.2 A (0.36 / 0.18 vs 0.33 / 0.09): a map of a sharper core with a third of the particles in other
basins.

Candidates, each measured (seed 1 unless stated; band 1; > 30 deg share):

| Arm | Band 1 | > 30 deg | Reading |
|---|---|---|---|
| main (seeds 1 / 2 / 3) | 0.2685 / 0.268 / 0.2734 | 41 % | |
| membrane off (seeds 1 / 2 / 3, cluster) | 0.3119 / 0.3044 / 0.3175 | 28 % | the membrane settings cost 0.04 |
| membrane off (seed 1, workstation) | 0.3044 | 28 % | |
| membrane: wider alignment band only (align_factor 2) | 0.3074 | 29 % | harmless |
| membrane: graded alignment mask only (mask_floor 0.6) | 0.2855 | 40 % | the harmful part |
| graded mask from the first iteration (membrane off, local_reg_mask_floor 0.6) | 0.1836 | 50 % | |
| RELION's mask as the refinement mask, membrane auto | 0.3032 | 40 % | |
| RELION's mask, membrane off (seed 1 workstation / seed 2 cluster) | 0.3481 / 0.3537 | 28 % | above RELION mask 0.325 |
| mask from Celeris's own first refinement (fix A): its dynamic mask / RELION's recipe on its map | 0.2526 / 0.2893 | 35 / 32 % | not the mask recipe |
| dynamic mask growth off (CELERIS_MASK_GROW=0), membrane auto / off | 0.2197 / 0.3219 | 44 / 28 % | |
| dynamic mask threshold 10 / 20 / 34 % of the peak (membrane held back) | 0.2829 / 0.2244 / 0.0655 | 31 / 42 / 65 % | tighter dynamic masks lose |
| mask_tighten peak (membrane held back) | 0.2636 | 35 % | |
| static mask from the 30 A start (membrane auto) | 0.0087 | 79 % | failed |
| annealing: 20 iterations (membrane auto / off) | 0.1589 / 0.2369 | 45 / 25 % | |
| annealing: 12 candidates / last temperature 1 / candidate search no finer than 7 A | 0.2341 / 0.2342 / 0.253 | 44 / 44 / 39 % | |
| align_res_factor 0.8 (graded mask applied, band not widened) | 0.2809 | 38 % | |

Envelope sphere: box 160 A for a 144 A particle; the sphere is the box less 10 px from the first iteration
(envelope_diameter's cap), so it is not a limit here. Small-particle alignment limits: the alignment band follows the
FSC (1.15 x box / res + 3 shells), widened to 2.3 x by the membrane band from iteration 8; that band alone did not
cost (0.3074). Noise model and FSC weighting: unchanged by every arm above except through the masks.

Membrane / flexible auto fires at iteration 8 (48-57 % of the mask without signal at 5.3-5.9 A) while the map-start
annealing still shares every particle among its candidate basins (to iteration 13 of 14). The graded alignment mask
it turns on weights each region of the references by its signal fraction, measured on maps that mix the basins: the
micelle and the receptor are weighted down, the particles stay where they are (41 % > 30 deg against 28 %), and the
runs with it vary from 0.16 to 0.31 with small changes elsewhere (annealing length, candidates, temperature), where the
runs without it are 0.30-0.32.

RELION's mask (made from RELION's own default refinement, 15 A low-pass, 0.34 of its maximum, 3 px extended, 8 px
soft edge; 527 nm^3, 140 nm^3 of it >= 12 A from the docked model) as Celeris's refinement mask raises it to
0.348-0.354 with membrane off. The dynamic mask (613 nm^3 at the end, 195 nm^3 >= 12 A from the model) is made each
iteration from that iteration's map; every tighter dynamic mask lost. And a mask from Celeris's own first refinement
(fix A), its final dynamic mask or RELION's recipe applied to its map, reads only 0.253 / 0.289: RELION's mask carries
the shape of RELION's own default refinement, whose poses are better (17 % > 30 deg against Celeris's 28 % with fix
A). Basin assignment is a measured part of the remaining gap; no mask recipe Celeris could adopt closed it.

### rool

Main seed 1 0.2226 (late rescues at iterations 5 and 7, the default from a map since VERSION 11); late rescues off
0.236. Poses are right either way (median 0.33 deg from the deposited poses with late rescues, 0.22 deg without; > 5
deg 1.9 / 2.1 %). The late rescue at iteration 5 (decided at 5.7 A) moved 42 % of the particles, almost all to poses
within 5 deg of their own: on a large particle many polished poses on the rescue's 1.5 deg grid score above the
current pose by more than RESCUE_GAIN. Taking only poses in another basin (> 5 deg or > 4 A away) left 0.8 % / 0.2 %
moved at iterations 5 / 7 but still 0.2234: the rescue at iteration 7 set every particle's angular step back to 1.5
deg (0.5 -> 1.5), and the run ended at 0.5 deg instead of 0.25 deg.

## 2. Change under test (the commit that adds this file)

A. `abinitio._membrane_hold_back` (MEMBRANE_WAITS_FOR_POSES, `CELERIS_MEMBRANE_WAITS=0` off): when membrane auto
   detects a micelle / flexible region in a run that shares its particles among candidate basins (anneal_basins on,
   at least one annealed iteration done, still annealing or kept to the end), the detection applies the wider
   alignment band but not the graded alignment mask (local_reg mask_floor 0.6). Summary `membrane.held_back`, job page
   note. Runs without annealing are unchanged (map-start annealing was gated off on beta-gal, T20S, HCN1 and CB1 by an
   earlier measurement).
B. Late rescues (`LATE_RESCUE_DISTINCT`, `CELERIS_LATE_RESCUE_DISTINCT=0` off): a found pose is taken only when it lies
   in another basin, further than 5 deg from the current pose (any symmetry copy) or 4 A in shift
   (`rescue_distinct`); and a late rescue that moved fewer than 2 % of the particles leaves the angular step as it was
   (`late_rescue_keeps_step`). Every Refine3D from a map alone without annealing runs late rescues (5, 7) by default,
   so B reaches most held-out sets and the five Refine3D guard cases.

Development (seed 1 unless stated; quick scorer): a2a A 0.3141 (cluster) / 0.3079 / 0.3166 (seeds 2 / 3, workstation),
28 % > 30 deg; B does not run on a2a (annealing runs no late rescues). rool A + B 0.2364 (main 0.2226 / 0.2221 /
0.2218; late rescues off 0.236), 0.8 % / 0.2 % moved at iterations 5 / 7, step kept both times.

## 3. Held-out protocol (written and committed before any held-out run of this change)

Sets:
- Development (read only for pass rule 1): a2a (10309), rool (12708).
- Held out: the other seven E1 sets, fas (10470), trpv5 (10253), cnga1 (10722), sir (12180), p26s (10166), iswi
  (10482), rnap0 (11797), and the six regression-guard cases.

Arms, per E1 set and seeds 1, 2, 3 (Refine3D split_seed = seed, E1 amendment 11):
- "Celeris base": main 201d0ffe, the branch point.
- "Celeris fix": the commit that adds this file.
Both run through scripts/heldout_refine.py `celeris SET SEED --arm base|fix --split-seed`, at Refine3D defaults, from
E1's prep (particles, 30 A start map, symmetry, diameter), in a study folder of their own whose rows.jsonl starts as a
copy of the E1 addendum's rows. Runs go to the cluster's 24 GB+ cards (RTX 4500 Ada, RTX PRO 4500 Blackwell, RTX
A5000), one GPU each; the card is recorded per run. A run that fails is run again once; a cluster failure (GPU busy,
out of host memory) is run again and recorded.

Scoring: E1's scorer unchanged (heldout_relion_mask.py `score`: csbench_score --no-refine --dock-once, the common mask
and placement from E1's protocol maps, E1's reference frame), all maps of a set rescored together with the new arms.
Control: E1's protocol maps must reproduce their recorded band-1 values; differences > 0.002 are reported. Primary
score: band-1 map-model FSC in the common mask, docked once; also per map.

Readings:
1. a2a and rool, Celeris fix against RELION best configured as the addendum chose it (a2a RELION mask, rool RELION mask
   + Blush), by the addendum's rule 2: "RELION ahead" needs RELION's worst seed above Celeris's best under both
   placements and both median differences >= F = 2 x the larger seed spread. Pass: the verdict is not "RELION best
   configured ahead".
2. Each held-out E1 set, Celeris fix against Celeris base: "fix worse" when both median differences (docked once, per
   map) are below -F, with F = max(2 x the larger of the two arms' seed spreads, 0.002); 0.002 is about twice the
   scorer's own reproducibility (E1 addendum control: <= 0.0009 on 8 of 9 sets). Pass: no held-out set "fix worse".
   Gains are reported the same way ("fix better"), and are not needed to pass.
3. Regression guard: scripts/regression_guard.py, the six cases of the cluster guard's configuration on clones of its
   projects, base and fix one after the other on the RTX A5000 nodes, with its honesty checks. Pass: the fix run exits
   0 (no REGRESSION against the guard's baselines, honesty ok) and no case of the fix run is more than the guard's
   tolerance (0.004) below the same case of the base run.

The change passes when 1, 2 and 3 all pass; then its defaults go to main with these numbers. Otherwise no part of it
is merged as a default, the results are recorded here, and a part that passes alone is stated as such without being
merged on that evidence.

### Amendment 1 (before any "Celeris fix" run finished; two fix runs that had started were stopped and deleted)

The code under test moves from f506f0c8 to the commit that adds this amendment, after a review of
f506f0c8 (four findings, all taken): the late rescue's distance gate measures from the particle's stored pose, not
from its polished copy (the move the particle makes); the graded mask is held back whenever the half maps just measured
mix candidate basins (annealed support in that reconstruction, or annealed iterations to come: `anneal_shared`),
which also covers annealing without kept candidates at its last annealed reconstruction; the moved share of a late
rescue is taken over the rows it could move (coarse_sample's sample); the membrane log line and the job page's help
say what is held back. Sections 2 and 3 are otherwise unchanged; "Celeris base" runs are unaffected.

## 4. Results (part 1)

Runs: 54 (9 sets x 2 arms x 3 seeds), all on the cluster's 24 GB+ nodes (RTX 4500 Ada, RTX PRO 4500 Blackwell, RTX
A5000), "Celeris fix" at 6a7bdf88, "Celeris base" at 201d0ffe. iswi and rnap0 started on the workstation and were
moved back to the cluster before any of their runs was scored (the workstation runs were stopped and not used).
Scored with E1's scorer (heldout_relion_mask.py score), all maps of a set together. Control: E1's 162 protocol values
(81 maps, 9 per set, x 2 placements) reproduce the E1 addendum's rescoring to <= 0.002 on 8 of 9 sets; on fas the docked-once placement moved again (every
arm +0.007 to +0.010, per map -0.011 to +0.008), as in the addendum's control. Data:
records/data/a2a-gap.json (scripts/a2a_gap_eval.py record; no paths).

Band-1 map-model FSC, common mask, docked once (seeds 1 / 2 / 3, median; scripts/a2a_gap_eval.py read):

| Set | Celeris base | Celeris fix | RELION best configured | Reading |
|---|---|---|---|---|
| a2a (dev) | 0.231 / 0.263 / 0.263 (0.263) | 0.309 / 0.270 / 0.305 (0.305) | RELION mask 0.327 / 0.325 / 0.315 (0.325) | fix vs base within (+0.042 once, +0.063 per map, floor 0.078); vs RELION mask: within the spread (-0.020 / +0.004): every fix seed is below every RELION mask seed docked once (0.309 vs 0.315), the per-map placement disagrees |
| rool (dev) | 0.222 / 0.222 / 0.222 (0.222) | 0.236 / 0.236 / 0.235 (0.236) | RELION mask + Blush 0.231 / 0.232 / 0.232 (0.232) | fix better (+0.014 / +0.013, floor 0.002); vs RELION: Celeris fix ahead (+0.004 / +0.008, floor 0.0014) |
| fas | 0.683 / 0.683 / 0.683 (0.683) | 0.683 / 0.683 / 0.682 (0.683) | | within (-0.0003 / -0.0005, floor 0.002) |
| trpv5 | 0.294 / 0.299 / 0.300 (0.299) | 0.296 / 0.298 / 0.300 (0.298) | | within (-0.0006 / +0.0003, floor 0.011) |
| cnga1 | 0.519 / 0.519 / 0.518 (0.519) | 0.515 / 0.515 / 0.514 (0.515) | | **fix worse** (-0.0040 / -0.0044, floor 0.0034) |
| sir | 0.259 / 0.259 / 0.257 (0.259) | 0.261 / 0.257 / 0.259 (0.259) | | within (+0.0002 / -0.0007, floor 0.0066) |
| p26s | 0.560 / 0.559 / 0.559 (0.559) | 0.553 / 0.552 / 0.552 (0.552) | | **fix worse** (-0.0073 / -0.0075, floor 0.0026) |
| iswi | 0.433 / 0.434 / 0.434 (0.434) | 0.430 / 0.432 / 0.426 (0.430) | | within (-0.0039 / -0.0036, floor 0.0126) |
| rnap0 | 0.159 / 0.165 / 0.164 (0.164) | 0.159 / 0.167 / 0.165 (0.165) | | within (+0.0007 / -0.0016, floor 0.0146) |

Regression guard (scripts/regression_guard.py, the six cases on clones of the cluster guard's projects, one RTX A5000,
base then fix): both exit 0, honesty checks all ok; fix - base: beta-gal -0.0002, T20S +0.0002, HCN1 +0.0011, HCN1
LocalRefine -0.0003, CB1 -0.0029, INX-6 -0.0001 (tolerance 0.004).

Verdict: reading 1 passes (a2a not behind RELION mask by the rule - within the spread, docked once still below it on
every seed - and rool ahead of RELION mask + Blush), reading 3 passes,
reading 2 fails (cnga1, p26s "fix worse"). By section 3 no part of the change goes to main as a default.

Where the rules fired (the fix runs' logs): A (graded mask held back) only on a2a; trpv5 anneals but has no membrane
detection, the other sets do not anneal. B on cnga1, fas, p26s, rool (late rescues kept the step) and sir (other
basins only: 13 % and 4.5 % moved, nearly all > 5 deg, so the step was reset as before). On cnga1 the kept step let
the run settle one iteration earlier (0.93 -> 0.5 -> 0.5 deg against the base's 1.5 -> 0.75 -> 0.5 -> 0.5): both
losses come from B (the only rule that fired on cnga1 and p26s; the earlier settling was looked at on cnga1
only). B is opt-in on the branch from ff5e9804 (`CELERIS_LATE_RESCUE_DISTINCT=1`).

Also measured (diagnosis): a rerun of RELION 5's mask arm on a2a (seed 1, one GPU, to get its poses) has 17.8 % of
the particles > 30 deg from the deposited poses (median 5.2 deg), RELION at defaults 16.9 % (6.3 deg), Celeris with A
28 %: RELION's mask does not improve its basin assignment; basin assignment is a measured part of what remains of the
a2a gap (not shown to be all of it).

Gate (sharded CI runner on a workstation, 6a7bdf88): six of seven shards rc 0; cpu-orchestration-2 failed three tests. The
two test_thread_exit tests pass alone on base and branch (the gate's nohup start ignored SIGINT);
test_datasafety_scheduler's "job stopped before the retry" [False] fails alone on base 201d0ffe and on the branch
alike ('database is locked'), before this change.

## 5. Part 2: A alone (pre-registered after part 1 failed on B and before any run of this part was scored)

Part 1 failed reading 2 on cnga1 and p26s (section 4), through B. B is now opt-in (`CELERIS_LATE_RESCUE_DISTINCT=1`); the code
under test here is A alone: the commit that adds this section ("Celeris A"), against main
201d0ffe ("Celeris base"). a2a was A's development set. A changes a run only when map-start annealing stays on and
membrane auto detects; held-out evidence must come from sets where that happens.

Held-out sets, chosen by one unscored probe run each with the A code (seed 1; only the log read, the probe maps are
not scored and not reused): A fired (annealing on, membrane detected, graded mask held back) on
- 10728: EMPIAR-10728 NaCT-citrate (127 kDa transporter, 40 deg tilted collection; E2 panel). Particles: the E2 Live
  run's selection (resolution arm, job 026: 102,994 particles, box 288 at 1.048 A), from a clone of that project;
  start EMD-22457 on the particle grid at 30 A (E1's rule); model 7JSK; detected 61 % at 5.2 A, iteration 5.
- c08: EMPIAR-10279 TMEM16F in digitonin (C2; E11 set c08: E11's prep, 100,000 particles); detected 48 % at 5.6 A.
- c09: EMPIAR-10285 P-Rex1 - G beta gamma (C1, flexible, soluble; E11 set c09: E11's prep); detected 62 % at 4.3 A.
Probed and not used (A does not fire): 12929 (E2 WbaP; annealing gated off, decided 0.25), 12620 (E2 MPC; annealing
on but the run never finer than 17 A: no membrane decision), 10507 (E2 Frizzled5; annealing gated off, 0.22).

No-change checks: (1) part 1's 27 "Celeris fix" runs carried A: the hold-back fired only in a2a's (logs:
"not applied" in a2a only; trpv5 anneals without a membrane detection); A alone cannot change the other eight E1 sets'
runs except through code paths A does not touch. (2) The regression guard (six cases, RTX A5000) with the A code:
annealing is gated off in every guard case, so the A run must exit 0 and read every case within the guard's tolerance
(0.004) of part 1's base run.

Runs: Refine3D at defaults from the prep (particles, 30 A start, symmetry; diameter from the prep), split_seed 1, 2,
3, both arms, the cluster's 24 GB+ cards (a scratch harness, not in the repository: ImportParticles, ImportMap, Refine3D).

Scoring per set: csbench_score.py --no-refine --dock-once over the six maps (mask_from = the six maps; reference =
base seed 1), band 1 = [1.25 d, d] with d the EMDB resolution (10728 3.80-3.04 A, c08 4.88-3.90 A, c09 4.00-3.20 A),
band 2 = [2 d, 1.25 d]. Primary: band-1 map-model FSC in the common mask, docked once; also per map.

Reading: per set, A against base with F = max(2 x the larger seed spread, 0.002): "A worse" when both median
differences (docked once, per map) are below -F, "A better" when both are above F, else within. Pass: no held-out set
"A worse", and the guard as above. Then A's default goes to main with these numbers and a2a's (part 1: 0.263 -> 0.305,
RELION mask 0.325 within the spread). Otherwise A stays off main.

### Part 2 results

Runs: 18 (3 sets x 2 arms x 3 seeds) on the cluster's 24 GB+ nodes; the hold-back fired in all nine A runs and in
none of the base runs; annealing stayed on in all 18. Scored per set with csbench_score --no-refine --dock-once over
its six maps (data: the .json's `part2_A_alone`). Band-1 map-model FSC, common mask (docked once, seeds 1 / 2 / 3;
per-map medians in the reading):

| Set | Celeris base | Celeris A | Reading (docked once / per map, floor) |
|---|---|---|---|
| 10728 (NaCT) | 0.169 / 0.170 / 0.176 | 0.162 / 0.174 / 0.167 | within (-0.003 / -0.003, floor 0.025) |
| c08 (TMEM16F, digitonin) | 0.557 / 0.556 / 0.555 | 0.521 / 0.534 / 0.527 | **A worse** (-0.029 / -0.032, floor 0.027); band 2 also lower (0.54 -> 0.52) |
| c09 (P-Rex1 - G beta gamma) | 0.440 / 0.441 / 0.441 | 0.449 / 0.446 / 0.448 | within (+0.007 / +0.006, floor 0.006) |

Regression guard with the A code (RTX A5000): exit 0, honesty ok; A - base (part 1's base run): beta-gal 0.0000,
T20S 0.0000, HCN1 +0.0009, HCN1 LocalRefine -0.0001, CB1 -0.0002, INX-6 0.0000.

Verdict: part 2 fails (c08 "A worse"); A stays off main. Holding the graded mask back raised the docked-once median
on a2a (+0.042) and c09 (+0.007; both read "within" by their rules) and lowered c08's by 0.029: whether the graded mask helps a run whose basins are still shared is
data-dependent, and "hold it back while basins are shared" is not a rule that can be made a default on this
evidence. Neither rule is in the release (A behind MEMBRANE_WAITS_FOR_POSES, B opt-in).
