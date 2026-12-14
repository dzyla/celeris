# InitialModel on small and junk-heavy sets: what finds the fold

> FSC note: Celeris resolutions here from jobs with the job param `fsc_leakage` 1 / 2 are the leakage-corrected FSC (the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a` of the jobs that record it). Numbers below are as measured.

Question: on the prospective panel E2, InitialModel from the particles (Live's ab initio, start "auto") gives a wrong
map on small or junk-heavy sets - 12700, 10507 ("auto" arm), 11673, 10511 - although the particles hold a right map
(Refine3D from the deposited map low-passed to 30 A is right). What makes InitialModel find the right fold there
without losing the sets it already gets right?

Development data: the E2 sessions' own selections (copies of the earlier start study's copies; the panel's arms and
verdicts do not change). Failing: 12700, 10507 (auto), 11673, 10511. Right: 11261, 11347, 12929. Tool:
scripts/abinitio_robust_dev.py (InitialModel in process with engine values from CELERIS_SGD, Refine3D from it on the
same Select with Live's settings; every saved random start and final map compared with the deposited map, NCC at
15 A after alignment, either hand; Refine3D maps scored as the panel scores them: map-model FSC 0.5 against the
deposited model, correct = <= 2 x reported and <= 12 A). Compute: a 4-GPU workstation (ledger, 15 GB RAM per job) and
a shared cluster.

## Development

### 1. What the random-start SGD does on these sets (screen: 12 saved starts per run, NCC with the deposited map)

Per run: InitialModel with 12 random starts (held-out fit choice), every start's map compared with the deposited map
(NCC at 15 A, aligned, either hand). Right-map level per entry from the SGD started at the deposited map with eta 0.1
(below): 12700 0.75, 10507 0.82, 10511 0.85-0.86, 11673 0.81, 12929 0.85-0.86; wrong maps 0.40-0.60 (12700, 10507),
0.60-0.73 (10511, 11673).

- Default schedule (eta 0.5, 80 rounds, 300 -> 1000 particles per batch, 25 -> 10 A): no start reaches the right level
  on 12700 (24 starts, max 0.68) or 10511 (max 0.72); on 10507 one start of 12 in two of six runs stands out
  (0.67, 0.71; base, drop) and the held-out fit ranks it first. 11673: starts spread 0.49-0.77 (not resolved at this
  level). 11261 / 11347 / 12929: every run right (the fit-chosen start at the right level).
- Variants, two seeds x 12 starts each, none reaching the right level on 12700 or 10507 beyond the one-in-twelve
  above: drop 0.3 (each batch's worst-fitting 30 % left out: junk weighting), batches 1000 -> 3000, 240 rounds,
  res_start 40 A with 160 rounds (10507: one start 0.79 of 12 in one seed), eta 0.1 (80 / 200 rounds), eta 0.2 (120
  rounds); joint 3-class ab initio (n_models 3, seeds joint): 12700 class maps 0.44-0.60 (2 seeds), 10507 seed 0 class
  1 (the most particles) 0.89, seed 1 0.42-0.55.
- The SGD does not hold a right map on the small sets. Started from the deposited map (low-passed to 25 A), default
  SGD: 12700 0.75 -> 0.43-0.64, 10507 0.82 -> 0.48-0.53; with eta 0.1 it stays (12700 0.75-0.76, 10507 0.81-0.82,
  12929 0.85-0.86, 10511 0.85-0.86, 11673 0.78-0.81). Other changes from the deposited map on 12700 (3 starts x 2 seeds):
  decayed sums 0.9 0.52-0.65, batches 3000 -> 6000 0.44-0.61, positivity off 0.42-0.65, no centring 0.42-0.49, eta 0.5 ->
  0.1 over the rounds 0.60-0.67. But eta 0.1 from random starts never reached the right level on 12700 / 10507
  (48 starts), and with 80 rounds it was too slow on right sets (11347 final 0.71-0.76 against 0.95; 11261 0.58-0.65
  against 0.74); 200 rounds kept them right (0.95, 0.74).
- The particles' held-out fit does not tell the right map from a wrong one on 10507: the class route's map taken
  through the eta-0.1 SGD (right, 0.82) 14.74-14.79 against a wrong particle map taken through the same SGD 14.76-14.81.
  The earlier start study found the same (ties of the cross-validated fit on 10507).
- The class route's map taken through the eta-0.1 particle SGD, then InitialModel + Refine3D: 10507 12.70 A (reported
  16.4 / 15.0 A), 12700 15.8-15.9 A, 10511 16.0 A, 11673 17.6-20.5 A: worse than the class route itself (dropped).

### 2. InitialModel + Refine3D (Live's settings), panel scoring

Map-model FSC 0.5 (A), correct = <= 2 x reported and <= 12 A. P = start "particles" (the default until now), seeds
0-3 (0-1 from the earlier start study's copies of the same selections, abstart.json; 2-3 new). M3 = start "classes" with
start_check, the check's particle map from the job's seed (check_seed 0, the starts P makes; the earlier judge: the
higher cross-validated fit, a 2 % tie to the 2D classes). F12 = 12 random starts, fit choice. E = 12 starts, fit
choice, eta 0.1, 200 rounds.

| entry | P | M3 | other |
|---|---|---|---|
| 12700 | 0 / 4 (28.0, 23.0, 18.3, 30.6) | 3 / 4 (11.17, 11.22, 13.42, 11.02) | F12 0 / 2, 12 starts + res_start 40 A 0 / 2 |
| 10507 | 0 / 4 (28.7, 27.3, 25.9, 26.7) | 3 / 4 (10.99, 11.82, 11.23, 12.08) | F12 0 / 2 |
| 11673 | 0 / 4 (15.2, 28.2, 28.2, 21.7) | 0 / 4 (15.2, 15.6, 15.4, 12.57 at 9.72) | E 1 / 4 (21.6, 11.93, 24.9, 21.3) |
| 10511 | 1 / 4 (19.0, 11.42, 19.8, 19.1) | 0 / 4 (18.2, 19.7, 19.3, 54.0) | E 0 / 4 (19.4, 19.9, 20.5, 54.7) |
| 11347 | 2 / 2 (3.31, 3.30) | 2 / 2 (3.29, 3.30) | E 2 / 2 (3.30, 3.30), F12 2 / 2 |
| 11261 | 2 / 2 (2.61, 2.61) | PENDING (judge: particles by fit, IM map = P's) | F12 2 / 2 |
| 12929 | 5 / 5 (7.20, 4.12, 7.34, 7.23, 7.06) | 0 / 4 (8.37, 8.53, 8.38, 8.51 at 4.03-4.13 reported) | |

Judge records (M3): 12700 classes by fit 4 / 4 (0.403-0.435 vs 0.384-0.415); 10507 tie 4 / 4, classes by the 2D
classes (angular cc 0.73 vs 0.56-0.63); 11673 classes by fit 4 / 4; 10511 classes by fit 4 / 4 (0.305-0.317 vs
0.287-0.300); 11347 classes by fit (the two maps agree 0.91); 11261 particles by fit (0.23-0.24 vs 0.275-0.277).
12929 from the earlier start study (same judge, other check seed): a fit tie, the 2D classes chose the class map
(8.40, 8.54 A after Refine3D, not correct) where P was right; expected the same here.

M3E (M3 with E's SGD for the check's particle map; after the pre-registration, development only): 12700 3 / 4 (11.14,
11.34, 13.06, 11.07), 11673 0 / 4 (15.4, 15.6, 14.7, 12.41; the judge kept the class map by its fit in all four, so E's
right 11673 map never reached the choice).

Time: InitialModel P 50-180 s, M3 60-190 s on these sets (one GPU each, not idle-protocol).

## Rule chosen on development

Chosen: start "auto" with 2D classes and one model = start "classes" + start_check with the check's particle map
from the job's own seed (jobs.auto_check, RandomStart.check_seed 0 on commit d1fa76f5; reverted after the held-out test). Filament segments, several models, band high and
inputs without 2D classes keep their routes. Expected on development: 12700 and 10507 rescued (0 -> 3 of 4 each);
11673 not; a loss expected on 12929 (a fit tie between two maps of one fold that the 2D classes break toward the map
that refines worse; no reference-free signal measured separates it - earlier start study) and possibly on 10511 (the
judge prefers the class map, P right in one of two seeds). Not chosen: E (11673 1 / 4, nothing on 12700 / 10507,
1.5-5 x the InitialModel time on symmetric sets); joint 3-class ab initio (one seed of 10507, none of 12700).

## Held-out test (pre-registered)

Written before any held-out run; the code is the commit that adds
this section. Tool: scripts/abinitio_robust_dev.py run / runrefine / score on copies (inputs below in each copy's
abr_case.json, or the session's last InitialModel and its Select for E2 copies).

Cases (17; none used to develop or choose this rule):
- The ten initial-model-fair sets (records/benchmarks/initial-model-fair.md), copies of its projects: bgal
  (EMPIAR-10204, D2), t20s (10025, D7), hcn1 (10081, C4) - InitialModel from the Class2D its defaults arm used, Refine3D
  on that Class2D's particles; the panel sets 10025 (D7), 10028 (C1), 10097 (C3), 10216 (O), 10345 (C1), 10444 (C8),
  10671 (C1) - InitialModel from the Select its source InitialModel read (job 6), Refine3D on it. Scoring model: the one
  that study used.
- E2 entries not in this development set, copies of the session: 10728 "auto", 10728 "resolution", 12620 "auto",
  11884 "auto", 12916 "auto", 12034 "auto", 11675 "resolution" (the arm that was right) - the session's last
  InitialModel's Select and symmetry. 12916, 12034 and 11675 were development data of the earlier start study (a
  different rule); none was used here. Not used: 10641, 10269, 13023, 11377 (no InitialModel on a Select, or a crashed
  refinement), entries not run.

Arms, seeds 0 and 1, each InitialModel then Refine3D from it (defaults with the case's symmetry; in its own process),
scored as the panel scores (map-model FSC 0.5 against the deposited / scoring model, both hands, global fit where
docking fails):
- P: InitialModel start "particles" (the default before this branch: start "auto" on main).
- N: InitialModel defaults on this branch (start "auto": classes + start_check where the input has 2D classes).
Correct = map-model FSC 0.5 <= 2 x reported and <= 12 A. A run = one seed of one arm on one case.

Decision (N is proposed as the default only if all hold):
1. N has more correct runs than P over the 17 cases (34 runs each).
2. No right case lost beyond noise: no case where P is correct in both seeds and N in neither; and on every case where
   both arms have a correct run, N's best map-model FSC 0.5 is not more than 0.3 A worse than P's.
3. Cost reported: InitialModel wall time per arm (median, range), and the review flags N adds (start_disagree: the two
   maps agree < 0.85) on cases where N is correct.
A case that fails for a reason outside the arms (a host memory kill, node loss, a crash in both arms) is run again, not
judged. Development entries still running (10511 P seeds 2-3 and M3, 11261 and 12929 M3) are reported as development
when they finish; they do not change this rule.
Compute: the 4-GPU workstation (ledger, 15 GB per process) for the E2 cases, the cluster for the initial-model-fair
cases.

## Held-out results

Refine3D map-model FSC 0.5 (A) [reported resolution], seeds 0, 1; * = correct. Data:
records/data/abinitio-robust.json (no paths).

| case | P (start particles) | N (branch defaults) | correct P / N | N's choice per seed (by; map agreement) |
|---|---|---|---|---|
| bgal | 3.00 [3.03]*, 3.00 [3.03]* | 3.00 [3.01]*, 3.00 [3.01]* | 2 / 2 | classes (2D classes; 0.983); classes (2D classes; 0.983) |
| t20s | 3.32 [2.96]*, 3.37 [2.96]* | 3.33 [3.1]*, 3.32 [3.1]* | 2 / 2 | particles (fit; 0.3602); particles (fit; 0.3566) |
| hcn1 | 3.66 [3.7]*, 3.67 [3.7]* | 3.73 [3.92]*, 3.67 [3.74]* | 2 / 2 | classes (2D classes; 0.9563); classes (2D classes; 0.9583) |
| 10025 | 2.79 [2.69]*, 2.79 [2.69]* | 2.79 [2.69]*, 2.79 [2.69]* | 2 / 2 | particles (fit; 0.9759); particles (fit; 0.978) |
| 10028 | 4.42 [4.16]*, 4.42 [4.16]* | 4.42 [4.16]*, 4.42 [4.16]* | 2 / 2 | particles (fit; 0.8687); classes (2D classes; 0.9261) |
| 10097 | 5.75 [3.46]*, 3.97 [3.42]* | 3.35 [3.26]*, 3.36 [3.26]* | 2 / 2 | classes (fit; 0.9048); classes (fit; 0.9104) |
| 10216 | 2.13 [2.13]*, 2.13 [2.12]* | 2.15 [2.22]*, 2.15 [2.22]* | 2 / 2 | particles (fit; 0.9665); particles (fit; 0.9543) |
| 10345 | 23.59 [19.37], 22.17 [19.37] | 22.21 [19.37], 23.07 [19.37] | 0 / 0 | particles (fit; 0.4496); classes (2D classes; 0.451) |
| 10444 | 7.26 [3.35], 7.89 [3.39] | 25.88 [4.25], 25.46 [3.84] | 0 / 0 | classes (fit; 0.66); classes (fit; 0.6539) |
| 10671 | 14.52 [13.58], 14.02 [9.34] | 14.25 [9.34], 14.92 [8.54] | 0 / 0 | classes (fit; 0.5818); classes (fit; 0.5746) |
| 10728 auto | 13.09 [7.94], 17.12 [10.06] | 27.89 [10.41], 16.84 [10.06] | 0 / 0 | classes (2D classes; 0.6661); classes (2D classes; 0.6784) |
| 10728 resolution | 27.17 [13.72], 32.99 [10.06] | 21.01 [8.38], 12.88 [8.38] | 0 / 0 | classes (2D classes; 0.6542); classes (2D classes; 0.6866) |
| 12620 auto | 30.44 [13.21], 25.87 [15.73] | 25.82 [12.7], 23.64 [13.76] | 0 / 0 | particles (fit; 0.5028); particles (fit; 0.2264) |
| 11884 auto | 43.71 [16.58], 36.16 [18.32] | 30.60 [20.48], 31.68 [15.83] | 0 / 0 | classes (2D classes; 0.4359); classes (2D classes; 0.4581) |
| 12916 auto | 23.34 [7.4], 12.07 [7.7] | 15.28 [9.62], 13.77 [8.02] | 0 / 0 | classes (2D classes; 0.5938); classes (2D classes; 0.4912) |
| 12034 auto | 23.29 [16.06], 15.62 [8.7] | 22.94 [17.4], 15.84 [9.71] | 0 / 0 | particles (fit; 0.5226); particles (fit; 0.5224) |
| 11675 resolution | 11.83 [10.03]*, 16.11 [11.52] | 12.97 [9.15], 15.94 [9.43] | 1 / 0 | classes (2D classes; 0.4124); classes (fit; 0.4616) |

Decision rule:
1. Correct runs: N 14 of 34, P 15 of 34. Fails.
2. No case went from 2 / 2 to 0 / 2, and no best map-model is more than 0.3 A worse with N. Holds.
3. Cost: InitialModel wall time per run, median (range) P 220 s (34-1656), N 212 s (37-1150) - shared hosts, several
   jobs per host, not idle-protocol; the check adds the particle route's time where it runs. Review flags the default
   would add: start_disagree (agreement < 0.85) on both right t20s runs (0.36: the class route's map was wrong and the
   fit rejected it), and on every E2 case (all wrong either way).

Verdict: FAIL. Start "auto" stays the particles; nothing in Celeris changes (the branch's code change is reverted;
the record, the harness and the data stay).

Reading:
- The seven right initial-model-fair sets are right with both arms (14 / 14 each). The judge kept the particles' map
  where the class map was wrong (t20s, fit 2 / 2) and gave the better map on 10097 (3.35 / 3.36 against 5.75 / 3.97 A;
  the fit kept the class map) - as in the earlier judge study.
- No held-out failure was rescued: on the six E2 failures (10728 x2, 12620, 11884, 12916, 12034) and 10345 / 10444 /
  10671 neither arm gave a correct map. The dev rescues (12700, 10507: small particles whose class map is right) did
  not recur: there the class route was wrong too. 10728 "resolution" seed 1 came closest (12.88 A at 8.38 A).
- The one difference is 11675 "resolution": P right in one seed (11.83 A), N kept the class map in both (by the 2D
  classes on a fit tie, then by the fit) and was wrong - the loss the earlier start study had also seen there.
- 10444: P found the C8 fold (7.26 / 7.89 A, not correct by the rule), N kept the class map by the fit (25.9 / 25.5 A),
  as in the start study.

Deviations from the pre-registration (recorded as they happened):
1. Compute: the cluster queue did not start the jobs (over 200 pending); every case ran on the 4-GPU workstation
   (ledger, 15 GB per process) and a second workstation (RTX 5090, 40 GB per process). The copies' particle stacks
   (links to cluster folders) were copied to the workstations first.
2. bgal / t20s / hcn1: the case file first gave Refine3D the Class2D job as its particles, which Refine3D refuses; it
   was corrected to the Class2D's particles (Extract 004), as the pre-registration says, and only Refine3D ran again.
3. Refine3D killed by the 15 GB per-process cap (12034 N seed 1, 12620 both arms) ran again on the second
   workstation (40 GB), as the rule for failures outside the arms says; the scorer's missing-map error (cases with a
   model and no map) was fixed in the harness and the scores run again. No InitialModel was run twice for a judged result.
4. The first workers launched processes that opened CUDA contexts on GPUs other than the ones they held tickets for;
   once this was found, every command ran with only its GPU visible and its ledger ticket held. Results are unaffected.

What this leaves open: the small-particle failures (12700, 10507) are found by the class route and missed by the SGD,
which does not even hold a right map there at eta 0.5; a judge between the two routes is right on those and on the
right held-out sets, but it costs 11675 / 12929-type entries where the two maps tie or the class map is the same fold
refining worse, and it rescues nothing in this held-out set. Candidates not yet tried: make the SGD keep a right map
(eta 0.1 holds it) while still finding it (eta 0.5 finds it in about one start of twelve on 10507), e.g. eta annealed
per start with many starts; joint multi-class SGD (10507 one seed right); InitialModel from the class route only when
the particle route's map fails a check that this study did not find (the class check's angular cc did not separate
right from wrong particle maps on dev).
