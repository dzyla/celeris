# Trained on the same labels: DeepPick or Topaz, judged by the 3D map

Post-fix status (2026-11-27): the Refine3D band means, resolutions and verdicts predate the 2026-11-25 refinement mask
fix (1767a42a); not rerun (record postfix-rerun-2026-11-27, section J).

Question: trained on the same particle labels, which picker gives the better map, Celeris DeepPick
or Topaz (Bepler et al. 2019, whose authors report Topaz as the better picker)? The design follows Topaz's own
tutorial for Topaz, Celeris's defaults for DeepPick, and gives both the same labels, micrographs and downstream jobs.
Whatever the result, it is reported. No default is changed by this record.

Code: `scripts/picking/h2h.py` (subcommands `labels`, `topaz`, `deeppick`, `down`, `score3d`; usage in the docstring).
Records `records/data/picking-vs-topaz-3d-two-draws-2026-11-19.json` (first results) and
`records/data/picking-vs-topaz-3d-2026-11-19.json` (three-draw follow-up) (no paths, cases by ID). This protocol was committed
before any run (its commit is named in Results).

## Cases

Panel sets with a deposited atomic model (case -> data set, model and map accessions: the private mapping only).
Same case IDs as picking-vs-cryosparc.md; even micrographs train, odd micrographs are picked and scored.

| case | role | scored micrographs | reference particles (odd) | d (A) | symmetry | start map | primary band (A) |
|---|---|--:|--:|--:|---|---|---|
| pk_d1 | development | 42 | 24,794 | 180 | D2 | the model's deposited map (another data set of the same protein) | 6 - 4 |
| pk_h1 | held out, seen | 12 | 2,245 | 150 | D2 | the model's deposited map | 4.5 - 3.0 |
| pk_h2 | held out, seen | 150 | 19,572 | 150 | C4 | the deposited map of this entry's model | 8 - 4.5 |
| pk_h3 | held out, seen | 147 | 7,870 | 100 | C1 | the deposited map of this entry's model | 12 - 7 |

pk_h1 and pk_d1 hold the same protein. DeepPick's shipped general model is not used here (both programs train a new
network on the labels; DeepPick's default for positives is a new network), so the training-set overlap of the general
model does not enter.

## Labels (identical for both programs)

The reference particle coordinates of the even micrographs (the panel's truth: curated or refined sets). Budgets 200
and 1,000 particles, each a random draw without replacement (`numpy.random.default_rng(seed)`, seeds 0 and 1): 2 budgets
x 2 draws = 4 label sets per case, each given to both programs.

## Pickers

- **Topaz** 0.3.20 (topaz-em), following the authors' quick-start tutorial (github.com/tbepler/topaz,
  tutorial/01_quick_start_guide; EMPIAR-10025 at 5.28 A/px after `-s 8`):
  - `topaz preprocess -s S`, S = round(5.28 A / micrograph pixel), at least 1 (the tutorial's working pixel);
  - `topaz train -n N` with the tutorial's other settings left at their defaults (resnet8 u32 initialised from the
    pretrained model, positive-unlabelled GE-binomial, radius 3, 10 epochs of 1,000 minibatches of 256); N = the reference
    particles per even micrograph (rounded; Topaz's required estimate, given exactly - DeepPick estimates its own);
    training images = every even micrograph; the epoch-10 model is used, as in the tutorial;
  - `topaz extract -r R -x S -m model_epoch10.sav` on the odd micrographs, R = round(0.5 d / (pixel x S)) (the
    tutorial's particle radius in downsampled pixels), default extract threshold (-6) so every candidate is kept;
  - own operating point: score >= 0, the tutorial's example (`topaz convert -t 0`).
- **DeepPick** (Celeris, main eb3f6fee), defaults: a Pick job holding the label particles on the even micrographs ->
  DeepPick with them as positives (start auto = a new network, loss auto, threshold auto), then a DeepPick job on the odd
  micrographs with `network` = that job. Own operating point: its automatic threshold.
- Both on the same host and GPU model (one RTX PRO 4000 Blackwell per process, at most three such processes at a
  time); training and picking times recorded.

Operating points: (a) own; (b) matched count: each program's best-scored candidates (passing its non-score filters,
DeepPick's region / local-statistics filters; Topaz has none) pooled over the odd micrographs, cut at N_ref = the
reference count on the odd micrographs.

## Downstream (identical for every arm, all Celeris, on a GPU cluster (<host>), one GPU per arm; host and GPU recorded)

A project of the odd micrographs (the panel's CTF) -> a Pick job holding the arm's picks -> Extract (box
`suggest_box(max(1.95 d, d + 120 A))` at the micrograph pixel, Fourier-cropped to max(micrograph pixel, 1.0 A)) ->
- **with 2D**: Class2D K 50 on defaults -> the panel's selection rule (class resolution <= 10 A and share >= 0.5 %;
  15 / 20 A when fewer than 3 classes pass) -> Refine3D;
- **without 2D**: Refine3D on every extracted particle.
Refine3D on defaults with the stated symmetry, from the start map (deposited map resampled to the extraction box and
pixel; Refine3D low-passes it to 30 A, its default `res_start_a`), no poses: every arm starts from the same map, so ab
initio plays no part. Duplicates: Refine3D's own rule (`jobs.remove_duplicates` before the half split).

## Scores per arm

- picks, particles after 2D, particles refined (after duplicates);
- corrected masked FSC 0.143 (the job's `resolution_a`);
- map-model (primary): the deposited model docked into the half-map average (both hands, scale 0.97 - 1.03:
  `denmod_eval.dock`), FSC in the model's mask (`modelval.validate` map_model_masked; the docked model defines the mask,
  so every map of a case is scored in the same envelope) - its 0.5 crossing and its mean over the case's primary band
  (table above, fixed now), plus e2e_bench's standard bands;
- recall and precision of the picks (operating point) and of the particles after 2D against the reference coordinates
  (greedy one-to-one within 0.25 d);
- training time and picking time (per micrograph).

## Decision rule (fixed before any run)

Per case and refinement kind, the run-to-run spread s = the largest |draw 0 - draw 1| difference in band mean over all
arms of that case (program x budget x operating point). For each cell (budget x operating point) the two programs'
draw-mean band means are compared: a program is better in the cell when its band mean is higher by more than
max(s, 0.005) and its mean resolution is not coarser by more than 0.05 A; otherwise the cell is a tie.
- Per case (primary: Refine3D after the 2D rule): a program is better on the case when it is better in at least 3 of
  the 4 cells and worse in none; "mixed" when each program wins a cell; else "tie".
- The same for the refinements without 2D, reported beside it; where the two disagree the record says so.
- Overall: a program is the better picker on this panel when it is better on more cases than the other and worse on
  none; otherwise the overall verdict is "no consistent difference", with the cases each program wins listed.

## Results (2026-11-19; protocol commit 145677a5, code 4aeda12e, celeris/ as main eb3f6fee)

64 arms (4 cases x 2 programs x 2 budgets x 2 draws x 2 operating points), each refined twice. Pickers on one
workstation (RTX PRO 4000 Blackwell per process); downstream on a GPU cluster (<host>) (RTX 4500 Ada / RTX A5000; 8 arms that
failed on one node with "CUDA-capable device busy or unavailable" were run again on other nodes, unchanged). Record
`records/data/picking-vs-topaz-3d-two-draws-2026-11-19.json` (these 64 arms: picks, recall / precision before and after 2D,
class selection, both refinements' particles, resolution, map-model FSC 0.5, bands, times).

Per case: draw means (two label draws) of the primary band (map-model FSC mean over the case's band, model mask);
"R / P" = recall / precision of the picks (at the matched count recall = precision); resolution = corrected masked FSC
0.143. DP = DeepPick, TZ = Topaz.

| case | labels | op | picks DP / TZ | R / P picks DP | R / P picks TZ | with 2D: band DP / TZ | no 2D: band DP / TZ | no 2D: res DP / TZ (A) |
|---|--:|---|--:|--:|--:|--:|--:|--:|
| pk_d1 | 200 | own | 25.8k / 42.5k | .79 / .76 | .92 / .54 | .136 / .096 | .372 / **.385** | 4.42 / 4.32 |
| | 200 | matched | 24.8k | .77 | .78 | .088 / .209 | .370 / .360 | 4.40 / 4.40 |
| | 1000 | own | 30.0k / 43.2k | .87 / .72 | .94 / .54 | .161 / .164 | .388 / .381 | 4.35 / 4.37 |
| | 1000 | matched | 24.8k | .78 | .78 | .123 / .238 | .374 / .365 | 4.37 / 4.45 |
| pk_h1 | 200 | own | 3.6k / 5.0k | .94 / .58 | .99 / .45 | .690 / .578 | .718 / **.726** | 3.14 / 3.15 |
| | 200 | matched | 2,245 | .72 | .73 | .638 / .632 | **.667** / .658 | 3.27 / 3.29 |
| | 1000 | own | 3.2k / 4.5k | .93 / .65 | .99 / .49 | .574 / .585 | .712 / **.723** | 3.17 / 3.14 |
| | 1000 | matched | 2,245 | .77 | .76 | .619 / .639 | **.674** / .662 | 3.21 / 3.27 |
| pk_h2 | 200 | own | 25.0k / 40.4k | .87 / .68 | .96 / .47 | .746 / .730 | .743 / .725 | 4.11 / 4.14 |
| | 200 | matched | 19,572 | .74 | .67 | **.739** / .699 | **.741** / .707 | 4.14 / 4.25 |
| | 1000 | own | 23.8k / 38.7k | .91 / .75 | .96 / .49 | **.759** / .732 | **.759** / .722 | 4.08 / 4.16 |
| | 1000 | matched | 19,572 | .81 | .67 | **.755** / .705 | **.756** / .704 | 4.08 / 4.22 |
| pk_h3 | 200 | own | 9.9k / 25.2k | .77 / .62 | .94 / .30 | .064 / .069 | .065 / .070 | 17.3 / 14.7 |
| | 200 | matched | 7,870 | .70 | .67 | .056 / .043 | .058 / .035 | 17.3 / 15.8 |
| | 1000 | own | 13.1k / 29.2k | .91 / .55 | .95 / .26 | .080 / .055 | .056 / .059 | 17.3 / 12.8 |
| | 1000 | matched | 7,870 | .74 | .65 | .045 / .046 | .055 / .039 | 17.3 / 16.7 |

Bold: the program better in that cell by the rule (band higher by more than the case's spread). Spreads (largest draw
0 vs draw 1 band difference over all arms of a case): with 2D pk_d1 .329, pk_h1 .261, pk_h2 .019, pk_h3 .064; without
2D .011 / .006 / .020 / .036.

Times (RTX PRO 4000, label draws pooled): training DP 135 - 173 s, TZ 128 - 141 s (Topaz's preprocessing counted in
its picking); picking DP 0.08 - 0.15 s per micrograph, TZ 0.60 - 1.35 s (preprocess + extract). Topaz was given the
true particles per micrograph (`-n`); DeepPick estimated its own (nnPU chosen for every draw, sparse labels).

### Verdict (the pre-registered rule)

| case | with 2D (primary) | without 2D |
|---|---|---|
| pk_d1 (development) | tie (0 / 0 cells; spread .33) | tie (Topaz 1 cell: 200 own) |
| pk_h1 | tie (0 / 0; spread .26) | mixed (DeepPick: both matched cells; Topaz: both own cells) |
| pk_h2 | **DeepPick** (3 of 4 cells, Topaz 0) | **DeepPick** (3 of 4, Topaz 0) |
| pk_h3 | tie (no valid map in any arm) | tie (no valid map in any arm) |

Overall, by the rule: **DeepPick** (better on one case, pk_h2; worse on none). The evidence is one case; on the other
three there is no difference the measurement can resolve.

### Reading

- **pk_h2 (the one case where the map separates them):** DeepPick's band mean is higher in every cell (+.017 to +.051;
  beyond the spread of .02 in 3 of 4 cells each way), at the same or finer resolution (4.08 - 4.14 vs 4.14 - 4.25 A
  without 2D). At the matched
  count its picks are cleaner: precision .72 - .81 vs .67 - .68 at the same number of picks.
- **Where Topaz wins:** at its own threshold without 2D on pk_h1 (+.008 / +.011, both budgets) and pk_d1 (200 labels,
  +.014). Topaz's own threshold (score >= 0) keeps 1.4 - 2.5 x DeepPick's picks at higher recall (.92 - .99 vs .77 - .94)
  and lower precision; on these rigid D2 particles the extra true particles help Refine3D more than the extra junk hurts
  it. At the matched count the same cases go the other way on pk_h1 (DeepPick +.009 / +.011) and tie on pk_d1: the
  own-point wins are pick quantity, not pick quality.
- **The 2D rule decides the "with 2D" maps on pk_d1 and pk_h1**, not the picker: it kept 949 - 3,945 particles (pk_h1) and 1,807 - 21,410
  (pk_d1) from comparable pick sets (spread .26 - .33 in band), and on the dense pk_d1 only 3 - 9 classes at 10 A
  (picking-vs-cryosparc.md). Hence the refinement without 2D, which is the cleaner comparison there.
- **pk_h3 (100 A particle) is uninformative:** every arm's map fails against the model (map-model FSC 0.5 13 - 19 A,
  band <= .09, resolution 12 - 17 A) for both programs, so the refinement from the 30 A start, not the picker, limits it.
  At the pick level DeepPick is ahead there at the matched count (precision .68 - .74 vs .64 - .70); whether that gives a
  better map needs a refinement that works on this set (a different start or 2D-derived initial model: not in this
  protocol).
- pk_d1 (development, DeepPick's general model saw this data set but was not used here) shows nothing resolvable without
  2D (.36 - .39 for all arms; spread .011).

Not done: cryoSPARC homogeneous refinement of the best pair (no cryoSPARC login); a third draw; a refinement route that
works on pk_h3.

## Follow-up: a refinement route for pk_h3 and a third label draw (fixed before any run)

**Third draw.** Seed 2 at both budgets on every case, both programs, same procedure: 3 draws per cell. The spread s
becomes the largest range (max - min over the three draws) of the band mean over all arms of a case; cells compare
three-draw means. Every verdict is recomputed with it; the rule is otherwise unchanged.

**pk_h3 route.** Every pk_h3 map failed (band <= .09, map-model FSC 0.5 13 - 19 A) for both programs. The route is
chosen on the reference particles alone (the reference coordinates of the odd micrographs, extracted exactly as the
arms; no arm's picks are looked at), then every pk_h3 arm (3 draws x 2 budgets x 2 programs x 2 operating points) is
run through it, with and without 2D. Candidates, all Refine3D without 2D on the reference particles, otherwise as before:
- R0: the current route (deposited map, Refine3D's 30 A start, mask diameter from the extraction) - expected to fail;
- R1: the deposited map with `res_start_a` 15 A;
- R2: as R0 with the mask diameter `diameter_a` = 190 A (1.25 x the model's longest dimension, 153 A; the extraction's
  particle size is 1.3 x the 100 A pick diameter = 130 A, shorter than the particle);
- R3: R1 and R2 together;
- R4: InitialModel (defaults, C1) from the reference particles, its map as the start (Refine3D's default start), mask
  diameter as R2.
Valid = map-model band (12 - 7 A) >= 0.30 and map-model FSC 0.5 within 2 x the reported resolution (todo S1). The first
valid route in the order R1, R2, R3, R4 (least change first) is used for every pk_h3 arm; if none is valid, pk_h3 stays
"no valid map" and is reported so. The R0 - R4 numbers are recorded.

### pk_h3: route test result and a data error (amendment, fixed before the re-run)

Route test on the reference particles (7,627 after duplicates; Refine3D without 2D; RTX 4500 Ada):

| route | resolution (A) | map-model band 12 - 7 A | map-model FSC 0.5 (A) | valid |
|---|--:|--:|--:|---|
| R0 (current) | 17.31 | .073 | 18.1 | no |
| R1 (15 A start) | 11.01 | .175 | 11.3 | no (band < .30) |
| R2 (mask 190 A) | 16.15 | .054 | 18.6 | no |
| R3 (R1 + R2) | 11.54 | .165 | 11.3 | no |
| R4 (InitialModel start) | 4.04 | .020 | 41.9 | no (a wrong map with a 4 A half-map FSC) |

None is valid, so by the rule above pk_h3 stays "no valid map". The cause is the data, not the route: the public entry
lists its aligned micrographs (3,838 px wide, the files the panel uses) at 1.345 A/px; 0.6725 A/px is its
super-resolution movie pixel. The panel's set carries 0.673 A/px, so every pk_h3 particle was extracted at half its
true size against a correctly scaled start map. The pick-level comparisons are unaffected in geometry (both programs
saw the same micrographs and labels in pixels), except that Topaz's downsampling followed the wrong pixel (S 8 = 10.8
A/px instead of the tutorial's ~5.3 A/px, S 4) and DeepPick's region map ran at the wrong scale. The pk_h3 rows above are
therefore withdrawn from the verdict, and pk_h3 is re-run as **pk_h3c** (also noted in picking-vs-cryosparc.md):
- micrograph pixel 1.345 A; reference coordinates and diameter scaled by 1.345 / 0.673 (d 200 A; the match radius stays
  0.25 d, the same pixels); CTF fitted by Celeris on these micrographs (ImportMicrographs `ctf` fit, defaults: the
  panel's defocus values were fitted at the wrong pixel);
- the same three label draws per budget (the same particles, scaled); both programs trained and picked again with
  exactly the procedure above (Topaz S = round(5.28 / 1.345) = 4);
- downstream as every other case (R0: the deposited map, Refine3D's 30 A start), first checked on the reference
  particles by the validity criterion above; if R0 is not valid there, R1, then R3;
- primary band 8 - 4.5 A (a correctly scaled map is expected well beyond 7 A, where the 12 - 7 A band saturates);
  12 - 7 A reported beside it.

### pk_h3c route check (corrected pixel, reference particles, 7,782 after duplicates)

| route | resolution (A) | band 8 - 4.5 A | map-model FSC 0.5 (A) | valid |
|---|--:|--:|--:|---|
| R0 | 7.08 | -.022 | 19.5 | no |
| R1 | 6.96 | -.030 | 15.8 | no |
| R3 | 7.21 | -.030 | 16.4 | no |

With the true pixel the half-map FSC reaches ~7 A, but the deposited model does not fit those maps beyond ~16 A. The
entry is described as several conformations of the complex and its micrographs as holding one bound Fab, while the
model (and the start map) carries two Fabs in one conformation; the reference particles are the curated set of all
conformations. Either way, by the rule no route is valid, so **pk_h3 (as pk_h3c) has no 3D verdict**; its arms were not
refined. What it does give is the pick-level comparison at the correct pixel, with Topaz downsampled as its tutorial
says (below).

## Follow-up results: three draws (2026-11-19; commits 72cb99c9, e53ef9e2, code 159ae029 + report)

Downstream arms of pk_d1, pk_h1, pk_h2 (3 draws x 2 budgets x 2 programs x 2 operating points: 72 arms), each refined
with and without 2D; record `records/data/picking-vs-topaz-3d-2026-11-19.json` (three-draw version: these 72 arms with
their pick-level numbers, and pk_h3c's pick-level numbers only - its arms were not refined). Three-draw means of the band; spread = largest draw range over a case's arms.

| case | refinement | spread | 200 own DP / TZ | 200 matched DP / TZ | 1000 own DP / TZ | 1000 matched DP / TZ | verdict |
|---|---|--:|--:|--:|--:|--:|---|
| pk_d1 | with 2D | .337 | .159 / .105 | .072 / .267 | .160 / .180 | .209 / .173 | tie |
| | without 2D | .017 | .374 / .385 | .367 / .361 | .387 / .381 | .370 / .366 | tie |
| pk_h1 | with 2D | .261 | .677 / .541 | .640 / .634 | .601 / .627 | .617 / .647 | tie |
| | without 2D | .009 | .716 / **.726** | **.669** / .657 | .711 / **.724** | **.672** / .662 | mixed (2 / 2) |
| pk_h2 | with 2D | .027 | .749 / .729 | **.745** / .698 | .755 / .731 | **.755** / .708 | tie (DeepPick 2, Topaz 0) |
| | without 2D | .026 | .748 / .725 | **.745** / .702 | **.756** / .721 | **.754** / .704 | **DeepPick** (3 / 0) |

Resolution without 2D (three-draw means, DP / TZ): pk_d1 4.40 / 4.32, 4.42 / 4.40, 4.35 / 4.37, 4.39 / 4.44 A; pk_h1
3.14 / 3.16, 3.26 / 3.31, 3.15 / 3.12, 3.20 / 3.27 A; pk_h2 4.09 / 4.11, 4.11 / 4.25, 4.07 / 4.16, 4.09 / 4.22 A.

Pick level, three-draw means (own: picks, recall / precision; matched: recall = precision at the reference count):

| case | labels | DP own | TZ own | DP matched | TZ matched |
|---|--:|--:|--:|--:|--:|
| pk_d1 | 200 / 1000 | 26.6k .81/.76; 29.7k .87/.73 | 44.5k .93/.52; 44.2k .94/.53 | .769 / .781 | .775 / .784 |
| pk_h1 | 200 / 1000 | 3.5k .93/.60; 3.3k .93/.64 | 5.1k .99/.44; 4.7k .99/.48 | .721 / .764 | .734 / .754 |
| pk_h2 | 200 / 1000 | 24.2k .87/.70; 24.6k .92/.73 | 40.3k .96/.47; 39.1k .96/.48 | .753 / .809 | .664 / .674 |
| pk_h3c | 200 / 1000 | 12.5k .81/.55; 13.8k .91/.52 | 25.1k .94/.30; 31.7k .95/.24 | .692 / .731 | .665 / .663 |

Times (RTX PRO 4000, three-draw means): training DP 136 - 174 s, TZ 128 - 142 s; picking DP 0.09 - 0.15 s per
micrograph, TZ 0.74 - 1.33 s (preprocess + extract).

### Verdict (pre-registered rule, three draws)

- Primary (with 2D): **tie on every case** (pk_d1, pk_h1: the selection rule's draw-to-draw spread .26 - .34 swamps any
  difference; pk_h2: DeepPick wins 2 of 4 cells, one short of the rule's 3). pk_h3: no valid map.
- Without 2D: **DeepPick on pk_h2** (3 of 4 cells, +.023 to +.050 against a spread of .026, finer resolution 4.07 - 4.11
  vs 4.16 - 4.25 A in those cells); **pk_h1 mixed** - Topaz wins both own-threshold cells (+.010, +.013), DeepPick both
  matched-count cells (+.012, +.010); pk_d1 tie.
- **Overall: no consistent difference by the primary rule.** Without 2D, DeepPick is better on one case and Topaz on
  none; Topaz's wins are its own-threshold cells on pk_h1 (it keeps 1.4 - 1.5 x more picks at recall .99), which become
  DeepPick's at the matched count. At the pick level DeepPick's matched-count precision is higher on pk_h2 (+.09 / +.14)
  and pk_h3c (+.03 / +.07), equal on pk_h1 (-.01 / +.01) and pk_d1 (-.01 / .00).
- Against the two-draw reading above: pk_h2 with 2D falls from "DeepPick" (3 cells) to a tie (2 cells) as the spread
  rises from .019 to .027; nothing else changes. The two-draw overall verdict ("DeepPick") is superseded.

pk_h3 is dropped from the 3D comparisons until a model matching this data exists; the panel set now
carries the corrected pixel (picking-vs-cryosparc.md, "pk_h3 re-run at the correct pixel").

## Repeat at 1cfcef747 (records/data/picking-vs-topaz-3d-044.json)

Campaign row 35 at 1cfcef747 (0.4.4): cluster job 96770, one RTX 4500 Ada of a cluster node shared with other jobs. DeepPick
was trained again at its defaults on the same three label draws (200 and 1,000 labels) of the four sets and picked
again; Topaz's picks are those of the record (topaz-em 0.3.20, not picked again). Both programs' picks went through
Extract, the 2D rule and Refine3D at this commit, on D1, N1 and N2 (pk_h3c: picks only, as in the record). The data file
keeps the record's layout: per case the pick level (DeepPick's rows from this run, Topaz's from the record), the arms
and the verdict of the pre-registered rule over the three draws.

Pick level, precision at the matched count (DeepPick 200 / 1,000 labels against Topaz): D1 0.781 / 0.796 against
0.775 / 0.784 (record: DeepPick 0.769 / 0.781); N1 0.729 / 0.763 against 0.734 / 0.754; N2 0.762 / 0.810 against
0.664 / 0.674; N3 0.689 / 0.730 against 0.665 / 0.663. DeepPick's training (181-279 s) and picking (0.20-0.33 s per
micrograph) times of this run come from a shared cluster GPU, not the record's workstation, and are not compared with
Topaz's.

| Set (band) | With 2D: spread; DeepPick minus Topaz per cell (200 own, 200 matched, 1,000 own, 1,000 matched); verdict | Without 2D: spread; differences; verdict |
|---|---|---|
| D1 (6-4 Å) | 0.3575; +0.082, +0.053, -0.010, -0.106; level | 0.0142; +0.006, +0.021, +0.013, +0.021; level (DeepPick better in the two matched cells) |
| N1 (4.5-3.0 Å) | 0.1361; -0.050, -0.024, -0.051, +0.028; level | 0.0086; -0.008, +0.012, -0.011, +0.011; mixed (DeepPick 2 cells, Topaz 1) |
| N2 (8-4.5 Å) | 0.0135; +0.022, +0.037, +0.022, +0.048; DeepPick (4 cells) | 0.0215; +0.021, +0.047, +0.033, +0.048; DeepPick (3 cells) |

Against the record's three-draw verdict: N2 after 2D classification (the primary endpoint) changes from level (2 cells
past a spread of 0.027) to DeepPick better (4 cells past 0.0135); N1 without 2D, Topaz is better in one own-threshold
cell instead of two; D1 without 2D, DeepPick is better in the two matched cells (still level by the rule). With only the
first two draws, D1 without 2D would have been "DeepPick" (3 cells past a spread of 0.0107), and the verdicts after 2D
classification would have been the same.
