# EMPIAR-11347 in the unattended Live panel: the initial model depends on the input Live passes to InitialModel

Release 0.4.4. This record is post hoc: it was written after the panel result below, to find its cause, and it has
no pre-registered pass rule.

## Question

The 0.4.4 reruns of the 17-entry unattended Live panel include EMPIAR-11347 with select rule "resolution" (C2, deposited
map EMD-15027, model 7ZYV; protocol records/benchmarks/e2-unattended-panel.md). Three Live sessions were run:

- Session A, at 1cfcef747, gave a correct map: InitialModel 5.79 A, Refine3D 3.34 A.
- Session B, at c1b648145, gave a map that is not correct: InitialModel and Refine3D 17.38 A.
- Session B2, a repeat of session B at c1b648145, gave a map that is not correct: InitialModel and Refine3D 15.01 A.

Between the two commits lie 128 commits (39 on the first-parent line). The question is whether a code change between
them caused the failure, or whether the result varies from run to run.

## What differed between the sessions

Every round of the select stage in all three sessions applied the resolution limit relaxed to 15 A, because too few
classes passed at 10 A (records/benchmarks/live-select-relax.md). The selections that started InitialModel kept
80.7-86.1 % of the classified particles. Live's ab initio stage starts on the first selection of at least 50,000
particles:

| session | code | InitialModel input | C1 stage | C2 axis check (C2 / control) | route | InitialModel | Refine3D |
|---|---|---|---|---|---|---|---|
| A | 1cfcef747 | round 6: 50,836 of 62,956 particles (80.7 %) | 15.73 A, C1 map NCC 0.32 | 0.702 / 0.71: does not hold | direct | 5.79 A, NCC 0.93 | 3.34 A, correct |
| B | c1b648145 | round 8: 57,653 of 66,944 (86.1 %) | 15.73 A, NCC 0.23 | 0.781 / 0.195: holds | axes-hold | 17.38 A, NCC 0.12 | 17.38 A, not correct |
| B2 | c1b648145 | round 8: 56,066 of 67,473 (83.1 %) | 15.73 A, NCC 0.30 | 0.744 / 0.759: does not hold | direct | 15.01 A, NCC 0.72 | 15.01 A, not correct |

- NCC: map correlation at 15 A with EMD-15027 after alignment, either hand. The InitialModel maps of the correct runs
  below score 0.86-0.94, those of the automatic rule's sessions 0.95 / 0.96.
- Routes for C2 (InitialModel route c1_then_global): the ab initio runs in C1 first.
  - If the map's C2 axis check holds, the symmetrised C1 map is the start of a C2 global search ("axes-hold").
  - Otherwise the C2 ab initio runs from new starts ("direct"). When its C2 margin is small, the run also tries C2
    imposed from the first round ("fallback") and keeps whichever map has the better held-out fit.
- The automatic select rule's arms of sessions A and B kept 12,890 and 15,709 particles. Their C1 stage maps score
  NCC 0.94 / 0.95, and their final maps were correct at both commits (3.48 / 3.44 A).

Between the two commits, the code on this data set's path changed only in two places that could affect it:
- the shift range's exclusion of off-centre classes, which is not triggered on these inputs;
- the gain estimate's background, which leaves line pixels out of the box mean. On these movies the gain pattern is
  6.0055 vs 6.0028 % rms at 20 movies.

The other changes in InitialModel, ab initio, Live selection and Class2D are comments, memory bookkeeping, or paths this
data set does not take.

The two sessions at c1b648145 also differ from each other:
- pick counts: 70,026 vs 70,131;
- gain re-estimate points: 20 / 42 / 84 / 168 vs 20 / 41 / 85 / 170 movies (session A: 20 / 48 / 99 / 200);
- the round-8 selections that started InitialModel: 57,653 vs 56,066 particles;
- InitialModel's route.

## Runs

`scripts/abinitio_robust_dev.py` was run on copies of the three sessions' projects (the sessions themselves were not
written to). Each run:
1. `run --kw '{"start": "particles"}'`: InitialModel on one Live selection, C2, from the particles, as Live runs it;
   two to four seeds per arm (0-1 to 0-3).
2. `runrefine`: Refine3D with default settings on the same selection, poses and reference from that InitialModel.
3. `score --refine-score`: the panel's scoring (`panel_run.score_jobs`: map-model FSC 0.5 against 7ZYV, with the global
   fit where the docked model does not fit).

Panel verdict: correct when the Refine3D map-model FSC 0.5 is at most 2 x the reported resolution and at most 12 A.
Every map was also scored by NCC against EMD-15027.

Live's own Refine3D used the next selection round. Here Refine3D uses the InitialModel's own selection, so the verdicts
judge the initial model, not the session.

Arms:
- Selections: A-r6 (session A's InitialModel input), A-r8 (a later selection of session A, 57,763 particles), B-r8 and
  B2-r8 (the InitialModel inputs of sessions B and B2).
- Code: c1b648145, or 1cfcef747 ("1cf" arms).
- Shift range:
  - The project copies hold the Class2D jobs' final particle tables. From these, InitialModel's automatic shift range
    reads 2.3-2.7 A wider than in the sessions (A-r6 48.4 vs 46.1 A, B-r8 51.3 vs 48.9 A, B2-r8 49.3 vs 46.6 A). Both
    codes read the same range on one input.
  - The "exact" arms set the sessions' own range (`sgd_shift_a`), so they repeat the sessions' InitialModel inputs
    exactly.
- Machines:
  - cluster: RTX 4500 Ada / RTX A5000, 24 GB, torch 2.12.0+cu130;
  - workstation: RTX A6000, 48 GB, torch 2.11.0+cu128.
  In the job logs, both read the same working boxes (InitialModel 116 px at 2.847 A/px, pad 2; Refine3D 360 px), the
  same spectra store placement and the same SGD rounds and batch sizes.

Data: records/data/e2-11347-initialmodel-044.json (one entry per run; the three sessions, the selections and the
session context quoted above).

## Results

One row per run, in the order of the data file. Columns:
- C1 map NCC: the C1 stage's map.
- IM: InitialModel's reported resolution and its final map's NCC.
- Refine3D: reported resolution and map-model FSC 0.5.

| arm | selection (particles) | code | shift (A) | seed | machine / card / torch | axis check C2 / control | route | C1 map NCC | IM (A) | IM NCC | Refine3D (A) | map-model FSC 0.5 (A) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A-r6-c1b | A-r6 (50,836) | c1b648145 | 48.4 | 0 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.72 / 0.748 | direct, fallback kept | 0.32 | 8.26 | 0.86 | 3.71 | 4.4 | correct |
| A-r6-c1b | A-r6 (50,836) | c1b648145 | 48.4 | 1 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.771 / 0.776 | direct, fallback kept | 0.32 | 16.51 | 0.57 | 15.73 | 28.4 | not correct |
| A-r6-c1b | A-r6 (50,836) | c1b648145 | 48.4 | 2 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.748 / 0.685 | direct | 0.28 | 15.01 | 0.30 | 15.73 | 31.9 | not correct |
| A-r6-c1b | A-r6 (50,836) | c1b648145 | 48.4 | 3 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.841 / 0.242 | axes-hold | 0.25 | 11.39 | 0.51 | 15.01 | 23.3 | not correct |
| A-r6-1cf | A-r6 (50,836) | 1cfcef747 | 48.4 | 0 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.718 / 0.748 | direct, fallback kept | 0.31 | 5.79 | 0.93 | 3.3 | 3.2 | correct |
| A-r6-1cf | A-r6 (50,836) | 1cfcef747 | 48.4 | 1 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.769 / 0.783 | direct, fallback tried, C1-first kept | 0.32 | 14.36 | 0.36 | 15.01 | 41.3 | not correct |
| A-r6-1cf | A-r6 (50,836) | 1cfcef747 | 48.4 | 2 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.755 / 0.747 | direct | 0.27 | 8.47 | 0.83 | 4.03 | 10.4 | not correct |
| A-r6-c1b-exact | A-r6 (50,836) | c1b648145 | 46.1 | 0 | workstation / RTX A6000 48 GB / 2.11.0+cu128 | 0.696 / 0.741 | direct | 0.30 | 5.79 | 0.92 | 3.27 | 3.2 | correct |
| A-r6-c1b-exact | A-r6 (50,836) | c1b648145 | 46.1 | 1 | workstation / RTX A6000 48 GB / 2.11.0+cu128 | 0.753 / 0.725 | direct, fallback tried, C1-first kept | 0.35 | 15.73 | 0.37 | 11.79 | 32.9 | not correct |
| A-r6-c1b-exact | A-r6 (50,836) | c1b648145 | 46.1 | 2 | workstation / RTX A6000 48 GB / 2.11.0+cu128 | 0.71 / 0.697 | direct | 0.47 | 5.69 | 0.94 | 3.34 | 3.2 | correct |
| A-r8-c1b | A-r8 (57,763) | c1b648145 | 48.9 | 0 | cluster / RTX A5000 24 GB / 2.12.0+cu130 | 0.784 / 0.763 | direct, fallback kept | 0.32 | 6.0 | 0.87 | 3.48 | 3.7 | correct |
| A-r8-c1b | A-r8 (57,763) | c1b648145 | 48.9 | 1 | cluster / RTX A5000 24 GB / 2.12.0+cu130 | 0.735 / 0.783 | direct, fallback tried, C1-first kept | 0.28 | 11.39 | 0.42 | 10.65 | 39.3 | not correct |
| A-r8-c1b | A-r8 (57,763) | c1b648145 | 48.9 | 2 | cluster / RTX A5000 24 GB / 2.12.0+cu130 | 0.801 / 0.298 | axes-hold | 0.51 | 14.36 | 0.62 | 13.76 | 23.3 | not correct |
| B-r8-c1b | B-r8 (57,653) | c1b648145 | 51.3 | 0 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.768 / 0.784 | direct, fallback kept | 0.21 | 8.26 | 0.81 | 4.03 | 11.5 | not correct |
| B-r8-c1b | B-r8 (57,653) | c1b648145 | 51.3 | 1 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.75 / 0.786 | direct, fallback kept | 0.27 | 11.39 | 0.75 | 11.79 | 14.1 | not correct |
| B-r8-c1b | B-r8 (57,653) | c1b648145 | 51.3 | 2 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.848 / 0.224 | axes-hold | 0.26 | 12.7 | 0.60 | 13.76 | 22.4 | not correct |
| B-r8-c1b | B-r8 (57,653) | c1b648145 | 51.3 | 3 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.86 / 0.206 | axes-hold | 0.53 | 13.21 | 0.45 | 15.01 | 39.9 | not correct |
| B-r8-1cf | B-r8 (57,653) | 1cfcef747 | 51.3 | 0 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.808 / 0.146 | axes-hold | 0.21 | 18.35 | 0.14 | 18.35 | 39.4 | not correct |
| B-r8-1cf | B-r8 (57,653) | 1cfcef747 | 51.3 | 1 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.748 / 0.764 | direct, fallback kept | 0.28 | 11.79 | 0.64 | 15.01 | 14.6 | not correct |
| B-r8-1cf | B-r8 (57,653) | 1cfcef747 | 51.3 | 2 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.865 / 0.273 | axes-hold | 0.27 | 11.01 | 0.61 | 12.23 | 16.8 | not correct |
| B-r8-c1b-exact | B-r8 (57,653) | c1b648145 | 48.9 | 0 | workstation / RTX A6000 48 GB / 2.11.0+cu128 | 0.751 / 0.127 | axes-hold | 0.48 | 17.38 | 0.50 | 17.38 | 37.9 | not correct |
| B-r8-c1b-exact | B-r8 (57,653) | c1b648145 | 48.9 | 1 | workstation / RTX A6000 48 GB / 2.11.0+cu128 | 0.772 / 0.782 | direct, fallback tried, C1-first kept | 0.28 | 15.73 | 0.37 | 17.38 | 30.6 | not correct |
| B-r8-c1b-exact | B-r8 (57,653) | c1b648145 | 48.9 | 2 | workstation / RTX A6000 48 GB / 2.11.0+cu128 | 0.766 / 0.679 | axes-hold | 0.28 | 14.36 | 0.29 | 13.21 | 30.0 | not correct |
| B-r8-1cf-exact | B-r8 (57,653) | 1cfcef747 | 48.9 | 0 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.773 / 0.198 | axes-hold | 0.21 | 14.36 | 0.12 | 13.76 | 38.9 | not correct |
| B-r8-1cf-exact | B-r8 (57,653) | 1cfcef747 | 48.9 | 1 | cluster / RTX 4500 Ada 24 GB / 2.12.0+cu130 | 0.763 / 0.769 | direct, fallback tried, C1-first kept | 0.30 | 15.01 | 0.34 | 15.73 | 31.3 | not correct |
| B2-r8-c1b | B2-r8 (56,066) | c1b648145 | 49.3 | 0 | cluster / RTX A5000 24 GB / 2.12.0+cu130 | 0.71 / 0.731 | direct, fallback kept | 0.31 | 5.79 | 0.93 | 3.3 | 3.2 | correct |
| B2-r8-c1b | B2-r8 (56,066) | c1b648145 | 49.3 | 1 | cluster / RTX A5000 24 GB / 2.12.0+cu130 | 0.771 / 0.766 | direct, fallback kept | 0.30 | 13.76 | 0.63 | 15.01 | 23.3 | not correct |
| B2-r8-c1b | B2-r8 (56,066) | c1b648145 | 49.3 | 2 | cluster / RTX A5000 24 GB / 2.12.0+cu130 | 0.642 / 0.656 | direct, fallback kept | 0.30 | 14.36 | 0.54 | 14.36 | 23.4 | not correct |

Correct runs (panel rule), per arm:

| selection | code | shift range | correct |
|---|---|---|---|
| A-r6 (session A's input) | c1b648145 | session A's (exact) | 2 of 3 |
| A-r6 | c1b648145 | final Class2D table | 1 of 4 |
| A-r6 | 1cfcef747 | final Class2D table | 1 of 3 |
| A-r8 (later selection of session A) | c1b648145 | final Class2D table | 1 of 3 |
| B-r8 (session B's input) | c1b648145 | session B's (exact) | 0 of 3 |
| B-r8 | c1b648145 | final Class2D table | 0 of 4 |
| B-r8 | 1cfcef747 | session B's (exact) | 0 of 2 |
| B-r8 | 1cfcef747 | final Class2D table | 0 of 3 |
| B2-r8 (session B2's input) | c1b648145 | final Class2D table | 1 of 3 |

### Same inputs, same code

On the sessions' exact InitialModel inputs, c1b648145 gives both outcomes.
- Session A's input: correct in 2 of 3 seeds. Seed 0 took session A's route (axis check does not hold, direct) and
  reached session A's InitialModel resolution, 5.79 A. It refined to 3.27 A (map-model FSC 0.5 3.2 A).
- Session B's input: correct in 0 of 3 seeds. Seed 0 took session B's route (axis check holds, axes-hold) and reported
  session B's 17.38 A. Its map scores NCC 0.50; session B's scored 0.12.
- 1cfcef747 on session B's exact input: 0 of 2. Its seed 0 took the axes-hold route too; its map scores NCC 0.122,
  session B's map 0.124.

### Selections and code

All selections, both codes and both shift ranges pooled:
- session B's selection: correct in 0 of 12 runs;
- session A's InitialModel input: 4 of 10;
- the later selection of session A: 1 of 3;
- session B2's input: 1 of 3.

Between session A's input and session B's, Fisher's exact test gives a two-sided p = 0.03 (4 of 10 against 0 of 12). The
runs differ in code and shift range, so this p is a rough measure.

On the inputs both codes ran on, the counts of the two codes do not separate beyond the seed-to-seed spread. The
arms are not all matched: 1cfcef747 ran session A's input only at the wider shift range.
- Session A's input at the wider range: c1b648145 1 of 4, 1cfcef747 1 of 3.
- Session B's input, both ranges: c1b648145 0 of 7, 1cfcef747 0 of 5.

### Routes

| route | runs | correct |
|---|---|---|
| axes-hold | 9 | 0 |
| direct, fallback tried, C1-first map kept | 5 | 0 |
| direct, C2 fallback kept | 10 | 4 |
| direct | 4 | 2 |

The C1 stage maps score NCC 0.21-0.53 in all 28 runs. For comparison, the C1 stage maps of the automatic rule's
selections (12,890 / 15,709 particles) score 0.94 / 0.95, and the final InitialModel maps of the correct runs score
0.86-0.94. Correct maps came only from the direct route. The axis check held on 9 of the 28 C1 maps: C2 0.75-0.87
against control 0.13-0.30 in eight of them, and 0.77 against 0.68 once. None of these 9 runs gave a correct map.
Session B's failure took the same route.

Two refinements reported 4.03 A from InitialModel maps of NCC 0.81 / 0.83, with map-model FSC 0.5 of 11.5 / 10.4 A. The
panel rule counts both as not correct.

## Reading

On EMPIAR-11347 with select rule "resolution", the initial model depends on which particles Live passes to
InitialModel, and on the seed. The input here is the selection together with the shift range that InitialModel reads
from the selected particles' Class2D offsets; the exact arms keep both, so these runs do not separate the two.
- From session A's selection, c1b648145 gives a correct map in 2 of 3 seeds.
- From session B's selection, it gives a correct map in 0 of 3.
- 1cfcef747 on session B's exact input gives 0 of 2. Its seed 0 took the same route as session B, and its map scores
  NCC 0.122 (session B's map: 0.124).

No code change between 1cfcef747 and c1b648145 is needed to explain the difference between sessions A and B: on the same
inputs, c1b648145 reproduces both outcomes.

The selections differ because Live sessions differ from run to run. The two sessions at c1b648145 differ from each
other in picks, gain re-estimate points, selections and InitialModel route.

Limits:
- Each arm has two to four seeds, so the rates are rough.
- Refine3D here uses the InitialModel's own selection, not the next select round that Live refines, so the verdicts
  judge the initial model.
- The workstation arms ran under torch 2.11 instead of 2.12.
- Two changes were not measured: a strict 10 A selection or the automatic rule's classes as InitialModel's input for
  this select rule, and an InitialModel that compares the axes-hold start with a direct run by held-out fit.
