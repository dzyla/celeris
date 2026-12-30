# End-to-end unattended benchmark (SOTA program item 1, 2026-11-12)

Post-fix rerun (2026-11-27): the beta-gal "Run 2 again" chain was run again at bf535b1b, after the 2026-11-25 refinement
mask fix (1767a42a): "Post-fix rerun (bf535b1b, 2026-11-27)" below that section (postfix-rerun-2026-11-27.md). Every
other refinement number here predates the fix (1767a42a); not rerun. The Celeris times are being re-measured on current
code.

Question: can a public movie set go from movies to a validated map in Celeris on default settings, without an expert,
first time? Every manual input, decision, failure, wait and slow stage is counted; the ranked list at the end is the
program's work list (docs/todo.md, "The SOTA program").

Tool: `scripts/e2e_bench.py` (usage in its docstring; configs in `scripts/e2e_configs/`). It drives the Python API
(`cel.open`, one method per job type, jobs run from the project queue in their own processes) on default settings:

Import -> MotionCtf -> Pick (diameter from the config) -> Extract -> Class2D -> Select -> InitialModel (symmetry from
the config) -> Refine3D -> CtfRefine -> Refine3D -> Polish -> Refine3D.

- Select has two branches: "auto" (Select mode auto, `autoselect.py`) and "rule" (the Live session's default rule:
  2D class resolution <= 10 A and share >= 0.5 %). Automatic 2D selection is not relied on alone; both branches
  stand in for a user's choice and are recorded as a "decision" intervention.
- After Refine3D each next step is taken only if the job's own next-step suggestions (`jobinputs.suggest_next`, the
  dashboard's Next button) offer it; its inputs and settings come from that suggestion. The rank of the step among the
  suggestions is recorded (rank 0 = the Next button).
- `live` drives the same movies through a Live session (`livesession`, all stages on, default stage settings, movies
  copied in at 6 per minute by `scripts/live_replay.py`, a private dashboard on 127.0.0.1 ticking it).
- `score` docks the deposited model into the average of the half maps (`denmod_eval.dock`, both hands) and reports the
  map-model FSC in a model mask (`modelval.validate`): FSC 0.5 crossing and band means. CC_mask is listed but does not
  compare maps at different pixel sizes (the noise between the resolution and Nyquist lowers it).

Hardware: a workstation, one RTX PRO 4000 Blackwell (24 GB) per job; CB1 on one GPU of the cluster's GPU queue (LSF).
Code: origin/main f751840 (beta-gal run 1, T20S), cdba30b (beta-gal run 2, Live, CB1) and 8cc1ee4 (arms).

## Results

### beta-galactosidase, EMPIAR-10204 subset (RELION 3 / 5 tutorial movies)

24 TIFF movies, K2 counting, 0.885 A/px, 200 kV, 30.6 e/A^2, gain reference; D2; particle diameter 150 A; model 6CVM.

| stage | run 1 (s) | run 2 (s) | result |
|---|---|---|---|
| MotionCtf | 34.4 | 34.0 | 24 micrographs |
| Pick (blob, 150 A) | 6.5 | 6.7 | 5,076 picks |
| Extract (box 450, 0.885 A/px) | 11.3 | 11.5 | 5,076 |
| Class2D (K 50 -> 20 classes by min_per_class) | 23.5 | 23.4 | class resolutions ~11-12 A |
| Select auto | 1.8 | 1.4 | 10 classes, 3,532 / 3,535 |
| InitialModel D2 | 13.8 | 13.5 | 5.86 A (2.89 A/px working box) |
| Refine3D | 39.7 | 38.7 | 3.16 / 3.11 A |
| CtfRefine | 27.3 | 27.7 | |
| Refine3D | 39.0 | 39.9 | 3.02 / 3.02 A |
| Polish | - | 29.1 | |
| Refine3D | - | 37.0 | 2.97 A |
| job time / wall time | 197 / 629 | 263 / 320 | GPU-hours 0.054 / 0.073 |

Run 1's wall time includes 56 s of queue wait before InitialModel (GPU held by another process) and the failed rule
branch; run 2 had no wait.

Map-model FSC against 6CVM (docked; corrected masked FSC 0.143 from the job):

| map | resolution (A) | FSC 0.5 map-model (A) | 8-5 A | 5-4 A | 4-3.5 A | 3.5-3.0 A |
|---|---|---|---|---|---|---|
| Celeris Refine3D (run 1 / run 2) | 3.16 / 3.11 | 3.118 / 3.119 | 0.885 / 0.884 | 0.906 / 0.907 | 0.809 / 0.806 | 0.591 / 0.587 |
| RELION 5 tutorial Refine3D job019 | 3.15 | 3.129 | 0.886 | 0.908 | 0.809 | 0.581 |
| Celeris after CtfRefine (run 1) | 3.02 | 3.014 | 0.885 | 0.909 | 0.823 | 0.632 |
| RELION 5 after CtfRefine (job025) | 3.00 | 3.012 | 0.877 | 0.899 | 0.813 | 0.620 |
| Celeris after Polish (run 2) | 2.97 | 2.993 | 0.882 | 0.911 | 0.830 | 0.654 |
| RELION 5 after Polish (job029) | 2.92 | 2.968 | 0.878 | 0.913 | 0.843 | 0.668 |

The RELION rows are the tutorial's own jobs on the same 24 movies (expert-run, its particle set, 1.2448 A/px box
256), scored the same way from their half maps and PostProcess mask. The unattended Celeris chain matches RELION at
the first refinement and after CtfRefine, and trails it slightly after Polish (3.5-3.0 A band 0.654 vs 0.668); the
whole Celeris chain took 5.3 min wall time on one GPU.

Run 1's map has the right hand, run 2's the mirrored one (the ab initio hand is arbitrary); nothing in the chain says
which.

The rule branch failed in both runs: the Live rule (2D class resolution <= 10 A) kept 2 of 20 classes (687 particles;
the classes of 5,076 particles reach 11-12 A), and InitialModel failed at run time with "ab initio needs at least 3
populated classes".

#### Run 2 again, 2026-11-19 (origin/main 40d947af, idle machine)

Same config, Select auto, one RTX PRO 4000 Blackwell, each run started when the 1-min load had been < 8 for 5 min and
the GPU was free (load during the runs 0.9-5.7 incl. the run itself). 9 runs; GPU process lists show only the chain's
own jobs and, after the last job, the harness's own `e2e_bench.py score` process.

| stage | median (s) | range (s) | run 2, 2026-11-12 (s) |
|---|---|---|---|
| MotionCtf | 38.9 | 36.6-48.2 | 34.0 |
| Pick | 8.8 | 6.9-15.3 | 6.7 |
| Extract | 13.0 | 11.6-15.2 | 11.5 |
| Class2D (K 50 -> 20) | 36.4 | 32.7-40.2 | 23.4 |
| Select auto | 1.5 | 1.5-1.6 | 1.4 |
| InitialModel D2 (start: particles, 3 starts) | 75.8 | 72.7-78.6 | 13.5 (start: classes) |
| Refine3D | 83.6 | 79.5-88.1 | 38.7 |
| CtfRefine | 34.2 | 31.4-38.8 | 27.7 |
| Refine3D | 80.7 | 78.9-81.9 | 39.9 |
| Polish | 33.4 | 31.3-40.1 | 29.1 |
| Refine3D | 72.2 | 70.7-73.3 | 37.0 |
| job time / wall time (harness, incl. scoring) | 482.9 / 531.9 | 469.3-492.6 / 518.3-545.4 | 263 / 320 |

Final map: FSC 0.143 2.97 A by the shell rule (2.95-2.99 over the 9 runs), interpolated 2.965 (2.949-2.976); map-model
against 6CVM FSC 0.5 2.988 A (2.986-2.992), bands 8-5 / 5-4 / 4-3.5 / 3.5-3.0 A 0.882 / 0.912 / 0.833 / 0.657
(3.5-3.0 A 0.655-0.658), against 2.97 A, 2.993 A and 0.654 for run 2. First Refine3D 3.09 A in all 9 runs (3.5-3.0 A
0.596-0.599; run 2 3.11 A, 0.587). Every map mirrored (as run 2's). Same resolution, 1.8x the job time: the
InitialModel default now grows three maps from the particles (+62 s), the three refinements take 35-45 s more each
(local regularisation and the membrane check on by default, step hold, 2026-11-06 / 11-12), Class2D +13 s.
Measured split (record small-set-speed, not part of the release): cdba30b run again on 2026-11-19 takes 322-327 s, so
~60 s of the gap is the machine (driver update 2026-11-17), not the code; of the code's ~158 s, InitialModel +38-49 s
(80 + 40 SGD rounds from the particles; one start runs below 4,000 particles) and per Refine3D local regularisation
~21 s, 2D-class check 7 s, regularised-halves FSC ~5 s, membrane check ~3 s; the step hold costs no iteration here.

#### Post-fix rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map and adds a second leakage
correction to the corrected masked FSC. Same config (Select auto), one RTX PRO 4000 Blackwell, bf535b1b, 3 runs instead
of 9, quality only. The paragraph above stays as the historical run (40d947af); these are the current values.

| Final map | 40d947af (9 runs) | bf535b1b (3 runs) |
|---|---|---|
| FSC 0.143 | 2.97 A (2.965) | 2.99 A (2.975-2.983) in all 3 |
| Map-model FSC 0.5 vs 6CVM | 2.988 A | 2.989-2.991 A |
| Bands 8-5 / 5-4 / 4-3.5 / 3.5-3.0 A | 0.882 / 0.912 / 0.833 / 0.657 | 0.882 / 0.910 / 0.833 / 0.652 (3.5-3.0 A 0.651-0.653) |
| First Refine3D; its 3.5-3.0 A band | 3.09 A; 0.596-0.599 | 3.09 A (3.075-3.086); 0.588-0.589 |

Pre-fix main 1ca9d6be once on the same card: 2.99 (2.983), 3.5-3.0 A 0.648, first Refine3D 0.586: the change from the 19
November runs predates the fix (between 40d947af and 1ca9d6be). Every map mirrored, as before. Details:
postfix-rerun-2026-11-27.md (section F).

### 20S proteasome, EMPIAR-10025 subset

20 TIFF movies (K2 super-resolution, 0.6575 A/px, binned 2 in MotionCtf by the config: 1.315 A/px), 300 kV, 53 e/A^2,
gain reference; D7; diameter 150 A; model 3J9I.

| stage | seconds | result |
|---|---|---|
| MotionCtf (bin 2) | 55.5 | 20 micrographs |
| Pick | 8.3 | 14,084 picks |
| Extract (box 288, 1.315 A/px) | 14.5 | 14,084 |
| Class2D (K 50) | 374.5 | 50 classes, ~20 s per iteration |
| Select auto / rule | 1.5 / 0 | 10,486 / 9,495 particles (29 / 26 classes) |
| InitialModel D7 (auto / rule) | 24.5 / 23.4 | 5.83 A |
| Refine3D (auto / rule) | 49.6 / 47.6 | 3.10 / 3.03 A |
| CtfRefine (auto / rule) | 55.7 / 54.1 | |
| Refine3D (auto / rule) | 46.4 / 43.8 | 2.85 / 2.87 A (Nyquist 2.63 A) |
| job time / wall time | 799 / 970 | GPU-hours 0.22 |

Map-model FSC against 3J9I (both branches; hand right in all four maps):

| map | resolution (A) | FSC 0.5 map-model (A) | 8-5 A | 5-4 A | 4-3.5 A | 3.5-3.0 A |
|---|---|---|---|---|---|---|
| Refine3D auto | 3.10 | 3.302 | 0.792 | 0.799 | 0.684 | 0.449 |
| after CtfRefine, auto | 2.85 | 3.273 | 0.793 | 0.801 | 0.694 | 0.486 |
| Refine3D rule | 3.03 | 3.308 | 0.792 | 0.799 | 0.679 | 0.443 |
| after CtfRefine, rule | 2.87 | 3.274 | 0.794 | 0.800 | 0.690 | 0.485 |

The two selections give the same map. The T20S config's post steps were CtfRefine and Refine3D only (Polish was
added to the configs after this run). The final refinement's Next button was "extract again at the micrographs'
1.31 A/px", the particles' own pixel size (fixed in df0d2351); Polish was the second suggestion.

### Other picking arms on beta-gal: deposited picks and 2D template matching

One run (commit 8cc1ee4 + the omit-check fix; jobs inline in one process, as in one LSF job, with the GPU ledger on;
Select auto only). The arms share Import / MotionCtf; each goes through the same downstream steps.

- deposited: the RELION 5 tutorial's Refine3D job019 particles (4,452 coordinates). The convention search matched 0.817
  of them to our own blob candidates with the y axis flipped, 0.206 without (RELION's micrographs of TIFF movies are the
  y mirror of ours); 4,445 extracted.
- tm: TemplateMatch (fast mode, 21 s for 24 micrographs) with EMD-7770 (beta-gal from another deposition), hand
  flipped for our TIFF micrographs, low-passed to 6 A for the search, a 20 A sphere in the density left out of the
  template (automatic: x 3.8, y -21.7, z -36.3 A); 7,201 picks.

| arm (final map) | particles | resolution (A) | FSC 0.5 map-model (A) | 8-5 A | 5-4 A | 4-3.5 A | 3.5-3.0 A |
|---|---|---|---|---|---|---|---|
| default, Refine3D | 3,504 | 3.16 | 3.116 | 0.885 | 0.906 | 0.809 | 0.592 |
| default, after CtfRefine + Polish | 3,504 | 2.95 | 2.991 | 0.883 | 0.911 | 0.831 | 0.653 |
| deposited, Refine3D | 4,441 | 3.02 | 3.014 | 0.890 | 0.915 | 0.834 | 0.632 |
| deposited, after CtfRefine + Polish | 4,441 | 2.89 | 2.944 | 0.887 | 0.918 | 0.852 | 0.688 |
| tm, Reconstruct at the TM poses | 7,166 | 3.40 | 3.364 | 0.889 | 0.895 | 0.728 | 0.379 |
| tm, Refine3D | 7,166 | 2.90 | 2.963 | 0.898 | 0.927 | 0.866 | 0.699 |
| tm, after CtfRefine + Polish | 7,133 | 2.81 | 2.801 | 0.894 | 0.929 | 0.883 | 0.763 |
| RELION 5 tutorial after Polish (job029) | | 2.92 | 2.968 | 0.878 | 0.913 | 0.843 | 0.668 |

Template bias check (the TM reconstruction against the default arm's map, aligned onto it first, both low-passed to 6
A; inside the omitted sphere less 2.5 A vs the rest of the mask): the omitted density came back at 0.947 of the rest
(correlation inside 0.990, outside 0.988); the template itself 0.00 (control). The 6CVM model used for scoring comes
from the same deposition as the template (EMD-7770), so the map-model numbers of the tm arm are not independent of
the template below 6 A; the omit check and the gain past the 6 A search band (3.5-3.0 A band 0.763) are.

On this data set the template-matched particles gave the best map of every arm and of the RELION tutorial, and the
deposited particles beat the blob picks: picking, not the downstream chain, limits the default arm here (3,504
particles kept of 5,076 blob picks vs 7,133 template-matched).

### Live session, beta-gal (same 24 movies)

Movies copied into the session's folder at 6 per minute (`scripts/live_replay.py`), every stage on, default stage
settings; the same 24 movies as above.

| time from start | event |
|---|---|
| 35 s | Import, MotionCtf, Pick, Extract jobs running; each movie processed within the 10 s tick of its arrival |
| 245 s | last movie copied |
| 875 s | collection over (`end_after_s` 600: no new movie for 10 min) |
| 905 - 935 s | the 2D stage's one round (Class2D K 50 on 5,076 particles: the first round waits for 20,000, so on a small collection it runs only when the collection is over) |
| 935 s - 6 h | Select: "no class of round 1 passes (10 A or better, at least 0.5 %; best 11.4 A) - the next 2D round is looked at". No next round comes (the collection is over): ab initio and refinement never start, and no stage reports a stall |

The Live path did not produce a map on this data set. The batch chain on the same movies reached 2.97 A in 5.3 min.

Replay after the fixes (2026-11-12, work list items 2 and 11; one RTX PRO 4000 Blackwell, 24 GB, so the session's
jobs share one card; `scripts/e2e_bench.py live`, defaults except the symmetry):

| time from start | event |
|---|---|
| 260 s | last movie taken in |
| 453 s | the 2D stage's first round queued on all 5,076 particles: no particle extracted for 3 min (`first_after_s` 180, `min_first` 2,000) |
| 494 s | round 1 done; no class passes the rule (10 A; best 11.7 A); the card says the next round is looked at |
| 868 s | collection over (`end_after_s` 600) |
| 889 s | the select stage makes Select 007 waiting for a person's choice; the select and ab initio cards report a stall ("no class of 006 round 1 passes (...; best 11.7 A) - choose the classes to keep in 007"), recorded by the harness |
| 907 s | the class choice: 24 of 50 classes, 3,866 particles (stand-in: the classes whose particles the batch run's Select kept, matched by position) |
| 909 - 929 s | InitialModel D2 (3,863 after duplicates), 5.86 A; continuous Refine3D queued |
| 973 s | Refine3D out of GPU memory at 7.04 GiB (a third of the card: the session's share on one GPU) and failed; the stage waited for "the next selection" (fixed, see below) |
| 1,405 - 1,474 s | after the fix (dashboard restarted on the new code): Refine3D started again as itself with the whole card, 3.06 A in 69 s |

Map-model FSC against 6CVM (right hand): FSC 0.5 3.096 A, bands 8-5 / 5-4 / 4-3.5 / 3.5-3.0 A 0.886 / 0.908 /
0.818 / 0.607, against 3.118 A and 0.885 / 0.906 / 0.809 / 0.591 for the batch chain's first Refine3D (3,532
particles). Without the interruption the map would have come about 70 s after the failure, at ~1,050 s. The
432 s between the failure and the restart were spent diagnosing it; they are not part of the session's time.
The out-of-memory failure had two causes, both fixed in the same commit. Once the collection is over and no movie
job runs, 2D and 3D jobs of the session take the whole card (`livesession._movies_over`). A continuous refinement
on this machine that fails on a transient error (out of memory, a crash) is started again as itself, as on a
cluster lane. A failure after the collection that cannot be retried is reported as a stall.


### CB1-Gi complex, EMPIAR-10288 (cluster)

822 movies of the 2,756 (the movies recorded with the first of the deposition's two gain references, CountRef
00000), K2 counting, 0.86 A/px, 300 kV, 40 frames, 50 e/A^2; C1; diameter 100 A. One LSF job on the cluster's GPU
queue (one RTX 4500 Ada, 24 GB; commit cdba30b), jobs from the project queue on the node.

| stage | seconds | result |
|---|---|---|
| MotionCtf | 1,744 | 821 micrographs (1 movie of 19 frames left out as cut short) |
| Pick (blob 100 A) | 232 | 480,059 picks |
| Extract (box 360, 0.86 A/px) | 1,251 | 480,019 |
| Class2D (K 50) | 440 | |
| Select auto / rule | 11 / 1 | 380,504 / 417,971 particles |
| InitialModel C1 (auto / rule) | 397 / 421 | 5.84 A |
| Refine3D (auto / rule) | 1,441 / 1,591 | 3.56 / 3.69 A |
| CtfRefine (auto / rule) | 716 / 755 | |
| Refine3D (auto / rule) | 1,410 / 1,636 | 3.52 / 3.52 A |
| Polish (auto / rule) | failed | "The size of tensor a (30) must match the size of tensor b (40)" (fixed in 548621c) |
| job time / wall time | 12,053 / 12,595 | GPU-hours 3.34; project 156 GB, of which data/ 149 GB |

Two movies have 30 frames, the others 40. MotionCtf's cut-short check (a movie with < 80 % of the most frames seen so
far) admitted the two because they came first; Polish then failed on them in both branches, after 172 s. Polish now
leaves such micrographs out and names them (548621c).

Scoring: `denmod_eval.dock` does not place 6N4B in these maps (map-model FSC ~0); this was known (developer notes, Particle
sieve: FitModel docking was used for CB1 there). The maps were scored against the deposited map EMD-0339 (3.0 A from
all 2,756 movies) instead, aligned with both hands (`voltools.align_maps`):

| map | resolution (A) | FSC 0.5 vs EMD-0339, unmasked / in our mask (A) | hand |
|---|---|---|---|
| Refine3D after CtfRefine, auto | 3.52 | 4.55 / 4.07 | mirrored |
| Refine3D after CtfRefine, rule | 3.52 | 4.69 / 4.18 | right |


## Interventions, failures and slow stages (the work list)

Ranked by how often they stop an unattended run and by how much they cost when they do.

1. **2D class selection (every data set).** Select's default mode waits for a person's choice. The two automatic stand-ins
   disagree on small sets: on T20S both gave the same map; on beta-gal the Live rule kept 2 of 20 classes and the
   ab initio failed. The rule's absolute 10 A threshold does not fit a small first round (class resolutions of a
   5,000-particle Class2D are 11-12 A). Work: a selection rule relative to the run (e.g. classes near the best
   class's resolution), and evidence that it matches users' choices before it becomes a default.
2. **InitialModel with fewer than 3 classes fails at run time**, after it was queued (the Select it reads may still
   be waiting when it is made, so make() cannot refuse it). Fixed (2026-11-12): refused when made
   (`jobs.check_start_classes`, `abinitio.MIN_START_CLASSES` 3) with what to choose (3 classes showing different
   views, or start particles); a Select still waiting is checked when the job runs, before anything is loaded. In
   Live the ab initio stage turns the refusal into a Select waiting for a person's choice, and its card reports a stall.
3. **Symmetry (every data set).** Stated by the person running the job, by design (never detected); the run cannot proceed without it in
   the ab initio stage. Work: make the form and the Live card ask for it explicitly rather than run C1 silently.
4. **Particle diameter (every data set).** Pick waits for it. The sample record (`sample.py`) supplies it when filled.
5. **Hand (1 of 2 beta-gal runs mirrored).** The ab initio hand is arbitrary; nothing in the chain flags a mirrored
   map. Work: when the sample record names a PDB / AlphaFold model, a docking check of both hands after the first
   refinement (FitModel already scores both).
6. **Next-step suggestions pointed the wrong way (fixed, df0d2351).** The InitialModel's Next button was "extract
   again" instead of Refine3D (its working box's Nyquist was read as the particles'), and a refinement at the
   micrographs' pixel size was told to extract again at that same pixel size. During the runs the first Refine3D's
   Next button was therefore "extract again" on both sets (CtfRefine second). With the fix, on the same projects, the
   InitialModel's Next button is Refine3D and the T20S refinements offer Polish first.
7. **Acquisition values (every data set).** Pixel size, kV, Cs, dose are inputs; super-resolution movies need bin 2
   given by hand (T20S). `empiar.form_defaults` fills them for a DownloadEMPIAR job, not for movies already on disk.
8. **Slow stage: Class2D on T20S** (374 s of 799 s of job time, 47 %; ~20 s per iteration on 14k particles of box
   288). Every other stage of both sets took under 1 min.
9. **Disk.** Each Refine3D writes ~9 full-box float32 maps (half maps, unfiltered / masked / sharpened, mask, local
   resolution): 3.1 GB per refinement at box 450. Three refinements of 24 movies took 9.4 GB of 13.6 GB project size
   (data/ 4.2 GB).
10. **Warnings that do not inform.** Every InitialModel warns "100 % of the cones reach Nyquist" (its working box is
    Nyquist-limited by design); the T20S Refine3D warned that the corrected FSC rises past the crossing.

11. **Live: a small collection never gets a map.** The 2D stage's first round waits for 20,000 particles, so a
    5,000-particle collection is classified once, after the 10-minute end-of-collection wait; the select rule
    (10 A) then keeps no class (best 11.4 A) and waits for "the next 2D round", which cannot come. No stall is
    reported (the card's reason reads as normal waiting). Work: after the collection is over, a select stage with
    nothing passing should say so as a stall and offer the best classes; the rule should be relative (item 1).
    Fixed (2026-11-12, replay above):
    - The first 2D round also starts on what there is once the extraction has paused for 3 min with at least 2,000
      particles (453 s instead of 905 s).
    - A rule keeping fewer classes than ab initio needs in the last round there will be makes a Select waiting for
      a person's choice, with the reason on the card and a stall in `livesession.status()`. The rule is not
      loosened and nothing is chosen automatically.
    - Every stage that cannot progress reports a stall: a final selection below `min_final`, ab initio or refine
      failed on the last selection, no particle extracted at the end. Later stages name the stalled stage.
    - `min_final` (ab initio and refine at the end of a collection) is 2,000 instead of 5,000.
    - On one GPU, 3D jobs take the whole card after the collection, and a continuous refinement failing out of
      memory is started again.
    The relative rule (item 1) is still open.
12. **Picking limits the default chain on beta-gal.** Same downstream steps: blob picks 3,504 particles, map-model
    3.5-3.0 A 0.653; the authors' picks 0.688; 2D template matching 0.763. Work: a template-matching or learned-picker
    second pass once a first map exists (both job types exist; the chain does not suggest them).
13. **Polish failed on mixed frame counts (fixed, 548621c)**; MotionCtf's cut-short check depends on the order movies
    arrive in (the first movies set "the most frames seen").
14. **Long stages on 820 movies (CB1, RTX 4500 Ada):** MotionCtf 2.1 s per movie (29 min), Extract of 480,000
    particles 21 min, each Refine3D on 360,000-400,000 particles 24-27 min, CtfRefine 12 min; 3.5 h for the chain, two
    branches. Disk 156 GB (data/ 149 GB) for 821 K2 movies.
15. **Scoring CB1 by model docking fails** (`denmod_eval.dock`); the harness scores against the deposited map instead
    when the entry names one.

## Running the EMPIAR panel (the cluster, one LSF job)

`scripts/e2e_bench.py panel panel.json --out-dir DIR --inline --purge --arms all` runs every entry in turn in one
process (jobs inline, `CELERIS_GPU_LOCKS` off unless set, scoring in-process); a resubmitted job skips entries whose
result is complete. Run `prepare panel.json --panel --model-dir DIR` on a machine with internet first (models, maps,
templates; it also checks movies, gain and pick files). Each panel.json entry needs:

- `name`, `movies` (glob; relative paths start at panel.json's folder), `gain` (if any), acquisition `apix`, `kv`,
  `cs_mm`, `dose_total` (and `bin` 2 for super-resolution movies, `flip_y` if known), `frames` (checked only), `sym`
  (the authors' point group: stated, never detected);
- `diameter_a`, or a `model` to measure it from;
- for scoring: `model` (PDB id; docking can fail, as for CB1) and / or `map` (EMDB id: FSC against the deposited map);
- for the deposited arm: `deposited_picks` {`path`: RELION .star or cryoSPARC .cs with micrograph names matching the
  movies; `apix` of the coordinates if the file does not say; `flip_y` only if known - otherwise it is decided by
  matching};
- for the tm arm: `template` {`emdb` of ANOTHER entry or a homolog (never the entry's own map), `res_a` (search
  resolution, e.g. 6), optional `omit_sphere` [x, y, z, r] A in the template's frame (default: a 20 A sphere in the
  density), `flip_hand` (default false: the template's hand is kept, since a map at TemplateMatch poses takes the template's
  hand whatever the micrographs' orientation; true mirrors it first)}.

Key names other tools use (`movie_glob`, `pixel_size`, `voltage`, `cs`, `dose`, `symmetry`, `pdb`, `emdb`, `picks`)
are mapped (`normalise`). From CB1, a 100-movie K2 entry needs about 25 min of GPU time per branch and ~20 GB of disk
before `--purge`.

## Reproduce

```bash
python scripts/e2e_bench.py run scripts/e2e_configs/betagal.json --root runs/betagal --out runs/betagal.json
python scripts/e2e_bench.py score scripts/e2e_configs/betagal.json --root runs/betagal --jobs 9 11 --out s.json
python scripts/e2e_bench.py live scripts/e2e_configs/betagal.json --root runs/betagal_live --out runs/live.json
python scripts/e2e_bench.py report runs/*.json
```

Result files: `runs/*.json` (+ `.scores.json`) in each machine's benchmark folder.
