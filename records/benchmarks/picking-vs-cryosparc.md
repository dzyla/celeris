# Picking against cryoSPARC's Blob / Template Picker and Topaz

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Question (2026-11-19): on every set of the picking panel (docs/picking-benchmark.md),
what share of the reference particles does each picker recover after one fixed 2D classification and one fixed class
selection, at the same precision? A measurement: no Celeris default is changed in this phase.

Code: `scripts/picking/h2h.py` (setup, Celeris arms, external picks, the 2D chain, scores; usage in its docstring).
Records `records/data/picking-vs-cryosparc-first-pass.json` and
`records/data/picking-vs-cryosparc.json` (see Results; no paths: `scripts/public_record.public_arguments`,
cases by ID). This protocol was committed before any run (commit named in the Results section).

## Cases

The picking panel's sets that still have full-size micrographs and a reference particle set. The case -> data set
mapping is private (the work directory's `private/cases.json` on the compute host), never in the repository.

| case | role | micrographs (scored = odd) | reference particles | diameter (A) |
|---|---|---|---|---|
| pk_d1 | development | 84 (42) | curated set (manual + 2D) | 180 |
| pk_d2 | development | 29 (14) | curated set (manual + 2D) | 150 |
| pk_d3 | development | 100 (50) | an in-house refinement's particles | 150 |
| pk_h1 | held out, seen | 24 (12) | a refined set (picked by another learned picker + 2D) | 150 |
| pk_h2 | held out, seen | 300 (150) | curated set (manual + 2D) | 150 |
| pk_h3 | held out, seen | 295 (147) | curated set (manual + 2D) | 100 |
| pk_h4 | held out, seen | 300 (150) | the same refinement as pk_d3 (same sample, other micrographs) | 150 |

Not run: the panel's dense D7 tuning set (its full-size micrographs are gone; only the 4 A/px copies remain) and the
in-house C3 set (no reliable reference: the panel scores it downstream only).

Development vs held out. `git log -S '<accession or set label>'` over celeris/picking.py, deeppick.py, picknet.py,
regions.py, pipeline.py, tm2d.py (2026-11-19, the labels in the private mapping):
- pk_d1, pk_d2, pk_d3 (and the D7 set): the tuning sets of every Celeris picking default (blob shape vote, BLOB_FDR,
  BLOB_KEEP, LoG range, DeepPick thresholds and multiscale, the region map's weights); in the shipped DeepPick
  general model's training data.
- pk_h1-h4: never used to choose a setting by the picking benchmark's protocol, but not blind. Their numbers sit in the
  comments of the commits that set BLOB_FDR 0.75 (2d6cc162: the held-out recall was reported beside the choice),
  BLOB_KEEP 4 (5c5323fc; 2a4aa9d2 kept 4 over 6 "on the held-out mean"), the empty-micrograph warning (66c06e70) and
  DeepPick's multiscale score (dbd1fd76; picknet.py reports held-out AP). pk_h1's protein is in DeepPick's training data
  (pk_d1); pk_h4's sample is (pk_d3, other micrographs). DeepPick general is fully held out on pk_h2 and pk_h3 only.
- Template picking (Pick `templates`) has no setting chosen on any of these sets.

## Protocol (fixed before any run)

Micrographs: each set's motion-corrected, CTF-fitted micrographs as the panel holds them (`sets/<set>/mics.csv`: path,
pixel size, defocus U / V / angle), the same files for every picker. Even-index micrographs = the user's first look
(templates and the retraining selection are made there); odd-index micrographs = scored. Every number below is on the
odd half.

Pickers (each on the odd micrographs, same diameter d = the set's diameter):
1. **C-blob**: Celeris Pick, blob_shape auto, every other setting at its default.
2. **C-tmpl**: Celeris Pick with `template_file` = the template stack T (below), defaults otherwise.
3. **DP-gen**: Celeris DeepPick, no positives (the shipped general model), defaults.
4. **DP-rt**: DeepPick retrained once from a 2D selection (the panel's route from 2D, made label-free): DP-gen on the
   even micrographs -> the chain below (Extract, Class2D, the rule) -> DeepPick with that Select as positives (the
   "Retrain picker from this selection" route; its rejected classes are the negatives; defaults) -> a DeepPick job on
   the odd micrographs with `network` = that job (picks untrained, its own threshold).
5. **Topaz-pre**: Topaz pretrained `resnet16_u64` (scripts/picking/run_topaz.py: preprocess to ~8 A/px, extract radius
   0.5 d; kept at score >= 0), as in the panel.
6. **CS-blob**: cryoSPARC v5.0.6 Blob Picker, min / max diameter 0.8 d / 1.2 d (circular blobs), defaults otherwise
   (lowpass 20 A, min separation 1.0 x min diameter, at most 4000 local maxima).
7. **CS-tmpl**: cryoSPARC Template Picker, particle diameter d, templates = T (Import Templates), defaults otherwise
   (lowpass 20 A, 5 deg, CTF-filtered templates, min separation 0.5 d).
cryoSPARC: its own project and workspace on the workstation that holds cryoSPARC; Import Micrographs (the same files,
pixel size, kV, Cs, amplitude contrast) -> Patch CTF Estimation (defaults; a user's route, used by the pickers'
CTF filtering only) -> the pickers -> Inspect Picks run non-interactively (`auto_thresholds`) with the thresholds the
interactive job opens with (cryoSPARC 5.0.6 inspect_picks: NCC >= 0, local power within the 1-99 % range extended 2x:
nearly every pick kept). Each job on one idle RTX PRO 4000 Blackwell named explicitly.

Template stack T (identical for C-tmpl and CS-tmpl): the C-blob picks of the even micrographs -> the chain below -> the
classes the rule keeps, the 10 most populated, their Celeris class averages (white protein) as one .mrcs at the class
pixel size.

Operating points (the same two for every picker):
- **own**: the picker's own default output (Celeris: its automatic threshold; Topaz: score >= 0; cryoSPARC: Inspect
  Picks as above). cryoSPARC has no automatic threshold, so its own point keeps nearly every local maximum; that is
  its default, and it is reported as such.
- **2x**: each picker's best-scored picks, pooled over the odd micrographs, cut at 2 x the reference count (or all its
  candidates if fewer). An evaluation device (it uses the reference count), equal for every picker; the picking panel
  found 2D separating junk well up to 2 - 6 x the truth.

Chain (identical for every pick set): a Pick job holding the picks (external picks imported as candidates with their
scores) -> Extract (box = `suggest_box(max(1.95 d, d + 120 A))` at the micrograph pixel, Fourier-cropped to ~1.6 A/px:
scripts/picking/downstream.py's rule, so the same box and binning for every arm of a set) -> Class2D, K 50, defaults
(seed, `min_per_class` as shipped; the effective K is recorded) -> the selection rule.

Selection rule (fixed; docs/benchmark-vs-cryosparc.md has no written "Select 2D by the same rule", so the EMPIAR
panel's rule is used, `panel_run.SELECT_STEPS` / `MIN_SHARE`): keep the classes whose Celeris class resolution is <= 10 A
and that hold >= 0.5 % of the particles; when fewer than 3 classes pass, 15 A, then 20 A. Reported beside it, not used
to select: the oracle (classes with >= 50 % of their particles on reference particles; the panel's downstream rule).

Scores (match: greedy one-to-one within 0.25 d, `pb.match_ranked`):
- recall before 2D = reference particles matched by the picks at the operating point / all reference particles;
- recall after 2D = matched by the particles the rule keeps; precision after 2D = share of the kept particles that match;
- picks per micrograph (operating point), and time per micrograph: the picker job's own run time / micrographs
  (Celeris job seconds; cryoSPARC `started_at` -> `completed_at`; Topaz preprocess + extract wall time), on one idle
  RTX PRO 4000 Blackwell; DP-rt's training time given separately;
- pick-level curve: recall vs precision over the picker's score threshold, all candidates pooled (AP, recall at
  precision 0.5 / 0.6 / 0.7 / 0.8);
- after-2D curve: the classes in the rule's order (class resolution, best first; ties by size), recall vs precision as
  classes are added; recall at the same precision = the largest recall at precision >= P, read at P = CS-blob's and
  CS-tmpl's rule precision on that set (the W5 target), and at 0.5 / 0.6 / 0.7 / 0.8.

Reading rule: Celeris is behind where its recall after 2D at CS-blob's (or CS-tmpl's) precision is lower by more than
0.02 on a set (Class2D seeds move recall by ~0.01 - 0.03 on these sets: docs/picking-benchmark.md). One seed per arm;
differences below 0.03 are not called.

## Results (2026-11-19; protocol commit be727858, harness 4237beb9, celeris/ as main eb3f6fee)

**cryoSPARC arms not run.** cryosparc-tools 5.0.3 on the cryoSPARC workstation has no saved session ("authentication
not provided or expired"). Needed: `python -m cryosparc.tools
login` (master http://localhost:61000) as the workstation user, or CRYOSPARC_EMAIL / CRYOSPARC_PASSWORD in the run's
environment. Then per set `h2h.py cryosparc SET --mode blob|tmpl --gpu 0 --project-dir <own dir>`, `h2h.py external SET
csblob|cstmpl <particles.cs> --mics-cs <inspected.cs> --seconds S`, `h2h.py chain SET csblob OP` and `h2h.py chain SET cstmpl OP`, `h2h.py report`
(the cryoSPARC path of the harness is written against the 5.0.6 job specs but has not run). The W5 comparison
("recall >= cryoSPARC's at the same 2D-selected precision") is therefore open; what follows is the Celeris arms and
Topaz pretrained through the same chain.

Record `records/data/picking-vs-cryosparc-first-pass.json` (this run, with pk_h3 at the wrong pixel; the
later `records/data/picking-vs-cryosparc.json` holds the same Celeris and Topaz values for the other six
sets, pk_h3 re-run at the correct pixel and the cryoSPARC arms; every arm: pick-level AP and curve, both
operating points' before / after / oracle numbers, the after-2D curve, times). Columns: picks per scored micrograph at
the operating point; recall before 2D; recall and precision after the rule; after-2D recall at precision 0.5 / 0.6 /
0.7 (largest recall over class prefixes in the rule's order with at least that precision); pick-level AP; seconds per
micrograph (Celeris: the picker's whole process incl. imports and CUDA start; Topaz: preprocess + extract on another
host). Own operating point; the 2x rows are in the record.

| case | arm | picks / mic | R before | R after | P after | R at P .5 / .6 / .7 | AP | s / mic |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| pk_d1 | C-blob | 817 | .79 | .11 | .85 | .77 / .77 / .74 | .58 | 0.41 |
| | C-tmpl | 1144 | .90 | .27 | .90 | .88 / .87 / .86 | .64 | 0.34 |
| | DP-gen | 715 | .87 | .27 | .90 | .85 / .85 / .85 | .78 | 0.29 |
| | DP-rt | 504 | .63 | .06 | .79 | .63 / .63 / .63 | .68 | 0.20 (+70 s training) |
| | Topaz-pre | 764 | .73 | .10 | .84 | .70 / .70 / .68 | .56 | 0.76 |
| pk_d2 | C-blob | 302 | .66 | .66 | .41 | .54 / .47 / .42 | .52 | 0.59 |
| | C-tmpl | 566 | .81 | .78 | .28 | .15 / .15 / .15 | .51 | 0.66 |
| | DP-gen | 430 | .82 | .79 | .37 | .61 / .51 / .46 | .66 | 0.37 |
| | DP-rt | 660 | .85 | .81 | .26 | .49 / .47 / .18 | .58 | 0.30 (+63 s) |
| | Topaz-pre | 161 | .37 | .36 | .47 | .35 / .30 / 0 | .31 | 0.73 |
| pk_d3 | C-blob | 135 | .80 | .80 | .28 | .20 / .20 / .20 | .49 | 0.20 |
| | C-tmpl | 247 | .87 | .82 | .16 | .14 / .14 / .14 | .30 | 0.21 |
| | DP-gen | 138 | .89 | .86 | .35 | .43 / .43 / .13 | .64 | 0.13 |
| | DP-rt | 211 | .89 | .87 | .20 | .22 / .22 / .22 | .57 | 0.10 (+66 s) |
| | Topaz-pre | 84 | .70 | .65 | .43 | .51 / .11 / .11 | .51 | 0.27 |
| pk_h1 | C-blob | 287 | .79 | .58 | .67 | .79 / .66 / .58 | .59 | 1.03 |
| | C-tmpl | 233 | .71 | .67 | .74 | .71 / .71 / .67 | .66 | 1.28 |
| | DP-gen | 345 | .94 | .42 | .67 | .94 / .84 / .37 | .76 | 1.57 |
| | DP-rt | 318 | .84 | .72 | .68 | .84 / .75 / .41 | .68 | 0.79 (+33 s) |
| | Topaz-pre | 347 | .68 | .23 | .59 | .41 / .18 / .09 | .48 | 1.24 |
| pk_h2 | C-blob | 507 | .90 | .82 | .72 | .83 / .83 / .82 | .42 | 0.21 |
| | C-tmpl | 700 | .94 | .89 | .73 | .90 / .89 / .89 | .53 | 0.17 |
| | DP-gen | 266 | .93 | .86 | .55 | .91 / .85 / .78 | .70 | 0.19 |
| | DP-rt | 378 | .95 | .89 | .60 | .89 / .88 / .84 | .77 | 0.12 (+82 s) |
| | Topaz-pre | 268 | .84 | .82 | .49 | .79 / .67 / .07 | .56 | 0.61 |
| pk_h3 | C-blob | 190 | .81 | .79 | .23 | .44 / .25 / 0 | .37 | 0.18 |
| | C-tmpl | 313 | .81 | .79 | .14 | .40 / .15 / .15 | .35 | 0.19 |
| | DP-gen | 110 | .66 | .64 | .33 | 0 / 0 / 0 | .28 | 0.15 |
| | DP-rt | 170 | .80 | .78 | .26 | .17 / .09 / .09 | .51 | 0.11 (+80 s) |
| | Topaz-pre | 78 | .62 | .59 | .45 | .07 / .06 / 0 | .44 | 0.39 |
| pk_h4 | C-blob | 139 | .77 | .48 | .75 | .48 / .48 / .48 | .47 | 0.09 |
| | C-tmpl | 238 | .89 | .56 | .68 | .56 / .56 / .40 | .36 | 0.09 |
| | DP-gen | 117 | .87 | .78 | .37 | .51 / .42 / .42 | .63 | 0.09 |
| | DP-rt | 209 | .88 | .49 | .76 | .49 / .49 / .49 | .30 | 0.07 (+71 s) |
| | Topaz-pre | 78 | .68 | .25 | .63 | .51 / .25 / 0 | .53 | 0.23 |

Reference particles are curated or refined subsets (precision is a lower bound; no arm reaches 0.8 after 2D on most
sets). Oracle (truth-judged classes) recall / precision, own point, best Celeris arm vs Topaz-pre: pk_d1 .86 / .83
(C-tmpl) vs .67 / .76; pk_d2 .48 / .74 (C-blob) vs .25 / .67; pk_d3 .75 / .67 (DP-gen) vs .53 / .64; pk_h1 .74 / .70
(DP-gen) vs .39 / .59; pk_h2 .89 / .77 (C-tmpl) vs .77 / .65; pk_h3 .53 / .66 (C-blob) vs .36 / .62; pk_h4 .72 / .71
(DP-rt) vs .57 / .71.

### Reading

- **Topaz pretrained**: below the best Celeris arm on every set by recall before 2D (.11 - .48) and by oracle recall at
  equal or higher precision; by after-2D recall at precision 0.6 on every set at the own point, and at the 2x point
  on all but pk_d3 (Topaz .34 vs DP-gen .22).
- **The selection rule is the noisiest step** and it is not a user's choice: on pk_d1 (dense, 180 A) it keeps 3 - 9
  classes at 10 A (recall after .06 - .33 while the oracle keeps .61 - .86); on pk_h3 (100 A) it keeps 41 - 50 of ~50
  classes at 15 A (no selection: precision after = before); on pk_d2 / pk_d3 it relaxes to 20 A and keeps 15 - 40.
  The after-2D curve (classes by class resolution) and the oracle are the stable comparisons; a cryoSPARC arm through
  the same rule inherits the same noise, so the W5 reading should use the curve at cryoSPARC's precision.
- **No Celeris arm is best everywhere.** By after-2D recall at P 0.6: C-tmpl on pk_d1 / pk_h2, DP-gen on pk_d2 /
  pk_d3 / pk_h1, C-blob (own) / C-tmpl (2x) on pk_h3, C-tmpl on pk_h4. DP-gen has the highest pick AP on 5 of 7 sets
  but fails on pk_h3 (100 A particle, AP .28; known from the panel).
- **DP-rt (label-free retrain from the rule's selection)** gains AP over DP-gen on pk_h2 (.70 -> .77) and pk_h3 (.28
  -> .51) and loses on the other five, most on pk_h4 (.63 -> .30) and pk_d1 (.78 -> .68): its positives are the rule's
  classes, which on pk_h4 / pk_h3 / pk_h2 hold 35 / 46 / 32 classes including junk, and on pk_d1 only 5 classes (4,062
  of the even half's picks). The panel's retrain gain (docs/picking-benchmark.md) used truth-judged classes.
- **C-tmpl** depends on T, which comes from the same rule: pk_d1 got 3 templates (only 3 classes passed 10 A), pk_h3's
  ten came from 50 of 50 classes passing 15 A (junk among them). Where T was clean (pk_h1, pk_h2) it is the best or
  near-best arm.
- **Small particle (pk_h3)**: every arm stays at precision <= .45 after 2D; at P 0.6 the best recall is .39 (C-tmpl
  2x). This is the set most likely to be behind a cryoSPARC template pick; not measured.
- Times: every Celeris picker 0.07 - 1.6 s per micrograph including process start (12 - 31 s per job), the small sets'
  times are the start-up; DP-rt adds 33 - 82 s of training on the even half. Topaz-pre 0.23 - 1.24 s per micrograph
  (other host).

Not done: cryoSPARC arms (login); one seed per arm; the panel's dense D7 set (micrographs gone) and the in-house C3
set (no reference).

**Correction (2026-11-19, picking-vs-topaz-3d.md).** pk_h3's micrographs are at 1.345 A/px (the public entry's aligned
micrographs); the panel's set carries 0.673 A/px, the super-resolution movie pixel, and CTF values fitted at it. Match
radius and coordinates scale together, so the recall / precision geometry above holds, but every setting tied to the
physical pixel ran at the wrong scale on pk_h3 (the blob picker's binning and CTF phase flip, the region map, Topaz's
downsampling, Extract's box and Class2D's class resolutions and therefore the selection rule). The pk_h3 rows are to be
re-run on the corrected set before they are used.

### pk_h3 re-run at the correct pixel (2026-11-19)

The panel set now holds the corrected values (micrographs 1.345 A/px, d 199.85 A, coordinates scaled, CTF fitted by
Celeris; the old set is archived beside it). Same protocol and code; Topaz pretrained re-run on the corrected set (its
downsampling S 6 instead of 12). These rows replace the pk_h3 rows of the table above (old values in brackets).

| arm | picks / mic | R before | R after | P after | rule classes (limit) | oracle R / P | R at P .5 / .6 / .7 | AP | s / mic |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| C-blob | 189 (190) | .81 (.81) | .00 (.79) | .00 (.23) | 0 at 20 A (50 at 15) | .48 / .68 (.53 / .66) | .26 / .26 / .22 (.44 / .25 / 0) | .37 (.37) | 0.18 |
| C-tmpl | not runnable (313) | | | | the rule keeps no class of the even half's C-blob 2D, so there is no template stack | | | | |
| DP-gen | 110 (110) | .66 (.66) | .04 (.64) | .34 (.33) | 1 at 20 A (48 at 15) | .32 / .61 (.37 / .57) | 0 / 0 / 0 (0 / 0 / 0) | .27 (.28) | 0.22 |
| DP-rt | not runnable (170) | | | | the rule keeps no class of the even half's DP-gen 2D, so there are no positives | | | | |
| Topaz-pre | 123 (78) | .79 (.62) | .00 (.59) | .00 (.45) | 0 at 20 A (41 at 15) | .36 / .62 (.36 / .62) | 0 / 0 / 0 (.07 / .06 / 0) | .44 (.44) | 0.89 |

- The pick-level numbers of the Celeris arms are unchanged (blob AP .37, DP-gen .27 - .28): both work in pixels per
  diameter, and the blob's shape vote (disk 0.4) and its threshold did not move. Topaz pretrained keeps more picks at
  the tutorial-like pixel (123 vs 78 per micrograph, recall .79 vs .62) at the same AP.
- What changed is the 2D step: Class2D's class resolutions are now 18 - 21 A (at the wrong pixel most read <= 15 "A",
  half their true value), so the panel's rule (<= 10 / 15 / 20 A) keeps 0 - 10 classes and recall after 2D falls to .00 - .05 for every
  picker. The rule cannot select on this set; the oracle (C-blob .48 - .57, DP-gen .31 - .32, Topaz .34 - .36 recall at
  precision .61 - .69) and the after-2D curve are the comparisons that remain. C-tmpl and DP-rt cannot be made by this
  protocol here (both take their input from the rule's classes on the even half).
- Readings above that cite pk_h3 (the rule keeping 41 - 50 classes, C-tmpl / DP-rt gains there, the small-particle
  paragraph) describe the wrong-pixel run and are superseded by this section; the 3D comparison drops pk_h3 until a
  model matching this data exists (picking-vs-topaz-3d.md).

### 10345 at the true pixel: published-pickers and trained rows (2026-11-19)

Re-measured on the corrected set with the original procedures (old -> new AP / recall at 1 x / kept):
- Topaz pretrained (`run_topaz.py pretrained`, ~8 A/px: S 6 instead of 12): .436 / .520 / 1.5x R .62 P .42 -> .438 / .536
  / 2.3x R .79 P .34.
- DeepPick general through the job (multiscale, region filter; the h2h DP-gen arm): .276 / .423 / 2.1x R .66 P .32 ->
  .274 / .422 / 2.1x R .66 P .32.
- DeepPick trained on 1,000 picks (`pn.fine_tune(None)`, seed 0, the logs/nov4 `job1000` driver): .716 (.714 by that
  driver) / .724 / 2.6x R .91 P .35 -> .729 / .727 / 2.8x R .92 P .33.
- Topaz trained on 1,000 picks (`run_topaz.py train --picks 1000`): .64 -> .67 (.666).
- Multiscale vs one scale of the general model (validate_nf.py): one scale .259 -> .257, multiscale .253 -> .273, so the
  held-out delta on 10345 is +.016 (was -.006; picknet.py / deeppick.py / wiki updated).
- Region map held out (regions_heldout.py): truth kept 100 % (unchanged), picks removed at P(ice) 0.05 0.2 % -> 0.0 %.
- CryoTransformer, CryoSegNet and crYOLO were not re-run: their drivers ran on the A100 cluster (<host>), which this
  session cannot reach (no key for the account), and none of them takes the pixel size -
  CryoTransformer and CryoSegNet read the image only, crYOLO its box in pixels (148.6 px either way: 100 / 0.673 and
  199.85 / 1.345). Their 10345 cells (.193 / .165 / .303) are kept on that ground; unverified until the drivers can be read.
- The A100 time row for 10345 (Topaz 1.22 s per micrograph) was measured at S 12 and is not re-measured (Topaz now
  works on 4 x the pixels).

Pending (second pass, scale-dependent 10345 rows still from the wrong pixel in docs/picking-benchmark.md): the downstream
table (Extract at 1.6 A/px, Class2D, maps), the LoG table, the excess-rule table, the BLOB_KEEP 3 - 8 tables, the
autoselect split tables, the BLOB_FDR 0.5 / 0.75 sentence, the trained-picker experiment tables (pu / self / arch / ens /
tta / dn, all levels), the published pickers' time row, wiki deeppick.md's autoselect agreement (0.54 on 10345), and
regions.py's old-weights figure (37 % at 0.1, a retired network: not re-runnable).

Second pass done 2026-11-25 by removal, not re-measurement: the listed scale-dependent 10345 rows, columns and
sentences are dropped from docs/picking-benchmark.md (aggregates recomputed without 10345 where the tables give the
per-set values; the autoselect split's held-out F1 means could not be, so that table keeps its tuning columns only)
and from wiki deeppick.md; benchmarks.html's "100 A particle" corrected. regions.py's comment keeps the retired
network's figure. A re-run at 1.345 A/px would restore them.

**Verified (2026-11-19, the drivers on the A100 cluster, picker_bench/scripts):** `ct_run.py` (CryoTransformer: its
predict.py on the MRC via denoise_micrographs.denoise, no pixel size anywhere in the driver or the denoiser) and
`cs_run.py` (CryoSegNet: denoise, resize to 1,024 x 1,024, SAM; no pixel size in config.py or utils/denoise.py) return
pixel coordinates, converted to A by the set's pixel together with the reference (`ext_run.arm`), so their scores are
the same at either pixel; crYOLO (`ext_run.cryolo`): box = round(diameter / pixel) = round(100 / 0.673) = 149 = round(
199.85 / 1.345), low-pass 0.1 absolute, the general model on its own resizing - the same run. Their 10345 cells
(.193 / .165 / .303) stand; no rerun needed. Topaz in that driver: S = round(8 / pixel), 12 at the wrong pixel, 6 now:
re-measured above (.436 -> .438).

## cryoSPARC arms (2026-11-19; harness commits 05f1d4d7 - this one)

cryoSPARC v5.0.6 through cryosparc-tools 5.0.3, a project of its own on the same workstation. Per set: Import
Micrographs (the panel's files, pixel, kV, Cs) -> Patch CTF -> Blob Picker (0.8 / 1.2 d) and Template Picker (the same
10-class stack T as C-tmpl) -> Inspect Picks run non-interactively at the threshold it opens with (NCC > 0) -> the same
chain as every Celeris arm. Each GPU job started only on an RTX PRO 4000 Blackwell with no other process on it (the
harness waits; recorded per job). Changes made while running, none touching a pick: Inspect Picks has no
`auto_thresholds` parameter in 5.0.6 (a given `ncc_score_thresh` makes it non-interactive) and, being interactive, is
queued without a lane. pk_h3 is the corrected set (1.345 A/px); it has no template stack (the rule kept no class on the
even half), so no CS-tmpl there, as no C-tmpl. Two probe Inspect Picks jobs (never queued) remain in the project.

Picks per micrograph (own point, after Inspect Picks) and picker time per micrograph (job record): CS-blob pk_d1 1148 /
0.50 s, pk_d2 690 / 1.43 s, pk_d3 287 / 0.36 s, pk_h1 352 / 1.81 s, pk_h2 748 / 0.38 s, pk_h3 456 / 0.42 s, pk_h4 290 /
0.24 s; CS-tmpl 1388 / 0.70, 1252 / 1.61, 825 / 0.44, 744 / 1.62, 1272 / 0.71, -, 834 / 0.39 s. Patch CTF (not counted
in the picker time, as Celeris's CTF is not): 30 - 413 s per set. Inspect Picks kept 97 - 100 % of the picks.

### Recall after 2D at cryoSPARC's precision (the W5 target)

For each cryoSPARC arm: its recall / precision after the rule; then the best Celeris arm's recall at that precision
(largest recall over class prefixes in class-resolution order with precision >= it), and the like-for-like Celeris
picker (C-blob for CS-blob, C-tmpl for CS-tmpl). Own operating point first, the 2x matched count second.

| case | CS-blob R / P | best Celeris (arm) | C-blob | CS-tmpl R / P | best Celeris (arm) | C-tmpl |
|---|--:|--:|--:|--:|--:|--:|
| pk_d1 | .695 / .631 | .866 (tmpl) | .761 | .861 / .717 | .861 (tmpl) | .861 |
| pk_d2 | .602 / .175 | .850 (dprt) | .662 | .893 / .153 | **.850** (dprt) | **.813** |
| pk_d3 | .344 / .076 | .893 (dpgen) | .803 | .910 / .053 | .893 (dpgen) | **.873** |
| pk_h1 | .630 / .688 | .701 (tmpl) | **.578** | .207 / .534 | .904 (dpgen) | .712 |
| pk_h2 | .684 / .676 | .889 (tmpl) | .824 | .837 / .608 | .889 (tmpl) | .889 |
| pk_h3 | .002 / .018 | .804 (blob) | .804 | - | - | - |
| pk_h4 | .233 / .418 | .689 (dpgen) | .481 | .307 / .366 | .779 (dpgen) | .640 |
| 2x: pk_d1 | .698 / .706 | .842 (dpgen) | .771 | .159 / .827 | .608 (dpgen) | .327 |
| 2x: pk_d2 | .458 / .269 | .798 (dpgen) | .720 | .825 / .476 | **.668** (dpgen) | **.386** |
| 2x: pk_d3 | .189 / .134 | .847 (dpgen) | .707 | .766 / .402 | .847 (dpgen) | **.369** |
| 2x: pk_h1 | .543 / .694 | **.209** (dpgen) | **.157** | .430 / .602 | .838 (blob) | .589 |
| 2x: pk_h2 | .777 / .568 | .900 (dprt) | .799 | .853 / .494 | .919 (dpgen) | .889 |
| 2x: pk_h3 | .015 / .028 | .707 (blob) | .707 | - | - | - |
| 2x: pk_h4 | .324 / .183 | .845 (dpgen) | .691 | .476 / .705 | **.300** (tmpl) | **.300** |

Bold: Celeris lower by more than .02 (the reading rule above).

### Verdict

- **Own operating point** (each program as it picks by default): the best Celeris picker reaches cryoSPARC's Blob
  Picker's recall at its precision on all seven sets (+.07 to +.80), and its Template Picker's on four of six; it is
  behind on pk_d2 (-.043, at a precision of .15, where both keep nearly everything) and within .02 on pk_d3 (-.017 at
  .05). Picker against picker: C-blob is behind CS-blob on pk_h1 (-.052) and ahead on the other six; C-tmpl is behind
  CS-tmpl on pk_d2 (-.080) and pk_d3 (-.037), level on pk_d1, ahead on pk_h1 / h2 / h4.
- **Matched count** (2x the reference): behind on three cells - pk_h1 against CS-blob (.209 vs .543 at precision .69),
  pk_d2 against CS-tmpl (.668 vs .825 at .48) and pk_h4 against CS-tmpl (.300 vs .476 at .71).
- **pk_h3** (corrected pixel): cryoSPARC's blob picks give no usable 2D selection under the rule (recall .002), while
  every Celeris arm keeps .65 - .80 at that (low) precision; the rule itself is what fails there (class resolutions
  18 - 21 A, above its limits).
- So the W5 target ("recall >= cryoSPARC's at the same 2D-selected precision on every panel entry") is met at the own
  operating point except pk_d2 against the Template Picker, and not at the matched count on three cells.

### Where Celeris is behind, and what to try first (not started)

- pk_h1, 2x, against CS-blob: at precision .69 only a few top classes qualify; at the 2x point the Celeris arms' rule
  selections reach precision .58 - .68 (C-blob .62), so their prefix curves barely reach .69. Twelve scored
  micrographs (2,245 particles) and one Class2D seed: the after-2D curve's high-precision end is a few classes, and the
  same rule's draw-to-draw spread was .26 in map terms on this set (picking-vs-topaz-3d.md). First: repeat the 2x chains
  with Class2D seeds 1 - 2 for both programs before reading this as a picker gap.
- pk_d2 and pk_h4 against CS-tmpl: cryoSPARC's Template Picker, given the same template stack as C-tmpl, scores higher
  where the templates are informative (it CTF-filters the templates and samples 5 deg in plane; Celeris phase-flips the
  micrograph instead and steps one working pixel at the particle's edge, ~6 deg; both separate picks by 0.5 d). First: C-tmpl with
  the templates CTF-filtered per micrograph and a finer in-plane step, chosen on pk_d1 - d3 (pk_d2 is development) and
  checked on pk_h1 / h2 / h4 by the same reading rule.

The panel's 2D rule fails on pk_h3 at its true pixel: its class resolutions are 18 - 21 A, above all three limits
(10 / 15 / 20 A), so it keeps 0 - 1 classes for every picker; any after-2D number there measures the rule, not the
picker.

## Follow-ups to the cryoSPARC comparison (fixed before any run)

**(a) pk_h1 at the matched count: picker gap or 2D noise?** The 2x chains of every arm on pk_h1 (C-blob, C-tmpl,
DP-gen, DP-rt, Topaz-pre, CS-blob, CS-tmpl) run again with Class2D seeds 1 and 2 (engine seed; the picks, Extract and
rule unchanged; seed 0 is the run above). Per seed, gap = CS-blob's after-2D recall - the best Celeris arm's recall at
CS-blob's precision (same seed). A picker gap only if the gap exceeds .02 on all three seeds; otherwise 2D noise, with
the three gaps reported.

**(b) Template pick: CTF-filtered templates and a finer in-plane step.** New opt-in setting Pick `template_ctf` (the
templates multiplied by each micrograph's |CTF|; the micrograph is phase-flipped, so this is cryoSPARC's CTF-filtered
templates on Celeris's flipped image); `angle_step` exists. Candidates against the current C-tmpl (angle step auto, ~6
deg; no template CTF): **a5** angle 5 deg, **a3** 3 deg, **c** template_ctf, **c_a3** both. Same template stack T,
micrographs and chain; one Class2D seed (0).
- Choice on pk_d1 - pk_d3: the largest mean pick-level AP gain over C-tmpl among candidates losing no more than .02 AP
  on any development set; ties within .005 to the cheaper (earlier in the list).
- Acceptance on pk_h1, pk_h2, pk_h4: no loss over .02 AP against C-tmpl on any of them, and the matched-count gaps
  shrink: recall after 2D at CS-tmpl's 2x precision higher than C-tmpl's on pk_d2 (.386) and pk_h4 (.300).
- Timing: the picker's seconds per micrograph (own process, RTX PRO 4000) against C-tmpl's.
- Accepted: `template_ctf` / the step become the default in a separate commit with a settings version + migrate;
  otherwise the setting stays opt-in and off.

### Follow-up results (2026-11-20; code 0dc37452 / cceace87 merged with main; record picking-vs-cryosparc-followups.json)

**(a) pk_h1 at the matched count, three Class2D seeds** (CS-blob after 2D; the best Celeris arm's recall at CS-blob's
precision of the same seed):

| seed | CS-blob R / P | best Celeris (arm) | gap |
|---|--:|--:|--:|
| 0 | .543 / .694 | .208 (DP-gen) | +.335 |
| 1 | .539 / .628 | .764 (DP-gen) | -.225 |
| 2 | .734 / .658 | .767 (DP-gen) | -.033 |

Against CS-tmpl the gaps are -.408 / -.207 / -.091 (Celeris ahead on every seed). The gap exceeds .02 on one seed of
three: **2D noise, not a picker gap.** The same picks swing from 0 to .77 recall at a fixed precision between Class2D
seeds (C-blob .157 / .719 / .000), so on a 12-micrograph set one Class2D seed cannot rank pickers at a high precision.

**(b) Template pick variants** (same templates; picks timed one at a time on an idle RTX PRO 4000; tmpl_ref = the
current template pick re-timed beside them: identical picks, AP equal to C-tmpl's on every set):

| case | C-tmpl AP | a5 | a3 | c (template_ctf) | c_a3 | s / mic C-tmpl ref / c |
|---|--:|--:|--:|--:|--:|--:|
| pk_d1 (dev) | .635 | .636 | .636 | **.744** | .745 | 0.46 / 0.35 |
| pk_d2 (dev) | .505 | .505 | .505 | **.625** | .624 | 0.58 / 0.56 |
| pk_d3 (dev) | .297 | .297 | .298 | **.632** | .636 | 0.22 / 0.20 |
| pk_h1 | .662 | .662 | .662 | **.758** | .759 | 0.54 / 0.56 |
| pk_h2 | .527 | .527 | .528 | **.691** | .692 | 0.20 / 0.14 |
| pk_h4 | .362 | .363 | .363 | **.613** | .613 | 0.10 / 0.08 |

- Choice (development): every variant qualifies; c has the largest mean gain (+.188; c_a3 +.189 is within the .005 tie
  margin, so the cheaper c); the in-plane step alone changes nothing (+.000 / +.001).
- Held out: c gains +.096 / +.164 / +.251 AP on pk_h1 / h2 / h4 (no loss).
- Matched-count gaps against CS-tmpl (recall after 2D at CS-tmpl's 2x precision): pk_d2 .386 -> .689 (CS-tmpl .825),
  pk_h4 .300 -> .404 (CS-tmpl .476). Both shrink; both remain.
- Own point after 2D at CS-tmpl's precision (reported, not in the rule; one Class2D seed, see (a)): pk_d1 .861 -> .869,
  d2 .813 -> .875, d3 .873 -> .939, h1 .712 -> .783, h2 .889 -> .808, h4 .640 -> .586.
- Timing: no cost (c 0.08 - 0.56 s per micrograph against 0.10 - 0.58 for the current pick re-timed beside it).
- First verdict: accepted (`template_ctf` made the default).
- **Re-measured after a fix, then rejected.** The run above applied |CTF| to the unrotated templates, so an astigmatic
  CTF turned with each in-plane copy. With the filter applied after the rotations (fixed in the micrograph frame;
  arm tmpl_cf, record picking-vs-cryosparc-followups.json `b_fixed`):

  | case | C-tmpl AP | c (first) | cf (fixed) | 2x gap: C-tmpl / c / cf (CS-tmpl) | own point: C-tmpl / c / cf | s / mic cf |
  |---|--:|--:|--:|--:|--:|--:|
  | pk_d1 | .635 | .744 | .744 | .327 / .476 / .492 | .861 / .869 / .873 | 0.52 |
  | pk_d2 | .505 | .625 | .625 | .386 / .689 / .699 (.825) | .813 / .875 / .878 | 0.69 |
  | pk_d3 | .297 | .632 | .634 | .369 / .847 / .851 | .873 / .939 / .940 | 0.21 |
  | pk_h1 | .662 | .758 | .759 | .589 / .788 / .781 | .712 / .783 / .799 | 0.57 |
  | pk_h2 | .527 | .691 | .691 | .889 / .896 / .893 | .889 / .808 / .878 | 0.14 |
  | pk_h4 | .362 | .613 | .613 | .300 / .404 / **.247** (.476) | .640 / .586 / .685 | 0.09 |

  Pick-level AP is unchanged by the fix (within .002: the benchmark micrographs are close to isotropic). The rule's
  second condition fails: pk_h4's matched-count recall at CS-tmpl's 2x precision falls .300 -> .247 (it was .404 with
  the flawed filter). Both after-2D numbers come from one Class2D seed, which (a) showed can move recall at a fixed
  precision by .2 - .7, so the .247 and the earlier .404 are both within that noise; the pre-registered rule is
  applied as written. **`template_ctf` stays an opt-in setting (off)**; PickSettings VERSION 2 (new jobs store
  settings_version) is kept. Retesting it as a default needs a matched-count measure over several Class2D seeds.

### Protocol amendment (b2): `template_ctf` re-test over three Class2D seeds (written 2026-11-20, before any run)

Why: follow-up (b)'s gap condition was decided on one Class2D seed per arm, and follow-up (a) showed that recall after
2D at a fixed precision moves .2 - .7 between seeds on the same picks. The first acceptance (pk_h4 .300 -> .404) and
the rejection after the rotation fix (.300 -> .247) were both decisions inside that noise.

- Arms: tmpl (the current template pick) and tmpl_cf (template_ctf, |CTF| after the rotations). Picks are the existing
  ones (no new picking). There is one candidate, so the development sets only qualify it.
- Measure per set and Class2D seed s in {0, 1, 2} (seed 0 = the runs already recorded): CS-tmpl's chain at 2x with
  seed s gives (R_cs,s, P_cs,s); an arm's value r_arm,s is its recall after 2D at precision P_cs,s on its own 2x chain
  with seed s. Gap_arm,s = R_cs,s - r_arm,s; a set's gap is the mean over the three seeds.
- Seed-to-seed spread of a set: the larger of the two arms' sample standard deviations of r_arm,s over the three seeds.
- AP conditions unchanged (deterministic, already measured): no development or held-out set loses more than .02 AP
  (tmpl_cf: +.109 / +.120 / +.337 development, +.097 / +.164 / +.251 held out).
- Accept tmpl_cf as the default only if both hold:
  1. no held-out set (pk_h1, pk_h2, pk_h4) has a mean gap that grows by more than its seed-to-seed spread
     (mean_s r_tmpl,s - mean_s r_cf,s <= spread);
  2. the mean gap over the six sets (pk_d1 - d3, pk_h1, h2, h4) is smaller for tmpl_cf than for tmpl.
- Reported, not in the rule: per-set means and spreads, pk_d2 on its own, the 'own' operating point (seed 0 only).
- Accepted: the default change goes in its own commit (PickSettings VERSION 3 + migrate: jobs of versions 1 - 2 keep the
  value they ran with). Rejected: `template_ctf` stays opt-in, with no further re-test.
- Run: Class2D seeds 1 and 2 for CS-tmpl, tmpl and tmpl_cf at 2x on the six sets (pk_h1's CS-tmpl and tmpl seeds 1 - 2
  exist from (a)): 32 chains on the workstation's free GPUs, beside the E-schedule run.

**(b2) Result** (record `b2_seeds`; 32 chains, none failed; recall after 2D at CS-tmpl's 2x precision, seeds 0 / 1 / 2):

| case | CS-tmpl recall | tmpl | tmpl_cf | mean gap tmpl -> cf | growth | spread |
|---|--:|--:|--:|--:|--:|--:|
| pk_d1 | .159 / .225 / .212 | .327 / .049 / .521 | .492 / .000 / .286 | -.101 -> -.060 | +.040 | .247 |
| pk_d2 | .825 / .827 / .846 | .386 / .444 / .227 | .699 / .633 / .718 | +.481 -> +.149 | -.331 | .113 |
| pk_d3 | .766 / .764 / .770 | .368 / .140 / .251 | .851 / .851 / .851 | +.514 -> -.084 | -.598 | .114 |
| pk_h1 | .430 / .400 / .750 | .589 / .121 / .841 | .781 / .612 / .924 | +.010 -> -.246 | -.255 | .365 |
| pk_h2 | .853 / .844 / .857 | .889 / .865 / .870 | .893 / .910 / .910 | -.024 -> -.053 | -.029 | .013 |
| pk_h4 | .476 / .635 / .586 | .300 / .316 / .467 | .247 / .620 / .569 | +.205 -> +.087 | -.117 | .202 |

(growth = mean recall of tmpl minus tmpl_cf; positive = the gap grows.)

- AP conditions: hold (unchanged from (b)).
- Condition 1: no held-out set's gap grows (pk_h1 / h2 / h4 all shrink: -.255 / -.029 / -.117).
- Condition 2: mean gap over the six sets .181 -> -.034 (tmpl_cf ahead of CS-tmpl on average at its matched count).
- pk_h4's seed 0 (.300 -> .247), the point that rejected tmpl_cf in (b), is the only seed of nine held-out ones where
  tmpl_cf is lower; pk_d1 (dev) is the one set whose mean recall drops (.040, inside its .247 spread; CS-tmpl itself
  reaches only .16 - .23 there).
- **Accepted**: `template_ctf` is the template pick's default from PickSettings VERSION 3 (separate commit); Pick jobs
  made before keep the value they ran with.
