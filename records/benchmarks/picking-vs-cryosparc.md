# Picking against cryoSPARC's Blob / Template Picker and Topaz

Question (2026-11-19): on every set of the picking panel (docs/picking-benchmark.md),
what share of the reference particles does each picker recover after one fixed 2D classification and one fixed class
selection, at the same precision? A measurement: no Celeris default is changed in this phase.

Code: `scripts/picking/h2h.py` (setup, Celeris arms, external picks, the 2D chain, scores; usage in its docstring).
Records `records/data/picking-vs-cryosparc-first-pass-2026-11-19.json` and
`records/data/picking-vs-cryosparc-2026-11-19.json` (see Results; no paths: `scripts/public_record.public_arguments`,
cases by ID). This protocol was committed before any run (commit named in the Results section).

## Cases

The picking panel's sets that still have full-size micrographs and a reference particle set. The case -> data set
mapping is private (the work directory's `private/cases.json` on the compute host), never in the repository.

| case | role | micrographs (scored = odd) | reference particles | diameter (A) |
|---|---|---|---|---|
| pk_d1 | development | 84 (42) | curated set (manual + 2D) | 180 |
| pk_d2 | development | 29 (14) | curated set (manual + 2D) | 150 |
| pk_d3 | development | 100 (50) | the particles of a refinement of our own data | 150 |
| pk_h1 | held out, seen | 24 (12) | a refined set (picked by another learned picker + 2D) | 150 |
| pk_h2 | held out, seen | 300 (150) | curated set (manual + 2D) | 150 |
| pk_h3 | held out, seen | 295 (147) | curated set (manual + 2D) | 100 |
| pk_h4 | held out, seen | 300 (150) | the same refinement as pk_d3 (same sample, other micrographs) | 150 |

Not run: the panel's dense D7 tuning set (its full-size micrographs are gone; only the 4 A/px copies remain) and the
our C3 set (no reliable reference: the panel scores it downstream only).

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
not provided or expired"); per the brief this needs the owner, not a work-around. Needed: `python -m cryosparc.tools
login` (master http://localhost:61000) as the workstation user, or CRYOSPARC_EMAIL / CRYOSPARC_PASSWORD in the run's
environment. Then per set `h2h.py cryosparc SET --mode blob|tmpl --gpu 0 --project-dir <own dir>`, `h2h.py external SET
csblob|cstmpl <particles.cs> --mics-cs <inspected.cs> --seconds S`, `dispatch.py chain csblob,cstmpl`, `h2h.py report`
(the cryoSPARC path of the harness is written against the 5.0.6 job specs but has not run). The W5 comparison
("recall >= cryoSPARC's at the same 2D-selected precision") is therefore open; what follows is the Celeris arms and
Topaz pretrained through the same chain.

Record `records/data/picking-vs-cryosparc-first-pass-2026-11-19.json` (this run, with pk_h3 at the wrong pixel; the
later `records/data/picking-vs-cryosparc-2026-11-19.json` holds the same Celeris and Topaz values for the other six
sets, pk_h3 re-run at the correct pixel and the cryoSPARC arms; every arm: pick-level AP and curve, both
operating points' before / after / oracle numbers, the after-2D curve, times). Columns: picks per scored micrograph at
the operating point; recall before 2D; recall and precision after the rule; after-2D recall at precision 0.5 / 0.6 /
0.7 (largest recall over class prefixes in the rule's order with at least that precision); pick-level AP; seconds per
micrograph (Celeris: the picker's whole process incl. imports and CUDA start; Topaz: preprocess + extract on another
host). Own operating point; the 2x rows are in the record.

| case | arm | picks / mic | R before | R after | P after | R at P .5 / .6 / .7 | AP | s / mic |
|---|---|--:|--:|--:|--:|--:|--:|--:|
| pk_d1 | C-blob | 817 | .79 | .11 | .85 | .77 / .77 / .74 | .58 | 0.41 |
| | C-tmpl | 1144 | .90 | .26 | .90 | .88 / .87 / .86 | .64 | 0.34 |
| | DP-gen | 715 | .87 | .27 | .90 | .85 / .85 / .85 | .78 | 0.29 |
| | DP-rt | 504 | .63 | .06 | .79 | .63 / .63 / .63 | .68 | 0.20 (+70 s training) |
| | Topaz-pre | 764 | .73 | .10 | .84 | .70 / .70 / .68 | .56 | 0.76 |
| pk_d2 | C-blob | 302 | .66 | .66 | .41 | .54 / .47 / .42 | .52 | 0.59 |
| | C-tmpl | 566 | .81 | .78 | .28 | .15 / .15 / .15 | .51 | 0.66 |
| | DP-gen | 430 | .82 | .79 | .37 | .61 / .51 / .46 | .66 | 0.37 |
| | DP-rt | 660 | .85 | .81 | .26 | .49 / .47 / .18 | .58 | 0.30 (+63 s) |
| | Topaz-pre | 161 | .37 | .36 | .47 | .35 / .30 / 0 | .31 | 0.73 |
| pk_d3 | C-blob | 135 | .80 | .80 | .27 | .20 / .20 / .20 | .49 | 0.20 |
| | C-tmpl | 247 | .87 | .82 | .16 | .14 / .14 / .14 | .30 | 0.21 |
| | DP-gen | 138 | .89 | .86 | .35 | .43 / .43 / .13 | .64 | 0.13 |
| | DP-rt | 211 | .88 | .87 | .20 | .22 / .22 / .22 | .57 | 0.10 (+66 s) |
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
| | Topaz-pre | 268 | .84 | .81 | .49 | .79 / .67 / .07 | .56 | 0.61 |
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

Not done: cryoSPARC arms (login); one seed per arm; the panel's dense D7 set (micrographs gone) and our C3 set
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
  session cannot reach (no key for the account; the owner's login is needed), and none of them takes the pixel size -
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

## cryoSPARC arms (2026-11-19, the owner's login; harness commits 05f1d4d7 - this one)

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

### Follow-up results (2026-11-20; code 0dc37452 / cceace87 merged with main; record picking-vs-cryosparc-followups-2026-11-20.json)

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
  arm tmpl_cf, record picking-vs-cryosparc-followups-2026-11-20.json `b_fixed`):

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

## The pk_h1 blob gap re-examined (2026-12-22)

Question: a check of 2026-12-21 (code of main 2026-12-21, own operating point, Class2D seed 0) read the automatic blob
pick's recall after 2D at CS-blob's precision on pk_h1 as .57 against CS-blob's .63 (this record's value), saw fewer
blob picks per micrograph than in November, and C-blob's precision after the scripted class selection on pk_h2 at .46
against .72 here in November. Where does the blob pick lose? Rules were judged on pk_d1 - d3 and the seen panel sets
pk_h2 - h4; pk_h1 is the case of the question and chose no rule. Code: main 352114b36 (blob picking as 0.4.4: shape
vote, phase-randomised null copies, threshold floors). Harness unchanged (scripts/picking/h2h.py; own operating point,
Class2D K 50, the scripted rule; recall / precision against the deposited particles within 0.25 d).

**Where the truth particles go** (odd micrographs; each deposited particle by the best candidate within 0.5 d: none
there = never proposed; matched only between 0.25 and 0.5 d = off-centre; matched but removed by ice / std / mean =
filtered; matched but below the automatic threshold = below threshold; AP of the ranked candidates):

| case | arm | AP | kept R / P | never proposed | off-centre | filtered | below threshold |
|---|---|--:|--:|--:|--:|--:|--:|
| pk_d1 | C-blob | .580 | .763 / .657 | .015 | .098 | .011 | .112 |
| pk_d1 | CS-blob | .388 | .756 / .389 | .160 | .083 | 0 | 0 |
| pk_d2 | C-blob | .525 | .656 / .417 | .022 | .147 | .001 | .175 |
| pk_d2 | CS-blob | .183 | .628 / .167 | .151 | .221 | 0 | 0 |
| pk_d3 | C-blob | .501 | .741 / .427 | .016 | .046 | .016 | .180 |
| pk_d3 | CS-blob | .099 | .598 / .094 | .035 | .366 | 0 | 0 |
| pk_h1 | C-blob | .609 | .806 / .587 | .027 | .057 | .001 | .108 |
| pk_h1 | CS-blob | .456 | .834 / .443 | .087 | .079 | 0 | 0 |
| pk_h2 | C-blob | .498 | .931 / .383 | .014 | .047 | .001 | .007 |
| pk_h2 | CS-blob | .337 | .862 / .150 | .065 | .073 | 0 | 0 |
| pk_h3 | C-blob | .369 | .804 / .255 | .014 | .108 | 0 | .074 |
| pk_h3 | CS-blob | .168 | .759 / .089 | .131 | .111 | 0 | 0 |
| pk_h4 | C-blob | .516 | .753 / .452 | .021 | .048 | .017 | .161 |
| pk_h4 | CS-blob | .100 | .602 / .093 | .034 | .364 | 0 | 0 |

(CS-blob's "below threshold" is 0 by construction: its arm holds only its kept picks.) The detector, the diameter rule,
the duplicate suppression and the filters lose little (never proposed .014 - .027, filtered <= .017); the ranking is
better than CS-blob's on all seven sets (AP), and the picks are better centred on six. What the blob pick loses is the
automatic threshold (below threshold .07 - .18 on six sets).

**The threshold.** On pk_h1 the loss sits in 2 of the 12 micrographs (thresholds 2.23 / 2.25 against the floor 1.75 on 7
others; recall .42 / .58 there against .80 - .95 on the other ten). The same on pk_d1: 11 of 42 micrographs with
thresholds 1.91 - 2.40 and recall .48 - .73. These micrographs hold as many particles as the rest but at lower contrast
(deposited particles' z 2.70 against 2.79), so the null copies' excess E (the threshold's count rule, keep 4 x E) is
smaller. On the crowded sets E does not follow the particle count (correlation of E with the deposited count per
micrograph: pk_d1 .06, pk_h1 -.23; pk_d2 .84, pk_h2 .89, pk_h3 .72). Candidates between the job's median threshold and a
strict micrograph's own are particles at .15 - .56 on pk_d1 / pk_h1, and at .00 - .13 on the strict micrographs of pk_h2
/ pk_h3 (near-empty micrographs), .09 - .22 on pk_d2. The label-free quantities at hand do not tell the two kinds apart:
real-to-null peak ratio in that score band .44 - .71 (pk_d1), .69 - .99 (pk_h1), .35 - .95 (pk_h3), .52 - .83 (pk_h2);
the same ratio above the micrograph's threshold overlaps as well.

Rules tried offline on the stored candidates (recall / precision of kept picks, development and seen sets; the
candidates made again with each job's settings, so the first row differs from the job's own picks above by up to .015):

| rule | pk_d1 | pk_d2 | pk_d3 | pk_h2 | pk_h3 | pk_h4 |
|---|---|---|---|---|---|---|
| as now | .763 / .642 | .654 / .418 | .741 / .431 | .931 / .386 | .804 / .255 | .756 / .456 |
| capped at the job's median threshold | .794 / .620 | .698 / .377 | .783 / .336 | .931 / .381 | .814 / .222 | .787 / .366 |
| capped where the micrograph has a significant excess | .794 / .620 | .684 / .390 | .742 / .422 | .931 / .381 | .811 / .227 | .771 / .434 |
| capped at a job-pooled threshold (all micrographs' peaks and copies, the same two rules) | .793 / .621 | .692 / .382 | .773 / .361 | .931 / .381 | .811 / .232 | .779 / .385 |
| capped where E >= 0.5 x the job's median E | .788 / .622 | .676 / .402 | .774 / .365 | .931 / .385 | .812 / .229 | .775 / .403 |
| no min_score floor | .773 / .630 | .654 / .418 | - | .935 / .336 | - | - |

Every cap gains recall on the crowded sets (pk_d1 +.03; pk_h1 .804 -> .867 at precision .580 -> .565) and costs
precision on the sparse ones (pk_d3 up to -.095, pk_h4 -.090, pk_h3 -.033) for recall gains of at most .04 at a marginal
precision of .01 - .15. After 2D (three Class2D seeds, cap where E >= 0.5 x median E): pk_d1 recall after 2D at .6 / .65
/ .7 .763 / .762 / .739 -> .788 / .779 / .759, oracle .712 / .856 -> .726 / .853; pk_h3 oracle .538 / .658 -> .492 /
.670 (seeds .548 / .583 / .482 against .457 / .496 / .524), the curve too seed-dependent to read (sd .09 / .25 at .6);
pk_h2 adds four picks on 150 micrographs, the differences there are Class2D seeds (the same picks gave .776 / .863 at .6
on two seeds). The cap helps the crowded development set and costs recall in good classes on pk_h3.

**After 2D at pk_h1, Class2D seeds 0 - 4** (2x is not needed: the gap was read at the own point): recall after 2D at
precision .6 / .65 / .7 (the after-2D curve: classes taken best first by class resolution):

| arm | rule R / P (mean) | oracle R / P (mean) | .6 | .65 | .7 (min - max) |
|---|---|---|--:|--:|---|
| C-blob | .648 / .684 | .733 / .706 | .797 (sd .010) | .734 | .591 (.400 - .746) |
| CS-blob | .650 / .608 | .717 / .655 | .714 (sd .055) | .660 | .058 (.000 - .175) |
| DeepPick general | .790 / .607 | .815 / .683 | .810 (sd .093) | .691 | .279 (.000 - .744) |

Measured as the gap was (C-blob's recall after 2D at the precision of CS-blob's scripted selection, per seed): CS-blob
.726 / .357 / .832 / .724 / .611 at precision .669 / .637 / .453 / .663 / .618 (seeds 0 - 4), C-blob .659 / .781 / .806
/ .763 / .790 at those precisions (DeepPick general .613 / .457 / .937 / .596 / .898); means .650 / .760 / .700. CS-blob
leads on seeds 0 and 2, C-blob on 1, 3 and 4. The .57 / .63 reading was one seed of this spread; at CS-blob's November
precision (.688) C-blob gives .659 / .746 / .449 / .749 / .661 and CS-blob .291 / 0 / .514 / 0 / .117. pk_h2 (three
seeds): C-blob .867 / .861 / .857 at .6 / .65 / .7, CS-blob .769 / .764 / .668; the rule's precision (C-blob .50 over
the seeds, .72 in November; CS-blob .65) is the rule's: C-blob's junk classes now report 14 - 15 Å, at the rule's 15 Å
limit (CS-blob's 17 - 18 Å), while the classes ranked by resolution separate as before (the curve above; the oracle's
precision .79, CS-blob .73).

**Fewer picks per micrograph.** The floors (min_score 1.75, noise_floor 0.3) and the eight null copies keep fewer
candidates than in November; kept recall moved by -.06 to +.03 (pk_h1 .794 -> .806, pk_h2 .903 -> .931, pk_d1 .792 ->
.763, pk_d3 .80 -> .74) and kept precision rose (pk_d1 .57 -> .66, pk_d3 .28 -> .43).

**DeepPick.** The general model ranks better than the blob on six of seven sets (AP .63 - .78 against .50 - .61) and
fails pk_h3 (AP .274 against .369, off-centre .243); after 2D on pk_h1 it is level with the blob at .6 (.810 against
.797, its seed spread .093), behind at .65 and .7, and varies more between Class2D seeds. With the EMPIAR study
(deeppick-default-2026-11: weak on a tilted collection and on a small particle in a micelle) the guides' route stands:
the automatic blob pick first, the general model as an alternative for crowded, large particles, DeepPick or templates
from a first 2D selection after it.

**Verdict.** No change to the blob threshold: no cap was better on every set, and the pk_h1 gap is within the Class2D
seed spread (C-blob ahead on three of five seeds at CS-blob's own precision, mean .760 against .650). Where the blob
loses is the per-micrograph count rule on crowded micrographs of low contrast; a fix needs a particle-count estimate
that the phase-randomised null does not give on crowded micrographs (open).

## Re-measured at 0.4.4 (349fe1330f), 2026-12-28

The comparison of this record measured again with the pickers of release 0.4.4 (code 349fe1330f): the blob pick with
the threshold floors and null copies of 0.4.4 (as in "The pk_h1 blob gap re-examined"), the template pick with
`template_ctf` on by default (amendment b2), and DeepPick's general network of 0.4.4, trained with a GE-binomial
criterion on nine public CryoPPP sets (docs/training.md). Data file `records/data/picking-vs-cryosparc-044.json`; the
earlier data files are unchanged.

**What was run.** The four Celeris pickers on the odd micrographs at their defaults (C-blob, C-tmpl, DP-gen, and DP-rt
retrained once from the selection rule's classes of the general picks on the even micrographs, as in the protocol),
then the chain of every arm (Extract, Class2D K 50, the selection rule), comparator arms included, so that all arms
share the chain code of 0.4.4. Reused from the runs of 2026-11-19 and not picked again: the cryoSPARC v5.0.6 Blob and
Template Picker picks after Inspect Picks, the Topaz 0.3.20 pretrained picks, and the template stack T (both template
pickers keep the same templates). Class2D seed 0 for every chain; seeds 1 and 2 at the 2x count for both template
pickers on the six sets with templates (amendment b2) and for every arm on pk_h1 (follow-up (a)). The readings are
those of the sections above: for each cryoSPARC picker its recall and precision after the rule; for each Celeris arm
(and Topaz) the largest recall at a precision at least that high along the curve of its classes in class-resolution
order. The data file keeps the set labels of the supplement (D1 - D3 = pk_d1 - pk_d3, N1 - N4 = pk_h1 - pk_h4).

**Conditions.** One RTX PRO 4000 Blackwell, taken when that card had no process; the other GPUs of the workstation ran
other jobs during the whole run. The picker times of this run are therefore not under the idle protocol of the
sections above. The data file keeps them under a separate key (`s_per_mic_shared`) with that note; the picker times quoted below come
from a separate timing run under the idle protocol.

**Earlier rerun.** The same design at bd66951354 (2026-12-21, with the general network shipped before 0.4.4) gave the
same value as this run for every quality number (recall, precision, AP, classes kept) of the C-blob, C-tmpl, Topaz and
cryoSPARC arms (same picks; the chains identical on the same card); the picker times differ, both runs being on the
shared workstation. Of the quality numbers only those of the two DeepPick arms differ; their values from that run are
given below as the effect of the network change.

**Recall after 2D at cryoSPARC's precision** (layout of "Recall after 2D at cryoSPARC's precision (the W5 target)";
0.4.4 values, that table's values in brackets; bold: Celeris lower by more than .02; the template arm of the bracketed
values ran without `template_ctf`):

| case | CS-blob R / P | best Celeris (arm) | C-blob | CS-tmpl R / P | best Celeris (arm) | C-tmpl |
|---|--:|--:|--:|--:|--:|--:|
| pk_d1 | .710 / .723 (.695 / .631) | .877 dpgen (.866 tmpl) | .722 (.761) | .169 / .833 (.861 / .717) | .816 dprt (.861 tmpl) | **.114** (.861) |
| pk_d2 | .588 / .184 (.602 / .175) | .877 tmpl (.850 dprt) | .656 (.662) | .900 / .152 (.893 / .153) | **.877** tmpl (.850 dprt) | **.877** (.813) |
| pk_d3 | .376 / .086 (.344 / .076) | .916 tmpl (.893 dpgen) | .742 (.803) | .888 / .050 (.910 / .053) | .916 tmpl (.893 dpgen) | .916 (.873) |
| pk_h1 | .632 / .689 (.630 / .688) | .765 tmpl (.701 tmpl) | .661 (.578) | .452 / .516 (.207 / .534) | .858 dprt (.904 dpgen) | .800 (.712) |
| pk_h2 | .778 / .676 (.684 / .676) | .853 dpgen (.889 tmpl) | .830 (.824) | .870 / .544 (.837 / .608) | .901 tmpl (.889 tmpl) | .901 (.889) |
| pk_h3 | .000 / .000 (.002 / .018) | .844 dpgen (.804 blob) | .804 (.804) | - | - | - |
| pk_h4 | .360 / .426 (.233 / .418) | .753 blob (.689 dpgen) | .753 (.481) | .918 / .051 (.307 / .366) | .908 tmpl (.779 dpgen) | .908 (.640) |
| 2x: pk_d1 | .717 / .693 (.698 / .706) | .881 dpgen (.842 dpgen) | .798 (.771) | .135 / .840 (.159 / .827) | .402 tmpl (.608 dpgen) | .402 (.327) |
| 2x: pk_d2 | .497 / .262 (.458 / .269) | .789 tmpl (.798 dpgen) | .722 (.720) | .850 / .458 (.825 / .476) | **.714** tmpl (.668 dpgen) | **.714** (.386) |
| 2x: pk_d3 | .235 / .162 (.189 / .134) | .840 tmpl (.847 dpgen) | .710 (.707) | .771 / .396 (.766 / .402) | .840 tmpl (.847 dpgen) | .840 (.369) |
| 2x: pk_h1 | .389 / .651 (.543 / .694) | .589 dpgen (.209 dpgen) | **.262** (.157) | .846 / .610 (.430 / .602) | .895 tmpl (.838 blob) | .895 (.589) |
| 2x: pk_h2 | .790 / .488 (.777 / .568) | .900 tmpl (.900 dprt) | .875 (.799) | .844 / .511 (.853 / .494) | .892 tmpl (.919 dpgen) | .892 (.889) |
| 2x: pk_h3 | .015 / .034 (.015 / .028) | .784 dpgen (.707 blob) | .715 (.707) | - | - | - |
| 2x: pk_h4 | .347 / .197 (.324 / .183) | .856 tmpl (.845 dpgen) | .723 (.691) | .552 / .572 (.476 / .705) | .558 tmpl (.300 tmpl) | .558 (.300) |

**DeepPick: the general network shipped before 0.4.4 -> the 0.4.4 network** (pick-level AP; recall after 2D at
CS-blob's precision, own operating point; the earlier values from the rerun of 2026-12-21):

| case | DP-gen AP | DP-rt AP | DP-gen R at CS-blob's P | DP-rt R at CS-blob's P |
|---|--:|--:|--:|--:|
| pk_d1 | .779 -> .740 | .685 -> .790 | .859 -> .877 | .561 -> .821 |
| pk_d2 | .657 -> .572 | .668 -> .543 | .822 -> .728 | .874 -> .741 |
| pk_d3 | .638 -> .557 | .609 -> .502 | .886 -> .798 | .880 -> .870 |
| pk_h1 | .758 -> .684 | .703 -> .612 | .417 -> .378 | .000 -> .181 |
| pk_h2 | .695 -> .701 | .589 -> .737 | .871 -> .853 | .858 -> .841 |
| pk_h3 | .274 -> .472 | .081 -> .158 | .656 -> .844 | .192 -> .245 |
| pk_h4 | .631 -> .549 | .225 -> .322 | .643 -> .537 | .667 -> .611 |

pk_d2 is the only one of the seven sets in the 0.4.4 network's training data; the earlier network was trained on
pk_d1 - d3, which hold the protein of pk_h1 (pk_d1) and the sample of pk_h4 (pk_d3; "Development vs held out"). DP-rt
was retrained on all seven sets: on pk_h3 the rule kept one class (20 A) of the general picks of the even half (606
particles), where on 2026-11-19 it kept none.

**Pick-level AP at 0.4.4** (all candidates by score, odd micrographs):

| case | C-blob | C-tmpl | DP-gen | DP-rt | Topaz-pre | CS-blob | CS-tmpl |
|---|--:|--:|--:|--:|--:|--:|--:|
| pk_d1 | .580 | .744 | .740 | .790 | .557 | .388 | .690 |
| pk_d2 | .525 | .625 | .572 | .543 | .308 | .183 | .714 |
| pk_d3 | .501 | .634 | .557 | .502 | .510 | .099 | .594 |
| pk_h1 | .609 | .759 | .684 | .612 | .478 | .456 | .738 |
| pk_h2 | .498 | .691 | .701 | .737 | .563 | .337 | .624 |
| pk_h3 | .369 | - | .472 | .158 | .438 | .168 | - |
| pk_h4 | .516 | .613 | .549 | .322 | .526 | .100 | .639 |

Every arm but the two DeepPick arms has the AP recorded above for the same picks or picker: C-blob and CS-blob as in
"The pk_h1 blob gap re-examined", C-tmpl as tmpl_cf in follow-up (b), Topaz pretrained as in the first table and the
pk_h3 re-run (two decimals there).

**Template pickers over three Class2D seeds** (the measure of amendment b2: recall after 2D at CS-tmpl's precision at
the 2x count; mean gap = CS-tmpl's mean recall minus C-tmpl's; tmpl_cf's mean gap of amendment b2 in brackets):

| case | CS-tmpl recall s0 / s1 / s2 | C-tmpl s0 / s1 / s2 | mean CS-tmpl / C-tmpl | mean gap (b2: tmpl_cf) |
|---|--:|--:|--:|--:|
| pk_d1 | .135 / .180 / .249 | .402 / .255 / .393 | .188 / .350 | -.162 (-.060) |
| pk_d2 | .850 / .811 / .849 | .714 / .660 / .721 | .837 / .698 | +.139 (+.149) |
| pk_d3 | .771 / .762 / .750 | .840 / .828 / .815 | .761 / .828 | -.066 (-.084) |
| pk_h1 | .846 / .681 / .681 | .895 / .887 / .848 | .736 / .877 | -.141 (-.246) |
| pk_h2 | .844 / .844 / .828 | .892 / .870 / .919 | .839 / .894 | -.055 (-.053) |
| pk_h4 | .552 / .627 / .578 | .558 / .513 / .408 | .586 / .493 | +.093 (+.087) |

**pk_h1 at the 2x count over three Class2D seeds** (follow-up (a); follow-up (a)'s values in brackets):

| seed | CS-blob R / P | best Celeris (arm) | gap | C-blob |
|---|--:|--:|--:|--:|
| 0 | .389 / .651 (.543 / .694) | .589 DP-gen (.208 DP-gen) | -.200 (+.335) | .262 |
| 1 | .601 / .646 (.539 / .628) | .872 C-tmpl (.764 DP-gen) | -.271 (-.225) | .811 |
| 2 | .691 / .599 (.734 / .658) | .870 C-blob (.767 DP-gen) | -.178 (-.033) | .870 |

### Reading at 0.4.4

Ahead, behind and level as in the verdict above (a difference of more than .02); the protocol's reading rule calls no
difference below .03 with one Class2D seed per arm, which covers pk_d2's -.023 and pk_h4's -.010 against the Template
Picker and the picker-against-picker differences of .012 - .029 below.

- **Own operating point.** The best Celeris picker reaches the Blob Picker's recall at its precision on all seven
  sets (+.075 on pk_h2 to +.540 on pk_d3; on pk_h3 the rule kept no class of the Blob Picker's picks, so its precision
  is 0 and the reading there counts all picks: a diagnostic), as on 2026-11-19 (+.07 to +.80). Against the Template
  Picker it is ahead on four of six sets (pk_d1, pk_d3, pk_h1, pk_h2), level on pk_h4 (-.010) and behind on pk_d2
  (-.023, at a precision of .15); on 2026-11-19 it was ahead on four, behind on pk_d2 (-.043) and level on pk_d3.
- **Picker against picker.** C-blob against CS-blob: ahead on five of the six sets on which the rule kept classes of the
  Blob Picker's picks, level on pk_d1 (+.012); on 2026-11-19 it was behind on pk_h1 (-.052), now ahead (+.029). C-tmpl
  (now with `template_ctf`) against CS-tmpl: ahead on pk_d3 (+.028), pk_h1 (+.348) and pk_h2 (+.032), level on pk_h4
  (-.010), behind on pk_d1 (-.055; the rule kept three classes of the Template Picker's picks at 10 A, precision .83)
  and pk_d2 (-.023).
- **Matched count** (2x, seed 0). Behind on one of the thirteen comparisons: pk_d2 against the Template Picker (.714
  for C-tmpl against .850 at a precision of .46). The two other cells that were behind on 2026-11-19 are now ahead or
  level: pk_h1 against the Blob Picker (.589 for DP-gen against .389; C-blob alone .262) and pk_h4 against the
  Template Picker (.558 against .552).
- So the W5 target is met at 0.4.4 except on pk_d2 against the Template Picker, at both operating points (one Class2D
  seed), by the reading rule as on 2026-11-19. Read strictly (recall at least cryoSPARC's), pk_h4 against the Template
  Picker at the own operating point misses as well (.908 against .918).
- **Template pickers, three seeds.** C-tmpl's mean recall is higher than the Template Picker's on four of the six sets
  (pk_d1, pk_d3, pk_h1, pk_h2; higher on each seed there) and lower on pk_d2 (on each seed) and pk_h4 (on two of three
  seeds); the mean gap over the six sets is -.032 (-.034 for tmpl_cf in amendment b2). The template pick without
  `template_ctf`, the other arm of amendment b2's acceptance rule, was not run again.
- **pk_h1** (follow-up (a)). The best Celeris arm is ahead of the Blob Picker on all three seeds (gaps -.200, -.271,
  -.178), and C-blob alone gives .262, .811 and .870: on this set of 12 scored micrographs one Class2D seed still does
  not rank the pickers.
- **DeepPick's general network of 0.4.4.** Its AP is lower than the earlier network's on five sets (pk_d1 -.039, pk_d2
  -.085, pk_d3 -.081, pk_h1 -.074, pk_h4 -.082), higher on pk_h3 (+.198) and level on pk_h2 (+.006). All five lower
  sets were in the earlier network's training data, directly (pk_d1 - d3) or by protein or sample (pk_h1, pk_h4); of
  them only pk_d2 is in the 0.4.4 network's. Its recall after 2D at the Blob Picker's precision fell on five sets (by
  .018 to .106) and rose on pk_d1 (+.018) and pk_h3 (+.188). DP-rt has a higher AP than DP-gen on pk_d1 (.790 against
  .740) and pk_h2 (.737 against .701) and a lower one on the other five sets.
- **pk_h3.** The rule kept at most one class per pick set at the own operating point (recall at most .021) and, at the
  2x count, eleven classes of the Blob Picker's picks (recall .015, precision .034) and none of the others: as before,
  every after-2D number on pk_h3 measures the rule, not the picker.
- **The rule on pk_d1** kept 3 - 6 classes at 10 A from some pick sets and 21 - 32 classes at 15 A from others (3 - 9 at
  10 A on 2026-11-19).

**Picker times (idle protocol).** The times of the quality run were recorded while the other GPUs were busy and are not
quoted. The blob, template and DeepPick general pickers were therefore timed again on 2026-12-28 at the same commit, on
the same card, with no compute process on any GPU of the workstation and the load below 6 (checked for five minutes
before each of three rounds and before every pick). Process time per micrograph, the process start included, median of
the three rounds (the first round was the slowest, e.g. pk_h1 blob 0.875 s against 0.558 s in the next two):

| set | blob | template | DeepPick general |
|---|---|---|---|
| pk_d1 | 0.524 | 0.355 | 0.481 |
| pk_d2 | 0.621 | 0.557 | 0.443 |
| pk_d3 | 0.258 | 0.204 | 0.168 |
| pk_h1 | 0.558 | 0.550 | 0.367 |
| pk_h2 | 0.428 | 0.420 | 0.593 |
| pk_h3 | 0.336 | - | 0.217 |
| pk_h4 | 0.170 | 0.081 | 0.133 |

The blob and template pickers took 0.08 - 0.62 s per micrograph and DeepPick's general network 0.13 - 0.59 s (seconds
per micrograph; values in `s_per_mic_idle`). The template pick without `template_ctf` was not run again.
