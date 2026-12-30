# Movies to a map without a class choice: loosened rule and RELION 5 comparator

Sibling of auto-chain.md (the protocol, the first runs and their pre-registered verdicts). This record holds
amendments 1 and 2 of that protocol: a loosened pass rule, set after the results were seen, applied to every existing final map (no new
Celeris run), and a RELION 5 arm on the same five sets, run unattended along its Schemes (on-the-fly) route and
scored by the same scorer. Machine-readable rows: records/data/autochain/ (rescore_<set>.json, relion_<set>.json,
relion_route_<set>.json; the negative controls neg_<set>_vs_<set>.json; verdicts.json). Scripts: scripts/autochain_rescore.py (scorer: `score`, `table`, `verdicts`), scripts/autochain_relion.py (RELION
route: `prep`, `proc`), scripts/autochain_rescore_lsf.sh and scripts/autochain_relion_lsf.sh (the LSF jobs: the code
copied to the run folder on the cluster, beside the first study's runs; each prep `-n 16 -R
rusage[mem=48]` on the CPU queue, each RELION proc one GPU `-gpu "num=1:mode=shared:j_exclusive=yes"` with `-n 16 -R
rusage[mem=96]`, the rescore one GPU `-gpu "num=1:j_exclusive=yes"` with 8 cores). The Scheme job.star files are read from the RELION install at run time, not
copied here.

## Amendment 1: the loosened rule (decided after the results were seen)

The pre-registered rule was judged too strict after section 3 of auto-chain.md was seen, and a new one was set.
It is a post-hoc change, made with every result known; the pre-registered verdicts stay in the first record and are
shown beside the new ones below.

- **Correct (C')**: the right fold AND a map-model FSC consistent with the reported resolution.
  - Fold: Pearson correlation >= 0.7 between the scored map (the half maps' average) and the deposited map, both low-passed to
    8 A (raised-cosine edge two Fourier shells wide), after the deposited map is aligned onto the scored map (voltools.align_maps,
    global search at 8 A, both hands; a mirrored map is mirrored back, not failed). The correlation is taken in a soft
    mask around the deposited model as docked into the scored map (atoms + 4 A, cosine edge 4 A), so density the model lacks
    (a micelle, a detergent belt) does not enter; the whole-box correlation is listed as context.
  - Resolution: map-model FSC 0.5 <= 2.5 x the reported resolution (the program's own: Celeris' corrected masked FSC
    0.143, RELION's PostProcess FSC 0.143). The map-model FSC is computed in a soft mask around the docked deposited
    model (atoms + 3 A, cosine edge 3 A: modelval's model mask, the same as in the first study). The model is docked
    two ways (denmod_eval.dock; modelfit's global search at 8 A and at the reported resolution when coarser) and the
    placement with the higher CC_mask is kept, for every map alike. The 0.5 crossing is read from the 20 A shell
    inward (shells coarser than 20 A are not read; `mm05 20->`): see "Why the crossing is read from 20 A" below. The
    first study's 12 A cap is not part of the new rule.
- **Unattended (U')**: no user choice anywhere in the route. A rule that relaxes itself (the Live rule's 10 -> 15 -> 20 A;
  the RELION arm's automatic ladders below) is a flag, not a failure. A failed or waiting job, or a choice made by a
  person, still fails U'.
- **Quality (Q')**: map-model FSC 0.5 no coarser than 1.05 x that of the best correct comparator: the expert
  selection where one exists (beta-gal: the RELION 5 tutorial's Refine3D job019, 3.129 A against 6CVM, scored by the
  first study's scorer; its half maps are not on the cluster, so it was not rescored - on beta-gal both readings agree
  for every map, below) and the RELION Schemes arm (amendment 2), compared at the RELION map's Nyquist (both values
  floored at it: RELION's resolution is capped there by the binning, Celeris' is not). The margin is relative (5 %),
  not 0.1 A: one phase-randomisation draw moves an FSC crossing by 0.05-0.09 A at 3 A (our
  notes on 3D resolution measurement), so 0.1 A is the noise of a single crossing at 3 A and far below it at 7 A; 5 % is 0.15 A at 3 A and
  0.37 A at 7.5 A. Celeris' own automatic 2D selections (routes R and C) are no longer comparators; they stay in the
  tables as routes. With no correct comparator on a set, Q' = C'.
- The decision rule of section 1 is unchanged (a candidate passing all five sets is proposed as the workflow; ties by
  fewest jobs unless another is better by max(0.2 A, 5 %)).

### Scoring

scripts/autochain_rescore.py on the cluster, code e9ebbbe35 plus the scorer (this branch), one LSF job (8 cores, one
RTX A5000, 2.3 h, 1-9 min per map). Every final map of section 3 of the first record, the deposited map of each set
against its own model (calibration: the map as both halves, so its "resolution" is its EMDB resolution), and five
negative controls (route A's map of one set scored against another set's deposited map and model). `cc8` = fold
correlation in the model mask; `mm first` = map-model FSC 0.5 read from the first shell (the first study's reading);
`mm 20->` = read from 20 A inward (the rule's); `x` = mm 20-> / reported. Docking, hand, CC_mask, whole-box cc8 and
band means are in rescore_<set>.json.

| set | route | reported | cc8 | mm first | mm 20-> | x | old verdict | new verdict |
|---|---|---|---|---|---|---|---|---|
| beta-gal | A | 2.99 | 0.979 | 2.981 | 2.981 | 1.00 | pass | pass |
| | B1 | 2.99 | 0.980 | 2.981 | 2.981 | 1.00 | pass | pass |
| | B2 | 2.99 | 0.980 | 2.980 | 2.980 | 1.00 | pass | pass |
| | B3 | 2.97 | 0.980 | 2.982 | 2.982 | 1.00 | pass | pass |
| | R | 3.02 | 0.979 | 3.010 | 3.010 | 1.00 | pass | pass |
| | C | 2.99 | 0.980 | 2.996 | 2.996 | 1.00 | pass | pass |
| T20S | A | 2.94 | 0.974 | 2.969 | 2.969 | 1.01 | pass | pass |
| | B1 | 3.29 | 0.968 | 3.308 | 3.308 | 1.01 | pass | pass |
| | B2 | 2.94 | 0.980 | 2.961 | 2.961 | 1.01 | pass | pass |
| | B3 | 2.94 | 0.975 | 2.969 | 2.969 | 1.01 | pass | pass |
| | R | 2.98 | 0.976 | 3.083 | 3.083 | 1.03 | pass | pass |
| | C | 2.96 | 0.977 | 3.000 | 3.000 | 1.01 | pass | pass |
| 10028 | A | 3.92 | 0.947 | 4.095 | 4.095 | 1.04 | pass | pass |
| | B1 | 3.94 | 0.948 | 4.105 | 4.105 | 1.04 | pass | pass |
| | B2 | 3.92 | 0.950 | 4.101 | 4.101 | 1.05 | pass | pass |
| | B3 | 3.94 | 0.948 | 4.120 | 4.120 | 1.05 | fail U | pass (flag: R's rule relaxed) |
| | R | 4.19 | 0.943 | 4.404 | 4.404 | 1.05 | fail U | pass (flag: rule relaxed to 15 A) |
| | C | 3.97 | 0.948 | 4.141 | 4.141 | 1.04 | pass | pass |
| 10345 | A | 7.31 | 0.859 | 7.858 | 7.858 | 1.07 | pass | pass |
| | B1 | 4.56 | 0.970 | 4.474 | 4.474 | 0.98 | pass | pass |
| | B2 | 6.15 | 0.938 | 6.229 | 6.229 | 1.01 | pass | pass |
| | B3 | 5.16 | 0.965 | 5.100 | 5.100 | 0.99 | fail U | pass (flag: R's rule relaxed) |
| | R | 9.68 | 0.719 | 10.254 | 10.254 | 1.06 | fail U, Q | pass (flag: rule relaxed to 20 A) |
| | C | 7.04 | 0.931 | 7.215 | 7.215 | 1.02 | pass | pass |
| 10444 | A | 3.36 | 0.726 | 102.6 | 7.663 | 2.28 | fail C | pass |
| | B1 | 3.32 | 0.789 | 6.844 | 6.844 | 2.06 | fail C | pass |
| | B2 | 3.32 | 0.755 | 101.8 | 7.602 | 2.29 | fail C | pass |
| | B3 | 3.36 | 0.757 | 7.587 | 7.587 | 2.26 | fail C | pass |
| | R | 3.56 | 0.740 | 102.7 | 7.721 | 2.17 | fail C | pass |
| | C | 3.36 | 0.726 | 102.6 | 7.650 | 2.28 | fail C | pass |

mm first agrees with section 3 within 0.004 A on beta-gal, 10028 and 10345. On T20S every map now takes modelfit's
placement (higher CC_mask than the first study's docking, 0.77-0.82 vs 0.76-0.82), which moves the crossings by
-0.004 to -0.041 A (C: 3.041 -> 3.000 A); no verdict depends on it. On 10444, B1 reads 6.844 A here and 7.31 A (first
shell) / 7.54 A (20 A inward, post-hoc curve job) in the first study at the same CC_mask (0.494); the difference was
not traced. It decides nothing (7.54 A is 2.27 x, also a pass). The table of passes:

| route | old rule | new rule |
|---|---|---|
| A | 4 / 5 (10444: C) | 5 / 5 |
| B1 | 4 / 5 (10444: C) | 5 / 5 |
| B2 | 4 / 5 (10444: C) | 5 / 5 |
| B3 | 2 / 5 (10028, 10345: U; 10444: C) | 5 / 5, 2 sets flagged |
| R | 2 / 5 (10028: U; 10345: U, Q; 10444: C) | 5 / 5, 2 sets flagged |
| C | 4 / 5 (10444: C) | 5 / 5 |

Q' decides nothing on this panel: where a correct comparator exists (beta-gal: the expert 3.129 A and RELION 3.509 A;
10028: RELION 4.994 A) every Celeris route is finer than it; where RELION's map is the wrong fold (T20S, 10444, and
10345, below) Q' = C'.

Calibration and controls:

| row | cc8 (model mask) | mm 20-> | x |
|---|---|---|---|
| deposited maps against their own models (5) | 0.9998-1.000 | 2.089 / 2.826 / 3.356 / 3.607 / 2.666 | 1.00-1.10 |
| negative controls, route A against another set (5) | 0.002-0.215 | 19.8-20.6 (no crossing before 20 A) | - |
| RELION maps of the wrong fold (T20S, 10444) | 0.280, 0.176 | 19.5, 19.2 | 4.6, 2.8 |
| correct maps, every route, beta-gal / T20S / 10028 / 10345 | 0.719-0.980 | | 0.98-1.07 |
| correct maps, 10444 | 0.726-0.789 | 6.84-7.72 | 2.06-2.29 |

The 0.7 fold threshold separates the panel's right and wrong folds (wrong <= 0.28, right >= 0.72), but two right
folds sit within 0.03 of it: route R on 10345 (0.719: a 10.3 A map) and A / C on 10444 (0.726). With 8 A low-passed
maps the correlation in the model mask is limited by the map's own anisotropy (10444: Refine3D's cFAR ~0.01) and by
density the model lacks inside its mask edge.

### Why the crossing is read from 20 A (10444)

The loosened rule asks for the map-model FSC in a soft mask around the model so that the micelle does not count. The first
study's mask already was one (atoms + 3 A, cosine edge 3 A), and the dip stays in it: every 10444 map except B1 and B3
has a map-model FSC of 0.46-0.49 at the 99.6 and 74.7 A shells (box 299 A) and 0.65-0.92 from 60 to 20 A, so a crossing
read from the first shell lands at ~100 A. The deposited map (EMD-0919, masked: a third of its voxels are exactly 0)
scored the same way has no dip (2.67 A), so the dip comes from the Celeris maps, not from the model or the mask: at 75-100 A
the model mask is a shell a few Angstrom thick around the protein, and the low-resolution envelope of these unmasked
maps there includes the detergent / lipid belt in contact with the transmembrane helices. Reading the 0.5 crossing
from 20 A inward removes the two shells and nothing finer; on the other four sets it changes no crossing (mm first =
mm 20-> for every map). It was chosen after the dip was seen, and it is part of the post-hoc rule. A tighter model mask
(atoms + 2 A) or a mask that cuts the transmembrane band were not tried.

The 10444 maps are the right fold and are over-reported: map-model FSC 0.5 is 2.1-2.3 x the corrected masked FSC 0.143,
against 0.98-1.07 x on the other sets. The deposited particles at the deposited poses gave 2.0 x in the panel
(the panel's deposited-pose reference run). Under the old 2 x rule that is a fail; under 2.5 x a pass. Refine3D's `anisotropy` flag and
InitialModel's `class_check` flag were raised on every 10444 route; they stay warnings.

## Amendment 2: RELION 5 unattended (Schemes route), fast settings

RELION 5.0.1 (commit f6d3ad, the cluster's RELION 5 install; CTFFIND 4.1.14), the route that relion_it.py
sets up: the "prep" and "proc" Schemes of the RELION 5.0.1 source (scripts/Schemes/), every job's options read from
the Scheme's own job.star with relion_it.py's values on top, made with `relion_pipeliner` (scripts/autochain_relion.py;
every job's full option list is in relion_route_<set>.json). The Schemes loop and wait for new movies; with all movies
present at the start and one pass of each Scheme they make the jobs below in this order, which the driver makes in one
pass. The user's inputs are those Celeris got: pixel size, kV, Cs, total dose (per frame = total / frames), gain,
binning of super-resolution movies, particle diameter d (relion_it's "longest diameter"), symmetry.

| step | Scheme (job) | settings (relion_it value or the job.star's; *changed for speed or by the comparison*) |
|---|---|---|
| Import | prep (importmovies) | pixel size, kV, Cs, Q0 0.1 |
| MotionCorr | prep (motioncorr) | RELION's own, 5 x 5 patches, B 150, dose weighting, non-dose-weighted sums and power spectra (4 frames) saved, float16, gain and its orientation (below), binning 2 for super-resolution movies; *4 MPI x 4 threads (the Scheme: 1 x 16)* |
| CtfFind | prep (ctffind) | CTFFIND 4.1.14 on MotionCorr's power spectra, box 512, 30-5 A, defocus 0.5-5 um step 500 A, astigmatism 100 A; *8 MPI* |
| Select micrographs | proc (select_mics) | CTF max resolution <= 6 A |
| AutoPick | proc (autopick) | LoG, d / 1.2 .. d (relion_it's default ratio 150 / 180), threshold 0, 4 MPI |
| Extract | proc (extract) | box 1.5 d (even, relion_it's automatic box), scaled to the first of relion_it's small boxes under 3.75 A/px, invert, normalise, float16, no FOM threshold (LoG) |
| Class2D | proc (class2d) | VDAM, 100 classes, 200 mini-batches, mask 1.1 d (relion_it), tau 2, psi 6 deg, offsets 5 / 1 px, one GPU, 12 threads |
| Select particles | proc (select_parts) | class ranker, minimum score 0.25 (relion_it); *ladder 0.15, 0.05 when nothing passes (flag)* |
| gate | proc (CHECK_do_3d) | >= 5,000 selected particles; *passed with fewer (flag: the Scheme would wait for more movies)* |
| InitialModel | proc (inimodel3d) | VDAM, 3 classes, 200 iterations, 15 deg, offsets 6 / 2, tau 4, the stated symmetry (run in C1 and applied: relion_align_symmetry keeps the largest class), mask 1.1 d |
| *Extract again* | *added* | *the selected particles, re-centred, the same 1.5 d box scaled to 1.75 A/px (Nyquist 3.5 A; 3.5-3.7 A for the five sets: 2 x the scaled pixel)* |
| *rescale* | *added* | *the initial model to that grid (relion_image_handler, as the RELION tutorial does)* |
| Refine3D | proc (refine3d) | 7.5 deg start, local 1.8 deg, initial low-pass 40 A, offsets 5 / 1, no solvent-flattened FSC, absolute greyscale, mask 1.1 d, the stated symmetry, *3 MPI ranks (2 workers) on one GPU, 6 threads* |
| *MaskCreate* | *added* | *low-pass 15 A, extend 3 px, soft edge 3 px (the commands in the data files), threshold 0.02; ladder 0.01, 0.005, 0.04, 0.08 when the mask is outside 0.2-50 % of the box (flag)* |
| *PostProcess* | *added* | *automatic B-factor, that mask; the reported resolution = its FSC 0.143* |

The Scheme refines the selected particles at the small 2D box (3.5-3.75 A/px, Nyquist ~7.5 A); the added re-extraction
at 1.75 A/px is a speed limit set for this comparison ("Nyquist 3-4 A for the high-resolution sets") and caps every RELION map at
3.5-3.7 A. Gain orientations (RELION's MotionCorr options): beta-gal = the RELION tutorial's gain as is; T20S = the
EMPIAR-10025 session's gain flipped upside down (relion_estimate_gain against the gain, measured for the panel run:
r 0.56 against 0.50 for the next orientation); 10028 without a gain reference (as in the panel run); 10345 as is (r 0.73); 10444 flipped upside down (r 0.073 against <= 0.035:
weak, the gain is nearly flat). The three panel sets reuse the panel run's MotionCorr and CtfFind jobs
(records/benchmarks/panel-relion.md, made with the options above), linked into the new
projects; beta-gal and T20S were run here. CTF fits: every micrograph passed the 6 A selection on every set (median CTF
max resolution 3.3 A beta-gal, 3.4 A T20S, 2.9 A 10444).

Compute: prep in a CPU LSF job (16 cores), proc in one LSF job per set on one GPU in shared mode (Refine3D's two
worker ranks on one card), 16 cores, at most three GPU jobs at once; scoring (scripts/autochain_rescore.py) inside the
GPU job.

### Results (amendment 2)

Every proc job ran on one RTX 4500 Ada (24 GB, a cluster node), 16 cores; the Celeris runs of the first record ran on one
RTX A5000. Times are RELION's job times as the driver saw them (polled every 10 s, so a 10 s entry means <= 10 s).
`cc8`, `mm 20->` and `x` as in amendment 1; Nyquist of every RELION map 3.48-3.53 A.

| set | micrographs | extracted (LoG) | ranker max score | threshold reached | selected | reported | cc8 | mm 20-> | x | CC_mask | C' |
|---|---|---|---|---|---|---|---|---|---|---|---|
| beta-gal | 24 | 7,486 | 0.41 | 0.25 (13 classes) | 2,679 | 3.49 | 0.969 | 3.509 | 1.01 | 0.86 | correct |
| T20S | 20 | 15,296 | 0.58 | 0.25 (4 classes) | 2,967 | 4.27 | 0.280 | 19.5 (none before 20 A) | 4.6 | 0.17 | wrong fold |
| 10028 | 100 | 16,542 | 0.58 | 0.25 (25 classes) | 7,445 | 4.62 | 0.919 | 4.994 | 1.08 | 0.78 | correct |
| 10345 | 100 | 72,891 | 0.14 | 0.05 (4 classes; ladder) | 3,509 | 22.6 | 0.426 | 19.0 (none before 20 A) | 0.84 | 0.28 | wrong fold |
| 10444 | 100 | 86,115 | 0.11 | 0.05 (20 classes; ladder) | 21,369 | 6.92 | 0.176 | 19.2 (none before 20 A) | 2.8 | 0.24 | wrong fold |

Stage times (s) and compute:

| set | MotionCorr / CtfFind | Class2D | InitialModel | Refine3D | rest of proc | movies to map (min) | LSF GPU job (s) |
|---|---|---|---|---|---|---|---|
| beta-gal | 110 / 10 (run here) | 750 | 881 | 100 | 133 | 33 | 1,935 |
| T20S | 420 / 10 (run here) | 690 | 830 | 110 | 82 | 36 | 1,829 |
| 10028 | 301 / 30 (panel run) | 740 | 900 | 330 | 122 | 41 | 2,395 |
| 10345 | 3,571 / 20 (panel run) | 3,211 | 581 | 160 | 223 | 130 | 4,252 |
| 10444 | 2,121 / 30 (panel run) | 2,951 | 1,481 | 470 | 273 | 122 | 5,097 (two jobs) |

The GPU jobs total 15,508 s = 4.3 GPU-hours on RTX 4500 Ada (each includes ~1-2 min of scoring; 10444's first job
ran to InitialModel, which found no particles, see below, and the second resumed from Class2D's result). MotionCorr
and CtfFind run on CPUs (16 cores). The Celeris routes of the first record took 11.5 / 14.9 / 35.8 / 22.6 / 43.1 min
from movies to a sharpened map by route A on one RTX A5000 (motion correction and CTF on the GPU), beta-gal / T20S /
10028 / 10345 / 10444; RELION's route took 33 / 36 / 41 / 130 / 122 min with binned refinement. The cards differ;
the times are not a speed comparison of the two programs at equal settings.

Failures and their checks (each a RELION result after the inputs were checked):

- Driver problems, fixed before the runs that count (not RELION's): RELION 5.0.1's pipeliner refuses option labels of
  older versions that the Scheme's ctffind job.star still names (use_gctf ...): the driver now drops every label the
  pipeliner rejects; relion_refine stopped at "cannot execute: rm -rf" on the node's shared default scratch folder because
  another user's files were in it: every job now copies particles to a folder of its
  own. A Select that keeps no particle writes an optics table only, which the driver first counted as one particle
  (10444's first job then started InitialModel on an empty selection); fixed, and the job was resubmitted.
- T20S, wrong fold at a reported 4.27 A. Inputs checked: pixel size, kV, Cs, dose, gain orientation and diameter as
  Celeris got them and as the RELION panel run (panel-relion.md) used; all 20 micrographs fit CTF to 3.4 A (median); the 2D classes are
  clean proteasome top and side views (looked at). The class ranker at 0.25 kept 4 of 100 classes (one top view at
  0.58, two side views at 0.31, one top view at 0.29; 2,967 particles), and InitialModel (3 classes, C1, then D7
  applied to the largest) made a 7-fold barrel without the four stacked rings; Refine3D from it kept the wrong
  structure and reported 4.27 A. In the RELION panel run, on the panel's 100-movie subset of the same session, the same route was
  correct (3.18 A).
- 10345, wrong fold (22.6 A). The ranker's best class scored 0.14, so 0.25 and 0.15 kept nothing and the ladder went to
  0.05 (4 classes, 3,509 particles); the RELION panel run was wrong too (0.1: 7,332 particles, 29.8 A).
- 10444, wrong fold at a reported 6.92 A. Best class 0.11; at 0.05 20 classes, 21,369 particles; the RELION panel run
  was wrong too (0.1: 613 particles).
- Scheme deviations that a person running relion_it would not see: the ranker ladder below 0.25 (relion_it stops and
  waits), the 5,000-particle gate passed with fewer (beta-gal, T20S, 10345: the Scheme would wait for more movies), the
  re-extraction at 1.75 A/px, MaskCreate's threshold ladder (not needed on any set: 0.02 gave 4-10 % of the box).
  Each is a flag; none is a user choice.

## Comparison and verdict (amendments 1 and 2)

Map-model FSC 0.5 read from 20 A inward (A); RELION's own Nyquist 3.48-3.53 A caps its maps (both values floored at it
for Q'); "wrong" = cc8 < 0.7.

| set | Celeris A | B1 | B2 | B3 | R | C | expert | RELION Schemes |
|---|---|---|---|---|---|---|---|---|
| beta-gal | 2.981 | 2.981 | 2.980 | 2.982 | 3.010 | 2.996 | 3.129 | 3.509 (Nyquist 3.49) |
| T20S | 2.969 | 3.308 | 2.961 | 2.969 | 3.083 | 3.000 | - | wrong (4.27 reported) |
| 10028 | 4.095 | 4.105 | 4.101 | 4.120 | 4.404 | 4.141 | - | 4.994 |
| 10345 | 7.858 | 4.474 | 6.229 | 5.100 | 10.254 | 7.215 | - | wrong (22.6) |
| 10444 | 7.663 | 6.844 | 7.602 | 7.587 | 7.721 | 7.650 | - | wrong (6.92) |
| passes (new rule) | 5 / 5 | 5 / 5 | 5 / 5 | 5 / 5 (3 flags) | 5 / 5 (2 flags) | 5 / 5 | | 2 / 5 correct |

- Where RELION's unattended route gave the right fold (beta-gal, 10028), every Celeris route is finer against the
  model: on beta-gal at RELION's Nyquist the two tie (2.98 -> 3.49 vs 3.51 A, 0.6 %), and at full resolution Celeris'
  maps are 0.15 A finer than the expert-selected RELION tutorial map (2.98 vs 3.13 A); on 10028 4.10-4.40 vs 4.99 A
  (RELION 3.5 A Nyquist does not limit it there). Q' therefore passes everywhere; it would have to be measured against
  a correct RELION map on T20S, 10345 and 10444, which this route did not give.
- RELION's route failed on 3 of 5 sets with all user inputs equal. On each failure the class ranker's threshold kept
  a few classes (T20S) or nothing until 0.05 (10345, 10444): the ranker, not the CTF or the picking, is where the route
  loses the particle set, as in the RELION panel run. A person using relion_it would see the ranker keep nothing and
  intervene; the route as unattended cannot.
- Decision rule of section 1, applied to the new verdicts (post hoc): A, B1, B2 and B3 pass all five sets. The fewest
  jobs is A. B2 is better than A by more than max(0.2 A, 5 %) on 10345 (6.23 vs 7.86 A) and not worse by that on any
  set. B1 is better on 10345 (4.47 A) but worse on T20S by 0.34 A (decoys took good particles), so it is out. B3 is
  better than B2 on 10345 (5.10 vs 6.23 A) and not worse anywhere; read literally, the rule takes B3. B3 = route R's
  automatic 2D selection (the Live rule, which relaxed itself on 10028 and 10345: flags) -> InitialModel -> Refine3D ->
  HeteroRefine with decoys; it has more jobs than B2 and its only advantage is on 10345, where one run per route was
  made and R itself gave 7.90 A in the panel re-run at b593e6df and 10.25 A here (seed spread not measured).
- Proposal (not made): "Movies to a map, unattended" = Movies to 2D classes -> InitialModel on the Class2D job itself
  -> Refine3D -> Sieve -> Refine3D -> Sharpen (route B2), opt-in, with the 10444-style over-reported resolution left as
  the Refine3D `anisotropy` warning. Before adding it: a second seed of B2 and B3 on 10345, since the B2 / B3 choice
  rests on one set and one run; and a decision to accept the post-hoc rule, since only it lets 10444 pass.

EMPIAR-10444, route B3 (checked against the per-set run record on the cluster, `runs/10444.json` and the driver's
`autochain_verdicts.json`): the run holds no intervention, and route R's stages, counted against B3 by amendment (2),
hold none either; B3's U is true there. The earlier "fail C, U" / "flag: R's map" on this set was wrong and is
corrected in the tables above and in both verdict files: B3 failed C only, and two of its sets (10028, 10345) are flagged.

## Repeat at 1cfcef747 (the 0.4.4 code)

The amendment-1 rule applied the same way to the six routes' maps of the repeat at 1cfcef747, with the first run's RELION
rows (data: records/data/auto-chain-rc-044/rescore_verdicts.json; table in auto-chain-rc.md, section "Repeat at
1cfcef747"). Route C passes all five sets; A, B1, B2, B3 and R pass four each: their maps of EMPIAR-10345 are of another
fold (map-model FSC 0.5 read from 20 A 13.6-19.7 A, correlation with the deposited map at 8 A 0.47-0.49). EMPIAR-10444,
route A: 7.542 A, 2.35 times the reported 3.21 A; all six 10444 maps pass (correlation 0.79-0.94).
