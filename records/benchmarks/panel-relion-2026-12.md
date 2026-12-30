# EMPIAR panel: RELION 5 default route against Celeris: 3 of 8 correct against 6 of 8

> FSC note (added after the runs): Celeris resolutions here from jobs with the job parameter `fsc_leakage` 1 / 2 are the leakage-corrected FSC (the headline); relion_postprocess reads up to 0.15 A finer in tight masks (its number: `resolution_relion_a`, recorded by jobs made after this note was added). Numbers below are as measured.

Question: on the same 8-entry EMPIAR panel (records/benchmarks/panel-rerun.md), the same 100 movies per entry and the
same stated user inputs, how often does RELION's default route give a correct map, compared with Celeris' default arm
run at the same time (records/benchmarks/panel-rerun-2026-12-02.md: 6 of 8)? Machine-readable:
records/data/panel-relion-2026-12.json. Harness: scripts/panel_relion.py (route + scoring, one entry),
scripts/panel_relion_report.py (collection). Cluster folder: <private>. No
earlier RELION run of the panel existed.

## Method

- RELION 5.0.1 (commit f6d3ad, the cluster's RELION 5 install; the cluster's other RELION install is RELION 2 built
  against CUDA 9 and does not start), CTFFIND 4.1.14, class ranker from RELION 5's Python environment. Topaz not used: the RELION
  5 tutorial picks with LoG first and trains Topaz later; the pretrained-Topaz shortcut is not its route.
- Every job was made by `relion_pipeliner --addJob` with only the options below set, so its command line is the GUI's
  with GUI defaults otherwise (commands recorded in route.json):
  Import -> MotionCorr (RELION's own, dose weighting, 5 x 5 patches, B 150, binning 2 for the two super-resolution
  sets) -> CtfFind (power spectra from MotionCorr) -> AutoPick LoG (0.8 d to d, d = the stated diameter) -> Extract
  (the Celeris arm's box in pixels, rescaled to ~3.5 A/px as the tutorial does) -> Class2D (VDAM, 100 classes as in the
  tutorial, 200 mini-batches, mask 1.2 d) -> Select (class ranker, threshold 0.5 = the GUI default) -> InitialModel
  (VDAM, run in C1, the stated symmetry applied by relion_align_symmetry) -> Extract again (selected particles,
  re-centred, the Celeris box; rescaled to 384 px when larger: 10216 576 -> 384 px, 10028 450 -> 384 px) -> Refine3D
  (stated symmetry, solvent-flattened FSC, the initial model rescaled with relion_image_handler as in the tutorial,
  3 MPI ranks) -> MaskCreate (GUI defaults) -> PostProcess (automatic B, no MTF).
- Deviations, each recorded per entry: (1) the class ranker at 0.5 kept no particles on 10097, 10216, 10345, 10444 and
  10671; the threshold was lowered to the tutorial's 0.21, then 0.1, until >= 1,000 particles were kept (10444 still
  kept only 613 at 0.1); (2) MaskCreate's default 0.02 gave an empty or near-empty mask (< 0.2 % of the box) on 10025,
  10216 and 10444; the threshold was lowered to 0.01, then 0.005; (3) gain orientation: relion_estimate_gain on ~20
  movies correlated with the deposited gain in each orientation (the user's knowledge of the detector, measured):
  10025 flip upside down (r 0.56 against 0.50 for the next), 10345 and 10671 as is (0.73, 0.78), 10444 flip upside
  down with weak evidence (0.073 against <= 0.035; a nearly flat gain); 10097's session has no gain reference and
  RELION's own estimate from the 100 movies was used (Celeris estimated one too); (4) RELION's particle copies went to a
  per-job scratch folder: the site's default scratch folder is shared by every RELION job, and another user's
  job overwrote this route's copies there (two runs failed this way and were resumed).
- 10031 (helical) was not run: RELION 5 has no automatic filament picking from a stated width without hand steps (LoG
  picks blobs, helical template picking needs 2D references, Topaz filament picking needs a trained model).
- Compute: CPU stages (MotionCorr, CtfFind, AutoPick, Extract) in an LSF job on 16 cores, then the GPU stages and the
  score in a second LSF job on one RTX 4500 Ada in shared mode (Refine3D's two worker ranks on one card; the queue's
  exclusive mode refuses the second rank), 16 cores. Celeris ran its whole chain on one RTX 4500 Ada and 8 cores.
- Scoring: the Celeris panel scorer unchanged (e2e_bench.score on RELION's two unfiltered half maps and its mask, the
  deposited model docked both hands; modelfit's global search when the docked map-model FSC 0.5 is coarser than 10 A).
  Reported = PostProcess FSC 0.143. Correct = map-model FSC 0.5 <= 2 x reported AND <= 12 A.

## Results

| EMPIAR | RELION reported / map-model FSC 0.5 (A) | CC_mask | correct | Celeris reported / map-model | CC_mask | correct | RELION route min / GPU h | Celeris min / GPU h |
|---|---|---|---|---|---|---|---|---|
| 10025 T20S (D7) | 3.18 / 3.40 | 0.71 | yes | 2.69 / 2.79 | 0.82 | yes | 102 / 1.34 | 23 / 0.37 |
| 10216 apoferritin (O) | 2.33 / 2.51 | 0.80 | yes | 2.13 / 2.09 | 0.83 | yes | 84 / 1.12 | 33 / 0.43 |
| 10028 80S ribosome (C1) | 15.5 / 16.6 | 0.33 | no (right fold, coarser than 12 A) | 4.19 / 4.46 | 0.77 | yes | 55 / 1.43 | 31 / 0.46 |
| 10097 HA trimer, tilted (C3) | 8.83 / 8.66 | 0.63 | yes | 3.49 / 4.60 | 0.73 | yes | 194 / 2.17 | 35 / 0.57 |
| 10671 CGRP receptor (C1) | 29.5 / 14.4 | 0.16 | no (placement undecided) | 10.22 / 18.6 | 0.24 | no | 147 / 1.80 | 25 / 0.41 |
| 10345 integrin + 2 Fabs (C1) | 29.8 / 27.6 | 0.18 | no (wrong) | 7.04 / 7.90 | 0.46 | yes | 119 / 1.02 | 20 / 0.33 |
| 10444 CALHM1 (C8) | 29.9 / 35.4 | 0.07 | no (wrong) | 3.32 / 6.69 | 0.58 | no (2.015 x) | 96 / 1.02 | 34 / 0.55 |
| 10031 MAVS (helical) | not run | - | - | 4.26 / 7.12 | 0.79 | yes | - | 64 / 0.36 |

Count: RELION 3 of 8 correct (10025, 10216, 10097; 10031 not run), Celeris 6 of 8. On every entry where both are
correct Celeris' map is finer against the model (2.79 vs 3.40, 2.09 vs 2.51, 4.60 vs 8.66 A). RELION route minutes
are the sum of its job times (MotionCorr on 16 CPU cores is 5-60 min of them); RELION GPU hours are the LSF time of
the GPU job, scoring (up to 28 min) included, as for Celeris. Total RELION GPU time 9.9 GPU-hours (0.4 of them in failed
attempts), plus 4.5 h of 16-core CPU jobs.

Particles (extracted -> kept by the class ranker = refined): 10025 72,326 -> 13,573; 10216 20,583 -> 7,547 (0.21);
10028 17,164 -> 3,347; 10097 118,836 -> 38,918 (0.21); 10671 132,746 -> 23,276 (0.21); 10345 77,069 -> 7,332 (0.1);
10444 90,791 -> 613 (0.1). Celeris refined 47,651 / 12,776 / 7,400 / 70,406 / 44,768 / 22,418 / 44,912 on the same
entries.

## Where each failed

- 10028: the class ranker kept 3,347 of 17,164 ribosomes and Refine3D stopped at 15.5 A; the map has the right fold
  (fit cc 0.47 against 0.20 for the other hand; 18.3 A masked FSC 0.5 against EMD-2660) but is coarser than the 12 A
  rule. Celeris kept 7,400 and reached 4.19 A.
- 10671: poor in both programs. RELION reports 29.5 A, the global fit places the model at 14.4 A with the hands
  undecided (fit cc 0.359 against 0.354); Celeris 10.2 / 18.6 A, also undecided.
- 10345: the ranker kept nothing at 0.5 and 0.21; at 0.1 7,332 particles gave a 29.8 A map that the model does not fit
  (27.6 A, fit cc 0.369 against 0.364). Celeris: correct at 7.04 / 7.90 A.
- 10444: the ranker kept 613 particles at 0.1; 29.9 A, no fit (CC_mask 0.07). Celeris: the right fold at 6.69 A for a
  reported 3.32 A (2.015 x, one shell over the rule).
- Selection is where RELION's default route lost most: the class ranker at its default threshold kept no particles on
  5 of 7 entries, and at the tutorial's lower thresholds kept 0.7-33 % of the extracted particles (Celeris' rule kept
  47-83 %).

## Warnings

RELION printed nothing that names a possibly wrong map on any entry. The only map-related warning was PostProcess's
"the unmasked FSC extends beyond the solvent-corrected FSC ... you may want to adjust your mask" on 10345 (a wrong
map); the others were Refine3D's early-iteration "angular accuracy is worse than 10 degrees" (also on the correct
10216 and 10097), FFT-size and pixel-size notices. Its incorrect maps report 15-30 A, so a user would see them as poor
rather than wrong; 10671's 14.4 A model fit is finer than its own reported 29.5 A. Celeris flagged both of its
incorrect maps (10444 anisotropy, 10671 mask correlation; panel-rerun-2026-12-02.md S2).

## Caveats

- One run per entry; RELION's VDAM and class ranker are stochastic, and the 2D-class choice in particular would move
  with a second run. A user who inspects the classes would keep more particles than the ranker did.
- Like for like in inputs and boxes, not in hardware: RELION's CPU stages had 16 cores and its GPU stages shared one
  card between two Refine3D ranks; Celeris used one card and 8 cores. RELION's 10216 and 10028 refinements ran at a
  coarser pixel (0.776 and 1.570 A) than Celeris' (0.582 and 1.34 A); neither map was limited by Nyquist.
- The deviations above (class-ranker threshold, MaskCreate threshold, measured gain orientation) are what a user
  following the tutorial would do; with the strict defaults 5 of the 7 RELION routes stop at an empty selection.
