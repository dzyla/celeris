# cryoSPARC arm of the controlled speed comparison (addendum to records/benchmarks/speed-controlled.md)

> CryoSPARC (Structura Biotechnology) was run under its academic licence for the comparisons reported here.

Runs 2026-12-12 23:56 - 2026-12-13 01:05. Protocol: the section "Protocol" at the end of this page (written before the first timed job;
revision B appended during arm A, before any arm-B job). Data: records/data/speed-controlled-cryosparc-2026-12.json
(every job: times, conditions, counts; the Celeris control's steps and settings; the common tool's configurations and
outputs; local paths replaced by <data>, <run>, <run1>, <score> and <cryosparc_project>). The run's driver logs and the
W1 sampler's 10-s log stay with the run's files.

## Set-up
- Machine: W1 (RTX PRO 4000 Blackwell workstation): AMD Threadripper PRO 9955WX (16 cores / 32 threads; the same CPU
  model as W2), 122.9 GB RAM, local NVMe, driver 615.71.09. One RTX PRO 4000 Blackwell (24 GB, 145 W limit), nvidia-smi
  index 2 = cryoSPARC GPU id 2; every GPU job was seen on that card (sampler: job process tree on card 2, none
  elsewhere). The card was held in W1's Celeris GPU ledger for the cryoSPARC runs.
- Software: cryoSPARC v5.0.6 (master and worker on W1), driven through cryosparc-tools 5.0.3; project P2, new
  cryoSPARC workspaces 14 (arm A) and 15 (arm B) [uids in the data file]; Celeris release candidate 498ac64f, PyTorch
  2.14.1+cu130 for the same-card Celeris control.
- Inputs: the record's 24 EMPIAR-10204 TIFF movies and gain (md5-identical copies on W1's NVMe); 0.885 A/px, 200 kV,
  Cs 1.4 mm, 30.648 e/A^2, amplitude contrast 0.1, gain flipped in y (the orientation an earlier cryoSPARC gain test on
  these movies chose). Movies evicted from the page cache before each run (fincore: 0 bytes cached after).
- Hardware difference to the record: the record's Celeris and RELION arms ran on W2's RTX 5090. The cryoSPARC master
  and its usable worker are on W1, so the cryoSPARC arm ran on an RTX PRO 4000; the Celeris chain was therefore run
  again on the same W1 card (same driver script run_celeris.py, same inputs, cold) as the like-for-like control. On
  this card Celeris jobs take ~1.8-2.2x their RTX 5090 time (as in gpu-scaling.json: refine_C 415 vs 185 s).

## Arms
- Arm A (protocol as first written: one blob-picking round). Blob Picker 150-180 A gave 6,042 picks (252 per
  micrograph; Celeris picks 10,299-11,139 on the same movies); the pick rule kept 4,206; 3,372 were extracted; the
  2D classes reached 11.3 A at best, so the Select 2D rule kept 3 classes / 549 particles at its 15 A step. Ab initio
  and NU Refinement 1 ran (NU 1: 6.45 A, FSC 0.5 at 11.6 A); Global CTF Refinement then stopped by design (its fit
  limit is 10 A and the half maps reach FSC 0.5 only at 12.1 A: "The maximum CTF Refinement fit resolution ..."). Arm A
  did not reach a final map: 558.3 s summed job time to that point. Not usable for Fig. 2a.
- Arm B (revision B: cryoSPARC's introductory-tutorial route, blob picks -> 2D -> template picks -> 2D; the
  analogue of the record's RELION replay, LoG -> 2D -> Topaz). Complete; used below.

## Arm B per job (W1, one RTX PRO 4000; s)
Job s = cryoSPARC started_at -> completed_at; queue->done = queued_at -> completed_at (adds cryoSPARC's launch latency,
2-5 s per job: the analogue of the record's wall time around a call); rule steps = the driver's clock. Load = 1-min
load average (includes the job's own threads); other cores = CPU use of all processes but cryoSPARC jobs, sampled
every 10 s; no other compute process was on card 2 at any sample of any step; mem = card 2's memory at the samples.

| Step | Job | Job s | Queue->done s | Load | Other cores | Mem GB | Result |
| :-- | :-- | --: | --: | --: | --: | --: | :-- |
| Import Movies | J509 | 5.0 | 7.6 | 5.3 | 1.0 | 0.0 | 24 movies |
| Patch Motion Correction | J510 | 50.4 | 53.4 | 3.9 | 1.0 | 1.9 | 24 micrographs |
| Patch CTF Estimation | J511 | 35.7 | 38.9 | 2.7 | 1.0 | 1.1 | |
| Blob Picker (150-180 A) | J512 | 10.7 | 13.2 | 2.4 | 1.4 | 0.6 | 6,045 picks |
| Pick rule (NCC >= P25, power P5-P95) | J513 | 1.5 | 1.5 | 2.3 | 1.3 | - | 4,209 kept |
| Extract 384 -> 96 px | J514 | 14.1 | 17.6 | 2.0 | 1.2 | 3.4 | 3,375 |
| 2D Classification (K 50) | J515 | 109.2 | 112.1 | 2.5 | 0.5 | 1.3 | |
| Select 2D rule + templates | J516 | 2.9 | 2.9 | 2.4 | 1.0 | - | 4 classes, 686 particles (templates) |
| Template Picker (180 A) | J518 | 11.9 | 14.5 | 2.3 | 1.1 | 0.3 | 13,272 picks |
| Pick rule | J519 | 1.4 | 1.4 | 2.1 | 1.5 | - | 9,065 kept |
| Extract 384 -> 96 px | J520 | 13.8 | 16.7 | 2.1 | 1.5 | 0.3 | 7,359 |
| 2D Classification 2 (K 50) | J521 | 123.8 | 127.2 | 2.4 | 0.7 | 1.3 | |
| Select 2D rule | J522 | 1.4 | 1.4 | 2.6 | 1.1 | - | 11 classes (<= 10 A), 3,660 |
| Ab-Initio (1 class, C1) | J523 | 151.3 | 154.5 | 3.6 | 0.7 | 0.5 | |
| Extract re-centred 360 -> 256 px | J524 | 17.6 | 20.5 | 3.5 | 1.4 | 4.1 | 3,657 |
| NU Refinement 1 (D2) | J525 | 201.7 | 204.6 | 6.9 | 0.7 | 4.1 | 3.00 A (first map) |
| Global CTF Refinement | J526 | 10.4 | 13.3 | 7.3 | 1.9 | 0.3 | |
| Local CTF Refinement | J527 | 12.4 | 14.7 | 6.7 | 2.0 | 0.3 | |
| NU Refinement 2 (D2) | J528 | 194.3 | 197.5 | 8.3 | 0.6 | 2.7 | 2.94 A |
| Reference Based Motion Correction | J529 | 468.1 | 470.8 | 4.2 | 0.8 | 1.5 | 3,656 |
| NU Refinement 3 (D2) | J530 | 354.0 | 356.9 | 11.6 | 4.9 (max 11.6) | 4.1 | 2.86 A, B -44 |
| Sharpening Tools (B -44.0) | J531 | 14.7 | 17.7 | 15.1 | 8.5 (max 11.6) | 0.3 | final map |

Conditions: clean by the record's rule (no foreign compute process on the card; other processes' mean CPU < 10 of 32
threads) for every step. From 00:33 a GPU test suite of another user ran on W1's cards 0 and 1 (CPU 3-11 threads): it
overlaps NU 3 and Sharpening Tools only (means 4.9 and 8.5 threads, below the rule's 10). NU 3 is slower than NU 1 / 2
mainly because RBMC writes the particles at the movies' pixel (box 360 at 0.885 A instead of 256 at 1.2445 A; NU 3
iterations 80-96 s); a contention effect on it cannot be excluded and was not re-timed (the rule did not call for it).
Condition-gate waits: 4.5 s in arm B (30.8 s in arm A, a cryoSPARC job process still exiting on the card).

## Totals (one GPU)

| | cryoSPARC 5.0.6, arm B (W1, RTX PRO 4000) | Celeris 498ac64f (W1, same card) | Celeris record (W2, RTX 5090) | RELION 5 record (W2, RTX 5090) |
| :-- | --: | --: | --: | --: |
| Summed job time | 1,806.3 s (30.1 min) | 534.7 s job s; 553.3 s wall around calls (9.2 min) | 280.5 s; 299.9 s wall (5.0 min) | 2,380.5 s without Polish training (39.7 min) |
| Summed, Fig. 2a convention (queue->done / wall around calls) | 1,858.9 s (31.0 min) | 553.3 s (9.2 min) | 299.9 s (5.0 min) | 2,380.5 s (39.7 min) |
| Elapsed, first input to final map | 1,907.6 s (31.8 min); 1,903.1 s without gate waits (a) | 557.0 s | 302.7 s | not measured in one piece |
| First refined map | NU 1: 788.0 s queue->done summed (13.1 min), 3.00 A | Refine3D 1: 345.3 s (5.8 min), 3.01 A | 180.0 s (3.0 min), 3.03 A | 1,339.7 s (22.3 min), 3.12 A |
| Human steps | 0 (picks and 2D selection by written rules) | 0 | 0 | 1 (scripted) |
| Particles in the final map | 3,655 | 5,391 | 4,383 | 4,501 |
| Own resolution, final | 2.86 A (NU 3 GSFSC, auto-tightened mask, cryoSPARC's corrected curve); FSC 0.5 3.33 A | 2.82 A (Sharpen, B -55) | 2.92 A (B -50) | 2.92 A (B -6.2) |

(a) The driver polls each job every 5 s and checks conditions between jobs: 48.7 s of the elapsed time is not in any
job's queue->done span.

Stage by stage (min; the stages and step-to-stage rule of fig2_speed.py; cryoSPARC re-centred extraction counted as
picking / extraction, RBMC as polishing, Sharpening Tools as refinement):

| Stage | cryoSPARC (W1) | Celeris (W1) | ratio | Celeris (W2) | RELION (W2) |
| :-- | --: | --: | --: | --: | --: |
| Motion, CTF | 1.67 | 0.88 | 1.9x | 0.49 | 1.76 |
| Picking, extraction | 1.42 | 0.61 | 2.3x | 0.49 | 5.67 |
| 2D classes | 4.06 | 1.74 | 2.3x | 0.86 | 4.39 |
| Initial model, 3D classes | 2.58 | 1.58 | 1.6x | 0.82 | 6.92 |
| Refinement, CTF refinement | 13.41 | 3.75 | 3.6x | 1.81 | 18.90 |
| Polishing | 7.85 | 0.66 | 11.9x | 0.52 | 2.03 |
| Total | 30.98 | 9.22 | 3.4x | 5.00 | 39.67 |

Celeris same-card control (W1, card 2, cold, run 2 used): per step wall s ImportMovies 0.3, MotionCtf 52.6, Pick 17.6
(10,299 picks), Extract 6.6, Class2D 102.0, Select auto 2.3 (6,028), InitialModel 94.8 (7.23 A), Extract re-centred
12.5 (5,397), Refine3D 1 56.6 (3.01 A), CtfRefine 43.5, Refine3D 2 57.7 (2.87 A), Polish 39.6 (5,391), Refine3D 3 55.8
(2.82 A), Sharpen 11.4 (2.82 A, B -55). Other users' CPU (that test suite + a CI runner) 3.9-9.1 threads per
step, 11.5 in Extract re-centred (12.5 s); no foreign process on card 2. Run 1 (same code, 20 min earlier, heavier
load from that suite; own and foreign CPU not separable in its sampling): 563.7 s wall, 3.01 / 2.87 / 2.82 A - within
2 % of run 2.

## Map quality (common tool)
scripts/csbench_score.py (release-candidate tree) --no-refine --dock-once, D2, model 6CVM, band 4.0-3.0 A, frame =
RELION's (as the record's first frame), one common mask from the summed half maps of all five maps (1,378 nm^3),
matched B -41.9 A^2; hand check on RELION's map cc 0.93 vs 0.38 mirrored. FSC 0.143 by RELION's shell rule,
interpolated in brackets.

| Map | FSC 0.143 | FSC 0.5 | Mean FSC 4.0-3.0 A | cFAR | Map-model FSC 0.5, masked | Mean map-model FSC 4.0-3.0 A (own docking / one docking) |
| :-- | :-- | --: | --: | --: | --: | :-- |
| RELION 5 (W2, R2) | 2.92 (2.92) | 3.43 | 0.474 | 0.70 | 3.04 | 0.677 / 0.689 |
| Celeris record (W2, cold) | 2.92 (2.92) | 3.50 | 0.466 | 0.76 | 3.01 | 0.689 / 0.687 |
| Celeris control (W1) | 2.85 (2.84) | 3.54 | 0.543 | 0.75 | 2.98 | 0.722 / 0.721 |
| cryoSPARC arm B, NU 3 (J530) | 2.98 (2.97) | 3.54 | 0.445 | 0.64 | 3.01 | 0.709 / 0.697 |
| cryoSPARC, raw halves at NU 3's poses (J532, untimed) | 2.98 (2.97) | 3.54 | 0.438 | 0.64 | 3.04 | 0.701 / 0.698 |

Second frame (cryoSPARC's NU 3 map as the reference; every other map rotated into it; common mask 1,380 nm^3, matched
B -41.5; hand check cc 0.89 vs 0.31):

| Map | FSC 0.143 | FSC 0.5 | Mean FSC 4.0-3.0 A | Map-model FSC 0.5, masked | Mean map-model FSC 4.0-3.0 A (own / one docking) |
| :-- | :-- | --: | --: | --: | :-- |
| cryoSPARC arm B, NU 3 | 2.98 (2.97) | 3.54 | 0.442 | 3.01 | 0.706 / 0.709 |
| RELION 5 (moved) | 2.92 (2.92) | 3.43 | 0.473 | 3.01 | 0.722 / 0.726 |
| Celeris record (moved) | 2.92 (2.91) | 3.50 | 0.466 | 2.98 | 0.728 / 0.725 |
| Celeris control W1 (moved) | 2.85 (2.84) | 3.54 | 0.544 | 2.90 | 0.765 / 0.760 |
| cryoSPARC raw halves (J532) | 2.98 (2.97) | 3.54 | 0.435 | 3.03 | 0.702 / 0.705 |

cryoSPARC's NU half maps are regularised (adaptive filtering), its own 2.86 A is in its auto-tightened mask; in the
common mask both its NU halves and the raw halves reconstructed at the same poses (Homogeneous Reconstruction Only,
2.95 A by cryoSPARC) read 2.98 A. By map-model FSC against 6CVM the map values move by up to 0.04 with the frame
(interpolation of the moved maps), as the record found (0.001-0.033); within each frame the cryoSPARC map reads
0.697-0.709 against 0.687-0.726 for RELION and the record's Celeris map and 0.721-0.760 for the W1 Celeris map. The
cryoSPARC map is the coarsest of the four by the common-mask half-map FSC (2.98 A, band mean 0.44 vs 0.47-0.54) with
the fewest particles (3,655).

## Deviations and notes
- Arm A (protocol as first written) failed before a final map: its single blob round gave too few good particles for
  cryoSPARC's Global CTF Refinement. Revision B (the tutorial's two picking rounds) was written down during arm A,
  before arm A's map or any arm-B job; arm B used the same rules, gate and scoring. Arm B is one run.
- cryoSPARC's interactive steps (Inspect Picks, Select 2D) were replaced by fixed rules applied with cryosparc-tools
  (they cost 1.4-2.9 s each, counted). A user setting sliders by eye adds minutes of human time not counted for any
  program here; the RELION arm's human step (a Class3D choice) is likewise scripted.
- The tutorial's Micrograph Denoiser and Micrograph Junk Detector were not used (not in the other arms' routes); the
  tutorial uses Homogeneous Refinement and no CTF refinement / RBMC - here NU Refinement, Global / Local CTF
  Refinement and RBMC follow the record's RELION order so that all arms do the same kind of work.
- Not the record's card: the cryoSPARC arm ran on W1's RTX PRO 4000 (the cryoSPARC master and worker are there); the
  comparison to make is with the Celeris control on the same card. A cryoSPARC arm on W2's RTX 5090 was not run.
- The sampler's cryoSPARC job classification missed the first 1.5 jobs of arm A (fixed 23:58:30); those jobs are
  recognised afterwards by their command line, and arm B is fully covered.
- No two-GPU arm (none exists in the record on W1).
- cryoSPARC's SSD particle cache was on (its default); the extracted stacks were cached during the run itself and
  counted in the job times.

## Fig. 2a proposal (for the coordinator; the paper and fig2_speed.py were not edited)
The panel compares summed wall time per step on one card. Adding cryoSPARC fairly needs the same card, so:
1. Left panel: four bars in two groups labelled by card - "RTX 5090": RELION 5 39.7 min (first map 22.3), Celeris 5.0
   (3.0); "RTX PRO 4000": cryoSPARC 5 31.0 min (first map 13.1, NU 1 at 3.00 A), Celeris 9.2 (5.8). Same bar style,
   cryoSPARC in its own program colour (cs.CS or a new cs.CRYOSPARC / CS_TEXT pair beside REL / CEL), amber first-map
   ticks as now, the card name as a small grey group label left of the bars. x-axis 0-46 min stays.
   Text for the legend: "cryoSPARC 5.0.6 and the second Celeris run on one RTX PRO 4000 Blackwell (cryoSPARC's
   tutorial route with template picking, NU refinement, global / local CTF refinement and reference-based motion
   correction); RELION 5 and the first Celeris run on one RTX 5090."
2. Right panel (time per stage, log scale): add cryoSPARC as a third marker (square, its colour) on each row, and
   Celeris on W1 as a hollow circle; second factor column "cryoSPARC / Celeris, same card": 1.9x, 2.3x, 2.3x, 1.6x,
   3.6x, 12x (total 3.4x) next to the existing RELION / Celeris column (4x, 12x, 5x, 8x, 10x, 4x). If the panel gets too
   busy, keep only the totals in the left panel and the cryoSPARC / Celeris (W1) factor column.
3. Data: add to records/data/speed-controlled.json a "cryosparc" block (machine W1 card, steps with queue_to_done_s
   and job_s, summed 1,858.9 / 1,806.3 s, first_map 788.0 s / 3.00 A, final 2.86 A own / 2.98 A common tool, particles
   3,655) and a "celeris_w1" block (run 2 steps, summed wall 553.3 s, first_map 345.3 s / 3.01 A, final 2.82 A own),
   from the data file; fig2_speed.py's speed_data() then reads them with the same stage_of() rules (step names:
   map "Patch Motion" / "Patch CTF" -> motion, "Blob Picker" / "Template Picker" / "Pick rule" / "Extract" -> pick,
   "2D Classification" / "Select 2D" -> class2d, "Ab-Initio" -> initialmodel, "NU Refinement" / "Global CTF" / "Local
   CTF" / "Sharpening" -> refine3d / ctfrefine / sharpen, "Reference Based Motion Correction" -> polish).
4. Sentence for the text: on one RTX PRO 4000 Blackwell, cryoSPARC 5.0.6 took 31.0 min from movie import to the
   sharpened map (first refined map 13.1 min, final 2.86 A by its own FSC, 2.98 A in the common mask) and Celeris
   9.2 min (5.8 min, 2.82 A / 2.85 A); map-model FSC against 6CVM 0.697 and 0.721 (one docking).

## Protocol (as written before the runs; revision B appended during arm A)

Written 2026-12-12 before the first timed job (only a never-queued spec-check job, P2 J496 in cryoSPARC workspace 13, existed).
Companion to records/benchmarks/speed-controlled.md (C5). Nothing below is changed after a result is seen; any
deviation is listed above as a deviation.

### Machine, card, software
- W1 (RTX PRO 4000 Blackwell workstation): AMD Threadripper PRO 9955WX (16 cores / 32 threads, the same CPU model as
  W2), 122 GB RAM, local NVMe. One RTX PRO 4000 Blackwell (24 GB, 145 W limit): nvidia-smi index 2 = cryoSPARC GPU id 2
  (cryoSPARC orders the cards fastest first: id 0 = nvidia-smi 1, the RTX PRO 6000, never used). The card actually
  used is confirmed with nvidia-smi (the job process on that card's UUID) after each GPU job is queued.
- cryoSPARC v5.0.6 (master and worker on W1), driven by cryosparc-tools 5.0.3 from a second machine (the driver only
  sends API calls). Project P2 "Celeris benchmark"; a new workspace for this run; no other project is touched.
- One GPU only: the record has no two-GPU arm on W1 (its arm 2 was never run), so there is none here either.
- Hardware note fixed in advance: the record's Celeris and RELION arms ran on W2's RTX 5090. To make the cryoSPARC
  bar comparable, the Celeris chain is ALSO run once on the same W1 card (same driver run_celeris.py, same inputs,
  cold, release-candidate code 498ac64f, torch 2.14.1+cu130), after the cryoSPARC run.

### Inputs (identical files)
- The 24 EMPIAR-10204 K2 TIFF movies and gain.mrc of the record's run directory, copied to W1's local NVMe
  (<data>); md5 of all 26 files equal to the W2 copies. Project directory and cryoSPARC's particle cache
  (/scratch) are on W1's local NVMe too.
- Acquisition values as the other arms: 0.885 A/px, 200 kV, Cs 1.4 mm, total dose 30.648 e/A^2 (24 x 1.277),
  amplitude contrast 0.1 (Patch CTF's default 0.1 = the other arms' Q0).
- Gain orientation: gainref_flip_y = True, from the earlier gain test on four of these movies with cryoSPARC's own
  Patch Motion (e8 hybrid study: residual gain correlation 0.0003 with flip y vs 0.026-0.029 for the others; the same
  orientation Celeris's check and RELION's convention give). Stated prior knowledge, like Celeris's preset; not timed.

### Chain (cryoSPARC defaults except the values named)
1. Import Movies: the values above, gain with flip y.
2. Patch Motion Correction (multi): defaults.
3. Patch CTF Estimation (multi): defaults.
4. Blob Picker (GPU): min diameter 150 A, max 180 A (RELION's LoG diameters in the record's tutorial replay; the
   Celeris blob is 150 A); other values default.
5. Pick thresholds (stands in for Inspect Picks, which is interactive; cryoSPARC's tutorial sets its sliders by eye):
   a fixed rule applied with cryosparc-tools and saved as an external result: keep picks with NCC score at or above
   the 25th percentile of all picks' NCC scores, and local power between the 5th and 95th percentiles of all picks'
   power scores. Timed by the driver's clock (counted as a step).
6. Extract From Micrographs (GPU): box 384 px (340 A, the Celeris first extraction's box), Fourier-cropped to 96 px
   (3.54 A/px, as Celeris 96 px and RELION 64 px at 3.54 A/px).
7. 2D Classification: defaults (K 50).
8. Select 2D: a fixed rule (the EMPIAR panel's cryoSPARC-arm rule) on cryoSPARC's class table, applied with
   cryosparc-tools: keep classes with class resolution <= 10 A and >= 0.5 % of the particles; relaxed to 15 then 20 A
   if fewer than 3 classes pass. (The Celeris arm used Celeris's automatic selection, RELION's arm the class ranker:
   each program's automatic or rule-based choice, no human.) Timed by the driver's clock.
9. Ab-Initio Reconstruction: defaults (1 class, C1).
10. Extract From Micrographs, re-centred: the ab initio's particles, box 360 px Fourier-cropped to 256 px
    (1.2445 A/px, as both other arms), re-centring on the 3D shifts (cryoSPARC's default).
11. Non-Uniform Refinement 1: D2, defaults, start = the ab initio volume. FIRST MAP milestone (as Celeris Refine3D 1 /
    RELION PostProcess 1).
12. Global CTF Refinement: defaults (beam tilt, trefoil), on NU 1 (particles, volume, mask).
13. Local CTF Refinement: defaults, on the global CTF particles, NU 1's volume and mask.
14. Non-Uniform Refinement 2: D2, defaults, local-CTF particles, start = NU 1's volume.
15. Reference Based Motion Correction: defaults (hyperparameter search and empirical dose weights on), movies =
    Patch Motion's micrographs, particles / volume = NU 2's (mask = the volume's own).
16. Non-Uniform Refinement 3: D2, defaults, RBMC particles, start = NU 2's volume. Final refinement.
17. Sharpening Tools: NU 3's volume, B = NU 3's own estimated B-factor (its event log), other values default.
    The final map.
The order of 11-17 is the record's RELION tutorial order (refine -> CTF refinement -> refine -> polishing -> refine ->
post-processing), which both other arms follow. No Class3D, no duplicate removal job, no denoiser / junk detector
(not in the other arms' routes), no human step.

### Timing
- Job time = cryoSPARC's started_at -> completed_at; job wall = queued_at -> completed_at (includes cryoSPARC's launch
  latency, the analogue of the record's "wall around the call"); driver steps (5, 8) by the driver's clock.
- Summed job time; summed wall; elapsed from the first queue call to the final job's completion (driver clock) with
  any condition-gate waits reported and subtracted; first-map milestone = summed time up to NU 1.
- Cold start: the 24 movies and the gain are evicted from W1's page cache (posix_fadvise DONTNEED, fincore check)
  just before Import. The run uses a new workspace and new jobs (no reuse of any earlier job).

### Conditions
- A sampler on W1 every 10 s (JSONL): load average, all busy cores (/proc/stat), cores of cryoSPARC job processes,
  of the CI runner and of all other processes, nvidia-smi memory / utilisation / power of every card and compute
  processes on card 2 that are not the cryoSPARC job's.
- Gate before every job: no foreign compute process on card 2 and other processes' CPU use < 10 of 32 threads (the
  record's clean rule) over the last 30 s; else wait (sleep loop, 15 s), the wait is logged.
- Card 2 is held in W1's Celeris GPU ledger for the whole cryoSPARC run (so no Celeris job is placed on it).
- A job is "contended" if a foreign compute process is on card 2 in any sample, or other processes' mean CPU use is
  >= 10 threads during it. A contended job is re-timed once on the same inputs (a clone run when quiet) and the
  re-timed value is used, both listed (as the record did for RELION).

### Scoring
- cryoSPARC's own: NU 3's corrected gold-standard FSC 0.143 in its own (auto) mask; the Sharpening Tools output.
- Common tool: scripts/csbench_score.py (release-candidate tree) with --no-refine --dock-once, model 6CVM, D2, band
  4.0-3.0 A, on {RELION R2 final, Celeris record cold run, Celeris W1 control, cryoSPARC NU 3}, frame = RELION's (as
  the record's first frame). cryoSPARC's NU half maps are adaptively regularised, so its half-map FSC in the common
  tool is not like-for-like with raw halves; for that comparison the halves of a cryoSPARC Homogeneous Reconstruction
  Only at NU 3's poses (scoring only, not timed) are scored too. Map-model FSC (final maps vs 6CVM) is the main
  quality number.

### Revision B (written 2026-12-13 00:06, during arm A's NU Refinement 1, before arm A's map or any arm-B job)
What arm A showed up to then: the blob picker gave 6,042 picks (252 per micrograph; Celeris picked 11,139), the pick
rule kept 4,206, 2D classification kept 3,372 in 50 classes, the best class at 11.3 A, and the Select 2D rule kept 3
classes / 549 particles at its 15 A step. Arm A continues to its end as written and is reported as written.

Arm B is cryoSPARC's own introductory-tutorial route, which picks twice (blob picks -> 2D classes -> template picks),
as the RELION tutorial replay of the record does (LoG -> 2D -> Topaz): a new workspace, a new complete timed run from
evicted movies, every value as arm A except the added template round:
  1-8 as arm A (Import, Patch Motion, Patch CTF, Blob Picker 150-180 A, pick rule, Extract 384 -> 96 px, 2D
  Classification defaults, Select 2D rule) -> 8b templates = the class averages the Select 2D rule keeps (saved with
  cryosparc-tools) -> 8c Template Picker: particle diameter 180 A (the blob maximum), other values default, on Patch
  CTF's micrographs -> 8d the same pick rule (NCC >= its 25th percentile, power 5th-95th percentile) -> 8e Extract
  384 -> 96 px -> 8f 2D Classification (defaults) -> 8g Select 2D rule -> 9-17 as arm A (Ab-initio 1 class, re-centred
  Extract 360 -> 256 px, NU 1 D2, Global CTF, Local CTF, NU 2, RBMC, NU 3, Sharpening Tools).
Timing, gate, ledger hold, contention rule and scoring as above. Both arms are reported; which one the figure uses is
proposed above ("Fig. 2a proposal") with this history.
