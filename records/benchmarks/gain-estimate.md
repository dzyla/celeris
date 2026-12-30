# Gain reference estimated from the movies vs the deposited gain vs none (2026-11-17)

Post-fix status (2026-11-27): the refinement numbers of every arm (Refine3D / Reconstruct resolutions, map-model FSC)
predate the 2026-11-25 refinement mask fix (1767a42a); not rerun (record postfix-rerun-2026-11-27, section J).

Question: on public data sets with a deposited gain reference, does the gain Celeris estimates from the movies
themselves (MotionCtf `gain` "estimate", `celeris/gainest.py`) give the same micrographs, CTF fits and maps as the
deposited gain, and how much does no gain correction cost? For a short section of the preprint.

Status: done 2026-11-17 (protocol written before the runs; one resubmission, noted in step 4).

## Protocol (written before running)

Rules: no Celeris setting tuned for this benchmark; every arm of a data set runs the same jobs with the same settings,
the gain being the only difference; every non-default value is named here. Nothing is re-run after seeing results
except a job that failed for a reason outside the comparison (recorded as such).

Data sets (public EMPIAR entries; case IDs in the record = the names below):

| case | entry | particle, symmetry | detector (movies) | deposited gain | source refinement (selection) |
|---|---|---|---|---|---|
| bgal | EMPIAR-10204 | beta-galactosidase, D2 | K2 counting on a 200 kV CRYO ARM, TIFF, 49 frames, 0.885 A | MRC (one for the deposition) | a pool of 100 movies (every ~13th in acquisition order) through the chain below |
| t20s | EMPIAR-10025 | T20S proteasome, D7 | K2 super-resolution, MRC 8-bit, 38 frames, 0.6575 A (bin 2) | Leginon norm MRC | EMPIAR panel project (100 movies), Refine3D of its blob picks |
| calhm1 | EMPIAR-10444 | CALHM1 octamer, C8 | K3, TIFF LZW, 54 frames, 0.83 A | SerialEM CountRef MRC | EMPIAR panel project (100 movies), Refine3D of the deposited particles |
| apof | EMPIAR-10216 | mouse apoferritin, O | Falcon III, MRC int16, 59 frames (EPU-corrected; no gain deposited) | none: arms "no gain" and "estimate" only | EMPIAR panel project (100 movies), Refine3D of the deposited particles |

The EMPIAR panel projects (a benchmark page not part of the release) are the 100 movies with the most deposited particles of
each entry, processed with the deposited gain. apof is the null case: its movies are gain-corrected already, so the
estimate should find no pattern to remove and must not make anything worse.

Steps per data set (scripts/gain_eval.py `bench`, one LSF array element per data set):

1. Selection: BestMicrographs (`n_best` 40, `measure` off - ranking only; every other setting default: rank "good",
   the good particles per micrograph) on the source refinement. Its 40 micrographs' movies form the set. The good
   particles on them (BestMicrographs' set uids), at the refinement's aligned centres (Extract `recenter`'s rule:
   pick + refined shift), are the particles of every arm.
2. A new project: Import of the 40 movies; MotionCtf three times - `gain` = the deposited file / "" / "estimate"
   (`gain_movies` default 200, so the estimate reads all 40) - with every other MotionCtf setting copied from the
   source project's MotionCtf job (pixel size, binning, dose, kV, Cs, flip_y, patches, CTF band, ...); `figures` none.
3. The same coordinates written as a Pick job on each arm's micrographs; Extract with the source's box (raw box /
   saved box: bgal and t20s from the extraction behind the source refinement; calhm1 384 px; apof 640 px saved at
   512) and `micrograph_limits` "none" (so every arm keeps every particle: a CTF-fit limit could otherwise drop
   different micrographs per arm).
4. Refine3D of each arm, default settings, `sym` as deposited, `reference_map` = the source refinement's map
   (low-passed to 30 A by Refine3D's default for an external reference; the source map has the hand of our
   micrographs, which a deposited EMDB map of TIFF movies read without `flip_y` does not). apof only:
   `align_symmetry` off in all its arms - Refine3D finds a symmetry frame automatically for Cn / Dn only, and the
   source map is in the O frame already (the first submission stopped there before any arm's refinement; added
   and resubmitted, nothing else changed).
5. Reconstruct of every arm at the poses (and half sets) of the first arm's Refine3D (the deposited-gain arm; apof:
   no gain), in its mask: the images' own quality at fixed alignment.
6. Scores (`e2e_bench.score`): the deposited model docked into the half-map average; map-model FSC in the model mask
   (0.5 crossing, band means). Models: 6CVM (bgal; not built into EMD-6840, the same E. coli enzyme), 6BDF, 6LMT,
   7A4M assembly 1 (apof: EMD-9599 has no model).
7. Gains: the estimate (the segment with the most movies) vs the deposited gain, both as the frames are oriented
   (`preprocess.orient_gain`): correlation of their sensitivity deviations (1 / gain over a 33 px and a 129 px
   background box) at the frame pixel and at the micrographs' pixel, defect pixels, rms difference.
8. Fixed pattern of held-out movies: 30 movies of the same 100 (pool) that are NOT in the set (so independent of the
   estimate, which absorbs its own movies' noise), evenly spaced in acquisition order; two interleaved halves of the
   raw frame sums at the micrographs' pixel, as read / x deposited gain / x estimate: pattern rms
   (`gainest.pattern_stats`: the covariance of the halves' deviations from a 33 px background - noise-free) and the
   cross-power spectrum of the two halves' deviations (radial mean over |k|, axes excluded; the kx = 0 / ky = 0 lines
   against their neighbours: row / column patterns).

Endpoints, per arm: Refine3D corrected masked FSC 0.143 (gold standard; `resolution_a` and interpolated); map-model
FSC 0.5 and band means; the same at fixed poses; CTF fit resolution (mean, median; defocus difference from the first
arm); frame-shift difference from the first arm; the fixed-pattern rms of the held-out movies per gain.

Reading, fixed in advance: resolution differences under 0.05 A (FSC noise, developer notes) and map-model band differences
under 0.01 are "the same". The estimate "matches" the deposited gain on a data set when its Refine3D and fixed-pose
resolutions are within 0.05 A of the deposited-gain arm and its map-model FSC 0.5 within 0.05 A. Each data set is
reported separately; no averaging across data sets.

Known bias, stated beforehand: the selection (source refinement and its particle centres) was made on micrographs
corrected with the deposited gain (apof: none); if anything this favours the deposited-gain arm.

Compute: the cluster's GPU queue (LSF; one GPU - RTX 4500 Ada / RTX A5000, 24 GB - and 8 cores per data set, one
array job), data on the cluster's file system; `CELERIS_GPU_LOCKS=off`, jobs inline in the one process.

## Commands

Paths are placeholders: CODE = a checkout of main 59d728d7 with this change's scripts/gain_eval.py (`bench`, `record`), G = the
benchmark folder on the cluster, CASES = the private case files (source project, refinement and MotionCtf job, model
file per case; written by a small setup script that also links the bgal pool: 100 movies at evenly spaced positions of
the entry's acquisition order). Environment of every run: `PYTHONPATH=CODE PYTHONUNBUFFERED=1 OMP_NUM_THREADS=8
CELERIS_GPU_LOCKS=off CELERIS_SCRATCH=""`.

```bash
# LSF, one element per data set (1 bgal, 2 t20s, 3 calhm1, 4 apof)
bsub -J "gainb[1-4]" -q <queue> -gpu "num=1" -n 8 -R "span[hosts=1]" -W 24:00 \
  -o LOGS/gainb.%J.%I.out -e LOGS/gainb.%J.%I.err bash run.sh
# run.sh, element I (bgal only: the pool's source chain first - Import, MotionCtf with the deposited gain, Pick
# 150 A, Extract, Class2D, Select by the Live rule, InitialModel D2, Refine3D; e2e_bench defaults, no post steps)
python scripts/e2e_bench.py run CASES/bgal_src.json --root G/runs/bgal_src --out G/runs/bgal_src.json \
  --select rule --arms default --inline
python scripts/gain_eval.py bench CASES/case$I.json --root G/runs/CASE --out G/runs/CASE.json
# the repository record and the figure
python scripts/gain_eval.py record records/data/gain-estimate-2026-11-17.json G/runs/*/gain_bench.json \
  --npz records/data/gain-estimate-2026-11-17.npz --code "main 59d728d7 with the bench subcommand of gain_eval"
python records/figures/make_figures.py gain_estimate
```

## Results

Run 2026-11-17 on the cluster (RTX 4500 Ada, one per data set), 22:57 - 23:39; each data set took 25 - 45 min
including the bgal pool chain. Record: records/data/gain-estimate-2026-11-17.json (+ .npz: gain crops and
the held-out spectra); figure gain_estimate.pdf of the preprint (records/figures/make_figures.py `fig_gain_estimate`).

Sets: bgal 40 of the 100-movie pool, 5,511 particles (pool refinement 3.26 A, 6,931 particles); t20s 40 of 100,
21,975 (source 2.69 A); calhm1 40 of 100, 3,646 (source 3.39 A); apof 40 of 97, 8,661 (source 2.08 A). The estimate
read all 40 movies of each set and found one segment (no change point) on every data set.

Maps (Refine3D of each arm from the same reference; corrected masked FSC 0.143, shell rule (interpolated); map-model
FSC 0.5 and band means, model docked; "fixed" = Reconstruct at the first arm's poses):

| case | gain | FSC 0.143 (A) | map-model 0.5 (A) | 5-4 | 4-3.5 | 3.5-3 | 3-2.6 | fixed: FSC 0.143 | fixed: map-model 0.5 | CTF fit mean / median (A) | frame shifts vs deposited (A rms) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| bgal | deposited | 3.26 (3.249) | 3.227 | 0.889 | 0.761 | 0.500 | 0.184 | - | - | 3.93 / 3.53 | 0 |
| bgal | none | 3.38 (3.355) | 3.404 | 0.836 | 0.678 | 0.395 | 0.132 | 4.33 | 5.079 | 4.36 / 4.06 | 1.97 |
| bgal | estimate | 3.26 (3.258) | 3.237 | 0.889 | 0.763 | 0.502 | 0.185 | 3.26 | 3.261 | 3.97 / 3.58 | 0.31 |
| t20s | deposited | 2.83 (2.821) | 2.900 | 0.922 | 0.882 | 0.743 | 0.386 | - | - | 3.58 / 3.52 | 0 |
| t20s | none | 2.83 (2.822) | 2.888 | 0.922 | 0.883 | 0.744 | 0.383 | 2.85 | 2.953 | 3.57 / 3.54 | 0.12 |
| t20s | estimate | 2.83 (2.808) | 2.899 | 0.922 | 0.883 | 0.743 | 0.381 | 2.85 | 2.979 | 3.58 / 3.55 | 0.18 |
| calhm1 | deposited | 3.58 (3.563) | 6.409 | 0.758 | 0.595 | 0.268 | 0.084 | - | - | 3.27 / 3.22 | 0 |
| calhm1 | none | 3.58 (3.568) | 6.387 | 0.722 | 0.590 | 0.246 | 0.054 | 3.58 | 6.414 | 3.28 / 3.22 | 0.11 |
| calhm1 | estimate | 3.62 (3.589) | 6.515 | 0.722 | 0.582 | 0.249 | 0.079 | 3.58 | 6.403 | 3.26 / 3.21 | 0.14 |
| apof | none | 2.22 (2.216) | 2.158 | 0.935 | 0.935 | 0.909 | 0.829 | - | - | 3.15 / 3.13 | 0 |
| apof | estimate | 2.24 (2.227) | 2.168 | 0.935 | 0.936 | 0.910 | 0.828 | 2.24 | 2.169 | 3.15 / 3.13 | 0.01 |

calhm1's map-model FSC stays near 0.5 from 8 to 5 A (band 8-5 0.60 - 0.62: the detergent micelle is not in the model),
so its 0.5 crossing (6.4 A) is unstable; its band means carry the comparison.

Gains and fixed pattern (held-out: 30 movies not in the set; rms per pixel at the micrographs' pixel; lines = power on
the kx = 0 / ky = 0 axis over the neighbouring lines):

| case | estimate vs deposited, r (frame px, 129 px box) | defects deposited / estimate / both | held-out rms: none / deposited / estimate (%) | row lines: none / deposited / estimate | column lines: none / deposited / estimate |
|---|---|---|---|---|---|
| bgal | 0.91 | 7 / 2,609 / 3 | 6.78 / 2.10 / 2.13 | 11.5 / 8.2 / 1.5 | 1.1 / 1.0 / 1.0 |
| t20s | 0.68 (0.23 at bin 2) | 0 / 350 / 0 | 2.25 / 4.28 / 1.63 | 81 / 5.0 / 3.4 | 1.7 / 1.0 / 1.4 |
| calhm1 | 0.54 | 10,343 / 8,297 / 120 | 1.58 / 1.14 / 1.16 | 11 / 12.5 / 7.8 | 65 / 885 / 0.3 |
| apof | - | - | 0.10 (z 2.9: no pattern) / - / 0.10 | - | - |

Reading (rule fixed in advance: within 0.05 A in Refine3D and fixed-pose FSC 0.143 and in map-model FSC 0.5):
- bgal: the estimate matches the deposited gain (0.00 / 0.00 / +0.01 A); no gain costs 0.12 A (FSC 0.143), 0.18 A
  (map-model 0.5), 0.10 in the 3.5-3 A band, 0.4 A in mean CTF fit, and moves the frame alignment by 2 A rms (the
  uncorrected pattern pulls the frames towards zero shift); at the deposited arm's poses the no-gain images give 4.33 A.
- t20s: matches (0.00 / +0.02 / -0.001 A); no gain is equally good here (the K2 super-resolution pattern is 2.25 % at
  bin 2). The deposited Leginon gain carries its own counting noise: it raises the held-out pattern from 2.25 to 4.28
  %, the estimate lowers it to 1.63 %; the maps do not show either.
- calhm1: does not match by the rule (map-model 0.5 +0.11 A, Refine3D +0.04 A, fixed poses 0.00 A); its band means are
  0.01 - 0.02 lower than the deposited gain's, as are no gain's. The estimate removes the column lines the deposited
  CountRef adds (885x their neighbours with it, 0.3x with the estimate) and reaches the same held-out rms (1.16 vs
  1.14 %); the two gains' defect masks hardly overlap (120 pixels in common).
- apof (null case, EPU-corrected Falcon III): no pattern to remove (0.10 %, z 2.9); the estimate changed nothing
  beyond FSC noise (+0.02 A, map-model +0.01 A).
- The fixed-pose reconstructions favour the arm the poses were refined on (t20s: band mean 0.489 deposited vs 0.454
  none vs 0.416 estimate at the same poses, while each arm's own refinement gives 2.83 A): judge by each arm's own
  Refine3D.
- Cost: MotionCtf with the estimate took 1.5 - 1.7x the time of the same job with a gain file (the estimate reads the
  movies once more: 85 - 160 s for 40 movies).

For the paper: on four public data sets (the 40 best micrographs of each), a gain estimated from the same 40 movies
gave the same maps as the deposited gain on beta-galactosidase (K2; 3.26 vs 3.26 A, where no gain correction cost
0.12 A) and T20S (K2 super-resolution; 2.83 A in every arm), left already-corrected Falcon III apoferritin unchanged
(2.24 vs 2.22 A), and on K3 CALHM1 performed like no correction rather than like the deposited gain (3.62 vs 3.58 A,
map-model band means 0.01 - 0.02 lower).

# Part 2: more data sets, 200 micrographs, the estimate's input size (2026-11-18)

Asked after part 1: more data sets, some private, and does the gain help at all - or does the estimate hurt
(CALHM1)? Part 1 stays as it is (40 micrographs). Part 2 is the main comparison.

## Protocol, part 2 (written before any part-2 run)

Rules as part 1: no Celeris setting tuned; every arm of a set identical except the gain; every non-default named here;
nothing re-run after seeing results except a job that failed for a reason outside the comparison (recorded).

Data sets. Public entries whose movies are raw (not gain-normalised) and that deposit a gain reference; case IDs in
the record = the names below. Private sets: our own K3 sessions, recorded only as p1 - p3 (no names, paths,
samples; the mapping is in a private file outside the repository).

| case | entry | detector (movies) | deposited gain | source refinement | pool (movies) |
|---|---|---|---|---|---|
| bgal | EMPIAR-10204 | K2 counting, CRYO ARM 200 kV, TIFF | MRC | blob chain (e2e_bench default arm, Live select rule) on the pool | 600 evenly spaced in acquisition order |
| cb1 | EMPIAR-10288 | K2 counting, Krios, TIFF | SerialEM CountRef .dm4 (the first of two: movies before 00826 only) | the existing end-to-end project's first Refine3D (all 2,756 movies) | movies 00004 - 00825 |
| t20s | EMPIAR-10025 | K2 super-resolution, MRC | Leginon norm MRC | blob chain on all 196 movies | 196 (all) |
| calhm1 | EMPIAR-10444 | K3 counting, CDS off (SerialEM CountRef), TIFF | CountRef MRC | deposited coordinates (e2e_bench deposited arm) | the 300 with the most deposited particles |
| cgrp | EMPIAR-10671 | K3 counting, CDS off (CountRef), TIFF | MRC | deposited coordinates | the 300 with the most deposited particles |
| apof_k3 | EMPIAR-10559 | K3 super-resolution, CDS (SerialEM SuperCDSRef), TIFF | the deposited MRC (apoF_gain.mrc) | blob chain | the 300 with the most deposited particles |
| bgal_k3 | EMPIAR-10446 | K3 super-resolution, CRYO ARM 200 kV, TIFF | GainReference.dm4 | blob chain | 300 evenly spaced |
| apof_eer | EMPIAR-10424 | Falcon 4, EER | gainImage_8k_defMasked.mrc | blob chain | 300 evenly spaced |
| apof_f4 | EMPIAR-10568 | Falcon 4, EER (EPU) | gain_2xUps_8k.mrc | blob chain | the 300 with the most deposited particles |
| p1 | private | K3 super-resolution (EPU), one session | EPU's gain file | the data set's own refinement (a copy of the project) | 5,101 |
| p2 | private | K3 super-resolution (EPU), two sessions | EPU's gain file (first session) | the data set's own refinement (copy) | 3,000 |
| p3 | private | K3 super-resolution (EPU) | none recorded | the data set's own refinement (copy) | 747 |

Acquisition handling, fixed before the runs (the same in every arm): K3 super-resolution movies of apof_k3 and
bgal_k3 Fourier-binned 4 in MotionCtf (micrographs 0.80 / 1.04 A; bin 2 would give 0.40 / 0.52 A pixels and boxes
over 600 px); t20s bin 2 (as part 1); EER at the physical pixel (`eer_upsampling` 1; apof_eer 0.457 A, apof_f4 0.3948
A), grouping 40; the 8k EER gains are averaged to 4k by MotionCtf's reader. apof_f4's deposited gain is itself an
estimate from the data (relion_estimate_gain, the entry's README), not a detector reference.

Downloads (the cluster, curl, the EBI https mirror): the pool's movies, the gain, the deposited particle star where
named. Acquisition values (pixel size, voltage, Cs, dose, binning of super-resolution movies, EER grouping default 40)
from the entry's EMPIAR / EMDB metadata and README, stated in the private case files and recorded with each result.

Per set (scripts/gain_eval.py `bench2`):
1. Held-out movies first: 30, evenly spaced in acquisition order over the pool. The set: the best `n_best` = 200 of
   the rest by BestMicrographs' ranking (`n_best` 200, `measure` off; rank "good", at least one good particle) on the
   source refinement - fewer when the pool has fewer (recorded). "Many": up to 500 of the pool less the held-out,
   evenly spaced (the set included).
2. The session's gain is used as the "deposited" arm only if it describes the movies' fixed pattern: gainest.gain_terms
   on 32 pool movies outside the set and the held-out, match >= 0.3 (MATCH_MIN). EPU's K3 gain TIFF: an 8-bit TIFF of twice the
   frame size (older EPU, p1) is read the one documented way (its bytes as float32, half the size); a float32 TIFF
   at the frame size (p2) as it is (preprocess.read_gain). Otherwise that arm is left out and the reason recorded.
3. Arms, one MotionCtf each on the set's movies, every other MotionCtf setting copied from the source's MotionCtf job:
   deposited / none / estimate (`gain` "estimate": from the set's own movies, `gain_movies` 200 = all of them) /
   estimate-many (gainest.estimate on the many movies - `gain_movies` = their number - in a project of its own, its
   segment with the most movies given to MotionCtf as the gain file).
4. Particles: the source refinement's good particles on the set's micrographs at their aligned centres, the same in
   every arm; Extract with the source extraction's box, `micrograph_limits` none; Refine3D default settings from the
   source refinement's map (30 A start), `sym` as deposited; O sets (apof_k3, apof_eer, apof_f4) `align_symmetry`
   off (the source map is in the O frame; part 1). No reconstruction at fixed poses (part 1: it favours the poses' arm).
5. Scores: map-model FSC (model docked: bgal, bgal_k3 6CVM; t20s 6BDF; calhm1 6LMT; cgrp 7KNU; apof_* 7A4M assembly
   1), bands 8-5, 5-4, 4-3.5, 3.5-3, 3-2.6, 2.6-2.2, 2.2-1.9 A. cb1 and the private sets: no model (half-map FSC only).
6. Per arm: FSC 0.143 (corrected masked, own refinement), map-model band means, CTF fit resolution (mean / median),
   frame-alignment change (rms of the frame shifts vs the first arm), the fixed pattern of the 30 held-out movies with
   each gain (rms per pixel at the micrographs' pixel, row / column line power), estimate vs deposited gain r.

Rule, fixed in advance. Let r0 be the reference arm's FSC 0.143 (deposited; sets without a usable gain: none). The
primary band: the fixed band holding 1.25 x r0 (with a model: its map-model band mean; without: the mean corrected
half-map FSC over r0 - 1.25 r0, the same band for every arm). An arm is "as good as" the reference when its FSC 0.143
is at most r0 + 0.05 A AND its primary-band mean is at least the reference's - 0.01. "No gain costs" when the none arm
fails that test. Stated per set; the summary counts sets, no averaging across sets.

Compute: public sets on the cluster (LSF, one GPU each - RTX 4500 Ada / RTX A5000, 24 GB); private sets on a
workstation (one GPU each through the Celeris GPU ledger, the RTX PRO 6000 where free); never the local machine.

## Commands, part 2

Placeholders: CODE = main f073e3fb with this change's scripts/gain_eval.py (`bench2`, `record2`); G = the benchmark
folder (the cluster's file system for public sets, a workstation's scratch disk for private ones); CASES = the private
case files (source project, refinement, MotionCtf job, gain file, model; the private sets' mapping is kept outside the
repository). Environment as part 1; on the workstation one GPU per run (CUDA_VISIBLE_DEVICES = its UUID, held through
the ledger by eval_gpu.held_gpu).

```bash
# downloads (cluster login node, curl, 6 connections per entry; every movie decoded - first and last page - afterwards,
# damaged ones fetched again): a pool of 300 per entry, by deposited particles or evenly spaced (see the table above)
python dl2.py ENTRY DEST MOVIE_DIR 300 [--star STAR] --gain GAIN
# per public set (LSF, one GPU): the source chain where named, then the four arms
python scripts/e2e_bench.py run CASES/<case>_src.json --root G/runs/<case>_src --out G/runs/<case>_src.json \
  --select rule --arms default|deposited --inline
python scripts/gain_eval.py bench2 CASES/<case>.json --root G/runs/<case> --out G/runs/<case>.json
# per private set (workstation): the same bench2 on a copy of our own project (celeris copy-project --data none)
# the record and the figure
python scripts/gain_eval.py record2 records/data/gain-estimate-2026-11-18.json G/runs/*/gain_bench.json \
  --npz records/data/gain-estimate-2026-11-18.npz --code "main f073e3fb with the bench2 subcommand of gain_eval"
python records/figures/make_figures.py gain_estimate
```

## Results, part 2

Run 2026-11-18 (cluster: RTX 4500 Ada / RTX A5000; workstation: RTX PRO 4000 / 6000 Blackwell). Record:
records/data/gain-estimate-2026-11-18.json (+ .npz: gain crops, held-out spectra); figure
gain_estimate.pdf of the preprint.

Deviations from the protocol (all recorded; none changes a setting of the comparison):
- t20s: only 100 of the entry's 196 movies were on the cluster (the EMPIAR panel's 100), so the set is 70 and "many"
  is the same 70 movies: t20s cannot separate the estimate's input size.
- apof_eer / apof_k3 pools 299 / 295 movies (damaged downloads fetched again; one / five could not be completed).
- Harness failures, re-run with every finished job reused: t20s's first job met an empty copy of the script; cgrp's
  and apof_eer's first source chains met damaged downloads (all pools then decoded in full, damaged files fetched
  again, the source chains made again from nothing); p2's source extraction (settings version 1) had no src_box; p3
  timed out waiting for a GPU; p1 deadlocked the workstation's GPU ledger (inline jobs with gpus "auto" inside a held
  GPU: killed; inline jobs now name the held GPU); calhm1's second run met a held-out movie removed by the decode check
  (fetched again).
- The gain check of the first version oriented the gain on one movie's frames (preprocess.orient_gain). On apof_eer it
  picked "flip x" where MotionCtf's own run picked "as is, inverted" (match 1.02 there, 0.02 in the check), so the
  deposited arm was left out wrongly. The check now takes the best of the 16 orientations; every set with a gain file
  went through bench2 again (finished jobs reused; the check, the held-out pattern and the scores computed again; the
  deposited arm added where the check now passes: apof_eer, apof_f4). First-version results are kept with the runs.
- apof_f4: the check finds the deposited gain usable "as is, inverted" (match 0.46), but MotionCtf's own orientation of
  it in the deposited arm was "rotate 270" (its in-job match -0.001): that arm ran with a gain that describes none of the
  pattern, so on apof_f4 the deposited arm is effectively a second "no gain" arm. Its held-out row uses the check's
  orientation. Part 3 fixed MotionCtf's orientation and ran this arm again ("as is, inverted"); the maps
  table and the record (records/data/gain-estimate-2026-11-18.json, `updated`) hold the rerun; the
  first run (1.85 A, band 0.899) is in part 3. MotionCtf warned on both EER sets that the frames are smoother without the gain in any orientation.

Maps (each arm's own Refine3D; primary band as in the rule; "-": the arm was not run):

| case | detector | set / many movies | reference, r0 (A) | primary band | FSC 0.143 (A): deposited / none / estimate / many | primary band mean: deposited / none / estimate / many | CTF fit mean (A): dep / none / est / many | frame shifts vs first arm (A rms): none / est / many |
|---|---|---|---|---|---|---|---|---|
| bgal | K2 counting (200 kV) | 200 / 499 | deposited 2.75 | map-model 3.5-3 A | 2.75 / 2.97 / 2.77 / 2.75 | 0.821 / 0.753 / 0.827 / 0.825 | 3.77 / 3.90 / 3.77 / 3.77 | 1.88 / 0.29 / 0.29 |
| cb1 | K2 counting | 200 / 500 | none 3.60 | half-map 3.6-4.5 A | - / 3.60 / 3.60 / 3.60 | - / 0.434 / 0.444 / 0.451 | - / 3.72 / 3.71 / 3.71 | - / 0.11 / 0.09 |
| t20s | K2 super-res. | 70 / 70 | deposited 2.76 | map-model 3.5-3 A | 2.76 / 2.71 / 2.76 / 2.76 | 0.771 / 0.778 / 0.776 / 0.775 | 3.57 / 3.56 / 3.56 / 3.56 | 0.12 / 0.19 / 0.16 |
| calhm1 | K3, CDS off | 200 / 270 | deposited 3.35 | map-model 5-4 A | 3.35 / 3.35 / 3.29 / 3.35 | 0.776 / 0.775 / 0.780 / 0.778 | 3.26 / 3.26 / 3.25 / 3.25 | 0.13 / 0.18 / 0.18 |
| cgrp | K3, CDS off | 200 / 270 | deposited 7.66 | half-map 7.7-9.6 A | 7.66 / 7.66 / 7.86 / 7.86 | 0.255 / 0.209 / 0.225 / 0.288 | 3.22 / 3.21 / 3.23 / 3.23 | 0.11 / 0.02 / 0.02 |
| apof_k3 | K3 super-res., CDS | 200 / 265 | deposited 2.05 | map-model 2.6-2.2 A | 2.05 / 2.05 / 2.07 / 2.07 | 0.906 / 0.905 / 0.900 / 0.899 | 2.74 / 2.80 / 2.78 / 2.75 | 0.67 / 1.72 / 1.89 |
| bgal_k3 | K3 super-res. (200 kV) | 200 / 270 | none 3.00 | map-model 4-3.5 A | - / 3.00 / 3.03 / 3.03 | - / 0.907 / 0.906 / 0.906 | - / 3.97 / 3.93 / 3.89 | - / 0.08 / 0.08 |
| p1 | K3 super-res. (EPU) | 200 / 500 | none 4.75 | half-map 4.8-5.9 A | - / 4.75 / 4.66 / 4.75 | - / 0.460 / 0.464 / 0.475 | - / 6.32 / 6.29 / 6.29 | - / 0.13 / 0.11 |
| p2 | K3 super-res. (EPU) | 200 / 500 | none 6.63 | half-map 6.6-8.3 A | - / 6.63 / 6.63 / 6.50 | - / 0.369 / 0.379 / 0.366 | - / 5.65 / 5.65 / 5.67 | - / 0.25 / 0.22 |
| p3 | K3 super-res. (EPU) | 200 / 500 | none 15.84 | half-map 15.8-19.8 A | - / 15.84 / 9.50 / 9.50 | - / 0.517 / 0.946 / 0.950 | - / 3.23 / 3.22 / 3.22 | - / 0.07 / 0.07 |
| apof_eer | Falcon 4 EER | 200 / 269 | deposited 2.22 | map-model 3-2.6 A | 2.22 / 2.21 / 2.21 / 2.21 | 0.839 / 0.847 / 0.846 / 0.846 | 2.93 / 3.15 / 3.09 / 3.10 | 0.57 / 0.59 / 0.59 |
| apof_f4 (deposited arm rerun in part 3, right orientation) | Falcon 4 EER | 200 / 270 | deposited 2.00 | map-model 2.6-2.2 A | 2.00 / 1.85 / 1.85 / 1.86 | 0.851 / 0.899 / 0.899 / 0.899 | 2.45 / 2.40 / 2.41 / 2.41 | 0.97 / 1.04 / 1.04 |

Gains and the held-out movies' fixed pattern (rms per pixel at the micrographs' pixel; row / column lines = power on
the kx = 0 / ky = 0 axis over the neighbouring lines):

| case | gain check: match (orientation) | held-out rms (%): none / dep / est / many | column lines: none / dep / est / many | estimate vs deposited r | estimate vs many r | rule: estimate / many / none as good |
|---|---|---|---|---|---|---|
| bgal | 0.91 (rotate 270) | 6.82 / 2.09 / 1.02 / 0.62 | 1.1 / 1.0 / 1.0 / 1.0 | 0.95 | 0.99 | yes / yes / no |
| cb1 | 0.23: not used | 3.72 / - / 1.20 / 0.76 | 57 / - / 3.1 / 1.4 | - | 0.95 | yes / yes / (reference) |
| t20s | 0.60 (flip y) | 2.19 / 4.24 / 1.43 / 1.43 | 1.8 / 1.1 / 1.5 / 1.5 | 0.67 | 1.00 | yes / yes / yes |
| calhm1 | 0.87 (as is) | 1.58 / 1.14 / 0.89 / 0.82 | 64 / 923 / 0.3 / 0.4 | 0.65 | 0.96 | yes / yes / yes |
| cgrp | 0.69 (flip y) | 4.85 / 0.14 / 1.28 / 1.11 | 96 / - / 2.9 / 3.2 | 0.94 | 0.99 | no / no / no |
| apof_k3 | 0.32 (flip y) | 2.89 / 1.25 / 1.04 / 0.94 | 9.4 / 7.5 / 4.3 / 4.9 | 0.89 | 0.99 | yes / yes / yes |
| bgal_k3 | 0.25: not used | 1.35 / - / 0.98 / 0.90 | 26 / - / 1.0 / 1.0 | - | 0.99 | yes / yes / (reference) |
| p1 | 0.02: not used | 4.74 / - / 1.67 / 1.10 | 31 / - / 0.9 / 1.3 | - | 0.90 | yes / yes / (reference) |
| p2 | 0.11: not used | 2.28 / - / 1.38 / 0.99 | 23 / - / 1.4 / 1.6 | - | 0.60 | yes / yes / (reference) |
| p3 | no gain file | 3.12 / - / 0.79 / 0.49 | 18 / - / 2.2 / 4.3 | - | 0.97 | yes / yes / (reference) |
| apof_eer | 0.95 (as is, inverted) | 0.75 / 0.79 / 0.72 / 0.70 | 96 / - / 14 / 7.2 | 0.23 | 0.80 | yes / yes / yes |
| apof_f4 | 0.46 (as is, inverted) | 1.81 / 0.61 / 0.88 / 0.88 | 7029 / - / 11 / 8.9 | 0.41 | 0.91 | yes / yes / yes |

Reading (the rule fixed in advance):
- The estimate from the set's 200 movies is as good as the reference arm on 11 of 12 sets, and so is the estimate from
  up to 500 movies. The exception is cgrp (7.7 A, a detergent-solubilised receptor; both estimates 0.20 A coarser,
  primary-band means -0.029 / +0.033: at this resolution the half-map band is noisy), where no gain also fails.
- No gain correction costs on bgal (K2, 200 kV: +0.22 A, map-model band -0.068, CTF fit 0.13 A worse, the frame
  alignment moved by 1.9 A) and on cgrp; on p3 (no gain file recorded) the uncorrected arm refined to 15.8 A where both
  estimates reached 9.5 A (one refinement each, not repeated). Elsewhere none of the arms differ beyond the rule.
- The input size (part 1's CALHM1 question): at 200 micrographs CALHM1's estimate is as good as the deposited gain
  (3.29 vs 3.35 A; part 1 at 40: 3.62 vs 3.58 A); the estimate from 270 movies gives 3.35 A. Estimates from more movies
  leave less fixed pattern on held-out movies on every set where "many" holds more movies than the set (e.g. bgal 1.02
  -> 0.62 %, cb1 1.20 -> 0.76 %, p1 1.67 -> 1.10 %), without a resolution difference beyond the rule.
- Held-out fixed pattern: the estimate leaves less than the deposited gain on five of the seven sets with a usable
  deposited gain (not cgrp: 0.14 vs 1.28 %; not apof_f4, where the comparison uses the check's orientation).
- Session gains that do not describe their movies: cb1's CountRef (match 0.23), bgal_k3's GainReference.dm4 (0.25),
  our own sets' EPU gain files (0.02, 0.11); on these the estimate is the only correction available. The deposited gains
  that do describe their movies leave 0.14 % (cgrp) to 4.24 % (t20s, its own counting noise) on held-out movies; the
  estimate from many movies leaves 0.49 - 1.43 %.
- EER (Falcon 4): little fixed pattern beyond column lines (apof_f4 as read: 7,029x the neighbouring lines' power,
  removed by every gain); no arm differs in the maps. MotionCtf's own orientation of apof_f4's deposited gain was wrong
  (see deviations).

For the paper: on twelve data sets (nine public, three of our own; K2, K3 and Falcon 4 EER; the 200 best micrographs of
each), a gain estimated from the movies gave maps as good as the deposited gain (or as no correction, where no usable
gain existed) on eleven by a rule fixed in advance, the twelfth being a 7.7 A receptor on which no arm matched the
deposited gain; skipping gain correction cost resolution on two (0.22 A on 200 kV K2 beta-galactosidase; 15.8 vs 9.5 A
on one of our own K3 sets) and changed nothing beyond the rule elsewhere, except the receptor's FSC band.

# Part 3: MotionCtf's gain orientation on EER, and the receptor gap (2026-11-18)

Two items left open by part 2: (1) MotionCtf oriented EMPIAR-10568's EER gain wrongly ("rotate 270", in-job match
-0.001, where the gain check's 16-orientation search found "as is, inverted", match 0.46), so that arm ran with a gain
describing none of the movies' pattern; (2) on cgrp (EMPIAR-10671, K3, 7.7 A) both estimates refined 0.20 A coarser
than the deposited gain.

## Protocol, part 3

Order of work: the 10568 failure was reproduced and diagnosed first (one movie, `gain_eval.py orient` on apof_f4 and a
diagnostic of the roughness terms); everything below was fixed before the verification and replicate runs and is
reported as it came out.

(1) Orientation. (This first rule was revised: see "Orientation rule, revised" at the end
of part 3, which supersedes its statistic, thresholds and tables.) The new rule (`preprocess.orientation_scores` / `orient_gain`): for each of the 16 orientations the
covariance of the gain's deviation from its 33 px local mean with the frame sum's (movie hot / dead pixels left out,
gainest.pair_stats: values clipped at 8 robust sd, jackknife over 16 strips); a multiplying gain describes the pattern
with a negative covariance, so score = -cov. Taken when the best is >= 5 standard errors (ORIENT_Z) and leads the
runner-up by >= 3 standard errors of the covariance of the two gains' difference (ORIENT_MARGIN_Z; or the two differ by
< 5 % of the best's variance: the same correction); otherwise a warning and no gain ("unmatched"). Thresholds set from
the synthetic test before any real set but apof_f4 was run with them; not tuned afterwards.
- Synthetic (tests/test_gain_orient.py): 512 x 512 frames, 10 e- / px per movie (8 fractions), sensitivity = column
  lines 3 % x pixels 1.5 % with 0.03 % nearly dead pixels (0.2 - 1 % of the mean); the gain file = 1 / sensitivity or
  the sensitivity (to divide by), with 1.5 % noise of its own, stored in each of the 8 orientations, at the frames'
  size (all 16), at twice it (binned) and at half (repeated; 2 x 2 frame pixels per physical pixel) (6 each); frames
  corrected already and another detector's gain must give "unmatched". Pass = every case right; run on the code before
  (main 3b677922) and after.
- Real sets (`gain_eval.py orient`, every part-2 set with a gain file: bgal, t20s, calhm1, cgrp, apof_k3, bgal_k3, cb1,
  apof_eer, apof_f4): 6 movies of each set (evenly spaced, the first included - the one MotionCtf oriented the gain on),
  read as MotionCtf reads them; per movie the old flatness pick (main 3b677922, kept in the script as `flatness_pick`)
  and the new rule. Pass: apof_f4 "as is, inverted" on every movie; every set whose part-2 MotionCtf orientation agreed
  with the gain check (bgal, t20s, calhm1, cgrp, apof_k3, apof_eer) the same orientation on every movie; bgal_k3 and cb1
  (gains that describe < 0.3 of their movies' pattern) either the check's orientation or "unmatched".
- In-job (`gain_eval.py injob`): MotionCtf with the deposited gain on 40 movies of apof_f4 and of apof_eer (evenly
  spaced over the set; every other setting from the source's MotionCtf job, CTF none, figures none), new project each:
  the recorded orientation and the fixed-pattern check's match (gain_terms). Pass: apof_f4 match >= MATCH_MIN 0.3
  (part 2's check: 0.46 on 32 movies), apof_eer as part 2 (0.95 check; "as is, inverted").

(2) cgrp. Evidence before any fix: (a) the Fourier shell spacing at cgrp's box; (b) the held-out residual of the
estimate against the estimate's own predicted counting noise (its record: residual_pct) and its spectrum (part 2's
npz: white or structured); (c) the residual as a share of one micrograph's noise variance (held-out halves:
noise_pct^2 x 15 movies per half), and what that share would cost by the B-factor relation; (d) refinement noise:
`gain_eval.py replicate`: the deposited arm's Refine3D run again unchanged, then 4 random subsets of 90 % of the set's
micrographs (seed = subset number, the same micrographs in every arm), each arm's particles on them (a Select of the
arm's extraction) refined with the arm's own settings: FSC 0.143 (shell, interpolated) and the part-2 primary band
(half-map 7.66 - 9.575 A). Reading, fixed here: the gap is the estimate's when the estimate arm is coarser than the
deposited arm on at least 3 of the 4 subsets by more than the rerun's change, and the mean paired difference exceeds
twice its standard error; otherwise refinement noise. A fix is tried only if (b) or (c) point to something the
estimate misses (a structured residual, a residual above its predicted noise).

Commands (placeholders as part 2; CODE = this branch, run on the cluster, one GPU per job):

```bash
python scripts/gain_eval.py orient CASES/<case>.json --root G/runs/<case> -n 6 --out G/orient/<case>.json
python scripts/gain_eval.py injob CASES/<case>.json --root G/runs/<case> --work G/injob/<case> -n 40   # apof_f4, apof_eer
python scripts/gain_eval.py replicate CASES/cgrp.json --root G/runs/cgrp -k 4 --out G/replicate/cgrp.json
python scripts/gain_eval.py record3 records/data/gain-estimate-part3-2026-11-18.json G/orient/*.json \
  G/injob/*/injob.json G/replicate/cgrp.json --code "gain-fixes"
CELERIS_DEVICE=cpu pytest -q tests/test_gain_orient.py tests/test_wpc_eer.py
```

## Results, part 3

Run 2026-11-18 on the cluster (one RTX 4500 Ada / RTX A5000 per job), code = branch gain-fixes 0b6f43cc. Record:
records/data/gain-estimate-part3-2026-11-18.json (per movie: all 16 scores, the old pick and its roughness;
the in-job summaries; every replicate refinement).

Why the flatness test failed on apof_f4. The deposited 8k gain (relion_estimate_gain from the data, `--dont_invert`:
a sensitivity, to divide by) is ordinary apart from a few nearly dead pixels (median 7,522; 0.01 % quantile 22; 0.06 %
below half the median). Inverted, those pixels get gains of tens to hundreds of times the mean; at 8.5 e- / px per
movie their occasional counts times that gain dominate the frame sum's roughness, so every inverted orientation -
the right one included - was rougher than the frames alone (0.255 vs 0.238 on movie 0), and the pick fell among the
non-inverted, wrong orientations, a different one per movie. The synthetic test reproduces it with 0.03 % nearly
dead pixels: the old code picks wrong in every case (5 of 5 tests fail), the new rule passes all (16 orientations x
the frame grid, 6 each at twice and half the grid, frames corrected already and another detector's gain both
"unmatched").

Orientation on single movies, first rule (superseded: "Orientation rule, revised" below; 6 per set; old = the
flatness test; new = the covariance rule with a strip-jackknife z; lead = z of the best's covariance lead over the
runner-up):

| case | detector, e- / px per movie | part-2 MotionCtf | gain check, 32 movies (match) | old picks | new picks | best z | lead z | runner-up |
|---|---|---|---|---|---|---|---|---|
| apof_f4 | Falcon 4 EER, 8.5 | rotate 270 | as is, inverted (0.46) | rotate 270 x2, rotate 90 x2, flip x, anti-transpose | as is, inverted x6 | 98 - 135 | 62 - 81 | flip y, inverted |
| apof_eer | Falcon 4 EER, 6.1 - 7.0 | as is, inverted | as is, inverted (0.95) | as is, inverted x5, rotate 180 x1 | as is, inverted x6 | 36 - 56 | 27 - 46 | flip x / y, rotate 90 (inverted) |
| bgal | K2, 47 - 56 | rotate 270 | rotate 270 (0.91) | rotate 270 x6 | rotate 270 x6 | 77 - 82 | 77 - 81 | transpose |
| t20s | K2 super-res., 16 | flip y | flip y (0.60) | flip y x6 | flip y x6 | 38 - 39 | 82 - 121 | rotate 180 |
| calhm1 | K3, 33 | as is | as is (0.87) | as is x6 | as is x6 | 52 - 59 | 48 - 61 | flip y |
| cgrp | K3, 28 | flip y | flip y (0.69) | flip y x6 | flip y x6 | 135 - 155 | 10 - 11 | as is |
| apof_k3 | K3 super-res., 2.2 | flip y | flip y (0.32) | flip y x6 | flip y x6 | 53 - 55 | 65 - 72 | rotate 180 |
| bgal_k3 | K3 super-res., 2.2 - 2.4 | (not used) | as is (0.25) | as is x6 | as is x6 | 290 - 345 | 23 - 36 | flip x |
| cb1 | K2, 33 | (not used) | as is (0.23) | as is x6 | as is x6 | 155 - 200 | 119 - 166 | flip y |

In-job (MotionCtf with the deposited gain, 40 movies, new rule): apof_f4 records "as is, inverted" with the
fixed-pattern check's match 0.58 (part 2: -0.001 in "rotate 270"; held 1.39 % raw -> 0.52 % corrected, own pattern
0.94 %); apof_eer "as is, inverted", match 1.01 (part 2's check 0.95). The rule's cost: 3.3 - 24 s once per job and
gain (16 orientations on one movie's frame sum; 4k EER 18 - 20 s, K3 super-resolution 20 - 24 s), against 1 - 9 s for
the flatness test.

Reading (rule fixed in advance): every pass condition met. apof_f4 is now oriented as the gain check found it; the six
sets whose part-2 orientation agreed with the check keep it on every movie; bgal_k3 and cb1 (gains that describe 0.25
/ 0.23 of their movies' pattern) get the check's orientation, clearly (the rule decides orientation, not usefulness:
the fixed-pattern check judges that, as before). The old test was also unstable on apof_eer (1 of 6 movies wrong; the
part-2 job happened to read a good one). No real set came near the "unmatched" thresholds (lowest lead 10.5, cgrp:
its runner-up "as is" shares the gain's strong column lines).

cgrp (EMPIAR-10671), evidence:
- (a) Box 360 px x 0.83 A = 298.8 A: 7.66 A and 7.86 A are adjacent Fourier shells (39, 38). The 0.20 A is one shell;
  interpolated: deposited 7.50, none 7.58, estimate 7.79, estimate-many 7.67 A, while the primary-band means order
  differently (estimate-many 0.288 > deposited 0.255 > estimate 0.225 > none 0.209).
- (b) The estimate's residual on the 30 held-out movies (1.28 % rms per pixel) equals the counting noise its own
  record predicts (1.30 %: 5,653 counts per pixel in the estimate, Poisson 1.33 %); the estimate from 270 movies leaves
  1.11 % (predicted 1.30 x sqrt(200 / 270) = 1.12 %). The residual cross-power spectrum is flat from 16 to 1.8 A
  (1.5 - 1.8e-4 per shell; the deposited gain's ~0), and the ratio estimate / estimate-many is 1.28 - 1.35 at every
  frequency (270 / 200 = 1.35): white counting noise, no structured pattern the estimate misses. The deposited gain
  leaves 0.14 %: it was made from far more counts than 200 - 270 movies hold. Its 21,749 defect pixels vs the
  estimate's 13,084 (12,748 shared) leave no trace in the residual.
- (c) One micrograph's own noise variance (held-out halves: 4.91 % per half of 15 movies, so 19.0 % per movie) is 220x
  the estimate's residual variance: the residual adds 0.45 % to each micrograph's noise (estimate-many 0.34 %, no gain
  6.5 %), worth ~0.005 A at this map's B factor (422 A^2, as 0.45 % fewer particles). No gain, with 14x that
  residual, refined to the same 7.66 A as the deposited gain in part 2.
- (d) Refinement noise (Refine3D, each arm's own settings; FSC 0.143 shell (interpolated), primary half-map band mean
  7.66 - 9.575 A):

| run | deposited | none | estimate | estimate-many |
|---|---|---|---|---|
| all 200 micrographs (part 2) | 7.66 (7.50) 0.255 | 7.66 (7.58) 0.209 | 7.86 (7.79) 0.225 | 7.86 (7.67) 0.288 |
| the same, run again | 7.66 (7.51) 0.251 | - | - | - |
| subset 1 (180 micrographs) | 7.11 (7.10) 0.292 | 7.86 (7.75) 0.263 | 7.66 (7.57) 0.296 | 7.86 (7.75) 0.264 |
| subset 2 | 7.86 (7.84) 0.206 | 8.08 (7.92) 0.246 | 7.47 (7.43) 0.304 | 7.47 (7.39) 0.253 |
| subset 3 | 7.66 (7.48) 0.275 | 7.47 (7.34) 0.285 | 7.47 (7.34) 0.252 | 7.86 (7.83) 0.215 |
| subset 4 | 7.86 (7.70) 0.302 | 8.30 (8.10) 0.232 | 7.86 (7.75) 0.284 | 7.66 (7.65) 0.300 |

  Paired over the 4 subsets (interpolated, arm - deposited): estimate -0.01 +- 0.18 A (+0.47, -0.40, -0.15, +0.06),
  estimate-many +0.12 +- 0.24, none +0.25 +- 0.17; band means estimate +0.015, estimate-many -0.011, none -0.013. The
  deposited arm alone spans 7.10 - 7.84 A over subsets of 90 % of its micrographs; repeating a refinement unchanged
  moved it by 0.01 A.

Reading (rule fixed in advance): the estimate is coarser than the deposited arm on 2 of 4 subsets (needed 3) and its
mean paired difference (-0.01 A) is far inside twice its standard error: the part-2 gap is refinement noise of a
7.7 A, B 422 A^2 receptor map, where 10 % fewer micrographs moves the resolution by up to 0.55 A. (b) and (c) show
nothing the estimate misses, so no fix was tried; the only difference between the gains is the estimate's own white
counting noise (1.1 - 1.3 % per pixel, ~0.4 % of a micrograph's noise variance), which only more movies reduce. Part
2's cgrp line stands as measured, with this reading attached; at this resolution one refinement per arm cannot
separate the arms.

## apof_f4's deposited arm with the right orientation (part 3, asked after the above)

Protocol (before the run): part 2's apof_f4 deposited arm made again with this branch's MotionCtf (`gain_eval.py
bench2 --redo "deposited gain"`: new MotionCtf / Pick / Extract / Refine3D under labels + "_v2", the same settings,
movies and particles; every other arm's jobs reused, the gain check, scores and held-out pattern computed again), one
GPU on the cluster; the part-2 record and npz updated for this case only (`record2 --update`), the figure redrawn.
Rule as part 2.

Results (cluster, RTX 4500 Ada, 22:27 - 22:54):

| arm | FSC 0.143 (A, interpolated) | map-model 0.5 (A) | primary band 2.6-2.2 A (map-model) | 2.2-1.9 A | CTF fit mean / median (A) | drift (A) | frame shifts vs the deposited arm (A rms) |
|---|---|---|---|---|---|---|---|
| deposited, part 2 ("rotate 270": no correction) | 1.85 (1.842) | 1.848 | 0.899 | 0.765 | 2.41 / 2.12 | 5.96 | - |
| deposited, rerun ("as is, inverted") | 2.00 (1.987) | 1.937 | 0.851 | 0.657 | 2.45 / 2.38 | 4.30 | 0 |
| none | 1.85 (1.847) | 1.847 | 0.899 | 0.762 | 2.40 / 2.12 | 6.51 | 0.97 |
| estimate (200) | 1.85 (1.844) | 1.852 | 0.899 | 0.760 | 2.41 / 2.12 | 6.85 | 1.04 |
| estimate (270) | 1.86 (1.852) | 1.852 | 0.899 | 0.758 | 2.41 / 2.12 | 6.85 | 1.04 |

The rerun's MotionCtf: "as is, inverted" (z 100, lead 63), fixed-pattern check on its 200 movies 1.08 % raw -> 0.45 %
corrected, match 0.94 (part 2: -0.001), own pattern 0.72 %; 4,975 gain defect pixels. Held-out fixed pattern
unchanged (it used the check's orientation in part 2 already): none 1.81 %, deposited 0.61 %, estimate 0.88 %,
estimate-many 0.88 %.

Reading (part 2's rule, reference = deposited, r0 2.00 A): both estimates are as good as the reference (1.85 / 1.86
A <= 2.05; band +0.048 / +0.048), and so is no gain - on this set the deposited gain, applied correctly, gives the
worst map of the four (+0.15 A, band -0.048, map-model 0.5 +0.09 A, CTF fit median +0.26 A). Its micrographs are
already worse before refinement (CTF fit), and their frame alignment differs from every other arm by ~1 A rms with
less total drift (4.3 vs 6.5 - 6.9 A): the likeliest cause is the gain's own pattern (0.72 % per pixel, which the
movies do not have; a gain estimated from the data at 2x EER upsampling and averaged to the physical pixel), the
same in every fraction, pulling the alignment of ~0.5 e- / px fractions towards zero shift. Not tested further here.
Part 2's summary changes for this set: the estimate is as good as the reference (as before), and correct use of the
deposited gain costs 0.15 A against no correction.

## Orientation rule, revised (part 3, 2026-11-19)

(Superseded by "Orientation rule, third version" below: the shift null of this section accepted structured unrelated
gains and refused a true checkerboard gain. Kept for the record; artifact key `orient_shift_null`.)

Problems found in the first rule and what was done:
- False matches from column patterns: the first rule's z came from a jackknife over horizontal strips, and an
  accidental correlation between a gain's and a movie's column lines repeats in every strip. Reproduced: independent
  8 % column patterns, 512^2 px, 4 frames, 30 e- / px - the first rule accepted 5 of 6 unrelated gains. Fix: the score
  is judged against a null of the same gain circularly shifted (24 shifts; it keeps its own row / column lines), z =
  (score - null mean) / null sd, and the lead is taken against the next distinct orientation (orientations whose
  gains differ by < 5 % of the best one's variance are the same correction and are skipped; the lead's null = the
  two gains' difference map shifted). Unrelated column gains: 0 of 6 accepted (tests/test_gain_orient.py).
- Shift sizes, found on the real sets below while fixing (a synthetic test for each: the periodic case fails on the
  earlier version; the coarse-block case was added with the fix, not run on the earlier version): shifts of any size between 1/8 and 7/8 of the frame let even shifts keep a K2
  super-resolution gain's 2 x 2 sub-pixel pattern in phase (EMPIAR-10025's right gain z 1.1, "unmatched"); prime
  shifts of that size moved a K3 super-resolution gain's coarse blocks across each other (EMPIAR-10559's right gain z
  3 at every dose, "unmatched"; unrelated K3 gains z 5 - 11). Final: each shift +- a prime of 7 - 61 px in y and x - no
  short period keeps its phase, coarse blocks stay in place and cancel, column / row lines and pixels are misaligned.
- Thresholds: z >= 5 as before; lead >= 5 (was 3), set after the controls below: another session's gain on movies of
  the same detector type led by at most 2.8 while z reached 32 (its block structure is the detector type's), right
  gains led by >= 29 at full dose and >= 8 at 0.6 e- / px, synthetic 512^2 cases 6.1 - 9.3. The run below decided
  at lead >= 3; recomputed at 5 from the stored z / lead nothing changes (no right gain below 8, no control above 2.8).
- Versioning: a MotionCtf / TomoMotionCtf job stores `gain_orient_model` (2) when made; jobs without it keep the
  flatness rule (model 1, `preprocess._orient_flatness`, unchanged). A job's own run reuses its recorded orientation
  ("unmatched" too) on resume and in other processes; Polish and `gain_base` use the MotionCtf job's rule; caches are
  keyed by rule.
- Counting noise: being independent of the gain, it adds nothing to the score's expected value (unlike the frame
  sum's flatness, where the gain's own noise and its near-dead pixels do), but it sets the score's spread: the dose
  sweep below shows how z and the lead fall with counts.
- `gain_eval.py`: `gain_on` returns no gain for "unmatched", estimates are read as is, verdicts treat an unmatched
  deposited arm as no gain.

Protocol of the re-check (before the run): every part-2 set with a gain file, 6 movies each as in part 3 (`gain_eval.py
orient`), plus the rule on the first 50 / 25 / 10 % of each movie's frames (dose sweep, `--windows`) and with another
session's gain (structured, unrelated control, `--other-gain`: EER 10568 <-> 10424, K2 10204 <-> 10025 (its
super-resolution gain binned), K3 10444 <-> 10671, 10559 with 10444's gain repeated 2 x 2, 10446 with 10671's, 10288
with 10204's). Pass: every set keeps the orientation the benchmark used (the gain check's for bgal_k3 / cb1), at every
dose share; every control "unmatched".

Results (cluster, one GPU, code = this branch; record
records/data/gain-estimate-part3-2026-11-18.json (rewritten), key `orient`; the first rule's results under `orient_v1`):

| case | e- / px per movie | benchmark orientation | new rule (6 movies) | z | lead (next distinct) | flatness test, same movies | control gain: z, lead (all "unmatched") |
|---|---|---|---|---|---|---|---|
| apof_f4 (10568, EER) | 8.4 - 8.5 | as is, inverted (part-3 rerun) | as is, inverted x6 | 53 - 66 | 72 - 102 (flip y, inverted) | 4 different wrong ones | 10424's: 0.9 - 3.2, <= 1.2 |
| apof_eer (10424, EER) | 6.1 - 7.0 | as is, inverted | as is, inverted x6 | 43 - 71 | 29 - 45 | right x5, rotate 180 x1 | 10568's: 1.0 - 4.5, <= 2.2 |
| bgal (10204, K2) | 47 - 56 | rotate 270 | rotate 270 x6 | 664 - 796 | 569 - 716 (transpose) | right x6 | 10025's: 4.3 - 6.2, <= 1.5 |
| t20s (10025, K2 s.-res.) | 16 | flip y | flip y x6 | 860 - 980 | 31 - 37 (rotate 180) | right x6 | 10204's: 2.3 - 2.7, <= 1.8 |
| calhm1 (10444, K3) | 33 | as is | as is x6 | 24 - 26 | 138 - 189 (flip y) | right x6 | 10671's: 4.9 - 5.6, <= 1.6 |
| cgrp (10671, K3) | 28 | flip y | flip y x6 | 24 - 25 | 223 - 302 (as is) | right x6 | 10444's: 5.3 - 5.6, <= 2.8 |
| apof_k3 (10559, K3 CDS s.-res.) | 2.1 - 2.2 | flip y | flip y x6 | 540 - 577 | 184 - 213 (rotate 180) | right x6 | 10444's: 25.9 - 31.5, <= 1.6 |
| bgal_k3 (10446, K3 s.-res.) | 2.2 - 2.4 | (gain not used; check: as is) | as is x6 | 296 - 313 | 29 - 39 (flip x) | right x6 | 10671's: 1.5 - 1.8, <= 0.8 |
| cb1 (10288, K2) | 33 | (gain not used; check: as is) | as is x6 | 112 - 141 | 142 - 197 (flip y) | right x6 | 10204's: 1.8 - 4.6, <= 0.8 |

Dose sweep (the first share of each movie's frames; picks over 6 movies, z and lead ranges):

| case | 50 %: e- / px, z, lead | 25 % | 10 % | picks |
|---|---|---|---|---|
| apof_f4 | 4.2; 46 - 61; 53 - 68 | 1.9; 45 - 54; 36 - 48 | 0.9; 37 - 54; 23 - 35 | as is, inverted at every share |
| apof_eer | 3.3 - 3.8; 34 - 54; 22 - 39 | 1.7 - 1.9; 21 - 38; 18 - 25 | 0.6; 12 - 21; 8 - 14 | as is, inverted at every share |
| bgal | 23 - 27; 564 - 784; 515 - 773 | 11 - 14; 489 - 796; 450 - 625 | 4.8 - 5.7; 358 - 616; 313 - 377 | rotate 270 |
| t20s | 8; 816 - 1056; 31 - 36 | 4.2; 708 - 991; 28 - 35 | 1.7; 622 - 911; 23 - 31 | flip y |
| calhm1 | 16; 25 - 26; 99 - 152 | 8.5; 24 - 26; 74 - 111 | 3.0; 23 - 27; 49 - 75 | as is |
| cgrp | 14; 23 - 24; 204 - 276 | 7.2; 20 - 21; 177 - 231 | 2.9; 17; 160 - 178 | flip y |
| apof_k3 | 1.1; 502 - 568; 155 - 207 | 0.56; 405 - 441; 134 - 156 | 0.25; 206 - 221; 70 - 92 | flip y |
| bgal_k3 | 1.1 - 1.2; 295 - 310; 24 - 34 | 0.53 - 0.58; 290 - 323; 20 - 34 | 0.21; 279 - 301; 14 - 18 | as is |
| cb1 | 16.5; 115 - 144; 102 - 151 | 8.2; 95 - 114; 77 - 104 | 3.3; 62 - 85; 50 - 83 | as is |

Reading: every pass condition met. Every set keeps the orientation the benchmark used (10568: the orientation of its
part-3 rerun), on every movie and at every dose share down to 0.2 - 0.9 e- / px; no benchmark arm needs a rerun. Every
control is "unmatched" - by the lead, not always by z: a gain of the same detector type in another session shares its
coarse structure and scores z 5 - 32 in its best orientation, but no orientation of it leads the others (<= 2.8),
while every right gain leads by >= 8. bgal_k3 and cb1 (gains the gain check judged to describe only 0.25 / 0.23 of
their movies' pattern) are oriented clearly; whether such a gain helps is the fixed-pattern check's judgement, not
the orientation's. The in-job runs above (first rule) chose the same orientations as this rule does.

## Orientation rule, third version: chosen on some frames, judged by the fixed pattern it removes on the others (2026-11-19)

Problems found in the revised rule: (P1) unrelated gains with periodic 2 x 2 cells (8 / 16 %) or 2 x 8 detector
blocks (10 / 20 %) were accepted at z up to 595 / lead 43.5 and raised the movies' detector pattern (4.3 -> 11.3 %,
11.5 -> 23.0 %) - a shifted copy of a gain is not an independent realisation of its cells or blocks; a true
checkerboard gain (0.9 / 1.1) was refused, every shift keeping its phase; (P2) on 36^2 frames every shifted overlap was
empty, the null sd 0 and z infinite (6 of 6 unrelated gains accepted). Reproduced as tests first (12 of 15 new cases
failed on the revised rule); another cutoff could not fix it.

The rule now (`preprocess.orientation_scores`, model 2): the frames are dealt into three parts by frame number (i mod
3). The orientation is chosen on the first part (largest -cov(gain deviation, frame-sum deviation), as before). It is
applied only if it lowers the movie's fixed pattern on the other two parts, which the choice did not see: their
counting noise is independent, so cov(dV1, dV2) is the movies' fixed pattern (with the specimen) and cov(d(V1 G), d(V2
G)) what is left after the gain; the drop between the two counts the pattern the gain removes less the pattern it adds
(its estimation noise, its defects, a pattern the movies lack), exactly, not to first order (with 8 - 16 % cells the
first-order estimate accepted a gain that raised the pattern 7.9 -> 8.2 %). Its standard error comes from the
per-pixel products (each pixel's noise independent). Thresholds: drop >= 5 standard errors (ORIENT_Z), and >= 5 more
than the next distinct orientation's drop (ORIENT_MARGIN_Z); fewer than 3 frames or 16,384 pixels to judge on:
not judged. A periodic or block pattern is judged by what its correction does: a gain whose cells or blocks match the
movie's lowers the pattern, one that does not raises it. Versioning, caches, reuse of a recorded orientation: as in
the revised rule.

Tests (tests/test_gain_orient.py, 30 cases; the previous rule failed 12 of the 15 new ones): unrelated cell / block
gains (8 seeds) never leave more detector pattern than no gain; the true checkerboard gain is applied (residual
< 1 %); 36^2 frames are not judged; every earlier case (16 orientations x 3 gain grids, near-dead pixels, unrelated
column gains, a periodic sub-pixel pattern, coarse blocks at 2.2 e- / px, versioning) passes.

Real sets (same protocol and movies as the revised rule's re-check; drop = fixed pattern removed on the judged frames,
before = the pattern without the gain, both % rms per frame pixel, specimen included):

| case | benchmark orientation | best orientation (6 movies) | before | removed | z | lead (next distinct) | applied | another session's gain: drop z |
|---|---|---|---|---|---|---|---|---|
| apof_f4 (10568, EER) | as is, inverted | as is, inverted x6 | 3.3 - 3.6 | 1.5 | 30 - 33 | 191 - 198 | yes x6 | -42 to -37 (no) |
| apof_eer (10424, EER) | as is, inverted | as is, inverted x6 | 3.3 - 4.0 | -0.3 to 0.3 | -2.6 to 2.9 | 20 - 25 | no x6 | -126 to -58 (no) |
| bgal (10204, K2) | rotate 270 | rotate 270 x6 | 7.1 - 7.6 | 6.4 - 6.6 | 550 - 580 | 688 - 762 | yes x6 | -400 to -364 (no) |
| t20s (10025, K2 s.-res.) | flip y | flip y x6 | 8.5 - 9.2 | -2.1 to -1.9 (adds) | -38 to -33 | 103 - 105 | no x6 | -546 to -542 (no) |
| calhm1 (10444, K3) | as is | as is x6 | 3.7 - 4.1 | 1.0 | 38 - 40 | 132 - 135 | yes x6 | -372 to -367 (no) |
| cgrp (10671, K3) | flip y | flip y x6 | 5.8 - 6.0 | 4.8 - 4.9 | 335 - 338 | 255 - 260 | yes x6 | -80 to -78 (no) |
| apof_k3 (10559, K3 CDS s.-res.) | flip y | flip y x6 | 13.1 - 13.2 | 12.6 - 12.7 | 356 - 360 | 189 - 192 | yes x6 | -25 to -24 (no) |
| bgal_k3 (10446, K3 s.-res.) | (not used; check: as is) | as is x6 | 9.1 - 9.9 | 7.0 | 160 - 175 | 22 - 23 | yes x6 | -135 to -125 (no) |
| cb1 (10288, K2) | (not used; check: as is) | as is x6 | 4.8 - 5.0 | 0.9 - 1.0 | 23 - 27 | 136 - 138 | yes x6 | -377 to -372 (no) |

Dose sweep (the first 50 / 25 / 10 % of the frames; applied on how many of 6 movies): apof_f4 6 / 4 / 0 (10 %: 2
fractions, too few to split in three); bgal, calhm1, cgrp, apof_k3, cb1 6 / 6 / 6; bgal_k3 6 / 5 / 0 (0.2 e- / px);
apof_eer and t20s 0 at every share (as at full dose).

Reading:
- Every unrelated control gain raises the movies' pattern (drop z -25 to -546) and is not applied; every best
  orientation is the benchmark's (the gain check's for bgal_k3 / cb1), with leads of 20 - 762.
- Two deposited gains are now not applied although the orientation is found clearly: EMPIAR-10424's removes no net
  pattern at the frame pixel (its own pattern as large as what it removes; part 2's held-out pattern 0.75 % without vs
  0.79 % with it), EMPIAR-10025's (Leginon norm) adds more than it removes (its own counting noise; part 2: 2.19 vs
  4.24 % on held-out movies). On both sets part 2's maps with and without the gain were the same by the rule (10424:
  2.22 vs 2.21 A; 10025: 2.76 vs 2.71 A), so no benchmark arm needs a rerun; with this rule MotionCtf runs those two
  sets as part 2's no-gain arm.
- The rule judges a gain by whether it lowers these movies' fixed pattern, not by whether it is the detector's
  reference: a correct but noisy reference is left out (with a warning naming the drop), and the gain estimate is
  the alternative MotionCtf offers.
- The dose sweep shows the cost of splitting the frames in three: at <= 2 e- / px per part some movies are not judged
  (no gain, with a warning); MotionCtf judges on the job's first movie at full dose.

## Orientation rule, third version: its standard error and its lead (2026-11-21)

Checks of the third version, each claim tested against the code first:
- Real: the lead was taken over the first distinct orientation in the choosing part's order and the loop stopped
  there, although another distinct orientation could be closer on the judged parts. Now the smallest lead over every
  distinct orientation (`leads` lists them all). EMPIAR-10568: 191 (flip y, inverted) -> 59 (flip y) per movie, other
  sets 0 - 25 % lower; a synthetic seed where the closest is not the first is a test.
- Real: an all-zero or all-non-finite gain left no pixel to judge on and divided by zero; now "not judged", no gain.
  `gain_eval.py orient` indexed the scores of an unjudgeable movie; guarded. (Both tests fail on ca78686c.)
- Checked, no decision depends on it (below): the standard error takes each pixel's products as independent, while
  the deviations are from a 33 px local mean and the specimen and the pattern correlate neighbours; a 30-fold
  underestimate had been suggested.

Protocol (before the run): on the six movies of each set above, at full dose, on the first 50 and 25 % of the frames
and with the other session's gain (`gain_eval.py orient-se`, record key `orient_se`), the drop's and the lead's
standard error three ways: per pixel (the rule's); from tile means (16 - 512 px tiles; a ratio estimator); and by a
delete-a-group jackknife over the judged parts' frames (up to 8 groups per part, frame numbers j mod 8). The counting
noise is independent between frames whatever its correlation within a frame (charge sharing, super-resolution
sub-pixels, the local mean), so the jackknife measures the drop's error given the movie's pattern and specimen, which
is what the rule asks; the tile error also counts how the gain's effect varies over the detector. Recalibrate only if
the honest error changes decisions. A synthetic check first: one fixed pattern and specimen, fresh counting noise per
draw (20 draws, 512^2 px, 24 frames): the per-pixel error was 1.16 / 1.07 / 1.09 x the drop's spread over the draws
(flat specimen / specimen with gradient and blobs / counts shared with the next pixel), the jackknife 1.17 / 1.09 /
1.05 x; tile means up to 1.26 x.

Results (cluster, one GPU per set; the rule as committed; ratios = other error / per-pixel error, ranges over the six
movies; applied = drop and lead both >= 5 with that error):

| case | z per pixel | z jackknife | jackknife / pixel, drop | lead per pixel | lead jackknife | jackknife / pixel, lead | tiles / pixel, 128 / 512 px | applied (pixel / jackknife) |
|---|---|---|---|---|---|---|---|---|
| apof_f4 (10568, EER) | 31 - 33 | 19 - 32 | 0.97 - 1.6 | 59 - 61 | 37 - 80 | 0.74 - 1.6 | 2.6 - 3.0 / 4.5 - 5.4 | 6 / 6 |
| apof_eer (10424, EER) | -2.6 - 2.9 | -1.9 - 3.3 | 0.66 - 1.7 | 17 - 24 | 10 - 29 | 0.66 - 1.7 | 1.0 - 1.1 / 1.2 - 1.5 | 0 / 0 |
| bgal (10204, K2) | 550 - 580 | 447 - 740 | 0.78 - 1.2 | 660 - 703 | 768 - 1133 | 0.62 - 0.91 | 6.4 - 7.1 / 6.6 - 7.2 | 6 / 6 |
| t20s (10025, K2 s.-res.) | -38 to -33 | -52 to -23 | 0.69 - 1.5 | 103 - 105 | 87 - 126 | 0.83 - 1.2 | 1.5 - 1.6 / 3.9 - 4.0 | 0 / 0 |
| calhm1 (10444, K3) | 38 - 40 | 36 - 57 | 0.68 - 1.1 | 101 - 103 | 92 - 159 | 0.64 - 1.1 | 3.0 - 3.3 / 6.2 - 7.2 | 6 / 6 |
| cgrp (10671, K3) | 335 - 338 | 330 - 437 | 0.77 - 1.0 | 255 - 260 | 313 - 472 | 0.54 - 0.82 | 2.3 / 7.5 - 7.8 | 6 / 6 |
| apof_k3 (10559, K3 CDS s.-res.) | 356 - 360 | 240 - 347 | 1.0 - 1.5 | 189 - 192 | 119 - 197 | 0.96 - 1.6 | 1.2 / 2.4 - 2.6 | 6 / 6 |
| bgal_k3 (10446, K3 s.-res.) | 160 - 175 | 124 - 150 | 1.1 - 1.4 | 22 - 23 | 11 - 18 | 1.3 - 2.0 | 1.0 / 1.2 - 1.4 | 6 / 6 |
| cb1 (10288, K2) | 23 - 27 | 25 - 43 | 0.56 - 1.1 | 133 - 136 | 134 - 232 | 0.59 - 1.0 | 0.98 - 1.1 / 0.96 - 1.3 | 6 / 6 |

Over all 162 rows with >= 4 jackknife groups per part (movies, windows, controls): jackknife / per-pixel error median
1.07 (10 - 90 %: 0.77 - 1.49) for the drop, 0.98 (0.68 - 1.45) for the lead. The two K3 super-resolution sets are
above 1 on every movie (full-dose medians: apof_k3 drop 1.27, lead 1.22; bgal_k3 drop 1.27, lead 1.52) - neighbouring
super-resolution pixels share counts; the other seven sets (EER, K2 counting and super-resolution, K3 counting) have
full-dose medians 0.71 - 1.28. The largest ratios (up to 7) are on control gains whose
drop is far below 0 (z -5 to -58 with the jackknife). Tile errors grow with the tile without a plateau (bgal 2.8 x at
16 px, 7 x at 128 - 512 px) while the jackknife stays at 0.8 - 1.2 on the same movies: what tiles add is how much
pattern the gain removes in one part of the detector or another, which is fixed for the movie and is not noise of its
drop. The drop's spread between the six movies (different specimen and dose) is 0.4 - 2.2 jackknife errors on eight
sets and 11 on bgal (47 - 56 e- / px per movie); every set's drop has one sign on all six movies except apof_eer's,
which is 0 within its error (z -2.6 to 2.9).

Decisions: none moves at full dose, with any of the errors: no applied gain falls below 11 jackknife errors (lead,
bgal_k3), no control rises above 0 (drop) under any error. In the dose windows, with 3 or fewer frames per judged part:
bgal_k3 at 25 % (0.5 e- / px, 3 jackknife groups per part) movie 0 lead 7.7 per pixel vs 4.1 with the jackknife;
apof_f4 at 25 % (1.9 e- / px, one frame per part: no jackknife) movie 40 lead 5.5 per pixel vs 4.7 with 128 px
tiles; bgal_k3 at 25 % movie 40 lead 5.0 per pixel vs 4.8 with 512 px tiles. These sit at the threshold with any
error, are judged on one or three frames per part, and MotionCtf judges on the first movie at full dose. The rule keeps
the per-pixel error and its thresholds (5, 5); on K3 super-resolution frames it is about 1.3 - 1.5 x too small, which
makes the thresholds about 3.5 jackknife errors there.

The lead over every distinct orientation (rerun of the orient protocol above, same movies; record key `orient`
replaced): at full dose and at 50 % every decision as before; leads apof_f4 59 - 61 (was 191 - 198), bgal 660 - 703
(688 - 762), apof_eer 17 - 24 (20 - 25), calhm1 101 - 103 (132 - 135), cb1 133 - 136 (136 - 138), the rest within 1 %.
apof_f4 at 25 % of the frames (4 frames, 1.9 e- / px) is now applied on 1 of 6 movies (was 4): its closest competitor
is the same gain not inverted (leads 1.9 - 5.5), which the old loop never reached (it compared with flip y, inverted:
6.6 - 7.3). No wrong orientation was applied before or after; the change is fewer low-dose movies judged clear.
