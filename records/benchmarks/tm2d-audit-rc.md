# TemplateMatch cascade on 30 lamella images (EMPIAR-11544), at the 0.4.0 release candidate

- Code: commit 9c46b128d327bcfc093e1a52ff119d1b59acb522 (the 0.4.0 release candidate; clean detached
  worktree <code>, no patches, no wrapper: `sieve_basis` is logged by
  scripts/tm2d_audit.py itself). a conda environment, PyTorch 2.14.1+cu130, PYTHONPATH = the worktree.
- Hardware: the RTX 5090 workstation (1x RTX 5090 32 GB, 475 W limit, driver 615.71.09; 32 CPU threads, 122.9 GB RAM,
  local NVMe). Each arm under `systemd-run --user --scope -p MemoryMax=48G`; GPU ledger at its default
  location (CELERIS_GPU_LOCKS not set, as the scripts expect).
- Dates (local time): real images 2026-12-12 23:24:58-23:34:11; phase-randomised seed 0 23:34:16-23:43:05, seed 1
  23:44:15-23:52:50, seed 2 23:52:55-2026-12-13 00:01:29.
- Data (read in place, nothing copied): the 30 micrographs, CTF table, 6Q8Y 60S template (j003_map.mrc, 1.06 A/px) and
  deposited peaks (mip_peaks.npz, 10,082 peaks >= 7.85 on 30 images) of the rehearsal,
  <data>/; meta.json = the rehearsal's (same image order, so the same noise
  seeds per image).
- Search: `scripts/tm2d_audit.py run meta.json run_real` (and `--null phase --seed 0|1|2`): TemplateMatchSettings
  defaults of this commit (mode fast = cascade with the low-rank sieve), diameter 341.7 A as in the record; 3.5 A,
  2.5 / 1.5 deg, 13 planes: 20,592,000 trials per image; automatic threshold 7.724 on every image. Scoring:
  `tm2d_audit.py eval --mip mip_peaks.npz --radius 20` (one to one, 20 A) and `tm2d_audit.py nulls`.
- Tuning images: 105, 111, 138; the other 27 are "not tuned".

## Idle conditions

Gate before each arm (gate.py: 1-min load < 6, CPU busy < 10 of 32 threads over 5 s, no compute process on the GPU
other than the desktop's own): all four arms started idle; seed 1 waited 65 s (load 6.59 at the end of seed 0, from
another session's CPU tests). Logged every ~10 s during the runs (monitor.jsonl): during the real-image arm load 1.3-3.8,
CPU busy 1.6-3.8 threads, and no compute process on the GPU but this run and the desktop's (remote desktop 871 MiB,
Firefox 420-520 MiB, a desktop app's GPU process 266 MiB, ChimeraX 240 MiB, two portals < 20 MiB). Same during the
three null arms. Another session's CPU-only tests (CELERIS_DEVICE=cpu, 1-2 cores) ran in the background throughout.

## Headline

| | This run (9c46b128d) | Earlier record |
| :-- | --: | --: |
| Picks, 30 images | 10,755 | 10,751 |
| Recall of the 10,082 deposited peaks | 0.9229 (9,305) | 0.9232 / 92.3 % |
| Recall on the 27 images not tuned | 0.9209 (8,024 / 8,713) | 0.921 (SN6 table; main text: pending) |
| Picks on the 27 images not tuned | 9,243 | pending |
| Recall of the exhaustive set (9,604) | not measured: the truth_<stem>.npz files are not on this workstation (see below) | 0.9680 |
| Time per image, median (all 30) | 17.5 s (mean 18.1 s; mean 17.7 s without the first image, 30.0 s with warm-up) | 18 s (main) |
| Time per image, first 6 images, median | 17.4 s | 17.6 s (SN6) |
| Stages, median (s) | sieve 6.5, screen 4.6, middle 3.6, refine 1.1, statistics 1.6 | sieve 6.3, screen 4.7, middle 3.6 |
| Sieve basis size M | 1,423-1,780, median 1,583 | not printed |
| Phase-randomised images, picks at the threshold | seed 0: 23 (0.77 per image), seed 1: 7 (0.23), seed 2: 18 (0.60); mean 16.0 (0.53 per image), range 7-23 | 10 (0.33) |
| Null: highest z per image, median (max) | 7.69 (8.38) over the 90 images; per seed 7.74 (8.38), 7.67 (8.06), 7.69 (8.13) | pending |
| Null candidates >= 7.0 (seeds 0 / 1 / 2) | 929 / 952 / 984 | - |

Recall by deposited cisTEM z (this run, default low-rank sieve): 7.85-8.35 0.584 (888 peaks), 8.35-8.85 0.829 (972),
8.85-9.85 0.940 (2,192), 9.85-11 0.970 (2,520), 11-13 0.988 (2,767), >= 13 0.997 (743). SN6 prints the exact-sieve values
(0.586 / 0.845 / 0.939 / 0.968 / 0.987 / 0.997, "not repeated").

Picks no deposited peak holds: 1,450 (z median 8.88; 654 within 1 of the threshold; 1,235 within 150 A of another
pick, 1,259 within 150 A of a deposited peak).

## Per image (time = S.run wall time; M = sieve basis size)

| # | Image | Tuned | s | sieve / screen / mid / refine / stats s | M | Picks | Deposited | Found | Recall | Null picks seed 0 / 1 / 2 |
|--:|:--|:--|--:|:--|--:|--:|--:|--:|--:|:--|
| 1 | 105_Sep12_18.54.50_185_1 | yes | 29.98 | 17.78 / 4.84 / 3.69 / 1.59 / 1.92 | 1428 | 196 | 193 | 176 | 0.912 | 0 / 1 / 1 |
| 2 | 111_Sep12_19.09.17_193_1 | yes | 17.37 | 6.05 / 4.61 / 3.73 / 1.21 / 1.67 | 1478 | 585 | 526 | 496 | 0.943 | 0 / 1 / 1 |
| 3 | 113_Sep12_19.20.31_197_1 |  | 17.17 | 6.1 / 4.59 / 3.66 / 1.08 / 1.62 | 1485 | 251 | 236 | 205 | 0.869 | 1 / 1 / 0 |
| 4 | 131_Sep13_10.52.39_221_1 |  | 17.46 | 6.65 / 4.62 / 3.64 / 1.01 / 1.42 | 1612 | 105 | 111 | 94 | 0.847 | 0 / 0 / 0 |
| 5 | 135_Sep13_10.23.29_229_1 |  | 16.28 | 5.77 / 4.61 / 3.63 / 0.9 / 1.27 | 1468 | 57 | 60 | 48 | 0.800 | 2 / 0 / 2 |
| 6 | 136_Sep13_10.27.07_231_1 |  | 17.66 | 6.65 / 4.62 / 3.57 / 1.08 / 1.62 | 1646 | 274 | 266 | 233 | 0.876 | 1 / 1 / 1 |
| 7 | 138_Sep13_11.05.15_233_1 | yes | 18.03 | 6.39 / 4.62 / 3.7 / 1.48 / 1.72 | 1564 | 731 | 650 | 609 | 0.937 | 1 / 0 / 0 |
| 8 | 139_Sep13_11.07.13_235_1 |  | 18.07 | 6.49 / 4.56 / 3.72 / 1.33 / 1.86 | 1658 | 703 | 608 | 580 | 0.954 | 1 / 0 / 1 |
| 9 | 140_Sep13_11.09.36_237_1 |  | 18.86 | 7.08 / 4.81 / 5.15 / 0.69 / 1.02 | 1780 | 498 | 501 | 442 | 0.882 | 0 / 0 / 1 |
| 10 | 141_Sep13_10.57.04_239_1 |  | 18.11 | 6.89 / 4.57 / 3.57 / 1.27 / 1.7 | 1673 | 717 | 640 | 577 | 0.902 | 1 / 0 / 1 |
| 11 | 142_Sep13_11.01.22_241_1 |  | 17.72 | 6.53 / 4.57 / 3.66 / 1.17 / 1.68 | 1613 | 487 | 435 | 423 | 0.972 | 0 / 0 / 0 |
| 12 | 143_Sep13_11.17.52_243_1 |  | 17.81 | 7.03 / 4.63 / 3.5 / 1.03 / 1.5 | 1740 | 318 | 306 | 281 | 0.918 | 0 / 0 / 0 |
| 13 | 144_Sep13_11.20.47_245_1 |  | 25.07 | 7.19 / 5.62 / 10.28 / 0.75 / 1.13 | 1776 | 333 | 323 | 303 | 0.938 | 0 / 0 / 0 |
| 14 | 146_Sep13_10.20.11_249_1 |  | 16.79 | 6.13 / 4.62 / 3.62 / 0.95 / 1.37 | 1478 | 84 | 72 | 65 | 0.903 | 1 / 0 / 0 |
| 15 | 147_Sep13_11.25.08_251_1 |  | 17.79 | 6.71 / 4.62 / 3.56 / 1.16 / 1.62 | 1628 | 408 | 371 | 343 | 0.925 | 2 / 1 / 0 |
| 16 | 147_Sep13_11.27.34_253_1 |  | 16.51 | 5.58 / 4.54 / 3.6 / 1.1 / 1.57 | 1423 | 253 | 230 | 209 | 0.909 | 0 / 0 / 0 |
| 17 | 150_Sep13_11.35.16_257_1 |  | 16.87 | 6.84 / 4.52 / 3.31 / 0.86 / 1.24 | 1726 | 113 | 129 | 103 | 0.798 | 2 / 0 / 0 |
| 18 | 151_Sep13_11.42.25_259_1 |  | 17.42 | 7.01 / 4.56 / 3.56 / 0.86 / 1.24 | 1768 | 464 | 442 | 424 | 0.959 | 2 / 0 / 0 |
| 19 | 153_Sep13_11.46.34_261_1 |  | 16.88 | 5.95 / 4.54 / 3.56 / 1.13 / 1.59 | 1530 | 375 | 361 | 309 | 0.856 | 0 / 0 / 0 |
| 20 | 154_Sep13_11.39.01_265_1 |  | 17.29 | 6.22 / 4.55 / 3.62 / 1.17 / 1.62 | 1589 | 430 | 418 | 390 | 0.933 | 0 / 0 / 0 |
| 21 | 158_Sep13_13.03.40_267_1 |  | 17.79 | 6.91 / 4.55 / 3.53 / 1.11 / 1.59 | 1725 | 380 | 355 | 335 | 0.944 | 1 / 0 / 1 |
| 22 | 163_Sep13_13.21.12_279_1 |  | 17.08 | 6.0 / 4.51 / 3.71 / 1.14 / 1.58 | 1536 | 387 | 364 | 358 | 0.984 | 1 / 1 / 0 |
| 23 | 47_Sep12_13.10.33_156_1 |  | 16.96 | 6.23 / 4.49 / 3.5 / 1.04 / 1.58 | 1565 | 122 | 119 | 109 | 0.916 | 1 / 0 / 2 |
| 24 | 79_Sep12_16.03.49_167_1 |  | 18.03 | 7.24 / 4.65 / 3.55 / 0.97 / 1.5 | 1748 | 259 | 249 | 232 | 0.932 | 0 / 0 / 1 |
| 25 | 93_Sep12_18.05.02_201_1 |  | 17.63 | 6.48 / 4.61 / 3.71 / 1.12 / 1.61 | 1577 | 340 | 328 | 307 | 0.936 | 1 / 0 / 1 |
| 26 | 94_Sep12_18.09.52_203_1 |  | 17.61 | 6.46 / 4.59 / 3.71 / 1.13 / 1.61 | 1549 | 371 | 346 | 333 | 0.962 | 4 / 0 / 1 |
| 27 | 95_Sep12_18.14.14_205_1 |  | 17.31 | 6.2 / 4.6 / 3.7 / 1.09 / 1.62 | 1518 | 291 | 284 | 259 | 0.912 | 0 / 0 / 1 |
| 28 | 95_Sep12_18.17.26_207_1 |  | 17.11 | 5.76 / 4.6 / 3.75 / 1.21 / 1.67 | 1467 | 474 | 437 | 406 | 0.929 | 0 / 0 / 0 |
| 29 | 97_Sep12_18.28.38_211_1 |  | 18.0 | 7.0 / 4.62 / 3.55 / 1.12 / 1.6 | 1705 | 442 | 423 | 393 | 0.929 | 1 / 0 / 0 |
| 30 | 98_Sep12_18.32.40_213_1 |  | 16.88 | 5.81 / 4.59 / 3.62 / 1.13 / 1.62 | 1470 | 307 | 299 | 263 | 0.880 | 0 / 1 / 3 |

(Image order = movie order of the MotionCtf job, as in the rehearsal. The first image carries the warm-up: sieve 17.8 s
against ~6.5 s. Image 144 is slow in every run - 25 s here, 24.5 s in the rehearsal - its middle stage takes 10 s.
This eval attributes the deposited peaks of the two images whose names start with 147 / 95 to each image separately;
the rehearsal's table gave both images of a pair the same count.)

## Against earlier runs on this workstation

- the 0.4.0 release candidate 076e544ea (2026-12-12): 10,751 picks, 0.923 (9,306), 0.921 (8,025 / 8,713),
  median 17.6 s, M 1,423-1,780 median 1,577, nulls 23 / 7 / 18. This run: 10,755 picks (+4), 9,305 found (-1), 8,024
  untuned (-1), M median 1,583, nulls 23 / 7 / 18 identical. The cascade is reproducible to a few picks across the
  commits since 076e544ea.
- Rehearsal a6ee1413 (before the depth rule was put back within min_dist / 2): 10,447 picks, 0.898 / 0.896.

## Not measured here

- Recall of the exhaustive set (9,604): the set is `truth_<stem>.npz` (our exhaustive statistic at every deposited
  peak), made on the cluster for the audit; no truth_*.npz is on this workstation's disks (searched
  <work> and the workstation's data disks to depth 7-8), and tm2d_audit.py has no command
  that makes them. `tm2d_audit.py eval ... --truth DIR` on the cluster's folder against run_real/ gives it (the run's
  per-image npz files are in run_real/).
- The exhaustive search vs cascade on image 113 (12.3 h): stays with its commit.

## Files

<run>/r17/: run_r17.sh (gate + arms), meta.json, commit.txt, started.txt,
run_real.log / run_null{0,1,2}.log (one JSON line per image: picks, seconds, stages, sieve_basis, sieve_share),
run_real/ and run_null{0,1,2}/ (per-image npz: every stored candidate, pose, defocus, stage times; info.json),
eval_real.json (recall, per image, by z), nulls_{0,1,2}.json, gpu_before_*.csv / gpu_after_*.csv, summarize.py.
Condition logs: ../idle_log.jsonl (each gate check), ../monitor.jsonl (every ~10 s), ../gate.py, ../monitor.py.

## Addendum (2026-12-13): recall of the exhaustive set

The truth files were found on the GPU cluster (the tm2d audit folder `tmfast3/lsf`, written 2026-11-01: 30
`truth_<stem>.npz`, 9,604 entries with z >= threshold of 10,070, i.e. the exhaustive set). `tm2d_audit.py eval meta.json
run_real --mip mip_peaks.npz --radius 20 --truth <that folder, copied>` from this rerun's code tree, on the CPU, against
the unchanged run_real/ of this record (data: tm2d-audit-rc.json `eval_real_truth`):

| | All 30 images | 27 images not tuned |
| :-- | --: | --: |
| Recall of the exhaustive set | 0.9676 (9,293 / 9,604) | 0.9673 (8,014 / 8,285) |
| Recall of the deposited peaks (same eval, unchanged) | 0.9229 (9,305 / 10,082) | 0.9209 |

Recall of the exhaustive set by z above the threshold: 0-0.5 0.874 (725), 0.5-1 0.926 (1,021), 1-2 0.961 (2,478), 2-3
0.986 (2,388), 3-5 0.994 (2,489), >= 5 1.000 (503).

Recall of the exhaustive set: 0.9676 (all 30), 0.9673 on the 27 images not used for tuning.
