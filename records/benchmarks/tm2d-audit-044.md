# R17: TemplateMatch cascade on 30 lamella images (EMPIAR-11544) at 44a067e5b

- Code: commit 44a067e5b9fc34cffa9d682b5e6a558d02f01b82 (the 0.4.4 release product code), clean checkout made by the
  campaign's office/code.sh; celeris conda environment of the workstation.
- Hardware: the RTX 5090 workstation (1x RTX 5090 32 GB, driver 620.73.04; AMD Threadripper PRO 9955WX, 32 CPU threads,
  122.9 GB RAM, local NVMe). Run by <paper campaign>/office/run.sh timing (group OFFICE16), detached under
  systemd-run with a memory cap; GPU ledger on.
- Date: 2026-12-27 (local time; the timing group ran the movies-to-map chain and the RELION arm first, then this R17 arm
  from 11:55; the real images, then the three phase-randomised null arms).
- Idle conditions: office/gate.sh quiet before each arm (1-min load, CPU busy threads, no other compute process on the
  GPU); every arm started on a passing gate (lines in the data file's gate_checks).
- Data: the same 30 micrographs, CTF table, 6Q8Y 60S template (j003_map.mrc, 1.06 A/px) and deposited peaks
  (mip_peaks.npz, 10,082 peaks >= 7.85 on 30 images) as record tm2d-audit-rc, staged to the workstation's benchmark folder
  <data>/; meta.json with the same image order (so the same noise seeds per image).
- Search: `scripts/tm2d_audit.py run meta.json run_real` and `--null phase --seed 0|1|2`: TemplateMatchSettings defaults of
  the commit (mode fast = the cascade with the low-rank sieve), diameter 341.7 A; 20,592,000 trials per image; automatic
  threshold 7.724 on every image. Scoring: `tm2d_audit.py eval --mip mip_peaks.npz --radius 20` (one to one, 20 A) and
  `tm2d_audit.py nulls`.
- Recall of the exhaustive set: scored afterwards (2026-12-27) on the CPU, `tm2d_audit.py eval meta.json run_real --mip
  mip_peaks.npz --radius 20 --truth <truth>` of this commit against the unchanged run_real/, with the 30 truth_<stem>.npz of
  the cluster's tm2d audit folder (written 2026-11-01, the files of record tm2d-audit-rc's eval_real_truth; md5 checked
  after the copy); data file key eval_real_truth (its picks and deposited-peak recall equal eval_real). Script:
  <paper campaign>/office/add_r17_truth.py.
- Tuning images: 105, 111, 138; the other 27 are "not tuned".
- Data file: records/data/tm2d-audit-044.json (same schema as tm2d-audit-rc.json: meta, eval_real, nulls, run_real,
  run_null, gate_checks; no paths).

## Headline

| | This run (44a067e5b) |
| :-- | --: |
| Picks, 30 images | 10,781 |
| Recall of the 10,082 deposited peaks | 0.9236 (9,312) |
| Recall on the 27 images not tuned | 0.9220 (8,033 / 8,713) |
| Picks on the 27 images not tuned | 9,262 |
| Recall of the exhaustive set (9,604; 8,285 on the 27 images not tuned) | 0.9587 (9,207); 0.9582 (7,939 / 8,285) on the 27 |
| Time per image, median (all 30) | 16.4 s (mean 18.0 s; mean 17.8 s without the first image, 23.7 s with start-up) |
| Stages, median (s) | sieve 6.0, screen 3.7, middle 3.7, refine 1.2, statistics 1.7 |
| Sieve basis size M | 1,366-1,776, median 1,547 (s_M on image 105: 0.98005) |
| Phase-randomised images, picks at the threshold | seed 0: 13 (0.43 per image), seed 1: 15 (0.50), seed 2: 14 (0.47); mean 14.0 (0.47 per image) |
| Null: highest z per image, median (max) | 7.68 (8.21) over the 90 images |
| Null candidates >= 7.0 (seeds 0 / 1 / 2) | 1,259 / 1,291 / 1,334 |

Recall by deposited cisTEM z: 7.85-8.35 0.609 (888 peaks), 8.35-8.85 0.836 (972), 8.85-9.85 0.930 (2,192), 9.85-11 0.971
(2,520), 11-13 0.987 (2,767), >= 13 0.997 (743).

Recall of the exhaustive set by z above the threshold (the set's own z): 0-0.5 0.785 (725), 0.5-1 0.914 (1,021), 1-2
0.958 (2,478), 2-3 0.985 (2,388), 3-5 0.995 (2,489), >= 5 1.000 (503). Against record tm2d-audit-rc (0.9676, 9,293; 27
images 0.9673) the difference lies near the threshold (0-0.5 above it: 0.785 against 0.874), while the recall of the
deposited peaks is the same (0.9236 against 0.9229).

Picks no deposited peak holds: 1,469 (z median 8.72; 738 within 1 of the threshold; 1,237 within 150 A of another pick,
1,256 within 150 A of a deposited peak).

## Per image (time = run wall time; M = sieve basis size)

| Image | Stem | Tuned | s | sieve / screen / mid / refine / stats s | M | Picks | Deposited | Found | Recall | Null picks seed 0 / 1 / 2 |
|:--|:--|:--|--:|:--|--:|--:|--:|--:|--:|:--|
| 105 | 105_Sep12_18.54.50_185_1 | yes | 23.69 | 9.39 / 3.74 / 6.31 / 2.26 / 1.85 | 1366 | 201 | 193 | 177 | 0.917 | 1 / 1 / 0 |
| 111 | 111_Sep12_19.09.17_193_1 | yes | 16.21 | 5.47 / 3.61 / 3.84 / 1.34 / 1.85 | 1434 | 591 | 526 | 497 | 0.945 | 0 / 1 / 1 |
| 113 | 113_Sep12_19.20.31_197_1 |  | 15.49 | 5.2 / 3.62 / 3.7 / 1.2 / 1.66 | 1400 | 245 | 236 | 200 | 0.847 | 1 / 1 / 1 |
| 131 | 131_Sep13_10.52.39_221_1 |  | 16.29 | 6.04 / 3.64 / 3.72 / 1.16 / 1.62 | 1567 | 104 | 111 | 96 | 0.865 | 0 / 1 / 0 |
| 135 | 135_Sep13_10.23.29_229_1 |  | 15.31 | 5.52 / 3.68 / 3.62 / 0.97 / 1.35 | 1455 | 60 | 60 | 50 | 0.833 | 1 / 2 / 1 |
| 136 | 136_Sep13_10.27.07_231_1 |  | 16.68 | 6.38 / 3.65 / 3.67 / 1.22 / 1.65 | 1615 | 269 | 266 | 235 | 0.883 | 0 / 1 / 1 |
| 138 | 138_Sep13_11.05.15_233_1 | yes | 16.77 | 6.01 / 3.68 / 3.76 / 1.34 / 1.86 | 1554 | 727 | 650 | 605 | 0.931 | 1 / 0 / 0 |
| 139 | 139_Sep13_11.07.13_235_1 |  | 17.19 | 6.45 / 3.69 / 3.69 / 1.37 / 1.88 | 1654 | 702 | 608 | 580 | 0.954 | 1 / 0 / 1 |
| 140 | 140_Sep13_11.09.36_237_1 |  | 35.4 | 6.87 / 3.91 / 5.3 / 0.81 / 1.15 | 1767 | 503 | 501 | 449 | 0.896 | 0 / 1 / 1 |
| 141 | 141_Sep13_10.57.04_239_1 |  | 17.29 | 6.52 / 3.66 / 3.75 / 1.37 / 1.88 | 1653 | 708 | 640 | 577 | 0.902 | 0 / 0 / 1 |
| 142 | 142_Sep13_11.01.22_241_1 |  | 16.75 | 6.03 / 3.64 / 3.74 / 1.3 / 1.92 | 1539 | 485 | 435 | 424 | 0.975 | 0 / 0 / 0 |
| 143 | 143_Sep13_11.17.52_243_1 |  | 16.72 | 6.88 / 3.67 / 3.54 / 1.05 / 1.48 | 1737 | 319 | 306 | 282 | 0.922 | 0 / 0 / 0 |
| 144 | 144_Sep13_11.20.47_245_1 |  | 41.14 | 6.88 / 4.63 / 10.4 / 0.73 / 1.12 | 1776 | 333 | 323 | 303 | 0.938 | 0 / 0 / 0 |
| 146 | 146_Sep13_10.20.11_249_1 |  | 15.61 | 5.64 / 3.63 / 3.71 / 1.05 / 1.47 | 1454 | 86 | 72 | 66 | 0.917 | 1 / 0 / 1 |
| 147 | 147_Sep13_11.25.08_251_1 |  | 17.08 | 6.6 / 3.67 / 3.69 / 1.28 / 1.69 | 1613 | 423 | 371 | 346 | 0.933 | 2 / 2 / 0 |
| 147 | 147_Sep13_11.27.34_253_1 |  | 15.75 | 5.51 / 3.64 / 3.74 / 1.13 / 1.61 | 1419 | 256 | 230 | 210 | 0.913 | 0 / 0 / 0 |
| 150 | 150_Sep13_11.35.16_257_1 |  | 16.06 | 6.77 / 3.64 / 3.38 / 0.89 / 1.28 | 1726 | 113 | 129 | 103 | 0.798 | 2 / 0 / 0 |
| 151 | 151_Sep13_11.42.25_259_1 |  | 16.4 | 6.81 / 3.69 / 3.58 / 0.91 / 1.29 | 1760 | 467 | 442 | 425 | 0.962 | 1 / 0 / 0 |
| 153 | 153_Sep13_11.46.34_261_1 |  | 15.95 | 5.57 / 3.63 / 3.7 / 1.24 / 1.7 | 1453 | 357 | 361 | 301 | 0.834 | 0 / 1 / 0 |
| 154 | 154_Sep13_11.39.01_265_1 |  | 16.62 | 6.07 / 3.67 / 3.73 / 1.32 / 1.72 | 1565 | 442 | 418 | 393 | 0.94 | 0 / 0 / 0 |
| 158 | 158_Sep13_13.03.40_267_1 |  | 16.93 | 6.71 / 3.66 / 3.63 / 1.18 / 1.64 | 1721 | 379 | 355 | 334 | 0.941 | 0 / 0 / 1 |
| 163 | 163_Sep13_13.21.12_279_1 |  | 16.05 | 5.54 / 3.65 / 3.79 / 1.26 / 1.69 | 1460 | 387 | 364 | 358 | 0.984 | 0 / 2 / 0 |
| 47_ | 47_Sep12_13.10.33_156_1 |  | 15.68 | 5.58 / 3.53 / 3.53 / 1.0 / 1.93 | 1442 | 132 | 119 | 112 | 0.941 | 0 / 0 / 0 |
| 79_ | 79_Sep12_16.03.49_167_1 |  | 16.72 | 6.78 / 3.69 / 3.6 / 1.06 / 1.48 | 1733 | 263 | 249 | 234 | 0.94 | 0 / 0 / 1 |
| 93_ | 93_Sep12_18.05.02_201_1 |  | 16.44 | 5.98 / 3.62 / 3.76 / 1.28 / 1.69 | 1517 | 353 | 328 | 316 | 0.963 | 0 / 1 / 0 |
| 94_ | 94_Sep12_18.09.52_203_1 |  | 15.55 | 5.27 / 3.61 / 3.69 / 1.21 / 1.66 | 1380 | 351 | 346 | 319 | 0.922 | 0 / 0 / 0 |
| 95_ | 95_Sep12_18.14.14_205_1 |  | 15.48 | 5.31 / 3.58 / 3.71 / 1.15 / 1.62 | 1384 | 256 | 284 | 235 | 0.827 | 1 / 0 / 0 |
| 95_ | 95_Sep12_18.17.26_207_1 |  | 16.2 | 5.51 / 3.66 / 3.78 / 1.3 / 1.84 | 1419 | 491 | 437 | 413 | 0.945 | 1 / 0 / 2 |
| 97_ | 97_Sep12_18.28.38_211_1 |  | 16.97 | 6.72 / 3.65 / 3.65 / 1.19 / 1.65 | 1693 | 453 | 423 | 401 | 0.948 | 0 / 0 / 0 |
| 98_ | 98_Sep12_18.32.40_213_1 |  | 15.88 | 5.6 / 3.64 / 3.65 / 1.2 / 1.68 | 1456 | 325 | 299 | 271 | 0.906 | 0 / 1 / 2 |
