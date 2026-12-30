# TemplateMatch vs Leopard-EM on two EMPIAR-10644 micrographs, measured at 0.4.4

Part 3 of records/benchmarks/tm2d-spa-showcase.md (the Leopard-EM pair, manuscript row M31) measured again with the
release product code by Part 3's protocol: the fast TemplateMatch at gate58, commit b3a7e33d5 (cluster job 97330; TemplateMatch
near_misses off and EXPECT_SCALED_SHARE 0.75 by default), every other step at 44a067e5b (cluster job 97150) and reused -
Import, MotionCtf, ModelMap, the exhaustive TemplateMatch and Leopard-EM; gate58 changes none of them (the exhaustive
mode has no stage cuts or near-miss step). Record: records/data/tm2d-spa-showcase-044.json (no paths; the 44a067e5b
fast run kept under fast_at_44a067e5b). Harness: <development scripts>/m31_leopard/ (chain.py, job.sh, submit.sh;
Leopard-EM env pinned by leopard_env_freeze.txt); the gate58 fast step: a copy of the 44a067e5b project, one new fast
TemplateMatch job, then compare and record as job.sh does.

**Setup.** Case bgal_petg: the first two movies of EMPIAR-10644 in the entry's listing order (the same two files as
Part 3). Import -> MotionCtf (apix 0.68, dose_total 65.53) -> ModelMap of 6TTE without PETG / Mg / waters (3.0 A,
1.0 A/px, D2) -> TemplateMatch fast (default) and exhaustive (D2); every other setting at the job's default. Leopard-EM
1.3.1 (PyPI; torch 2.11.0+cu128, torch-fourier-slice 0.6.0, ttsim3d 0.4.2, torch-so3 0.6.0, numpy 2.5.5) in its own
virtual environment, inputs from `scripts/tm2d_showcase.py leopard-prep` (micrographs Fourier-cropped to 1592 x 1592 at
1.7495 A, the TemplateMatch job's template.mrc, 2.5 deg / 1.5 deg over the D2 asymmetric unit, 13 defocus planes
-1200..+1200 A, the micrograph's CTF fit). Batch size: the fastest of 8 / 20 / 32 / 64 / 128 in a 5 deg probe. One
threshold for both programs, Celeris's per-micrograph z 7.384 (Leopard-EM's own rule: 7.365). Leopard-EM's detections:
its scaled MIP at that threshold with its own peak rule (10 px exclusion disc; Celeris's spacing gave the same set).
Matching one to one within 20 A.

**Hardware.** cluster node, one NVIDIA RTX A5000 (24 GB) held exclusively by the job (LSF j_exclusive); other
users' jobs ran on the node's other GPUs and CPUs. Celeris ran with PyTorch 2.12.0+cu130. Part 3's times were measured
on another card (one RTX PRO 6000 Blackwell Max-Q, 96 GB), so the times below are not comparable with Part 3's.

| | Celeris fast (default, b3a7e33d5) | Celeris exhaustive | Leopard-EM 1.3.1 (exhaustive) |
|---|---|---|---|
| orientations | 395,760 | 395,760 | 405,600 |
| trials per micrograph | 5,144,880 (sampled: cascade) | 5,144,880 | 5,272,800 |
| search time, micrograph 1 / 2 | 6.4 s / 1.7 s | 954.9 s / 950.8 s | 3,422 s / 3,515 s (batch 20) |
| job wall time, both micrographs | 32.6 s | 1,928 s | 6,940 s (two runs) |
| detections >= 7.384, all (inside Leopard-EM's area) | 123 + 117 (106 + 92) | 127 + 121 (107 + 95) | 106 + 95 |
| recall of Leopard-EM's detections | 198 / 201 = 0.985 | 199 / 201 = 0.990 | - |
| z of the Leopard-EM detections missed | 7.41, 7.53, 7.85 | 7.41, 7.85 | - |
| z vs Leopard-EM on matched pairs: r | 0.912 / 0.915 | 0.912 / 0.925 | - |
| z difference (Celeris - Leopard-EM), median | -0.13 / -0.40 | -0.13 / -0.34 | - |

- Celeris fast vs its own exhaustive search: 240 of 248 exhaustive picks found (0.968), no fast pick outside the
  exhaustive set.
- Picks of Celeris inside Leopard-EM's search area that Leopard-EM did not detect: fast none, exhaustive 1 / 2 (z 7.43;
  7.46, 7.63); all others lie within half a template box of the micrograph's edge, where Leopard-EM does not correlate.
- The fast job's first micrograph includes the job's warm-up (6.4 s against 1.7 s for the second); its log reads 123 /
  117 picks from 153 / 142 candidates (2,801 candidates over both at 44a067e5b).
- Leopard-EM's detections are the same counts as in Part 3 (106 + 95).
- Leopard-EM batch-size probe on the A5000 (5 deg steps, 402,480 cross-correlations): 963 / 1,077 / 1,046 / 1,004 per
  s at batch 8 / 20 / 32 / 64; batch 128 ran out of memory on 24 GB. Batch 20 was used.
- Speed on the A5000, same search: Celeris exhaustive 3.6x faster than Leopard-EM per micrograph (953 vs 3,469 s
  mean).
- Fast mode at 44a067e5b, with the TemplateMatch `near_misses` step then on by default (log line "stage cuts: scaled"
  on both micrographs), same card: search 66.5 s / 74.2 s, job wall 164 s, 125 + 120 detections (106 + 95 inside),
  199 / 201 = 0.990 of Leopard-EM's detections (missed z 7.41, 7.85), 245 / 248 = 0.988 of its own exhaustive picks.
  At gate58: 11x faster per micrograph on the search (mean 4.0 vs 70.4 s), one more Leopard-EM detection missed
  (z 7.53) and 5 fewer of its own exhaustive picks.

## Changes from Part 3 (old value at 5918496d on the RTX PRO 6000 -> 0.4.4 on the RTX A5000; fast rows at b3a7e33d5)

| Item | Part 3 | 0.4.4 |
|---|---|---|
| fast detections, all (inside) | 124 + 117 (106 + 92) | 123 + 117 (106 + 92) |
| exhaustive detections, all (inside) | 128 + 122 (108 + 96) | 127 + 121 (107 + 95) |
| Leopard-EM detections | 106 + 95 | 106 + 95 |
| fast recall of Leopard-EM | 198 / 201 = 0.985 | 198 / 201 = 0.985 |
| exhaustive recall of Leopard-EM | 200 / 201 = 0.995 | 199 / 201 = 0.990 |
| missed z, fast / exhaustive | 7.41, 7.53, 7.85 / 7.41 | 7.41, 7.53, 7.85 / 7.41, 7.85 |
| r, fast / exhaustive | 0.91 / 0.93; 0.91 / 0.94 | 0.91 / 0.92; 0.91 / 0.93 |
| fast inside-area picks not detected by Leopard-EM | none | none |
| fast vs own exhaustive | 241 / 250 = 0.964 | 240 / 248 = 0.968 |
| fastest Leopard-EM batch | 64 | 20 (128 out of memory on 24 GB) |
| search time fast | 8.5 s / 0.9 s | 6.4 s / 1.7 s (other card) |
| search time exhaustive | 506 s | 955 s / 951 s (other card) |
| job wall fast / exhaustive | 34.5 s / 1,024 s | 32.6 s / 1,928 s (other card) |
| Leopard-EM search time | 1,265 s / 1,432 s; 2,699 s | 3,422 s / 3,515 s; 6,940 s (other card) |
