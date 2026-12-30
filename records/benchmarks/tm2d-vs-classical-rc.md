# Template route vs classical route on EMPIAR-10644 (case K1, 281 movies): the protocol run a second time

The protocol of records/benchmarks/tm2d-vs-classical.md (case K1, unchanged), run again with the code of
commit d69c56e0b. Same movies (the 281-movie subset of EMPIAR-10644 by the record's rule), same
models, template, omit region and configuration (scripts/e2e_configs/tm2dvc_k1.json, identical to the first run's), same
machine and GPU as the first run. One timed run per arm counts: the second of two (the first was not clean by the
protocol's rule, Deviation 1). Data file: tm2d-vs-classical-rc.json (scripts/tm2d_vs_classical.py record; paths removed).

## Set-up

- Hardware: the RTX 5090 workstation of the first run (RTX 5090 32 GB, driver 615.71.09; Threadripper PRO 9955WX, 32
  threads), project and movies on its local NVMe disk, host memory capped at 40 GB; PyTorch 2.14.1+cu130 (as before).
- Movies: copied from the lab's copy of the deposition and from EMPIAR by Aspera; every file's size equals the deposited
  file's (281 movies, 376.9 GB). Three of the lab copies hold one damaged frame each and could not be decoded
  (Deviation 4).
- Template: ModelMap of model T at 3.0 A, 1.0 A/px, D2, made again with the candidate's code: identical voxel for voxel
  to the first run's template (1.8 s in a fresh process on the CPU; Deviation 3).
- Timed run 2026-12-13 11:55:22 - 12:29:06, after the clean-host gate (one minute with other processes <= 2 cores and no
  other process holding >= 1 GB of the GPU); then omit scores, picks on noise and the record. Every timed stage was clean
  by the protocol's rule (other processes 0.47-0.95 cores on average, at most 1.88; no other process with >= 1 GB on the
  GPU; the desktop's clients 12-871 MiB, the browser among them 607-708 MiB). Import (0.5 s) ran before the first sample,
  inside the clean minute the gate measured.

## Results

Movies to micrographs (shared): 281 movies, 3 unreadable (skipped by MotionCtf), 278 micrographs, Curate kept 264.

| Stage | Arm C (classical) | s | Arm T (template) | s |
|---|---|---|---|---|
| shared | Import, MotionCtf, Curate | 618.1 | the same jobs | 618.1 |
| particles | Pick (39,836 picks) | 29.9 | TemplateMatch (34,207 picks, 129.6 per micrograph, z >= 7.384) | 351.4 |
| | Extract 64 px | 10.7 | | |
| | Class2D K 50 | 42.5 | | |
| | Select auto (24,930 kept) | 1.4 | | |
| | InitialModel D2 | 30.4 | template map (ModelMap, made before the run) | 1.8 |
| full-size cut | Extract re-centred, 450 px at 0.870 A | 26.4 | Extract, 450 px at 0.870 A | 42.7 |
| refinement | Refine3D (2.58 A) | 121.0 | Refine3D from the TemplateMatch poses (2.51 A) | 156.0 |
| | CtfRefine | 73.5 | CtfRefine | 106.7 |
| | Refine3D (final) | 116.8 | Refine3D (final) | 158.0 |
| **after the shared stage** | | **452.6** | | **816.6** |
| **movies to final map** | | **1,070.7** | | **1,434.7** |
| GPU-hours | | 0.297 | | 0.398 |

Queue waits between jobs: 0.1-2.1 s each. Control, not counted: Reconstruct at the TemplateMatch poses, 38.6 s.
TemplateMatch's 351.4 s: search 336 s (12:13:38-12:19:14), then its own baited reconstruction of the picks (11 s;
omitted region 1.03 of the outside's density scale, the template 0.02) and the writes. The first, not clean run took
350.2 s for the same job (search 333 s), so the longer search than in the first record (126.7 s) is the candidate's
code, not host load.

| Final map | Arm C (job 13) | Arm T (job 19) |
|---|---|---|
| particles in the final refinement | 22,167 | 34,196 |
| FSC 0.143 (corrected, masked) | 2.33 A | 2.24 A |
| B-factor (the refinement's sharpening) | -71.2 A2 | -72.1 A2 |
| map-model FSC 0.5 vs model E (docked, model mask) | 2.311 A | 2.223 A |
| map-model band means 3.5-3 / 3-2.5 A | 0.930 / 0.802 | 0.940 / 0.838 |
| Q-score, all protein residues | 0.663 | 0.667 |
| omit ratio (48 omitted residues / all protein) | 0.997 | 1.001 |
| ligand ratio (4 copies / all protein) | 1.017 | 1.014 |
| hand against model E | mirrored | as the model (Deviation 2) |

Template-bias controls:
- Omit region: Q ratio 1.001 in arm T (mean Q of the omitted residues 0.666-0.668 per chain, all protein 0.667), 0.997
  in arm C. Control at the matching poses before any refinement (job 16: 2.53 A, map-model 2.48 A): ratio 0.997;
  e2e_bench.py's omit check: 0.98 of the rest's density inside the sphere (correlation with arm C's map inside 0.999),
  the template -0.006.
- The ligand, absent from the template: Q ratio 1.014 in arm T, 1.017 in arm C.
- Picks on noise: 1 pick on 30 phase-randomised copies of curated micrographs at their own thresholds (median 7.384;
  highest null z 7.56), 0.033 per micrograph, against 3,567 on the same 30 micrographs as they are (118.9 per micrograph).

Reading rule (as written in advance):
1. Time ratio C / T, movies to final map: 1,070.7 / 1,434.7 s = 0.746 (after the shared stage 452.6 / 816.6 = 0.554).
   Not > 1: **not met**.
2. Map-model FSC 0.5: arm T 2.223 A against arm C 2.311 A (0.09 A better): met.
3. Omit ratio: arm T 1.001 >= 0.9 x 0.997: met.
4. Ligand ratio: arm T 1.014 >= 0.9 x 1.017: met.
5. Picks on noise: 0.033 per micrograph (<= 2): met.

As in the first record, the template route reached an equal or slightly better map (2.22 vs 2.31 A map-model FSC 0.5)
with no measurable template bias, and was not faster: TemplateMatch took 351 s against 115 s for Pick, Extract,
Class2D, Select and InitialModel together, and arm T refined 34,196 particles against 22,167 (Select auto kept 63 % of
the blob picks), so its full-size extraction and three refinement jobs took 463 s against 338 s. One run per arm.

## Deviations

1. Clean-host rule: a first timed run (09:33:42 - 10:09:20, same configuration) was not clean by the rule's GPU part: the
   desktop's browser held 1.1-2.2 GB of the GPU from 09:34:52 to 09:59:11 (the first record's Deviation 2 counts another
   process from 1 GB), over MotionCtf to TemplateMatch; CPU renders of another task also ran from about 09:42 to 09:50
   (seen once in the samples, inside InitialModel; the stage's mean 1.50 cores). Its times are not reported; its map,
   omit, ligand and noise results agree with the run reported here (map-model FSC 0.5 2.232 / 2.312 A, omit ratios
   1.000 / 0.997, ligand 1.015 / 1.016, 1 pick on noise; files kept apart). The run reported here waited 37 min at the
   gate while the browser held 1.3-1.8 GB, and started when it held less than 1 GB; it stayed under 1 GB (607-708 MiB)
   throughout. For a further run the owner allowed that one idle browser process up to 2 GB with the card otherwise
   idle (harness copy only, environment R13_ALLOW_GPU); it was not needed here.
2. Hand: the harness keeps the template's hand since the first record (fix/tm-hand, its Deviation 4), so arm T's maps
   are now in model E's hand and arm C's (TIFF movies in file row order) are mirrored. Every score docks model E in
   both hands, as before.
3. Template preparation time: the first record counted 5.2 s for the template map; here 1.8 s is the wall time of a
   fresh process making the same map on the CPU (molmap.model_to_map, identical voxels).
4. Movies: the first record's copies were deleted after MotionCtf, so the subset was copied again. Three copies from the
   lab's download hold one damaged frame each (frames 51, 54, 71: LIBDEFLATE_BAD_DATA) and were skipped (the first
   record skipped 7 copies for the same reason); MotionCtf made 278 micrographs instead of 274, and Curate kept 264
   instead of 261. The deposited files themselves were not shown to be damaged.
5. TemplateMatch at the candidate runs a baited reconstruction of its picks inside the job (11 s), counted in its time.
6. Code: the candidate's package and harness (scripts/e2e_bench.py and scripts/tm2d_vs_classical.py changed since
   2263bda3: template hand, review-gate holds recorded, deletion of marked scratch copies only, docstrings; for this
   record the gate's optional allowance of Deviation 1, unused).
