# RELION 5 and Celeris on the same machine, small particle sets: protocol and results

Post-fix rerun (2026-11-27): the Celeris refinements were run again at bf535b1b, after the 2026-11-25 refinement mask
fix (1767a42a). The tables below are the 2026-11-21..25 runs as recorded; the current values are in "Post-fix rerun
(bf535b1b, 2026-11-27)" at the end (postfix-rerun-2026-11-27.md). The Celeris times are being re-measured on current
code.

Question: on one machine and one GPU, with the same particles, start map, symmetry and particle diameter, how do
RELION 5's 3D auto-refinement (and, where short, 2D classification and 3D initial model) and Celeris's Refine3D /
Class2D / InitialModel compare in time and in map quality scored by one rule? The comparison is limited to small
particle sets and to these steps; it is not the tutorial route from movies to map. RELION's commands are recorded.

## Protocol

Machine. A workstation with one NVIDIA RTX PRO 4000 Blackwell (24,467 MiB) used for every job: nvidia-smi index 2,
given to every job as CUDA_VISIBLE_DEVICES=<UUID> with CUDA_DEVICE_ORDER=PCI_BUS_ID; no other GPU is used. 32 hardware
threads, 122.9 GiB memory, shared with other users' jobs: the 1-minute load average is sampled every 10 s during each
job and recorded. Particle stacks are on the local NVMe (<work>); no scratch copy for either program. Page cache: not
dropped; order of runs per set is Celeris first, then RELION, then Celeris again, so RELION and the second Celeris run
read stacks that the first run read. Both programs hold GPU 2 in Celeris's GPU ledger (`gpulock`) for the duration
of each job (RELION through a wrapper process), so no other ledger job lands on it.

Programs.
- RELION 5.0.1 (`relion_refine --version`: "5.0.1-commit-d476e6, BASE=double, CUDA-ACC=single"), Open MPI 5.0.8
  (`mpirun --version`), built from the release source; not rebuilt for this study.
- Celeris at the commit named in each row of the record, in the Celeris environment (Python 3.12.16, torch
  2.11.0+cu128, CUDA 12.8), GPU ledger on, run inline through the Python API.

Data (public, from the paper's same-particle comparison with cryoSPARC, docs/benchmark-vs-cryosparc.md; the same
.star, stacks and start maps):
| Set | Particles | Box, pixel | Symmetry | Model | Map-model band |
| :-- | --: | :-- | :-- | :-- | :-- |
| beta-gal (EMPIAR-10204) | 4,452 | 256 px, 1.2445 A | D2 | 6CVM | 4.0-3.0 A |
| T20S (EMPIAR-10025) | 10,113 | 288 px, 1.315 A | D7 | 3J9I | 3.6-2.9 A |
| HCN1 (EMPIAR-10081), random subset | 8,000 of 39,352 (numpy seed 0) | 256 px, 1.30 A | C4 | 5U6O | 4.5-3.6 A |

Same inputs for both programs:
- Particles: Celeris imports the .star (ImportParticles) and refines first. RELION gets exactly the particles that
  Celeris's refinement used (Celeris drops duplicate picks before its split), exported by Celeris to a RELION .star with
  Celeris's half-set assignment as rlnRandomSubset and without angles or origins, so both programs refine the same rows
  with the same half split. The images are the same files (white protein; RELION's convention).
- Start map: the paper's start map of the set (a Celeris ab initio map of the same particles), resampled once to the
  particle grid by exact Fourier cropping / padding (voltools.resample); the same file goes to both. RELION low-passes
  it to 30 A (`--ini_high 30`, and `--firstiter_cc`, the GUI default for a map not on absolute greyscale); Celeris
  low-passes a start map without poses to 30 A by its own rule.
- Particle diameter: Celeris's default particle size for these stacks (0.6 x box: 191 A beta-gal, 227 A T20S, 200 A
  HCN1), given to RELION as `--particle_diameter` and to Celeris at import.
- Symmetry as in the table.

RELION jobs are made by `relion_pipeliner --addJob relion.refine3d|relion.class2d|relion.initialmodel` with
`--addJobOptions`, and run by `relion_pipeliner --RunJobs`, so job.star and note.txt are RELION's own and the command
is the one RELION's GUI writes for those options. Options: the GUI defaults except
- all jobs: Use GPU acceleration = Yes, GPU ids = 0, pre-read all particles into RAM = Yes, pooled particles = 30
  (the last two as in the RELION 5 tutorial project's jobs);
- Refine3D: MPI processes = 3 (one leader, two followers sharing the GPU, RELION's documented minimum for
  auto-refine), threads = 6; input, reference, ini_high 30, symmetry, diameter as above; no solvent mask (GUI default),
  Blush off (GUI default);
- Class2D (beta-gal only, K = 20, as the paper's 2D comparison): GUI default algorithm (VDAM, 200 iterations), MPI 1
  (VDAM runs without MPI), threads 6;
- InitialModel (beta-gal only): GUI defaults (VDAM, K = 1, run in C1 and align symmetry D2), MPI 1, threads 6.
Every RELION job's note.txt and job.star are copied to records/jobs/relion-compare/, and the record
holds the MPI ranks, threads, GPU, pool, pad and scratch setting of each job.

Celeris jobs, at defaults unless stated: Refine3D from the start map (poses "none": global search), symmetry as above,
mask auto, pad auto; a second Refine3D run identical to the first (run-to-run spread and a warm-cache time); Class2D
(beta-gal, K = 20); InitialModel from the particles (beta-gal; not from 2D classes, so the input matches RELION's
InitialModel), symmetry D2. Each job's job.json is copied to the same folder.

Scoring, one rule for both programs:
- Refinements: `scripts/csbench_score.py --no-refine --dock-once` with the two maps (reference frame = RELION's): maps
  put in one frame (local alignment, hand checked; a shift or flip applied exactly), ONE common mask (masks.auto_mask of
  the summed, normalised half maps of both programs), written to disk. Headline resolution: `relion_postprocess`
  (RELION 5.0.1) on each program's unfiltered half maps with that same mask (`--auto_bfac --autob_lowres 10`, as
  RELION's GUI), rlnFinalResolution (corrected masked FSC 0.143, RELION's shell rule); the interpolated crossing from
  RELION's corrected curve is given too. Map-model: the deposited model docked once into the mean of the two maps,
  mean FSC in the band above, in the model mask and in the common mask (csbench_score's dock_once values).
- InitialModel: `scripts/csbench_abinitio.py` against the set's RELION refined map (FSC 0.5 after global alignment,
  both hands) and the docked model's map-model FSC 0.5.
- Class2D: `scripts/evaluate_frc.py` on each program's written 2D alignments (odd / even class averages rebuilt from
  the stored poses, FRC 0.143 per class, particle-weighted mean), as the paper's 2D comparison.
- Time: for each job the wall clock from the start of the program's process to its end (RELION: the mpirun /
  relion_refine process started by the pipeliner, from note.txt's start to RELION_JOB_EXIT_SUCCESS; also the
  pipeliner's own total), and for Celeris the job's `seconds` (process start to finished, outputs written) and the
  driver's wall clock. One run of each RELION job (single runs: no spread); two Celeris refinements.

No decision rule: this is a descriptive comparison. A resolution difference of one Fourier shell or less is reported
as such, and results against Celeris are reported as they are.

Script: scripts/relion_compare.py (prepare, run, score, record); record records/data/relion-compare-2026-11.json.

## Results

Runs on 2026-11-21 (all arms without Blush) and 2026-11-22 (Blush arms), GPU 2 (RTX PRO 4000 Blackwell), RELION
5.0.1-commit-d476e6. Each row of the record names the script and Celeris commit it ran at (`commit`). The first
beta-gal Celeris run ran one commit earlier than the other jobs of the first day; that commit differs only in the
script's setup of a new RELION project, and the Celeris code is the same. Record
records/data/relion-compare-2026-11.json (written by `scripts/relion_compare.py record`); RELION note.txt / job.star
and Celeris job.json of every job in records/jobs/relion-compare/. Every job ran once (RELION) or twice (Celeris
refinements); on HCN1 RELION's default refinement also ran a second time, with two solvent-mask arms ("HCN1: RELION
with a solvent mask" below), and every set has a Blush arm ("RELION with Blush" below). All maps of a set are scored
in ONE common mask with one docking of the model: the mask, matched B and docked model are made from the maps without
Blush (csbench_score `mask_from`), so the Blush arms are scored in the same masks as the others.

### 3D refinement (same particles, same half split, same start map, same diameter)

Resolution: `relion_postprocess` on each program's unfiltered half maps in ONE common mask per set (rlnFinalResolution,
RELION's shell rule; interpolated crossing of the corrected curve in brackets). Map-model: mean FSC between the
half-map average and the deposited model docked once into the mean of all maps of the set, over the band, in the model
mask / in the common mask. Time: wall clock of the program's process (Job) and of the driver call (Wall; for RELION
the pipeliner, for Celeris the queued job including its wait for the GPU).

| Set | Program | Particles | Resolution (A) | Map-model, model mask / common mask | Job s | Wall s | Time ratio |
| :-- | :-- | --: | :-- | :-- | --: | --: | --: |
| beta-gal, D2, 4.0-3.0 A | Celeris run 1 | 4,452 | 3.15 (3.12) | 0.652 / 0.618 | 45.5 | 46.4 | |
| | Celeris run 2 | 4,452 | 3.15 (3.12) | 0.652 / 0.618 | 45.2 | 46.6 | |
| | RELION 5 | 4,452 | 3.19 (3.17) | 0.615 / 0.576 | 367.8 | 370.1 | 8.1x |
| | RELION 5, Blush (e) | 4,452 | 3.19 (3.17) | 0.626 / 0.588 | 1179.6 | 1180.1 | 26.0x |
| T20S, D7, 3.6-2.9 A | Celeris run 1 | 10,074 | 3.13 (3.12) | 0.375 / 0.311 | 76.0 | 76.5 | |
| | Celeris run 2 | 10,074 | 3.13 (3.12) | 0.375 / 0.311 | 77.9 | 78.6 | |
| | RELION 5 | 10,074 | 3.18 (3.16) | 0.344 / 0.277 | 1352.1 | 1360.2 | 17.6x |
| | RELION 5, Blush (e) | 10,074 | 3.16 (3.13) | 0.357 / 0.288 | 2304.5 | 2310.1 | 29.9x |
| HCN1 8,000 subset, C4, 4.5-3.6 A | Celeris, median of three (f) | 8,000 | 4.56 (4.56) | 0.353 / 0.234 | 43.3 | | |
| | RELION 5, GUI defaults, median of three (f) | 8,000 | 7.08 (6.97) | 0.127 / 0.069 | 433.3 | | 10.0x |
| | RELION 5, solvent mask, 30 A start (c) | 8,000 | 6.93 (6.84) | 0.215 / 0.133 | 833.7 | 840.2 | 19.3x; 29.4x (d) |
| | RELION 5, solvent mask, from its first map (c) | 8,000 | 6.93 (6.80) | 0.225 / 0.138 | 779.1 | 780.1 | 18.0x; 28.2x (d) |
| | RELION 5, Blush (e) | 8,000 | 5.84 (5.78) | 0.273 / 0.173 | 1375.5 | 1380.2 | 31.8x |
| | RELION 5, solvent mask, 30 A start, Blush (e) | 8,000 | 4.69 (4.68) | 0.320 / 0.210 | 1802.6 | 1810.1 | 41.6x; 51.8x (d) |

Time ratio: RELION job time / Celeris job time of the set: the mean of its two runs on beta-gal (45.35 s) and T20S
(76.95 s), the median of three idle-machine runs on HCN1 (43.3 s). (c) "HCN1: RELION with a solvent mask" below. (d)
the whole route: the default refinement that the mask is made from (433.3 s, the median of the idle-machine runs) +
MaskCreate (8.0 s) + the masked refinement. (e) "RELION with Blush" below. (f) "Idle-machine replicates" below: three
runs of each program on the same card after an idle gate, the arms interleaved; scored in the study's common mask
(rebuilt from the same maps, with Celeris replicates 1 and 2 for the two Celeris maps that were not kept; the other
maps score exactly as before in it), the values are the medians of the three runs. The HCN1 runs of the first session
that another program's GPU process overlapped are in "Earlier measurement of the overlapped jobs".

- Speed: RELION's auto-refinement took 8.1 (beta-gal), 17.6 (T20S) and 10.0 (HCN1 subset, medians of three idle
  runs) times as long as Celeris's Refine3D on the same card; with a solvent mask, RELION's HCN1 route (first
  refinement, mask, masked refinement) took 28-29 times as long; with Blush 26.0 (beta-gal), 29.9 (T20S), 31.8 (HCN1)
  and, with mask and Blush, 41.6 (HCN1; 51.8 for the whole route). RELION used 3 MPI ranks x 6 threads (18 threads); Celeris one
  process.
- Quality: Celeris's maps were finer by one shell on beta-gal (3.15 vs 3.19 A) and two shells on T20S (3.13 vs
  3.18 A), and agreed better with the models (+0.038 and +0.031 in the model mask). The beta-gal difference is one
  shell from single RELION runs, the same size as the spread of RELION's five default HCN1 runs (6.93-7.08 A): it is
  within RELION's run-to-run spread seen here, and only the map-model difference separates the two
  programs on that set.
  On the HCN1 subset RELION's default refinement reached 7.08 A (6.97 A interpolated; median of three idle runs,
  6.93-7.08 A in all five runs) against Celeris's 4.56 A, and its map does not resolve the 4.5-3.6 A band (map-model
  0.11-0.13). RELION's GUI defaults have no solvent mask (particle
  sphere of 200 A with the detergent micelle inside); Celeris's default Refine3D uses its dynamic auto mask (made from
  each half's map every iteration below 15 A) and its membrane switch (on at iteration 8: 35.7 % of the mask held
  density without signal; record `membrane_check`). With a solvent mask and solvent-corrected FSCs RELION reached
  6.93 A by the shared rule (6.84 / 6.80 A interpolated) and doubled its map-model score (0.215 / 0.225); in the
  4.5-3.6 A band Celeris's maps score 0.353. With Blush and the solvent mask RELION reached 4.69 A (4.68 interpolated)
  and 0.320 / 0.210, a fraction of a shell from Celeris's 4.56 A (4.555, the idle median) and below its 0.353 / 0.234 (see "RELION with
  Blush"). The 8,000-particle subset is a hard case for RELION's defaults; nothing here is a result on the full set.
- Celeris's runs gave the same maps (identical resolution and map-model to the third decimal: two runs on beta-gal and
  T20S, five on HCN1). RELION's five default HCN1 runs span one shell (6.93-7.08 A in this mask; map-model
  0.111-0.132), while RELION's own log gave 8.76 A unmasked for four of them and 8.99 A for one (record
  `relion_log`): its own final resolution does not tell which shell a run reaches in the common mask.
- No result here is against Celeris on quality or time. The closest is RELION with Blush and a solvent mask on the
  HCN1 subset: 0.13 A coarser by the shared rule (4.69 vs 4.56 A) and 0.033 lower in map-model, at 42 times the time.

Celeris's own resolutions. Each Celeris job's own summary (record `resolution_a`: 3.06 A beta-gal, 2.96 A T20S,
4.56 A HCN1) is measured in Celeris's own dynamic mask, which is tighter than a mask common to two programs' maps; the
numbers in the table above are all in the common mask.

### HCN1: RELION with a solvent mask

Two arms on the same 8,000 particles, half split, diameter and symmetry, in the RELION project of the first run:

- Mask: MaskCreate (relion_pipeliner, `relion.maskcreate`) on the default refinement's map (Refine3D/job001
  run_class001.mrc) with the settings of RELION 5's tutorial MaskCreate/job020 (low-pass 15 A, extend 3 px, soft edge
  8 px). The tutorial's binarisation threshold 0.01 is 0.339 of its own map's 15 A low-pass maximum (Refine3D/job019,
  0.02947); the same share of the first RELION refinement's map maximum (0.01906) gives `--ini_threshold 0.00647`,
  computed by the script (`mask_threshold`, record field `mask_threshold_rule`). The mask holds 1,333.5 nm^3 (sum of its
  soft values; 1,317.4 nm^3 above 0.5; record `mask_volume_nm3`, `mask_volume_above_half_nm3`); the common scoring mask
  holds 1,531.3 nm^3 (sum, csbench_score `mask.volume_nm3`). It contains the micelle.
- "Solvent mask, 30 A start" (Refine3D/job007): the default command plus `--solvent_mask MaskCreate/job004/mask.mrc
  --solvent_correct_fsc` (GUI: Reference mask, Use solvent-flattened FSCs = Yes), the same start map and ini_high 30
  as Celeris and the default run. This is the like-for-like arm: same start, a solvent mask during refinement, as
  Celeris's default; Celeris's mask is made inside the run, RELION's needs the first refinement.
- "Solvent mask, from its first map" (Refine3D/job005): the usual RELION route - the same mask and FSC option,
  reference = the first refinement's run_class001.mrc on its absolute grey scale (no `--firstiter_cc`), ini_high 15
  (about 1.7 x the first run's unmasked 8.76 A; the tutorial continued from a refined map at ini_high 8).

RELION's own log reports 6.40 A (job007) and 5.94 A (job005) "already with masking" (unsharpened, in its own MaskCreate
mask); by the shared rule both are 6.93 A. The iteration log ("Auto-refine: Resolution=", record
`relion_log.iteration_resolution_a`) ended at 11.09 A in both default runs and at 8.76 A in both masked arms (finest
iteration 8.12 A job007, 8.32 A job005). Both masked maps sit 1.0-1.15 A along the C4 axis from the others (a free
direction for a Cn map); the scoring shifts their halves exactly into the common frame (record: `halves_shifted_a`).

The first try of the 30 A-start arm (Refine3D/job006) is not used: the disk filled while RELION wrote its final maps,
run_half2_class001_unfil.mrc is 0 bytes and its final resolution 2.62 A is Nyquist. It is kept in the record with
`invalid` and its job files as hcn1_relion_refine3d_mask_job006_invalid_*; the intermediate RELION iteration maps of
the finished refinements (run_itNNN_*.mrc) were deleted to make room, and the arm was run again as job007. A first
MaskCreate (job003) ran but its row was not written (a script error); the one used is job004, identical settings.

GPU: the mask arms ran with no other program on GPU 2. The default refinement's time is the median of the three
idle-machine runs ("Idle-machine replicates"); the first session's two runs, which another program's GPU process
overlapped, are in "Earlier measurement of the overlapped jobs".

### RELION with Blush

Blush (Kimanius et al. 2024; RELION 5 `--blush`, GUI "Use Blush regularisation?" = Yes) regularises each iteration's
half maps with a denoising network instead of the smoothness prior. Arms: each set's default Refine3D command plus
`--blush` (same particles, half split, 30 A start, ini_high 30, diameter, symmetry; same RELION project, new job
numbers: beta-gal Refine3D/job004, T20S job002, HCN1 job008), and on HCN1 the like-for-like solvent-mask arm (job007's
command) plus `--blush` (job009). The build's Blush environment was used as it was (nothing installed for this
study): `relion_python_blush` runs relion_blush 0.0.1 with torch 2.7.1+cu128 (CUDA 12.8), weights
relion_blush/v1.0.ckpt (sha256 c6079005...af184, in the record). RELION's log shows "Maximization (with Blush
regularization)" every iteration; Blush runs as a separate Python process per half and iteration (record:
`gpu_mem_per_process_max_mib`).

GPU memory (nvidia-smi every 2 s; the arms without Blush ran before this sampler was added, so no comparison): GPU 2
peaked at 21,882-22,358 MiB of 24,467 MiB during the Blush jobs (the relion_refine_mpi follower processes up to
10,966-11,444 MiB each); each Blush process used at most 980-1,382 MiB in the samples (short processes: a peak between
samples is not seen). No other program used GPU 2 during the four jobs; the chain waited for an idle GPU
before each job.

| Set | Arm | Resolution (A) | Map-model, model mask / common mask | Job s | Blush / same arm without | RELION's own log |
| :-- | :-- | :-- | :-- | --: | --: | :-- |
| beta-gal | default + Blush | 3.19 (3.17) | 0.626 / 0.588 (default 0.615 / 0.576) | 1179.6 | 3.2x | 3.98 A unmasked (default 4.03) |
| T20S | default + Blush | 3.16 (3.13) | 0.357 / 0.288 (default 0.344 / 0.277) | 2304.5 | 1.7x | 3.68 A unmasked (default 3.68) |
| HCN1 | default + Blush | 5.84 (5.78) | 0.273 / 0.173 (default, median of three idle runs: 0.127 / 0.069) | 1375.5 | 3.2x (vs the default's idle median, 433.3 s) | 7.74 A unmasked (default 8.76 in four of five runs) |
| HCN1 | solvent mask, 30 A start + Blush | 4.69 (4.68) | 0.320 / 0.210 (without Blush 0.215 / 0.133) | 1802.6 | 2.2x | 4.62 A with its mask (without 6.40) |

Blush gained on the model on every set in the model mask: +0.012 beta-gal, +0.012 T20S, and on HCN1 +0.146 for the
default arm (against the median of its three idle runs) and +0.105 for the solvent-mask arm. On HCN1 it also gained in
resolution (7.08 -> 5.84 A default, 6.93 -> 4.69 A with the mask); on beta-gal the shared-rule resolution is the same shell. It took
1.7-3.2 times as long as the same arm without it. Celeris at defaults stays ahead on every set (beta-gal 3.15 A /
0.652, T20S 3.13 A / 0.375, HCN1 4.56 A / 0.353), and on HCN1 RELION with Blush and a solvent mask is the closest
result of the study (0.13 A, 0.033 in map-model). The Blush maps of HCN1 sit -1.5 A (default) and +0.42 A (mask)
along the C4 axis from the reference; their halves were shifted exactly into the common frame for relion_postprocess
(record: `halves_shifted_a`).

### 2D classification and 3D initial model (beta-gal, 4,452)

| Step | Program | Result (three idle-machine runs) | Job s, median (runs) |
| :-- | :-- | :-- | :-- |
| 2D, K = 20 | Celeris Class2D | 17 classes with >= 40 particles and a half-set FRC 0.143 particle-weighted mean of 8.08 A in every run | 26.2 (32.1, 26.2, 26.1) |
| 2D, K = 20 | RELION Class2D (VDAM, 200 mini-batches) | 19, 20, 20 classes with >= 40 particles; 8.26, 8.25, 8.49 A (median 8.26) | 84.2 (87.0, 83.7, 84.2) |
| Initial model, D2 | Celeris InitialModel from the particles | vs RELION's refined map: FSC above 0.5 to its Nyquist (5.69 A) in every run; docked 6CVM masked map-model FSC 0.5 5.69 A (its Nyquist) | 83.5 (83.7, 83.5, 82.3) |
| Initial model, D2 | RELION InitialModel (VDAM, C1 then D2) | vs its refined map: FSC 0.5 9.65, 7.59, 7.59 A (median 7.59); docked 6CVM masked map-model FSC 0.5 6.64, 7.24, 7.59 A (median 7.24) | 553.4 (581.4, 553.4, 534.2) |

2D FRC: `scripts/evaluate_frc.py` (odd / even averages rebuilt from each program's written poses; record
`scores["bgal/score2d.json"]`). Initial models: `scripts/csbench_abinitio.py` against RELION's refined beta-gal map
(global alignment, both hands; record `scores["bgal/abinitio.json"]`; the idle-machine runs: data file
csbench-cb1-idle-2026-11-25, `relion_comparison_idle_replicates`). RELION took 3.2 (2D) and 6.6 (initial model) times
as long (medians). The Celeris initial model is at 2.845 A/px (box 112), so its FSCs end at its Nyquist, 5.69 A: the
5.59 A that csbench_abinitio reports for it lies past that Nyquist and means only that its FSC with RELION's map stays
above 0.5 to the last shell it has. Celeris's own summary of the job gives 5.79 A (its half-set FSC, record
`resolution_a`).

### Earlier measurement of the overlapped jobs

The first session's single runs below are not used for any number above: another program's GPU process overlapped them.

| Job | Celeris s | RELION s | Quality then |
| :-- | --: | --: | :-- |
| beta-gal Class2D K 20 | 37.4 | 230.6 | 8.08 / 8.67 A (17 / 19 classes) |
| beta-gal InitialModel | 110.8 | 753.2 | 5.69 / 7.96 A to RELION's refined map; map-model 5.69 / 8.17 A |
| HCN1 Refine3D defaults | 44.1 (run 1, no overlap; it had waited about 9 min in the queue), 43.8 (run 2) | 721.5 (first run), 539.5 (repeat, a 6.9 GB process for its first 20 s) | 4.56 (4.55) / 7.08 (7.08) and 6.93 (6.88) A; map-model 0.353 / 0.111 and 0.117 |

GPU 2 was held in the GPU ledger for each RELION job (gpulock.process_hold, limit 1), and Celeris jobs were placed by
the ledger. Other GPU processes, outside the ledger, ran on GPU 2 during part of the study. The GPU's processes were
logged every 30 s from part-way through RELION's first HCN1 refinement (earlier rows: `gpu_log`). They overlap RELION's
HCN1 default refinement (2,562 MiB for 120 s, then 330 MiB for 508 s: about 10.5 of its 12 min), both 2D jobs, both
initial-model jobs, Celeris's second HCN1 run (330 MiB for 44 s) and the start of the RELION HCN1 repeat (record:
`other_programs_on_gpu` per row, peak memory and overlap only). Celeris's second HCN1 run (43.8 s, with the overlap)
and first (44.1 s, without) differ by 0.3 s. Every job these processes overlapped was run again three times on an idle
machine, and only those runs are used above ("Idle-machine replicates"). The 1-minute
CPU load average during jobs was 4.0-21.9 (mean per job; highest sample 26.9) on 32 hardware threads (record).

### Conditions not covered

- One RELION run per refinement on beta-gal and T20S and per HCN1 mask or Blush arm, so the one-shell beta-gal
  difference is not separated from RELION's run-to-run spread; three idle-machine runs of the 2D, initial-model and
  HCN1 default jobs (and five HCN1 default refinements in all).
- Page cache warm for RELION (Celeris read the stacks first); RELION pre-reads all particles into RAM, so the cache
  affects only its first seconds.
- RELION at GUI defaults (no solvent mask, finer sampling faster off) with and without Blush on beta-gal and T20S;
  on HCN1 also with a solvent mask (two arms without Blush, the 30 A-start arm with Blush); no solvent mask with Blush
  on beta-gal or T20S. Celeris at defaults (its auto mask is a default).
- One run of each Blush arm; the Blush network's own run-to-run spread is not measured.
- Small sets only, by design; no claim about full data sets.

### RELION commands (from note.txt; run by relion_pipeliner)

RELION's note.txt holds the program's command line, not the MPI launcher: the refinements were launched by the
pipeliner as `mpirun -n 3` (record `mpi`: 3), the 2D and initial-model jobs as one process; the full launcher string
is not recorded. CUDA_VISIBLE_DEVICES = GPU 2's UUID for every job.

Refine3D (beta-gal; T20S and HCN1 differ only in `--particle_diameter 227 / 200` and `--sym D7 / C4`):

    `which relion_refine_mpi` --o Refine3D/job001/run --auto_refine --split_random_halves --i particles.star --ref start.mrc --firstiter_cc --trust_ref_size --ini_high 30 --dont_combine_weights_via_disc --preread_images  --pool 30 --pad 2  --ctf --particle_diameter 191 --flatten_solvent --zero_mask --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym D2 --low_resol_join_halves 40 --norm --scale  --j 6 --gpu "0"  --pipeline_control Refine3D/job001/

HCN1 solvent-mask arms (MaskCreate one process, 12 threads; refinements `mpirun -n 3` as above):

    `which relion_mask_create` --i Refine3D/job001/run_class001.mrc --o MaskCreate/job004/mask.mrc --lowpass 15 --ini_threshold 0.00647 --extend_inimask 3 --width_soft_edge 8 --j 12  --pipeline_control MaskCreate/job004/
    `which relion_refine_mpi` --o Refine3D/job007/run --auto_refine --split_random_halves --i particles.star --ref start.mrc --firstiter_cc --trust_ref_size --ini_high 30 --dont_combine_weights_via_disc --preread_images  --pool 30 --pad 2  --ctf --particle_diameter 200 --flatten_solvent --zero_mask --solvent_mask MaskCreate/job004/mask.mrc --solvent_correct_fsc  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym C4 --low_resol_join_halves 40 --norm --scale  --j 6 --gpu "0"  --pipeline_control Refine3D/job007/
    `which relion_refine_mpi` --o Refine3D/job005/run --auto_refine --split_random_halves --i particles.star --ref Refine3D/job001/run_class001.mrc --trust_ref_size --ini_high 15 --dont_combine_weights_via_disc --preread_images  --pool 30 --pad 2  --ctf --particle_diameter 200 --flatten_solvent --zero_mask --solvent_mask MaskCreate/job004/mask.mrc --solvent_correct_fsc  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym C4 --low_resol_join_halves 40 --norm --scale  --j 6 --gpu "0"  --pipeline_control Refine3D/job005/

Blush arms: the commands above with `--blush` after `--ini_high 30`, e.g. HCN1 with the solvent mask:

    `which relion_refine_mpi` --o Refine3D/job009/run --auto_refine --split_random_halves --i particles.star --ref start.mrc --firstiter_cc --trust_ref_size --ini_high 30 --blush  --dont_combine_weights_via_disc --preread_images  --pool 30 --pad 2  --ctf --particle_diameter 200 --flatten_solvent --zero_mask --solvent_mask MaskCreate/job004/mask.mrc --solvent_correct_fsc  --oversampling 1 --healpix_order 2 --auto_local_healpix_order 4 --offset_range 5 --offset_step 2 --sym C4 --low_resol_join_halves 40 --norm --scale  --j 6 --gpu "0"  --pipeline_control Refine3D/job009/

Class2D (one process):

    `which relion_refine` --o Class2D/job002/run --grad --class_inactivity_threshold 0.1 --grad_write_iter 10 --iter 200 --i particles.star --dont_combine_weights_via_disc --preread_images  --pool 30 --pad 2  --ctf  --tau2_fudge 2 --particle_diameter 191 --K 20 --flatten_solvent  --zero_mask  --center_classes  --oversampling 1 --psi_step 12 --offset_range 5 --offset_step 2 --norm --scale  --j 6 --gpu "0"  --pipeline_control Class2D/job002/

InitialModel (one process), then symmetry alignment:

    `which relion_refine` --o InitialModel/job003/run --iter 200 --grad --denovo_3dref  --i particles.star --ctf --K 1 --sym C1  --flatten_solvent  --zero_mask  --dont_combine_weights_via_disc --preread_images  --pool 30 --pad 1  --particle_diameter 191 --oversampling 1  --healpix_order 1  --offset_range 6  --offset_step 2 --auto_sampling  --tau2_fudge 4 --j 6 --gpu "0"  --pipeline_control InitialModel/job003/
    `which relion_align_symmetry` --i InitialModel/job003/run_it200_model.star --o InitialModel/job003/initial_model.mrc --sym D2 --apply_sym --select_largest_class  --pipeline_control InitialModel/job003/

Scoring: `relion_postprocess --mask <common mask> --i <half1> --i2 <half2> --o <dir>/postprocess --angpix <apix>
--auto_bfac --autob_lowres 10` for every pair (the commands are in the record, scores/<set>/score.json).

Deviation from the protocol: `csbench_score.py` stopped on the HCN1 subset because the directional FSC of RELION's
map gave no cFAR (None); the script records cFAR None for such a map, and only that scoring step was run again.

## Idle-machine replicates (2026-11-25)

The jobs that another program's GPU process overlapped (Class2D and InitialModel of both programs on beta-gal,
RELION's HCN1 default refinement, Celeris's second HCN1 run) were run again three times each on the same card
(GPU 2), with the study's RELION build (5.0.1, d476e6) and harness at f5f228d6 (refine3d arm names _idle1-3 added),
in a fresh root, the arms interleaved. Before each job the 1-minute load average stayed below 8 for 5 minutes with no
process on any GPU; no other process appeared on any GPU during the 18 jobs. Data: records/data/csbench-cb1-idle-2026-11-25.json
("relion_comparison_idle_replicates").

| Job | Celeris s (median; runs) | RELION s (median; runs) | Ratio | Quality, Celeris / RELION |
| :-- | :-- | :-- | --: | :-- |
| beta-gal Class2D K 20 | 26.2; 32.1, 26.2, 26.1 | 84.2; 87.0, 83.7, 84.2 | 3.2 | FRC 8.08 A in all runs (17 classes) / 8.25-8.49 A (median 8.26; 19-20 classes) |
| beta-gal InitialModel | 83.5; 83.7, 83.5, 82.3 | 553.4; 581.4, 553.4, 534.2 | 6.6 | FSC 0.5 to RELION's refined map 5.69 A in all runs / 7.59-9.65 A (median 7.59); map-model 5.69 / 6.64-7.59 A (median 7.24) |
| HCN1 8,000 Refine3D, defaults | 43.3; 43.3, 46.9, 37.0 | 433.3; 428.3, 433.3, 518.9 | 10.0 | in the common mask, run order: 4.56 (4.556), 4.56 (4.553), 4.56 (4.555) A, map-model 0.353 each / 6.93 (6.82), 7.08 (6.97), 7.08 (7.02) A, map-model 0.132, 0.127, 0.120 (medians 7.08 (6.97) A, 0.127); RELION's own final resolution 8.99, 8.76, 8.76 A |

HCN1 scoring: the study's rule (csbench_score.py --no-refine --dock-once, then relion_postprocess of each map's
halves) with the common mask made from the maps the published one was made from (RELION's default run and its repeat,
the two mask arms, and Celeris replicates 1 and 2 in place of the two Celeris maps that were not kept: 1,531.3 nm^3,
matched B -342.4 A^2, one placement docked into the mean, cc 0.723). The six earlier RELION maps score exactly as
published in it (7.08 (7.08) / 0.111, 6.93 (6.88) / 0.117, 6.93 (6.80) / 0.225, 6.93 (6.84) / 0.215, 5.84 (5.78) /
0.273, 4.69 (4.68) / 0.320).

With the Celeris HCN1 median, the single-run RELION arms give 19.3x (mask from the start), 18.0x (mask from the first
map), 31.8x (Blush) and 41.6x (mask and Blush).

## Post-fix rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map (before: one mask of the halves'
average) and adds a second leakage correction to the corrected masked FSC; every Celeris map above predates it. Celeris
Refine3D defaults ran again at bf535b1b, two runs per set, from the same start maps, particles and half splits, on an
RTX PRO 6000 Blackwell Max-Q (the study: RTX PRO 4000; HCN1 also once on an RTX PRO 4000). The study's maps were deleted
on 2026-11-26, so the common masks were rebuilt: on beta-gal and T20S RELION's default Refine3D ran again with the
study's harness and command (RELION 5.0.1 d476e6) on the rerun's particles and half split; on HCN1 from the kept maps,
RELION idle runs 1 and 2 in place of the deleted default and repeat (that mask with the pre-fix Celeris idle runs
reproduces the published 0.353 / 0.234). Deviations and controls: postfix-rerun-2026-11-27.md (sections B and
"Deviations" 3). The tables above stay as the historical run; the values here are the current ones. Times (both
programs) are not from this rerun; the Celeris times are being re-measured on current code.

| Set | Map | Resolution (A), map-model model mask / common mask: recorded | Post-fix |
| :-- | :-- | :-- | :-- |
| beta-gal | Celeris (2 runs, identical) | 3.15 (3.12), 0.652 / 0.618 | 3.12 (3.12), 0.651 / 0.617 (own 3.06 A as before) |
| | RELION 5 default | 3.19 (3.17), 0.615 / 0.576 | rerun: 3.19 (3.18), 0.612 / 0.573 |
| T20S | Celeris (2 runs, identical) | 3.13 (3.12), 0.375 / 0.311 | unchanged: 3.13 (3.12), 0.375 / 0.311 (own 2.96 A) |
| | RELION 5 default | 3.18 (3.16), 0.344 / 0.277 | rerun: 3.18 (3.16), 0.343 / 0.276 |
| HCN1 8,000 | Celeris | 4.56 (4.555), 0.353 / 0.234 (idle median) | 4.56 (4.543 / 4.557), 0.333 / 0.220 and 0.334 / 0.220; RTX PRO 4000 0.335 / 0.221; own 4.56 A |
| | RELION default, idle median | 7.08 (6.97), 0.127 / 0.069 | same maps, new mask: 7.08 (6.99), 0.127 / 0.069 |
| | RELION solvent mask, 30 A start | 6.93 (6.84), 0.215 / 0.133 | unchanged |
| | RELION solvent mask, from its first map | 6.93 (6.80), 0.225 / 0.138 | unchanged |
| | RELION Blush | 5.84 (5.78), 0.273 / 0.173 | unchanged |
| | RELION solvent mask, 30 A start, Blush | 4.69 (4.68), 0.320 / 0.210 | 4.69 (4.68), 0.321 / 0.210 |

The Blush arms of beta-gal and T20S were not rerun (not part of the mask). The fix alone on HCN1 (same RTX PRO 4000,
same mask): 1ca9d6be 0.353 / 0.233, 1767a42a 0.343 / 0.227, bf535b1b 0.335 / 0.221.

Reading: Celeris stays finer than RELION's default on beta-gal (3.12 vs 3.19 A) and T20S (3.13 vs 3.18 A) and agrees
better with the models (+0.039 and +0.032 in the model mask; were +0.038 and +0.031). On HCN1 RELION with Blush and a
solvent mask stays 0.13 A coarser by the shared rule (4.69 vs 4.56 A); its map-model gap to Celeris is 0.014 (0.321 vs
0.335; was 0.033). No result is against Celeris on quality.

## Rerun of the Celeris beta-gal arms at commit 1cfcef747

Data file relion-compare-044 (seed check: relion-compare-044-seeds.tsv). Class2D (K 20) and InitialModel (D2) of
EMPIAR-10204 (4,452 particles), three runs each at the release commit on the record's card model (RTX PRO 4000
Blackwell), the protocol's settings and scoring; the RELION 5.0.1 arms are the record's. The card was idle before each
run, but other GPUs of the machine were busy (load 7-21), so the times are not under the idle protocol.

| arm | quantity | runs 1 / 2 / 3 | record (c12c0e333) |
|---|---|---|---|
| Class2D | classes with >= 40 particles | 17 / 17 / 17 | 17 |
| Class2D | particle-weighted mean FRC 0.143 | 8.09 / 8.09 / 8.09 A | 8.08 A |
| Class2D | median / best class FRC | 8.38 / 6.93 A in each run | 7.96 / 6.50 A |
| Class2D | job time | 36.3 / 39.5 / 28.7 s | 37.4 s |
| InitialModel | FSC 0.5 against RELION's refined map (csbench_abinitio.py) | 5.69 A (its Nyquist) in each run | 5.69 A |
| InitialModel | resolution of the job summary | 5.69 A in each run | 5.79 A |
| InitialModel | docked 6CVM map-model FSC 0.5, unmasked / masked | 5.69 / 5.69 A in each run | 5.79 / 5.69 A |
| InitialModel | masked / unmasked FSC 0.143 | 5.49 / 5.59 A in each run | 5.49 A (masked) |
| InitialModel | score; docked model CC | 0.9001; 0.921 / 0.921 / 0.923 | 0.8985; 0.922 |
| InitialModel | job time | 119.7 / 112.1 / 111.0 s | 110.8 s |

Seed check (one evaluate_frc pass over all six runs; times not gated): random seeds 0, 1 and 2 of the Class2D gave
particle-weighted mean FRC 8.09, 7.99 and 8.13 A at 1cfcef747 and 8.08, 7.98 and 7.98 A at c12c0e333; the median class
8.38, 8.17 and 8.17 A against 7.96, 8.17 and 8.38 A; the best class 6.93, 5.90 and 6.93 A against 6.50, 5.90 and 6.64 A.
Seed 0 at c12c0e333 reproduces the record exactly, so the median and best class move with the seed by more than with
the commit; a statement on the median or best class takes the three-seed range (median 8.17-8.38 A, best 5.90-6.93 A).
