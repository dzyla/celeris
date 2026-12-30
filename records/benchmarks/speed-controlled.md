# Controlled speed comparison: Celeris vs RELION 5, movies to map (C5, 2026-11-17)

Post-fix rerun (2026-11-27): the Celeris chain's quality was measured again at bf535b1b, after the 2026-11-25 refinement
mask fix (1767a42a), on another card; the tables below are the 2026-11-17..23 runs as recorded, the current values are
in "Post-fix rerun (bf535b1b, 2026-11-27)" at the end (postfix-rerun-2026-11-27.md). The Celeris times are being
re-measured on current code.

Why: docs/benchmark-bgal-movies.md compares Celeris on one RTX 5080 with the RELION 5 tutorial's own job times
(4 GPUs of another machine, other selections and masks). A reviewer asked for a controlled version: same machine,
same GPU(s), same inputs, both programs timed by us.

## Protocol (written before running)

Data: EMPIAR-10204 / RELION 5 tutorial movies: 24 K2 TIFF movies (24 frames, 0.885 A/px, 200 kV, Cs 1.4 mm,
Q0 0.1, 1.277 e/A^2/frame), the tutorial's gain reference and K2 200 kV MTF. Same files for both programs, on the
same local NVMe file system. Symmetry D2 (stated, not detected). Model for map-model FSC: PDB 6CVM.

Hardware (identical for both programs within an arm):
- Arm 1 (one GPU): workstation W2: 1x RTX 5090 (32 GB, 475 W limit), AMD Threadripper PRO 9955WX (16 cores /
  32 threads), 122 GB RAM, local NVMe. Chosen over W1 for this arm because W1 had a load average of 64-79 on 32
  threads from other users' CPU jobs at the time (CPU-bound steps of both programs would have been measured under
  contention); W2's load average was < 1. Same CPU model as W1. The card also drives a desktop session (~1 GB).
- Arm 2 (several GPUs): workstation W1: RTX PRO 4000 Blackwell (24 GB) x2 of the three identical cards (the third is
  in use by another user), same CPU model, 122 GB RAM, local NVMe. Run only if both cards can be held exclusively
  (Celeris GPU ledger for both programs; nvidia-smi sampled every 10 s to confirm no other process on the cards);
  CPU load average recorded per step.

Software:
- RELION 5.0.1 (git tag 5.0.1, commit d476e6f), built from source: CUDA 12.8 (conda-forge cuda-nvcc 12.8.93),
  gcc 13.4 (conda-forge), Open MPI 5.0.8 (conda-forge), FFTW 3 (conda-forge), `-DCUDA=ON -DCUDA_ARCH=120 -DGUI=OFF
  -DCMAKE_BUILD_TYPE=Release` (single-precision GPU code, double-precision CPU code: RELION's defaults). Python side
  (class ranker, Blush, Topaz) from the release's `environment_blackwell.yml` (PyTorch 2.7.1+cu128).
  CTFFIND 4.1.14 (the version the tutorial uses; the static binary bundled with the workstation's cryoSPARC worker).
- Celeris commit 2397d412, PyTorch 2.14.1+cu130 (W2).

RELION run: the RELION 5.0 single-particle tutorial (relion.readthedocs.io, "Single particle tutorial", RELION 5.0),
replayed job by job with the exact command lines of the tutorial's precalculated results (each job's note.txt;
MPI ranks and threads from each job.star). Only the GPU lists change: arm 1 maps every GPU id to the one card
(RELION allows several MPI ranks per card; the tutorial's 4-GPU lists "0:1:2:3" become "0:0:0:0", "0,1,2,3" becomes
"0"); arm 2 uses the two cards. Steps: Import -> MotionCorr (RELION's own, CPU, 5x5 patches, dose weighting) ->
CtfFind (CTFFIND 4.1.14) -> Select (10-micrograph subset) -> AutoPick LoG -> Extract (64 px) -> Class2D (EM, K 50)
-> Select (class ranker, auto, score 0.21) -> AutoPick Topaz train -> AutoPick Topaz extract (all) -> Extract (64 px)
-> Class2D (VDAM, K 100) -> Select (ranker, 0.1) -> InitialModel (VDAM, C1, then align to D2) -> Class3D (K 4,
Blush) -> Select (the human step: one class chosen) -> Extract re-centred (360 -> 256 px, 1.244 A/px) -> Refine3D ->
MaskCreate -> PostProcess -> CtfRefine x3 (beam tilt + aberrations, anisotropic magnification, per-particle defocus)
-> Refine3D -> PostProcess -> Polish (training, then polishing) -> Refine3D (solvent mask) -> PostProcess.
Not run: ManualPick (inspection only, no output used downstream), LocalRes, ModelAngelo, DynaMight.

Celeris run: the end-to-end chain of docs/benchmark-bgal-movies.md / the README, with job defaults except the inputs
named there (no setting changed for this benchmark): ImportMovies -> MotionCtf (preset "Match RELION (TIFF, flip y)")
-> Pick (blob 150 A, threshold 0.15) -> Extract (96 px, 3.54 A/px) -> Class2D (K 50) -> Select (auto) ->
InitialModel (D2) -> Extract re-centred (360 -> 256 px, 1.2445 A/px) -> Refine3D (mask auto) -> CtfRefine ->
Refine3D -> Polish -> Refine3D -> Sharpen. The refinement / CtfRefine / Polish order is RELION's tutorial order.
No Class3D step (Celeris's InitialModel gives one D2 map from the 2D-selected particles); no human step.

Timing:
- Per step: job wall time (RELION: the command's start to end, measured by the driver around each command; Celeris:
  the job's `seconds` and the driver's wall time around the call, which includes process start).
- Summed job time; elapsed first input to final map (the driver's clock, no idle time between jobs: both drivers run
  the next job as soon as the previous one ends); for RELION, the human selection is replaced by a scripted
  choice and its time listed separately (not in the elapsed time).
- Cold start: the movie files' page cache is dropped before each full run (posix_fadvise DONTNEED on each file, no
  root needed; checked with fincore); other files are written by the run itself. Root-level cache drops were not
  available.
- Warm store: a second complete Celeris run on the same machine with the movies in the page cache (all jobs rerun
  in a new project).

Resolution and map quality:
- Each program's own post-processing: RELION PostProcess (MaskCreate's mask, MTF, auto B) and Celeris Sharpen
  (its automatic mask): corrected masked FSC 0.143.
- One common tool on both final maps: scripts/csbench_score.py (maps put in one frame, one common mask = auto mask of
  the summed half maps of both runs, corrected masked FSC by `sharpen.postprocess`, RELION's 0.143 shell rule;
  map-model FSC against 6CVM docked into each map sharpened at one matched B).
- Final particle count, mask volume of each program's own mask.

Matched-particle refinement: RELION's final Refine3D (polished particles, start map = the previous refinement's
half-1 map, D2, solvent mask) against a Celeris Refine3D of the same particle stack (imported from RELION's star) from
the same start map; time and resolution by both programs' tools and by the common tool.

## Results

Arm 1 only (W2, one RTX 5090). Arm 2 (W1, two RTX PRO 4000) was not run: the two cards were never free together with
a low load average. Record: records/data/speed-controlled-2026-11-17.json (every step of every run, with its load
average, own / other CPU cores, peak GPU memory and number of other compute processes on the card; scoring outputs).

Conditions. "Clean" below = no other project's or user's compute process on the GPU (desktop, remote-desktop and
browser processes excepted) and other processes' mean CPU use < 10 of 32 hardware threads (`cpu_cores_foreign_mean`,
sampled every 5 s; the sampler records it from 2026-11-17 17:51 on, earlier steps are judged by the 1-min load
average, which includes the step's own threads). W2 is a shared development machine: other sessions' test suites,
CI jobs and GPU jobs came and went during every RELION run.

Runs:
- Celeris cold (2026-11-17, movies evicted from the page cache) and warm (same day, movies cached): one pass each, no
  resume, load average 1.4-3.4, no other compute process on the card. Clean.
- RELION R1 (2026-11-17): first attempt, stopped after InitialModel by a driver error at the scripted selection.
  Class2D VDAM and InitialModel at load 22-29 (contended CPU).
- RELION R2 (2026-11-17): full chain, resumed after the selection. Other GPU processes during Class2D EM, the ranker,
  Topaz training and Class3D; load 22-30 during Refine3D 1 - PostProcess 2 (other CPU use not recorded then). Its own
  Polish training was interrupted, so Polish ran with the tutorial's trained parameters (s_vel 0.45, s_div 1290,
  s_acc 2.655). Polish -> Refine3D 3 -> PostProcess 3 first ran at load 54-59 with up to 7 other GPU processes
  (272.8 / 1007.7 / 5.5 s), then were RE-TIMED on the same inputs at load 6-17, other CPU 1.3-3.4 cores (122.1 /
  667.5 / 4.8 s; used); one other process (> 300 MB, unidentified, also present at the first timing) was on the card
  during the re-timing. Polish training timed once more on the same inputs (2,273.4 s; trained s_vel 0.54, s_div 2160,
  s_acc 2.685): load 34 (max 54), own 22.0 cores of the 24 threads it asked for, other processes 6.0 cores and 20
  other GPU processes (the step uses no GPU). CONTENDED: near-saturated CPU; this is the only Polish training time.
- RELION R3 (2026-11-23): the full chain again from evicted movies, GPU held in the ledger. Import -> Select ranker 0.1
  clean (other CPU 4.7-8.9 cores). Other jobs loaded the CPUs to 75-87 from InitialModel on (InitialModel 223.6 s,
  Class3D 769.2 s at 20 other cores): stopped by hand, resumed at InitialModel 50 min later after 10 quiet minutes;
  InitialModel -> PostProcess 2 clean (other CPU 1.5-3.0 cores). Stopped again during Polish training (load 76-110
  from other jobs; 26 of about 95 optimiser iterations in 96 min) - not used. The machine stayed busy (load 87, another
  GPU process, 13 GB left on the run disk) until the end of the 6-hour window, so the tail was not re-run on R3.
- The RELION times below: Import -> PostProcess 2 from R3 (clean), Polish training from R2's separate rerun
  (contended), Polish -> PostProcess 3 from R2's re-timing. Same commands and inputs of the same kind; the final RELION
  map is R2's.

Per step, RELION (s; other runs in the last column):

| Step | s | Run used | Load mean | Other CPU cores | Other GPU procs | Other runs (s) |
| :-- | --: | :-- | --: | --: | --: | :-- |
| Import | 0.1 | R3 | 4.5 | - | 0 | R1 0.1, R2 0.1 |
| MotionCorr (own, CPU, --j 12) | 78.7 | R3 | 9.2 | 6.2 | 0 | R1 73.2, R2 74.6 |
| CtfFind (CTFFIND 4.1.14, 6 ranks) | 26.8 | R3 | 10.1 | 4.7 | 0 | R1 31.6, R2 3.6 (a) |
| Select split | 0.1 | R3 | 9.4 | - | 0 | R1 0.1, R2 0.1 |
| AutoPick LoG (10 mics) | 3.7 | R3 | 9.4 | - | 0 | R1 3.8, R2 3.7 |
| Extract LoG | 1.3 | R3 | 9.0 | - | 0 | R1 1.2, R2 1.2 |
| Class2D EM K50 | 93.9 | R3 | 15.8 | 8.3 | 0 | R1 75.4, R2 100.5 (other GPU proc) |
| Select ranker 0.21 | 3.2 | R3 | 18.2 | - | 0 | R1 2.7, R2 1.1 |
| Topaz train | 270.1 | R3 | 9.2 | 5.6 | 0 | R1 269.6, R2 243.0 (other GPU proc) |
| Topaz extract | 56.3 | R3 | 11.5 | 8.9 | 0 | R1 55.1, R2 52.0 |
| Extract Topaz | 3.4 | R3 | 13.2 | - | 0 | R1 3.4, R2 3.4 |
| Class2D VDAM K100 | 164.3 | R3 | 17.0 | 7.1 | 0 | R1 268.8 (load 23), R2 150.6 |
| Select ranker 0.1 | 1.8 | R3 | 17.5 | - | 0 | R1 1.8, R2 1.4 |
| InitialModel (+ align D2) | 80.1 | R3 resumed | 6.0 | 3.0 | 0 | R1 143.1 (load 27), R2 73.7, R3 first 223.6 (load 37) |
| Class3D K4 Blush | 335.3 | R3 resumed | 16.0 | 2.7 | 0 | R2 337.4 (other GPU proc), R3 first 769.2 (load 74) |
| Select Class3D (human, scripted) | 0.3 | R3 | - | - | - | R2 0.3 |
| Extract re-centred (360 -> 256) | 5.0 | R3 | 17.9 | - | 0 | R2 4.7 |
| Refine3D 1 | 205.2 | R3 | 22.7 | 3.0 | 0 | R2 231.0 (load 28) |
| MaskCreate | 5.6 | R3 | 25.0 | 1.5 | 0 | R2 6.7 |
| PostProcess 1 | 4.8 | R3 | 24.6 | - | 0 | R2 5.2 |
| CtfRefine aberrations | 11.5 | R3 | 21.2 | 2.9 | 0 | R2 11.5 |
| CtfRefine magnification | 10.3 | R3 | 18.3 | 2.4 | 0 | R2 10.5 |
| CtfRefine defocus | 23.1 | R3 | 17.6 | 2.8 | 0 | R2 26.1 |
| Refine3D 2 | 196.3 | R3 | 21.7 | 2.9 | 0 | R2 240.0 (load 26) |
| PostProcess 2 | 5.2 | R3 | 23.0 | 2.6 | 0 | R2 4.8 |
| Polish train (--j 24) | 2273.4 | R2 rerun | 33.8 | 6.0 | 20 | CONTENDED (see above); R3 stopped |
| Polish (3 ranks x 8) | 122.1 | R2 re-timed | 6.0 | 1.3 | 1 | R2 first 272.8 (load 59) |
| Refine3D 3 (pad 2, solvent mask) | 667.5 | R2 re-timed | 17.1 | 3.4 | 1 | R2 first 1007.7 (load 56) |
| PostProcess 3 | 4.8 | R2 re-timed | 13.9 | - | 1 | R2 first 5.5 |

(a) R2's CtfFind processed the same 24 micrographs (144 output files, as R1 / R3); the 3.6 s against 27-32 s is not
explained. Load averages include the step's own threads (Refine3D: 5 ranks x 6 threads, ~19 own cores).

Per step, Celeris (wall s around the API call / job s; cold run, warm in brackets; load 1.4-3.4 throughout, no other
compute process on the card):

| Step | Wall s | Job s | Result |
| :-- | --: | --: | :-- |
| ImportMovies | 0.2 (0.1) | 0.0 (0.0) | 24 movies |
| MotionCtf ("Match RELION (TIFF, flip y)") | 29.5 (31.2) | 29.0 (30.6) | 24 micrographs |
| Pick (blob 150 A, 0.15) | 16.2 (17.2) | 13.9 (14.8) | 11,139 picks |
| Extract 96 px, 3.54 A | 6.1 (4.1) | 4.7 (2.7) | 11,139 |
| Class2D K50 | 49.3 (45.2) | 46.7 (44.7) | 44 classes in the result |
| Select auto | 2.1 (2.1) | 1.3 (1.3) | 4,916 particles |
| InitialModel D2 | 49.3 (50.3) | 46.9 (47.3) | 7.08 A (Nyquist 7.08) |
| Extract re-centred 256 px, 1.2445 A | 7.1 (8.1) | 5.3 (7.2) | 4,398 |
| Refine3D 1 | 20.2 (21.1) | 19.7 (20.9) | 3.03 A |
| CtfRefine | 21.2 (22.2) | 18.8 (19.9) | median abs defocus change 25 A |
| Refine3D 2 | 29.2 (27.3) | 26.6 (24.2) | 2.95 A |
| Polish | 31.2 (27.2) | 30.4 (26.5) | 4,385 |
| Refine3D 3 | 31.2 (29.2) | 30.5 (29.0) | 2.87 A (2.92) |
| Sharpen | 7.1 (9.1) | 6.7 (8.5) | 2.92 A (2.91), B -50 |

Totals (arm 1; RELION = the step table above; RELION job time = the driver's wall time around each command):

| | Celeris cold | Celeris warm | RELION 5 |
| :-- | --: | --: | --: |
| Summed job time | 280.5 s (job s); 299.9 s (wall around calls) | 277.6 s; 294.4 s | 4,653.9 s (77.6 min), of which Polish training 2,273.4 s (contended) |
| Summed, without Polish training | - | - | 2,380.5 s (39.7 min) |
| Elapsed, first input to final map | 302.7 s | 296.6 s | not measured in one piece (b) |
| Human steps | 0 | 0 | 1 (choose a Class3D class; scripted, 0.3 s, not counted) |
| To first refined map | 180.0 s (wall, to Refine3D 1: 3.03 A) | - | 1,339.7 s (to PostProcess 1: 3.12 A; R2 3.15 A) |
| Particles in the final map | 4,383 (after duplicate removal) | 4,383 | 4,501 (R2; R3 4,530) |
| Own mask | 1.36 MA^3 (Sharpen automatic) | - | 1.29 MA^3 (MaskCreate; R3 1.28) |
| Own resolution, final | 2.92 A (2.91), B -50 | 2.92 A | 2.92 A (R2, PostProcess 3, B -6.2); PostProcess 2: 2.95 (R2), 2.98 (R3) |

(b) The RELION driver starts each job when the previous one ends (Celeris: elapsed 302.7 against 299.9 s summed
wall), so elapsed time is about the summed time; no RELION run went from movies to map uninterrupted and clean.
Ratios at these conditions: summed time 15.5x (4,653.9 / 299.9 s), 7.9x without RELION's Polish training. Polish
training estimate: own CPU use 22.0 cores x 2,273 s = 50,000 core-s, i.e. >= ~2,090 s on its 24 threads if every
thread had been busy; an uncontended time was not measured.

Common tool (scripts/csbench_score.py, final maps: Celeris cold run, RELION R2; one common mask from the summed half
maps of both; corrected masked FSC 0.143 with RELION's shell rule, interpolated in brackets; map-model: 6CVM docked
by a global search into each map; band 4.0-3.0 A). Two frames, because each map other than the reference is rotated
(interpolated) into the reference frame; the Celeris map has the mirrored hand (aligned with a hand flip; docked-model
hand check on RELION's map CC 0.93 vs 0.38 mirrored, on Celeris's 0.91 vs 0.35 after flipping):

| Frame (common mask) | Map | FSC 0.143 | FSC 0.5 | Mean FSC 4.0-3.0 A | Map-model FSC 0.5, masked | Mean map-model FSC 4.0-3.0 A |
| :-- | :-- | :-- | --: | --: | --: | --: |
| RELION's (1.39 MA^3) | RELION | 2.92 (2.92) | 3.43 | 0.480 | 3.04 | 0.675 |
| | Celeris (moved) | 2.92 (2.92) | 3.50 | 0.474 | 3.01 | 0.708 |
| Celeris's (1.40 MA^3) | Celeris | 2.92 (2.91) | 3.50 | 0.469 | 3.01 | 0.701 |
| | RELION (moved) | 2.92 (2.92) | 3.43 | 0.483 | 3.01 | 0.700 |

Same resolution by both tools and both frames; the map-model means differ by 0.001-0.033 depending on which map was
interpolated, so no difference in map quality is established. Refined-model scores (CC_mask 0.868-0.889, Q 0.59-0.60,
Ramachandran favoured 99.0-99.2 %; both frames, both maps and both sharpenings) are in the record.

Matched-particle refinement (R2's 4,501 polished particles, start map = R2's Refine3D 2 half-1 map, D2): RELION
Refine3D 3 (solvent mask, the tutorial's command) 667.5 s (re-timed, conditions above), PostProcess 2.92 A. Celeris
Refine3D (defaults, mask auto) of the same star file and start map: 18.6 s job / 19.3 s wall (21.2 s in a first run
under R2's contended tail), own resolution 2.90 A (2.88), median orientation change from the star file's poses 0.5 deg;
time ratio 35.9x. Common tool (RELION's frame, common mask 1.43 MA^3, matched B -37.2): RELION 2.95 (2.93),
Celeris 2.92 (2.90); FSC 0.5 3.46 / 3.43 A; mean FSC 4.0-3.0 A 0.474 / 0.499; map-model FSC 0.5 masked 3.04 / 3.01 A;
mean map-model FSC 4.0-3.0 A 0.683 / 0.690.

Deviations from the protocol: arm 2 not run; no RELION run is clean from movies to map in one piece (table assembled
from R2 / R3 as stated); RELION's final map used the tutorial's trained Polish parameters (R2); Polish training only
measured under contention; the RELION driver held the GPU through the ledger (`--hold`), the Celeris driver ran jobs
through the API (its scheduler takes ledger slots per job).

## Commands

Run directory <run dir> on W2 (all data on its local NVMe; nothing copied off the machine but the times files and the
scoring outputs). Driver scripts: scripts/speed_controlled/ (run_celeris.py, run_relion.py, c5mon.py, build_relion.sh), copied into
the run directory. Environment: `source celeris_env.sh` (PYTHONPATH = the Celeris checkout at 2397d412,
CELERIS_CONFIG_DIR = <run dir>/cfg).

    # RELION 5.0.1 build (build_relion.sh): conda gcc 13.4 / CUDA 12.8 / Open MPI 5.0.8
    cmake .. -DCMAKE_BUILD_TYPE=Release -DCUDA=ON -DCUDA_ARCH=120 -DGUI=OFF -DCMAKE_INSTALL_PREFIX=<run dir>/relion5 \
      -DCUDA_TOOLKIT_ROOT_DIR=<run dir>/cuda_root -DPYTHON_EXE_PATH=<run dir>/env_py/bin/python -DFETCH_WEIGHTS=ON
    make -j 24 && make install

    # Celeris, cold then warm (run_celeris.py: the chain of the protocol through the Python API, one new project each)
    python run_celeris.py <run dir>/runs/celeris_cold <run dir>/data/Movies --gpus 0
    python run_celeris.py <run dir>/runs/celeris_warm <run dir>/data/Movies --gpus 0 --no-evict

    # RELION (run_relion.py: the tutorial's note.txt command lines, GPU ids modulo the card count, scripted selection;
    # every command is also written to each job's run.out as "C5 command: ...")
    python run_relion.py <run dir>/runs/R3 <run dir>/data/Movies <run dir>/data/mtf_k2_200kV.star --gpus 0 --hold
    python run_relion.py <run dir>/runs/R3 ... --gpus 0 --hold --no-evict --from InitialModel        # R3 resume
    python run_relion.py <run dir>/runs/R2 ... --gpus 0 --hold --from Polish --no-evict              # R2 re-timing
    python run_relion.py <run dir>/runs/R2 ... --gpus 0 --from "Polish train" --until "Polish train" --no-evict

    # matched-particle Celeris refinement
    python scripts/csbench_celeris.py <run dir>/runs/celeris_matched --star <R2>/Polish/job028/shiny.star \
      --project-dir <R2> --map <R2>/Refine3D/job025/run_half1_class001_unfil.mrc --sym D2 --gpu 0 --arms refine \
      --label c5_matched --tag _quiet

    # common tool, under one GPU-ledger hold (score_all.py), configs: maps = {h1, h2, final} of each program,
    # model 6cvm.cif, sym D2, band [4.0, 3.0], reference = each program in turn; matched: R2 Refine3D 3 vs the above
    python scripts/csbench_score.py cfg_relref.json out_relref.json
    python scripts/csbench_score.py cfg_celref.json out_celref.json
    python scripts/csbench_score.py cfg_matched.json out_matched.json

Sampler (c5mon.py): every 5 s during each step - 1-min load average, CPU use of the step's process tree and of all
other processes (/proc/stat), nvidia-smi memory / utilisation and compute processes not in the step's tree
(> 300 MB). Page cache of the movies dropped by posix_fadvise(DONTNEED) before cold runs, checked with fincore
(cached fraction 0.0 after).

## Post-fix rerun (bf535b1b, 2026-11-27)

Why: 1767a42a (2026-11-25) gives each half reference the dynamic mask of its own map and adds a second leakage
correction to the corrected masked FSC; the Celeris maps above predate it. The Celeris chain (same commands, inputs and
defaults) ran again at bf535b1b on an RTX PRO 6000 Blackwell Max-Q of another workstation (the record: one RTX 5090);
quality only, no time from it. RELION's side is R2's maps as recorded (R2's final halves, PostProcess, Refine3D 2 half 1
and Polish output copied to the rerun workstation). Scored with the same configs by `csbench_score.py --no-refine
--dock-once` (the record without `--no-refine`: the per-map map-model values do not depend on it; the refined-model
scores CC_mask / Q / Ramachandran were not redone). The tables above stay as the historical run; the values here are
the current ones. Details: postfix-rerun-2026-11-27.md (section D).

Celeris chain, recorded -> post-fix: Select 4,916 -> 5,199; Extract re-centred 4,398 -> 4,647; Refine3D 1 / 2 / 3 own
3.03 / 2.95 / 2.87 -> 3.03 / 2.98 / 2.92 A; CtfRefine median abs defocus change 25 -> 22 A; Polish 4,385 -> 4,638;
Sharpen 2.92 A (2.91), B -50 -> 2.92 A, B -51; particles in the final map 4,383 -> 4,638.

Common tool (masks 1.39 -> 1.40 MA^3 RELION's frame, 1.40 MA^3 Celeris's frame):

| Frame | Map | FSC 0.143 | FSC 0.5 | Mean FSC 4.0-3.0 A | Mean map-model FSC 4.0-3.0 A |
| :-- | :-- | :-- | --: | --: | --: |
| RELION's | RELION | 2.92 (2.92) | 3.43 | 0.480 -> 0.471 | 0.675 -> 0.675 |
| | Celeris (moved) | 2.92 (2.92) -> 2.98 (2.96) | 3.50 | 0.474 -> 0.462 | 0.708 -> 0.715 |
| Celeris's | Celeris | 2.92 (2.91) -> 2.98 (2.96) | 3.50 | 0.469 -> 0.459 | 0.701 -> 0.690 |
| | RELION (moved) | 2.92 (2.92) -> 2.92 (2.91) | 3.43 -> 3.62 | 0.483 -> 0.476 | 0.700 -> 0.674 |

Matched-particle refinement (R2's 4,501 polished particles): Celeris own 2.90 (2.88) -> 2.90 (2.886); common tool
Celeris 2.92 (2.90), band 0.499 -> 0.490, map-model 0.690 -> 0.690; RELION 2.95 (2.93) -> 2.95 (2.92), band 0.474 ->
0.466, map-model 0.683 -> 0.683. The mean FSC over a band (half maps, both programs) moves by 0.003-0.015 from the
bf535b1b scorer alone, also on unchanged maps.

Controls on the rerun card: the record's code (2397d412) gives Select 4,645, Sharpen 2.98 A, common tool 2.98 (2.969),
map-model 0.676 / 0.678 (Celeris / RELION frame); pre-fix main 1ca9d6be with the same upstream as bf535b1b (Select
5,199; 4,646 extracted; 4,638 polished) gives 2.95 (2.94), 0.704 / 0.714. So the chain does not reproduce across
machines even at the record's code, and most of the change from the record is the card and the upstream steps, not
the fix. Reading: in the common tool Celeris 2.98 A and RELION 2.92 A; map-model 0.690 vs 0.674 (Celeris's frame) and
0.715 vs 0.675 (RELION's frame).
