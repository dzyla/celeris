# Movie processing and polishing on 1, 2 and 4 GPUs (0.4.4)

This page records the measurement cited in Supplementary Note 7, "Movie processing and polishing on several GPUs": the
wall time of the movie chain and of Bayesian polishing when one job shares its movies among 1, 2 or 4 GPUs, and whether
the outputs on several GPUs equal those on one GPU. Data file: multigpu-movies-polish-044. Code: commit c1b648145
(0.4.4). Hardware: one workstation with four RTX A6000 GPUs (48 GiB each), an AMD Ryzen Threadripper PRO 5975WX
(32 cores, 64 threads) and 504 GiB of memory, NVIDIA driver 590.48.01, PyTorch 2.11.0 with CUDA 12.8.

## What was run

We followed the protocol of the campaign bundle R50_MGPU, with its timed arms in the same order and its harness
scripts unchanged:

- **Movie chain.** MotionCtf, Pick and Extract, then DeepPick, on the first 192 movies of EMPIAR-10204 in name order
  (49 frames, gain K2-gain170629), with the harness's settings: 0.885 Å/px, 1.277 e/Å² per frame, diameter 180 Å and
  box 128. The harness also fixes 300 kV and Cs 2.7 mm (EMPIAR-10204 was recorded at 200 kV, Cs 1.4 mm). This changes
  the defocus values fitted, not the work done. The arms ran on 1, 2 and 4 GPUs, and the 1-GPU and 4-GPU arms were
  repeated. Each run started its own process with the first n GPUs visible, and its time is the harness's wall time
  over the three jobs (`chain_s`). Every run was then compared with the first 1-GPU run: the micrograph arrays, defocus
  values, Pick's picks (coordinates and keep flags), particle stacks (compared as decoded images) and DeepPick's pick
  coordinates.
- **Polish.** The refinement to be polished was built at the same commit by the beta-galactosidase chain of the
  tutorial on its 24 movies: MotionCtf on the first 24 frames, Pick, Extract, InitialModel D2 and Refine3D D2, with
  every extracted particle passed to the 3D jobs (no Class2D and no Select). Their duplicate rule left out 27 of the
  6,196 particles (centres less than 75 Å apart on one micrograph), so the refinement has 6,169 particles, a
  450-pixel box and 2.91 Å. Polish ran on 1, 2 and 4 GPUs and again on 1 GPU with the frame cache on (`cache_gb` -1),
  then on 1, 2 and 4 GPUs without it (`cache_gb` 0, the default). Each Polish job's particles were reconstructed with
  D2 at the refinement's poses. Within each group, the centres, track coefficients, track rms, images and frame weights
  of every job were compared with those of the group's first job, and so were the maps and resolutions of the
  reconstructions. The time is the Polish job's own `seconds`.
- **Timing conditions.** Before each timed run, the driver required that no compute process be on any GPU of the
  machine and that the 1-minute load stay below 3, checked every 10 s for at least 300 s without a break. The first run
  (the chain on one GPU) followed 30 consecutive passing checks over 293 s. An nvidia-smi and load snapshot was taken
  before and after each run. During each run, the GPUs' compute processes were polled every 2 s. A process outside the
  run's own control group (its systemd scope) would have marked the run as disturbed and caused it to be repeated; no
  such process was seen in any run. nvidia-smi answered throughout: utilisation samples of all four GPUs were at most
  3 s apart in every timed run. Each run ran under nice 10 in its own memory scope of 56 GiB without swap, with 32
  OpenMP / MKL threads. As in the protocol, the movies were read once before the first chain run and once before the
  first Polish run. MotionCtf reported a read time of 0.0 s for every movie in every chain run.

## Results

Movie chain, 192 movies (36,581 particles, 61,390 DeepPick picks). GPU use is the mean utilisation over the whole run
step (process start, the three jobs and DeepPick), from samples every 2 s:

| GPUs | Runs | Chain (s) | Median (s) | DeepPick (s) | Mean GPU use (%) | Identical to the first 1-GPU run |
|---|---|---|---|---|---|---|
| 1 | 2 | 327.4, 326.9 | 327.15 | 26.0, 21.4 | 73.6, 78.4 | reference; repeat identical |
| 2 | 1 | 179.1 | 179.1 | 13.1 | 72.1 | all 192 micrographs, defocus values, picks, stacks and DeepPick coordinates |
| 4 | 2 | 135.9, 133.7 | 134.8 | 8.6, 7.9 | 44.2, 47.0 (per GPU 37-50) | all 192 micrographs, defocus values, picks, stacks and DeepPick coordinates |

Polish of 6,169 particles from 24 movies (box 450):

| Frame cache | GPUs | Runs | Seconds | Median (s) | Pass 1 / pass 2 (s) | Zero difference from the 1-GPU job | Reconstruction |
|---|---|---|---|---|---|---|---|
| on | 1 | 2 | 60.7, 60.9 | 60.8 | 28.5 / 28.6, 28.4 / 28.8 | reference; repeat: yes | 2.93 Å (2.909) |
| on | 2 | 1 | 44.1 | 44.1 | 22.2 / 18.1 | yes | 2.93 Å, map cc 1.0000000 |
| on | 4 | 1 | 38.9 | 38.9 | 20.2 / 14.7 | yes | 2.93 Å, map cc 1.0000000 |
| off | 1 | 1 | 56.6 | 56.6 | 21.0 / 32.0 | reference | 2.93 Å (2.909) |
| off | 2 | 1 | 42.4 | 42.4 | 19.2 / 19.3 | yes | 2.93 Å, map cc 1.0000000 |
| off | 4 | 1 | 37.9 | 37.9 | 18.0 / 15.9 | yes | 2.93 Å, map cc 1.0000000 |

"Zero difference" (the bundle's `bit_identical`) means that the centres, track coefficients, track rms, decoded images
and frame weights differed by exactly zero for every particle. The reconstructions of these particles differed from
their group's first reconstruction by up to 1.713e-7 of the map's range and correlated at 1.0000000 to seven decimals.
A likely cause is the order of summation in Reconstruct. The 1-GPU particles with the cache on and with it off were
not identical: track coefficients differed by up to 0.0115 Å, and images by up to 0.74 % of their range (median 0).
The likely reason is that cached movies keep float16 cuts. Both of these maps reached 2.93 Å, with a map correlation
of 0.9999996.

Frame cache under the memory scope: with `cache_gb` -1, Polish takes a third of the memory available to the job.
Untimed probe runs with the same settings logged the budget and each movie's cut size. Under the 56 GiB scope the
budget was 17.9-18.1 GiB, while the frame cuts of all 24 movies would take 56.1 GiB, so the probes on 1, 2 and 4 GPUs
alike cached 7 of the 24 movies (1,813 of 6,169 particles, 29 % of the bytes). The timed cache-on jobs gave particles
with zero difference from the probes', which is consistent with the same movies having been cached. Caching every
movie would require about 168 GiB of memory available to the job, so the cache-on times are not directly comparable
with a measurement in which all movies were cached.

## Deviations from the bundle's protocol

- The runs used one workstation with four equal RTX A6000 GPUs instead of a cluster node, with the gate above before
  each timed run.
- Each run had a 56 GiB memory scope, so the frame cache had room for 7 of the 24 movies in the probes, and the timed
  cache-on runs are consistent with the same plan (above).
- The refinement was built before the chain runs (untimed, on one GPU) instead of between the chain and Polish parts.
  The chain identity checks ran after all timed runs instead of between the two parts. Neither change enters any time.
- The refinement build and an untimed smoke check (16 movies on 2 GPUs, and Polish on 2 GPUs on a working copy of the
  project) ran before the timed arms and shared their compiled-kernel caches. The two 1-GPU chain runs, the first and
  the fourth of the five, differ by 0.5 s.
- The 192 movies and the gain were downloaded from PDBj. Their sizes match the archive's, and the 24 tutorial movies
  and the gain also match the SHA-256 checksums of `celeris.tutorial`.
- 32 OpenMP / MKL threads were used; the bundle used the batch job's slot count of 40-64.
- The disk-read benchmark movie_read_bench.py is not part of this protocol and was not run.
