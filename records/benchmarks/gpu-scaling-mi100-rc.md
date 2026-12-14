# The gpu-scaling jobs on the AMD Instinct MI100 at the 0.4.0 release candidate

The question: do the seven jobs of the record gpu-scaling run on an AMD Instinct MI100 with the Refine3D defaults of
the release (late rescue passes, a soft final iteration), and how long do they take there? With these defaults, at a
development version, the HCN1 refinement (refine_A) had run out of GPU memory on the MI100 in all four attempts (record
gpu-scaling, section "refine_A at the main branch").

## Set-up

- Code: commit d69c56e0b (the release candidate's refinement code); the harness `scripts/gpu_scaling_bench.py` of
  that commit; the bundle, jobs, settings and seeds of the record gpu-scaling. The bundle was staged to the node's
  local disk and checked against its SHA-256 manifest before each series.
- Software: Python 3.12.16, PyTorch 2.13.0+rocm7.1 (HIP 7.1.52802, the `rocm7.1` wheels the AMD GPU guide installs),
  Triton 3.7.1; amdgpu driver 6.12.12. Every setting at its default.
- Machine: one AMD Instinct MI100 (gfx908, 32 GB HBM2, 290 W) per series, in a cluster's MI100 nodes (2 x AMD EPYC 7543,
  three MI100 per node). Each series held one GPU, 16 cores and 78 GB of host memory of a node shared with other jobs
  (the development version's MI100 series held a whole node). Every job saw a host-memory budget of 64 GB, as on every
  set-up of the record gpu-scaling.
- Passes: a warm-up run (not counted) and three timed runs per job, as in the record gpu-scaling; times are the jobs'
  own start to finish. Deviation for refine_C: below.

## Results

| job | release candidate (s): r1 / r2 / r3 | median | development version (s) | ratio | output, release candidate | output, development version | peak reserved |
|---|---|--:|--:|--:|---|---|--:|
| class2d_A | 109.9 / 119.2 / 106.1 | 109.9 | 94.5 | 1.16 | 50 classes | - | 5.0 GiB |
| class2d_B | 34.1 / 33.4 / 36.6 | 34.1 | 22.9 | 1.49 | 17 classes | - | 2.6 GiB |
| initmodel_B | 125.4 / 127.8 / 128.3 | 127.8 | 93.8 | 1.36 | 5.69 A | 5.79 A | 10.7 GiB |
| refine_A (39,352 HCN1, C4) | 1,391.8 / 1,331.7 / 1,252.9 | 1,331.7 | 737.8 | 1.80 | 3.74 A (3.701-3.706) | 3.78 A (3.761) | 11.0 GiB |
| refine_C (153,345 beta-galactosidase, D2) | 10,420.0 / 10,303.1 / 10,554.9 (three series, below) | 10,420.0 | 2,280.6 | 4.57 | 2.65 A (2.651-2.652) | 2.673 A (2.664) | 11.7 GiB |
| class3d_D | 314.1 / 298.4 / 297.3 | 298.4 | 338.5 | 0.88 | adjusted Rand index 0.8158 | 0.8087 | 7.7 GiB |
| motionctf_E | 133.2 / 119.0 / 125.1 | 125.1 | 92.7 | 1.35 | 24 micrographs | - | 3.7 GiB |

Development version: commit 673eec85 on one MI100 (record gpu-scaling). Resolution: the job's corrected masked FSC
0.143, the interpolated crossing in brackets. Peak reserved: PyTorch's peak reserved GPU memory in the job's process (of
32 GB). Every timed run passed the harness's rule for a clean run; the warm-ups of refine_C took 10,400.5-10,608.4 s; the warm-up of class2d_A did not (other runnable tasks
on the shared node) and is not counted.

- No job exceeded the GPU's memory. refine_A, which had failed at a development version with the release's defaults,
  finished every run with at most 11.0 GiB reserved.
- refine_A took 1.80 times its time at the development version, within the 1.57-2.37 times that seven other set-ups
  showed for the same change of defaults (record gpu-scaling), and reached 3.74 A on every run.
- refine_C took 10,420.0 s (2.89 h; median of three runs, 10,303-10,555 s), 4.57 times the development version's median
  (2,280.6 s), and reached 2.65 A on every run (development version: 2.673 A).

## Where refine_C's time goes: the late rescue passes

A Refine3D from a map alone runs two late rescue passes (at iterations 5 and 7). The job's run log gives the time of
each stage of a pass: a wide search at 12 A over all orientations, the polish of the best candidates at 6 A, the fine
scoring at the current resolution, and the adoption of the found poses.

| run | pass | total (s) | wide search | polish (6 A) | fine | adoption | box of the polish / of the wide search (px) |
|---|---|--:|--:|--:|--:|--:|---|
| refine_C, warm-up | iteration 5 (5.0 A) | 1,929.5 | 196 | 1,312 | 313 | 108 | 166 / 76 |
| refine_C, warm-up | iteration 7 (2.7 A) | 3,542.1 | 220 | 1,598 | 1,284 | 440 | 298 / 76 |
| refine_A, r2 | iteration 5 | 96.6 | 31 | 46 | 14 | 6 | 118 / 64 |
| refine_A, r2 | iteration 7 | 241.6 | 25 | 113 | 78 | 26 | 168 / 64 |

The two passes took 5,472 s of the 10,607-s warm-up run of refine_C. The wide search is a small part; most of the time is
the polish and the fine scoring, which score every particle's candidate poses on the refinement's own box. The polish
scores at 6 A, which needs a box of 2 ceil(box / 6 A) + 8 = 141 px for this set, but runs on the box chosen for the
current resolution (166 and 298 px); the wide search already runs on a box of its own (76 px). Per particle, the polish
took about 8.6 ms at 166 px (refine_C) and 1.2 ms at 118 px (refine_A).

On ROCm, the poses are scored by PyTorch operations (projections of the map, then batched matrix products) rather than
by the fused scoring kernel that NVIDIA GPUs use. Running refine_A once with the fused kernel forced on the MI100
(`CELERIS_SPLAT_SCORE=1`) did not shorten the passes (154.8 s at a 130-px polish box and 287.3 s at 172 px, against 96.6 s
and 241.6 s above) and gave the same map (3.74 A); the scoring path is therefore not the cause of the added time.

## Deviations

- One MI100 per series on nodes shared with other jobs, where the development version's series held a whole node.
- refine_C: three series on three MI100s, run in parallel to finish sooner: one with a warm-up and three timed runs, two
  with a warm-up and one timed run; the median is that of the first three timed runs (the first series' first run and
  the other two series' runs), after which the first series was stopped.

Data: `records/data/gpu-scaling-mi100-rc.json` (every row of every series, with the GPU's use during each run).
