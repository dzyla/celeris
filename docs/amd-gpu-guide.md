# Running Celeris on AMD GPUs (ROCm)

Celeris was tested on one AMD GPU, an Instinct MI100 (CDNA 1), through the ROCm build of PyTorch; support for AMD
GPUs is best effort, and other AMD GPUs (MI200 / MI300, Radeon) are untested. ROCm's PyTorch answers to the same
`torch.cuda` calls and the same device name (`cuda`) as NVIDIA's, so the code paths are those of NVIDIA GPUs except
where this guide says otherwise. The measurements of sections 3-5 were made at a development version, on one AMD
Instinct MI100 (gfx908, 32 GB HBM2) in a node of a Slurm cluster (ROCm 6.4.4 driver stack, amdgpu 6.12.12) with
PyTorch 2.13.0+rocm7.1 (the `rocm7.1` wheels) and Triton 3.7.1; the NVIDIA comparisons are an RTX 5090 and an RTX PRO
4000 Blackwell with PyTorch 2.11 (CUDA 12.8). The release's own measurements follow.

## At this release

At the 0.4.0 release candidate, on one AMD Instinct MI100 with every setting at its default, the HCN1 refinement of
the GPU benchmark (EMPIAR-10081, 39,352 particles, C4) finished every run without running out of GPU memory, in a
median of 1,331.7 s (22 min) over three timed runs, and reached 3.74 Å; at a development version with the same
defaults it had run out of memory. A refinement of 153,345 β-galactosidase particles (EMPIAR-10204, D2) took 2.9 h
(2.65 Å), 4.6 times the development version's time; about half of it was spent in the two late rescue passes of the
release's Refine3D defaults (record
[gpu-scaling-mi100-rc](../records/benchmarks/gpu-scaling-mi100-rc.md); development version:
[gpu-scaling](../records/benchmarks/gpu-scaling.md)). These times are not a claim of speed parity with NVIDIA GPUs.

## 1. Installation

On Linux the [release installer](install.md) chooses the `rocm7.1` build for supported AMD GPUs and
[tries a compatible architecture](portability.md#small-devices-64-bit-arm-boards-nvidia-jetson-amd-integrated-graphics)
for some integrated GPUs. If the automatically selected build fails its test, the installer offers to install
and test CPU PyTorch. It proceeds automatically with `--yes` or an unvalidated GPU. On Windows with only AMD graphics, it goes straight to the CPU build. The manual Linux installation follows.

PyTorch publishes ROCm wheels per ROCm release. A wheel built for a newer ROCm release than the node's driver stack
works as long as its architecture list contains the GPU (the wheels carry their own ROCm user-space libraries):

```bash
conda create -y -p /path/to/env python=3.12 && conda activate /path/to/env
pip install torch --index-url https://download.pytorch.org/whl/rocm7.1
python -c "import torch; print(torch.__version__, torch.version.hip, torch.cuda.get_arch_list(), torch.cuda.get_device_name(0))"
#   2.13.0+rocm7.1 7.1.52802 [... 'gfx908' ...] AMD Instinct MI100
git clone https://github.com/dzyla/celeris.git && pip install -e celeris
python -c "from celeris import gpu; print(gpu.kind(), gpu.vendor(), gpu.name(0))"   # cuda AMD (ROCm) AMD Instinct MI100
```

On a cluster, set `PIP_CACHE_DIR`, `TMPDIR`, `XDG_CACHE_HOME` and `TRITON_CACHE_DIR` to a scratch file system before
installing and before running jobs: the wheel is ~4 GB, and ROCm's code-object cache (`$XDG_CACHE_HOME/comgr`) grew
to ~550 MB during the test suite. Install and run through the batch system; login nodes are not for computing.

## 2. GPU discovery without nvidia-smi

The job queue, the GPU locks shared by Celeris processes (docs/gpu-locks.md), the dashboard's resource monitor, a
job's run-log line and a cluster lane's node survey list GPUs without starting a GPU context. On AMD machines they
read the amdgpu driver's files (`celeris/amdgpu.py`) instead of nvidia-smi:

- `/sys/class/kfd/kfd/topology/nodes/N/properties`: the GPUs in HIP's device order (`simd_count` > 0), their
  `unique_id` (the GPU's UUID is `GPU-<unique id in hex>`, the value `rocm-smi --showuniqueid` prints and the one
  PyTorch's device UUID spells in ASCII), PCI location, render node and GFX version;
- `/sys/class/drm/renderD<minor>/device/`: VRAM total and used, busy percentage, temperature and power (hwmon);
- `/sys/class/kfd/kfd/proc/<pid>/vram_<gpu_id>`: the VRAM of every process on each GPU, of every user, so the GPU
  locks see programs that are not Celeris.

Celeris does not use rocm-smi, which can report other users' VRAM as "unknown" and give no GPU per process.

Under Slurm a job's cgroup allows it one GPU: the other GPUs' topology files cannot be read ("Operation not
permitted"), and the job sees one GPU, number 0. Visible-device variables are read as HIP reads them:
`ROCR_VISIBLE_DEVICES` selects among the machine's GPUs, then `HIP_VISIBLE_DEVICES` (or `CUDA_VISIBLE_DEVICES` when
HIP's is unset) among those. A job the queue starts on GPU g gets `CUDA_VISIBLE_DEVICES` = `HIP_VISIBLE_DEVICES` = g
and no `ROCR_VISIBLE_DEVICES`. An automated test checks all of this on a copy of a cluster node's files (CPU only).

## 3. What runs, and what differs from NVIDIA

The test files that exercise GPU kernels (splatting, fused-kernel fallbacks, AMD GPU discovery, 2D template matching,
polishing speed, the picking network, preprocessing, FSC, ab initio) were run on the MI100: 109 of 115 tests passed.
The six failures were tolerance- or seed-sensitive tests that also fail for some seeds on NVIDIA GPUs, and one test
that asserts a kernel ROCm skips on purpose (below); none showed a wrong result specific to AMD.

Results that do not depend on the device agree to the printed digits: 2D classification purity 0.957, motion error
0.038 Å, CTF defocus error 150 Å, reconstruction correlation with the truth 0.99873, the Refine3D benchmark's final
resolution 3.99 Å. Ab initio orientation consistency on the MI100 was 0.907, 0.937 and 0.912 in three runs (float
atomics change the summation order from run to run).

Differences in the code paths:

- **Fused insertion kernels.** `celeris/splat.py`'s Triton kernels that add into a 3D grid with float atomics
  (insertion, the per-particle support insertion and the adjoint of slicing) are off on ROCm by default: on the MI100
  they were slower than PyTorch's `index_add_` (box 240: 0.084 against 0.059 ms per image; box 360 with C3: 0.59
  against 0.28 ms; Reconstruct of 4,000 images at box 256: 0.81 against 0.53 s). `CELERIS_SPLAT_SCATTER=1` turns them
  on. The fused scoring of the 3D local search and of the rescue polish is off on ROCm too (PyTorch's matrix products
  instead; section 4); `CELERIS_SPLAT_SCORE=1` turns it on. The other reading kernels (projection, slices) and
  TemplateMatch's correlation kernels run on ROCm (TemplateMatch fast mode on a simulated 2048² micrograph: 0.84 s
  with its kernels, 3.0 s without, the same 115 picks).
- **TF32.** `torch.backends.cuda.matmul.allow_tf32`, which Refine3D's alignment sets on NVIDIA GPUs, has no effect on
  the MI100 (it has no TF32 mode); matrix products stay float32.
- **Half precision.** The picking networks' float16 autocast runs on ROCm as on NVIDIA.
- **FFT sizes.** rocFFT's speed depends on the size's factors differently from cuFFT (2D batches of 64 images: 375²
  0.92 ms against 384² 0.45 ms). TemplateMatch times its correlation grid on the device it runs on (`tm2d.fft_grid`),
  so it adapts.

## 4. Speed

`scripts/device_benchmark.py` and `scripts/backend_hotpaths.py` on simulated data (times per call or per run after a
warm-up; MI100 with every change in this guide):

| stage | MI100 | RTX 5090 | RTX PRO 4000 |
|---|---|---|---|
| float32 matrix product (TFLOP/s) | 36.4 | 38.8 | 6.3 |
| 2D FFT batch / 3D FFT (ms) | 2.4 / 2.2 | 1.1 / 0.5 | 7.6 / 4.2 |
| 3D projection / insertion (ms) | 30 / 60 | 1.4 / 4.5 | 20 / 37 |
| 2D classification (s) | 6.5-8.4 | 0.87 | 6.2 |
| TemplateMatch fast mode, 2048^2 (s) | 0.83 | 0.12 | 0.24 |
| Reconstruct, 4,000 images at box 256 (s) | 0.52 | 0.09-0.11 | 0.50 |
| Refine3D, 4,000 images at box 256, 3 iterations (s each) | 6.4-6.9, 13.6-13.9, 18.6-19.1 | 1.9, 3.2, 3.7 | 2.8, 7.3, 10.5 |

Ab initio and motion correction / CTF fit were run on the MI100 and the RTX 5090 only: ab initio 32-40 s and 14.4 s,
motion correction / CTF fit 0.30 / 0.70 s and 0.13 / 0.13 s.

What Celeris does differently on ROCm (NVIDIA GPUs keep the paths described elsewhere):

- **rocFFT's kernel cache.** rocFFT compiles its kernels when a process first uses a transform size, and without a
  cache file every job compiles them again: the first 256^3 real FFT of a process took 5.9-11.4 s (cuFFT on the RTX
  5090: 54 ms), and the Refine3D benchmark spent most of its time there. Celeris sets `ROCFFT_RTC_CACHE_PATH` to
  `$XDG_CACHE_HOME/celeris/rocfft_kernel_cache.db` (`~/.cache/...` without it) unless it is set. With the cache, a second
  process's first 256^3 FFT takes 178 ms and the Refine3D benchmark 33-40 s instead of 108 s, at the same resolution.
- **Shell sums.** Float atomics into few bins serialise on the MI100: `index_add_` of 8.5 million values into 129
  FSC shells took 676 ms (spread over 1,024 copies of the bins: 0.77 ms). `gpu.bin_add` spreads them on CUDA devices;
  the corrected masked FSC at 256^3 then takes 0.12 s instead of 11.2 s (RTX 5090: 42 instead of 50 ms), maximum
  difference from the CPU 1.5e-6.
- **Long products in float64.** rocBLAS ran the CTF fit's normal equations ((24 x 60,000) @ (60,000 x 25)) as one
  tile: `estimate_ctf` took 6.8 s, 95 % of it there. `gpu.long_mm` splits K into a batched product on ROCm (0.70 s,
  the same defocus, astigmatism angle and fit resolution); on the RTX 5090 that form was 6 times slower, so CUDA keeps
  the plain product.
- **Scoring by matrix products.** The fused score kernel (`splat.score`) was the largest GPU cost of the Refine3D
  benchmark on the MI100 (76 % of the GPU time in a profile). With PyTorch's scoring path instead, the benchmark took
  63-68 s against 93-101 s, iterations 6.4-6.9 / 13.6-13.9 / 18.6-19.1 s against 8.9 / 17.3 / 22.8 s, the same
  3.99 Å (two runs each, warm FFT cache, one node). NVIDIA keeps the fused kernel. This path makes the projections of
  each candidate's 27 neighbouring orientations, in blocks of candidates that fit in a fifth of the free GPU memory,
  and reduces each block with two float32 matrix products. Without the blocks, Refine3D from a start map (C4, 3.7 Å)
  asks for 9.2 GiB in one allocation on the MI100 and stops with an out-of-memory error. With them, the same
  refinement on an NVIDIA RTX PRO 4000 forced onto this path (`CELERIS_SPLAT_SCORE=0`, `CELERIS_VRAM_GB=11`) finished
  at 3.70 Å with a peak of 5.5 GiB reserved. The MI100 timings above were measured without the blocks.
- **The fused score kernel's width** (when turned on). Triton counts AMD warps as 64-lane wavefronts, so the default
  4 warps ran 256 threads on the kernel's 128-wide blocks. Two warps (`splat.score_warps`): 147 ms instead of 264 ms for 256
  particles x 27 orientations at box 256, the same scores bit for bit; NVIDIA keeps 4 (2 were slower on the RTX 5090).
- **Fused insertion kernels off** (section 3).

## 5. Known gaps

- The 3D projection and scoring kernels read a padded volume (box 256: 512^3 voxels) at scattered points and are 20-40
  times slower on the MI100 than on the RTX 5090 (projection 30 against 1.4 ms; the score kernel 147 against 6.9 ms).
  The MI100 has 8 MB of L2 cache, the RTX 5090 96 MB; a gather order that keeps the reads local is not implemented.
  Refine3D's E-step and its rescue search are bound by the projections; Refine3D is 5-6 times slower per iteration
  than on the RTX 5090.
- Timings varied between cluster nodes: the same Refine3D benchmark with a warm FFT cache took 33-40 s with setup on one
  node and 93-101 s on another (first process of a job slowest); compare arms within one job.
- Only the MI100 (CDNA 1) was tested. MI200 / MI300 (CDNA 2 / 3) and Radeon
  GPUs (RDNA, 32-lane wavefronts) were not; `gpu.warp_size` keeps 4 score warps on 32-lane GPUs.
- Multi-GPU runs, the dashboard's queue on an AMD workstation with several GPUs, and the remaining test files (CPU and
  orchestration suites, run in CI) were not run on AMD hardware.
- The other few-bin `index_add_` sites (regularisation shell sums in `abinitio`, a few in `preprocess`) keep the
  plain sum: they did not show in the profiles.
