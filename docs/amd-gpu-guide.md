# Running Celeris on AMD GPUs (ROCm)

Celeris was tested on one AMD GPU, an Instinct MI100 (CDNA 1), through the ROCm build of PyTorch; support for AMD
GPUs is best effort, and other AMD GPUs (MI200 / MI300, Radeon) are untested. ROCm's PyTorch answers to the same
`torch.cuda` calls and the same device name (`cuda`) as NVIDIA's, so the code paths are those of NVIDIA GPUs except
where this guide says otherwise. The measurements of sections 3-5 were made on one AMD
Instinct MI100 (gfx908, 32 GB HBM2) in a node of a Slurm cluster (ROCm 6.4.4 driver stack, amdgpu 6.12.12) with
PyTorch 2.13.0+rocm7.1 (the `rocm7.1` wheels) and Triton 3.7.1; the NVIDIA comparisons are an RTX 5090 and an RTX PRO
4000 Blackwell with PyTorch 2.11 (CUDA 12.8). The release's own measurements follow.

## At this release

On one AMD Instinct MI100 with PyTorch's ROCm build and every setting at its default, the HCN1 refinement of the GPU
benchmark (EMPIAR-10081, 39,352 particles, C4) took a median of 1,473.4 s (24.6 min) over three timed runs, and a
refinement of 153,345 β-galactosidase particles (EMPIAR-10204, D2) took 10,253.1 s (171 min) and reached 2.65 Å, as on
every other set-up (the Celeris 0.4.4 manuscript, Supplementary Note 7; data
[gpu-scaling-2026-12.json](../records/data/gpu-scaling-2026-12.json), record
[gpu-scaling-mi100-rc.md](../records/benchmarks/gpu-scaling-mi100-rc.md)). On the same six jobs the MI100 took 4.7 to 17.3
times as long as one RTX 5090 (Refine3D of the 153,345 particles 17.3 times; motion correction with CTF estimation 14.7
times, which depends mostly on the host). These times are not a claim of speed parity with NVIDIA GPUs.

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
installing and before running jobs: the wheel is about 4 GB, and ROCm's code-object cache (`$XDG_CACHE_HOME/comgr`)
grows by hundreds of MB. Install and run through the batch system; login nodes are not for computing.

## 2. GPU discovery without nvidia-smi

The job queue, the GPU locks shared by Celeris processes (docs/gpu-locks.md), the dashboard's resource monitor, a
job's run-log line and a cluster lane's node survey list GPUs without starting a GPU context. On AMD machines they
read the amdgpu driver's files (`celeris/amdgpu.py`) instead of nvidia-smi. The dashboard's resource monitor lists them
there next to any NVIDIA and Intel GPU of the same machine, each row tagged with its vendor:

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
polishing speed, the picking network, preprocessing, FSC, ab initio) were run on the MI100. The few failures were
tolerance- or seed-sensitive tests that also fail for some seeds on NVIDIA GPUs, and one test that asserts a kernel
ROCm skips on purpose (below); none showed a wrong result specific to AMD.

Results of the device benchmark on simulated data that do not depend on the device (2D classification purity, motion
and defocus errors, reconstruction correlation with the truth, the final resolution of a Refine3D benchmark) agreed
with those on NVIDIA GPUs. Ab initio results vary slightly from run to run, because float atomics change the summation
order.

Differences in the code paths:

- **Fused insertion kernels.** `celeris/splat.py`'s Triton kernels that add into a 3D grid with float atomics
  (insertion, the per-particle support insertion and the adjoint of slicing) are off on ROCm by default: on the MI100
  they were slower than PyTorch's `index_add_`. `CELERIS_SPLAT_SCATTER=1` turns them on. The fused scoring of the 3D local search and of the rescue polish is off on ROCm too (PyTorch's matrix products
  instead; section 4); `CELERIS_SPLAT_SCORE=1` turns it on. On an MI100 with both switches on, test_splat passes and the jobs give the same resolutions, but the jobs are not
  faster. The other reading kernels (projection, slices) and TemplateMatch's correlation kernels run on ROCm, where they
  are faster than the PyTorch path and give the same picks.
- **TF32.** `torch.backends.cuda.matmul.allow_tf32`, which Refine3D's alignment sets on NVIDIA GPUs, has no effect on
  the MI100 (it has no TF32 mode); matrix products stay float32.
- **Half precision.** The picking networks' float16 autocast runs on ROCm as on NVIDIA.
- **FFT sizes.** rocFFT's speed depends on the size's factors differently from cuFFT. TemplateMatch times its correlation grid on the device it runs on (`tm2d.fft_grid`),
  so it adapts.

## 4. Speed

The measured job times are those of section "At this release". `scripts/device_benchmark.py` and
`scripts/backend_hotpaths.py` time single stages on simulated data on any device; their results on the MI100 were used
to choose the code paths below and are not kept as a record.

What Celeris does differently on ROCm (NVIDIA GPUs keep the paths described elsewhere):

- **rocFFT's kernel cache.** rocFFT compiles its kernels when a process first uses a transform size, and without a
  cache file every job compiles them again: the first 256^3 real FFT of a process took seconds instead of the tens of
  milliseconds of cuFFT, and a short Refine3D benchmark spent most of its time there. Celeris sets `ROCFFT_RTC_CACHE_PATH` to
  `$XDG_CACHE_HOME/celeris/rocfft_kernel_cache.db` (`~/.cache/...` without it) unless it is set. With the cache, a second
  process does not compile them again.
- **Shell sums.** Float atomics into few bins serialise on the MI100. `gpu.bin_add` spreads them over many copies of
  the bins on CUDA devices, which makes the corrected masked FSC much faster there and agrees with the CPU sum to
  rounding.
- **Long products in float64.** rocBLAS ran the CTF fit's normal equations ((24 x 60,000) @ (60,000 x 25)) as one
  tile, which dominated `estimate_ctf`. `gpu.long_mm` splits K into a batched product on ROCm (the same defocus,
  astigmatism angle and fit resolution); on the RTX 5090 that form was slower, so CUDA keeps the plain product.
- **Scoring by matrix products.** The fused score kernel (`splat.score`) was the largest GPU cost of a Refine3D
  benchmark on the MI100. PyTorch's scoring path was faster there at the same resolution, so ROCm uses it; NVIDIA keeps
  the fused kernel. This path makes the projections of
  each candidate's 27 neighbouring orientations, in blocks of candidates that fit in a fifth of the free GPU memory,
  and reduces each block with two float32 matrix products. Without the blocks, a Refine3D from a start map (C4)
  asked for more memory in one allocation than the MI100 could give and stopped with an out-of-memory error; with them,
  the same refinement finished.
- **The fused score kernel's width** (when turned on). Triton counts AMD warps as 64-lane wavefronts, so the default
  4 warps ran 256 threads on the kernel's 128-wide blocks. Two warps (`splat.score_warps`) are faster there and give the
  same scores bit for bit; NVIDIA keeps 4 (2 were slower on the RTX 5090).
- **Fused insertion kernels off** (section 3).

## 5. Known gaps

- The 3D projection and scoring kernels read a padded volume (box 256: 512^3 voxels) at scattered points and are much
  slower on the MI100 than on the RTX 5090. The MI100 has 8 MB of L2 cache, the RTX 5090 96 MB; a gather order that
  keeps the reads local is not implemented. Refine3D's E-step and its rescue search are bound by the projections;
  the Refine3D jobs of section "At this release" took 14.6 and 17.3 times as long as on the RTX 5090.
- Timings varied between cluster nodes, and the first process of a job was the slowest; compare arms within one job.
- Only the MI100 (CDNA 1) was tested. MI200 / MI300 (CDNA 2 / 3) and Radeon
  GPUs (RDNA, 32-lane wavefronts) were not; `gpu.warp_size` keeps 4 score warps on 32-lane GPUs.
- Multi-GPU runs, the dashboard's queue on an AMD workstation with several GPUs, and the remaining test files (CPU and
  orchestration suites, run in CI) were not run on AMD hardware.
- The other few-bin `index_add_` sites (regularisation shell sums in `abinitio`, a few in `preprocess`) keep the
  plain sum: they did not show in the profiles.
