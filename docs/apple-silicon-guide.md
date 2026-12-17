# Running Celeris on Apple Silicon (macOS, Metal / MPS)

Celeris runs on Macs with Apple M-series processors through PyTorch's Metal backend (`mps`). This guide describes the
installation, the settings that matter on macOS, what runs on the Apple GPU, its speed compared with NVIDIA GPUs, and
the time of a complete processing run. The measurements were made on a MacBook Pro with an Apple M4 Pro (14-core CPU,
24 GB unified memory), macOS 26.5, Python 3.12 and PyTorch 2.15.

## 1. Installation

macOS ships no Python suitable for Celeris and, without the Xcode command-line tools, no `git`. The steps below need
neither the tools nor administrator rights.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh          # uv: Python and package manager, installed in ~/.local/bin
export PATH="$HOME/.local/bin:$PATH"
uv python install 3.12
uv venv ~/celeris-env --python 3.12 --seed && . ~/celeris-env/bin/activate   # --seed: pip, which updates use
curl -L https://github.com/dzyla/celeris/archive/refs/heads/main.tar.gz | tar xz   # or: git clone (needs Xcode tools)
cd celeris-main
uv pip install torch                                     # the macOS wheel includes the Metal (MPS) backend
uv pip install -e .                                      # includes the TIFF / EER readers (tifffile, imagecodecs)
python -c "from celeris import gpu; print(gpu.kind(), gpu.name())"   # mps Apple M4 Pro (Apple MPS)
```

The PyTorch version decides whether the Apple GPU is used. PyTorch 2.15 runs Metal from macOS 15 on, and 2.12 - 2.14
from macOS 14 on; 2.11.0 is the newest release for macOS 11 - 13, and its Metal also needs macOS 14. The installer
(install.command) therefore installs PyTorch 2.15 on macOS 15 and later, 2.14.1 on macOS 14, and on older macOS
versions 2.11.0 in CPU mode. With the manual steps above, install `torch==2.14.1` on macOS 14.

`CELERIS_DEVICE=mps` or `cpu` chooses the device explicitly; without it Celeris uses the Apple GPU when PyTorch reports
it.

## 2. What runs on the Apple GPU

The job types run on MPS (test status below). Operations that Metal does not provide are handled as follows:

- **float64.** Metal has no 64-bit floating point. Sums over Fourier shells (FSC, regularisation, noise and scale
  estimates) are accumulated in float32 on the GPU (`gpu.wide`; relative error ~1e-5 at ~1e5 elements per shell).
  Small precision-critical steps that the code solves in float64 on other GPUs (least-squares fits of the optics, the
  CTF normal equations, rotation-matrix conversions, eigen-decompositions) run in float64 on the CPU (`gpu.exact`).
- **Adaptive pooling** with sizes the input does not divide runs on the CPU (`gpu.adaptive_avg_pool`).
- **QR factorisations** of more than 32,768 rows run on the CPU (`gpu.qr`): MPS stops the process on them.
- **No side streams, no fused insertion kernel.** Work queued on a second MPS stream read back unfinished in PyTorch
  2.15, so the particle loader does not overlap transfers with computation on MPS. The Triton insertion kernel used
  on NVIDIA GPUs is CUDA only; 3D back-projection uses the PyTorch path.
- **One GPU.** A Mac has a single GPU; settings that select several GPUs have no effect.
- **GPU watchdog.** Celeris limits 3D refinement batches to keep the display responsive and, if macOS stops a long
  operation, retries the search with smaller batches or computes the FSC report on the CPU.

Test status (M4 Pro, MPS): the test files pass except those that need `git`, `/proc` or 4 KB memory pages (macOS, not
the GPU), and one helical refinement test whose filament-polarity check (95 % of segments) read 92.5 % on MPS while
its map passed the FSC check.

On the M5 Pro with MPS, two helical-refinement tests fail for starting poses outside the priors. The template-match
omit test gives an R density of 0.0078 against a limit of 0.0072. The [benchmark record](../records/benchmarks/apple-m5-pro.md)
also lists macOS failures related to `/proc`, process identity and memory page size, and one browser test failure.

## 3. Speed

The same synthetic work (`scripts/device_benchmark.py`), each stage with its known answer; times are the second of two
runs where the first pays one-time start-up costs. The M5 Pro and RTX A4500 columns were measured with the same script
at the same commit as the M4 Pro columns, the second of two runs: the M5 Pro in a MacBook Pro (18-core CPU, 20-core GPU,
48 GB, macOS 26.6.2, PyTorch 2.15.0, on AC power), the RTX A4500 in a Linux workstation with a 64-core Threadripper
3990X (PyTorch 2.14.1, CUDA 13.0 build, the GPU otherwise idle)
([record](../records/benchmarks/apple-m5-pro.md)).

| stage | RTX 5090 | RTX PRO 4000 Blackwell | RTX A4500 | M4 Pro GPU | M5 Pro GPU | M4 Pro CPU | M5 Pro CPU | 16-core Threadripper CPU |
|---|---|---|---|---|---|---|---|---|
| 2D classification, 12,000 particles, K 20, 15 iterations | 0.9 s | 6.2 s | 3.0 s | 14.3 s | 13.5 s | 39.8 s | 35.8 s | 39.6 s |
| complex matrix product, 4096 x 1024 x 2048 | 38.8 TFLOP/s | 6.3 TFLOP/s | 14.2 TFLOP/s | 6.2 TFLOP/s | 6.9 TFLOP/s | 2.0 TFLOP/s | 1.6 TFLOP/s | 1.2 TFLOP/s |
| 2D FFT, 2048 images of 128² | 1.1 ms | 7.6 ms | 2.9 ms | 8.5 ms | 7.7 ms | 121 ms | 86 ms | 76 ms |
| 3D FFT, 256³ | 0.5 ms | 4.2 ms | 2.7 ms | 5.3 ms | 5.2 ms | 93 ms | 71 ms | 29 ms |
| 3D projection, 2,000 views of a 128³ map | 1.4 ms | 20 ms | 22 ms | 40 ms | 32 ms | 924 ms | 826 ms | 2,044 ms |
| 3D insertion of 2,000 views | 4.7 ms | 37 ms | 88 ms | 179 ms | 156 ms | 756 ms | 743 ms | 1,983 ms |
| motion correction, 40 frames of 2048², 5 x 5 patches | 0.11 s | - | 0.33 s | 0.90 s | 0.79 s | - | 3.66 s | - |
| CTF fit, 2048² micrograph | 0.12 s | - | 0.33 s | 0.89 s | 0.76 s | - | 0.71 s | - |

The results agree between devices: 2D class purity 0.961 (M4 Pro GPU) and 0.963 (M5 Pro GPU) against 0.964 - 0.966
(NVIDIA), frame-shift error 0.038 Å and defocus error 150 Å on every device, map correlation with the true object
0.9988 (M4 Pro and M5 Pro GPUs) against 0.9987 (NVIDIA).

For 2D work the M4 Pro GPU is 2 - 3 times slower than an RTX PRO 4000 and ~15 times slower than an RTX 5090, in line
with memory bandwidth (273 GB/s against 672 and 1,792 GB/s): the 2D engine is bandwidth-bound and no single operation
dominates. 3D insertion is the weakest point (~40 times slower than an RTX 5090): it is a scatter-add, and every
scatter variant on MPS, including a hand-written Metal atomic kernel, runs at ~1.2 billion updates per second.

The M5 Pro GPU takes 2 - 20 % less time than the M4 Pro GPU per stage: 5 % less for 2D classification (13.5 s against
14.3 s; its first run took 14.5 s), 10 - 15 % less for the 2D FFT, motion correction and CTF fit, 20 % less for 3D
projection and 13 % less for 3D insertion. An RTX A4500 takes 1.5 - 4.5 times less time than the M5 Pro GPU: 4.5
times for 2D classification, 1.5 times for 3D projection and 1.8 times for 3D insertion. On the CPU, 2D classification takes 10 % less time and the FFTs 24 - 29 % less; the complex matrix product
is slower (1.6 against 2.0 TFLOP/s; PyTorch used 6 threads on the M5 Pro).

### End to end: the beta-galactosidase tutorial

The tutorial data set (24 movies of beta-galactosidase from the RELION 3.0 tutorial, 0.885 Å/px, 200 kV;
docs/guide-tutorial.md) was processed on the M4 Pro GPU with the tutorial's job chain and default settings, then
docked with the deposited model (PDB 6CVM) and refined against the map. The dashboard ran on the Mac; each job ran
alone. Resolutions are the corrected masked FSC at 0.143.

| job | time on the M4 Pro | result | time on the M5 Pro | result |
|---|---|---|---|---|
| Motion correction and CTF, picking, extraction (one chain) | 140 s | 4,645 particles, box 450 px | 149 s | 6,268 particles, box 450 px |
| 2D classification, K 50 | 161 s | 3,850 particles in the selected classes | 275 s | 25 classes; 4,921 particles in the 15 classes chosen by the automatic selection |
| Ab initio from the classes, D2 | 75 s | 6.35 Å | 355 s | 5.77 Å |
| 3D refinement, D2 | 517 s | 3.16 Å, 3,831 particles | 818 s | 2.93 Å, 4,915 particles |
| Sharpening (CPU) | 158 s | B −50.8 Å² | 37 s | B −58.9 Å² |
| Fit model into map, 6CVM, global search with copies auto | 580 s | one copy, CC_mask 0.795 (in the mirrored map: the map's hand is arbitrary) | 229 s | one copy, CC_mask 0.844 (in the map's own hand) |
| Refine model in map, 37,062 atoms | 774 s | CC_mask 0.80 → 0.89, Q-score 0.56 → 0.58, Ramachandran favoured 99.2 %, outliers 0 %, heavy-atom contacts 0 (the count reported at the time; not MolProbity's clashscore, not measured again), backbone rmsd bonds 0.006 Å / angles 1.06° | 79 s | CC_mask 0.84 → 0.91, Q-score 0.61, Ramachandran favoured 98.6 %, outliers 0 %, rmsd bonds 0.006 Å / angles 1.18° |

Movies to sharpened map took 17.5 minutes of computing on the M4 Pro (measured before the release defaults, whose
Refine3D takes about 1.6-2.1 times as long). The 3D refinement accounts for half of the Mac's time, consistent with the slow 3D insertion above. The two
model jobs together took 22 minutes.

The M5 Pro run used a later version of Celeris, driven through the Python API, each job alone, the classes
chosen by the automatic selection (the dashboard's *Automatic* button) instead of by eye. That version picked
6,268 particles where the M4 Pro run's picked 4,645, and its jobs differ from those of the M4 Pro run, so the two columns
compare runs of the tutorial, not the two machines; section 3 compares the machines.
Movies to sharpened map took 27.2 minutes of computing on the M5 Pro, the two model jobs 5.1 minutes
([record](../records/benchmarks/apple-m5-pro.md)).

## 4. Settings that matter on macOS

- **Memory.** The GPU shares the Mac's memory with every other program. Celeris sizes its GPU work from the free memory
  at the start of a job (`engine.gpu_free`; macOS's free, inactive and speculative pages) less 10 % of the total, and
  sets that as the job's hard limit. With a browser and an editor open, a 24 GB Mac gave a job ~8.5 GB. Quit
  memory-heavy programs before a 3D job. `CELERIS_VRAM_GB` lowers the limit further.
- **The GPU's share of memory.** macOS allows the GPU at most `recommendedMaxWorkingSetSize` (~74 % of the memory; 17.8
  GB on 24 GB). On Macs with much memory it can be raised until the next restart with
  `sudo sysctl iogpu.wired_limit_mb=<MB>`; Celeris never asks for more than the free memory anyway.
- **Sleep.** Long jobs stop when the Mac sleeps. Keep it awake for the duration of a job with
  `caffeinate -imsu <command>` (or `caffeinate -imsu -t <seconds>` in a second terminal), or, on AC power,
  `sudo pmset -c sleep 0`.
- **Power.** Run on AC power with *High Power* energy mode (System Settings > Battery) on MacBook Pro models; on battery
  or in Low Power mode the GPU runs at lower clocks.
- **Open files.** The default limit of a macOS shell is 256 open files; particle stacks and reader threads can exceed
  it. Raise it in the shell that starts Celeris: `ulimit -n 10240`.
- **The dashboard.** `celeris-web --port 8765` runs as on Linux. The GPU ledger and the queue treat the Mac's GPU as one
  device; nvidia-smi based features (other programs' GPU use, MIG) report nothing.
