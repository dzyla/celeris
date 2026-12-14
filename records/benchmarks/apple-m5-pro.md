# Apple M5 Pro (macOS, Metal): installation, test suites and speed against the M4 Pro

The question: how Celeris installs, passes its tests and performs on a MacBook Pro with an Apple M5 Pro, measured with
the protocols used for the M4 Pro (docs/apple-silicon-guide.md, records/benchmarks/macos-rc.md), so that the two
machines can be compared directly. An RTX A4500 was measured with the same script for comparison with a workstation GPU.

## Machines

| | Apple M5 Pro | NVIDIA RTX A4500 |
|---|---|---|
| Computer | MacBook Pro: 18-core CPU (6 + 12 cores), 20-core GPU, 48 GB unified memory | Linux workstation: AMD Ryzen Threadripper 3990X (64 cores), RTX A4500 (20 GB) |
| System | macOS 26.6.2 | Linux 6.8 (glibc 2.35) |
| Python, PyTorch | 3.12.16, 2.15.0 (default PyPI build, Metal) | 3.12.9, 2.14.1 (CUDA 13.0 build) |
| Conditions | AC adapter, battery full, energy mode Automatic; `pmset -g therm` reported no thermal or performance warning before or after any run; load average below 2.6 at every start | the GPU otherwise idle |

## Installation

The steps of the Apple Silicon guide, section 1, with uv 0.13.15 (Python 3.12.16 downloaded by uv), `uv pip install
torch` (2.15.0) and `uv pip install -e .`: installed without error; `celeris doctor` found "Apple M5 Pro (Apple MPS),
48.0 GB" and its GPU test passed in 0.27 s. Every folder (the environment, caches, configuration, temporary files) was
kept inside one test folder, removed afterwards.

## Speed: the synthetic stages

Protocol: `scripts/device_benchmark.py` with its default arguments (the CPU run with `--skip abinitio`), at commit
2d6cc1623, the commit of the M4 Pro columns of the Apple Silicon guide, run twice on each device; the guide's table takes
the second run (the M5 Pro CPU was run once). Kernels are the median of 5 repeats after one warm-up; the 2D
classification is the second of two runs within one invocation. Every value of every run is in
`records/data/device-benchmark-apple-m5-pro.json`; the M4 Pro values are those of the guide.

| stage | RTX A4500 | M4 Pro GPU | M5 Pro GPU | M5 / M4 time | M4 Pro CPU | M5 Pro CPU |
|---|---|---|---|---|---|---|
| 2D classification, 12,000 synthetic particles, K 20, 15 iterations | 3.0 s | 14.3 s | 13.5 s | 0.95 | 39.8 s | 35.8 s |
| complex matrix product, 4096 x 1024 x 2048 | 14.2 TFLOP/s | 6.2 TFLOP/s | 6.9 TFLOP/s | 0.89 | 2.0 TFLOP/s | 1.6 TFLOP/s |
| 2D FFT, 2048 images of 128² | 2.9 ms | 8.5 ms | 7.7 ms | 0.91 | 121 ms | 86 ms |
| 3D FFT, 256³ | 2.7 ms | 5.3 ms | 5.2 ms | 0.98 | 93 ms | 71 ms |
| 3D projection, 2,000 views of a 128³ map | 22 ms | 40 ms | 32 ms | 0.80 | 924 ms | 826 ms |
| 3D insertion of 2,000 views | 88 ms | 179 ms | 156 ms | 0.87 | 756 ms | 743 ms |
| motion correction, 40 frames of 2048², 5 x 5 patches | 0.33 s | 0.90 s | 0.79 s | 0.88 | - | 3.66 s |
| CTF fit, 2048² micrograph | 0.33 s | 0.89 s | 0.76 s | 0.85 | - | 0.71 s |

(M5 / M4 time: the M5 Pro GPU's time divided by the M4 Pro GPU's; for the matrix product the inverse ratio of the rates.)

The M5 Pro GPU takes 2 - 20 % less time than the M4 Pro GPU per stage. The first M5 Pro run took 14.5 s for the 2D
classification (the second 13.5 s); the other stages of the two runs differ by 3 % or less. On the CPU the M5 Pro is
faster for the 2D classification (10 % less time) and the FFTs (24 - 29 % less) and slower for the complex matrix
product (1.6 against 2.0 TFLOP/s; PyTorch used 6 threads). The RTX A4500 takes 1.5 - 4.5 times less time than the M5
Pro GPU: 4.5 times for the 2D classification, 2.1 times for the matrix product, 1.5 times for 3D projection and 1.8
times for 3D insertion.

The results agree between the devices: 2D class purity 0.963 (M5 Pro GPU), 0.965 (M5 Pro CPU) and 0.964 (RTX A4500),
against 0.961 on the M4 Pro GPU; frame-shift error 0.038 Å and defocus error 150 Å on each; map correlation with the
true object 0.9988 (M5 Pro) and 0.9987 (RTX A4500). The ab initio stage (not in the guide's table) recovered the
orientations with a consistency of 0.915 - 0.917 on the M5 Pro GPU in 17 - 18 s.

With the code of 2026-12-12 (merge branch at b9b8a0130) the M5 Pro GPU stages took the same time within 5 % (2D
classification 13.7 s, purity 0.958; motion correction 0.83 s against 0.79 s); the CPU's 3D projection took 183 ms
against 826 ms with the earlier code, a change of the code, not of the machine. The RTX A4500 with the code of the same
day (36d544e2c): kernels within 3 %, 2D classification 3.1 - 3.2 s against 2.9 - 3.0 s, motion correction and CTF fit
0.35 - 0.39 s against 0.32 - 0.37 s.

## Test suites on the M5 Pro

Code b9b8a0130 (merge branch of 2026-12-12), the CPU lists with `CELERIS_DEVICE=cpu`, 8 pytest-xdist workers. Every
failure was run again alone and failed again (none was intermittent).

| List | Passed | Skipped | Failed | Time |
|---|---|---|---|---|
| tests/ci_cpu.txt | 5,609 | 516 | 6 | 41 min |
| tests/ci_cpu_orchestration.txt (run on Linux in continuous integration) | 3,192 | 149 | 16 | 50 min |

ci_cpu: one failure was not specific to macOS (a source rule, `torch.cuda` outside `gpu.py`, fixed on the merge branch
the same day); five came from tests that took Linux behaviour as the rule, corrected in the tests (the command palette
opens with Cmd+K on macOS; a dashboard started without `/proc` serves as the child of its supervisor, under that child's
pid; without a readable process start a dashboard is not stopped by pid and a claim names the pid alone;
`monitor._tree_by_children` now returns None without `/proc`, as documented).

ci_cpu_orchestration: two tests were out of date on every system (corrected on another branch). The other fourteen
depend on Linux: open files and shared-memory sizes read from `/proc` or assumed in 4 KB pages (macOS rounds shared
memory to its 16 KB page), process identity from `/proc` (on macOS the documented fallback by start time is used),
the dashboard's launch without a supervisor, and three values at the edge of their tolerance (one glycan bond of
1.390 Å against 1.44 ± 0.05 Å, a filament-picking precision of 0.65 on one synthetic tomogram, a form 18 px from the
top of the page in Chromium on macOS). None changes what a user of the Mac sees in a job.

## Test suite on the GPU (Metal)

Code b9b8a0130, the whole `tests/` folder with `CELERIS_DEVICE` unset (MPS), 3 pytest-xdist workers (by file),
`CELERIS_VRAM_GB=12`: **9,157 passed, 931 skipped, 245 failed, 64 errors** (309 tests in 95 files), 1 h 49 min.

| Cause | Tests | Class | Outcome |
|---|---|---|---|
| float64 tensors made or cast on the MPS device (Metal has no float64): tomogram dose filter (90 tests), Subtract, helical symmetry scores and search grid, Class3D's held-out log-likelihood, TM FDR, particle weights, tomogram TM, STA refinement terms, frame defocus, gain estimate, elastic composite, tilt-series peaks, helical scan, STA3D dose weights, symmetry hint, ab initio mask kernel, unexplained density, Modes3D covariance sums | 252 | product bug on MPS | fixed (`gpu.wide` / `gpu.exact`); the rerun reached five more such places (particle-weight prior grid, tomogram CTF refinement sums, tomogram TM rotation, gain-estimate maps and solve, multi-body posteriors), also fixed |
| MPS's QR stops the process (MPSNDArray assertion) above 32,768 rows: Modes3D's half-set comparison | 13 (12 after one worker crash, repeated) | product bug on MPS | fixed: `gpu.qr` on the host for tall matrices; test_portability allows no other `linalg.qr` |
| maps on the CPU, masks on the GPU in the symmetry check; `torch.cuda` in `doctor.py` | 3 | product bugs | already fixed on the merge branch |
| the macOS failures of the CPU lists above (`/proc`, process identity, page sizes, dashboard start, tolerance edges) | 20 | macOS, not the GPU | as in the CPU section |
| test assumptions: float64 copies made on the device in the tests, CUDA's peak-memory counters (none in `torch.mps`), the fused low-rank kernel (Triton, CUDA only), bit-equal network weights (Metal's convolution backward has no deterministic mode), a mask reference made on the CPU, the order of two blob candidates whose scores tie to float32 rounding, helpers that call `node` without a skip | 16 | test | tests fixed or skipped on MPS with the reason |
| browser pages (Chromium): model page, multi-project switch, viewer focus labels | 3 | browser on macOS | the first two passed on a rerun; the viewer focus test failed again (a focus value of 0.1 where 0 is expected), open |
| template-match omit composite: R density 0.0078 against a limit of 0.0072 (0.25 x the plain map's 0.0288) | 1 | MPS numerics | the same on a rerun; recorded, the limit not changed |
| a Live STA retry test that ended instead of retrying | 1 | consequence of the float64 failures | passed after the fixes |

After the fixes (code 9fbb794d8 and its gain-estimate follow-up) the 74 files with GPU-related failures were run again
on MPS (5 workers): 980 passed, 34 skipped, 48 failed; the second rerun of the files that the next fixes touched: 231
passed, 9 skipped, 1 failed (the gain estimate's solve, fixed after: 23 of 23 passed). The covariance method of
Modes3D (6 tests: float64 on the device in its Rayleigh-Ritz start, line search and Gram inverse) and the helical model
search (10 tests: float64 lattice and phase grids on the device) were then moved to `gpu.exact` / the host for MPS:
test_covmodes and test_modes 17 passed, test_helsearch_model all passed on the M5 Pro; on an RTX A4500 the three files
gave 32 passed with and without the change. Still failing on MPS: two helical-refinement tests of start poses outside
the priors, two elastic-registration tests (the halves' independence and the classifier state), and the omit-composite
limit above; these need a check of their numerics on MPS, not done here.

Final check on the release candidate's code (48c6bb2ac, PyTorch 2.15.0 installed as the guide describes for macOS 15
and later), the 74 files plus test_safeload_scan, test_dashboard_hardening and test_structor_start, 3 workers: 1,100
passed, 34 skipped, 22 failed: the 21 MPS failures listed in this record before the Modes3D and helical-model change,
and test_helical_view_limit_with_the_prior_search, whose worker stopped with a segmentation fault while the particle
loader's thread ran an FFT on MPS and the main thread released the MPS allocator's cache (`gpu.empty_cache` from
`abinitio._free`). Alone, the test passed three times out of three (13 - 15 s), and test_helical_refine.py alone gave
the two known failures and no crash.

## The beta-galactosidase tutorial, end to end

Code 2a577fc8a (merge branch of 2026-12-12), driven through the Python API (`celeris.tutorial`, then each job's
`wait`) with default settings, on MPS, on AC power, each job alone (nothing else running on the Mac); the data set (24
movies, 0.885 Å/px, 3.2 GB) downloaded on the Mac beforehand. The classes were chosen by `autoselect.auto_classes`, the
rule behind the dashboard's *Automatic* button, not by eye. Times are the jobs' own (`seconds` of each summary: start
to finish); motion correction and CTF, picking and extraction run as one chain and report its time.

| Job | Time | Result |
|---|---|---|
| Motion correction and CTF, picking, extraction | 148.5 s | 24 micrographs, 6,268 particles, box 450 px |
| 2D classification, K 50 | 274.9 s | 25 classes (24.1 s of it the noise-null check) |
| Selection (automatic) | - | 15 of 25 classes, 4,921 particles kept, 1,347 left out |
| Ab initio, D2 | 355.3 s | 5.77 Å, 4,911 particles |
| 3D refinement, D2 | 818.0 s | 2.93 Å, 4,915 particles |
| Sharpening | 37.2 s | 2.93 Å, B −58.9 Å² (warning: curved Guinier plot, −28 / −80 Å² over the two halves of the fit range) |
| Fit model into map, PDB 6CVM | 229.4 s | one copy, unique solution, CC 0.789, CC_mask 0.844, the map's own hand (other hand CC 0.137) |
| Refine model in map, 37,062 atoms | 78.6 s | CC_mask 0.906, Q-score 0.613, Ramachandran favoured 98.6 %, outliers 0 %, rotamer outliers 0.26 %, bonds 0.0057 Å / angles 1.18° rmsd; map-model FSC 0.143 2.87 Å (masked) |

Movies to sharpened map: 1,634 s (27.2 min) of job time; the two model jobs 308 s (5.1 min). The driving script's
wall time from the class choice to the sharpened map was 1,213 s.

These numbers are not a comparison with the M4 Pro run of the Apple Silicon guide (17.5 min, 3.16 Å): that run used
the code of an earlier commit, whose picking kept 4,645 particles (here 6,268), and its
classes were chosen by eye. The M4 Pro and M5 Pro machines are compared on the same code in the synthetic stages above.
