# PyTorch 2.15.0 CUDA 13.2 build: clean installs, container image and the tutorial chain

Question: the installer's NVIDIA default and the main container image use PyTorch 2.15.0 with the CUDA 13.2 build
(2.15.0+cu132). Earlier release-candidate records ran 2.14.1 with the CUDA 13.0 build. Does a clean install of 0.4.0
choose 2.15.0+cu132? Do `celeris doctor` and the GPU test set pass with it, on bare installs and in the main container
image? Does the tutorial chain give the same map as with 2.14.1+cu130?

Data file: [torch-215-cu132.json](../data/torch-215-cu132.json).

## Set-up

- Code:
  - commit b395df4fd for the clean installs and the tutorial chain;
  - commit 278edaada for the container image: b395df4fd with three review-fix commits, of which one adds a test to
    tests/test_mask_on_grid.py.
- Clean installs: `sh install.sh --yes --text --no-open --prefix <new folder> --updates off`, run from an archive of
  the commit (`git archive`).
  - Each install had a new home folder, a new install folder and a new configuration folder, and no PyTorch build was
    chosen by hand.
  - The two cluster installs ran inside a batch job that held one GPU of the node.
- GPU test set: tests/test_engine.py, tests/test_abinitio.py, tests/test_api.py, tests/test_splat.py and
  tests/test_mask_on_grid.py, with pytest added to the installed environment.
- Container image: built with `scripts/build_dist.py` and `docker build --build-arg WHEEL=celeris-0.4.0-py3-none-any.whl`,
  as in the release procedure (wheel SHA-256 in the data file).
  - Run with `docker run --rm --gpus device=0 --memory 24g`; `celeris doctor` was run with and without the GPU.
  - For the tests, pytest 9.2.0 and httpx 0.29.0 were added inside the container. tests/conftest.py and the five test
    files of the same commit were mounted read-only, so the tests imported the installed wheel.
  - The -cu126 image was not built: after the earlier release candidate its files changed only in comments.
- Tutorial chain: the harness of the record [speed-controlled-rc](speed-controlled-rc.md)
  (`scripts/speed_controlled/run_celeris.py`).
  - Steps: EMPIAR-10204, 24 movies; MotionCtf, Pick, Extract, Class2D, Select, InitialModel D2, re-centred Extract,
    Refine3D, CtfRefine, Refine3D, Polish, Refine3D, Sharpen.
  - Runs: two on the same commit and card, one with 2.15.0+cu132 and one with 2.14.1+cu130 (`install.sh --torch-index
    cu130`). The code files of the two installs are identical.
  - Each run had a new project and the memory limit of that record (`systemd-run --user --scope -p MemoryMax=48G`).
- Common tool: `scripts/csbench_score.py --no-refine --dock-once`, PDB 6CVM, D2, band 4.0-3.0 Å, one mask for every
  map. The two maps of the earlier candidate's chain (record speed-controlled-rc, commit 9c46b128d, 2.14.1+cu130, same
  card) are scored in the same run.

## Clean installs and the GPU test set

The installer chose 2.15.0+cu132 by itself on every card (numpy 2.5.5). `celeris doctor` reported "The GPU test passed"
on each. The CUDA 13.2 build lists the architectures sm_75, sm_80, sm_86, sm_90, sm_100 and sm_120; the TITAN RTX
(compute capability 7.5) is the oldest of them.

| GPU | Compute capability | Driver | Machine | GPU test set | pytest time (s) |
|---|---|---|---|---|--:|
| GeForce RTX 5090 | 12.0 | 615.71.09 | the RTX 5090 workstation of record speed-controlled-rc | 99 passed, 2 skipped | 98 |
| RTX A5000 | 8.6 | 595.58.03 | cluster node | 99 passed, 2 skipped | 357 |
| TITAN RTX | 7.5 | 595.58.03 | cluster node | 99 passed, 2 skipped | 429 |

A separate clean install of the release archive on an RTX A6000 with driver 590 also chose 2.15.0+cu132 and passed the
GPU tests it ran (56 tests).

## Main container image

The image is 10.7 GB, with PyTorch 2.15.0+cu132, numpy 2.5.5 and Python 3.12.3. Both `celeris doctor` runs passed and
exited 0:
- without a GPU: "The test on the processor passed";
- with the RTX 5090 (driver 615.71.09): "The GPU test passed".

| Test file | Passed | Skipped | Time (s) |
|---|--:|--:|--:|
| tests/test_engine.py | 9 | 0 | 17.9 |
| tests/test_abinitio.py | 20 | 0 | 46.5 |
| tests/test_api.py | 7 | 0 | 14.8 |
| tests/test_splat.py | 20 | 2 | 9.8 |
| tests/test_mask_on_grid.py | 44 | 0 | 7.1 |

## Tutorial chain on one card

| Run | Final map (Sharpen) | Particles in the final refinement | Total wall time (s) |
|---|---|--:|--:|
| 2.15.0+cu132 | 2.84 Å | 5,448 | 229 |
| 2.14.1+cu130 | 2.84 Å | 5,604 | 331 |

Common tool (one mask, 1,359 nm³; hand check cc 0.915 against 0.347 mirrored):

| Map | FSC 0.143 (interpolated) | FSC 0.5 | Mean half-map FSC 4.0-3.0 Å | Map-model FSC 0.5, masked | Mean map-model FSC 4.0-3.0 Å |
|---|---|---|--:|---|--:|
| 2.15.0+cu132 | 2.87 Å (2.845) | 3.54 Å | 0.547 | 2.95 Å | 0.7313 |
| 2.14.1+cu130 | 2.87 Å (2.852) | 3.50 Å | 0.553 | 2.95 Å | 0.7316 |
| earlier candidate, cold run (2.14.1+cu130) | 2.87 Å (2.853) | 3.50 Å | 0.552 | 2.95 Å | 0.7315 |
| earlier candidate, warm run (2.14.1+cu130) | 2.87 Å (2.851) | 3.50 Å | 0.553 | 2.95 Å | 0.7315 |

The 2.15.0+cu132 map is the same as the 2.14.1+cu130 maps within the chain's spread from run to run. The particle
counts differ between runs through Class2D and Select.

The wall times are not a controlled comparison of the two builds. During the 2.14.1+cu130 run other processes used up
to 9.7 CPU cores (Class2D step), and steps that run on the processor were slower as well (Pick 16 s against 8 s,
Sharpen 10 s against 5 s). The two totals show only that the CUDA 13.2 build is not slower. The earlier candidate's
cold and warm runs with 2.14.1+cu130 on this card took 305 s and 318 s.

## Driver versions

NVIDIA's minimum driver for CUDA 13.x builds is 580, which the installer and the documentation state. No machine with
a 580-series driver was available, so driver 580 was not run. The lowest drivers run with the CUDA 13.2 build are 590
(RTX A6000) and 595.58.03 (RTX A5000, TITAN RTX).
