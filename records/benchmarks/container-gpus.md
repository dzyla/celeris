# Container images on rented GPUs: drivers and GPU generations

The main image of release 0.4.0 holds PyTorch 2.15.0 (CUDA 13.2 build); its `celeris doctor` and GPU test runs are in the record [torch-215-cu132](torch-215-cu132.md). The runs below used the images' earlier PyTorch 2.14.1 builds; the -cu126 image keeps PyTorch 2.14.1 (CUDA 12.6 build).

Question: do the two release container images (main `Dockerfile`: PyTorch 2.14.1 CUDA 13.0 build, driver 580 or newer,
compute capability 7.5 - 12.x; `container/Dockerfile.cu126`: PyTorch 2.14.1 CUDA 12.6 build, driver 525 or newer,
compute capability 5.0 - 9.0) run `celeris doctor` and the GPU suites on drivers and GPU generations the development
machines do not have, and does `celeris doctor` refuse, naming the other image, where an image cannot run?

Candidate: branch an earlier candidate at 2ebb39de, version 0.4.0, wheel from `scripts/build_dist.py --rev 2ebb39de`
(one wheel for every row, same SHA-256 on each machine). Machines: rented single-GPU data-centre instances, 2026-12-12.

## Method

No image was built or pushed (no registry, no credentials on a rented machine). Each instance was started from the
image's own base, exactly the Dockerfile's `FROM` by digest (`nvidia/cuda:13.0.3-base-ubuntu24.04@sha256:7c7413a5...`
for the main image, `nvidia/cuda:12.6.3-base-ubuntu24.04@sha256:c87e7893...` for -cu126), and the Dockerfile's `RUN`
steps were run in it in order, as a shell script: the pinned `apt-get install` of python3.12 3.12.3-1ubuntu0.18,
python3.12-venv and ca-certificates 20261130ubuntu0.24.04.1; the Dockerfile's virtual environment (`python3.12 -m venv`, at the image's path); `pip install -c
constraints-<cuda>.txt torch==2.14.1+<cuda> --index-url https://download.pytorch.org/whl/<cuda>`; `pip install -c
constraints-<cuda>.txt celeris-0.4.0-py3-none-any.whl`; `mkdir -p /data`. The `ENV` lines (`DEBIAN_FRONTEND`,
`PIP_NO_CACHE_DIR`, `PYTHONUNBUFFERED`, `MPLBACKEND=Agg`, `PATH` with the environment's bin folder first) were exported by the script;
the -cu126 instances were started with `NVIDIA_REQUIRE_CUDA=cuda>=12.0` as container environment. Then, in /data:
`celeris doctor`, `celeris doctor --json`, and the GPU suites tests/test_engine.py, tests/test_abinitio.py,
tests/test_api.py from `git archive` of the same commit (tests/conftest.py and the three files only; the tests make
their own synthetic data).

What differed from an image built with `docker build`:
- The rental service's SSH start-up installs packages into the container before the first login (openssh-server,
  python3.12 at the pinned version and a few Python system packages); the pinned `apt-get install` then found
  python3.12 already at its pinned version. The Celeris environment is the venv and is not affected.
- `COPY` was replaced by copying the wheel and container/constraints-*.txt onto the machine.
- pytest 9.2.0 and httpx 0.29.0 (with pluggy, iniconfig, Pygments, certifi, httpcore) were added to the venv for the
  tests; `pip freeze --all` of the venv otherwise equals the constraints file (checked on both RTX 2080 Ti rows).
- Rows marked "stack in the -cu126 instance": the main image's steps (its PyTorch, index and constraints, the same
  wheel) were run into a second venv on the machine rented for the -cu126 row, so the CUDA base layer is the 12.6 one.
  PyTorch's wheels carry their own CUDA libraries; the base layer's role is the container toolkit's start check
  (`NVIDIA_REQUIRE_CUDA`), which these rows do not exercise.
- The RTX 3090 main row ran in an instance of the main image's own base: the host's container runtime started it on
  driver 570 although the base's `NVIDIA_REQUIRE_CUDA` asks for CUDA 13.0 (that value admits drivers below 580 only for
  the data-centre and workstation brands listed in it). Whether a stock NVIDIA Container Toolkit host refuses to start
  the main image on a GeForce card with a driver below 580, before Celeris runs, is not covered by these runs.
- RTX 5060 Ti row: the wheel step was run again after a failed copy of the wheel, and `celeris doctor` ran outside
  /data (the steps before it were as above).

Times are pytest's own (per file, engine / abinitio / api), on otherwise idle rented machines; install time is the
whole `RUN` sequence including downloads.

## Results

| GPU | Compute capability | Driver | Image | `celeris doctor` | GPU tests passed | Time (s) |
|---|---|---|---|---|---|---|
| NVIDIA L4 (Ada) | 8.9 | 550.144.03 | -cu126 | GPU test passed, exit 0 | 36 / 36 (9 + 20 + 7) | 19.7 + 165.7 + 34.9 |
| NVIDIA L4 (Ada) | 8.9 | 550.144.03 | main (stack in the -cu126 instance) | refused, exit 1: driver older than the CUDA 13.0 build needs; names the -cu126 image | not run | - |
| Tesla V100S-PCIE-32GB (Volta) | 7.0 | 580.196.11 | -cu126 | GPU test passed, exit 0 | 36 / 36 | 18.8 + 127.8 + 34.2 |
| Tesla V100S-PCIE-32GB (Volta) | 7.0 | 580.196.11 | main (stack in the -cu126 instance) | refused, exit 1: no code for compute capability 7.0, names the GPU; names the -cu126 image | not run | - |
| GeForce RTX 5090 (Blackwell) | 12.0 | 580.178.04 | main | GPU test passed, exit 0 | 36 / 36 | 8.4 + 47.4 + 17.6 |
| GeForce RTX 2080 Ti (Turing) | 7.5 | 595.112.07 | main | GPU test passed, exit 0 | 36 / 36 | 18.4 + 131.7 + 32.9 |
| GeForce RTX 2080 Ti (Turing) | 7.5 | 595.112.07 | -cu126 | GPU test passed, exit 0 | 36 / 36 | 14.8 + 114.1 + 27.7 |
| A100-PCIE-40GB (Ampere) | 8.0 | 615.78.08 | main | GPU test passed, exit 0 | 36 / 36 | 16.8 + 107.5 + 29.2 |
| GeForce RTX 5060 Ti (Blackwell) | 12.0 | 620.85.02 | -cu126 | refused, exit 1: no code for compute capability 12.0, names the GPU; names the main image | not run | - |
| GeForce RTX 3090 (Ampere) | 8.6 | 570.133.07 | -cu126 | GPU test passed, exit 0 | 36 / 36 | 13.7 + 99.9 + 30.2 |
| GeForce RTX 3090 (Ampere) | 8.6 | 570.133.07 | main | refused, exit 1: driver older than the CUDA 13.0 build needs; names the -cu126 image | not run | - |

No test failed, errored or was skipped (JUnit counts). Install time: 111 - 192 s per environment.

`celeris doctor` messages as printed (problem, then fix):
- Driver too old for the main image (L4, driver 550; RTX 3090, driver 570 the same with its version): "The NVIDIA
  driver 550.144.03 is older than this PyTorch's CUDA 13.0 build needs (580 or newer), so no GPU is in use." / "In a
  container, use the Celeris image tagged -cu126 (driver 525 or newer, GPUs before Blackwell); otherwise update the
  driver, or run install again (it chooses the build for this driver)." Device line: CPU. PyTorch's own warning ("The
  NVIDIA driver on your system is too old") is printed above it on standard error.
- GPU older than the main image (V100S): "This PyTorch (2.14.1+cu130, CUDA 13.0 build) has no code for the Tesla
  V100S-PCIE-32GB (compute capability 7.0); it runs GPUs of compute capability 7.5 to 12.0." / "This GPU needs an older
  PyTorch build (CUDA 12.6). Run install again; in a container, use the Celeris image tagged -cu126."
- GPU newer than the -cu126 image (RTX 5060 Ti): "This PyTorch (2.14.1+cu126, CUDA 12.6 build) has no code for the
  NVIDIA GeForce RTX 5060 Ti (compute capability 12.0); it runs GPUs of compute capability 5.0 to 9.0." / "This GPU
  needs a newer PyTorch build (CUDA 12.8 or newer). In a container, use the main Celeris image, not the one tagged
  -cu126; otherwise run install again." PyTorch's own compatibility warnings are printed above it on standard error.
- `celeris doctor --json` gives the same result (`ok`, `problem`, `fix`) as one JSON line in every row.

Architectures in the builds (`torch.cuda.get_arch_list()`): CUDA 13.0 build sm_75, sm_80, sm_86, sm_90, sm_100,
sm_120; CUDA 12.6 build sm_50, sm_60, sm_70, sm_75, sm_80, sm_86, sm_90.

Warnings seen in every row that ran the tests, none failing: NumPy 2.5's DeprecationWarning "Setting the dtype on a
NumPy array has been deprecated" from numpy/_core/records.py, raised inside mrcfile's header reading
(mrcfile/mrcinterpreter.py, reached from celeris/particlestore.py when a stack is opened); test_engine's NaN warnings
come from its non-finite-particle test.
