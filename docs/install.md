# Installation

The full installation guide: the release installers, updates, the supported platforms, the Python wheel and the
container images, managed installations and the manual installation for development. The README gives the short
version.

Download the latest release from https://github.com/dzyla/celeris/releases (Source code (zip)), unpack it, and start
install.bat (Windows), install.command (macOS) or install.sh (Linux, WSL, clusters); in a terminal, `sh install.sh`.
INSTALL.txt in the unpacked folder describes the same steps and the security prompts of Windows and macOS. On Windows and
macOS the install file opens a window that leads through the steps (`--text` keeps the installer in the terminal).

The installer first looks at the computer (GPU, driver, memory and free disk space) and chooses the PyTorch build that
matches the GPU and its driver: CUDA for NVIDIA, ROCm for AMD on Linux, XPU for Intel Arc and Core Ultra graphics, the
default build for Apple Silicon, and the CPU build, after asking, when no supported GPU is found. It then downloads
Python 3.12, PyTorch and Celeris (about 4 GB for CUDA, 0.6 GB for the CPU build) into a folder of the user's own
(`%LOCALAPPDATA%\Celeris` on Windows, `~/Library/Application Support/Celeris` on macOS, `~/.local/share/celeris` on
Linux), which needs no administrator rights. While it installs, the folder needs up to about 21 GB for CUDA and 5 GB for
the CPU build. We measured peaks of 20.4 and 4.3 GB on a cluster's BeeGFS file system, where the download cache of uv
(the tool that installs the packages) is a second copy of the environment, because that file system cannot hard-link
files. The installer empties that cache after the device test passes, so about 6 GB (CUDA) or 1.7 GB (CPU) stay. Every
Python package is installed at the version the container image was tested with (`container/constraints-cu132.txt`, read
at install time; PyTorch at the version of the chosen build, and for the two builds the images were made with, CUDA 13.2
and 12.6, Triton and the CUDA libraries at the image's versions too), so two installs of one release get the same
packages. On Linux with an NVIDIA, AMD or Intel GPU, Celeris's own GPU kernels are compiled by Triton with the
computer's C compiler (gcc or clang, with the C library headers). Without one, these kernels fall back to slower PyTorch
code; the installer's first screen and `celeris doctor` say so and name the package to install. Finally it runs a short
calculation on the selected device (`celeris doctor`), makes a shortcut (Start menu, Applications folder or applications
menu) and opens the dashboard in the web browser. `sh install.sh --help` lists its options (another folder, a chosen
build, an install without questions); `sh install.sh --cluster` prepares an install for a cluster's compute nodes
([clusters](clusters.md#install-on-the-cluster)).

On a computer without a usable GPU, including a Windows laptop with only AMD Radeon graphics, the installer
installs CPU PyTorch and tests the CPU. If an automatically selected, supported GPU fails the calculation,
the installer asks whether to switch to CPU PyTorch. With `--yes` or an unvalidated GPU it switches automatically.
The CPU check must pass before installation finishes.
CPU processing is slow, so a supported GPU is recommended for large data sets.

The installer saves the fallback only after the CPU check passes. After a timeout, a busy GPU, a memory
shortage, a test that could not start or a GPU that was invisible to PyTorch, the next automatic installation
tries the GPU again. This includes GPUs that Celeris has not validated. If the GPU build cannot load a required
runtime library, the installer remembers the CPU fallback for that build and driver.
To retry a GPU when the installer has saved a fallback,
run the installer with `--gpu nvidia`, `--gpu amd` (Linux), `--gpu intel` or `--gpu apple` (Apple silicon).
An explicit GPU or PyTorch build selection (`--torch-index`) stops on a failed test. Use `--gpu cpu` to keep
using the CPU across updates until you choose a different build.

**Updating:** close the dashboard before updating. Download the newer release, unpack it and run the install file
again. If you used a custom installation folder, pass `--prefix` with the original folder when updating or
uninstalling with the install file. The dashboard says when a newer release is out.

**Updates from git:** with `--git`, the installer puts a Git clone of the repository in place of the release's files,
and the dashboard then updates itself from it: its header shows new commits, *Update and restart* installs them and
restarts the dashboard while running jobs continue, and automatic updates (offered by the installer, on by default for
this kind of install) install new commits whenever no job is running. Everything else (Python 3.12, the PyTorch
build, the device test, the shortcuts) is the same as for a release install:

```bash
sh install.sh --git                     # Linux, WSL, macOS
sh install.sh --git https://github.com/dzyla/celeris.git --branch main
```

On Windows, open a terminal in the unpacked folder. In PowerShell run `.\install.bat --git`. In Command Prompt
run `install.bat --git`.

Without an address the installer uses the origin of the checkout it runs from, or `https://github.com/dzyla/celeris.git`.
git must be installed; a private repository is read with the computer's ssh key (git@... addresses) or a git
credential helper (https addresses), and the installer checks that the repository can be read before it clones it.
Running the installer again on such an install fetches and fast-forwards the clone; local changes or local commits
stop it with an explanation and are never discarded. `--release` switches back to the release's files (the Python
environment is kept in both directions). In an interactive install, the installer asks which kind of updates to use
when git is available.

**Uninstalling:** Settings > Apps > Celeris > Uninstall on Windows, "Uninstall Celeris" in the Applications folder of
the home folder on macOS, `celeris uninstall` on Linux, or the install file with `--uninstall`. Uninstalling removes
the program and its shortcuts; projects and data are never removed.

## Supported platforms

"Tested" means that the platform ran Celeris jobs in a recorded run; "best effort" means that Celeris has run there but
without a recorded validation, or is expected to run and has not been run. Problems on every platform can be reported.

| Platform | Status | Record |
| :-- | :-- | :-- |
| Linux x86-64, NVIDIA Ampere, Ada, Hopper and Blackwell GPUs (RTX A5000, RTX 3090, A100, RTX 4060 Ti, RTX 4090, RTX 4500 Ada, L40S, H100, H200, RTX 5090, RTX PRO 4000 / 4500 / 6000 Blackwell, B200), PyTorch CUDA 12.8 build | tested | the same six jobs on each card: [gpu-scaling.json](../records/data/gpu-scaling.json) |
| Linux x86-64, NVIDIA Volta (V100), PyTorch CUDA 12.6 build | tested | [gpu-scaling.json](../records/data/gpu-scaling.json) |
| Linux x86-64, NVIDIA Turing (RTX 20xx, T4, Quadro RTX), CUDA 12.6 / 12.8 / 13.0 / 13.2 builds | best effort: the builds hold Turing kernels; one RTX 2080 Ti passed `celeris doctor` and the GPU test suites in both container images, and one TITAN RTX the GPU test suites in a clean CUDA 13.2 install | [container-gpus.md](../records/benchmarks/container-gpus.md), [torch-215-cu132](../records/benchmarks/torch-215-cu132.md) |
| PyTorch CUDA 13.0 build (driver 580 or newer) on Linux x86-64 | tested | refinements on RTX 4500 Ada and RTX A5000: [localreg-heldout.json](../records/data/localreg-heldout.json) |
| PyTorch CUDA 13.2 build (driver 580 or newer) on Linux x86-64 | tested | clean installs and GPU test suites on RTX 5090, RTX A5000, TITAN RTX (drivers 595-615) and RTX A6000 (590); same-card map unchanged: [torch-215-cu132](../records/benchmarks/torch-215-cu132.md) |
| Linux on 64-bit ARM with an NVIDIA GPU (GB10), CUDA 13.0 build | tested on one machine | [portability](portability.md#64-bit-arm-with-an-nvidia-gpu-gb10) |
| macOS on Apple silicon (Metal) | tested on two machines (M4 Pro, M5 Pro) | [Apple Silicon guide](apple-silicon-guide.md), [apple-m5-pro](../records/benchmarks/apple-m5-pro.md) |
| AMD GPUs (ROCm build, Linux) | best effort: tested on an AMD Instinct MI100; the HCN1 refinement (39,352 particles) took a median of 24.6 min, and a 153,345-particle refinement 171 min to 2.65 Å (the Celeris 0.4.4 manuscript, Supplementary Note 7) | [AMD guide](amd-gpu-guide.md), [gpu-scaling-2026-12.json](../records/data/gpu-scaling-2026-12.json) |
| Intel Arc GPUs (XPU build) | best effort: an Arc Pro B70 on Linux ran the six jobs of the GPU comparison (the 153,345-particle refinement in 44 min to 2.65 Å; the Celeris 0.4.4 manuscript, Supplementary Note 7); on Windows, run on one laptop without recorded timings | [Intel guide](intel-gpu-guide.md), [gpu-scaling-2026-12.json](../records/data/gpu-scaling-2026-12.json) |
| Windows with an NVIDIA GPU; WSL2 | best effort: the CPU test suite runs on Windows in continuous integration; GPU runs not recorded | [portability](portability.md) |
| Other 64-bit ARM computers (Raspberry Pi 5, NVIDIA Jetson) | best effort: expected to run, not yet run | [portability](portability.md#small-devices-64-bit-arm-boards-nvidia-jetson-amd-integrated-graphics) |
| Android phones and tablets (Termux) | not supported directly (uv, Python and PyTorch publish no Android builds; `install.sh` stops and says so). Inside a Debian system installed with `proot-distro` it installs as 64-bit ARM Linux, CPU only; not yet run | |
| CPU only (`CELERIS_DEVICE=cpu`), Linux, macOS, Windows | tested for the test suites; practical for small maps | continuous integration (`.github/workflows/tests.yml`) |

Python 3.12 only (`requires-python = ">=3.12,<3.13"`); PyTorch 2.6 or newer.

## Python package (wheel) and container image

A release can also be installed with pip from its wheel (`celeris-<version>-py3-none-any.whl`, built from the source
tree by `python scripts/build_dist.py`), into any Python 3.12 environment. PyTorch is installed first, in the build
that matches the GPU driver (see the build list below):

```bash
python3.12 -m venv celeris-env && . celeris-env/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu132   # NVIDIA driver 580 or newer
pip install celeris-*-py3-none-any.whl     # the release's wheel
celeris doctor                       # tests the GPU with the installed build
celeris-web --open                   # the dashboard
```

The wheel holds the dashboard, the trained networks, the restraint library and the guides served by the dashboard.
An install from the wheel does not update itself: a newer wheel is installed with `pip install --upgrade`.

The file `Dockerfile` builds a container image with the Ubuntu 24.04 CUDA 13.0 base layer, Python 3.12, the CUDA
13.2 build of PyTorch 2.15.0 and a Celeris wheel supplied at build time. `container/Dockerfile.cu126` uses the
CUDA 12.6 base layer and the CUDA 12.6 build of PyTorch 2.14.1, because PyTorch publishes no 2.15 for CUDA 12.6.
Each base image is pinned by digest and each PyTorch build by version and index. Other Python dependencies use the
pins in `container/constraints-cu132.txt` or `container/constraints-cu126.txt`. System packages, including Python 3.12
and the compiler used by Triton, follow the Ubuntu archive at build time.

An image built here is called `celeris` (tag `latest`, as `-t celeris` gives it); the images of a release are
`ghcr.io/dzyla/celeris:<version>` and `ghcr.io/dzyla/celeris:<version>-cu126` (below). Which image to use: the main
image (`ghcr.io/dzyla/celeris:<version>`, or a local build of `Dockerfile`) needs an NVIDIA driver 580 or newer and a GPU of compute
capability 7.5 or higher (Turing to Blackwell). The CUDA 12.6 image
(`ghcr.io/dzyla/celeris:<version>-cu126`, or a local build of `container/Dockerfile.cu126`) needs a Linux driver
525.60.13 or newer and supports compute capability 5.0 to 9.0 (Maxwell to Hopper). Use it for supported GPUs with
drivers below 580, or for Maxwell, Pascal and Volta GPUs on any supported driver. Blackwell GPUs require the main
image. Both images require the NVIDIA Container Toolkit with Docker.
`nvidia-smi` shows the driver version. On a driver older than 580, Docker either refuses to start the main image with
`--gpus all` (an unsatisfied `cuda>=13.0` requirement) or starts it without a usable GPU; in either image, `celeris
doctor` names the other image when the GPU or the driver needs it.

```bash
VERSION=0.4.4                                   # the version of the source tree (pyproject.toml)
pip install build                               # the package build_dist.py builds with
python scripts/build_dist.py --out dist         # dist/ then holds this build's sdist and wheel only (a release zip works too)
docker build --build-arg WHEEL="celeris-$VERSION-py3-none-any.whl" -t celeris .
docker run --rm --gpus all -p 127.0.0.1:8765:8765 -v "$PWD":/data \
    -e CELERIS_CONFIG_DIR=/config -v celeris-config:/config celeris celeris-web --host 0.0.0.0 --accept-license
```

With Docker's default (rootful) setup the command above runs Celeris as the container's root user, so the projects
and results it writes into the mounted folder belong to root on the host, and the host user cannot change them later
(for example from a native install). To keep the files the host user's, run the container as that user and give it
writable folders for its settings and caches (the image has no home folder for another user):

```bash
VERSION=0.4.4                                   # the release to run
mkdir -p "$HOME/.celeris-container/config" "$HOME/.celeris-container/home"
docker run --rm --gpus all --user "$(id -u):$(id -g)" -p 127.0.0.1:8765:8765 -v "$PWD":/data \
    -v "$HOME/.celeris-container/config":/config -e CELERIS_CONFIG_DIR=/config \
    -v "$HOME/.celeris-container/home":/celeris-home -e HOME=/celeris-home \
    "ghcr.io/dzyla/celeris:$VERSION" celeris-web --host 0.0.0.0 --accept-license
```

Rootless Docker and Podman map the container's root user to the host user already (Podman: `--userns=keep-id` keeps
the same user id inside), and Apptainer runs as the host user. A container is updated by pulling the newer image tag
and starting it with the same mounts; `celeris update` in the container names that tag.

The port is published on the local computer only. The dashboard speaks plain HTTP; from another computer it is
reached through an ssh tunnel (`ssh -L 8765:127.0.0.1:8765 user@host`, then http://127.0.0.1:8765), so its password
does not cross the network unencrypted. `apptainer build celeris.sif docker-daemon://celeris:latest` converts the image
for Apptainer, which runs it read-only with `--nv` and keeps the settings in `~/.config/celeris` (the home folder is
bound by default; `--env CELERIS_CONFIG_DIR=...` names another folder).

Each release also has the two built images, `ghcr.io/dzyla/celeris:<version>` and
`ghcr.io/dzyla/celeris:<version>-cu126`, made by the release workflow (`.github/workflows/release.yml`) from the same
wheel. The release includes `SHA256SUMS` and an SPDX software bill of materials for each image. Build-provenance
attestations (Sigstore) cover both container images and three uploaded files,
`celeris-<version>-py3-none-any.whl`, `celeris-<version>.tar.gz` and `celeris-<version>-source.zip`.

```bash
VERSION=0.4.4                                   # the release downloaded
sha256sum -c SHA256SUMS --ignore-missing
gh attestation verify "celeris-$VERSION-py3-none-any.whl" --repo dzyla/celeris
gh attestation verify "oci://ghcr.io/dzyla/celeris:$VERSION" --repo dzyla/celeris
apptainer build celeris.sif "docker://ghcr.io/dzyla/celeris:$VERSION"
```

## Managed installations

By default a running dashboard checks for a new version at most every 6 hours; an administrator can switch the
check off completely for every account (`updates: off` below, or `CELERIS_UPDATES=off` in a container).

An administrator can set Celeris's behaviour for every account of a computer in one file that users can read but not
change: `/etc/celeris/celeris.yaml` on Linux, `/Library/Application Support/Celeris/celeris.yaml` on macOS,
`C:\ProgramData\Celeris\celeris.yaml` on Windows. `updates: off` stops every update check and every update (no contact
with the update source; the dashboard shows "Updates are managed by your administrator"), `updates: notify` shows that a
new version exists without applying it. Other keys turn off dashboards on the network, dashboards without a password,
cluster lanes, downloads from public archives and the agent server; `defaults:` and `locked:` set any `CELERIS_*` setting
and lanes.yaml's local keys for every account, as a default or locked. A file that cannot be used counts as the strictest
policy. The installer writes the update policy with `--updates off|notify|allowed` when it runs as an administrator, and
prints the command otherwise; `celeris config` shows each setting in effect and where it comes from. The keys, the
network connections Celeris makes under each policy and how to update by hand are in
[docs/admin-config.md](admin-config.md).

## Open OnDemand

The folder `ondemand/celeris` is an Open OnDemand interactive app: it runs the dashboard as a batch job on a compute
node and opens it through Open OnDemand's node proxy (installation in its `README.md`; docs/clusters.md, "The
dashboard on a compute node"). Behind any other reverse proxy that serves the dashboard below a path, the path is
given with `celeris-web --base-url /the/path`.

## Manual installation (for development)

Celeris needs Python 3.12 and a GPU build of PyTorch 2.6 or newer that matches the GPU and its driver (NVIDIA
RTX 50xx cards need a CUDA 12.8 build or later). It is installed from its Git repository, with conda or with
[uv](https://docs.astral.sh/uv/) where conda is not available.

**With conda:**

```bash
git clone https://github.com/dzyla/celeris.git && cd celeris
conda create -n celeris python=3.12 -y && conda activate celeris
pip install torch --index-url https://download.pytorch.org/whl/cu132   # the build matching the GPU driver
pip install -e .                                                       # celeris, celeris-web, celeris-mcp, exemplar
```

A new Miniconda (conda 26.9, November 2026) stops `conda create` with `CondaToSNonInteractiveError` until Anaconda's
terms of service for its default channels are accepted
(`conda tos accept --override-channels --channel https://repo.anaconda.com/pkgs/main`, and the same for
`https://repo.anaconda.com/pkgs/r`). [Miniforge](https://conda-forge.org/download/), or
`conda create -n celeris -c conda-forge --override-channels python=3.12 -y`, installs Python from conda-forge instead,
without these terms; Celeris needs nothing else from conda.

**With uv, without conda** (uv downloads Python 3.12 itself when the system has none):

```bash
git clone https://github.com/dzyla/celeris.git
cd celeris
uv venv --python 3.12 --seed                 # --seed puts pip into the environment, which updates use
. .venv/bin/activate
uv pip install torch --index-url https://download.pytorch.org/whl/cu132
uv pip install -e .
```

On Windows, use the activation command for your shell in place of `. .venv/bin/activate`. To force CPU mode
for tests or small jobs, set `CELERIS_DEVICE` in the same shell before starting Celeris.

| Shell | Activate the environment | Force CPU mode |
| :-- | :-- | :-- |
| PowerShell | `.\.venv\Scripts\Activate.ps1` | `$env:CELERIS_DEVICE = "cpu"` |
| Command Prompt | `.venv\Scripts\activate.bat` | `set CELERIS_DEVICE=cpu` |

Choose the PyTorch build for the GPU and its driver version (`nvidia-smi`). For AMD on Linux use `rocm7.1`.
For a CPU-only installation use `cpu`. The table gives the minimum NVIDIA driver versions.

| Build | Linux | Windows and WSL |
| :-- | :-- | :-- |
| cu132 | 580 | 580 |
| cu128 | 570.26 | 570.65 |
| cu126 | 525.60.13 | 527.41 |
| cu118 | 450.80.02 | 452.39 |

A build named with `--torch-index` below its driver's minimum is installed with a warning: it runs only with
NVIDIA's CUDA forward-compatibility package, and the
GPU test after the install decides. A GPU that the chosen build cannot run (a GTX 1080 beside an RTX 5090 on the
cu132 build) stays visible to Celeris: the installer and `celeris doctor` name it, and it is left out in Project >
Compute & storage > This machine, or by starting Celeris with `CUDA_VISIBLE_DEVICES` naming the other GPUs. The cu132
and cu128 builds run on Turing (RTX 20xx) and newer GPUs only (compute capability 7.5 and above); Volta (V100, Titan V) and Pascal (GTX 10xx,
P100) cards need the cu126 build, Kepler (K80) the cu118 build, and Blackwell (B200, RTX 50xx) cu128, cu130 or cu132; the
GB10 (compute capability 12.1) needs a CUDA 13 build (cu130 was tested there; the installer chooses cu132, which has
not yet run on a GB10), since the runtime compiler of the cu128 build does not know
its architecture.

The installer installs PyTorch 2.15.0 from the cu132, xpu and cpu indexes and on Apple silicon with macOS 15 or
newer. PyTorch 2.15.0 fixes GHSA-v32g-mr63-3j83, in which a crafted checkpoint loaded with `torch.load` and
`weights_only=True` can make PyTorch 2.14 read text files. PyTorch publishes no 2.15 for CUDA 12.6, so the cu126 build
(Maxwell, Pascal and Volta GPUs, and other GPUs on drivers below the cu128 minimum) and the `-cu126` container image
stay on PyTorch 2.14.1, as do the cu130 build when named with `--torch-index` and Apple silicon Macs with macOS 14
(PyTorch 2.15 runs Metal only from macOS 15). On every build, Celeris also checks a checkpoint before passing it to
`torch.load`. The cu128 (2.11.0), cu118 (2.7.1) and rocm7.1 (2.13.0) builds predate
the affected code.
`celeris doctor` tests the device Celeris uses with the installed build.

Install PyTorch before Celeris to select the desired build. `uv run --no-sync celeris-web --open` runs the dashboard
without activating the environment or changing its packages. The editable install (`-e`) keeps the installation a Git
checkout, which `celeris update` and the dashboard's *Update and restart* use
([details](guide-shared.md#updating-celeris)). The readers for TIFF and EER movies (tifffile, imagecodecs) are
installed with Celeris.

Other GPUs: AMD through the ROCm build of PyTorch ([AMD guide](amd-gpu-guide.md), with the `rocm7.1` wheels;
best effort: tested on an AMD Instinct MI100; the HCN1 refinement (39,352 particles) took a median of 24.6 min, and a 153,345-particle refinement 171 min to 2.65 Å (the Celeris 0.4.4 manuscript, Supplementary Note 7)), Intel Arc through the XPU build ([Intel guide](intel-gpu-guide.md); run on Windows and Linux),
Apple Silicon through PyTorch's MPS backend ([Apple Silicon guide](apple-silicon-guide.md)). On an M4 Pro the built-in
β-galactosidase tutorial chain (24 movies, default settings, no CTF refinement or polishing) runs from movies to a
3.16 Å refinement. `CELERIS_DEVICE=cpu` runs on the CPU,
which is practical for tests and small maps. Small devices (a Raspberry Pi 5 with the 64-bit OS, an NVIDIA Jetson
with JetPack 6 or 7, AMD integrated Radeon graphics through ROCm) get a build chosen by the installer
([portability](portability.md#small-devices-64-bit-arm-boards-nvidia-jetson-amd-integrated-graphics)); expected to
work, not yet tested on hardware. `pip install pytest httpx`, then `pytest -q tests` in the checkout, runs the
synthetic end-to-end tests (pytest is not installed with Celeris).

Python scripts that `import celeris` should not run in the folder that holds the checkout (the folder in which
`git clone` was run): Python then takes the checkout folder `celeris/` for the package, and `cel.open` fails with
"module 'celeris' has no attribute 'open'". Any other folder, the checkout itself included, works. The
`celeris` and `celeris-web` commands are not affected.
