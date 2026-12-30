# Running Celeris on Intel CPUs and Intel Arc GPUs (XPU)

This guide describes the installation, configuration and use of Celeris under Windows on computers with Intel Arc GPUs
(discrete Arc A-series cards, or the integrated Arc / Arc 140V graphics of Intel Core Ultra processors). The Intel
backend is accessed through PyTorch's `xpu` device. Celeris has been run on an Intel Arc GPU under
Windows, and on an Intel Arc Pro B70 under Linux (section 7).

The release installer ([installation guide](install.md)) chooses the XPU build of PyTorch for the Intel Arc
and Core Ultra graphics that the build supports (Arc A- and B-series, Data Center GPU Max, and the Core Ultra
generations Meteor Lake, Arrow Lake-H, Lunar Lake and Panther Lake, recognised by PCI device id). An Intel GPU named
like a recent Arc or Core Ultra graphics whose device id the installer does not know is installed with the XPU build as
well and is marked as not validated by Celeris. If the automatically selected XPU build fails its GPU test,
the installer offers to install and test CPU PyTorch. It proceeds automatically with `--yes` or an unvalidated GPU.
Other Intel GPUs get the CPU build. The XPU build
was confirmed on one Core Ultra (Panther Lake, device id 0xb090) laptop under Windows.
The sections below describe the manual installation.

## 1. Hardware and driver requirements

1. **Intel Graphics Driver**: install the current Intel Graphics Driver for Windows (version 32.x or later) from the [Intel Driver & Support Assistant](https://www.intel.com/content/www/us/en/support/detect.html) or the Intel Download Center.
2. **Python**: Python 3.12 (64-bit), the only version Celeris supports.
3. **Package manager**: [`uv`](https://docs.astral.sh/uv/) or the standard `pip`.

## 2. Environment

### 2.1 Virtual environment
In the folder of a Git checkout of Celeris (`git clone https://github.com/dzyla/celeris.git`, then `cd celeris`).

Using `uv`:
```text
uv venv .venv --python 3.12
```

Or using standard Python (a Python 3.12 installation; `py -3.12` starts it on Windows):
```text
py -3.12 -m venv .venv
```

Activate the environment in the shell you are using.

| PowerShell | Command Prompt |
|---|---|
| `.\.venv\Scripts\Activate.ps1` | `.venv\Scripts\activate.bat` |

### 2.2 PyTorch with the Intel XPU backend
PyTorch supports Intel GPUs through its `xpu` backend. Install the official PyTorch XPU wheels:

Using `uv`:
```bash
uv pip install torch --index-url https://download.pytorch.org/whl/xpu
```

Using standard `pip`:
```bash
pip install torch --index-url https://download.pytorch.org/whl/xpu
```

### 2.3 Celeris and its dependencies
```bash
uv pip install -e .        # Celeris and its dependencies, from the checkout; the XPU build of PyTorch stays
```

## 3. Checking device detection

The following Python commands check that the GPU is detected:
```python
import celeris.gpu as gpu

print("Backend kind:    ", gpu.kind())            # Returns 'xpu'
print("Device available:", gpu.available())       # Returns True
print("Device count:    ", gpu.count())           # Returns 1 (or number of Intel GPUs)
print("Device name:     ", gpu.name(0))           # e.g. 'Intel(R) Arc(TM) 140V GPU (16GB)'
print("Device vendor:   ", gpu.vendor())          # Returns 'Intel (XPU)'
print("Memory (free/tot):", gpu.mem_get_info("xpu:0"))
```

### Choosing the device with an environment variable
`celeris.gpu` selects the Intel XPU backend when `torch.xpu.is_available()` returns True. To select the backend
explicitly, set the environment variable in the terminal before starting Celeris.

| Device | PowerShell | Command Prompt |
|---|---|---|
| Intel Arc GPU | `$env:CELERIS_DEVICE = "xpu"` | `set CELERIS_DEVICE=xpu` |
| CPU | `$env:CELERIS_DEVICE = "cpu"` | `set CELERIS_DEVICE=cpu` |

## 4. The web dashboard

Start the web dashboard:
```bash
celeris-web --port 8765 --project C:\path\to\project
```
and open the following address in a browser:
```text
http://localhost:8765/project
```
The dashboard shows the graph of jobs, motion-correction and CTF (contrast transfer function) estimation plots while
movies are processed, the picked particles, 2D class galleries and 3D maps.

## 5. Example: from movies to an ab initio map (T20S, EMPIAR-10025)

The following Python script imports raw movies and runs motion correction, particle picking, particle extraction, 2D
classification and an ab initio 3D reconstruction (InitialModel) on an Intel Arc GPU:

```python
import celeris as cel

prj = cel.open(r"C:\Temp\t20_project", create=True)

# 1. Import the raw movies
mov = prj.import_movies(movies=r"C:\Temp\t20_data")

# 2. Motion correction and CTF estimation
mc = prj.motion_ctf(mov,
    apix=0.6575,              # super-resolution pixel size (A)
    bin=2.0,                  # 2x binning to the physical pixel size
    dose_total=53.0,          # total dose (e/A^2)
    gain=r"C:\Temp\t20_data\norm-amibox05-0.mrc",
    kv=300.0,
    cs_mm=2.7)

# 3. Picking (blob picker) and extraction
ex = prj.extract(prj.pick(mc, diameter_a=160.0), particle_a=160.0, box_px=128)

# 4. 2D classification; the class numbers to keep are chosen in the dashboard's gallery
c2 = prj.class2d(ex, n_classes=10)

# 5. Ab initio 3D reconstruction from the chosen classes
im = prj.initial_model(c2.select([1, 2, 3]), sym="D7")
im.wait()
```

## 6. Notes on the Intel XPU backend

1. **Float64 support**: consumer and mobile Arc GPUs (Alchemist, Lunar Lake Xe2) execute 64-bit floating-point
   operations by emulation or fall back to the CPU. On XPU, `celeris.preprocess._f64` therefore solves the normal
   equations on the CPU, while the 2D FFTs, cross-correlations, matrix products (GEMMs) and 3D
   back-projection run on the Arc GPU.
2. **Windows shared memory**: on Windows, Python's `multiprocessing.shared_memory` requires the worker process to keep
   an open handle until the parent process has read the frames. `celeris.pipeline._decode_shm` does this.
3. **UTF-8 in the dashboard**: on Windows, files served by `celeris.webapp` are opened with `encoding="utf-8"`, so that
   special characters (Å, symbols in status indicators) are displayed correctly.

## 7. Linux with an Intel Arc Pro B70

Measured on one Intel Arc Pro B70 (Battlemage, 32 GB) in a workstation with an NVIDIA RTX 5090, Ubuntu with Linux
kernel 7, PyTorch 2.16.0+xpu (Python 3.12, wheel index `https://download.pytorch.org/whl/xpu`), Triton 3.9.1.

**Installation.**
1. The `xe` kernel driver binds the card (`lsmod | grep xe`; `xpu-smi discovery` lists it).
   The dashboard's resource monitor (Project > Compute & storage, and the header) lists the Intel GPU next to the NVIDIA
   and AMD ones with its utilisation, memory, temperature and power, and the job on it, read from `xpu-smi` (the
   dashboard opens no GPU itself); without `xpu-smi` on the path the Intel GPU is not listed there.
2. Install the compute runtime from the distribution's Intel graphics repository: `libze-intel-gpu1` (Level Zero
   driver) and `libze1`. The user belongs to the `render` group.
3. Create the environment with the XPU wheels as in section 2.2; `torch.xpu.is_available()` returns True.
4. Triton kernels (3D insertion and projection, template-matching kernels) compile on the first use. They need the
   Level Zero headers and a C++ compiler: install `libze-dev` and `g++`. Without them Celeris prints one warning per
   kernel and runs the PyTorch path, which is slower.

**First run.** The first job on a new installation compiles the SYCL and Triton kernels it uses; this took several
minutes before the first iteration in the test suite.
The compiled kernels are cached for later runs. Start the first job on an idle machine, and do not run two Celeris
processes on the card during this first compilation: a second process that used the card at the same time ended with
`UR_RESULT_ERROR_DEVICE_LOST`.

**Mixed NVIDIA and Intel machines.** Triton refuses to compile when an NVIDIA driver and the Intel driver are both
present ("2 active drivers"). Celeris sets `TRITON_DEFAULT_BACKEND=intel` when its device is `xpu`. Choose the card with
`CELERIS_DEVICE=xpu` or `CELERIS_DEVICE=cuda` per process.

**Settings.** `CELERIS_XPU_TRITON=0` turns off the Triton kernels of the 3D insertion and projection (splat) on XPU; the
template-matching kernels have their own switch (`CELERIS_TM_TRITON=0`).

**Differences from CUDA.**
- The result of `torch.fft.rfft2` on XPU is not row-major (strides `(Ny * Nh, 1, Ny)`); code that views it as real
  numbers copies it first.
- Single-precision trigonometric functions differ from the CPU by about 1e-5 relative, so tests of "unchanged poses"
  use a tolerance of 1e-5.
- The fused low-rank kernel of the template-matching sieve (`tm2d.search_svd`) and the TF32 matrix kernel are CUDA
  only; the template search runs the plain path on XPU. `torch.linalg.svd` falls back to the CPU.
- The GPU lock ledger holds the Intel card under its Level Zero device UUID, as it holds an NVIDIA card under its
  UUID (docs/gpu-locks.md), and the queue gives a job its card through `ZE_AFFINITY_MASK`, the cards numbered in PCI
  address order. Programs of other users on the card are not seen, and without `xpu-smi` neither is its memory use.

**Speed against the RTX 5090.** The six jobs of the GPU comparison of the manuscript (Supplementary Note 7; data
[gpu-scaling-2026-12.json](../records/data/gpu-scaling-2026-12.json)) took on the Arc Pro B70 (one timed run, after a
warm-up pass that was not counted; workstation) and on the RTX 5090 (median of three timed runs):

| Job | RTX 5090 | Arc Pro B70 | B70 / 5090 |
|---|---|---|---|
| Refine3D, 153,345 β-galactosidase particles (EMPIAR-10204, 320 px, D2) | 591.2 s | 2,653.6 s | 4.49 |
| Refine3D, 39,352 HCN1 particles (EMPIAR-10081, C4) | 101.0 s | 353.7 s | 3.50 |
| InitialModel, 4,452 β-galactosidase particles (D2) | 55.6 s | 147.9 s | 2.66 |
| Class2D, the 39,352 HCN1 particles, K 50 | 31.6 s | 91.2 s | 2.89 |
| Class2D, the 4,452 β-galactosidase particles, K 20 | 10.1 s | 28.5 s | 2.82 |
| MotionCtf, 24 movies of EMPIAR-10204 | 23.1 s | 106.3 s | 4.60 |

Every job gave the same result on both cards (the large refinement 2.65 Å, the initial model 5.69 Å, the Nyquist limit
of its working box). The B70 ran a later commit of the same release, which corrects a tensor operation of 2D
classification on the XPU backend; the two commits do not differ in any CUDA code path or in any default of the six
jobs.

## 8. An Intel GPU in a computer that also has an NVIDIA or AMD GPU (worker environments)

A PyTorch build is either CUDA, ROCm or XPU, so a computer with GPUs of two makers needs two Python environments. Celeris
runs both at the same time: the environment that starts the dashboard or the queue is the main one, and a file `envs.yaml`
in the Celeris configuration folder (`CELERIS_CONFIG_DIR`, by default `~/.config/celeris`; `CELERIS_ENVS` names another
file) lists the others:

```yaml
envs:
  intel:
    python: /path/to/xpu-venv/bin/python   # an interpreter with Celeris and the XPU build of PyTorch
    auto: true                             # jobs without a gpus setting may be placed here (default true)
    exclude: [Polish]                      # job types never placed here without a gpus setting
```

Without the file nothing changes. Each listed environment is asked once a minute, by a short process of its own
interpreter, which GPUs it sees; the dashboard itself opens no GPU. The GPUs of the k-th environment (k = 1 for the first)
are queue GPUs numbered `1000 * k + i`, where i is the GPU's number inside that environment: the Intel GPU above is
GPU 1000. A job is given GPUs of one environment only (`any:2` takes two of one environment, never one of each) and
runs in that environment's interpreter, which sees only the GPUs it was given. To place a job yourself, set its `gpus`
setting to the number (`1000`). The run log's GPU line and the job's `run_env` parameter name the environment.

If an environment cannot be used (the interpreter is missing, its PyTorch sees no GPU, its probe does not answer) its GPUs
are not offered, and a job that asks for one of them is refused with the reason. The GPU ledger does not see programs of
other users on Intel and AMD GPUs, so another program's memory use there is not taken into account. Triton kernels run on
an Intel GPU where the environment has an XPU Triton (section 7); without it the equivalent PyTorch code is used, which is slower.
