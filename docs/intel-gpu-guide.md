# Running Celeris on Intel CPUs and Intel Arc GPUs (XPU)

This guide describes the installation, configuration and use of Celeris under Windows on computers with Intel Arc GPUs
(discrete Arc A-series cards, or the integrated Arc / Arc 140V graphics of Intel Core Ultra processors). The Intel
backend is accessed through PyTorch's `xpu` device. Celeris has been run on an Intel Arc GPU under
Windows; no timings or resolutions are recorded in this guide.

The release installer ([installation guide](install.md)) chooses the XPU build of PyTorch for the Intel Arc
and Core Ultra graphics that the build supports (Arc A- and B-series, Data Center GPU Max, and the Core Ultra
generations Meteor Lake, Arrow Lake-H, Lunar Lake and Panther Lake, recognised by PCI device id). An Intel GPU named
like a recent Arc or Core Ultra graphics whose device id the installer does not know is installed with the XPU build as
well and is marked as not validated by Celeris; the GPU test at the end of the installation (a matrix product on the
`xpu` device) decides, and when it fails the installer says how to install the CPU build instead (`--gpu cpu`). Any other
Intel GPU gets the CPU build. The choice is checked by unit tests; the XPU build was confirmed on one Core Ultra
(Panther Lake, device id 0xb090) laptop under Windows. The sections below describe the manual installation.

## 1. Hardware and driver requirements

1. **Intel Graphics Driver**: install the current Intel Graphics Driver for Windows (version 32.x or later) from the [Intel Driver & Support Assistant](https://www.intel.com/content/www/us/en/support/detect.html) or the Intel Download Center.
2. **Python**: Python 3.12 (64-bit), the only version Celeris supports.
3. **Package manager**: [`uv`](https://docs.astral.sh/uv/) or the standard `pip`.

## 2. Environment

### 2.1 Virtual environment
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
