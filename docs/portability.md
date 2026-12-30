# Portability: Linux, Windows and macOS

Celeris is developed and used mainly on Linux. Windows (Intel Arc GPUs, docs/intel-gpu-guide.md) and macOS (Apple
silicon, docs/apple-silicon-guide.md) are supported for single-machine use: installing, the dashboard, projects, the
job queue and every job type. A few features depend on POSIX facilities that Windows lacks (and, in two cases, on
Linux's `/proc`); each of them has a stated fallback or is not available there. This page lists them and describes how
continuous integration (CI) checks the three systems.

## What runs where

| Area | Linux | macOS | Windows |
|---|---|---|---|
| Install (`pip install -e .`), import, `celeris`, `celeris-web`, `celeris-mcp` | yes | yes | yes |
| Job types, projects, catalog, dashboard, Python API, MCP server | yes | yes | yes |
| GPU backends (`gpu.py`) | CUDA, ROCm, XPU, CPU | MPS, CPU | CUDA, XPU, CPU |
| Job queue: start, stop, liveness of a job's process | process groups, `/proc` | process groups, `ps` | `taskkill /T`, `OpenProcess` |
| GPU ledger across processes and projects (`gpulock.py`, docs/gpu-locks.md) | yes | yes | off: each dashboard's own queue |
| Scratch staging of particle stacks (`scratch.py`, docs/scratch.md) | yes | yes | off: stacks are read in place |
| Cross-process locks of a project (clearing, Live session tick, pick thresholds, users, records, hashing) | `flock` | `flock` | `LockFileEx` (`flocks.py`) |
| Network file system detection (catalog journal mode, GPU ledger folder) | `/proc/self/mountinfo` | `mount` | mapped network drives and UNC shares (`GetDriveTypeW`) |
| Resource monitor: CPU load | `/proc/stat` | Mach host CPU ticks | `GetSystemTimes` |
| Resource monitor: memory, disk | yes | yes | yes |
| Resource monitor: processes of each job | `/proc` | `ps` | `CreateToolhelp32Snapshot`, `GetProcessTimes` (`winproc.py`) |
| Dashboard self-update restart | `exec` (same process id) | new process, then exit | new process, then exit |
| Compute lanes on clusters (`lanes.py`, docs/clusters.md) | yes | yes | no: scheduler commands run through `bash` |
| Projects shared with a Unix group (`users.share_with_group`, docs/multi-user.md) | yes | yes | no: no groups or setgid folders |
| Symbolic links (ImportMap link mode, exported stacks) | yes | yes | with Developer Mode; else a hard link or a copy |
| Peak memory in Subtract's summary | `resource` | `resource` | not reported |

Text files are written and read as UTF-8 on every system: `open()` calls name `encoding="utf-8"`, and on Windows
`celeris/__init__.py` reconfigures standard output and error to UTF-8, so that log lines with Å and other non-ASCII
characters do not fail under the Windows default code page (cp1252). Movie decoding uses spawned worker processes on
every system (`multiprocessing` start method "spawn"); on Windows each worker keeps a handle to its shared-memory block
until the parent has read it (`pipeline._decode_shm`). Replacing a file, and removing a staged particle table file, is
tried again for up to three seconds on Windows while another process has the file open (`pathmap.replace`,
`pathmap.remove`). Particle spectra that do not fit in memory are kept in a temporary file; on Linux and macOS its name
is removed while it is in use, on Windows it is opened as delete-on-close, so that on every system its space is freed
when the job ends or is stopped (`specstore.spill_file`). A file on another Windows drive than the project is recorded
by its absolute path, because no relative path leads to it (`Project.rel`).

## Small devices: 64-bit ARM boards, NVIDIA Jetson, AMD integrated graphics

Expected to work, not yet tested on hardware. The release installer (`celeris/install_build.py`) chooses a PyTorch
build for these computers from its system survey (`celeris/install_survey.py`); the unit tests use recorded or
constructed surveys (tests/test_install_build.py, tests/test_install_survey.py, tests/test_installer_steps.py). The
GPU test after installation (`celeris doctor`) checks the automatically chosen GPU build. If the test fails,
the installer offers to install and test the CPU build. It proceeds automatically with `--yes` or an unvalidated
GPU. After a successful CPU check, the installer records a persistent failure in `install.json` (`gpu_fallback`
or, for Intel, `xpu_fallback`). Later installs skip the same failing build while the detected driver is unchanged.
A temporary failure such as a timeout or a busy or invisible device leaves even an unvalidated GPU eligible for retry.
An explicit `--gpu` or `--torch-index` selection overrides the saved choice and requires its own test to pass.

| Computer | What the survey reads | Build the installer chooses |
|---|---|---|
| 64-bit ARM Linux without a usable GPU (Raspberry Pi 5 with the 64-bit OS) | `platform.machine()` = aarch64; the board's name from `/proc/cpuinfo` (Model) or the device tree | PyTorch's CPU wheels for aarch64 (`cpu` index) |
| 32-bit ARM or x86 Linux (a Raspberry Pi with the 32-bit OS: armv7l, or aarch64 from a 64-bit kernel under 32-bit programs) | `platform.machine()`, the installer's Python word size and `getconf LONG_BIT` | none: PyTorch publishes no 32-bit build; the installer stops and asks for the 64-bit OS |
| NVIDIA Jetson with JetPack 6 (L4T R36: Orin Nano, Orin NX, AGX Orin) | `/etc/nv_tegra_release`; the module from `/proc/device-tree` (`nvidia,tegra234`: compute capability 8.7); memory = the module's, shared with the GPU | NVIDIA's Jetson AI Lab index `https://pypi.jetson-ai-lab.io/jp6/cu129` (index name `jp6-cu129`; its Python 3.12 wheel is torch 2.8.0, built for CUDA 12.9 and linked to the Jetson's own CUDA libraries; JetPack 6.2 has CUDA 12.6: if the GPU test fails, install CUDA 12.9 for Jetson) |
| NVIDIA Jetson with JetPack 7 (L4T R38 and newer) | as above | PyTorch's `cu132` wheels for aarch64 |
| NVIDIA Jetson with JetPack 5 or older | as above | the CPU build: no PyTorch GPU build for Python 3.12 |
| NVIDIA GPU on another ARM computer (Grace, GB10) | nvidia-smi | the CUDA ladder limited to the indexes with aarch64 wheels (`cu126`, `cu128`, `cu132`; no `cu118`) |
| AMD or Intel GPU on ARM | sysfs | the CPU build (no ROCm or XPU wheels for aarch64) |
| AMD integrated Radeon graphics or RDNA 2 cards outside the ROCm build's architectures (680M gfx1035, 780M gfx1103, 890M gfx1150, Strix Halo gfx1151, RX 6600 / 6700 gfx1031 / gfx1032; not the 2-CU graphics of Ryzen desktop CPUs, gfx1036) on x86-64 Linux | the KFD topology (`gfx_target_version`) | `rocm7.1`, run as gfx1030 (RDNA 2) or gfx1100 (RDNA 3 / 3.5) with `HSA_OVERRIDE_GFX_VERSION` = 10.3.0 or 11.0.0; only when no natively supported GPU (NVIDIA, an AMD GPU in the build, Intel Arc) is present; also with `--gpu amd` / `--torch-index rocm7.1` |
| AMD GPUs of different generations in one computer | the KFD topology | the ROCm build on the chosen ones, the others hidden from ROCm by `ROCR_VISIBLE_DEVICES` |

`HSA_OVERRIDE_GFX_VERSION` and `ROCR_VISIBLE_DEVICES` must be in the environment before the ROCm runtime starts. The installer writes it into the
environment's site-packages as `celeris_build_env.pth` (`installer.write_build_env`): Python runs that line at start-up,
so the dashboard, its job processes and the GPU test all have it; a value set by the user is kept. `ROCR_VISIBLE_DEVICES` is not set where `HIP_VISIBLE_DEVICES` is: the queue gives each job
process `HIP_VISIBLE_DEVICES` in the computer's GPU numbers. Installing again
with another build removes the file. An integrated GPU's `mem_info_vram_total` is the firmware's carve-out (often 0.5 -
4 GB); the rest of its memory is shared with the system.

Memory on a Jetson (and on a GB10, below) is one pool for the processor and the GPU. For such a GPU Celeris takes the
system's available memory as the GPU's free memory (`gpu.integrated`); GPU work and host work are still sized each
on its own, so both can plan for the same memory. Emulated limits on a workstation
(`scripts/edge_bench.py run --emulate orin-nano-shared`) split the pool in two fixed parts.

## 64-bit ARM with an NVIDIA GPU (GB10)

Celeris was tested on one NVIDIA GB10 (the DGX Spark chip: 20 ARM cores, Cortex-X925 and Cortex-A725, and
a Blackwell GPU of compute capability 12.1 sharing 121.7 GB of memory with them), rented, in NVIDIA's PyTorch container
25.10 (PyTorch 2.9.0a0, Triton 3.4.0, CUDA 13.0, driver 580.178.04). PyTorch's own CUDA 13.0 build for 64-bit ARM
(2.14.1+cu130, Triton 3.8.0; 2.11.0+cu130) also ran on the GPU there; the
CUDA 12.8 build does not (its runtime compiler does not know compute capability 12.1), and the installer requires a
CUDA 13 build, with driver 580 or newer, for that GPU. The installer chooses the CUDA 13.2 build (2.15.0+cu132),
whose aarch64 wheel holds the same GPU architectures as 2.14.1+cu130 (sm_80 to sm_120, sm_110 included); it has not
yet run on a GB10. Four points
differ from a workstation with a separate GPU card, and Celeris handles each:

- **Shared memory.** The GPU reports as free only the memory that is unused outright, not the file cache that the
  system releases on demand (82 GB free next to 114 GB available on the test machine). For a GPU that shares system
  memory, Celeris takes the system's available memory as the GPU's free memory (`gpu.integrated`, `gpu.mem_get_info`).
  The GPU's allocations were not counted against the container's memory limit (cgroup).
- **`nvidia-smi`** reports no memory figures ("[N/A]"). The run log's GPU line and the installer's summary say so
  instead of failing or showing 0 GB; the installer reports the memory as shared with the GPU.
- **NVIDIA's PyTorch containers** set `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1`, which computes every 32-bit floating-point
  matrix product in the TF32 format (10-bit mantissa). Celeris uses TF32 only where it has been checked to be safe and
  removes this override when it is imported (`CELERIS_KEEP_TF32_OVERRIDE=1` keeps it); the run log of every job says
  that it was removed. This applies to these containers on any machine, not only on ARM.
- **Triton 3.4** (in the 25.10 container) did not compile one of the 3D refinement kernels; the kernel is written so
  that it compiles with Triton 3.4 and 3.8. When a GPU kernel does not compile or start, Celeris uses the slower
  PyTorch computation instead and writes a warning in the job's run log.

The small benchmark `scripts/edge_bench.py` (4,452 β-galactosidase particles of EMPIAR-10204 at box 256, Class2D with K
25, InitialModel and Refine3D with D2 symmetry, motion correction and CTF estimation of 4 movies; defaults otherwise)
gave the same map on the GB10 as on one RTX PRO 4000 Blackwell (x86-64 workstation): 3.03 Å,
map-model FSC 0.5 at 3.00 Å against PDB 6CVM. Job times, GB10 / RTX PRO 4000: Class2D 51 / 32 s, InitialModel 111-129 /
88 s, Refine3D 85-87 / 44.5 s (116-117 s on the GB10 when the PyTorch computation runs
instead of that kernel), motion correction and CTF of 4 movies 21 / 21 s. The full chain (`scripts/e2e_bench.py`, configuration
`betagal`: the 24 movies of the RELION tutorial, MotionCtf to the third Refine3D with CtfRefine and Polish; Select
automatic; three runs) took 1,450-1,465 s of job time on the GB10 against 548-553 s on one RTX PRO
4000 at the same code (two runs, on a workstation whose other GPUs ran other jobs); final maps 2.89-2.91 Å and 2.95 Å,
map-model FSC 0.5 against 6CVM 2.86-2.87 Å and 2.98 Å. The two machines refined different particle sets (5,918 picks
on the GB10, 4,907 on the RTX PRO 4000 from identical micrographs): in these runs the blob picker's noise reference was
drawn with the GPU's random number generator, whose numbers for a fixed seed depend on the GPU model. Seeded random
numbers are drawn on the processor and moved to the GPU, so the picks do not depend on the GPU model
(tests/test_device_rng.py) (data [arm64-gb10.json](../records/data/arm64-gb10.json)). On the six jobs of the GPU
comparison of the Celeris 0.4.4 manuscript (Supplementary Note 7; `scripts/gpu_scaling_bench.py`, the same data,
settings and commit as on the other set-ups, with PyTorch's CUDA 13.0 build, since the CUDA 12.8 build does not run on
this GPU), the GB10 took 1.7-3.0 times as long as one RTX PRO 4000 Blackwell (Refine3D of 153,345 β-galactosidase
particles 4,160.8 s, median of two timed runs, against 1,376.1 s) and gave the same results (that refinement 2.65 Å;
data [gpu-scaling-2026-12.json](../records/data/gpu-scaling-2026-12.json)).

## Why these features are POSIX-only

- **`fcntl.flock`** gives advisory locks that the operating system releases when a process ends, including on a crash
  or `SIGKILL`. The GPU ledger, scratch leases and the project locks rely on that release. On Windows the project locks
  use `LockFileEx` (`celeris/flocks.py`), which is released in the same way, but which a child process does not inherit.
  The GPU ledger passes its locks on to the job's process, so the ledger is turned off on Windows; the scratch leases and
  the turns of a catalog's writers are off there as well (SQLite's own waiting applies).
- **`/proc`** is Linux's view of processes and mounts. Process trees, the start time of a process and the file system
  type of a folder are read there. macOS uses `ps` for the first two; on Windows they come from the system's own process
  functions, and the queue stops a job's process tree with `taskkill /T`.
- **`exec`** replaces a process while keeping its id and its children; the dashboard's restart after an update uses it
  only where `/proc` lets the new process find the jobs it started (`selfupdate.uses_exec`).
- **`bash`, Unix groups, setgid folders** are the means by which cluster lanes and lab-shared projects work; neither
  is offered on Windows.

## How CI checks it

`.github/workflows/tests.yml` runs its test lists (`tests/ci_*.txt`) in these jobs. `cpu`, `cpu-orchestration` and
`browser` run on Linux (Ubuntu). The job `cpu-windows-macos` runs the same list of test files as `cpu`
(`tests/ci_cpu.txt`, so the list is kept in one place; split into shards of about the same length) on
`windows-latest` and on `macos-latest` (Apple silicon), with the CPU build of PyTorch and `CELERIS_DEVICE=cpu`. It
first imports the main modules and runs `celeris --help`, so a module that fails to import on that system fails the
job before any test runs.

A test of a POSIX-only feature is skipped on the systems that lack it with `pytest.mark.skipif(sys.platform == ...,
reason=...)`, naming what is POSIX-only; the job runs pytest with `-rs`, so the log lists every skip and its reason.
A test file is not left out of the list as a whole. Skipped at present (Windows):

| Test | Reason |
|---|---|
| `test_dashboard_load.py::test_process_tree_from_children_files` | the `children` files of `/proc`; `bash` |
| `test_empiar.py::test_aspera`, `::test_aspera_sessions` | the stand-in `ascp` is a `/bin/sh` script |
| `test_stale_running.py`: the tests that ask a batch system | the stand-ins for the batch commands are shell scripts |
| `test_security_review.py`: accounts and file modes | Windows has no user ids or mode bits |
| `test_dashboard_multiproject.py::test_tickets_of_every_served_project_are_kept` | no GPU ledger |
| `test_dashboard_multiproject.py::test_a_served_project_deleted_under_the_dashboard_leaves_and_is_not_made_again`, `test_micpreview.py::test_open_scope_binds_the_project_and_sees_a_reopen`, `::test_scope_entry_does_not_hold_a_switch` | Windows deletes and renames no open catalog |
| `test_particlestore.py::test_imported_stacks_on_a_mapped_cluster_node` | a lane's mapped folders are POSIX paths |
| `test_specstore.py`: reserved blocks, the plan under a memory limit | POSIX file allocation, Linux cgroups |
| `test_nightly_guard.py` (four tests), `test_speed_track.py::test_nightly_guard_flags_a_slower_case` | the nightly guard runs on Linux |
| `test_file_snapshot.py::test_snapshot_survives_a_replace_while_sending` | no open file is replaced |
| `test_placemol_alpha.py::test_job_in_an_ascii_locale` | no ASCII locale |
| `test_subtract.py::test_rotational_disks` | device numbers of `/sys/dev/block` |
| `test_installer_upgrade.py::test_ancestors_are_not_counted`, `::test_other_folders_and_own_process_not_counted` | a Linux process list |

Tests that already skipped themselves when a facility is missing (`/proc/<pid>/task/<tid>/children`, `exec`, `node`,
`relion_postprocess`) do so on every system. The GPU suites, the cluster tests (shell scripts in `tests/fake_sched/`)
and the GPU ledger tests (`tests/fake_gpu/`, a shell `nvidia-smi`) run on Linux only.

`tests/test_portability.py` checks on Linux what can be checked without the other systems: the package imports and its
locks work with `fcntl`, `pwd`, `grp`, `resource` and `termios` made unimportable (as on Windows), `os.kill(pid, 0)`
(a termination on Windows) is used only behind the Windows branch of `project.is_process_alive`, `torch.cuda` is named
only in `gpu.py`, MPS devices send float64 work to the CPU, and symbolic links fall back to a copy when refused.

## RDKit (restraints for new ligands)

RDKit (BSD 3-Clause) is installed with Celeris and makes the restraints of the **Ligand restraints** job and of Exemplar's
SMILES / SDF / MOL2 entries. The release installer and `pip install celeris` take it from PyPI, where RDKit publishes
binary wheels for Python 3.12 (the only Python Celeris supports) on Linux x86-64 and ARM, Windows x86-64 and macOS
(Apple silicon: 2026.9.3; Intel: 2025.9.3); no compiler is involved. It is imported only inside the functions that make a
restraint, never by `import celeris`, so the dashboard starts as fast as before. The installed size grows by about 80 MB (a download of 25 - 31 MB). A ligand
that is a CCD entry or a dictionary file needs no RDKit. `tests/test_rdkit_default.py` (in the CPU list that the
Windows and macOS jobs run) checks the declaration, the lazy import and a SMILES-to-dictionary round trip under a folder with a
non-ASCII name.

## Exports written on Windows

A RELION `.star` file exported on Windows holds paths relative to the project with forward slashes, so a copied project
can be read by RELION on Linux. A cryoSPARC `.cs` file holds absolute paths on every system; one exported on Windows
therefore names a Windows drive, and its paths have to be changed after the particle stacks are copied to the Linux
computer that runs cryoSPARC.

## Projects moved between WSL and Windows

A project folder on a Windows drive can be opened both from WSL and from native Windows Python. A project records the
files it reads from outside its folder (movies, gain references, imported particle stacks, maps, models, `.star`
files) as absolute paths in the form of the system on which they were imported: `/mnt/e/data/movies/m1.tiff` under
WSL, `E:\data\movies\m1.tiff` on Windows. `celeris/pathmap.py` converts such a path at the point where it is opened:
on Windows `/mnt/<letter>/...` becomes `<LETTER>:\...`; under WSL `<X>:\...` becomes `/mnt/<x>/...` when that drive
is mounted there. Other paths (relative paths, UNC paths, POSIX paths outside `/mnt/<letter>`) are left unchanged.
The recorded values are not rewritten, so the jobs keep their records and the project still opens on the system that
made it. Importing the same movies again from the other system does not add them a second time, also after their
Import job was deleted (the new Import job takes over their rows); on Windows paths are compared without regard to
case. A recorded path whose `..` components would climb above the drive's root is not converted.

When a recorded file is not found after the conversion, the error names the recorded path and the path that was
tried, and states on which system the path was recorded (for example: the project was made on WSL; on Windows its
files on drive E: are expected at `E:\data\movies\m1.tiff`). A path recorded on Linux outside `/mnt/<letter>`, for
example on a Linux workstation's own disk, has no Windows equivalent; such a project is opened where that path exists.
Symbolic links that WSL created inside the project (ImportMap's link mode) point to WSL paths and are not followed by
Windows; maps imported as copies or hard links are read on both systems.

## Adding code

- Open a path that a project recorded (a job setting, a catalog row, a `.star` entry) through `Project.abs`,
  `pathmap.join` or `pathmap.native`, so that a project made under WSL can be read on Windows and the reverse.
- Import `fcntl`, `pwd`, `grp`, `resource` inside `try` / `except ImportError` with the fallback named in a comment.
- Guard `os.getuid`, `os.killpg`, `os.statvfs`, `os.sched_getaffinity` by `hasattr` or a platform test.
- Open text files with `encoding="utf-8"`; replace files with `pathmap.replace`, not `os.replace` or `os.rename`
  (tests/test_portability.py checks it).
- Start subprocesses as lists with `sys.executable`, not through `sh` or `bash`, unless the feature is POSIX-only.
- A test of a POSIX-only feature gets a `skipif` with the reason; a test that only uses a POSIX tool to stand in for
  something (for example `sleep` for a running process) uses a portable stand-in instead.
