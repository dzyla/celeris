# Scratch disk

Particle stacks on a network or otherwise slow file system (NFS, Lustre or GPFS on a cluster, a Windows drive under WSL)
can be copied once to a fast local disk, from which every later job reads them. The mechanism corresponds to RELION's
`--scratch_dir`. The implementation is in `celeris/scratch.py`.

## Turning it on

In the dashboard, open **Project > Compute & storage**, *This machine*, *Scratch disk* (the same page as the cluster
settings, [clusters.md](clusters.md)). The section has three fields:

- *Scratch folder*: a folder on a fast local disk. Empty means that no copies are made.
- *Size limit (GB)*: 0 means the disk's free space less a reserve of 5 %, at most 10 GB.
- *Applies to*: **all my projects on this machine** (saved in `~/.config/celeris/lanes.yaml` as the local lane's
  `scratch` / `scratch_gb`; the `CELERIS_LANES` variable names another file) or **only this project** (saved in its
  `project.json` as `"scratch": {"dir", "gb"}`).

The page also shows the content of the folder (files held by running jobs, cached files, files being copied, remaining
room, free space on the disk). **Clear scratch** removes every copy that no running job reads. The original files are not
affected.

A job uses the first of the following that is set:

| | where | what |
|---|---|---|
| 1 | `CELERIS_SCRATCH`, `CELERIS_SCRATCH_GB` | the environment of the dashboard, script or CLI; set but empty turns scratch off regardless of the settings below |
| 2 | this project's own setting | `project.json` `"scratch"` |
| 3 | your setting for all projects | `lanes.yaml` `local` |

Each job's **Scratch disk** setting (Performance) then decides whether that job copies:

- `auto` (default): copy when the stacks are on a different file system from the scratch folder.
- `on`: copy also from the same file system.
- `off`: read the stacks in place.

The setting is stored in one place only. Saving it for all projects removes the project's own setting (an empty project
setting written by an older dashboard is removed when the page is opened). A job process started by the dashboard
receives the setting in effect as `CELERIS_SCRATCH` / `_GB` (`lanes.local_env`, which uses the same `scratch.config` the
job would read), and a dashboard started with `CELERIS_SCRATCH` passes its own value on. A cluster job uses its
cluster's scratch folder, exported in the submit script (`scratch.job_env(dir, gb)`; an empty value turns scratch off on
the node). A node never uses this machine's settings. The CLI, the MCP server and Python scripts read the environment
first, then the project's setting (when they work in a project), then the user setting.

The setting exists on the jobs that read particle images: Class2D, InitialModel, Refine3D, HeteroRefine, Class3D,
LocalRefine, CtfRefine, MapScore, Modes3D, MultiBody, Reconstruct, Subtract, TomoRefine3D, TomoReconstructParticle,
TomoCtfRefine, TomoPolish. Every reader of particle stacks goes through the scratch layer.
`sources._StackReader.chunks()` (the 2D engine's streaming loader and the particle loading of every 3D job, for all
input kinds) stages its files for each reading pass. `scratch.local_path(path)` serves the other readers (Subtract,
CtfRefine's corrected images, ImportParticles, example tiles, the stacks of the tomography jobs). Movies and micrographs
are not cached.

## How it works

- **Keys.** Copies are stored as `<dir>/celeris-<uid>/files/<project>/<NNN_job folder>/<key>_<file name>` (files
  outside a job folder under `outside/<folder>`; flat copies made by an older version are still used). The key is a hash
  of the real path, size and modification time. A changed file therefore receives a new key and is never served from an
  outdated copy, and the same file reached through a link (a mirrored project) shares one copy. A copy is used only if
  its size matches that of the file.
- **Copying.** Whole stack files are copied by the reader threads in the order in which they read them: at most 8 files
  at once (`COPY_STREAMS`), each by 8 threads in 4 MB blocks (`COPY_STRIPES`, `BLOCK`), with at most 32 blocks being read
  at once in a process (`COPY_READS`). The engine's classification therefore still starts after the first ~20k
  particles. A copy is written to `<name>.<owner>.part` with its space reserved first (`posix_fallocate`, so that a full
  disk fails before any data is moved). It is then checked (size, the first and last 64 kB against the file, the file
  unchanged during the copy) and renamed into place. The job's log reports every 20 s what is being copied. Measured
  from BeeGFS to a node's local xfs disk (1 GB stacks, serial copy in 16 MB blocks vs 8 threads in 4 MB blocks): one
  file 667-756 vs 856-981 MB/s, 8 files at once 1111-1135 vs 1704-1721 MB/s. With `sync` the rates were 73-92 vs 93-116
  MB/s, so on that node the hard disk is the limit. A NAS on 1 GbE stays at ~110 MB/s with either method.
- **Quota and eviction.** Before a copy, the least recently used files are removed until the copy fits under the quota
  and under the disk's free space less the reserve. Files held by a running job are never removed.
- **Leases.** Each job (one `scratch.job_scope`, which `project.logged` opens around the run of every job) lists the keys
  it uses in `leases/<owner>.lease` and keeps that file locked (`flock`) while it runs. The lock of a crashed job is
  released with its process, so the next process recognises its leases and partial copies and removes them. One lock
  file serialises the leases and evictions of all processes on the node. While another running job copies a file, the
  file is read from the original. The scratch folder must be on a local file system, because `flock` over NFS is not
  reliable.
- **Fallback.** If the directory is missing or not writable, the disk or quota is full, or a copy failed or changed, the
  job reads the original file and notes this once in its log. Scratch never causes a job to fail.

## The job log

```
[scratch] 291 stack files (11.5 GB): 0 on scratch (0 B), the others are copied to /local/scratch as they are read
[scratch] 11.5 GB copied to scratch (291 files, 248 MB/s in 46 s)
...
[scratch] all 291 stack files (11.5 GB) are on scratch (/local/scratch)
```

## Measured

Test case: INX-6 (EMPIAR-10291), 99,618 particles at box 240 px (291 stack files, 11.5 GB), with the stacks on a Windows
drive under WSL2 (9p) and the scratch folder on the WSL ext4 disk. The 9p read speed varied considerably between runs
(cache on the Windows side, other traffic), so the runs were interleaved. Ranges are over repeats.

| | direct (scratch off) | first run (copied while read) | later runs (on scratch) |
|---|---|---|---|
| one reading pass, `chunks()` | 23-51 s | 22-26 s (8 copy streams; 4 streams: 46 s, 1: 50 s) | 2.5 s (page cache), 6.7 s (from disk) |
| 20,000-particle random subset | 9 s | 21 s (whole files copied) | 0.7 s / 4.7 s |
| Class2D (K 50, 8 Å) particle loading | 30-63 s, 20k particles after 5.6-27 s | 29-35 s, 20k after 5-6.5 s (one outlier: 119 s) | 4.9 s, 20k after 1.3 s |
| Refine3D (C8, 3 iterations) particle loading | 122-126 s | 84 s | 12.3 s |
| Refine3D result | 3.84 Å | 3.84 Å | 3.84 Å |

The images read were bit-identical (checksums of every pass). Class2D and Refine3D are not bitwise reproducible on the
GPU in any case: the half maps of two direct Refine3D runs correlate at 0.99993, those of a direct and a scratch run at
0.99991-0.99992.

Two readers of the same 11.5 GB at once, starting from an empty cache, took 25.9 s each (one reader alone, direct:
28.5 s). Each file was copied once (199 files by one reader, 92 by the other), and the other reader waited for it. With
a 5 GB quota, 124 files (5.0 GB) were copied and the remaining 6.5 GB were read from the original, giving the same
images. A second data set (004, 3.0 GB) then evicted the least recently used copies of 012, and the cache stayed at
5 GB. A random subset copies whole files, so its first run is slower than reading the subset directly. Every later job on
any part of those particles reads from scratch.

## Micrograph previews of the dashboard

The scratch directory holds particle stacks for jobs. The dashboard keeps a second, separate cache for what its pages
show: the binned micrograph pictures, power spectra and CTF data of the micrograph panels, Curate, ManualPick and the
Review picks page, and the candidates of a picking job under review. It is used when the project lies on a hard disk
or a network file system and the cache folder does not. The pictures are copied there when a page shows them, when a
page asks for the micrographs that follow the one shown, and, for a Review picks job, in the background from the first
micrograph not yet seen.

| Setting | Meaning |
|---|---|
| `CELERIS_PREVIEW_CACHE` | the folder (default `~/.cache/celeris/dashboard`); set but empty turns the cache off |
| `CELERIS_PREVIEW_CACHE_GB` | the quota in GB (default 10); the least recently used files are removed first |
| `CELERIS_PREVIEW_COPY` | `auto` (default: only for a project on a slow disk), `on`, or `off` |

On a 7,718-micrograph Review picks job whose project lay on a 19 TB hard disk that an Extract job and two Class2D jobs
of the same project kept fully busy, a micrograph picture took 0.1 - 7 s to read from the project and the job's
candidates (12.8 million) 50 - 80 s at the first opening of the page. From the cache, the candidates took 0.11 s, and
a step to the next micrograph at a reading pace of one every 2 s took 12 - 29 ms in a browser over a link with an 87 ms
round trip. A micrograph not yet in the cache is still read from the project's disk.

## For cluster lanes

```python
from celeris import scratch
env.update(scratch.job_env(lane["scratch"], lane.get("scratch_gb", 0)))   # CELERIS_SCRATCH, CELERIS_SCRATCH_GB
cfg = scratch.config(project)     # inside a job: Config(dir, gb, source)  (source "env" / "project" / "user" / "")
scratch.set_setting(project, "/scratch/celeris", 200, "user")   # the page's Save ("user" / "project")
scratch.usage(), scratch.clear()  # what the cache holds; remove what no running job holds
```
