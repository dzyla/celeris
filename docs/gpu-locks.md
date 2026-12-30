# GPU locks

A workstation without a batch scheduler (Slurm, LSF, ...) is often shared by several users and projects. Each dashboard's
queue knows only its own project, so without a shared record two projects can be started on the same GPU, and one of them
then runs out of memory. Celeris therefore keeps one ledger per machine, implemented as a folder of lock files. Every job
of every project and user holds a slot on its GPU while it runs, and a job that finds no free slot waits in its queue. No
server or additional software is required. The implementation is in `celeris/gpulock.py`.

The ledger is enabled by default. Machines that send their jobs to a cluster need no configuration: jobs on a cluster lane
([clusters.md](clusters.md)) take no slot on the local machine, and a job running inside a batch job does not use the
ledger, because the batch scheduler has already assigned its GPUs.

## What a slot is

A GPU has up to 8 slots. A job holds one slot on each of its GPUs from the moment the queue starts it until its process
ends, whether the job finished, failed, was stopped or killed, or crashed. The slot is a kernel file lock held by the job's
own process. As a consequence:

- Restarting or closing a dashboard does not release the GPUs of its jobs.
- A job that terminates releases its slot immediately, without a time-out, also after `kill -9`.
- A lock is never broken while the process that holds it is alive.

A job that requests several GPUs acquires all of them at the same instant or none of them, so jobs cannot deadlock.

**Jobs per GPU** (*Project > Compute & storage*, *This machine*; default 1) sets how many jobs may share one GPU. The value
is stored for the machine and applies to every project and user. A value of 1 gives each job exclusive use of its GPU.
With 2 or more:

- An additional job joins a GPU only if the GPU has at least 4 GB free.
- Each job's memory budget is its share of the card: (card memory less the 10 % headroom) / jobs per GPU. A job that
  exceeds its budget stops with an out-of-memory error, and the other jobs on the GPU keep their memory and continue.
  Choose a value whose share still accommodates the jobs you run. For example, a share of a 24 GB card can be too small
  for a large Refine3D that runs on the whole card.
- A change applies only to jobs started afterwards. Running jobs keep the budget they started with.

A job can also set its own limit in its form (**GPU on this machine**, *Jobs per GPU*), or as `jobs_per_gpu` in Python
(`prj.run(..., jobs_per_gpu=2)`). This is the largest number of jobs it accepts on its GPU, and it therefore also sets its
share of the memory. The limits are mutual: a job joins a GPU only if every job already there accepts one more. An
exclusive job (limit 1) waits for an empty GPU, and no other job joins it.

## When a job waits

A job without a slot remains queued and does not fail. Its card states what it is waiting for:

    GPU 2: project X job 012, 1.0 h
    GPU 1: another program in use (python of ana, 12 GB)
    GPU 0: kept for project Y job 005, waiting longer
    GPU 3: left out on this machine

Waiting jobs are served in order across all projects. The job that has waited longest goes first, but a project that has
just received a GPU goes behind the projects already waiting, so that a project with a hundred queued jobs does not delay
another project's single job. For a job that requests several GPUs, the GPUs that become free are reserved until the
remaining ones are free as well, so a stream of single-GPU jobs cannot starve it. This reservation does not apply when
another program occupies one of the requested GPUs, because the end of that program cannot be predicted.

A waiting job keeps its place only while the queue that waits for it is running: a dashboard runs the jobs of the
projects it serves and no others. When the waiting process ends, by a stop, a kill or a crash, its place in line and the
GPUs reserved for it are released at once, also when a child process it started is still running. A dashboard
restarted within an hour takes its jobs' places back. Light map jobs (Sharpen, MaskCreate, ...) do not wait. If no GPU is free, they run on the CPU
and take no slot.

## Other programs

A GPU in use by a program outside Celeris receives no job, and the page shows what occupies it. A GPU counts as in use when
`nvidia-smi` lists a compute process with at least 1 GB on it, or when, with no slot held, it has memory in use that no
listed process accounts for (at least 4 GB and 15 % of the card). A job can be placed on such a GPU anyway with
**GPU in use by another program** in its form (`gpu_busy_ok` in Python). It then runs in the memory that remains. *Left out* on the
*This machine* page removes a GPU from every queue on the machine, for example a GPU reserved for other work.

## Where it is, and turning it off

The first of the following that is set takes effect:

| | where | value |
|---|---|---|
| 1 | `CELERIS_GPU_LOCKS` in the environment of the dashboard, script or CLI | a folder, `on`, or `off` (also empty) |
| 2 | your `lanes.yaml`, `local: {gpu_locks: ...}` ([scratch.md](scratch.md) describes the file) | the same |
| 3 | default | on, in `/var/tmp/celeris-gpu-locks` |

All users of a machine must use the same folder, otherwise their jobs do not see each other. Change it for everyone or not
at all. The folder is created with mode 1777 (writable by all users), so that every user's jobs can take slots. The ledger
offers no protection against a malicious user. It is a coordination mechanism between colleagues on one machine. A
container with its own `/var/tmp` has its own ledger. To share the ledger, mount the same folder in the container. Note
that `nvidia-smi` then lists processes by the host's process IDs, so a job's own process may appear as another program.

The folder must be on a local disk. On a network file system (NFS, sshfs, Lustre, ...) file locks are not reliable, and a
terminated holder may not release its slot. Celeris refuses such a folder, reports the reason on the page and in the log,
and runs with the locks off. With the locks off, each queue counts only the jobs of its own project, as before the ledger
existed.

## Other ways in

Every Celeris process that runs on a GPU of this machine respects the ledger. Dashboard jobs, jobs started from Python
(`prj.run`) and MCP jobs wait in the queue or in a background thread. A process that uses the GPU directly (`celeris -i
...`, a `Session`, `inline=True`) waits in place and reports it:

    [gpu] waiting for a GPU slot: GPU 0: project X job 012, 1.0 h

It then holds its slot until it ends. `CELERIS_GPU_LOCKS=off` runs it without a slot. With `gpus` set to auto, the CLI and
`Session` take the free GPUs. An inline job can use every GPU it sees, so it waits for all of them unless it names specific
ones (`gpus="1"`). An MCP server holds its slot while particles are loaded, until its `release_gpus` tool is called or the
server ends. `load_particles` waits 60 s, after which its answer states what holds the GPU.

The following are not in the ledger: `python -m celeris.helspectra` and other short helper processes that the dashboard
starts on request, your own programs that import torch, and `scripts/*.py` unless they load particles through `Session` /
`pick_devices`.

## Limits

The memory budget limits what PyTorch allocates. cuFFT plans and similar allocations lie outside it (the headroom is
reserved for them), so a very small share can still exhaust the card. Leave a margin. GPUs are identified by UUID: an
NVIDIA card by the UUID `nvidia-smi` reports, an AMD card by the unique ID of the `amdgpu` driver, and an Intel card by
its Level Zero device UUID (the one `xpu-smi` prints, or built from the card's PCI address when `xpu-smi` is not
installed). An installation lists the GPUs of its own PyTorch backend only: on a computer with an NVIDIA and an Intel
card, a CUDA installation holds the NVIDIA card and an XPU installation the Intel card, each under its own UUID. The
processes of other users are not listed on Intel GPUs, and on some kernels not on AMD GPUs, so their programs on such a
card are not detected; on an Intel GPU without `xpu-smi` the card's memory use is not known either.

## MIG slices

A MIG (Multi-Instance GPU) slice is treated as a separate GPU. Its slots are kept under its `MIG-` UUID, its memory is the
slice's memory, and two slices of one card never wait for each other. Cards in MIG mode without a slice assigned to this
process are not offered. See [clusters.md](clusters.md) for requesting a slice on a Slurm cluster.

- On a machine with slices, GPU numbers count the slices and the plain cards together in `nvidia-smi -L` order, not by
  `nvidia-smi`'s card numbers. A job is started with the slice's UUID in `CUDA_VISIBLE_DEVICES`.
- A process uses one slice. A job that requests several receives the first. A process started with `CUDA_VISIBLE_DEVICES`
  unset, or listing several slices, takes the first and reports this in its log. (PyTorch alone fails in this case,
  because it counts the cards while CUDA exposes one slice.)
- `nvidia-smi` reports no utilisation for a slice, so the monitor shows none. Temperature and power are those of the card.
- PyTorch's own out-of-memory message on a slice lists processes of the other slices on the same card ("Process N has
  31 GiB in use"). These processes are not in your slice.

Measurements on a Slurm cluster with MIG-partitioned A100 GPUs (driver 590.48.01, PyTorch 2.11 + CUDA 12.8).
The budgets follow from the slice. Slice memory and `gpu_free` budget: a100_3g.20gb 19.6 and 17.4 GiB,
rtx_pro_6000_1g.24gb 23.6 and 21.0 GiB, h200_2g.35gb 32.5 and 29.1 GiB, h200_3g.71gb 69.8 and 62.5 GiB. Exceeding the
budget gave a clean out-of-memory error with or without the cap, and cuFFT plans added 0.01 GiB outside PyTorch. A complete
2D and 3D chain fitted on an a100_3g.20gb slice at a 360 px box (6,000 particles, working box 292 px): Class2D 75 s and
5.8 GiB, InitialModel 68 s and 9.7 GiB (its 3D box reduced to 246 px to fit), Refine3D 73 s and 14 GiB. On an
rtx_pro_6000_1g.24gb slice the same chain took 170 s, 93 s (box 270 px) and 86 s, with the same memory except for
InitialModel (11.7 GiB). Two Class2D jobs on one such slice (8,000 particles, box 128 px) took 119 s together
(`jobs_per_gpu` 2) and 109 s run one after the other (`jobs_per_gpu` 1).
