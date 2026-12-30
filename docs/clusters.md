# Compute & storage: this machine and clusters

By default, Celeris runs a queued job on the machine that runs the dashboard. It runs one job per GPU and as many jobs
at once as there are free GPUs, counting the jobs of every project and user on the machine
([gpu-locks.md](gpu-locks.md)). A **cluster** (a *compute lane* in the code) sends jobs to a batch queue instead. When
its inputs are ready, the job is submitted to the cluster's queue (Slurm, LSF, PBS Pro / Torque, SGE, or user-defined
commands), runs on a node, and its results appear in the project like those of any other job. Cluster jobs use no GPU
of the dashboard machine, and any number of them can be queued at once. Jobs are submitted through a submission script
template, as with RELION's queue templates.

For administrators of shared machines and clusters: one root-owned file, `/etc/celeris/celeris.yaml`, sets the
policy for every account, including `updates: off` and `downloads: off` for machines without internet access and
`clusters: off`; in containers `CELERIS_UPDATES=off` turns the update check off. See
[admin-config.md](admin-config.md).

## The Compute & storage page

All settings for where jobs run and where they keep fast copies of particle images are on one page, **Project >
Compute & storage**. The page has three parts: *This machine*, *Project storage* (described in the shared guide, "Project storage") and *Clusters*. In a window wide enough, *This machine* takes the left column and the other two the right one.

**This machine**

* **GPUs**: the GPUs on which the queue places jobs (numbered as `nvidia-smi` numbers them; these are the numbers a
  job's *GPUs* setting refers to), their memory, the memory free at present, and the number of this machine's jobs on
  each. *Jobs per GPU*: 1 runs one job per GPU. With 2 or 3, a further job may start on a GPU that already runs one if
  the GPU has at least 4 GB free. The value is saved for the machine (the GPU ledger's machine settings,
  [gpu-locks.md](gpu-locks.md)) and applies to every project and dashboard on it.
* **Scratch disk**: a folder on a fast local disk to which jobs copy particle images the first time they read them
  ([scratch.md](scratch.md)). The section contains one setting (*Scratch folder*, *Size limit (GB)*, *Applies to*: all
  my projects on this machine, or only this project) with **Save**, the current content of the folder (held by running
  jobs / cached / being copied / room left, free space on the disk) and **Clear scratch**. The page lists the three
  places a setting can come from and marks the one that applies, which is the first that is set:
  1. `CELERIS_SCRATCH` in the dashboard's environment (set but empty: off);
  2. this project's own setting (`project.json`, `"scratch": {"dir", "gb"}`);
  3. your setting for all projects (`~/.config/celeris/lanes.yaml`, `local: {scratch, scratch_gb}`).

  Saving for all projects removes the project's own setting, so that the value is kept in one place only. Jobs on a
  cluster use that cluster's scratch folder and never these settings.

**Clusters (queueing systems)**: one card per cluster, showing its scheduler, partition / queue, account and default
resources, and where it is saved (all my projects: `~/.config/celeris/lanes.yaml`; this project only: its
`project.json`). A cluster defined for all projects takes precedence over a project's cluster of the same name. Each
card has **Test**, **Edit…**, **Export** and **Delete**; **Add a cluster** creates a new one, and **Import…** takes
one that is already defined elsewhere (see *Import and export a cluster* below).

**A project's cluster with commands of its own.** A project folder is often writable by other members of the
laboratory, or copied from someone else. A cluster in its `project.json` may set resources freely (queue, account,
GPUs, cores, memory, time, scratch path, path mapping), but the commands it carries - submit script, submit / status /
cancel commands, login shell, setup lines, Python, extra scheduler flags, job id pattern, status parser, and a scratch
value that is not a plain path - run under your account, here and on the nodes. They run only after you approved them
once. Until then the cluster's card shows the commands and **Approve these commands**; no job is queued on it, its
queued jobs wait (their card says for what), and neither Test nor the GPU survey runs. The approval is kept in your own
settings folder (`~/.config/celeris/approved_lanes.json`, readable by you alone), for exactly these commands in this
project folder: when any of them changes, you are asked again. A cluster you define or save in the dashboard yourself
is approved as it is saved; clusters defined for all projects (lanes.yaml) never ask. From a terminal:

```
celeris lanes /data/prj                         # the project's clusters, and which wait for approval
celeris lanes approve /data/prj --lane gpu      # shows the commands, then asks (--yes: without asking)
```

The Python API and the MCP server refuse such a cluster with that command in the message; the MCP server cannot
approve.

## What the cluster must see

* **The project folder and its movies on a shared disk**, visible on the nodes **at the same path** as on the
  dashboard machine. If the nodes mount the disk at a different path, give the lane a *path mapping* (this machine's
  folder = the nodes' folder). The movie paths and the paths in the jobs' settings (a gain reference, a mask `.mrc`, an
  MTF file) are then mapped in the node's copy of the catalog, and mapped back when the dashboard reads the node's
  results. Paths that earlier jobs wrote into their result files are mapped when a node reads them: the tilt movies,
  `.mdoc` / STAR files and SerialEM stacks of a **Tomo Import** (its `tilt_series.json`), the image files of particles
  imported without copying them (`stacks.json`), and micrographs read where they are. A tomography job run on a node
  writes such paths as the dashboard machine sees them, and paths inside the project relative to the project folder.
  Other absolute paths (outside the mapped folders) must exist on the nodes as written. Not mapped: an **Import map**
  made with *link* (its files are symbolic links to the dashboard machine's paths: import without *link*, or give the
  nodes the same path), and the RELION files that tomography jobs export for other programs (`relion/*.star`), which
  name the files as the machine that wrote them sees them.
* **Celeris on the nodes**: the lane's *setup lines* (for example `module load cuda/12.8`, `conda activate celeris`)
  and *Python* must provide a Python that can `import celeris`, of the same Celeris version as the dashboard's.
* **Memory**: the job script exports the memory that it requests from the scheduler as `CELERIS_HOST_GB` (the lane's
  `mem_gb`, or `mem_per_cpu_gb` times `cpus`), and a job sizes its host memory use from that request, from Slurm's
  `SLURM_MEM_PER_NODE` / `SLURM_MEM_PER_CPU`, and from its memory cgroup, whichever is smallest. On a cluster that
  does not enforce the request with a cgroup, the job would otherwise size itself from the whole node. A job script
  of one's own can set `CELERIS_HOST_GB` (in GB) in the same way; a lane's setup lines may override the exported value.
* **The dashboard machine can run the scheduler's commands** (`sbatch`, `squeue`, `sacct`, `scancel`, or the
  corresponding LSF / PBS / SGE commands). If only a login node can run them, there are two options. The cluster's
  commands can be prefixed with `ssh login-node` (*Script and commands* when adding the cluster). Alternatively, and
  faster, give the lane a *shell*, `ssh -T login-node bash --norc --noprofile -s`, and leave the commands unchanged.
  They then run in one ssh session that is kept open (see *Faster on a cluster*). `{script}` is the script's path on
  this machine, and `{script_node}` the same path as the nodes (and the login node) see it through the path mapping
  (`bsub < {script_node}`).

## The project's catalog stays on one machine

The project's catalog (`project.db`, SQLite) is written only by the dashboard machine (or by the script or MCP server
that drives the project). The project uses SQLite's WAL (write-ahead log) journal, which keeps its index in shared
memory and does not work across machines. In addition, file locking on network file systems ranges from reliable to
silently local-only (NFS without `lockd`, Lustre without `-o flock`, BeeGFS by default, SMB), so a second machine
writing the file can corrupt it. A node therefore never opens `project.db`:

1. At submission, the dashboard machine writes a consistent copy of the catalog into the job folder
   (`jobs/NNN_.../cluster/catalog.db`) together with the submit script `jNNN_submit.sh`.
2. On the node, the job copies that file to the node's own disk (`$TMPDIR`) and runs on the copy, with the same code
   as a local job. Maps, figures, logs and particle tables are written directly into the job folder, as usual. Every
   20 s, and at the end, the job publishes a copy of its catalog as `cluster/progress.db` (written in full and then
   renamed, so no locks are needed), and at the end it writes `cluster/exit.json`. Every 30 s it also records the
   node's resources in `cluster/resources.json`: the job's GPUs (use, memory, temperature, power from nvidia-smi,
   limited to `CUDA_VISIBLE_DEVICES`), the node's load and memory, and the job's own CPU cores and memory.
3. The dashboard copies the job's own rows from `progress.db` into `project.db`: status, parameters and, for movie
   jobs, their micrographs, picks and particle chunks, so that the progress of a movie chain and the counts of a live
   session are shown while the job runs. Under **Jobs on clusters now**, Project > Compute & storage shows each lane's
   jobs of this project: pending or running, how long they waited, their node, and the node's GPUs / CPU / memory from
   `resources.json`. No login to the node is needed.

## Install on the cluster

The release installer prepares an install for a cluster's compute nodes. Unpack the release on the login node, load
the scheduler's module if the cluster has one, and run

```bash
sh install.sh --cluster --prefix /shared/software/celeris
```

The install folder must be on a file system that the compute nodes see (without `--prefix`, `~/.local/share/celeris`
is used). The installer finds the scheduler (Slurm, LSF, PBS Pro / Torque or SGE) and never chooses the PyTorch build
from the login node's own GPUs. Instead it sends a small test job (about 2 minutes) to the partition or queue that you
name, with the account that you name, and the job reports the GPUs and driver of a compute node; `--queue` and
`--account` give both without a question. The build is chosen for those GPUs. With SGE, or when no test job should be
sent, `--gpu` (for example `--gpu nvidia`) or `--torch-index` names the build. After the install, a second test job
runs the GPU test (`celeris doctor`) on a compute node; its result is shown and kept in the install record, and a
failure does not undo the install.

**Login nodes.** Some sites allow a dashboard on a login node; others allow no computation or long-running programs
there. Check your site's rules first. The dashboard itself computes a little (previews, training the hand picker), so
where that is not allowed, start it inside a job on a compute node and open it through an SSH tunnel. Celeris warns, at
the start and on the page, when the computer looks like a login node; it does not refuse to start. Set
`CELERIS_LOGIN_NODE=on` or `off` when it guesses wrongly.

At the end the installer asks whether the dashboard will run on this login node. If it will, it saves a cluster
setting for this user, named `cluster` (or `cluster-2`, ...; an existing setting is never changed), with the scheduler,
the partition or queue and the account of the test job, the setup line `unset PYTHONPATH PYTHONHOME`, the install's
Python and `$TMPDIR` as the scratch folder. If the dashboard runs on another computer, it prints the same values to
enter there under **Add a cluster**, with `ssh <login node>` in front of the scheduler's commands. In both cases, open
**Project > Compute & storage**, check the cluster, fill in the resources each job asks for (GPUs, CPU cores, memory,
time limit; step 3 below), then press **Test** and **Save**. The dashboard's Celeris must be the same version as the
cluster's.

## Define a cluster, step by step

First check the three requirements above (shared disk, Celeris on the nodes, scheduler commands). Then open **Project >
Compute & storage > Add a cluster** and fill in the six steps from top to bottom:

1. **Which queueing system.** Slurm, LSF, PBS / Torque, SGE, or Other (user-defined commands). The submission command
   identifies the system: `sbatch` is Slurm, `bsub` LSF, `qsub` PBS / Torque or SGE. The page checks whether this
   machine can run the scheduler's commands. If it cannot and only a login node can, put `ssh login-node` in front of
   each command under *Script and commands* (with an SSH key that needs no password). If the login node sees the
   project under another path (step 5), submit with `{script_node}`, the script's path there:
   `ssh login-node "bsub < {script_node}"`.
2. **Where on the cluster.** The *partition* (Slurm) or *queue* (the other systems) with GPUs, and the *account*
   (project) the cluster charges. Empty means your default. On the cluster, `sinfo -s` (Slurm), `bqueues` (LSF),
   `qstat -Q` (PBS) or `qconf -sql` (SGE) lists them.
3. **What each job asks for.** GPUs, CPU cores, memory (GB) and time limit per job (hours:minutes:seconds). If your site
   gives out memory by core, set *Memory per CPU core (GB)*; it is then used instead of the total. These are
   defaults, and a job's form can change them for that job.
4. **Starting Celeris on a node.** The *setup lines* that the job runs on the node before Celeris (loading modules,
   activating the environment in which Celeris is installed), and the *Python* that then has Celeris (`python`, or a
   full path). The buttons insert an example: a conda environment, modules and conda, a virtual environment, or this
   machine's own Python (when the nodes see the same disk).
5. **Paths on the nodes.** *Path mapping*, needed only if the nodes see the project under another path: one pair per
   line, `this machine's folder = the nodes' folder` (movie and tilt-movie paths are mapped as well). Each path is mapped
   once, by the pair with the longest matching folder (the order of the lines does not matter, and a path moved by one
   pair is not moved again by another). *Scratch folder* on the node,
   usually `$TMPDIR` (most clusters give each job a folder on the node's own disk), and its size limit.
6. **Name and where to keep it.** A short name (shown on the jobs that run there), saved for all my projects or for
   this project only (for example for a project-specific account).

**Preview script** then shows exactly what will be submitted. **Test** submits a small job (10 minutes at most) that
reports the node's name, its GPUs (`nvidia-smi --query-gpu=index,name,memory.total,driver_version`, and the GPUs the
scheduler gave the job, `CUDA_VISIBLE_DEVICES`), its Python, Celeris and PyTorch versions and its scratch folder.
**Save** stores the cluster, and every job form then has **Run on**.

### Import and export a cluster

A cluster that is already defined elsewhere need not be typed again. **Import…** in the *Clusters* part takes it from
one of two sources:

- **A lanes.yaml**, pasted into the box or read from a file with *Choose file…*. The text may be a whole lanes.yaml
  (its `lanes:` list; the `local:` part is this machine's and is left out), a list of clusters, or one cluster.
- **Another of my projects**: the clusters saved for that project only (its `project.json`). The list offers the
  projects in your project list (the Project menu's list) that have such clusters; no other folder is read.

**Read** checks every cluster found with the same rules as **Save** and lists them. A cluster that **Save** would refuse
is shown with the reason (for example a name with spaces, an unknown scheduler or a time limit that is not
hours:minutes:seconds). A cluster whose name is already saved here offers two choices: add it under another name (a
free name is proposed and can be changed), or replace the cluster of that name. A cluster identical to one saved here
is marked as such. Settings that are kept as given are named: the path mapping, the nodes left out (`avoid_hosts`),
the login shell and the number of jobs per submission (`chain`). The GPU survey is not imported; it is made again
here. Keys that are not cluster settings are left out and named.

Nothing is saved and nothing runs at this point. **Review…** opens a cluster in the editor described above, with the
values filled in; **Preview script** and **Test** work there as for a typed cluster, and only **Save** stores it. A
cluster that carries commands of its own (a submit script, submit / status / cancel commands, a login shell, setup
lines, a Python, extra scheduler flags, a job id pattern or a status parser that differ from the built-in ones) shows
them at the top of the editor, unfolded, with a box *I have read these commands*: they run under your account, and
**Test** and **Save** are refused until the box is ticked. A cluster taken from another project whose commands were
never approved there says so.

A lanes.yaml needs no password or token: the cluster is reached with your own login (an SSH key outside Celeris).
The import marks any field that looks like one (a key such as `password` or `token`, a value such as `TOKEN=...`,
`sshpass -p`, `--password`, a private key or an access key); remove it, and change the secret where it was used if it
was real.

**Export** on a cluster's card, or **Export all** beside **Import…**, gives the cluster as lanes.yaml text, with
*Copy* and *Download*. A colleague pastes it into **Import…** on their dashboard, or adds it to their own lanes.yaml.
The export holds the settings that differ from the defaults, including the path mapping, the nodes left out, the login
shell and `chain`, and leaves out the GPU survey. From Python, `celeris.lanes.export_text(lanes)` and
`celeris.lanes.import_plan(project, celeris.lanes.parse_lanes_text(text))` do the same.

### GPUs on the cluster (the survey)

Each cluster card on the Compute & storage page shows *GPUs on the cluster*: the nodes of its queue grouped by what
they hold, for example "4x RTX 4500 Ada 24 GB, 3 nodes" and "4x RTX 2080 Ti 11 GB + 1x TITAN RTX 24 GB, 1 node", and
the most GPUs one node has (the most a job can ask for: a job runs on one node). The survey comes from two sources:

* **The scheduler** (no job is submitted): one command, run where the lane's other commands run (its *shell*, or the
  `ssh login-node` prefix of its status command), when the cluster is saved, when the page finds a cluster never
  surveyed, and with **Survey GPUs**. Slurm: `sinfo -N -h -o "%N|%P|%G|%t|%c|%m" -p <partition>` (the GPUs from each
  node's gres, e.g. `gpu:a100:4`). LSF: `lshosts -gpu -w`, `lsload -gpuload -w` (models, memory), `bhosts -w` (hosts
  and their status), and for a queue `bqueues -l <queue>` and `bmgroup -w` (the queue's hosts). PBS: `pbsnodes -a`
  (`resources_available.ngpus`; Torque's `gpus` and `gpu_status`). SGE: `qhost -F -q` (a host resource named gpu,
  gpus or cuda, and the hosts' queues).
* **A Test job**: nvidia-smi on the node the job ran on, added to the survey of a saved cluster (newest per node). A
  scheduler may not count GPUs at all (on one LSF cluster, `lshosts -gpu` and `bhosts` read 0 GPUs on every GPU
  node): then only nodes checked by a Test job show their GPUs. A Test job reports only the node it ran on; Celeris
  never submits a job per node.

The survey is stored with the cluster (`gpu_survey` in lanes.yaml or project.json) and kept when the cluster's
settings are saved again.

### Example: Slurm

Step 1 Slurm; step 2 partition `gpu`, account `mylab`; step 3 1 GPU, 8 cores, 64 GB, `24:00:00`; step 4 *modules +
conda* (edited to the site's module names):

```
module load cuda/12.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate celeris
```

Python `python`; step 5 no mapping, scratch `$TMPDIR`, 100 GB; step 6 name `gpu-cluster`, all my projects. *Preview
script* (for job 12):

```
#!/bin/bash
#SBATCH --job-name=celeris_myproject_012
#SBATCH --partition=gpu
#SBATCH --account=mylab
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=24:00:00
#SBATCH --output=/data/projects/myproject/jobs/012_refine3d/j012_cluster.log
#SBATCH --chdir=/data/projects/myproject/jobs/012_refine3d
# node-local scratch: many sites give each job $TMPDIR on the node's own disk; to ask for room there, remove one '#':
##SBATCH --tmp=100G
module load cuda/12.8
source ~/miniconda3/etc/profile.d/conda.sh
conda activate celeris
export CELERIS_SCRATCH="$TMPDIR"
export CELERIS_SCRATCH_GB="100"
python -u -m celeris.cluster run /data/projects/myproject 12 --chain 12
```

**Test** then reports *The node answered (cluster job 4711, 35 s)* with the node's name, its GPUs, the Python, Celeris
and PyTorch versions, and the scratch folder with its free space. If the site requires a GPU type or a QOS (quality of
service), add it under *Script and commands > Extra flags*, one flag per line (`--qos=high`, `--constraint=a100`).

### Example: LSF

Step 1 LSF; step 2 queue `gpu`, account `mylab` (LSF's `-P`); step 3 1 GPU, 8 cores, 64 GB, `24:00:00` (LSF's
`-W 24:00`); step 4 *virtual environment*:

```
module load cuda/12.8
source ~/venvs/celeris/bin/activate
```

Step 5 scratch `$TMPDIR`; step 6 name `lsf-gpu`. *Preview script*:

```
#!/bin/bash
#BSUB -J celeris_myproject_012
#BSUB -q gpu
#BSUB -P mylab
#BSUB -gpu "num=1"
#BSUB -n 8
#BSUB -R "span[hosts=1]"
#BSUB -M 64G
#BSUB -R "rusage[mem=64G]"
#BSUB -W 24:00
#BSUB -o /data/projects/myproject/jobs/012_refine3d/j012_cluster.log
#BSUB -cwd /data/projects/myproject/jobs/012_refine3d
module load cuda/12.8
source ~/venvs/celeris/bin/activate
export CELERIS_SCRATCH="$TMPDIR"
export CELERIS_SCRATCH_GB=""
python -u -m celeris.cluster run /data/projects/myproject 12 --chain 12
```

The full script (shortened above) also names the log file for stderr (`#BSUB -e`, the same file as `-o`). LSF's memory
units are set by the site (`LSF_UNIT_FOR_LIMITS`). If the cluster rejects `-M 64G`, edit the script (*Script and
commands > Submit script*). A site whose GPU jobs require a resource string adds it as an extra flag, for example
`-R "select[ngpus>0]"`.

### Example: another computer reached by ssh (no scheduler)

[One project on several computers](cross-device.md) describes this arrangement step by step (the shared folder,
the lane, its limits). In short:

A second computer without a batch scheduler (another workstation, a notebook with an Apple GPU) can be a lane as well:
kind *custom*, with commands that start the job script on that computer over ssh and ask whether its process still
runs. The computer must mount the project folder (a path mapping gives its mount point) and have a Python with the
same Celeris version. The catalog stays on the dashboard machine, as for a cluster.

```yaml
lanes:
  - name: notebook
    kind: custom
    gpus: 1
    setup: |
      export PYTHONPATH=/Users/me/celeris
    python: /Users/me/venvs/celeris/bin/python
    path_map: [["/data", "/Users/me/mnt/data"]]
    template: |
      #!/bin/bash
      {setup}
      {command}
    submit: ssh -o BatchMode=yes user@notebook 'nohup /bin/bash {script_node} > {script_node}.out 2>&1 < /dev/null & echo $!'
    status: ssh -o BatchMode=yes user@notebook 'for p in {ids_sp}; do if ps -p $p > /dev/null 2>&1; then echo "$p running notebook"; else echo "$p done"; fi; done'
    final: ssh -o BatchMode=yes user@notebook 'for p in {ids_sp}; do echo "$p done"; done'
    cancel: ssh -o BatchMode=yes user@notebook 'pkill -P {id}; kill {id}'
    job_id: '^(\d+)\s*$'
    poll_s: 10
```

The job's ID is the process ID of its script; whether the job succeeded is read from the job folder
(`cluster/exit.json`), not from the status command. The lane does not limit how many jobs run on that computer at
once: two jobs submitted together share its GPU memory. A computer that goes to sleep stops its jobs until it wakes
(on macOS, `caffeinate -i` around the script in the submit command prevents idle sleep).

### If the test fails

* *The cluster did not take the job*, followed by the scheduler's own message (an unknown partition or account, a time
  limit above the partition's maximum): correct step 2 or 3.
* The node answered, but *Celeris* is empty or PyTorch reports *no CUDA*: the setup lines or the Python (step 4) do not
  reach the environment in which Celeris is installed. Log in to a node (`srun --pty bash`, `bsub -Is bash`) and run
  them there.
* *No such file or directory* for the project: the nodes see it under another path (step 5).
* The job stays *pending*: the cluster is busy, or the job requests more than the partition has (step 3).

### The same in a file

The page writes this file. It can also be written by hand:

```yaml
local:                       # this machine's own job processes (Compute & storage > This machine)
  scratch: /scratch/local    # scratch folder for every project (empty: none); a project's own setting wins
  scratch_gb: 200
  default_lane: gpu-cluster  # the lane a new job's form starts on (empty: this machine); a dashboard on a login node
                             # without GPUs sets it, so no job starts on the login node by default. A project's own
                             # "default_lane" in project.json wins
lanes:
  - name: gpu-cluster
    kind: slurm              # slurm / lsf / pbs / sge / custom
    queue: gpu               # partition (Slurm) or queue
    account: mylab
    gpus: 1
    cpus: 8
    mem_gb: 64
    mem_per_cpu_gb: 0        # over 0: memory per CPU core, used instead of mem_gb
    time: "24:00:00"
    setup: |
      module load cuda/12.8
      source ~/miniconda3/etc/profile.d/conda.sh && conda activate celeris
    python: python
    scratch: $TMPDIR         # expanded on the node
    scratch_gb: 100
    chain: 8                 # at most this many jobs queued on each other in one submission (1: each by itself)
    pack: false              # true: jobs ready together go in one submission too (up to chain), one after another
    movie_parts: 1           # a movie chain as up to this many cluster jobs at once (a job may ask for its own)
    max_submits_day: 50      # scripts this project submits to the lane in any 24 hours, at most (then jobs wait)
    live_long: true          # a Live stage on this lane: one cluster job for the session, fed new work while it runs
    live_every_s: 3600       # live_long false: a Live movie stage submitted again at most this often for new movies,
    live_batch: 200          # or sooner once this many new movies wait
    shell: ""                # e.g. ssh -T login-node bash --norc --noprofile -s: the commands run in that session
    hosts: []                # the nodes every job may run on, any one of them (empty: any node); a job may choose its own
```

**A MIG slice on Slurm.** A cluster that names its MIG (Multi-Instance GPU) slices as GPU types needs the type in
`--gres`, which the *GPUs* field cannot express. Set *GPUs* to 0, so that the script has no `--gres` line of its own,
and add the request under *More scheduler flags*:

```yaml
    gpus: 0
    extra: |
      --gres=gpu:a100_3g.20gb:1
      --qos=gpu-normal
```

Inside the job, a slice is one GPU with the slice's memory, and batches are sized from that memory. Request one slice
per job, because a process can use only one. Measurements on a100_3g.20gb slices of a Slurm cluster, including the jobs
that fit in one, are in [gpu-locks.md](gpu-locks.md).

## Scheduler commands and the submit script

Every built-in scheduler has its own submit script and commands (`celeris/lanes.py`, `KINDS`):

| kind | submit | status | finished jobs | cancel |
|---|---|---|---|---|
| slurm | `sbatch` | `squeue -h -o "%i\|%T\|%R" -j` | `sacct -n -P -X -o JobID,State,ExitCode,NodeList` | `scancel` |
| lsf | `bsub < script` | `bjobs -a -noheader -o "jobid stat exec_host pend_reason delimiter='\|'"` | `bjobs -l` | `bkill` |
| pbs | `qsub` | `qstat -f` | `qstat -x -f` (PBS Pro history) | `qdel` |
| sge | `qsub` | `qstat -u '*'` | `qacct -j` | `qdel` |

A cluster may replace any of them (*Script and commands* when adding or editing it). The script is a template with the
placeholders `{command}` (the line that runs the job; required), `{job_name}`, `{queue}`, `{account}`, `{gpus}`,
`{cpus}`, `{mem_gb}`, `{mem_per_cpu_mb}`, `{time}`, `{time_hm}` (LSF's hours:minutes), `{log}`, `{workdir}`, `{extra}`, `{setup}`,
`{python}`, `{scratch}`, `{scratch_gb}`, and `{hosts}` / `{hosts_sp}` (the job's chosen nodes, comma- or
space-separated; see *Nodes* under [Running a job on a lane](#running-a-job-on-a-lane)). A scheduler line (`#SBATCH`, `#BSUB`, `#PBS`, `#$`) whose value is empty,
or that requests 0 GPUs, is left out, so a lane needs to give only the values it uses. A value of several lines (extra
flags, setup) repeats its line. Shell variables (`$TMPDIR`, `${SLURM_JOB_ID}`) are left unchanged. The commands run on
the dashboard machine through bash, with the placeholders `{script}` (`{script_node}`: its path on the nodes, through
the path mapping), `{id}` (one cluster job ID), `{ids}` (comma-separated) and `{ids_sp}` (space-separated). A *custom*
lane defines all of them. Its status command prints one line per job, `<id> <state> [where or why]`, with the state
pending / running / done / failed (or the scheduler's own words, for example PENDING, RUN), unless *status format*
names one of slurm / lsf / pbs / sge.

The built-in scripts cannot know some site-specific details: the name of SGE's GPU resource (`-l gpu=`), whether SGE's
`h_vmem` is per slot, Torque's `nodes=1:ppn=..:gpus=..` instead of PBS Pro's `ncpus` / `ngpus` (a comment in the PBS
script marks the place), and LSF's memory units. Edit the lane's script for these.

### Scratch on the nodes

A cluster's `scratch` / `scratch_gb` are exported in its submit script as `CELERIS_SCRATCH` / `CELERIS_SCRATCH_GB`.
They name a folder on the node's own disk in which jobs keep copies of particle stacks that they read repeatedly. A
cluster without a scratch folder exports an empty `CELERIS_SCRATCH`, which turns scratch off on the node regardless of
this machine's settings. A node never uses the dashboard machine's scratch settings, and a user-written script without
the export is treated in the same way. The built-in scripts also contain a commented line that requests local disk
from the scheduler (Slurm `--tmp`, LSF `rusage[tmp=]`, PBS `file=`, SGE `tmp_free`). Remove one `#` to use it.

### When the dashboard machine and the cluster share no disk

A workstation outside the cluster can still drive it, with the project on the cluster's disk:

1. Mount the cluster's project folder on the workstation (for example `sshfs -o reconnect,ServerAliveInterval=15
   login-node:/cluster/projects ~/cluster_projects`; mount it without `follow_symlinks`).
2. Keep the catalog on the workstation's own disk. Before opening the project, link `project.db` in the project folder
   to a local file (`ln -s ~/catalogs/myproject.db <project>/project.db`, created on the cluster side so that the link
   holds the workstation's path). SQLite then never works over the network mount. The nodes never open the catalog in
   any case, because they run on their copy (see above).
3. Configure the lane with the *path mapping* `~/cluster_projects = /cluster/projects` (absolute paths) and commands
   through the login node, using the script's path as the nodes see it: submit `ssh login-node "bsub <
   {script_node}"`, status `ssh login-node "bjobs -a -noheader -o \"jobid stat exec_host pend_reason delimiter='|'\"
   {ids_sp}"`, finished jobs `ssh login-node "bjobs -l {ids_sp}"`, cancel `ssh login-node "bkill {id}"`. The options
   `ssh -o BatchMode=yes -o LogLevel=ERROR` keep login banners out of the parsed output. A faster alternative is the
   *shell* `ssh -T -o BatchMode=yes -o LogLevel=ERROR -o ServerAliveInterval=30 login-node bash --norc --noprofile -s`
   with only the submit command set to `bsub < {script_node}` (the other commands are the built-in ones), which needs
   one login for all commands.
4. Download data on the cluster itself, into the mounted folder. Jobs on this machine (Import, a Curate review) read it
   through the mount. Movies that must remain where they are (for example a facility's read-only collection folder):
   mount that folder read-only as well (`sshfs -o ro ...`) and add its pair to the path mapping. A folder of relative
   links to the movies inside the project resolves on both sides when the two mounts are at the same depth.

An sshfs mount caches each path's file size for about one second, so a file that the node has just replaced (a job's
`summary.json`) can be read truncated. The dashboard reads such a summary again before it reports a failure.

Tested with LSF: the lane test; TemplateMatch, Extract and Reconstruct jobs submitted from the dashboard; their
progress (live.json, progress.db, the node's resources.json) shown while they ran; and Stop cancelling with `bkill`.
LSF holds a job's `-o` output until the job ends (unless the site sets `LSB_STDOUT_DIRECT`). Meanwhile the job's own
run log in its folder shows its progress.

## Running a job on a lane

* **Dashboard**: once a lane exists, every job form has **Run on** (this machine or a lane), with the lane's resources
  adjustable for that job (queue, GPUs, CPU cores, memory, time limit, extra flags). The choice is remembered per job
  type. The form of a queued or waiting job can also change its lane. A job's own queue and account are names (letters,
  digits and - _ . : @, a list separated by commas). Its own extra flags are set only by an owner or co-owner of a
  project with users, one flag per line, without shell characters (` $ ; | & < > ( ) \), and without the flags that
  make the scheduler run a command or change the job's environment, interpreter, folder or output files (LSF -E / -Ep /
  -env / -o / -cwd, Slurm --wrap / --export / --chdir / --output, PBS and SGE -v / -V / -S / -o / -e): those belong in
  the lane itself, where the flag lines a job repeats from its lane are taken as they are.
* **GPUs per job** (in the form's *Where it runs*, a lane resource) is the number of GPUs the cluster gives the job, all
  on one node (`#SBATCH --gres=gpu:N`, `#BSUB -gpu "num=N"`, `#PBS -l ngpus=N`, `#$ -l gpu=N`), and the job uses all of
  them: on the node a job's own *GPUs* setting is replaced by "any:N" when N > 1 (every type but those that
  use one GPU: ImportMicrographs, ManualPick, FilamentNet, DensityModify, MapScore, ParticleCurve, AttributeGains,
  Sieve, RefineModel, ModelMorph, StatePathway, BestMicrographs, Projections, SimulateParticles, SymmetryHint, Denoise,
  TomoDewedge, PlaceMolecules, TomoCropSubvolumes, SubtomoRefine, AmyloidInitialModel, Structor, which ask for 1), and
  by "auto" otherwise. "auto" on a node means every GPU the node shows the job for movie jobs, DeepPick, Polish and
  TemplateMatch, and one GPU for a small particle job. With a cluster chosen in Run on, the form's *GPUs* field shows
  this, with the cluster's GPUs from the survey and a warning when no node has as many GPUs as asked for (the cluster
  would never start the job). A cluster that hands GPUs in another mode (LSF `-gpu "num=2:mode=exclusive_process"`)
  needs that in the lane's submit script.
* **A job's own GPUs setting** asks the cluster for that many GPUs as well (`lanes.for_jobs`): "any:N" N, a list of
  GPU numbers its length, "all" the most GPUs a node of the lane holds (from the survey; without one, the lane's
  number), "auto" the lane's number. The submission asks for the larger of that and the lane's (or the job's own lane
  resource) GPUs, on one node, and for the CPU cores in proportion: a lane of 1 GPU and 8 cores gives a job set to
  "any:4" 4 GPUs and 32 cores (`#BSUB -gpu "num=4"`, `#BSUB -n 32`), unless the job's own lane resources name the
  cores. Memory is not scaled, unless the lane gives it per core (*Memory per CPU core*, or SGE, where `h_vmem` is per
  slot). A lane of 0 GPUs
  (CPU only) and the one-GPU types above stay as they are. A chain submission (below) asks for the most any of its
  jobs asks for, and every job of it then runs on that many. For the tomography jobs that share their tilt series
  among GPUs (TomoMotionCtf, TomoReconstruct, TomoPick in template mode, TomoExtract) and the movie jobs, set *GPUs*
  to the node's GPU count, e.g. "any:4" on nodes of 4 GPUs.
* **Nodes** (*Nodes* in the form's *Where it runs*; the lane resource `hosts`, a list of node names): *Any node* (the
  default) lets the scheduler choose. *Only these nodes* keeps the job to the nodes ticked, any one of them, so the job
  waits until one of them has room. The form lists the nodes of the cluster's GPU survey (below) grouped by what they
  hold, for example "4x RTX 5000 Ada 32 GB" and "4x RTX A5000 24 GB", so that a job that needs more GPU memory (a 3D
  refinement at a large box) can be kept to the nodes with the larger cards; on a cluster with 24 GB and 32 GB cards, a
  refinement sent to a 24 GB node otherwise has to work at a smaller box. A cluster that has not been surveyed takes
  the node names typed, separated by spaces. A cluster's own default (the same control in step 3 of its settings, or
  `hosts:` in lanes.yaml) applies to every job sent there, and a job may change it, also back to *Any node*. The
  choice is a parameter of the job, as its other lane resources: it stays when the job is run again or restarted, and
  the job's header shows it ("on gpu-cluster · on nodes node07, node08 (any one)", with "(the lane's default)" when
  the job has no choice of its own). *Only these nodes* with no node ticked is refused by the form, as it would mean
  any node. Each scheduler takes it as follows:

  | kind | one node | several nodes (any one of them) |
  |---|---|---|
  | lsf | `#BSUB -m "node07"` | `#BSUB -m "node07 node08"` |
  | slurm | `#SBATCH --nodelist=node07` | `#SBATCH --exclude=` every other node of the scheduler's own node list in the survey (`sinfo`; Slurm's `--nodelist` would ask for all of them at once); refused without that list, or for a chosen node it does not name |
  | pbs | `host=node07` added to the script's `#PBS -l select=...` line; refused for a script without a select line | refused (PBS takes one node by name) |
  | sge | `#$ -l h=node07` | `#$ -l h=node07\|node08` |

  Slurm's `--exclude` names only nodes from the scheduler's own list (*Survey GPUs* asks `sinfo`): the hostname a
  lane's Test job reports may not be a name the scheduler knows, and `sbatch` refuses a whole submission whose
  `--exclude` names an unknown node. PBS Pro takes a node by name only inside a select statement (`host` is a chunk
  resource, not a job-wide one), so the built-in PBS script, which asks for its resources job-wide
  (`-l ncpus=... -l ngpus=...`), cannot take a node choice; a cluster that needs one gets a submit script of its own
  whose resources are one select line, for example `#PBS -l select=1:ncpus={cpus}:ngpus={gpus}:mem={mem_gb}gb`, to
  which Celeris adds `:host=node07`, or a script that places `{hosts}` itself. Torque's `-l nodes=` form also goes into
  a script of one's own.

  A custom lane takes nodes only when its submit script places them with `{hosts}` or `{hosts_sp}` (a script of one's
  own on a built-in kind may do the same; then no flag is added), or when its script is a Slurm script. A node name is
  letters, digits and - _ . only. A chosen node that is also on the cluster's list of *nodes left out* (below) is not
  asked for while another chosen node is not on that list (the job goes to the others); when every chosen node is on
  the list they are asked for all the same, because the user named them. The form, the dashboard's log line for the
  submission, a comment line in the submit script and the job's header say which. Without chosen nodes the list of
  nodes left out applies as before.

  *Moving nodes out of the extra flags.* A lane or job whose extra scheduler flags already place it on nodes (LSF
  `-m`, Slurm `-w` / `--nodelist` / `-x` / `--exclude`, PBS `host=`, SGE `-l h=` / `-l hostname=`) cannot also have
  chosen nodes: the scheduler would get two answers. Such a lane is refused when nodes are chosen, with a message to
  move them: delete the flag from the lane's (or the job's) extra flags and tick the same nodes under *Nodes* (for
  Slurm `--exclude` of a few broken nodes, the cluster's list of *nodes left out* does the same job). A lane that
  keeps its flag and has no chosen nodes works as before.
* **Python API**: `prj.refine3d(..., lane="gpu-cluster")`, or with the job's own resources
  `prj.run("Refine3D", ..., lane={"name": "gpu-cluster", "gpus": 2, "time": "48:00:00"})`, or kept to some nodes
  `lane={"name": "gpu-cluster", "hosts": ["node07", "node08"]}` (`"hosts": []`: any node, over the cluster's own
  default). A script that waits for the job submits it when its inputs are ready and follows it, so no dashboard is
  needed.
* **MCP**: `new_job(..., lane="gpu-cluster", resources={...})`, with `resources={"hosts": ["node07"]}` for nodes (or
  `lane={"name": "gpu-cluster", "hosts": [...]}`). `compute_lanes` lists the lanes, with each surveyed cluster's nodes
  and their GPUs, and `job_status` follows the jobs.
* **Live sessions**: a stage's jobs run where the stage's previous job ran. The 2D, ab initio and refine stages have a
  *runs on* choice for their first job. The movie stages re-queue their own jobs, which keep their lane. With
  *Live: one long job* (`live_long`, the default) each continuous stage on the lane is one cluster job for the whole
  session: the movie chain (Motion & CTF, Pick, Extract) in one submission, continuous 2D in one, continuous
  refinement in one, each fed new work while it runs through the *inbox* (below). A session of 40 movies arriving one
  at a time costs 3 submissions for these stages, whatever the number of movies, 2D
  rounds or refinement rounds. A job ends and is submitted again only when
  - its lane's time limit is near: the job ends between rounds (10 % of the limit before it, at most 15 min, at least
    1 min), is queued again as itself on the node, and goes on in one new submission from what it did (the movies and
    micrographs it has, the last 2D round's classes, the best refinement round);
  - the cluster lost or killed it: the session resumes the same jobs in one new submission, up to three times in a row
    (a job counts as having run only once its node has run it for 5 min);
  - it was stopped. A Stop on the page of one job of the movie chain cancels the whole cluster job (the other jobs are
    "stopped with" it and resumed by the session; the stopped one waits for ▶), because a submission's folder is its
    first job's.

  Each card says what its cluster job does: queued (and why: the daily limit, its inputs), waiting in the cluster's
  queue (the scheduler's reason), or running on which node and since when, when the node last took new work from the
  inbox, and how often it went on past a time limit. A stage is refused on a lane whose most recent job reported other
  Celeris code on its node than the dashboard's (`run_code`; `cluster.lane_code_problem`), and the node refuses to run
  a fed job with other code: the inbox and the job's loops are written for one version.

  Measured on a real cluster (LSF, one GPU per job): 60 beta-galactosidase movies
  of EMPIAR-10204 (49 frames, 0.885 Å/px, 200 kV) were copied into the Import folder at 1.5 movies per minute
  (by a replay script), with the movie chain on a 30 min limit and the 2D, ab initio and refine stages on a 4 h
  limit (2D first round at 6,000 particles, then every 4,000; ab
  initio and refinement at 4,000 selected particles; D2 given). The session made 5 submissions: the movie chain, the
  continuous 2D job, the movie chain again at its time limit, the ab initio job and the continuous refinement. Each
  waited 5 s in the queue. The first micrograph was written 90 s after the first movie arrived; over all 60 movies a
  movie reached the node and came back as a micrograph in 21 s (median; 90th percentile 37 s, of which about 6 s is
  motion correction and CTF fitting). The 2D job ran 5 rounds (6,004 to 12,857 particles, 71-211 s each), the first
  finished 18 min after the first movie; the refinement's first round finished 45 min after the first movie, and its
  round after the collection ended 16 min after the last movie. Every movie was motion-corrected; Pick and Extract took 58, the micrograph gate
  leaving out two whose defocus (2,930 and 2,846 Å) was under the panel's 3,000 Å limit. A movie chain that reaches
  its time limit is ended by the node between passes and continued in a new submission: in a second session (20
  movies at 1.2 per minute, movie chain on a 15 min limit) the node ended the chain 13.6 min after it started, the
  continuation was submitted 6 s later and finished the 20 movies: 2 submissions, each card reporting "went on past
  the cluster's time limit 1 time".

  A lane whose cluster cannot hold a job for a session (a short maximum time, a queue that preempts) sets `live_long`
  off. Then a movie stage is submitted again for new movies at most every *Live: submit every (s)*
  (`live_every_s`, default 3600 s) after its last submission, or as soon as *Live: batch (movies)* (`live_batch`,
  default 200) new movies wait, and once more for the remaining movies when the collection is over; its card shows the
  time of the next submission. 2D and refinement then run a cluster job per round.
* **The inbox** (`cluster.feed`, `cluster._Inbox`): a node works on a copy of the catalog made at submission, which
  never sees what happens after it - new movies, its inputs' new rows, the session's pause. While a job that takes new
  work runs on a node (a Live job, a streaming Class2D, or a job following an input that runs elsewhere), the
  dashboard's cluster poll writes `cluster/inbox.db` in the submission's folder at most every 5 s when something
  changed: the jobs rows changed since the node's last report, the movies it lacks, the micrograph / pick / particle
  chunk rows of other jobs it lacks (rows added since: appended; a job whose rows changed otherwise: all of them
  again), and the session's values of the node's own jobs (pause, end, rules, the next refinement round, a picking
  threshold). The file is written whole on the dashboard machine and renamed into place. The node looks for a new one
  every 3 s, merges it into its catalog copy in one transaction (never the rows of the jobs it runs), and reports
  what its copy then holds in `cluster/inbox_ack.json` - counts and checksums per job and table - which is what the
  next inbox is computed against. An inbox read cut short (sshfs reporting a just-replaced file's old size) fails the
  database check and is read again the next time.

Each project submits at most *Submissions per day* (`max_submits_day`, default 50) scripts to a lane in any 24 hours;
each part of a movie chain and each resubmission of a stuck job counts. Every submission is recorded in the catalog's
audit trail (`cluster.submitted`). At the limit a ready job waits in the queue and its card says when the next
submission is possible; a movie chain submitted near the limit is split into fewer parts. The limit protects a
scheduler that is shared by many users, which can lose jobs when it receives thousands of submissions.

Jobs that wait for user input or that add jobs or movies while they run stay on this machine: Import,
ImportParticles, Select, Curate, ManualPick, ReviewPicks, FilamentPick. A streaming Class2D (which classifies while its
extraction runs) also stays on this machine.

A movie job submitted together with the movie jobs queued directly after it on the same lane (MotionCtf -> Pick ->
Extract) runs them in one cluster job and reads each movie once, as on this machine; a movie job kept to other nodes
(*Nodes*) than the first one ends that chain and is submitted on its own. Jobs queued on each other on the
same lane with the same resources (Refine3D -> CtfRefine -> Refine3D -> Polish ...) also go in one submission, up to
the lane's *chain* (8). They run one after another on the node: the dashboard shows the job the node runs now as
running, with the last line of its own run log and the node's GPU use, and the jobs after it as waiting in the same
cluster job. Each job's end is taken in when it happens, not when the whole submission ends: a finished job lets the
jobs queued on it start, and a failed one is shown failed with its error at the next poll. Where two jobs are queued on
the same job, the chain ends, so that the two run side by side. If one job fails, the jobs queued on it in the same
submission fail at once with "not started: ... did not finish". With *pack* on (lane setting, off by default), jobs
that do not wait for each other but are ready together on the same lane with the same resources (for example a series
of template searches on one set of tomograms) also go in one submission, up to *chain*, and run one after another; a
failed job then stops only the jobs queued on it, and the others go on. **Stop** on any of them cancels
the cluster job and therefore all of them. **Run again** / **Restart** keeps the lane and resources. When a copy made
by **Run again** cannot keep them (the lane was deleted, the job type now runs only on this machine, its nodes are
refused), the copy runs on this machine, and the dashboard says so at once and in the copy's run log.

With *movie_parts* N (set on the lane, or as a job's own resource: `lane={"name": "gpu-cluster", "movie_parts": 8}`),
a movie chain with at least 10 movies per part remaining is submitted as N cluster jobs at once. Each part processes
its share of the movies (assigned round-robin and written to `cluster/partNN/movies.json`) with the lane's GPUs.
A movie chain also shares its movies among the GPUs of one cluster job (one worker per GPU); parts spread it over
several nodes. Each
part publishes its own `cluster/partNN/progress.db` (its micrographs, picks and particles appear while it runs) and
`exit.json`. The part that ends last merges the rows of the others into its catalog copy, finishes the jobs
(summaries, tables, figures) and writes the chain's `cluster/exit.json`. A part that fails, or that the cluster loses,
does not stop the others. When all parts have ended, the chain fails with the reason, the completed work is kept, and
running the chain again processes only the remaining movies. Stop cancels all parts.

## While it runs

The job list and the job page show the lane, the cluster's job ID and the job's state, for example *queued on
gpu-cluster*, *pending in partition gpu (behind jobs with a higher priority)* / *pending in queue gpu (waiting for free
GPUs: ...)* (the scheduler's own reason in plain words, from Slurm or LSF's `pend_reason`), *running on node12 · [3d]
particles it 3/10 · GPUs 95 %* (its last log line and the use of its GPUs), or *dispatched to node12: not started and no
output for 312 s*. The cluster is queried about each lane's jobs at most every `poll_s` seconds (30 by default). The job
folder contains `jNNN_submit.sh`, the cluster's output `jNNN_cluster.log` (linked from the job page) and `cluster/`.

* **Stop** cancels the job on the cluster (`scancel` / `bkill` / `qdel`), and the job is marked stopped. What the job
  had published by then (micrographs, picks, particles) is read in first.
* A job that the cluster ends before it reports back (**time limit, out of memory, node failure, cancelled there**)
  is marked failed with the cluster's reason (from `sacct`, `bjobs -l`, `qstat -x`, `qacct`) and the end of its log.
  Jobs queued on it fail as well. Work completed before the failure (for example a movie chain's micrographs) is kept.
* No results are lost if the dashboard is not running. The job writes its results into its folder, and the dashboard
  (or a script waiting for the job) reads them in when it next checks.

## When something goes wrong

The cluster, not the dashboard, decides how a cluster job ends. A job is concluded only by its `exit.json`, by Stop, or
by the cluster no longer listing it; any other path that marks it failed (an input that seemed to fail, a check made
while the dashboard restarted) is undone.

* **A job marked failed while it still runs on the cluster.** The dashboard keeps asking the cluster about such a job.
  When the cluster still lists it, or its `exit.json` appears, the job is marked running again and followed; the job
  page notes when and why (`cluster_reattached` in its parameters), and the jobs that had failed because of it ("input
  ... did not finish") are queued again. While a job is in this state, Delete, Restart and Change settings are refused,
  since they would move or replace a folder that a node is still writing into.
* **A job the cluster lost.** A job that the cluster no longer lists and that has written no `exit.json` within 90 s is
  marked failed with the reason "lost". It stays watched for 6 hours: an `exit.json` that arrives late (a network file
  system that delays it, a scheduler that forgot a job that then finished) still completes the job.
* **A cluster job that is cancelled or reaches a limit.** The node runner catches the scheduler's signals (`SIGINT`,
  `SIGTERM`, `SIGUSR2`, `SIGXCPU`, `SIGHUP`; LSF's `bkill` sends `SIGINT` first, Slurm sends `SIGTERM` before a time
  limit), publishes its last catalog copy and writes `exit.json` with the signal's name before it exits. The
  dashboard waits up to 90 s for the cluster's own reason (time limit, memory) and adds it to the error.
* **Resume and Run again after a failure.** Before a job is resubmitted, the dashboard reads in what the previous
  cluster run left in `cluster/` (its last `progress.db`, or each part's), so a movie chain resumed after a failed part
  processes only the movies that no part finished. A job that may still run on the cluster is asked about first: when
  the cluster still lists it, Resume follows it instead of submitting it again.
* **The reason stays visible.** The error of a failed cluster job is kept in the job's parameters (`cluster_error`) as
  well as in its summary, so a node that rewrites the summary afterwards does not erase it. A resumed job's page shows
  how its previous run ended.
* **A submission cut off.** A job is marked as submitted in the catalog before the scheduler is asked. When the
  dashboard stops between the two, the next dashboard finds the cluster's job ID in `cluster/started.json` (the node
  runner records `SLURM_JOB_ID`, `LSB_JOBID`, `PBS_JOBID` or `JOB_ID`) and follows the job; a job that has not started
  within 10 min is marked failed with the reason "the submission did not finish". An `exit.json` from an earlier run of
  the same job is never taken for the new run's.
* **A submission whose answer was lost.** A submit command can fail after the scheduler has accepted the job: the
  scheduler's own time-out (Slurm: "Socket timed out on send/recv operation"), a login that drops after the command
  ran, no answer within 60 s, or a success without a job ID in its output. Such a job is not marked failed, because
  the cluster may run it. On Slurm, LSF and PBS lanes that use the scheduler's standard commands, the scheduler is
  asked for the unfinished jobs of your account with the submission's name
  (`celeris_<project folder>_<tag>_<job number>_<attempt>`: the tag is 12 characters derived from the project
  folder's resolved path, so that two projects in folders of the same name do not share names, and the attempt is 6
  characters that differ for each submission of a job; `squeue -u <you> --name`, `bjobs -u <you> -J`,
  `qselect -u <you> -N`). The name is recorded with the job when it is submitted, and only a job with exactly that
  name is taken. The scheduler is asked in this way only when the lane's submit script carries `{job_name}`. A job
  found there is followed under its ID. When the scheduler lists
  none (asked again for one minute), the job fails as not submitted, and running it again is safe. On a lane that
  cannot be asked by name (SGE, your own commands, a lane with its own submit or status command), the job stays in
  the state *submitting* and is followed from the ID its node writes when it starts. A job that has not reported
  within 10 min is marked failed; the message gives the name to look for on the cluster and asks to cancel that job
  before the job is run again. A job that starts on the cluster after this is followed again for up to 6 h after its
  submission, also when Restart is pressed. A movie chain submitted in parts has no such report and fails at once with
  the names of the parts to look for. A refusal that the scheduler states (an unknown partition, a limit) fails the
  job at once, as before.
* **Stop of a job with no cluster ID recorded.** A job stopped while it is in the state *submitting* (its submit
  command still runs, its answer was lost, or the dashboard ended during the submission) has no ID to cancel. Stop
  cancels the cluster job that the job's node has reported, and the unfinished jobs that the scheduler lists under
  the submission's name. When neither exists yet, the stopped job is checked at each poll of its lane: a cluster job
  of it is cancelled as soon as its node reports or the scheduler lists the name. Stop also removes the catalog
  copy of the submission, so that a cluster job of it that starts later ends at once and writes nothing into the
  job's folder. The checks end when the submitted job (each part of a movie chain submitted in parts) was cancelled,
  or when the scheduler has listed none for 2 min after the stop (on a lane that cannot be asked by name: 2 min
  after the stop). When the scheduler cannot be reached, or its cancel command keeps failing, the checks go on for
  10 min; the stop then ends as *could not be confirmed*, and the job's message gives the name or ID to look for on
  the cluster. A cluster job whose cancel failed stays to be looked for until a cancel goes through, and a stop whose
  lane was removed meanwhile ends as *could not be confirmed* at once. Until the checks end, Resume, Restart and Delete are refused with that reason, for the job and for
  the jobs that were submitted with it in one cluster job, because the stopped submission and a new one would write
  into the same folder. After the checks have ended the job can be run again. A job whose stop could not be confirmed
  asks first: Restart, Resume, Finalize and a change of its settings show the message with the cluster job to look
  for, and go on only when the button *I checked the cluster for that job: continue* is pressed. From Python and
  through MCP the same step takes `acknowledge=True` (`rerun`, `resume`, `finalize`; `resume_job`, `finalize_job`)
  and is refused with the message without it. The confirmation is written to the audit trail and clears the message.
  A Stop pressed at any moment of a submission stays a stop: each step of the submission is written only while the
  job still runs in that same submission, and a job that the submit command had already sent is cancelled.
* **Characters in the project's path.** The project folder's path, as the nodes see it, is written into the submit
  script, which is shell text built from a template that you can edit. A path may therefore hold letters, digits,
  spaces, parentheses and `_ @ % + = : , . / -` only. A job of a project whose path holds another character (a quote, `$`, a
  backquote, a backslash, a square bracket or brace, `;`, `&`, `|`, `*`, a line break) is not submitted, and its
  message names the characters; a symbolic link to the project folder under a plain name can be opened instead. The
  same message appears earlier: with the lane on the Compute & storage page, under *Where it runs* in the New job
  form, when a job is made for the lane or moved to it, and when the lane's Test is started. On LSF a path that
  holds `%J` or `%I` is refused as well, because LSF replaces these in the name of a job's output file.
* **Two dashboards or scripts on one project.** Only one process follows a project's cluster jobs at a time (a lease
  in `<project>/.cluster_follower.json`, renewed every 20 s, taken over after 60 s or when its process has ended on
  the same host), so two dashboards do not both ingest or fail the same job.
* **The dashboard machine's own view of a job.** Values that this machine owns are never overwritten by the node's
  copy: the lane and cluster fields, a live session's pause / end, and a picking threshold changed while the job ran.

## Throughput on a cluster

The following costs arise on a cluster but not on the local machine, each with a remedy. They were measured on an LSF
cluster whose home and project folders are on BeeGFS, driven from a workstation through ssh to the login node.

* **A login that initialises conda.** Every scheduler command sent through `ssh login-node` runs the login's
  `~/.bashrc`. With a `.bashrc` that runs `conda shell.bash hook`, each command took 8.3 s (`bjobs` itself 0.2 s).
  Each submission, status query and finished-jobs query incurred this cost, and the dashboard's queue waits for them.
  Give the lane a *shell* (`ssh -T login-node bash --norc --noprofile -s`) and the commands without `ssh`. This needs
  one login, after which each command takes 0.2 s.
* **Python and PyTorch on a network file system.** Importing Celeris with PyTorch from an environment on BeeGFS took
  10-40 s on a node that had not run it recently (5 s when cached), and CUDA initialisation took 6 s more. A 17 GB
  ROCm environment on GPFS took 381 s on first import and 113 s on the second on the same node (the Slurm test under
  *Tested*): set the lane's `stuck_s` above such start-up times. Call the
  environment's Python by its full path instead of using `conda activate` in the setup lines, which starts `conda`
  again. Jobs queued on each other go in one submission (*chain*), so a refinement -> CTF refinement -> refinement ->
  polishing chain pays the start-up cost once.
* **The wait between jobs.** Each submission waits for the dashboard to detect that its input has finished (checked
  every 3 s), for the scheduler to start it, and for Python to start. This amounts to 30-60 s per job for separate
  submissions and a few seconds within a chain.
* **One GPU per movie job.** Motion correction, picking and extraction each use one GPU, so a large movie set takes as
  long as on a single cluster GPU, unless the chain runs in parts (*movie_parts*, above) on as many GPUs at once.
* **No `$TMPDIR` on the nodes.** A lane scratch folder of `$TMPDIR` is then empty, which turns scratch off. Give a
  folder on the node's own disk instead (for example `/tmp/celeris_scratch_<you>`, with a size limit). It persists
  between jobs, so the next job on that node reads the particle stacks from there.
* **Clocks.** The clocks of the nodes may differ from that of the dashboard machine (on the LSF cluster below, the
  login node, a GPU node and the file system's modification times were up to about 2 min apart). Run times are
  measured on the node (start to finish), but "since" times shown in the dashboard can be off by that amount. Waits
  that decide how a job ended run on the dashboard's own clock; the one comparison of a node's time stamp with it (is
  `started.json` this submission's?) allows 10 min.
* **The dashboard's environment.** `bsub` and `sbatch` (`--export=ALL`, the default) give the job the environment of
  the process that submits it. The job script unsets `CELERIS_DEVICE` before the lane's setup lines, so a dashboard
  started with `CELERIS_DEVICE=cpu` on a login node without a GPU does not make its cluster jobs run on the nodes'
  CPUs; a lane that should run on CPUs sets it in its setup lines.
* **A node that accepts jobs and never starts them.** The scheduler reports the job as running, but nothing happens
  (observed on LSF: state RUN, no memory used, "Not yet started" in `bpeek`, for 40 minutes). Every job's node runner
  writes `cluster/started.json` as soon as Python starts on the node, and the job script prints a line
  (`[celeris] job script started on <node>`) before the lane's setup lines. A job that the scheduler has reported as
  running for `stuck_s` seconds (lane setting, 300 by default) without `started.json` and without any growth of its
  log is considered stuck; each new line in the log restarts that time, so slow setup lines that print are not
  mistaken for a broken node. Its node is added to the cluster's list of *nodes left out* (Project >
  Compute & storage, on the cluster's card, with **Use again**; `avoid_hosts` in the lane's settings). The job, or
  only the stuck parts of a movie chain, is cancelled and submitted again excluding that node (LSF
  `-R "select[hname!='node']"`, Slurm `--exclude=`, SGE `-l h=!(...)`; for PBS, supply your own flag), at most twice.
  A job kept to chosen nodes (*Nodes*, above) goes again only to its chosen nodes that are not on the list; when every
  chosen node is on it (always so for a job kept to one node), the job is not submitted again but cancelled and
  failed, with a message that names the node and asks for other nodes to be chosen (or for the node to be taken off
  the list with **Use again** once it works).
  The previous attempt's log is kept as `jNNN_cluster.log.1`.
  The job's state reports what happened. Setup lines that stay silent for minutes need a larger `stuck_s`: on a
  Slurm cluster whose environments lie on GPFS, a check script in the setup lines that imported torch from a 17 GB ROCm
  environment took 260 s on a node that had not read the environment before (12 GB of libraries read), and the node
  runner's `started.json` came 389 s after the job began; with a 300 s `stuck_s` two healthy nodes were left out
  before the third attempt ran. LSF usually writes a job's output only when the job ends, so there the log
  does not show progress and a job is stuck when no `started.json` appears within `stuck_s`.

Measurements on beta-galactosidase (EMPIAR-10204), with cluster nodes carrying RTX 4500 Ada / A5000 GPUs compared with
one RTX 5090 workstation:

- The 24-movie tutorial chain (MotionCtf ... Polish -> Refine3D, one GPU per job) took 10.8 min of compute on the
  workstation and 30.7 min on the cluster with one GPU per job (the cluster GPUs were 2-4× slower per job). From the
  first submission to the final map it took 39.9 min with one submission per job and one ssh login per command, and
  32.4 min with the open shell and chains. Both reached the same map.
- The whole data set (1,338 movies, 348,241 particles), with 8 movie parts and 4 GPUs per 2D / 3D job: motion
  correction ~150 movies / min, picking and extraction ~400 micrographs / min, 2D classification of all particles
  (100 classes) 3.5 min, refinement of 153,000 particles in 17 min, then CTF refinement and refinement in one
  submission. From the last movie to the final map took 58 min.

## The dashboard on a compute node (Open OnDemand)

Sites that run Open OnDemand can offer the dashboard itself as an interactive app: the dashboard then runs as a
batch job on a compute node, its jobs run on that node's GPUs, and the browser reaches it through Open OnDemand's
node proxy. The app is the folder `ondemand/celeris` of the source repository; its `README.md` describes the
installation for administrators (the cluster's name, the proxy's `host_regex`, and the scheduler requests).

The session form asks for the `celeris-web` command (by default where the installer puts it), modules to load, a
project folder, the account and partition, GPUs, CPU cores, memory and hours, and an acknowledgement of the terms of
use. The session's button logs in with a password made for that session.

A dashboard behind any reverse proxy that serves it below a path is started with that path:

```
celeris-web --host 0.0.0.0 --port 8765 --base-url /rnode/node12/8765 --password-file ~/.config/celeris/web_password
```

(or `CELERIS_BASE_URL=/rnode/node12/8765`). The dashboard accepts requests with or without the path (a proxy may
remove it or keep it) and puts the path on the absolute addresses in its pages, scripts, redirects and cookies.

Jobs of such a session end when the session's time ends. Jobs sent from it to a cluster lane continue on their own
nodes; their results are read in when the project is opened again.

## Tested

The cluster code is tested against stand-ins for every scheduler's commands (`tests/fake_sched/`, in
`tests/test_cluster.py`). The stand-ins run the scripts in the background on the test machine and report them in each
scheduler's own output format, including jobs killed for exceeding time or memory limits.

Slurm was also tested on a real installation (Slurm 20, one node, in a container with the project mounted at the same
path): the lane test, job submission, following jobs through `squeue` / `sacct`, reading in their results, a job
cancelled on the cluster failing with Slurm's reason, and Stop cancelling with `scancel`.

LSF was tested on a real installation as well (IBM Spectrum LSF 10.1, nodes with 4 × 24 GB GPUs, project and
environment on BeeGFS, the dashboard on a workstation outside the cluster through an ssh login node and an sshfs
mount): the beta-galactosidase tutorial set (EMPIAR-10204, 24 movies) from MotionCtf to the final map, and the
whole set (1,338 movies) with movie chains in 8 parts and 2D / 3D jobs on 4 GPUs.

A lane to another computer over ssh (the *custom* example above) was tested once: the dashboard
machine a Linux environment under Windows (WSL2) with the project on a Windows drive, the other computer a notebook
with an Apple M4 Pro (macOS 26, PyTorch 2.15 on MPS) mounting that drive over SMB at another path. The lane test
reported the notebook's Python, Celeris and GPU; a Reconstruct job of 7,460 beta-galactosidase particles (240 px,
D2) submitted to the lane finished there, and its map, figures and summary were read back into the
project on the dashboard machine. A restart of the dashboard machine fails the job then running, and the share must
then be mounted again on the notebook before the next job.

One project on three kinds of hardware was tested on a Slurm cluster with partitions of NVIDIA, AMD
and CPU-only nodes: the project on the cluster's GPFS scratch, the queue driven from a CPU node through the Python API,
three lanes with an environment each (CPU: PyTorch 2.15 CPU build, 2.9 GB on NFS; CUDA: PyTorch 2.11 + CUDA 12.8,
8.7 GB on NFS; ROCm: PyTorch 2.13 + ROCm 7.1, 17 GB on GPFS). The 24 beta-galactosidase tutorial movies (EMPIAR-10204)
went through jobs that alternate between the lanes, each reading the previous one's output in the same project:

| Job | Lane (device) | Time | Result |
|---|---|---|---|
| MotionCtf | ROCm (AMD Instinct MI100) | 278 s | 24 micrographs, CTF fit 3.35 Å (median) |
| Pick | CPU (16 cores) | 104 s | 5,063 picks |
| Extract | ROCm | 183 s | 5,063 particles |
| Class2D, 20 classes | CPU | stopped at the 1.5 h time limit | 9 of 25 iterations, ~13 min each |
| Class2D, 20 classes | ROCm | 192 s (25 iterations 156 s) | |
| InitialModel (D2) | ROCm | 205 s | 5.86 Å |
| Refine3D (D2) | ROCm | 318 s | 3.02 Å (3.01 interpolated) |
| Reconstruct at the Refine3D's poses | ROCm | 80 s | 3.02 Å |
| Reconstruct at the same poses | CPU | 437 s | 3.02 Å |
| Sharpen | CPU | 18 s | 3.04 Å |
| MotionCtf -> Pick -> Extract (one chain) | CUDA (RTX PRO 6000 Blackwell, MIG 2g.48gb) | 4.1 min in all | 5,376 particles |
| Class2D of the ROCm extraction | CUDA | 50 s (25 iterations 35 s) | |

The results agree across the devices. The CUDA and ROCm micrographs of each movie correlate at 0.99989 or more, with
the same defocus (median difference 0 Å, at most 0.002 Å). Of the CPU lane's picks (made on the ROCm micrographs), 86 %
lie within 10 Å of a pick of the CUDA chain. The ROCm and CUDA Class2D runs of the same 5,063 particles place 82 % of
them in matched classes (adjusted Rand index 0.72), and the matched class averages correlate at a median of 0.992
(0.959 at worst, after an in-plane rotation). The ROCm and CPU Reconstructs at the same poses have a map correlation of
0.998 and an FSC above 0.143 to 2.36 Å; the ROCm job chose a smaller box from the MI100's 32 GB (330 px at 1.21 Å/px
against 450 px at 0.885 Å/px on the CPU), with the same resolution.

The time from the start of a cluster job to the start of Celeris on its node depended on the environment: 16-44 s for
the CPU environment, 51 s for the CUDA one, and 159-657 s for the ROCm one on GPFS (on one node of the MI100 partition
every start took 5-11 min, and one Class2D there stopped responding during the loading of its particles and ended with
exit code 7; the same job ran without fault on another node). On one CPU node, importing PyTorch and Celeris took 69 s
the first time and 2.8 s the second from the CUDA environment, and 381 s and 113 s from the ROCm environment. Such
start-up times exceed the default `stuck_s`. Give a lane whose environment is
large and on a network file system a `stuck_s` of 900 s or more, and keep its setup lines free of slow checks.

The NVIDIA lane's one submission waited 17 min in the queue; the MI100 and CPU partitions started jobs within
minutes (one MI100 chain waited 1 h 23 min for a node while one node was left out).
Running a job inline through the API (`run(..., inline=True)`) on a node without a GPU stops with "no GPU visible"
unless `CELERIS_DEVICE=cpu` is set: Celeris does not fall back to the CPU by itself. An arm64 environment (aarch64
wheels of the same packages, installed from an x86 node) was built but not run: arm64 has not been tested.

Faults are tested against the stand-ins in `tests/test_cluster_faults.py`: a job marked failed on the dashboard machine
while the cluster runs it, a movie chain resumed after one of its parts was cancelled, a node runner sent `SIGTERM`, a
part that reports its failure, a submission cut off before its cluster ID was recorded (with the node's clock a minute
behind), an earlier run's `exit.json` and `started.json`, a job given up as lost whose `exit.json` comes late, two
followers of one project, and the dashboard's own keys and error message against the node's copies.

On the LSF installation the same faults were injected into a project of the 24 beta-galactosidase movies (lane with
*movie_parts* 2, dashboard on the login node, 6 submissions in all):

- MotionCtf -> Pick -> Extract ran as 2 parts of 12 movies. One part was cancelled with `bkill` after it had published
  4 micrographs; its node runner reported "the node runner was sent SIGINT" in `exit.json`. The dashboard was stopped
  and started again (23 s down) while the other part ran. When that part had finished, the three jobs were marked failed
  with the cancelled part's reason in their error, and the catalog held 16 micrographs, 16 pick sets and 3,269
  particles. Resume submitted one cluster job for the 8 remaining movies; the chain finished with 24 micrographs and
  4,972 particles.
- A running Class2D was marked failed from the dashboard machine 30 s after its node runner started. The dashboard followed it again within 25 s ("the cluster still runs
  it"). The dashboard was then stopped and started again (25 s down) while the job ran; Stop cancelled it with `bkill`
  ("stopped by the user (cluster job ... cancelled)"), and Restart ran it to the end (25 iterations in 30 s).
- A dashboard started with `CELERIS_DEVICE=cpu` passes the variable on through `bsub`; the job script unsets it, so a
  Class2D submitted by that dashboard ran on the node's GPU (27 s).

PBS and SGE are tested only against the stand-ins. Their real output may differ by version and site, and a lane can
override every command.
