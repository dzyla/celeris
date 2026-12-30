# One project on several computers

A Celeris project can send its jobs to other computers: a workstation with an NVIDIA or AMD GPU, a notebook with an
Apple GPU, or a cluster. The project stays one folder with one catalog. This page describes the arrangement for a
second computer without a batch scheduler; clusters are described in [Compute & storage](clusters.md), and the
operating systems and GPU backends that Celeris runs on in [Portability](portability.md).

## How it works

* One computer drives the project: the one that runs the dashboard (or the script, or the MCP server). It is the only
  computer that writes the catalog (`project.db`).
* Every other computer is a *lane*. A job sent to a lane is started there by a command of the driving computer (for
  a second computer: over ssh). It reads the project folder through a mount and writes its maps, figures, logs and
  tables into its own job folder.
* A job on a lane never opens the project's catalog. It works on a copy that the driving computer placed in the job
  folder and publishes its progress there as files, which the driving computer reads back. SQLite's write-ahead log
  does not work across machines, and file locking on network file systems is not reliable enough for a shared
  catalog, so two computers cannot both drive one project.
* The two computers may see the project folder under different paths. The lane's *path mapping* translates them.
* The architecture of the other computer does not matter to the project: the job's results are ordinary files, and
  the job itself runs on whatever backend that computer's PyTorch provides (CUDA, ROCm, XPU, MPS or the CPU).

## What is needed

1. The project folder (and the movies, when movie jobs are to run there) mounted on the other computer, readable
   and writable.
2. Celeris of the same version on the other computer, with a PyTorch for its GPU.
3. A login from the driving computer to the other computer by ssh without a password prompt (a key).
4. A lane that names the three.

## Step 1: mount the project folder on the other computer

Any network file system that both computers support will do. Three common cases:

**The project is on a Windows drive (also when the dashboard runs in WSL2).** Share the drive or the folder in
Windows (Properties > Sharing). The other computer logs in with a Windows account and its password. An account that
signs in to Windows only with Windows Hello (a PIN, a fingerprint) has no password that the share accepts; the
simplest solution is a local account made for the share, in an administrator PowerShell:

```
net user sharename "a-password" /add
```

On macOS the share is then mounted from a terminal (also over ssh, without the desktop):

```
mkdir -p ~/mnt/data
mount_smbfs //sharename@192.0.2.10/E ~/mnt/data
```

On Linux: `sudo mount -t cifs //192.0.2.10/E /mnt/data -o username=sharename,uid=$(id -u),gid=$(id -g)`.

**The project is on a Linux computer.** Mount it with sshfs (`sshfs -o reconnect,ServerAliveInterval=15
host:/data ~/mnt/data`; without `follow_symlinks`) or export it with NFS.

**Both computers already mount the same file server.** Nothing to do; if the mount points differ, the path mapping
of step 3 names both.

Check on the other computer that the project is listed and that a file can be created and removed in it. A share
mounted from a terminal is lost when either computer restarts, and must be mounted again before the next job.

## Step 2: Celeris on the other computer

Install Celeris there as on any computer of its kind ([Apple Silicon](apple-silicon-guide.md),
[AMD](amd-gpu-guide.md), [Intel](intel-gpu-guide.md), or the [installation guide](install.md) for NVIDIA). The version must be that of the
driving computer: after an update of one, update the other.

## Step 3: the lane

Add the lane on the dashboard (Project > Compute & storage > Add a cluster, kind *Your own commands*) or in the
user's lanes file (`~/.config/celeris/lanes.yaml`):

```yaml
lanes:
  - name: notebook
    kind: custom
    gpus: 1
    setup: |
      export PYTHONPATH=/Users/me/celeris
    python: /Users/me/venvs/celeris/bin/python
    path_map: [["/mnt/e", "/Users/me/mnt/data"]]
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

* `path_map` pairs a folder as the driving computer sees it with the same folder as the other computer sees it. Map
  a folder that contains the project and, for movie jobs, the movies.
* `setup` and `python` must give a Python that can `import celeris` on the other computer.
* `submit` starts the job script there in the background and prints its process ID, which is the job's ID on the
  lane. `status` reports whether that process still runs. Whether the job succeeded is read from the job folder
  (`cluster/exit.json`), not from these commands.

Then run the lane's test (the **Test** button of the lane, or `celeris.cluster.test_lane`). It submits a small job
that reports the other computer's host name, Python, Celeris version, PyTorch and GPUs. A test that does not come
back names what failed; *If the test fails* in [Compute & storage](clusters.md) lists the usual causes.

## Step 4: run a job there

* Dashboard: every job form has **Run on**; choose the lane. The choice is remembered per job type.
* Python: `prj.run("Reconstruct", particles=52, poses=53, sym="D2", lane="notebook")`.

The job appears in the project like any other. While it runs, its log and progress are shown from the files it
publishes; when it ends, its results are read into the catalog.

## Limits

* **One driving computer.** Do not open the project with a dashboard (or a script that queues jobs) on the other
  computer while the first drives it: the catalog must have one writer. To drive the project from another computer,
  stop the first.
* **The lane does not count the other computer's jobs.** Two jobs submitted together share its GPU memory, and on a
  computer with little of it the second fails with an out-of-memory error. Submit one job at a time, or one after
  the other finishes.
* **Sleep.** A computer that goes to sleep stops its jobs until it wakes; a notebook on battery sleeps sooner. On
  macOS, `caffeinate -i` in front of the script in the submit command prevents idle sleep while the job runs.
* **Restarts.** A restart of the driving computer fails the job that was running on the lane (run it again
  afterwards); a restart of either computer loses a share mounted from a terminal.
* **Movies and other absolute paths.** Paths in a job's settings (a gain reference, a mask file) are translated by
  the path mapping only when they lie under a mapped folder.
* **Speed of the mount.** Particle stacks are read through the mount. Scratch on the other computer
  (`scratch` in the lane) copies them to its own disk first.

## Tested

One arrangement has been tested: the driving computer a Linux environment under Windows (WSL2) with the
project on a Windows drive; the other computer a notebook with an Apple M4 Pro (macOS 26, PyTorch 2.15 on MPS)
mounting that drive over SMB at another path, logged in to by ssh only.

| Step | Result |
|---|---|
| Lane test | the notebook's Python, Celeris and PyTorch versions and its GPU reported back |
| Reconstruct, 7,460 beta-galactosidase particles (RELION tutorial data, EMPIAR-10204; 240 px at 0.885 Å/px, D2) at the poses of a refinement made on the driving computer | finished on the notebook; map, figures, log and summary read back into the project |
| The same particles and poses in a project on the notebook's own disk | the same resolution (corrected masked FSC 0.143) as through the lane |

Not tested: a Windows computer or an AMD or Intel GPU as the computer that runs the lane's job; movie jobs on such a
lane; NFS and sshfs mounts in this arrangement (sshfs is tested with a cluster, see [Compute & storage](clusters.md)).
A restart of the driving computer fails the job then running, and the share must then be mounted again on the
notebook; a second job started on the notebook while another used its GPU ran out of memory.
