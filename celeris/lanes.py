# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Compute lanes: where a queued job runs. "local" is this machine (a process of its own, scheduler.start, on the GPUs
scheduler.place gives it); every other lane is a batch cluster (Slurm, LSF, PBS / Torque, SGE, or commands of your own)
that a job is submitted to (cluster.py) through a submission script template. docs/clusters.md is the
user's guide.

Lanes come from two places, merged by name (the user's lane wins):
  user      ~/.config/celeris/lanes.yaml (CELERIS_LANES names another file): every project of this user
  project   project.json "lanes": this project only (e.g. its own account or partition)

A project's lane may set resources (queue, account, gpus, cpus, mem_gb, time, scratch, path_map, poll_s, chain, pack,
movie_parts, max_submits_day, live_long, live_every_s, live_batch) freely. Commands it carries (COMMAND_FIELDS: template, submit,
status, final, cancel, shell, setup, python, extra, job_id, parse; a scratch value that is not a plain path) run only
after this OS account approved them once: the approval is a fingerprint of exactly those fields kept in the user's own
Celeris folder (CELERIS_CONFIG_DIR, approved_lanes.json), so a changed command asks again. Until then the lane
carries "approval" (what to approve), jobs are not queued on it, its queued jobs wait, and no command of it runs
(require_approved). A project folder is often writable by others (a lab group) or copied from someone: opening it would
run its lanes' commands. Approve on the dashboard (Compute & storage, or the job form's Run on) or
with `celeris lanes approve PROJECT`.

    local:                     # the dashboard machine's own job processes (Project > Compute & storage, This machine)
      scratch: /scratch/local  # local cache for particle stacks (scratch.py), every project; a project's own setting
      scratch_gb: 200          # (project.json "scratch") wins, CELERIS_SCRATCH / CELERIS_SCRATCH_GB over both
      gpu_locks: /var/tmp/x    # the machine's GPU ledger (gpulock.py): a local folder, or off; CELERIS_GPU_LOCKS over it
      update_check: false      # the dashboard's look for a new version (selfupdate.py); CELERIS_UPDATE_CHECK over it
      update_requests: true    # let scripts and agents update the dashboard (celeris web update); CELERIS_UPDATE_REQUESTS over it
      update_signed: true      # an update takes only a commit whose signature this account's git trusts; CELERIS_UPDATE_SIGNED over it
    lanes:
      - name: gpu-cluster
        kind: slurm            # slurm / lsf / pbs / sge / custom
        queue: gpu             # partition (Slurm), queue (LSF, PBS, SGE)
        account: mylab
        gpus: 1                # per job; a job's form may ask for more (or 0: a CPU-only map job)
        cpus: 8
        mem_gb: 64
        mem_per_cpu_gb: 0      # over 0: memory per CPU core instead of mem_gb (Slurm: --mem-per-cpu; else x cpus)
        time: "24:00:00"
        extra: ""              # more scheduler flags, one per line (e.g. --qos=high)
        setup: |               # lines run on the node before the job (modules, conda, the Python to use)
          module load cuda/12.8
          source ~/miniconda3/etc/profile.d/conda.sh && conda activate celeris
        python: python
        scratch: $TMPDIR       # node-local disk (expanded on the node)
        scratch_gb: 100
        path_map: []           # [[this machine's prefix, the nodes' prefix]] when the project is mounted elsewhere there
        template: ""           # empty: the kind's built-in script (KINDS); otherwise a script with {placeholders}
        submit: ""             # empty: the kind's own commands
        status: ""
        final: ""
        cancel: ""
        job_id: ""             # regex with one group: the cluster's job id in the submit command's output
        poll_s: 30             # how often the cluster is asked about this lane's jobs (seconds)
        stuck_s: 300           # a job "running" this long with no started.json and no new line in its log is taken
                               # as stuck on a broken node: that node left out, the job submitted again (seconds)
        max_submits_day: 50    # scripts one project submits to this lane in any 24 hours, at most (then jobs wait)
        live_long: true        # a Live stage on this lane: one long cluster job fed new work while it runs (inbox)
        live_every_s: 3600     # live_long false: a Live movie stage submitted again at most this often for new movies,
        live_batch: 200        # or sooner once this many new movies wait

A submit script is the template with its placeholders filled in (render): {command} {job_name} {queue} {account} {gpus}
{cpus} {mem_gb} {mem_per_cpu_mb} {time} {time_hm} {log} {workdir} {extra} {setup} {python} {scratch} {scratch_gb}. A scheduler directive
line (#SBATCH, #BSUB, #PBS, #$) whose placeholder is empty (or 0: no GPUs) is left out, so a lane needs only the values
it uses; a placeholder holding several lines repeats its line once per value line. Shell variables (${TMPDIR}) are
left alone. The commands (submit / status / final / cancel) run on this machine through bash with {script} (the
script's path; {script_node}: the same path as the nodes see it, through path_map), {id} (one cluster job id), {ids}
(comma-separated) and {ids_sp} (space-separated); prefix them with `ssh login-node` when this machine cannot submit
itself (`ssh login-node "bsub < {script_node}"` when the login node sees the project under another path)."""
from __future__ import annotations

import json
import math
import os
import re
import subprocess
import threading
import time
from . import pathmap

LOCAL = "local"
FIELDS = ("name", "kind", "queue", "account", "gpus", "cpus", "mem_gb", "mem_per_cpu_gb", "time", "extra", "setup", "python", "scratch",
          "scratch_gb", "path_map", "template", "submit", "status", "final", "cancel", "job_id", "parse", "poll_s",
          "chain", "pack", "movie_parts", "shell", "avoid_hosts", "gpu_survey", "max_submits_day", "live_long",
          "live_every_s", "live_batch", "stuck_s", "hosts")
RESOURCES = ("queue", "account", "gpus", "cpus", "mem_gb", "mem_per_cpu_gb", "time", "extra", "movie_parts",
             "hosts")   # a job may change these for itself
COMMAND_FIELDS = ("template", "submit", "status", "final", "cancel", "shell", "setup", "python", "extra", "job_id",
                  "parse")      # what runs (here or on the nodes): a project's lane needs the user's approval for them
APPROVALS = "approved_lanes.json"
NAME_RE = re.compile(r"[A-Za-z0-9_.:@,-]*")     # a queue / partition / account: no space, quote or line break
HOST_RE = re.compile(r"[A-Za-z0-9_.-]+")        # a node's name (hosts, avoid_hosts): nothing a scheduler line could misread
SCRATCH_RE = re.compile(r"(?:[A-Za-z0-9_./~:+@%=,-]|\$\{?[A-Za-z_][A-Za-z0-9_]*\}?)*")   # a path, $VARs allowed
LOCAL_ONLY = ("DownloadEMPIAR", "DownloadCZPortal", "Import", "ImportParticles", "ImportMicrographs", "ImportPicks", "ExportPicks", "ExportParticles", "ParticleSets", "Select", "Curate", "Starred", "ManualPick", "ReviewPicks", "FilamentPick", "RefineChain", "RebalanceViews", "PlaceMolecules", "TomoImportDynamo", "TomoExportDynamo", "TomoExportWarp", "TomoHandPick", "SimulateParticles")   # wait for the user, or
                                                                    # add movies / jobs while they run: this machine
PLACEHOLDERS = ("command", "job_name", "queue", "account", "gpus", "cpus", "mem_gb", "mem_per_cpu_mb", "time", "time_hm", "log", "workdir",
                "extra", "setup", "python", "scratch", "scratch_gb", "hosts", "hosts_sp")
DEFAULTS = dict(kind="slurm", queue="", account="", gpus=1, cpus=8, mem_gb=64, mem_per_cpu_gb=0, time="24:00:00", extra="", setup="",
                python="python", scratch="", scratch_gb=0, path_map=[], template="", submit="", status="", final="",
                cancel="", job_id="", parse="", poll_s=30, chain=8, pack=False, movie_parts=1, shell="", avoid_hosts=[],
                gpu_survey={}, max_submits_day=50, live_long=True, live_every_s=3600, live_batch=200, stuck_s=300,
                hosts=[])
# max_submits_day: at most this many scripts submitted to this lane by one project in any 24 hours (each part of a
# movie chain, each resubmission of a stuck job counts; cluster.cap_room, counted in the catalog's audit trail as
# cluster.submitted); at the limit a ready job waits in the queue, its card saying until when. A safety cap: a shared
# scheduler overloaded by thousands of submissions loses jobs (seen on a shared cluster)
# live_long: a Live session's continuous stages on this lane (motion / picking / extraction following the collection,
# continuous 2D, continuous refinement) each run as ONE long cluster job for the session, fed new work while it runs:
# the dashboard writes cluster/inbox.db (new movies, its inputs' new rows and status, the session's pause / end /
# rules), the node merges it into its catalog copy (cluster.feed / _Inbox). Near the lane's time limit the job ends
# between rounds and one new submission goes on with it. False: for a lane that cannot hold a job that long - the
# movie stages are submitted again in batches (live_every_s / live_batch), 2D and refinement as a new job per round
# live_every_s / live_batch (live_long false): a Live session's movie stage whose job runs on this lane is submitted
# again for new movies at most every live_every_s seconds since its last submission - sooner once live_batch new
# movies wait - and once more for the rest when the collection is over (livesession._cluster_wait)
# avoid_hosts: nodes left out of this lane's submissions ([{host, time, why}]): filled when a job sat "running" on a node
# that never started it (no started.json, no new log line for stuck_s: cluster._stuck), cleared by the user (Compute & storage); LSF -R "select[hname!=...]",
# Slurm --exclude, SGE -l h=!(...); PBS: none (an extra flag of one's own)
# hosts: the nodes a job may run on, any one of them ([] any node; a lane default, a job's own resource over it):
# host_flags - LSF -m "h1 h2", Slurm --nodelist=h1 (one) or --exclude= every other node of the scheduler's own node
# list in the GPU survey (several: --nodelist would ask for all of them at once), PBS host=h1 added to the script's
# select line (one only; a script without a select line refused), SGE -l h=h1|h2; a template of one's own with
# {hosts} (comma-separated) / {hosts_sp} (space-separated) places them itself; extra flags that place nodes too are
# refused. Chosen nodes in avoid_hosts are not asked for while another chosen node remains (asked_hosts); when all are,
# they are asked for (the user named them) with host_warning in the form and the submission's log - and a job stuck
# there is failed, not sent back (cluster._stuck)
# chain: at most this many jobs in one cluster submission - a job and the jobs queued on it on the same lane with the
# same resources, one after another on the node (cluster._chain); 1 submits every job by itself
# pack: also jobs that do not wait for each other (several template searches on one set of tomograms) go in one
# submission when they are ready together, up to `chain` - one after another on the node, a failed one stopping only
# the jobs queued on it (cluster._chain, run_node); off: each such job is a submission of its own (run side by side)
# movie_parts: a movie chain (MotionCtf -> Pick -> Extract) runs as up to this many cluster jobs at once, each on its
# share of the movies (cluster.submit; at least MIN_PART movies each); 1: one cluster job
# gpu_survey: what the cluster's nodes hold (survey_scheduler: the scheduler's node list; record_job_survey: nvidia-smi
# on the node a lane Test job ran on): {scheduler: {time, nodes: [{host, state, gpus: [{name, memory_gb}]}], error},
# jobs: [{host, time, gpus: [...], driver, visible}]}; survey_summary merges them for the pages
# shell: a command that opens a shell where the lane's commands run, kept open between them (Shell), e.g.
# "ssh -T login-node bash --norc --noprofile -s": one ssh login for all commands instead of one each (a login whose
# ~/.bashrc runs conda's shell hook took 8 s per command; in the open shell bjobs took 0.3 s)

_SCRATCH = """export CELERIS_SCRATCH="{scratch}"
export CELERIS_SCRATCH_GB="{scratch_gb}"
"""

SLURM = """#!/bin/bash
#SBATCH --job-name={job_name}
#SBATCH --partition={queue}
#SBATCH --account={account}
#SBATCH --gres=gpu:{gpus}
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task={cpus}
#SBATCH --mem={mem_gb}G
#SBATCH --mem-per-cpu={mem_per_cpu_mb}M
#SBATCH --time={time}
#SBATCH --output={log}
#SBATCH --open-mode=append
#SBATCH --no-requeue
#SBATCH --chdir={workdir}
#SBATCH {extra}
# node-local scratch: many sites give each job $TMPDIR on the node's own disk; to ask for room there, remove one '#':
##SBATCH --tmp={scratch_gb}G
{setup}
""" + _SCRATCH + """{command}
"""

LSF = """#!/bin/bash
#BSUB -J {job_name}
#BSUB -q {queue}
#BSUB -P {account}
#BSUB -gpu "num={gpus}"
#BSUB -n {cpus}
#BSUB -R "span[hosts=1]"
#BSUB -M {mem_gb}G
#BSUB -R "rusage[mem={mem_gb}G]"
#BSUB -W {time_hm}
#BSUB -o {log}
#BSUB -e {log}
#BSUB -cwd {workdir}
#BSUB {extra}
# node-local scratch: LSF sites often set $TMPDIR per job; to reserve local disk, remove one '#' (units: the site's)
##BSUB -R "rusage[tmp={scratch_gb}G]"
{setup}
""" + _SCRATCH + """{command}
"""

PBS = """#!/bin/bash
#PBS -N {job_name}
#PBS -q {queue}
#PBS -A {account}
#PBS -l ncpus={cpus}
#PBS -l ngpus={gpus}
#PBS -l mem={mem_gb}gb
#PBS -l walltime={time}
#PBS -j oe
#PBS -o {log}
#PBS {extra}
# Torque instead of PBS Pro: replace the ncpus / ngpus lines with  #PBS -l nodes=1:ppn={cpus}:gpus={gpus}
# node-local scratch: PBS Pro sets $TMPDIR per job; to reserve local disk, remove one '#':
##PBS -l file={scratch_gb}gb
cd {workdir}
{setup}
""" + _SCRATCH + """{command}
"""

SGE = """#!/bin/bash
#$ -N {job_name}
#$ -q {queue}
#$ -P {account}
#$ -pe smp {cpus}
#$ -l gpu={gpus}
#$ -l h_vmem={mem_gb}G
#$ -l h_rt={time}
#$ -j y
#$ -o {log}
#$ -wd {workdir}
#$ -S /bin/bash
#$ {extra}
# h_vmem is per slot on most SGE sites (x cpus); the gpu resource's name is the site's (gpu, gpus, cuda ...)
# node-local scratch: SGE sets $TMPDIR per job; to ask for local disk (if the site has such a resource), remove one '#':
##$ -l tmp_free={scratch_gb}G
{setup}
""" + _SCRATCH + """{command}
"""

KINDS = {
    "slurm": dict(title="Slurm", template=SLURM, submit="sbatch {script}", job_id=r"Submitted batch job (\d+)",
                  status='squeue -h -o "%i|%T|%R" -j {ids}',
                  final="sacct -n -P -X -o JobID,State,ExitCode,NodeList -j {ids}",
                  cancel="scancel {id}", parse="slurm", queue_word="partition"),
    "lsf": dict(title="LSF", template=LSF, submit="bsub < {script}", job_id=r"Job <(\d+)>",
                status="bjobs -a -noheader -o \"jobid stat exec_host pend_reason delimiter='|'\" {ids_sp}",
                final="bjobs -l {ids_sp}", cancel="bkill {id}", parse="lsf", queue_word="queue"),
    "pbs": dict(title="PBS Pro / Torque", template=PBS, submit="qsub {script}", job_id=r"^\s*(\S+)",
                status="qstat -f {ids_sp}", final="qstat -x -f {ids_sp}", cancel="qdel {id}", parse="pbs",
                queue_word="queue"),
    "sge": dict(title="SGE / Grid Engine", template=SGE, submit="qsub {script}", job_id=r"Your job (\d+)",
                status="qstat -u '*'", final="qacct -j {id}", cancel="qdel {id}", parse="sge", queue_word="queue"),
    "custom": dict(title="Your own commands", template=SLURM, submit="", job_id=r"(\d+)", status="", final="",
                   cancel="", parse="simple", queue_word="queue"),
}


class LaneError(ValueError):
    pass


class LaneUnknown(LaneError):
    """The submit command ended without a usable answer (no answer in time, a dropped login, a scheduler time-out, a
    success without a job id): the cluster may have taken the job all the same."""


# the kind's own command that lists this account's unfinished jobs of one name (find): "<id>|<name>" lines (PBS: ids).
# This account's only - squeue --name lists every user's jobs of a name, and a job found is adopted or cancelled - and
# every state of a job the cluster still holds (squeue alone lists pending / running / completing ones)
_SLURM_HELD = "PENDING,RUNNING,SUSPENDED,COMPLETING,CONFIGURING,STOPPED,SPECIAL_EXIT,REQUEUED,REQUEUE_HOLD"
FIND = {"slurm": 'squeue -h -u "$(id -un)" -t ' + _SLURM_HELD + ' -o "%i|%j" --name={name}',
        "lsf": 'bjobs -noheader -u "$(id -un)" -o "jobid job_name delimiter=\'|\'" -J {name}',
        "pbs": 'qselect -u "$(id -un)" -N {name}'}
# a submit command's failure that says nothing about the job (it may be queued): the command or the login, not the
# scheduler's refusal
_LOST_ANSWER = re.compile(r"timed? ?out|time-out|no answer within|connection (?:closed|reset|lost|timed out|to \S+ closed)|"
                          r"broken pipe|lost connection|communication (?:failure|error)|temporarily unavailable|"
                          r"^ssh: |kex_exchange", re.I | re.M)


# ------------------------------------------------------------------------------------------------------ config files
def user_path() -> str:
    """The user's lanes.yaml: CELERIS_LANES, else lanes.yaml in the user's Celeris folder (CELERIS_CONFIG_DIR, as the
    project list and presets; it ignored it, so a test or a sandbox that set it still wrote the real file)."""
    if os.environ.get("CELERIS_LANES"):
        return os.path.expanduser(os.environ["CELERIS_LANES"])
    d = os.environ.get("CELERIS_CONFIG_DIR") or "~/.config/celeris"
    return os.path.join(os.path.expanduser(d), "lanes.yaml")


def _read_user() -> dict:
    p = user_path()
    if not os.path.exists(p):
        return {}
    import yaml
    with open(p, encoding="utf-8") as f:
        d = yaml.safe_load(f) or {}
    if not isinstance(d, dict):
        raise LaneError(f"{p}: expected a mapping with 'lanes' (and 'local')")
    return d


def _str_presenter(dumper, s):              # multi-line strings (scripts, setup lines) as YAML blocks: readable
    return dumper.represent_scalar("tag:yaml.org,2002:str", s, style="|" if "\n" in s else None)


def _write_user(d: dict):
    import yaml

    class D(yaml.SafeDumper):
        pass
    D.add_representer(str, _str_presenter)
    p = user_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        yaml.dump(d, f, Dumper=D, sort_keys=False, allow_unicode=True)
    pathmap.replace(tmp, p)


def _project_json(root: str) -> dict:
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def _change_project_json(root: str, fn):
    """fn(project.json's dict) applied and saved as one change (projectfile.change: no other writer's key is lost)."""
    from . import projectfile
    return projectfile.change(root, fn)


def _root(project) -> str | None:
    return None if project is None else getattr(project, "root", project)


def clusters_refused() -> str:
    """Why cluster lanes are off on this machine (the administrator's policy `clusters: off`, siteconfig.py), or ""."""
    from . import siteconfig
    p = siteconfig.policy("clusters")
    return p["text"] if p["value"] != "allowed" else ""


def load(project=None) -> dict:
    """{name: lane} of every cluster lane (each with its "scope": user / project), defaults filled in. A user's lane wins
    a name clash; a project's lane whose commands this account has not approved carries "approval" (pending()). None
    when the administrator's policy turns clusters off (clusters_refused): jobs then run on this machine only."""
    out = {}
    if clusters_refused():
        return out
    for r in _read_user().get("lanes") or []:
        if isinstance(r, dict) and r.get("name"):
            out[str(r["name"])] = dict(normalize(r), scope="user")
    if project is not None:
        root = _root(project)
        for r in _project_json(root).get("lanes") or []:
            if isinstance(r, dict) and r.get("name") and str(r["name"]) not in out:
                ln = dict(normalize(r), scope="project")
                need = pending(ln, root)
                if need:
                    ln["approval"] = need
                out[str(r["name"])] = ln
    return out


# ------------------------------------------------------------------------------------------------------ approvals
def approvals_path() -> str:
    """approved_lanes.json in the user's Celeris folder (CELERIS_CONFIG_DIR): never next to CELERIS_LANES, which may name
    a lab's shared file."""
    d = os.environ.get("CELERIS_CONFIG_DIR") or "~/.config/celeris"
    return os.path.join(os.path.expanduser(d), APPROVALS)


def command_fields(lane: dict) -> dict:
    """The lane's fields that run as commands, where they differ from the built-in ones: {field: value}. A scratch
    value that is not a plain path ($VARs allowed) counts: it is written into the script."""
    d = normalize(lane)
    out = {k: d[k] for k in COMMAND_FIELDS if d[k] not in ("", None) and d[k] != DEFAULTS.get(k)}
    if d["scratch"] and not SCRATCH_RE.fullmatch(d["scratch"]):
        out["scratch"] = d["scratch"]
    return out


def fingerprint(fields: dict, root: str | None = None) -> str:
    """The approval's key: these exact command fields in this project folder (a command approved for one project, e.g.
    "source ./env.sh" run in its job folders, is not approved for another one)."""
    import hashlib
    where = os.path.realpath(root) if root else ""
    return hashlib.sha256(json.dumps(dict(fields=fields, project=where), sort_keys=True).encode()).hexdigest()


def _approvals() -> dict:
    p = approvals_path()
    try:
        import stat
        st = os.lstat(p)
        # (owner and mode on POSIX only: Windows reports every file as 0o666 and guards the profile by its ACLs)
        if not stat.S_ISREG(st.st_mode) or (os.name != "nt" and ((hasattr(os, "getuid") and st.st_uid != os.getuid())
                                                                  or st.st_mode & 0o022)):
            return {}                     # (a link, another account's, or writable by others: approves nothing)
        with open(p, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def approved(fields: dict, root: str | None = None) -> bool:
    return not fields or fingerprint(fields, root) in _approvals()


def pending(lane: dict, root: str | None = None) -> dict | None:
    """What a project's lane needs approved ({fingerprint, commands, name, project, text}), None when nothing."""
    f = command_fields(lane)
    if approved(f, root):
        return None
    name = str(lane.get("name") or "")
    return dict(fingerprint=fingerprint(f, root), commands=f, name=name, project=root or "",
                text=approval_text(name, root))


def approval_text(name: str, root: str | None) -> str:
    where = f" of the project {root}" if root else ""
    return (f"the cluster lane {name!r}{where} has commands of its own (in the project's project.json) that this "
            f"account has not approved: nothing of it runs until you approve them once - on the dashboard's Compute & "
            f"storage page (or the job form's Run on), or with: celeris lanes approve {_shell_word(root or '.')}"
            f" --lane {_shell_word(name)}")


def _shell_word(s: str) -> str:
    import shlex
    return shlex.quote(str(s))


def require_approved(lane: dict):
    """LaneError unless the lane's commands may run (a user's lane, a project's lane without commands of its own, or
    one whose commands this account approved)."""
    no = clusters_refused()
    if no:
        raise LaneError(no)
    need = lane.get("approval")
    if need and not approved(need.get("commands") or {}, need.get("project") or None):
        raise LaneError(need.get("text") or approval_text(lane.get("name", ""), need.get("project")))


def unapproved_like(project, lane: dict):
    """LaneError when a lane given whole (the editor's Test, its Save) is a project's lane waiting for approval - the
    same name, or the same commands under another name: the editor folds the commands away, so sending it is no sign
    they were read."""
    f = command_fields(lane)
    for ln in load(project).values():
        need = ln.get("approval")
        if need and (ln["name"] == str(lane.get("name") or "") or (f and fingerprint(f, _root(project)) == need["fingerprint"])):
            raise LaneError(need.get("text") or approval_text(ln["name"], _root(project)))


def approve(project, name: str | None = None, fingerprint_: str | None = None) -> list[dict]:
    """Approve the commands of the project's lanes needing it (name: that lane only; fingerprint_: only if they are
    still what was shown). Returns the approved ones ({name, fingerprint, commands})."""
    root = _root(project)
    todo = [ln for ln in load(project).values() if ln.get("approval") and (name is None or ln["name"] == name)]
    if name is not None and not todo:
        ln = load(project).get(name)
        if ln is None:
            raise LaneError(f"no compute lane {name!r} here")
        return []                                       # (nothing to approve: a user's lane or approved already)
    if fingerprint_ is not None:
        todo = [ln for ln in todo if ln["approval"]["fingerprint"] == fingerprint_]
        if not todo:
            raise LaneError("the lane's commands changed since they were shown: look at them again")
    p = approvals_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    d = _approvals()
    for ln in todo:
        a = ln["approval"]
        d[a["fingerprint"]] = dict(name=ln["name"], project=root or "", time=time.time())
    tmp = f"{p}.tmp{os.getpid()}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(d, f, indent=1)
    pathmap.replace(tmp, p)
    from . import audit
    for ln in todo:
        try:
            if project is not None and hasattr(project, "root"):
                audit.record(project, "lane.approved", None, lane=ln["name"],
                             fingerprint=ln["approval"]["fingerprint"], fields=sorted(ln["approval"]["commands"]))
        except Exception:                               # noqa: BLE001 - the approval stands without its audit line
            pass
    return [dict(name=ln["name"], fingerprint=ln["approval"]["fingerprint"], commands=ln["approval"]["commands"])
            for ln in todo]


def local_settings() -> dict:
    """The local lane's settings: the user's scratch disk of this machine for every project (scratch.user_setting;
    a project's own setting, scratch.project_setting, overrides it, and CELERIS_SCRATCH both)."""
    d = _local()
    return dict(scratch=str(d.get("scratch") or ""), scratch_gb=float(d.get("scratch_gb") or 0))


def _local() -> dict:
    """lanes.yaml's local section under the administrator's configuration (siteconfig.merge_local: its locked keys over
    the user's, its defaults where the user has none)."""
    from . import siteconfig
    try:
        mine = _read_user().get("local") or {}
    except Exception:                                     # noqa: BLE001 - a broken lanes.yaml: none of the user's, but the
        if not siteconfig.read_file()["locked"] and not siteconfig.read_file()["defaults"]:   # administrator's still apply
            raise
        mine = {}
    return siteconfig.merge_local(mine if isinstance(mine, dict) else {})


def user_clusters() -> bool:
    """Cluster lanes configured in the user's lanes.yaml, independent of the active project."""
    try:
        return os.path.isfile(user_path()) and bool(load())
    except Exception:  # a broken file must not disable the local queue
        return False


def default_lane(project=None) -> str:
    """The lane a new job's form starts on (its "Run on"): project.json "default_lane", else lanes.yaml local
    "default_lane", else "" (this machine). For a dashboard on a login node without GPUs (a cluster's: the jobs go
    to LSF), so a job is not started on the login node by default. Only a lane that exists counts."""
    try:
        from . import siteconfig
        locked = siteconfig.locked_local("default_lane")       # (the administrator's, over the project's own)
        name = ((_project_json(_root(project)).get("default_lane") if project is not None and not locked else None)
                or _local().get("default_lane") or "")
        return str(name) if name and name in load(project) else ""
    except Exception:                                     # noqa: BLE001 - a broken file: this machine
        return ""


def local_value(key: str):
    """One value of the local lane in lanes.yaml, None when it is not there (gpulock: gpu_locks); the administrator's
    locked value over the user's, its default when the user has none (_local)."""
    return _local().get(key)


def local_env(project=None) -> dict:
    """Environment for a local job process: CELERIS_SCRATCH / CELERIS_SCRATCH_GB of the setting in effect
    (scratch.config: the dashboard's environment, else the project's own setting, else the local lane's), so the job
    and the dashboard agree. Nothing when the environment already says it (the process inherits it) or none is set."""
    from . import scratch
    try:
        cfg = scratch.config(project)
    except Exception:                                     # noqa: BLE001 - a broken file must not stop local jobs
        return {}
    if cfg.source in ("", "env"):
        return {}
    return dict(CELERIS_SCRATCH=cfg.dir, CELERIS_SCRATCH_GB=_num(cfg.gb))


def get(project, name: str) -> dict:
    no = clusters_refused()
    if no:
        raise LaneError(no)
    lanes = load(project)
    if name not in lanes:
        raise LaneError(f"no compute lane {name!r} (lanes: {', '.join(['local', *lanes])}; add one on the "
                        f"Compute & storage page or in {user_path()})")
    return lanes[name]


def normalize(lane: dict) -> dict:
    """A lane with every field (defaults for the missing ones), numbers as numbers."""
    d = dict(DEFAULTS)
    d.update({k: v for k, v in lane.items() if k in FIELDS and v is not None})
    for k in ("gpus", "cpus", "poll_s", "live_every_s", "live_batch"):
        d[k] = int(float(d[k] or 0))
    d["max_submits_day"] = int(float(d["max_submits_day"] if d["max_submits_day"] not in (None, "") else
                                     DEFAULTS["max_submits_day"]))
    for k in ("chain", "movie_parts"):
        d[k] = max(1, int(float(d[k] if d[k] not in (None, "") else 1)))
    d["pack"] = str(d["pack"]).strip().lower() in ("1", "true", "yes", "on")
    d["live_long"] = str(d["live_long"]).strip().lower() not in ("0", "false", "no", "off", "")
    for k in ("mem_gb", "mem_per_cpu_gb", "scratch_gb"):
        d[k] = float(d[k] or 0)
    d["stuck_s"] = float(d["stuck_s"] if d["stuck_s"] not in (None, "") else DEFAULTS["stuck_s"])
    for k in ("name", "kind", "queue", "account", "time", "extra", "setup", "python", "scratch", "template", "submit",
              "status", "final", "cancel", "job_id", "parse", "shell"):
        d[k] = str(d[k] or "").strip("\n") if k in ("setup", "extra", "template") else str(d[k] or "").strip()
    d["kind"] = d["kind"].lower()
    d["path_map"] = [list(map(str, p)) for p in (d["path_map"] or [])]
    d["avoid_hosts"] = [dict(h) if isinstance(h, dict) else dict(host=str(h)) for h in (d["avoid_hosts"] or [])
                        if (h.get("host") if isinstance(h, dict) else str(h).strip())]
    d["python"] = d["python"] or "python"
    d["gpu_survey"] = dict(d["gpu_survey"]) if isinstance(d["gpu_survey"], dict) else {}
    d["hosts"] = parse_hosts(d["hosts"])
    return d


def parse_hosts(v) -> list[str]:
    """Node names from a list or a text ("node1 node2", "node1,node2"), in order, each once; [] for none. Not checked
    here (host_problem)."""
    if v is None:
        return []
    items = v if isinstance(v, (list, tuple)) else [v]
    out = []
    for x in items:
        for h in re.split(r"[\s,]+", str(x if x is not None else "").strip()):
            if h and h not in out:
                out.append(h)
    return out


def validate(lane: dict) -> dict:
    """The lane, normalized, or LaneError with what is wrong (in plain words)."""
    d = normalize(lane)
    errs = []
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,39}", d["name"]):
        errs.append("name: letters, digits, '-', '_' or '.', up to 40 characters")
    if d["name"].lower() == LOCAL:
        errs.append("name: 'local' is this machine")
    if d["kind"] not in KINDS:
        errs.append(f"kind: one of {', '.join(KINDS)}")
    if d["time"] and not re.fullmatch(r"(\d+-)?\d+(:\d{1,2}){0,2}", d["time"]):
        errs.append("time limit: hours:minutes:seconds (e.g. 24:00:00), days-hours:minutes:seconds or minutes")
    for k in ("queue", "account"):
        if not NAME_RE.fullmatch(d[k]):
            errs.append(f"{k}: a name of letters, digits and - _ . : @ (a list: comma-separated), no spaces")
    for k in ("gpus", "cpus", "mem_gb", "mem_per_cpu_gb", "scratch_gb"):
        if d[k] < 0:
            errs.append(f"{k}: not negative")
    if d["poll_s"] and d["poll_s"] < 5:
        errs.append("poll_s: at least 5 seconds (the cluster's controller is shared)")
    if d["stuck_s"] < 0:
        errs.append("stuck_s: not negative (0: the default, 300 seconds)")
    if d["max_submits_day"] < 1:
        errs.append("max_submits_day: at least 1 (submissions to this lane per project in 24 hours)")
    for k in ("live_every_s", "live_batch"):
        if d[k] < 0:
            errs.append(f"{k}: not negative")
    t = template_of(d) if d["kind"] in KINDS else ""
    if "{command}" not in t:
        errs.append("template: must contain {command} (the line that runs the job)")
    bad = sorted({m for m in re.findall(r"(?<!\$)\{(\w+)\}", t) if m not in PLACEHOLDERS})
    if bad:
        errs.append(f"template: unknown placeholder{'s' if len(bad) > 1 else ''} {', '.join('{' + b + '}' for b in bad)}"
                    f" (known: {', '.join('{' + p + '}' for p in PLACEHOLDERS)}; a shell variable is ${{NAME}})")
    if d["kind"] in KINDS:
        k = dict(KINDS[d["kind"]], **{x: d[x] for x in ("submit", "status", "final", "cancel", "job_id", "parse") if d[x]})
        for need in ("submit", "status", "cancel"):
            if not k[need]:
                errs.append(f"{need}: the command that {dict(submit='submits a script', status='lists the jobs', cancel='cancels a job')[need]}")
        if k["submit"] and "{script}" not in k["submit"] and "{script_node}" not in k["submit"]:
            errs.append("submit: must contain {script} (or {script_node}: its path on the nodes, for a login node "
                        "reached by ssh that sees the project under the path mapping)")
        if k["cancel"] and "{id}" not in k["cancel"]:
            errs.append("cancel: must contain {id}")
        try:
            if re.compile(k["job_id"]).groups < 1:
                errs.append("job id pattern: needs one (group) around the id")
        except re.error as e:
            errs.append(f"job id pattern: {e}")
        if k["parse"] not in PARSERS:
            errs.append(f"status format: one of {', '.join(PARSERS)}")
    why = host_problem(d, survey=False) if d["kind"] in KINDS else ""
    if why:
        errs.append(f"nodes: {why}")
    for p in d["path_map"]:
        if len(p) != 2 or not all(x.startswith("/") for x in p):
            errs.append("path mapping: pairs of absolute folders [this machine's, the nodes']")
        elif any(re.search(r"[\x00-\x1f\x7f]", x) for x in p):      # (a line break would start a line of the script)
            errs.append("path mapping: a folder name without line breaks or other control characters")
    if errs:
        raise LaneError("; ".join(errs))
    return d


KEPT = ("avoid_hosts", "gpu_survey", "hosts")     # a lane's own records (and its default nodes, which an editor may not
                                                  # show): kept when a save omits them


def save(project, lane: dict, scope: str = "user", old_name: str | None = None, approve_: bool = False) -> dict:
    """Add or replace a lane (user: ~/.config/celeris/lanes.yaml, project: project.json). Returns it, normalized.
    approve_: a project lane's commands are approved too (the user typed or saved them on the dashboard; the caller
    decides - never for a lane whose commands were waiting for approval, which the user may not have looked at)."""
    no = clusters_refused()
    if no:
        raise LaneError(no)
    keep = [k for k in KEPT if k not in lane]      # (the lane editor does not send them: kept)
    if keep:
        old = load(project).get(old_name or lane.get("name"))
        if old:
            lane = dict(lane, **{k: old[k] for k in keep if old.get(k)})
    d = validate(lane)
    row = {k: d[k] for k in FIELDS if d[k] != DEFAULTS.get(k) or k in ("name", "kind")}
    drop = {d["name"], old_name or d["name"]}
    if scope == "user":
        u = _read_user()
        u["lanes"] = [r for r in (u.get("lanes") or []) if r.get("name") not in drop] + [row]
        _write_user(u)
    elif scope == "project":
        _change_project_json(_root(project), lambda pj: pj.__setitem__(
            "lanes", [r for r in (pj.get("lanes") or []) if r.get("name") not in drop] + [row]))
    else:
        raise LaneError("scope: user or project")
    if old_name and old_name != d["name"]:              # renamed: gone from the other scope too
        delete(project, old_name, "project" if scope == "user" else "user", missing_ok=True)
    if scope == "project" and approve_:
        approve(project, d["name"])
    out = dict(d, scope=scope)
    if scope == "project":
        need = pending(d, _root(project))
        if need:
            out["approval"] = need
    return out


def delete(project, name: str, scope: str = "user", missing_ok: bool = False):
    if scope == "user":
        u = _read_user()
        rows = u.get("lanes") or []
        if not missing_ok and not any(r.get("name") == name for r in rows):
            raise LaneError(f"no lane {name!r} in {user_path()}")
        u["lanes"] = [r for r in rows if r.get("name") != name]
        _write_user(u)
    else:
        def cut(pj):
            rows = pj.get("lanes") or []
            if not missing_ok and not any(r.get("name") == name for r in rows):
                raise LaneError(f"no lane {name!r} in this project")
            pj["lanes"] = [r for r in rows if r.get("name") != name]
        _change_project_json(_root(project), cut)


# ------------------------------------------------------------------------------------------------------ import / export
# A lane someone already has - a lanes.yaml (pasted or uploaded), a lane of another of the user's projects
# (project.json "lanes", found through userprojects), or the Export of a lane on another dashboard - is read here into
# a plan (import_plan): each lane validated as save() validates it, its name checked against the lanes here, words that
# look like a password or a token pointed out. Nothing is saved or run by the plan: the page puts a chosen lane into
# the lane editor, where Preview script and Test work as for a typed lane, and Save stores it (save()).
IMPORT_MAX = 256_000                 # bytes of pasted / uploaded YAML
NOT_IMPORTED = ("gpu_survey",)       # a record of the cluster's nodes made where the lane was: surveyed again here
CARRIED = ("path_map", "avoid_hosts", "shell", "chain")   # kept as the source has them (named in the plan)
_SECRET_KEY = re.compile(r"pass(word|wd|phrase)?|secret|token|api[_-]?key|credential|private[_-]?key|auth", re.I)
_SECRET_VALUE = re.compile(
    r"(?i)(?:pass(?:word|wd|phrase)?|secret|token|api[_-]?key|access[_-]?key)\s*[=:]\s*[^\s$]"
    r"|sshpass\s+-p|--password[= ]\S|-----BEGIN [A-Z ]*PRIVATE KEY"
    r"|\bgh[pousr]_[A-Za-z0-9]{20,}|\bBearer\s+[A-Za-z0-9._~+/-]{16,}|\bAKIA[0-9A-Z]{16}\b")


def _export_row(lane: dict) -> dict:
    d = normalize(lane)
    return {k: d[k] for k in FIELDS
            if k not in NOT_IMPORTED and (d[k] != DEFAULTS.get(k) or k in ("name", "kind"))}


def export_text(lanes_: list[dict]) -> str:
    """lanes.yaml text of these lanes ({"lanes": [...]}, the fields that differ from the defaults, as save() writes
    them; the GPU survey left out): what Export gives, what import_plan reads."""
    import yaml

    class D(yaml.SafeDumper):
        pass
    D.add_representer(str, _str_presenter)
    return yaml.dump({"lanes": [_export_row(ln) for ln in lanes_]}, Dumper=D, sort_keys=False, allow_unicode=True)


def parse_lanes_text(text: str) -> list:
    """The lanes of a lanes.yaml text: {"lanes": [...]} (a whole lanes.yaml: its "local" part is not a cluster and is
    left out), a list of lanes, or one lane. LaneError for text that is not YAML or holds no lane."""
    import yaml
    if not isinstance(text, str) or not text.strip():
        raise LaneError("nothing to import: paste a lanes.yaml, or choose a file")
    if len(text.encode("utf-8", "replace")) > IMPORT_MAX:
        raise LaneError(f"the text is larger than {IMPORT_MAX // 1000} kB: a lanes.yaml is a few kB")
    try:
        d = yaml.safe_load(text)
    except yaml.YAMLError as e:
        where = getattr(e, "problem_mark", None)
        raise LaneError(f"not YAML{f' (line {where.line + 1})' if where is not None else ''}: "
                        f"{getattr(e, 'problem', None) or e}")
    if isinstance(d, dict) and "lanes" in d:
        d = d["lanes"]
    elif isinstance(d, dict) and ("name" in d or "kind" in d):
        d = [d]
    if not isinstance(d, list) or not d:
        raise LaneError("no lane found: expected lanes.yaml's 'lanes:' list, a list of lanes or one lane "
                        "(name, kind, queue, ...)")
    return d


def secret_warnings(raw: dict) -> list[str]:
    """Fields of a lane given to import that look like a password, a token or a private key. A lane needs none: the
    cluster is reached with the account's own login (an ssh key outside Celeris)."""
    out = []
    for k, v in raw.items():
        if _SECRET_KEY.search(str(k)) and k not in FIELDS:
            out.append(f"{k}: looks like a password or a token, and is not a lane setting (left out)")
            continue
        vals = v if isinstance(v, list) else [v]
        text = "\n".join(str(x) for x in vals if isinstance(x, (str, int, float)))
        if text and _SECRET_VALUE.search(text):
            out.append(f"{k}: holds what looks like a password, a token or a private key - a lane needs none "
                       "(take it out, and change it where it was used if it was real)")
    return out


def _free_name(name: str, taken: set) -> str:
    base = re.sub(r"-\d+$", "", name or "lane")[:36] or "lane"
    for i in range(2, 1000):
        n = f"{base}-{i}"
        if n not in taken and n.lower() != LOCAL:
            return n
    return f"{base}-{int(time.time())}"[:40]


def import_plan(project, raw_lanes: list, source: str = "text", source_root: str | None = None) -> dict:
    """What importing these lanes would add, nothing saved: per lane {index, name, ok, error (why it is refused: the
    reason save() would give), lane (normalized, for the editor; without gpu_survey), commands (command_fields: what
    would run), clash ({name, scope} of the lane here with that name, None), same (identical to it), suggest (a free
    name), kept (CARRIED fields it has), ignored (keys that are not lane settings), warnings (secrets, a name given
    twice, commands not approved in the source project)}."""
    have = load(project)
    taken = set(have)
    seen: dict = {}
    items = []
    for i, raw in enumerate(raw_lanes):
        it = dict(index=i, name="", ok=False, error="", lane=None, commands={}, clash=None, same=False, suggest="",
                  kept=[], ignored=[], warnings=[])
        items.append(it)
        if not isinstance(raw, dict):
            it["error"] = f"lane {i + 1}: a mapping of settings (name: ..., kind: ...), not {type(raw).__name__}"
            continue
        it["name"] = str(raw.get("name") or "")
        it["warnings"] = secret_warnings(raw)
        it["ignored"] = sorted(str(k) for k in raw if k not in FIELDS and k != "scope")
        it["kept"] = [k for k in CARRIED if raw.get(k) not in (None, "", [], {})]
        lane = {k: v for k, v in raw.items() if k in FIELDS and k not in NOT_IMPORTED}
        try:
            d = validate(lane)
        except (LaneError, ValueError, TypeError) as e:
            it["error"] = str(e)
            continue
        it.update(ok=True, name=d["name"], lane={k: d[k] for k in FIELDS if k not in NOT_IMPORTED},
                  commands=command_fields(d))
        if source_root and it["commands"] and pending(d, source_root):
            it["warnings"].append(f"its commands were never approved in {source_root}: read them before you save")
        if d["name"] in seen:
            it["warnings"].append(f"the name {d['name']} is given twice in what was imported (lane "
                                  f"{seen[d['name']] + 1} too)")
        seen.setdefault(d["name"], i)
        old = have.get(d["name"])
        if old is not None:
            it["clash"] = dict(name=d["name"], scope=old.get("scope", "user"))
            it["same"] = _export_row(old) == _export_row(d)
        it["suggest"] = _free_name(d["name"], taken | set(seen)) if old is not None or seen[d["name"]] != i else d["name"]
        taken.add(it["suggest"])
    return dict(source=source, root=source_root or "", lanes=items, n_ok=sum(x["ok"] for x in items))


def import_sources(project) -> list[dict]:
    """The user's other projects (userprojects) whose project.json has cluster lanes: [{root, name, lanes: [names]}].
    Projects not reachable from here (another machine's disk, removed) are left out."""
    from . import userprojects
    mine = os.path.realpath(_root(project)) if project is not None else ""
    out = []
    for e in userprojects.read():
        r = str(e.get("root") or "")
        try:
            if not r or os.path.realpath(r) == mine or not os.path.isfile(os.path.join(r, "project.json")):
                continue
        except OSError:
            continue
        names = [str(x["name"]) for x in _project_json(r).get("lanes") or [] if isinstance(x, dict) and x.get("name")]
        if names:
            out.append(dict(root=r, name=str(e.get("name") or os.path.basename(r.rstrip(os.sep))), lanes=names))
    return out


def project_lanes(project, root: str, names: list | None = None) -> list[dict]:
    """The lanes of another of the user's projects (its project.json), as written there; only a project on the user's
    list (userprojects), never any folder a request names. names: only these."""
    from . import userprojects
    want = os.path.normpath(os.path.abspath(os.path.expanduser(str(root or ""))))
    listed = {os.path.normpath(os.path.abspath(os.path.expanduser(str(e.get("root") or "")))) for e in userprojects.read()}
    if not root or want not in listed:
        raise LaneError(f"{root or '(none)'}: not one of your projects (the Project menu's list)")
    rows = [x for x in _project_json(want).get("lanes") or [] if isinstance(x, dict) and x.get("name")]
    if names:
        rows = [x for x in rows if str(x["name"]) in {str(n) for n in names}]
    if not rows:
        raise LaneError(f"{want}: no cluster lane{' of those names' if names else ''} in its project.json")
    return rows


def host_of(where: str) -> str:
    """The node in a scheduler's "where": LSF's "8*node2" (or "8*node2:8*node3": the first), Slurm's node list."""
    w = str(where or "").split(":")[0].split()[0] if str(where or "").strip() else ""
    return w.split("*")[-1].split(",")[0].strip("() ")


def avoid_host(project, name: str, host: str, why: str = "", job: str = "") -> dict:
    """Leave a node out of a lane's submissions from now on (kept where the lane is saved)."""
    lane = get(project, name)
    hosts = [h for h in lane.get("avoid_hosts") or [] if h.get("host") != host]
    hosts.append(dict(host=host, time=time.time(), why=why, job=job))
    return save(project, dict(lane, avoid_hosts=hosts), scope=lane.get("scope", "user"))


def clear_avoided(project, name: str, host: str | None = None) -> dict:
    """Take a node (None: every node) off a lane's list of nodes to leave out."""
    lane = get(project, name)
    hosts = [h for h in lane.get("avoid_hosts") or [] if host is not None and h.get("host") != host]
    return save(project, dict(lane, avoid_hosts=hosts), scope=lane.get("scope", "user"))


def avoid_flags(lane: dict) -> str:
    """The scheduler option that leaves the lane's avoid_hosts out ("" for none / PBS / custom)."""
    hosts = [h["host"] for h in lane.get("avoid_hosts") or [] if HOST_RE.fullmatch(h.get("host", ""))]
    if not hosts:
        return ""
    if lane.get("kind") == "lsf":
        return '-R "select[' + " && ".join(f"hname!='{h}'" for h in hosts) + ']"'
    if _slurm_like(lane):
        return "--exclude=" + ",".join(hosts)
    if lane.get("kind") == "sge":
        return "-l h=!(" + "|".join(hosts) + ")"
    return ""


def _slurm_like(lane: dict) -> bool:
    """A Slurm script (a Slurm lane, or a custom lane on a Slurm template): #SBATCH lines."""
    return lane.get("kind") in ("slurm", "custom") and "SBATCH" in _raw_template(lane)


def _hosts_in_template(lane: dict) -> bool:
    """The lane's own submit script places the chosen nodes itself ({hosts} / {hosts_sp})."""
    return bool(re.search(r"(?<!\$)\{hosts(_sp)?\}", lane.get("template") or ""))


def surveyed_hosts(lane: dict) -> dict:
    """{host: node} of the lane's GPU survey: the scheduler's node list, and the nodes Test jobs ran on (under the
    scheduler's name when their short names match). For the pages; a scheduler is asked only for scheduler_hosts."""
    sv = lane.get("gpu_survey") or {}
    nodes = scheduler_hosts(lane)
    short = {h.split(".")[0]: h for h in nodes}
    for j in sv.get("jobs") or []:
        h = short.get(j.get("host"), j.get("host"))
        if h and h not in nodes:
            nodes[h] = dict(host=h, state="", gpus=list(j.get("gpus") or []))
    return nodes


def scheduler_hosts(lane: dict) -> dict:
    """{host: node} of the scheduler's own node list in the lane's GPU survey (sinfo, bhosts, pbsnodes, qhost): the
    names the scheduler takes. A Test job's hostname (nvidia-smi on the node) may be another name for a node, or none
    the scheduler knows: Slurm refuses a whole submission whose --exclude names a node it does not have."""
    sv = lane.get("gpu_survey") or {}                  # (HOST_RE: a project lane's survey needs no approval, and its
    return {n["host"]: dict(n) for n in (sv.get("scheduler") or {}).get("nodes") or []   # names reach --exclude=)
            if isinstance(n, dict) and HOST_RE.fullmatch(str(n.get("host") or ""))}


def _avoided(lane: dict) -> set:
    return {h.get("host") for h in lane.get("avoid_hosts") or [] if HOST_RE.fullmatch(h.get("host") or "")}


def asked_hosts(lane: dict) -> list[str]:
    """The chosen nodes the scheduler is asked for: the chosen nodes on the lane's list of nodes left out (a job sat
    there without starting: cluster._stuck) are taken out while another chosen node remains; when every chosen node is
    on it they are all asked for (the user named them; host_warning says so, and _stuck fails such a job instead of
    sending it back to the node it sat on). [] for any node."""
    hosts = parse_hosts(lane.get("hosts"))
    avoid = _avoided(lane)
    return [h for h in hosts if h not in avoid] or hosts


def hosts_all_avoided(lane: dict) -> list[str]:
    """The chosen nodes when every one of them is on the lane's list of nodes left out, else []."""
    hosts = parse_hosts(lane.get("hosts"))
    return hosts if hosts and set(hosts) <= _avoided(lane) else []


# the lane's extra flags that already place a job on nodes (beside a node choice the scheduler would get two answers -
# LSF takes the last -m, Slurm refuses --nodelist with --exclude of the same node, ...): refused with a node choice
_EXTRA_NODES = {
    "lsf": re.compile(r"""(?:^|\s)-m(?=[\s"']|$)"""),
    "slurm": re.compile(r"(?:^|\s)(?:--nodelist|--exclude)(?=[=\s]|$)|(?:^|\s)-[wx]"),     # (-w n1, -wn1, -x n3)
    "pbs": re.compile(r"(?:^|[\s:,])host="),
    "sge": re.compile(r"(?:^|[\s,])(?:h|hostname)="),
}


def _extra_nodes(lane: dict) -> str:
    """A line of the lane's extra flags that places nodes itself ("" for none)."""
    kind = "slurm" if _slurm_like(lane) else lane.get("kind")
    pat = _EXTRA_NODES.get(kind)
    if pat is None:
        return ""
    return next((x.strip() for x in str(lane.get("extra") or "").splitlines() if pat.search(x.strip())), "")


_PBS_SELECT = re.compile(r"^([ \t]*#PBS[ \t]+-l[ \t]+select=)(\S+)", re.M)


def _raw_template(lane: dict) -> str:
    return lane.get("template") or KINDS.get(lane.get("kind"), KINDS["custom"])["template"]


def _pbs_select_problem(lane: dict) -> str:
    """Why a PBS lane's script cannot take a node by name ("" when its select line can: template_of adds host=)."""
    m = _PBS_SELECT.search(_raw_template(lane))
    if not m:
        return ("PBS Pro takes a node by name only inside a select statement, and this cluster's submit script asks "
                "for its resources job-wide (-l ncpus=... -l ngpus=...): give the cluster a submit script of its own "
                "(Script and commands) whose resources are one select line, e.g. #PBS -l select=1:ncpus={cpus}:"
                "ngpus={gpus}:mem={mem_gb}gb (the node is added to it), or one that places {hosts} itself - or run on "
                "any node")
    if "+" in m.group(2):
        return ("this cluster's select line asks for chunks of several kinds (+): a node by name fits only a select "
                "line of one kind of chunk - place {hosts} in the script yourself, or run on any node")
    if re.search(r"(?:^|:)host=", m.group(2)):
        return ("this cluster's select line names a node already (host=): take it out of the script and choose the "
                "node under Nodes, or run on any node")
    return ""


def host_flags(lane: dict, survey: bool = True) -> str:
    """The scheduler option that keeps a job to the lane's chosen nodes (asked_hosts: lane["hosts"] without the ones
    left out, any one of them): "" for none, when the lane's own template places {hosts} / {hosts_sp} itself, or on
    PBS (the node goes into the script's select line: template_of). LaneError when the scheduler cannot express the
    choice: a name that is not a node name, extra flags that place nodes too, several nodes on PBS or a PBS script
    without a select line, a script that is neither a scheduler's nor names {hosts}, several on Slurm without the
    scheduler's node list in the GPU survey (survey=False: that check left out - a lane being saved is surveyed only
    after)."""
    hosts = parse_hosts(lane.get("hosts"))
    if not hosts:
        return ""
    bad = [h for h in hosts if not HOST_RE.fullmatch(h)]
    if bad:
        raise LaneError(f"{bad[0][:60]!r} is not a node name (letters, digits and - _ .)")
    line = _extra_nodes(lane)
    if line:
        raise LaneError(f"the extra scheduler flags already place the job on nodes ({line[:80]!r}): move those nodes "
                        "from the extra flags into the node choice (Nodes), or keep the flag and run on any node")
    if _hosts_in_template(lane):
        return ""
    hosts = asked_hosts(lane)
    kind = lane.get("kind")
    if kind == "lsf":
        return '-m "' + " ".join(hosts) + '"'
    if _slurm_like(lane):
        if len(hosts) == 1:
            return f"--nodelist={hosts[0]}"
        if not survey:
            return ""
        # Slurm's --nodelist asks for every node it names at once: "any one of them" is every other node left out -
        # named as the scheduler names them (sinfo), never a Test job's hostname: Slurm refuses an unknown name
        known = scheduler_hosts(lane)
        if not known:
            raise LaneError("several nodes on Slurm need the partition's node list from the scheduler (sinfo), to "
                            "leave the others out: press Survey GPUs on Compute & storage, or choose one node")
        miss = [h for h in hosts if h not in known]
        if miss:
            raise LaneError(f"{', '.join(miss)} {'is' if len(miss) == 1 else 'are'} not in the partition's node list "
                            "(the scheduler's, in the GPU survey): survey again, or choose nodes it lists")
        parts = {p for n in known.values() for p in n.get("partitions") or []}
        want = {q for q in str(lane.get("queue") or "").split(",") if q}
        if want and parts and not want <= parts:
            raise LaneError(f"the GPU survey lists the nodes of partition {', '.join(sorted(parts))}, not of "
                            f"{', '.join(sorted(want - parts))}: survey that partition, or choose one node")
        rest = sorted(set(known) - set(hosts))
        return "--exclude=" + ",".join(rest) if rest else ""
    if kind == "pbs":
        if len(hosts) > 1:
            raise LaneError("PBS takes one node by name (host= in the select line): choose one node, or put the "
                            "site's own form in the cluster's submit script with {hosts}")
        why = _pbs_select_problem(lane)
        if why:
            raise LaneError(why)
        return ""
    if kind == "sge":
        return "-l h=" + "|".join(hosts)
    raise LaneError("this cluster's submit script does not place nodes: add {hosts} (comma-separated) or {hosts_sp} "
                    "(space-separated) where its scheduler takes them, or run on any node")


def host_problem(lane: dict, survey: bool = True) -> str:
    """Why the lane's chosen nodes cannot be asked for ("" when they can: host_flags)."""
    try:
        host_flags(lane, survey=survey)
    except LaneError as e:
        return str(e)
    return ""


def node_flags(lane: dict) -> str:
    """The scheduler lines that place a job: its chosen nodes (host_flags) when it has any - the nodes left out then
    only as taken out of the chosen ones (asked_hosts) - else the lane's nodes left out (avoid_flags)."""
    return host_flags(lane) if parse_hosts(lane.get("hosts")) else avoid_flags(lane)


def host_warning(lane: dict) -> str:
    """Chosen nodes on the lane's list of nodes left out (a job sat there without starting): not asked for while
    another chosen node remains, else asked for all the same - the user named them - and said so ("" for none)."""
    hosts = parse_hosts(lane.get("hosts"))
    bad = [h for h in hosts if h in _avoided(lane)]
    if not bad:
        return ""
    one = len(bad) == 1
    name = lane.get("name") or "this cluster"
    head = (f"node{'' if one else 's'} {', '.join(bad)} {'is' if one else 'are'} on the list of nodes left out of "
            f"{name} (a job sat there without starting)")
    if hosts_all_avoided(lane):
        return (f"{head}; asked for all the same because {'it was' if one else 'they were'} chosen and no other node "
                f"was (Use again on Compute & storage takes {'it' if one else 'them'} off the list)")
    rest = asked_hosts(lane)
    return (f"{head}: not asked for; the job asks for {', '.join(rest)} (Use again on Compute & storage takes "
            f"{'it' if one else 'them'} off the list)")


def save_local(settings: dict) -> dict:
    s = dict(scratch=str(settings.get("scratch") or "").strip(), scratch_gb=float(settings.get("scratch_gb") or 0))
    if s["scratch_gb"] < 0:
        raise LaneError("scratch_gb: not negative")
    _refuse_locked(*s)
    u = _read_user()
    u["local"] = dict(u.get("local") or {}, **s)         # (its other keys stay: gpu_locks)
    _write_user(u)
    return s


def _refuse_locked(*keys):
    """LaneError for a local key the administrator locked (siteconfig): a saved value would never be used."""
    from . import siteconfig
    hit = [k for k in keys if siteconfig.locked_local(k)]
    if hit:
        raise LaneError(f"{', '.join(hit)}: {siteconfig.MANAGED} The administrator's configuration ({siteconfig.path()}) "
                        "sets it for every account.")


def save_local_value(key: str, value):
    """One value of the local lane in lanes.yaml (local_value's other side: selfupdate's update_check)."""
    _refuse_locked(key)
    u = _read_user()
    u["local"] = dict(u.get("local") or {}, **{key: value})
    _write_user(u)


# ------------------------------------------------------------------------------------------------------ a job's lane
def job_lane(project, value) -> dict | None:
    """What a job's "lane" parameter holds, from a lane name or {name, queue, gpus, ...} (the job's own resources):
    None for this machine. Checked against the lanes there are."""
    if value in (None, "", LOCAL) or (isinstance(value, dict) and value.get("name") in (None, "", LOCAL)):
        return None
    v = dict(name=value) if isinstance(value, str) else dict(value)
    base = get(project, v["name"])
    require_approved(base)
    out = dict(name=str(v["name"]))
    for k in RESOURCES:
        if k == "hosts":                        # [] / "" is a choice too: any node, over a lane's own default nodes
            if v.get(k) is not None and (parse_hosts(v[k]) or base.get("hosts")):
                out[k] = parse_hosts(v[k])
        elif v.get(k) not in (None, ""):
            out[k] = v[k]
    check_job_resources(out, base, who=True)
    why = host_problem(dict(base, **out))       # (the form's error at once, not a failed submission later)
    if why:
        raise LaneError(f"nodes: {why}")
    return out


def resolved(project, job_lane_: dict) -> dict:
    """The lane a job runs on: the lane's settings with the job's own resources over them, validated (the job's own
    checked again: a catalog edited by hand is not a form). Keeps the lane's scope and approval."""
    base = get(project, job_lane_["name"])
    own = {k: v for k, v in job_lane_.items() if k in RESOURCES}
    check_job_resources(own, base, who=False)
    if "mem_gb" in own and "mem_per_cpu_gb" not in own:     # the job's own total, over a lane's memory per core
        own["mem_per_cpu_gb"] = 0
    out = validate(dict(base, **own))
    why = host_problem(out)
    if why:
        raise LaneError(f"nodes: {why}")
    out["scope"] = base.get("scope", "user")
    if base.get("approval"):
        out["approval"] = base["approval"]
    return out


# a job's own scheduler flags (extra) that make the scheduler run a command, set its environment, its interpreter, its
# working folder or files it writes: refused unless the lane itself has them
_DENY = {
    "lsf": {"-E", "-Ep", "-f", "-env", "-o", "-oo", "-e", "-eo", "-cwd", "-outdir", "-Zs", "-jsdl", "-jsdl_strict",
            "-i", "-is", "-I", "-Ip", "-Is", "-IS", "-ISp", "-ISs", "-IX", "-XF"},
    "slurm": {"--wrap", "--export", "--export-file", "--get-user-env", "--chdir", "-D", "--output", "-o", "--error",
              "-e", "--input", "-i", "--bb", "--bbf", "--uid", "--gid", "--container", "--container-id", "--prolog",
              "--epilog", "--task-prolog", "--task-epilog"},
    "pbs": {"-v", "-V", "-S", "-W", "-o", "-e", "-d", "-w", "-D", "-I", "-C", "-X"},
    "sge": {"-v", "-V", "-S", "-o", "-e", "-i", "-wd", "-cwd", "-C", "-jsv", "-@", "-b", "-shell"},
}
_DENY["custom"] = set().union(*_DENY.values())
_GLUED = ("slurm", "pbs", "custom")                 # getopt: -ofile is -o file
_META = re.compile(r"[`$;|&<>()\\]")


def extra_problem(line: str, kind: str) -> str:
    """Why a job's own scheduler flag line is refused ("" when it is not)."""
    import shlex
    if _META.search(line):
        return f"{line!r}: shell characters (` $ ; | & < > ( ) \\) are not taken in a job's own flags"
    try:
        toks = shlex.split(line)
    except ValueError:
        return f"{line!r}: unbalanced quotes"
    if toks and not toks[0].startswith("-"):
        return f"{line!r}: one scheduler flag per line (it starts with -)"
    deny = _DENY.get(kind, _DENY["custom"])
    for t in toks:
        if not t.startswith("-"):
            continue
        name = t.split("=", 1)[0]
        hit = name in deny or (kind == "lsf" and name.startswith("-E")) or (
            kind in _GLUED and not name.startswith("--") and name[:2] in deny)
        if hit:
            return (f"{line!r}: {name} makes the scheduler run a command, set the job's environment, interpreter, "
                    "folder or output files: put it in the lane itself (Compute & storage), not in one job's flags")
    return ""


def check_job_resources(own: dict, base: dict, who: bool = True):
    """A job's own lane resources: names that are names, numbers that are numbers, and scheduler flags (extra) that
    only an owner / co-owner sets (who: the request's user, access.current_user; a project without users: anyone) and
    that run nothing - lines the lane itself has are taken as they are. LaneError otherwise."""
    for k in ("queue", "account"):
        if k in own and not NAME_RE.fullmatch(str(own[k])):
            raise LaneError(f"{k} {str(own[k])[:60]!r}: a name of letters, digits and - _ . : @ (a list: "
                            "comma-separated), no spaces")
    for k in ("gpus", "cpus", "mem_gb", "mem_per_cpu_gb", "movie_parts"):
        if k in own:
            try:
                if float(own[k]) < 0:
                    raise ValueError
            except (TypeError, ValueError):
                raise LaneError(f"{k}: a number, not {str(own[k])[:40]!r}") from None
    if "time" in own and not re.fullmatch(r"(\d+-)?\d+(:\d{1,2}){0,2}", str(own["time"])):
        raise LaneError("time limit: hours:minutes:seconds (e.g. 24:00:00), days-hours:minutes:seconds or minutes")
    for h in parse_hosts(own.get("hosts")):
        if not HOST_RE.fullmatch(h):
            raise LaneError(f"nodes: {h[:60]!r} is not a node name (letters, digits and - _ .)")
    if "extra" not in own:
        return
    mine = {x.strip() for x in str(base.get("extra") or "").splitlines() if x.strip()}
    new = [x.strip() for x in str(own["extra"]).splitlines() if x.strip() and x.strip() not in mine]
    if not new:
        return
    if who:
        from . import access, users
        u = access.current_user()
        if u is not None and not users.can(u, "dashboard"):
            raise LaneError("a job's own scheduler flags (extra) are set by an owner or co-owner of this project; "
                            "leave them as the lane has them")
    for x in new:
        why = extra_problem(x, base.get("kind", "custom"))
        if why:
            raise LaneError(f"extra: {why}")


def setting_gpus(job_type: str, gpus, lane: dict) -> int | None:
    """The GPUs a job's gpus setting asks a cluster for, on one node: "any:n" n, a list of GPU numbers its length,
    "all" the most a node of the lane holds (its GPU survey: survey_summary max_per_node; unknown: None); None for
    "auto" (the lane's own gpus) and for the types that use one GPU (scheduler.ONE_GPU)."""
    from .gpu import named, wanted
    from .scheduler import ONE_GPU
    if job_type in ONE_GPU:
        return None
    sp = str(gpus or "auto").replace(" ", "").lower()
    if sp in ("auto", ""):
        return None
    if sp == "all":
        return survey_summary(lane).get("max_per_node")
    try:
        g = named(sp)
        return len(g) if g is not None else wanted(sp)
    except ValueError:
        return None


def for_jobs(lane: dict, jobs: list, own: dict | None = None) -> dict:
    """The lane's resources for one submission of these jobs (a chain, cluster._chain): GPUs = the most any job's gpus
    setting asks for (setting_gpus) when that is more than the lane's (or the job's own lane resources') gpus, and
    the CPUs in proportion (the lane's cpus are per its gpus: 8 cpus for 1 GPU -> 32 for 4) unless the job's own lane
    resources name cpus. A lane of no GPUs (gpus 0, CPU-only) stays without. All on one node: the templates' span /
    nodes lines."""
    own = own or {}
    base = int(lane.get("gpus") or 0)
    if base <= 0:
        return lane
    asked = [n for n in (setting_gpus(j.type, (j.params or {}).get("gpus"), lane) for j in jobs) if n]
    n = max(asked, default=0)
    if n <= base:
        return lane
    out = dict(lane, gpus=int(n))
    if lane.get("cpus") and own.get("cpus") in (None, ""):
        out["cpus"] = int(-(-int(lane["cpus"]) * n // base))
    return out


def commands(lane: dict) -> dict:
    """submit / status / final / cancel / job_id / parse of a lane: its own, else its kind's."""
    k = KINDS.get(lane["kind"], KINDS["custom"])
    return {x: lane.get(x) or k.get(x, "") for x in ("submit", "status", "final", "cancel", "job_id", "parse")}


def template_of(lane: dict) -> str:
    """The lane's submit script template; on PBS with a chosen node, host=<node> added to its select line (PBS Pro
    takes a node by name only per chunk: a job-wide -l host= is not one of its resources)."""
    t = _raw_template(lane)
    if lane.get("kind") == "pbs" and parse_hosts(lane.get("hosts")) and not _hosts_in_template(lane):
        hosts = asked_hosts(lane)
        if len(hosts) == 1 and HOST_RE.fullmatch(hosts[0]) and not _pbs_select_problem(lane):
            t = _PBS_SELECT.sub(lambda m: m.group(1) + m.group(2) + ":host=" + hosts[0], t, count=1)
    return t


# ------------------------------------------------------------------------------------------------------ paths
def to_node(lane: dict, path: str) -> str:
    """A path on this machine as the cluster's nodes see it (path_map: the longest matching prefix, as
    lanepaths.map_paths maps the catalog and the jobs' parameters)."""
    from .lanepaths import map_paths
    return map_paths(path, [tuple(p) for p in lane.get("path_map") or []])


# ------------------------------------------------------------------------------------------------------ the script
def _num(v) -> str:
    if v in (None, ""):
        return ""
    f = float(v)
    if f == int(f):
        return str(int(f))
    s = f"{f:g}"                             # (never an exponent: a script's number is digits and a point - 1e-05 was
    return s if "e" not in s.lower() else (f"{f:.12f}".rstrip("0").rstrip(".") or "0")   # refused by the form check)


def time_s(t: str) -> float | None:
    """A lane's time limit (hours:minutes:seconds, days-hours:minutes:seconds or minutes) in seconds; None: none."""
    t = str(t or "").strip()
    if not t or not re.fullmatch(r"(\d+-)?\d+(:\d{1,2}){0,2}", t):
        return None
    days = 0
    if "-" in t:
        a, t = t.split("-", 1)
        days = int(a)
    p = [int(x) for x in t.split(":")]
    s = 60 * p[0] if len(p) == 1 else 3600 * p[0] + 60 * p[1] + (p[2] if len(p) > 2 else 0)
    return float(s + 86400 * days)


def _time_hm(t: str) -> str:
    """LSF's -W [hours:]minutes from hours:minutes:seconds, days-hours:minutes:seconds or minutes."""
    if not t:
        return ""
    days = 0
    if "-" in t:
        a, t = t.split("-", 1)
        days = int(a)
    p = [int(x) for x in t.split(":")]
    if len(p) == 1:
        h, m = divmod(p[0], 60)
    else:
        h, m = p[0], p[1] + (1 if len(p) > 2 and p[2] > 0 else 0)
    h += 24 * days + m // 60
    return f"{h}:{m % 60:02d}"


# LSF (bsub) and Slurm (sbatch --export=ALL) hand the submitting process's environment to the job: a dashboard started
# with CELERIS_DEVICE=cpu (a login node without a GPU) ran every job of the cluster-fault check on the nodes' CPUs
# (45 s per movie, GPU 0 %). The job's device is the node's own unless the lane's setup lines set one.
# PYTHONSAFEPATH (Python >= 3.11; older ones ignore it): the node's python -m never puts its working folder - the job's
# folder, in a project others may write - first on sys.path, where a planted celeris/ package would run instead of Celeris
# The echo: the job's log grows the moment the script runs on the node, so a slow setup (a cold environment's first
# import on a network file system) is not taken for a node that never starts its jobs (cluster._quiet_since)
SCRUB = ('echo "[celeris] job script started on $(hostname) at $(date \'+%F %T\')"\n'
         "unset CELERIS_DEVICE\nexport PYTHONSAFEPATH=1\n")


def _memory(lane: dict) -> dict:
    """{mem_gb} and {mem_per_cpu_mb} of a submission. Memory per core (mem_per_cpu_gb > 0) goes before mem_gb: in MB where
    the script has its placeholder (Slurm takes one of --mem and --mem-per-cpu, whole numbers only), else as {mem_gb}:
    the total for the job's cores, on SGE the value itself (h_vmem is per slot)."""
    per = float(lane.get("mem_per_cpu_gb") or 0)
    if per <= 0:
        return dict(mem_gb=_num(lane["mem_gb"]) if lane["mem_gb"] else "", mem_per_cpu_mb="")
    if re.search(r"(?<!\$)\{mem_per_cpu_mb\}", _raw_template(lane)):
        return dict(mem_gb="", mem_per_cpu_mb=str(math.ceil(1024 * per)))
    total = per if lane["kind"] == "sge" else math.ceil(round(per * max(1, int(lane["cpus"] or 0)), 6))
    return dict(mem_gb=_num(total), mem_per_cpu_mb="")


def _host_memory(lane: dict) -> str:
    """The job script's line that tells the job its memory request (CELERIS_HOST_GB, gpu.requested_memory), before the
    lane's own setup lines (which may set another): the total the script asks the scheduler for - mem_gb, or memory per
    core x cores. Nothing when the script names no memory ({mem_gb} / {mem_per_cpu_mb} not in it) or the lane sets
    none: the job then sizes itself from the node's memory and its cgroup, as before. Without it a job on a cluster
    that enforces no memory cgroup sized its host memory from the whole node."""
    if not re.search(r"(?<!\$)\{(mem_gb|mem_per_cpu_mb)\}", _raw_template(lane)):
        return ""
    try:
        per = float(lane.get("mem_per_cpu_gb") or 0)
        total = per * max(1, int(lane.get("cpus") or 0)) if per > 0 else float(lane.get("mem_gb") or 0)
    except (TypeError, ValueError):
        return ""
    return f"export CELERIS_HOST_GB={_num(total)}\n" if total > 0 else ""


def values(lane: dict, command: str, job_name: str, log: str, workdir: str) -> dict:
    """The placeholders' values for one submission."""
    return dict(command=command, job_name=re.sub(r"[^A-Za-z0-9_.-]", "_", job_name)[:60], queue=lane["queue"],  # (= job_name())
                account=lane["account"], gpus=_num(lane["gpus"]) if lane["gpus"] else "",
                cpus=_num(lane["cpus"]) if lane["cpus"] else "", **_memory(lane),
                time=lane["time"], time_hm=_time_hm(lane["time"]), log=log, workdir=workdir,
                extra="\n".join(x for x in (lane["extra"], node_flags(lane)) if x),
                setup=SCRUB + _host_memory(lane) + lane["setup"], python=lane["python"], scratch=lane["scratch"],
                scratch_gb=_num(lane["scratch_gb"]) if lane["scratch_gb"] else "",
                hosts=",".join(asked_hosts(lane)), hosts_sp=" ".join(asked_hosts(lane)))


DIRECTIVE = re.compile(r"^\s*#((SBATCH|BSUB|PBS)\b|\$\s)")
# a Slurm / LSF directive naming the job's output or error file: the scheduler fills % patterns in the whole value,
# whichever placeholder a template builds it from ({log}, or {workdir}/name)
# (the option anywhere on the directive's line: "#SBATCH --partition=gpu --output={workdir}/run.log" names it too)
_OUT_FILE = re.compile(r"^\s*#+(SBATCH\b.*?(?<![\w-])(-o|-e|--output|--error)(?![\w-])"
                       r"|BSUB\b.*?(?<![\w-])-(o|e|oo|eo)(?![\w-]))")
_NUMBER = re.compile(r"(\d+(\.\d+)?)?")
# the form of each value that is not a path or the lane's own shell text, as a script takes it
_VALUE_RE = dict(queue=NAME_RE, account=NAME_RE, gpus=_NUMBER, cpus=_NUMBER, mem_gb=_NUMBER, mem_per_cpu_mb=_NUMBER,
                 scratch_gb=_NUMBER, time=re.compile(r"((\d+-)?\d+(:\d{1,2}){0,2})?"), time_hm=re.compile(r"[\d:]*"),
                 job_name=re.compile(r"[A-Za-z0-9_.-]*"), hosts=re.compile(r"[A-Za-z0-9_.,-]*"),
                 hosts_sp=re.compile(r"[A-Za-z0-9_. -]*"))
_VALUE_WHAT = dict(queue="a name of letters, digits and - _ . : @ ,", account="a name of letters, digits and - _ . : @ ,",
                   gpus="a number", cpus="a number", mem_gb="a number", mem_per_cpu_mb="a number", scratch_gb="a number",
                   time="hours:minutes:seconds, days-hours:minutes:seconds or minutes", time_hm="hours:minutes",
                   job_name="letters, digits and _ . -", hosts="node names", hosts_sp="node names")
PATHS = ("log", "workdir")            # quoted where they need it: a project path may hold spaces or quotes
_PLAIN = re.compile(r"[^\w@%+=:,./-]").search


_PATH_OK = re.compile(r"[\w@%+=:,./ ()-]*")


def path_problem(path: str, what: str = "path") -> str:
    """Why a path cannot go into a cluster job's script or commands ("" when it can): it may hold letters, digits,
    spaces and _ @ % + = : , . / - ( ) only (parentheses: common in folder names - "data (copy)" - and read by the
    shell only outside quotes, where every placeholder is quoted; inside quotes of the template's own they are text). A submit script is shell text and its template is the user's: a path is
    quoted for the place it lands in, but no quoting holds in every place a template can put it (a heredoc, `...`,
    $(...) inside quotes, bash -c "{command}", sbatch "{script}"), and there a folder named a$(...), a`...` or
    a"; ...; " ran as commands - on the node, or on this machine - as the user who submits. Such a path is refused
    instead (a link to the project folder under another name works)."""
    bad = sorted(set(_PATH_OK.sub("", str(path))))
    if not bad:
        return ""
    shown = " ".join("line break" if c in "\r\n" else "tab" if c == "\t" else repr(c)[1:-1] if c.isprintable() else
                     f"\\x{ord(c):02x}" for c in bad)
    return (f"the {what} {str(path)!r} holds characters a cluster job's script cannot carry safely ({shown}): the "
            f"script is shell text, in which these characters are read as commands or quotes. Rename the folder, or "
            f"make a symbolic link to the project folder under a plain name (letters, digits, spaces, parentheses "
            f"and _ @ % + = : , . / -) and open the project through the link")


def _quote_open(text: str) -> str:
    """The quote a piece of a script line leaves open at its end, as bash reads it: "'", '"' or "" (none)."""
    q, k = "", 0
    while k < len(text):
        c = text[k]
        if q == "'":
            q = "" if c == "'" else q
        elif c == "\\":
            k += 1
        elif c in "'\"":
            q = "" if q == c else c if not q else q
        k += 1
    return q


def _quoted(v: str, line: str, before: str, lsf: bool = False) -> str:
    r"""A path placeholder's value for its place in a line (before: the line up to it). The path holds no shell
    character but spaces (path_problem, checked by render): as is without one, or inside quotes of the template's own;
    else in a directive double quotes, in shell text single quotes."""
    import shlex
    if not v or not _PLAIN(v) or _quote_open(before):
        return v
    s = line.lstrip()
    if DIRECTIVE.match(line) or s.startswith("##"):
        return '"' + v + '"'
    return shlex.quote(v)


def render(template: str, vals: dict) -> str:
    """The template with its placeholders filled in: a directive line with an empty value is left out (a commented
    hint "##SBATCH ..." too), a value of several lines repeats its line; other text (${SHELL_VARS}) stays. {log} and
    {workdir} are quoted for their line (_quoted)."""
    out = []
    for line in template.split("\n"):
        names = [m for m in re.findall(r"(?<!\$)\{(\w+)\}", line) if m in vals]
        if not names:
            out.append(line)
            continue
        directive = bool(DIRECTIVE.match(line)) or line.lstrip().startswith("##")
        if directive and any(str(vals[n]).strip() == "" for n in names):
            if re.search(r"(?:^|:)host=", line):       # (template_of's chosen node: dropped with the line, the job
                empty = [n for n in names if str(vals[n]).strip() == ""]            # would run on any node)
                raise LaneError(f"the select line that keeps this job to its chosen node would be left out: "
                                f"{', '.join('{' + n + '}' for n in empty)} has no value for this job - give it a "
                                f"value, or run on any node")
            continue
        multi = [n for n in names if "\n" in str(vals[n]) and n not in PATHS]
        names_out = _OUT_FILE.match(line)                 # (a directive that names the job's output / error file)
        for n in names:                                   # (a path holds nothing the shell reads: path_problem)
            if n in _VALUE_RE and not _VALUE_RE[n].fullmatch(str(vals[n])):
                # a value of the lane or of one job, put where the template says - a line of shell, a quoted string, a
                # heredoc: only the form its field has (a number, a name, a time), whatever checked it before
                raise LaneError(f"{n}: {str(vals[n])[:60]!r} is not a value a submit script takes for it "
                                f"({_VALUE_WHAT[n]})")
            if n in PATHS:
                why = path_problem(str(vals[n]))
                if why:
                    raise LaneError(why)
                if (n == "log" or names_out) and re.match(r"\s*#+BSUB\b", line) and re.search(r"%[JI]", str(vals[n])):
                    raise LaneError(f"the path {str(vals[n])!r} holds %J or %I, which LSF replaces in the name of a "
                                    f"job's output file (the cluster log would be written elsewhere): rename the folder")
        rows = str(vals[multi[0]]).split("\n") if multi else [None]
        for r in rows:
            if multi and directive and not r.strip():
                continue

            def sub(m, r=r, line=line):
                n = m.group(1)
                if n not in vals:
                    return m.group(0)
                if multi and n == multi[0]:
                    return r
                if n in PATHS:
                    v = str(vals[n])
                    if (n == "log" or names_out) and line.lstrip().startswith(("#SBATCH", "##SBATCH")):
                        v = v.replace("%", "%%")      # (sbatch fills %j, %x ... in --output / --error: a % of the path
                    return _quoted(v, line, line[:m.start()])     # itself is %%, else the log went to another file)
                return str(vals[n])
            out.append(re.sub(r"(?<!\$)\{(\w+)\}", sub, line))
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------------ commands
class Shell:
    """A shell kept open for a lane's commands (lane "shell", e.g. ssh -T login-node bash --norc --noprofile -s):
    each command is written to its stdin, its output read back up to a marker line with its exit code; stderr goes
    to a file there and is read back after the marker. One command at a time; a shell that died or did not answer
    in time is closed and opened again for the next command."""
    _open: dict = {}
    _guard = threading.Lock()

    def __init__(self, cmd: str):
        import queue
        import secrets
        self.cmd, self.lock, self.tok = cmd, threading.Lock(), secrets.token_hex(8)
        self.broken = False                      # a command timed out or the shell ended: never used again
        self.p = subprocess.Popen(["bash", "-c", cmd], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1)
        self.lines, self.errs = queue.Queue(), []

        def read(f, put):
            for line in f:
                put(line)
            put(None)
        threading.Thread(target=read, args=(self.p.stdout, self.lines.put), daemon=True).start()
        threading.Thread(target=read, args=(self.p.stderr, lambda x: x is not None and self.errs.append(x)),
                         daemon=True).start()
        self.p.stdin.write('E=$(mktemp 2>/dev/null || echo /tmp/celeris_shell_$$)\n')
        self.p.stdin.flush()

    def alive(self) -> bool:
        return not self.broken and self.p.poll() is None

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            self.p.wait(2)
        except subprocess.TimeoutExpired:
            self.p.kill()

    def run(self, cmd: str, timeout: float) -> tuple[int, str, str]:
        """(exit code, stdout, stderr) of cmd. Each command has markers of its own (start, stderr, end) and reads only
        what follows its start marker; a command without an answer in time makes the shell unusable at once (under
        its lock): a caller coming next read the late reply of a timed-out command as its own (a submit's job id)."""
        import queue
        import secrets
        k = f"{self.tok}_{secrets.token_hex(4)}"
        begin, end, mid = f"__celeris_go_{k}", f"__celeris_rc_{k}", f"__celeris_err_{k}"
        t0 = time.time()
        with self.lock:
            if self.broken:
                return 127, "", f"the lane's shell ({self.cmd}) is closed: an earlier command got no answer in time"
            try:
                self.p.stdin.write(f"echo {begin}; ( {cmd}\n) </dev/null 2>\"$E\"; rc=$?; echo; echo {mid}; "
                                   f"cat \"$E\"; echo; echo {end} $rc\n")
                self.p.stdin.flush()
            except OSError as e:
                self.broken = True
                return 127, "", f"the lane's shell ({self.cmd}) is closed: {e}"
            out, err, cur, started = [], [], None, False
            while True:
                try:
                    line = self.lines.get(timeout=max(0.1, timeout - (time.time() - t0)))
                except queue.Empty:
                    self.broken = True
                    return 124, "", f"no answer within {timeout:.0f} s: {cmd}"
                if line is None:
                    self.broken = True
                    return 127, "".join(out), "".join(err + self.errs[-4:]) or f"the lane's shell ended: {self.cmd}"
                if not started:                  # (anything before this command's start: not its answer)
                    started = line.rstrip("\n") == begin
                    continue
                if line.startswith(end):
                    rc = int(line.split()[1]) if len(line.split()) > 1 else 1
                    strip = lambda x: "".join(x)[:-1] if "".join(x).endswith("\n") else "".join(x)   # (the echo)
                    return rc, strip(out), strip(err)
                if line.rstrip("\n") == mid:
                    cur = err
                    continue
                (out if cur is None else err).append(line)

    @classmethod
    def get(cls, cmd: str) -> "Shell":
        with cls._guard:
            sh = cls._open.get(cmd)
            if sh is None or not sh.alive():
                sh = cls._open[cmd] = Shell(cmd)
            return sh

    @classmethod
    def drop(cls, cmd: str, which: "Shell | None" = None):
        """Close the lane's shell - only `which` when given: a caller dropping the shell its command failed in never
        closes a new one another caller opened since."""
        with cls._guard:
            sh = cls._open.get(cmd)
            if sh is None or (which is not None and sh is not which):
                sh = None
            else:
                cls._open.pop(cmd, None)
        if which is not None and sh is None:
            which.close()
        elif sh is not None:
            sh.close()


def run_cmd(cmd: str, timeout: float = 60.0, shell: str = "") -> tuple[int, str, str]:
    """A lane command through bash: (exit code, stdout, stderr); shell: in the lane's open shell (Shell)."""
    if shell:
        sh = Shell.get(shell)
        code, out, err = sh.run(cmd, timeout)
        if code in (124, 127):                    # no answer / closed: a new shell next time
            Shell.drop(shell, sh)
        return code, out, err
    try:
        p = subprocess.run(["bash", "-c", cmd], capture_output=True, text=True, encoding="utf-8", errors="replace",
                           timeout=timeout)
    except subprocess.TimeoutExpired:
        return 124, "", f"no answer within {timeout:.0f} s: {cmd}"
    except OSError as e:
        return 127, "", str(e)
    return p.returncode, p.stdout, p.stderr


_ID = re.compile(r"[A-Za-z0-9_.\[\]:@-]+")


def safe_id(cid) -> str:
    """A cluster job id as it may go into a command: letters, digits and _ . [ ] : @ - (Slurm arrays 12_[1-4], PBS
    123.server, SGE 123.1). An id comes from the catalog's params or a lane's job_id pattern: unchecked, '1;cmd' would
    run as a command in status / cancel / final."""
    s = str(cid)
    if not _ID.fullmatch(s):
        raise LaneError(f"not a cluster job id: {s[:40]!r}")
    return s


def _fill(cmd: str, **kw) -> str:
    import shlex
    for k, v in kw.items():
        if "{" + k + "}" not in cmd:                   # (only what the command uses: a login node given {script_node}
            continue                                   # is not refused for this machine's path of the script)
        if k in ("script", "script_node"):             # (in a command of the lane's own: sbatch "{script}" - no quoting
            why = path_problem(str(v), "path of the submit script")     # holds there; a path with nothing to quote does)
            if why:
                raise LaneError(why)
        if k in ("script", "script_node", "name"):
            v = shlex.quote(str(v))
        elif k == "id":
            v = shlex.quote(safe_id(v))
        elif k in ("ids", "ids_sp"):
            sep = "," if k == "ids" else " "
            parts = [safe_id(x) for x in str(v).split(sep) if x]
            v = shlex.quote(",".join(parts)) if k == "ids" else " ".join(shlex.quote(x) for x in parts)
        else:
            v = str(v)
        cmd = cmd.replace("{" + k + "}", v)
    return cmd


def submit(lane: dict, script: str) -> str:
    """Submit a script; the cluster's job id, or LaneError with what the cluster said - LaneUnknown when the command's
    answer was lost (no answer in time, a dropped login, the scheduler's own time-out, exit 0 without a job id): the
    cluster may have taken the job, so the caller must not treat it as refused (cluster.submit)."""
    require_approved(lane)
    c = commands(lane)
    sh = lane.get("shell", "")
    code, out, err = run_cmd(_fill(c["submit"], script=script, script_node=to_node(lane, script)), shell=sh)
    m = re.search(c["job_id"], out, re.M) or re.search(c["job_id"], err, re.M)
    if code != 0 or m is None:
        msg = (err.strip() or out.strip() or f"exit code {code}").splitlines()
        text = " | ".join(msg[-4:])
        if code == 124 or (sh and code == 127) or (code == 0 and m is None) or _LOST_ANSWER.search(err + "\n" + out):
            raise LaneUnknown(f"the submit command's answer was lost ({c['submit'].split()[0]}): " + text)
        raise LaneError(f"the cluster did not take the job ({c['submit'].split()[0]}): " + text)
    return safe_id(m.group(1))


def job_name(name: str) -> str:
    """A job's name as the submit script carries it (values)."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:60]


def find(lane: dict, name: str) -> list[str] | None:
    """The cluster ids of the user's unfinished jobs named `name` (job_name), [] when the cluster lists none; None
    when it cannot be asked: a kind without such a command (SGE, your own commands), a lane with its own submit or
    status command (where the kind's command would have to run is not known), or the command failed."""
    cmd = FIND.get(lane.get("kind"))
    if not cmd or lane.get("submit") or lane.get("status"):
        return None
    require_approved(lane)
    want = job_name(name)
    code, out, err = run_cmd(_fill(cmd, name=want), shell=lane.get("shell", ""))
    ids = []
    for ln in out.splitlines():
        w = [x.strip() for x in ln.strip().split("|")]
        if len(w) > 1 and w[1] != want:           # (the whole name, as submitted: never a job of a longer or cut name)
            continue
        w = w[0].split()
        if w and re.fullmatch(r"\d+\+\d+", w[0]):       # (a heterogeneous Slurm job's component 123+0: the job 123)
            w[0] = w[0].split("+")[0]
        if w and w[0][:1].isdigit() and _ID.fullmatch(w[0]) and w[0] not in ids:
            ids.append(w[0])
    if ids:
        return ids
    if code in (124, 127) or _LOST_ANSWER.search(err + "\n" + out):
        return None
    if code == 0 or _unknown_ids(err + out) or re.search(r"no (?:unfinished |matching )?jobs?", err + out, re.I):
        return []
    return None


def cancel(lane: dict, cid: str) -> str:
    require_approved(lane)
    sh = lane.get("shell", "")
    code, out, err = run_cmd(_fill(commands(lane)["cancel"], id=cid), shell=sh)
    if code != 0 and not _unknown_ids(err + out):         # once more: a busy controller times out now and then
        time.sleep(2.0)
        code, out, err = run_cmd(_fill(commands(lane)["cancel"], id=cid), shell=sh)
    if code != 0:
        raise LaneError(f"the cluster did not cancel job {cid}: " + (err.strip() or out.strip() or f"exit code {code}"))
    return out.strip()


def held_reason(lane: dict, cid: str) -> str:
    """Why the cluster holds a job in its error state (SGE: qstat -j's "error reason" lines); "" when it cannot tell."""
    if lane.get("kind") != "sge":
        return ""
    try:
        code, out, _ = run_cmd(f"qstat -j {int(cid)}", shell=lane.get("shell", ""))
    except (ValueError, OSError):
        return ""
    found = [m.group(1).strip() for m in re.finditer(r"^error reason\s*\d*:\s*(.+)$", out, re.M)] if code == 0 else []
    return "; ".join(dict.fromkeys(found))


def status(lane: dict, ids: list[str]) -> dict:
    """{cluster id: dict(state=pending / running / done / failed, where=node or why it waits, reason=why it failed)}
    of the ids the cluster still knows; ids it does not know are left out. LaneError when it cannot be asked."""
    if not ids:
        return {}
    require_approved(lane)
    c = commands(lane)
    parse = PARSERS[c["parse"]]
    sh = lane.get("shell", "")
    code, out, err = run_cmd(_fill(c["status"], ids=",".join(ids), ids_sp=" ".join(ids)), shell=sh)
    got = {k: v for k, v in parse(out).items() if k in ids or _short(k) in ids}
    got = {(k if k in ids else _short(k)): v for k, v in got.items()}
    if code != 0 and not got and not _unknown_ids(err + out):
        raise LaneError(f"could not ask the cluster ({c['status'].split()[0]}): "
                        + (err.strip() or out.strip() or f"exit code {code}").splitlines()[-1])
    ask = [i for i in ids if i not in got or (got[i]["state"] == "failed" and not got[i].get("reason"))]
    if ask and c["final"]:
        if "{id}" in c["final"]:
            outs = [run_cmd(_fill(c["final"], id=i), shell=sh)[1] for i in ask]
        else:
            outs = [run_cmd(_fill(c["final"], ids=",".join(ask), ids_sp=" ".join(ask)), shell=sh)[1]]
        for o in outs:
            for k, v in parse(o).items():
                k = k if k in ids else _short(k)
                if k in ask and (k not in got or v.get("reason") or v["state"] != "failed"):
                    got[k] = dict(got.get(k, {}), **{a: b for a, b in v.items() if b})
    return got


def _short(cid: str) -> str:
    return cid.split(".")[0]


def _unknown_ids(text: str) -> bool:
    """The command's answer means it does not know these jobs (not "bash: squeue: command not found": a login whose
    PATH lost the scheduler says nothing about them, and read this way every job on the lane was failed as lost)."""
    return bool(re.search(r"invalid job id|not found|unknown job|do not exist|does not exist|job has finished",
                          re.sub(r"command not found|no such file or directory", "", text, flags=re.I), re.I))


# ------------------------------------------------------------------------------------------------------ parsers
_SLURM = dict(PENDING="pending", CONFIGURING="pending", REQUEUED="pending", REQUEUE_HOLD="pending",
              REQUEUE_FED="pending", RESIZING="pending", SUSPENDED="pending", RUNNING="running", COMPLETING="running",
              STAGE_OUT="running", SIGNALING="running", COMPLETED="done",
              # held or stopped, not ended: read as failed, the job was failed here while the cluster kept it
              RESV_DEL_HOLD="pending", SPECIAL_EXIT="pending", STOPPED="running")
_WHY = dict(TIMEOUT="stopped by the cluster at its time limit", OUT_OF_MEMORY="stopped by the cluster: out of memory",
            NODE_FAIL="its node failed", CANCELLED="cancelled on the cluster", PREEMPTED="preempted by another job",
            BOOT_FAIL="its node did not start", DEADLINE="past its deadline", FAILED="failed",
            RUNLIMIT="stopped by the cluster at its time limit", MEMLIMIT="stopped by the cluster: out of memory",
            OWNER="cancelled on the cluster (by its owner)", ADMIN="cancelled on the cluster (by an administrator)",
            FORCE_OWNER="cancelled on the cluster (by its owner)", FORCE_ADMIN="cancelled on the cluster (by an administrator)",
            CPULIMIT="stopped by the cluster at its CPU time limit", SWAP="stopped by the cluster: out of memory (swap)",
            UNKNOWN="ended for an unknown reason")


def parse_slurm(text: str) -> dict:
    """squeue -o "%i|%T|%R" and sacct -P -o JobID,State,ExitCode,NodeList lines."""
    out = {}
    for line in text.splitlines():
        p = [x.strip() for x in line.strip().split("|")]
        if len(p) < 2 or not p[0] or not re.match(r"^\d", p[0]):
            continue
        jid, st = p[0].split(".")[0], p[1].split()[0].upper().rstrip("+")
        if "+" in jid:                                    # a heterogeneous job's component 123+0: the job is 123 (the
            if not jid.endswith("+0") and jid.split("+")[0] in out:      # id sbatch printed), as its first one goes
                continue
            jid = jid.split("+")[0]
        if len(p) >= 4:                                   # sacct: JobID|State|ExitCode|NodeList
            where, code = p[3], p[2]
        else:                                             # squeue: JobID|State|Reason or node list
            where, code = (p[2] if len(p) > 2 else ""), ""
        state = _SLURM.get(st, "failed")
        where = where.strip("()") if state != "failed" else where
        if state == "pending" and where not in ("None", "(null)", ""):
            where = plain_pending(where)
        r = dict(state=state, where="" if where in ("None", "(null)") else where, raw=st)
        if state == "failed":
            r["reason"] = _WHY.get(st, st.lower())
            if st == "FAILED" and code:
                r["reason"] += f" (exit code {code.split(':')[0]})"
        elif state == "done" and code and code.split(":")[0] not in ("0", ""):
            r.update(state="failed", reason=f"failed (exit code {code.split(':')[0]})")
        out[jid] = r
    return out


_LSF = dict(PEND="pending", PSUSP="pending", WAIT="pending", PROV="pending", RUN="running", USUSP="running",
            SSUSP="running", DONE="done", EXIT="failed", ZOMBI="failed", UNKWN="running")


def parse_lsf(text: str) -> dict:
    """bjobs -o "jobid stat exec_host delimiter='|'" lines, or bjobs -l blocks (the TERM_ reason of an EXIT job)."""
    out = {}
    if "Job <" in text:                                   # bjobs -l: one block per job
        for blk in re.split(r"(?=^Job <\d+>)", text, flags=re.M):
            m = re.match(r"Job <(\d+)>", blk)
            if not m:
                continue
            flat = re.sub(r"\n\s+", "", blk)              # bjobs -l wraps long lines with an indent
            st = re.search(r"Status <(\w+)>", flat)
            state = _LSF.get(st.group(1), "failed") if st else "failed"
            r = dict(state=state, raw=st.group(1) if st else "")
            term = re.search(r"TERM_(\w+)", flat)
            code = re.search(r"[Ee]xited with exit code (\d+)", flat)
            if term:
                r.update(state="failed", reason=_WHY.get(term.group(1), term.group(1).lower().replace("_", " ")))
            elif state == "failed" or code:
                r.update(state="failed", reason=f"failed (exit code {code.group(1)})" if code else "failed")
            host = re.search(r"[Ss]tarted \d+ Task\(s\) on Host\(s\) <([^>]+)>|on Host\(s\) <([^>]+)>", flat)
            if host:
                r["where"] = host.group(1) or host.group(2)
            out[m.group(1)] = r
        return out
    for line in text.splitlines():
        p = [x.strip() for x in line.strip().split("|")]
        if len(p) < 2 or not p[0].isdigit():
            continue
        st = p[1].upper()
        state = _LSF.get(st, "failed")
        r = dict(state=state, where=p[2] if len(p) > 2 and p[2] not in ("-", "") else "", raw=st)
        if state == "pending" and len(p) > 3 and p[3] not in ("-", ""):
            r["where"] = plain_pending(p[3])              # pend_reason: why it waits
        if state == "failed":
            r["reason"] = ""                              # bjobs -l tells why
        out[p[0]] = r
    return out


_PBS = dict(Q="pending", H="pending", W="pending", T="pending", S="pending", U="pending", M="pending", B="running",
            R="running", E="running", X="done", C="done", F="done")


def parse_pbs(text: str) -> dict:
    """qstat -f (-x) blocks: Job Id, job_state, exec_host, exit_status / Exit_status, comment."""
    out = {}
    for blk in re.split(r"(?=^Job Id:)", text, flags=re.M):
        m = re.match(r"Job Id:\s*(\S+)", blk)
        if not m:
            continue
        flat = re.sub(r"\n\t", "", blk)                   # qstat -f continues long values on tab-indented lines
        kv = dict(re.findall(r"^\s+([\w.]+) = (.*)$", flat, re.M))
        st = kv.get("job_state", "").strip()
        state = _PBS.get(st, "pending")
        r = dict(state=state, where=kv.get("exec_host", "").split("/")[0], raw=st)
        code = kv.get("Exit_status", kv.get("exit_status"))
        if state == "done" and code not in (None, "", "0"):
            c = int(code)
            why = ("stopped by the cluster at its time limit" if c == -29 or "walltime" in kv.get("comment", "").lower()
                   else "stopped by the cluster: out of memory" if c in (-27, -25) else
                   f"killed by signal {c - 256}" if c > 256 else f"failed (exit code {c})")
            r.update(state="failed", reason=why)
        out[m.group(1)] = r
        out[_short(m.group(1))] = r
    return out


_SGE = dict(qw="pending", hqw="pending", hRwq="pending", w="pending", r="running", t="running", Rr="running",
            Rt="running", s="running", S="running", dr="running", dt="running")


def parse_sge(text: str) -> dict:
    """qstat table lines (job-ID prior name user state ...), or qacct -j records (failed, exit_status)."""
    out = {}
    if re.search(r"^jobnumber\s", text, re.M):            # qacct -j
        for blk in re.split(r"^=+\s*$", text, flags=re.M):
            kv = dict(re.findall(r"^(\w+)\s+(.*?)\s*$", blk, re.M))
            if "jobnumber" not in kv:
                continue
            failed = kv.get("failed", "0").split()[0]
            code = kv.get("exit_status", "0").split()[0]
            r = dict(state="done", where=kv.get("hostname", ""), raw="qacct")
            if failed != "0":
                txt = kv.get("failed", "")
                why = ("stopped by the cluster at a limit (time or memory): " + txt.split(":", 1)[-1].strip()
                       if "limit" in txt else f"failed ({txt})")
                r.update(state="failed", reason=why)
            elif code != "0":
                c = int(code)
                r.update(state="failed", reason=f"killed by signal {c - 128}" if c > 128 else f"failed (exit code {c})")
            out[kv["jobnumber"]] = r
        return out
    for line in text.splitlines():
        p = line.split()
        if len(p) < 5 or not p[0].isdigit():
            continue
        st = p[4]
        if "E" in st:
            out[p[0]] = dict(state="failed", reason="in the cluster's error state (Eqw)", raw=st, held=True)
            continue
        state = _SGE.get(st, "running" if "r" in st else "pending")
        where = next((x for x in p[5:] if "@" in x), "")
        out[p[0]] = dict(state=state, where=where.split("@")[-1] if where else "", raw=st)
    return out


_SIMPLE = {**{k.lower(): v for k, v in _SLURM.items()}, **{k.lower(): v for k, v in _LSF.items()},
           "queued": "pending", "waiting": "pending", "pending": "pending", "running": "running", "done": "done",
           "finished": "done", "completed": "done", "failed": "failed", "error": "failed", "cancelled": "failed",
           "killed": "failed", "timeout": "failed"}


def parse_simple(text: str) -> dict:
    """Lines "<id> <state> [where or why]" (custom lanes): state pending / running / done / failed (or the
    scheduler's own words: PENDING, RUN, ...)."""
    out = {}
    for line in text.splitlines():
        p = line.split(None, 2)
        if len(p) < 2:
            continue
        state = _SIMPLE.get(p[1].lower())
        if state is None:
            continue
        r = dict(state=state, where=p[2].strip() if len(p) > 2 and state != "failed" else "", raw=p[1])
        if state == "failed":
            r["reason"] = (p[2].strip() if len(p) > 2 else "") or _WHY.get(p[1].upper(), "failed")
        out[p[0]] = r
    return out


PARSERS = dict(slurm=parse_slurm, lsf=parse_lsf, pbs=parse_pbs, sge=parse_sge, simple=parse_simple)


_PEND = ((r"ngpus|gpu", "waiting for free GPUs"), (r"job slot|slots|processors|ncpus|cpus?\b", "waiting for free CPU cores"),
         (r"\bmem", "waiting for free memory"), (r"user.*limit|limit.*user|JL/U|QOSMax|AssocMax", "held by a per-user limit"),
         (r"priority", "behind jobs with a higher priority"), (r"^resources$", "waiting for free resources"),
         (r"dependency", "waiting for another job"), (r"closed|unavail|down|drain", "its nodes are closed or down"),
         (r"not enough hosts|host.*(not )?(satisf|qualif)|select", "no node meets its requirements now"))


def plain_pending(text: str) -> str:
    """A scheduler's pending reason in plain words (LSF pend_reason, Slurm %R); the original after a colon."""
    t = str(text or "").strip().strip("()").rstrip(";").strip()
    if not t:
        return ""
    for pat, words in _PEND:
        if re.search(pat, t, re.I):
            return words if " " not in t else f"{words}: {t[:90]}"
    return t[:120]


def describe_state(lane: dict, st: dict | None) -> str:
    """"pending in partition gpu (Priority)", "running on node01", ... for the dashboard."""
    if not st:
        return "submitted"
    word = KINDS.get(lane.get("kind"), KINDS["custom"]).get("queue_word", "queue")
    q = f" in {word} {lane['queue']}" if lane.get("queue") else ""
    if st["state"] == "pending":
        return f"pending{q}" + (f" ({st['where']})" if st.get("where") else "")
    if st["state"] == "running":
        return "running" + (f" on {st['where']}" if st.get("where") else "")
    if st["state"] == "done":
        return "ended on the cluster"
    return st.get("reason") or "failed on the cluster"


def kind_commands(kind: str) -> list[str]:
    """The programs a kind's commands run on this machine (sbatch, squeue, ...): the Compute & storage page checks
    they are on the PATH."""
    k = KINDS.get(kind, {})
    out = []
    for c in ("submit", "status", "final", "cancel"):
        w = (k.get(c) or "").split()
        if w and w[0] not in out:
            out.append(w[0])
    return out


def kinds_info() -> dict:
    """The built-in kinds for the Compute & storage page: their scripts and commands."""
    return {k: dict(v) for k, v in KINDS.items()}


# ------------------------------------------------------------------------------------------------------ GPU survey
# What the cluster's nodes hold, for the job form ("the cluster gives the job N GPUs", capped at the most GPUs one node
# has: a job cannot span nodes) and the Compute & storage page. Two sources: the scheduler's node list (one command,
# run when a lane is saved and by Survey GPUs) and nvidia-smi on the node a lane Test job ran on (cluster.probe; the
# ground truth: at one LSF site lshosts / bhosts GPU columns read 0 on GPU nodes). Never one job per node: a site's
# scheduler is shared, and floods of short jobs are what its administrators forbid.
SECTION = "#celeris-section#"
GPU_QUERY = {        # one shell line per kind; sections apart by SECTION lines
    "slurm": 'sinfo -N -h -o "%N|%P|%G|%t|%c|%m"{p_queue}',
    "lsf": ("lshosts -gpu -w 2>/dev/null; echo '" + SECTION + "'; lsload -gpuload -w 2>/dev/null; echo '" + SECTION
            + "'; bhosts -w; echo '" + SECTION + "'; {q_hosts}"),
    "pbs": "pbsnodes -a",
    "sge": "qhost -F -q",
}
SURVEY_JOBS_KEPT = 64                       # nodes a Test job reported, newest kept


def survey_command(lane: dict) -> str:
    """The scheduler command that lists the lane's nodes and their GPUs ("" for a custom lane), with the lane's own
    prefix when its status command starts with one (ssh login-node ...): run where the lane's commands run."""
    import shlex
    k = lane.get("kind")
    q = str(lane.get("queue") or "").strip()
    if k not in GPU_QUERY:
        return ""
    cmd = GPU_QUERY[k].format(p_queue=f" -p {shlex.quote(q)}" if q else "",
                              q_hosts=(f"bqueues -l {shlex.quote(q)}; echo '{SECTION}'; bmgroup -w" if q else "true"))
    st = commands(lane)["status"]
    m = re.search(r"(?<![\w./-])" + re.escape(KINDS[k]["status"].split()[0]) + r"\b", st)
    if m and st[:m.start()].strip():                      # "ssh login-node bjobs ...": the same way there
        pre = st[:m.start()].rstrip().rstrip("'\"").rstrip()
        return f"{pre} {shlex.quote(cmd)}"
    return cmd


def _mem_from_name(name: str) -> float | None:
    """GPU memory in a model name (a100_80gb, A100-SXM4-40GB, TeslaV100_SXM2_32GB): GB, else None."""
    m = re.search(r"(?<![\d.])(\d{1,3})\s*gi?b(?![a-z0-9])", str(name or ""), re.I)
    return float(m.group(1)) if m else None


def _gb(text) -> float | None:
    """A memory value in GB: "24564" / "24564 MiB" (nvidia-smi: MiB), "15.7G", "11264M", "24GB"."""
    m = re.match(r"\s*([\d.]+)\s*([KMGT]?)(i?B)?", str(text or ""), re.I)
    if not m:
        return None
    v, u = float(m.group(1)), m.group(2).upper()
    return {"": v / 1024, "K": v / 1024 ** 2, "M": v / 1024, "G": v, "T": v * 1024}[u]


def _gpus(n: int, name: str = "", mem=None) -> list[dict]:
    return [dict(name=name or "", memory_gb=mem if mem is not None else _mem_from_name(name)) for _ in range(max(0, n))]


def parse_survey_slurm(text: str, queue: str = "") -> list[dict]:
    """sinfo -N -h -o "%N|%P|%G|%t|%c|%m": one line per node and partition; %G gres "gpu:a100:4(S:0-1)", "gpu:4",
    several comma-separated, "(null)" without."""
    nodes = {}
    for line in text.splitlines():
        p = [x.strip() for x in line.split("|")]
        if len(p) < 4 or not p[0]:
            continue
        host, part, gres, state = p[0], p[1].rstrip("*"), p[2], p[3].rstrip("*~#!%$@^-+")
        gl = []
        for item in re.split(r",(?![^(]*\))", gres):
            m = re.match(r"\s*gpu(?::([^:(,]+))?:(\d+)", item)
            if m:
                gl += _gpus(int(m.group(2)), m.group(1) or "")
        n = nodes.setdefault(host, dict(host=host, state=state, gpus=gl, partitions=[]))
        if part and part not in n["partitions"]:
            n["partitions"].append(part)
        if len(gl) > len(n["gpus"]):
            n["gpus"] = gl
        if len(p) > 4 and p[4].isdigit():
            n["cpus"] = int(p[4])
        if len(p) > 5 and re.fullmatch(r"\d+", p[5]):
            n["mem_gb"] = round(int(p[5]) / 1024, 1)
    return list(nodes.values())


def _lsf_table(text: str) -> list[dict]:
    """A GPU table of lshosts -gpu / lsload -gpuload / bhosts -gpu: a header line (HOST_NAME ...), one line per GPU,
    the host named on its first GPU's line only. [{host, cols: {header: value}}]."""
    rows, head, host = [], None, None
    for line in text.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0].upper() == "HOST_NAME":
            head, host = [x.lower() for x in t], None
            continue
        if head is None:
            continue
        if not line[:1].isspace() and not t[0].isdigit():
            host, vals = t[0], t[1:]
        elif host is not None:
            vals = t
        else:
            continue
        rows.append(dict(host=host, cols=dict(zip(head[1:], vals))))
    return rows


def _col(cols: dict, *names):
    return next((cols[n] for n in names if cols.get(n) not in (None, "", "-")), None)


def _lsf_queue_hosts(bqueues: str, bmgroup: str) -> set | None:
    """The hosts of a queue from bqueues -l (its HOSTS line: names, groups "name/", "host+2" preferences, "~host"
    exclusions, "all") and bmgroup -w (the groups' hosts); None: every host."""
    flat = re.sub(r"\n\s+(?=\S)(?![A-Z_]+:)", " ", bqueues)
    m = re.search(r"^\s*HOSTS:\s*(.*)$", flat, re.M)
    if not m:
        return None
    groups = {}
    for line in bmgroup.splitlines():
        t = line.split()
        if len(t) >= 2 and t[0] != "GROUP_NAME":
            groups[t[0].rstrip("/")] = [x for x in t[1:] if x != "("] if not t[1].startswith("(") else []
    words = [re.sub(r"\+\d+$", "", w) for w in m.group(1).split()]
    if any(w in ("all", "allremote", "others") for w in words):
        return None
    allow, todo, seen = set(), list(words), set()
    while todo:
        w = todo.pop()
        if w.startswith("~") or w in seen:
            continue
        seen.add(w)
        if w.endswith("/") or w in groups:
            todo += [re.sub(r"\+\d+$", "", x) for x in groups.get(w.rstrip("/"), [])]
        else:
            allow.add(w)
    return allow


def parse_survey_lsf(text: str, queue: str = "") -> list[dict]:
    """lshosts -gpu -w (models), lsload -gpuload -w (gpu_mtotal), bhosts -w (every host and its status), and for a
    queue bqueues -l (its HOSTS) and bmgroup -w (host groups): the queue's hosts with their GPUs."""
    sec = [x.strip("\n") for x in text.split(SECTION)] + [""] * 5
    gp = {}                                      # host -> {gpu id: dict(name, memory_gb)}
    for blk in sec[:2]:
        for r in _lsf_table(blk):
            c = r["cols"]
            gid = _col(c, "gpu_id", "gpuid", "id")
            if gid is None or not str(gid).isdigit():
                continue
            g = gp.setdefault(r["host"], {}).setdefault(int(gid), dict(name="", memory_gb=None))
            name = _col(c, "gpu_model", "model")
            if name and not g["name"]:
                g["name"] = name
            mem = _col(c, "gpu_mtotal", "mtotal", "total_mem")
            if mem and _gb(mem):
                g["memory_gb"] = round(_gb(mem), 1)
    state = {}
    for line in sec[2].splitlines():
        t = line.split()
        if len(t) >= 2 and t[0] != "HOST_NAME":
            state[t[0]] = t[1]
    allow = _lsf_queue_hosts(sec[3], sec[4]) if queue and sec[3].strip() else None
    out = []
    for host in sorted(set(state) | set(gp)):
        if allow is not None and host not in allow:
            continue
        g = gp.get(host, {})
        gl = [dict(name=g[i]["name"], memory_gb=g[i]["memory_gb"] if g[i]["memory_gb"] is not None
                   else _mem_from_name(g[i]["name"])) for i in sorted(g)]
        out.append(dict(host=host, state=state.get(host, ""), gpus=gl))
    return out


def parse_survey_pbs(text: str, queue: str = "") -> list[dict]:
    """pbsnodes -a blocks: PBS Pro resources_available.ngpus (gpu_model / gpu_type when the site sets them), Torque
    gpus = n and gpu_status (gpu_product_name, gpu_fb_memory_total)."""
    out = []
    for blk in re.split(r"\n\s*\n", text):
        lines = [x for x in blk.splitlines() if x.strip()]
        if not lines or lines[0][:1].isspace():
            continue
        kv = dict(re.findall(r"^\s+([\w.]+)\s*=\s*(.*?)\s*$", "\n".join(lines[1:]), re.M))
        q = kv.get("queue") or kv.get("resources_available.Qlist") or ""
        if queue and q and queue not in re.split(r"[,\s]+", q):
            continue
        n = kv.get("resources_available.ngpus") or kv.get("gpus") or "0"
        n = int(float(n)) if re.fullmatch(r"[\d.]+", n) else 0
        name = kv.get("resources_available.gpu_model") or kv.get("resources_available.gpu_type") or ""
        gl = []
        for gs in re.findall(r"gpu\[\d+\]=(.*?)(?=,gpu\[\d+\]=|$)", kv.get("gpu_status", "")):
            f = dict(x.split("=", 1) for x in gs.split(";") if "=" in x)
            mem = _gb(f.get("gpu_fb_memory_total"))
            gl.append(dict(name=f.get("gpu_product_name", name),
                           memory_gb=round(mem, 1) if mem else _mem_from_name(f.get("gpu_product_name", name))))
        if len(gl) < n:
            gl += _gpus(n - len(gl), name)
        out.append(dict(host=lines[0].strip(), state=kv.get("state", ""), gpus=gl))
    return out


def parse_survey_sge(text: str, queue: str = "") -> list[dict]:
    """qhost -F -q: a line per host, then its resources (hc:gpu=4.000000; the name is the site's: gpu, gpus, cuda ...)
    and its queues (gpu.q BIP 0/0/32)."""
    out, cur, qs = [], None, {}
    for line in text.splitlines():
        if not line.strip() or line.startswith(("HOSTNAME", "---")):
            continue
        if not line[:1].isspace():
            t = line.split()
            if t[0] == "global":
                cur = None
                continue
            cur = dict(host=t[0], state="down" if len(t) > 6 and t[6] == "-" else "", gpus=[])
            qs[t[0]] = []
            out.append(cur)
            continue
        if cur is None:
            continue
        m = re.match(r"\s+\w\w:([\w.-]+)=(.*)$", line)
        if m:
            k, v = m.group(1).lower(), m.group(2).strip()
            if re.fullmatch(r"(n?gpus?|cuda|gpu_count|num_gpus)", k) and re.fullmatch(r"[\d.]+", v):
                cur["gpus"] = _gpus(int(float(v)))
            elif "gpu" in k and ("model" in k or "type" in k or "name" in k):
                cur["model"] = v
            continue
        t = line.split()
        if t:
            qs[cur["host"]].append(t[0])
    for n in out:
        if n.get("model"):
            n["gpus"] = _gpus(len(n["gpus"]), n.pop("model"))
    return [n for n in out if not queue or not qs.get(n["host"]) or queue in qs[n["host"]]]


SURVEY_PARSERS = dict(slurm=parse_survey_slurm, lsf=parse_survey_lsf, pbs=parse_survey_pbs, sge=parse_survey_sge)


def survey_scheduler(project, name: str, timeout: float = 90.0) -> dict:
    """Ask the lane's scheduler for its nodes and their GPUs (one command, where the lane's commands run) and keep it
    with the lane (gpu_survey.scheduler); the lane's survey_summary."""
    lane = get(project, name)
    require_approved(lane)
    cmd = survey_command(lane)
    rec = dict(time=time.time(), nodes=[], command=cmd, error="")
    if not cmd:
        rec["error"] = "a lane with commands of your own: no scheduler query (a Test job reports its node's GPUs)"
    else:
        code, out, err = run_cmd(cmd, timeout=timeout, shell=lane.get("shell", ""))
        try:
            rec["nodes"] = SURVEY_PARSERS[lane["kind"]](out, lane.get("queue", ""))
        except Exception as e:                             # noqa: BLE001 - an unexpected answer is reported
            rec["error"] = f"could not read the scheduler's answer: {type(e).__name__}: {e}"
        said = (err.strip() or out.strip()).splitlines()
        if not rec["nodes"] and not rec["error"]:
            rec["error"] = (f"could not ask the scheduler (exit code {code})" if code != 0 else
                            "the scheduler listed no nodes") + (f": {said[-1][:200]}" if said else "")
    sv = dict(lane.get("gpu_survey") or {}, scheduler=rec)
    return survey_summary(save(project, dict(lane, gpu_survey=sv), scope=lane.get("scope", "user")))


def job_survey_node(result: dict) -> dict | None:
    """A lane Test job's report (cluster.probe) as a surveyed node: its nvidia-smi GPUs (else PyTorch's names), None
    without a host."""
    if not result or not result.get("host"):
        return None
    gl = [dict(name=g.get("name", ""), memory_gb=g.get("memory_gb")) for g in result.get("gpu_list") or []]
    if not gl:
        gl = [dict(name=n, memory_gb=_mem_from_name(n)) for n in result.get("gpus") or []]
    drv = next((g.get("driver") for g in result.get("gpu_list") or [] if g.get("driver")), "")
    return dict(host=str(result["host"]).split(".")[0], time=result.get("time") or time.time(), gpus=gl, driver=drv,
                visible=(result.get("env") or {}).get("CUDA_VISIBLE_DEVICES"))


def record_job_survey(project, name: str, result: dict) -> dict | None:
    """Keep what a lane Test job saw on its node with the lane (gpu_survey.jobs, newest per host); None when the lane
    is not saved (a test from the editor before Save) or the report has no host."""
    node = job_survey_node(result)
    have = load(project)
    if node is None or name not in have:
        return None
    lane = have[name]
    sv = dict(lane.get("gpu_survey") or {})
    jobs = [j for j in sv.get("jobs") or [] if j.get("host") != node["host"]] + [node]
    sv["jobs"] = sorted(jobs, key=lambda j: -float(j.get("time") or 0))[:SURVEY_JOBS_KEPT]
    return survey_summary(save(project, dict(lane, gpu_survey=sv), scope=lane.get("scope", "user")))


def short_gpu_name(name: str) -> str:
    """"NVIDIA RTX 4500 Ada Generation" -> "RTX 4500 Ada", "NVIDIA GeForce RTX 2080 Ti" -> "RTX 2080 Ti"."""
    n = re.sub(r"^nvidia[\s_]*", "", str(name or "").strip(), flags=re.I)     # (LSF: NVIDIARTX4500AdaGeneration)
    n = re.sub(r"^GeForce\s*", "", n)
    return re.sub(r"\s*Generation$", "", n) or "GPU"


def node_label(gpus: list[dict]) -> str:
    """"4x RTX A5000 24 GB" ("+" between the models of a mixed node; a model the scheduler did not name: "4 GPUs")."""
    from collections import Counter
    if not gpus:
        return "no GPU"
    c = Counter((short_gpu_name(g["name"]) if g.get("name") else "",
                 round(g["memory_gb"]) if g.get("memory_gb") else None) for g in gpus)
    parts = []
    for (nm, mem), k in sorted(c.items(), key=lambda x: (-x[1], x[0][0])):
        head = f"{k}x {nm}" if nm else f"{k} GPU{'s' if k > 1 else ''}"
        parts.append(head + (f" {mem} GB" if mem else ""))
    return " + ".join(parts)


_DOWN = re.compile(r"down|drain|unavail|unreach|closed_adm|offline|fail", re.I)


def survey_summary(lane: dict) -> dict:
    """A lane's GPU survey for the pages: the scheduler's nodes, a Test job's nvidia-smi over it for its node (more
    GPUs than the scheduler counts - LSF's that read 0 - or their names and memory; never fewer: Slurm's cgroups show a
    job only its own), groups of alike nodes [{label, nodes, hosts, n_gpus, down}], max_per_node (None: no GPU known),
    when, error, text ("4x RTX A5000 24 GB (2), ...")."""
    sv = lane.get("gpu_survey") or {}
    sch, jobs = sv.get("scheduler") or {}, sv.get("jobs") or []
    nodes = {n["host"]: dict(n, source="scheduler", listed=True) for n in sch.get("nodes") or []}
    by_short = {h.split(".")[0]: h for h in nodes}
    for j in sorted(jobs, key=lambda j: float(j.get("time") or 0)):
        h = by_short.get(j["host"], j["host"])
        jg = [dict(g) for g in j.get("gpus") or []]
        n = nodes.get(h)
        if n is None:
            nodes[h] = dict(host=h, state="", gpus=jg, source="job", checked=j.get("time"))
            continue
        k = max(len(jg), len(n.get("gpus") or []))
        fill = (jg or n.get("gpus") or [{}])[0]
        n.update(gpus=jg + [dict(fill) for _ in range(k - len(jg))], source="job", checked=j.get("time"))
    counted = any(n.get("gpus") for n in sch.get("nodes") or [])     # (LSF at one site: no node with a GPU)
    groups, per = {}, []
    for n in nodes.values():
        lab = node_label(n.get("gpus") or [])
        if not n.get("gpus") and not counted and n.get("source") == "scheduler":
            lab = "GPUs not reported"                      # unknown, not none: a Test job's nvidia-smi tells
        g = groups.setdefault(lab, dict(label=lab, nodes=0, hosts=[], n_gpus=len(n.get("gpus") or []), down=0))
        g["nodes"] += 1
        g["hosts"].append(n["host"])
        down = bool(_DOWN.search(str(n.get("state") or "")))
        g["down"] += down
        mem = [float(x["memory_gb"]) for x in n.get("gpus") or [] if x.get("memory_gb")]
        per.append(dict(host=n["host"], label=lab, n_gpus=len(n.get("gpus") or []), memory_gb=max(mem) if mem else None,
                        state=str(n.get("state") or ""), down=down, listed=bool(n.get("listed"))))   # (listed: the
                                                                     # scheduler's name; Slurm's --exclude takes only these)
    gl = sorted(groups.values(), key=lambda g: (g["n_gpus"] == 0, -g["n_gpus"], -g["nodes"], g["label"]))
    order = {g["label"]: i for i, g in enumerate(gl)}       # (the job form's node picker: by kind of node, then name)
    per.sort(key=lambda n: (order[n["label"]], n["host"]))
    counts = [len(n.get("gpus") or []) for n in nodes.values()]
    t = max([float(sch.get("time") or 0)] + [float(j.get("time") or 0) for j in jobs])
    return dict(surveyed=bool(sch or jobs), time=t or None, scheduler_time=sch.get("time"), error=sch.get("error") or "",
                groups=gl, nodes=len(nodes), max_per_node=max(counts) if counts and max(counts) > 0 else None,
                gpu_nodes=sum(1 for c in counts if c > 0), job_hosts=[j["host"] for j in jobs], node_list=per,
                text=", ".join(f"{g['label']} ({g['nodes']})" for g in gl if g["n_gpus"]))


def now() -> float:
    return time.time()


# ------------------------------------------------------------------------------------------------------ CLI
def cli(argv) -> int:
    """celeris lanes [PROJECT]                         the compute lanes there (and which wait for approval)
    celeris lanes approve PROJECT [--lane NAME] [--yes]  approve the commands the project's project.json gives its lanes"""
    import argparse
    import sys
    if argv and argv[0] == "approve":
        ap = argparse.ArgumentParser(prog="celeris lanes approve", description="approve the commands a project's "
                                     "project.json gives its cluster lanes (they run under your account)")
        ap.add_argument("project", help="the project folder")
        ap.add_argument("--lane", default=None, help="only this lane")
        ap.add_argument("--yes", action="store_true", help="without asking (after reading them)")
        a = ap.parse_args(argv[1:])
        root = _cli_root(a.project)
        todo = [ln for ln in load(root).values() if ln.get("approval") and (a.lane is None or ln["name"] == a.lane)]
        if not todo:
            print("nothing to approve" + (f" for {a.lane!r}" if a.lane else "") + f" in {root}")
            return 0
        for ln in todo:
            print(f"cluster lane {ln['name']!r} of {root} (project.json) runs these commands under your account:")
            for k, v in ln["approval"]["commands"].items():
                print(f"  {k}:")
                for line in str(v).splitlines() or [""]:
                    print(f"    {line}")
        if not a.yes:
            if not sys.stdin.isatty():
                print("not approved: read them, then run this again with --yes (or answer on a terminal)")
                return 2
            if input("Approve these commands? [y/N] ").strip().lower() not in ("y", "yes"):
                print("not approved")
                return 1
        prj = _cli_project(root)
        for ln in todo:
            approve(prj, ln["name"], ln["approval"]["fingerprint"])
            print(f"approved: {ln['name']}")
        return 0
    ap = argparse.ArgumentParser(prog="celeris lanes", description="the compute lanes of a project (lanes.py)")
    ap.add_argument("project", nargs="?", default=None, help="the project folder (none: your own lanes only)")
    a = ap.parse_args(argv)
    root = _cli_root(a.project) if a.project else None
    ls = load(root)
    if not ls:
        print("no cluster lanes: jobs run on this machine")
    for ln in ls.values():
        state = "  NEEDS APPROVAL: celeris lanes approve " + _shell_word(root) + " --lane " + _shell_word(ln["name"]) \
            if ln.get("approval") else ""
        print(f"{ln['name']}  ({ln['kind']}, {'this project' if ln['scope'] == 'project' else 'all my projects'})"
              f"{'  queue ' + ln['queue'] if ln.get('queue') else ''}{state}")
    return 0


def _cli_root(path: str) -> str:
    root = os.path.abspath(path)
    if not os.path.isfile(os.path.join(root, "project.db")) and not os.path.isfile(os.path.join(root, "project.json")):
        raise SystemExit(f"{root}: not a Celeris project folder")
    return root


def _cli_project(root: str):
    """The project for the audit line (a folder without a catalog: the path alone)."""
    if not os.path.isfile(os.path.join(root, "project.db")):
        return root
    try:
        from .project import Project
        return Project(root)
    except Exception:                                   # noqa: BLE001 - approved all the same, without the audit line
        return root
