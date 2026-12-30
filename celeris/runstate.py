# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Evidence that a job marked running still runs, for a run this machine cannot look at (another host), and the hand-over
of a final status that its own process could not write.

On this machine a running row is judged by its process (Project.is_running: pid, its start time). A row whose run_host
is another machine (a script, the API inline or an MCP server on a cluster node without a cluster lane) and a row
copied into another catalog (an agent's sandbox copy of a project) have no process here, and were counted as running
for ever: they never left the job list's running state, the reaper never failed them, and they blocked the dashboard's
automatic update ("N jobs running ...").

The heartbeat. Every logged run (project.run_log) writes jNNN_run.beat.json in its job folder at its start, every BEAT_S
while it runs (one daemon thread per process for all its runs) and once at its end with `ended`: {pid, host, run_started
(the row's, which identifies the run: a process may run the same job again), root (the project's folder as that process
sees it), job, started, beat, code (the checkout it imported Celeris from), batch (the batch system, job id and job name:
LSB_JOBID, SLURM_JOB_ID, PBS_JOBID, JOB_ID, with the array element, user and cluster), ended}. A file of another pid, host or run_started is another run's and says
nothing about this one.

remote_state(project, job) of a running row of another host, not on a cluster lane (cluster.poll follows those), is one of
- "copied": the run's heartbeat names another project's catalog and has stayed unchanged for COPY_FROZEN_S on this
  machine's clock since it was first seen (a copy's heartbeat is frozen; a run that writes this folder, seen through
  another mount, is not a copy);
- "ended": the heartbeat says the run ended, or (no heartbeat of this run: code before it) the run log's start line of
  this pid and host, not older than the row's run_started, is followed by its end line - END_GRACE_S after this machine
  first saw the end (its own clock: the node's may be minutes off), as the process may still write its own status;
- "alive": the heartbeat is younger than BEAT_STALE_S (its time, clamped to now, or the file's mtime) and its value has
  changed within BEAT_STALE_S on this machine's clock, or one of the job process's own files (run / process log,
  progress, summary, live maps, the job folder's subfolders - not job.json or the dashboard's caches) was written
  within BEAT_STALE_S; without a heartbeat of this run, anything short of the ended / lost evidence;
- "stale": the heartbeat is older than that and the run has not ended: still running for every guard (resume, rerun,
  rename, delete, followers), shown on its page as "no heartbeat since ..." and not holding the automatic update
  (holds_update). A suspended batch job (LSF bstop / SSUSP, Slurm suspend), a stopped process or a paused node look
  like this;
- "lost": stale, and the batch system the heartbeat names reports an explicit end of exactly that job (batch_lookup;
  asked on a background thread at most every BATCH_CACHE_S - anything short of an end says nothing); or, the batch
  system not listing it as alive, SILENT_S without a heartbeat and without the job process's own files written (no
  heartbeat at all: the run also started that long ago).
Project.is_running is False only for ended, copied and lost rows, which the reaper (Project.reap_stale) fails with the
reason - unless the run handed its status over (take_over writes that).

The hand-over. A job's own process whose final status (finished / failed / cancelled) is refused by the catalog
(catalogdb.CatalogRefused: another machine's dashboard serves a catalog on a network file system, the catalog is being
repaired ...) writes it to jNNN_run.status.json in its job folder (hand_over) and goes on as if it had been written; the
process that next reaps the project with write access (the serving dashboard) claims the file (a rename: written once)
and writes the status while the row is still running, once the run is over (take_over; summary key `handed_over`). A
failed status never replaces a finished one of the same run (as the queue writes failed only over a row still
running). A claim's name carries its claimer's pid and process start, so a claim left by a process that ended is
taken again even when a later process has its pid. A file that cannot be claimed (a job folder of another user, a file
held open) leaves the row running; after TAKE_STUCK_S the job's summary (`handover_stuck`) and the page say why."""
from __future__ import annotations

import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
from . import pathmap

BEAT_S = 60.0                # the heartbeat is written this often
BEAT_STALE_S = 1800.0        # ... and a run whose heartbeat (and own files) are older than this is stale
COPY_FROZEN_S = 300.0        # a heartbeat naming another catalog: a copy once it has not been written for this long
SILENT_S = 24 * 3600.0       # lost: this long without a heartbeat and without the job process's own files written
END_GRACE_S = 120.0          # a run that ended: its process may still write its own status this long (this clock)
SKEW_S = 300.0               # clocks of a login node, cluster nodes and a file server were seen ~2 min apart
RUN_SAME_S = 0.001           # one run_started as read back (SQLite's JSON functions may change a float's last digit,
#                              ~1e-7 s): a run of the same process started a second later is another run
BATCH_CACHE_S = 300.0        # the batch system is asked about one job at most this often
BATCH_TIMEOUT_S = 15.0
FINAL = ("finished", "failed", "cancelled")
BATCH_ENV = (("LSB_JOBID", "lsf", "LSB_JOBNAME"), ("SLURM_JOB_ID", "slurm", "SLURM_JOB_NAME"),
             ("PBS_JOBID", "pbs", "PBS_JOBNAME"), ("JOB_ID", "sge", "JOB_NAME"))
TAIL_BYTES = 256 * 1024      # the run log's end read for its last start / end lines

_STARTED = re.compile(r"^(\S+ \S+) started(?::.*)? \(pid (\d+) on (\S+)\)\s*$")
_ENDED = re.compile(r"^\S+ \S+ (finished in [\d.]+ s|FAILED after [\d.]+ s: .*)$")
# 'Celeris 0.9.0, commit 5fe4f42 (main), /path/celeris, Python 3.12.3, torch 2.9.0+cu128' (project.version_line); the
# path may hold commas: everything between the version / commit and the last ", Python"
_VERSION = re.compile(r"^\S+ \S+ Celeris [^,]*, (?:commit \S+ \([^)]*\), )?(/.*), Python [^,\s]+(?:, torch \S+)?\s*$")


def beat_path(job) -> str:
    return os.path.join(job.path, job.prefix + "run.beat.json")


def handover_path(job) -> str:
    return os.path.join(job.path, job.prefix + "run.status.json")


def _write_json(path: str, d: dict):
    tmp = f"{path}.tmp{os.getpid()}_{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(d, f, default=str)
    pathmap.replace(tmp, path)


def _read_json(path: str) -> dict | None:
    try:
        with open(path, encoding="utf-8") as f:
            d = json.load(f)
        return d if isinstance(d, dict) else None
    except (OSError, ValueError):
        return None


def batch_job() -> dict | None:
    """This process's batch-system job ({system, id, name, index - its array element -, user, cluster}), None outside
    one."""
    import getpass
    for k, system, name in BATCH_ENV:
        v = os.environ.get(k)
        if v:
            try:
                user = getpass.getuser()
            except Exception:             # noqa: BLE001 - no user name: the end state then counts without it
                user = None
            index = os.environ.get({"lsf": "LSB_JOBINDEX", "slurm": "SLURM_ARRAY_TASK_ID", "pbs": "PBS_ARRAY_INDEX",
                                    "sge": "SGE_TASK_ID"}[system])
            cluster = os.environ.get("SLURM_CLUSTER_NAME") if system == "slurm" else \
                _cluster_here("lsf") if system == "lsf" else None
            return dict(system=system, id=v, name=os.environ.get(name) or None, user=user,
                        index=None if index in (None, "", "0", "undefined") else index, cluster=cluster)
    return None


_batch_mine: list = []       # [pid, this process's batch_job()], once per process


def _my_batch() -> dict | None:
    if not _batch_mine or _batch_mine[0] != os.getpid():
        _batch_mine[:] = [os.getpid(), batch_job()]
    return _batch_mine[1]


def _num(v) -> float | None:
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def _this_run(rec: dict | None, job) -> bool:
    """rec (a heartbeat or a hand-over) was written by this row's run: same pid, host and run_started (RUN_SAME_S: the
    same stored value, its float as SQLite's JSON functions may write it back; a record without run_started - written
    before it was kept - started no earlier than SKEW_S before the row's run)."""
    p = job.params or {}
    if not rec or str(rec.get("pid")) != str(p.get("run_pid")) or rec.get("host") != p.get("run_host"):
        return False
    rs, m = _num(p.get("run_started")), _num(rec.get("run_started"))
    if rs is None:
        return m is None
    if m is None:                      # (written by a job object without it, or before it was kept)
        st = _num(rec.get("started")) or _num(rec.get("written"))
        return st is None or st >= rs - SKEW_S
    return abs(m - rs) <= RUN_SAME_S


# ------------------------------------------------------------------------------------------------ the heartbeat
_lock = threading.Lock()
_beats: dict = {}            # beat file -> [record, count of runs of this process writing it]
_thread: list = [None]
_wake = threading.Event()
_complained: list = [False]


def _code_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _beat_once():
    with _lock:
        paths = list(_beats)
    now = time.time()
    for p in paths:
        with _lock:               # (written under the lock: a run that ended meanwhile keeps its `ended` record)
            v = _beats.get(p)
            if v is None:
                continue
            try:
                _write_json(p, dict(v[0], beat=now))
            except OSError:       # (a folder moved or a full disk: the beat goes stale, which is the truth)
                pass


def _beat_loop():
    while True:
        _wake.wait(BEAT_S)
        _wake.clear()
        try:
            _beat_once()
        except Exception as e:    # noqa: BLE001 - the thread never ends while runs need it (said once)
            if not _complained[0]:
                _complained[0] = True
                print(f"[runstate] heartbeat not written: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


def beat_start(jobs):
    """Heartbeats for these jobs of this process (run_log's start)."""
    now = time.time()
    batch = _my_batch()                # (outside the lock: lsid may take seconds)
    done = []
    try:
        for j in jobs:
            p = beat_path(j)
            with _lock:
                if p in _beats:
                    _beats[p][1] += 1
                    done.append(j)
                    continue
                rec = dict(pid=os.getpid(), host=socket.gethostname(), run_started=(j.params or {}).get("run_started"),
                           root=os.path.realpath(j.root), job=j.id, started=now, code=_code_root(), batch=batch)
                _beats[p] = [rec, 1]
                done.append(j)
            try:
                _write_json(p, dict(rec, beat=now))
            except OSError:
                pass
        with _lock:
            if _thread[0] is None or not _thread[0].is_alive():
                t = threading.Thread(target=_beat_loop, name="run-beat", daemon=True)
                t.start()
                _thread[0] = t
    except BaseException:              # (no thread to be had: the records taken here are given back - the caller's
        beat_end(done)                 # undo runs only for a start that returned)
        raise


def beat_end(jobs):
    """The runs' end (run_log's end): the last heartbeat says so."""
    now = time.time()
    for j in jobs:
        p = beat_path(j)
        with _lock:
            v = _beats.get(p)
            if v is None:
                continue
            v[1] -= 1
            if v[1] > 0:
                continue
            rec = _beats.pop(p)[0]
            try:                  # (under the lock: the heartbeat thread cannot write over it afterwards)
                _write_json(p, dict(rec, beat=now, ended=now))
            except OSError:
                pass


# ------------------------------------------------------------------------------------------------ the batch system
# What a batch system says of the heartbeat's job. "gone" only on an explicit end state (LSF DONE / EXIT, Slurm
# COMPLETED / FAILED / CANCELLED / TIMEOUT ..., PBS F with an exit status, SGE an accounting record) of exactly the
# recorded job: the same id and array element (a Slurm array task by its own id, squeue %A / sacct JobIDRaw; an LSF
# element and a PBS subjob as id[index]), user and cluster, and its name when both are known. Listed in any other
# state: "alive". Anything else - an empty listing (a user who may not see the job: Slurm PrivateData, SGE's own jobs),
# "not found", another user, another cluster, a name that differs (the id used again), a missing command, an error, a
# time-out, a line it cannot read - is "unknown", and then only the day's silence fails a stale run. The commands run
# on a background thread (batch_state never waits for one), each job at most every BATCH_CACHE_S.
_batch_cache: dict = {}      # key -> (monotonic time of the answer, (state, words))
_batch_want: dict = {}       # key -> batch record, to be asked
_batch_cv = threading.Condition()
_batch_thread: list = [None]
_batch_busy = [0]
_local_cluster: dict = {}
_LSF_END = ("DONE", "EXIT")
_SLURM_END = ("COMPLETED", "CANCELLED", "FAILED", "TIMEOUT", "NODE_FAIL", "OUT_OF_MEMORY", "BOOT_FAIL", "DEADLINE",
              "PREEMPTED", "REVOKED", "SPECIAL_EXIT")
_SLURM_ACTIVE = ("PENDING", "RUNNING", "SUSPENDED", "COMPLETING", "CONFIGURING", "REQUEUED", "REQUEUE_HOLD",
                 "REQUEUE_FED", "RESIZING", "SIGNALING", "STAGE_OUT", "STOPPED")


def _run(cmd: list) -> subprocess.CompletedProcess | None:
    """The command run (its exit code, output and errors), None when it is not here or times out."""
    if shutil.which(cmd[0]) is None:
        return None
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=BATCH_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError):
        return None


def _ask(cmd: list) -> str | None:
    """The command's output, None when it is not here, fails or times out."""
    r = _run(cmd)
    return r.stdout if r is not None and r.returncode == 0 else None


def _cluster_here(system: str) -> str | None:
    if system not in _local_cluster:
        name = None
        if system == "lsf":
            out = _ask(["lsid"]) or ""
            m = re.search(r"My cluster name is (\S+)", out)
            name = m.group(1) if m else None
        elif system == "slurm":
            out = _ask(["scontrol", "show", "config"]) or ""
            m = re.search(r"^ClusterName\s*=\s*(\S+)", out, re.M)
            name = m.group(1) if m else None
        _local_cluster[system] = name
    return _local_cluster[system]


def _same_name(listed: str, name: str | None) -> bool:
    """The listed name is the recorded one (LSF may cut a long name and mark the cut with '*': at its end, or at its
    start when it keeps the end); either unknown: True."""
    listed = (listed or "").strip()
    if not name or not listed or listed == "-":
        return True
    if listed.endswith("*"):
        return name.startswith(listed[:-1])
    if listed.startswith("*"):
        return name.endswith(listed[1:])
    return listed == name


def _ended(st: str, words: str, user: str, b: dict) -> tuple[str, str]:
    if b.get("user") and user.strip() and user.strip() != b["user"]:
        return "unknown", ""
    return "gone", words or st


def batch_lookup(b: dict) -> tuple[str, str]:
    """Ask this machine's batch system about the heartbeat's job now (the refresher's work): ("alive" | "gone" |
    "unknown", its words)."""
    system, jid = str(b.get("system")), str(b.get("id") or "").split("[")[0]
    if not jid:
        return "unknown", ""
    if b.get("cluster") and system in ("lsf", "slurm") and _cluster_here(system) != b["cluster"]:
        return "unknown", ""                               # (another cluster's scheduler: its ids mean other jobs)
    name, index = b.get("name"), b.get("index")
    if system == "lsf":
        q = f"{jid}[{index}]" if index not in (None, "", "0", 0) else jid
        out = _ask(["bjobs", "-noheader", "-o", "jobid stat user job_name delimiter='|'", q])
        for line in (out or "").splitlines():
            f = line.strip().split("|", 3)
            if len(f) < 4 or f[0].strip() != jid:
                continue
            st, user, nm = f[1].strip().upper(), f[2], f[3]
            if not _same_name(nm, name):
                continue                   # (another job under this id now, or another element)
            if st in _LSF_END:
                return _ended(st, st, user, b)
            return "alive", st
        return "unknown", ""
    if system == "slurm":             # (%A / JobIDRaw: an array task's own id, its SLURM_JOB_ID - %i / JobID print
        r = _run(["squeue", "-h", "-j", jid, "-o", "%A|%T|%u|%j"])              # it as <array id>_<task>)
        if r is None or (r.returncode != 0 and "invalid job id" not in (r.stderr or "").lower()):
            return "unknown", ""       # (no answer - slurmctld busy, a time-out: nothing is known; "Invalid job id
        for line in (r.stdout if r.returncode == 0 else "").splitlines():        # specified" is an answer: not held)
            f = line.strip().split("|", 3)
            if len(f) == 4 and f[0].strip() == jid and _same_name(f[3], name):
                return "alive", f[1].strip().upper()
        rs = _num(b.get("run_started"))
        if rs is None:                 # (sacct -j without -S lists every job ever given this id: an id used again
            return "unknown", ""       # after MaxJobId or a rebuilt cluster would read as this run's end)
        since = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(rs - SKEW_S))
        out = _ask(["sacct", "-n", "-X", "-P", "-j", jid, "-S", since, "-o", "JobIDRaw,State,User,JobName"]
                   + (["-M", b["cluster"]] if b.get("cluster") else []))
        for line in (out or "").splitlines():
            f = line.strip().split("|", 3)
            if len(f) < 4 or f[0].strip() != jid or not _same_name(f[3], name):
                continue
            st = (f[1].split() or [""])[0].upper().rstrip("+")
            if st in _SLURM_END:
                return _ended(st, st, f[2], b)
            if st in _SLURM_ACTIVE:
                return "alive", st
        return "unknown", ""
    if system == "pbs":
        q = f"{jid}[{index}]" if index not in (None, "", "0", 0) else jid      # (a subjob: its own record)
        out = _ask(["qstat", "-f", "-x", q]) or ""
        st = re.search(r"^\s*job_state = (\w)", out, re.M)
        if st is None:
            return "unknown", ""
        nm = re.search(r"^\s*Job_Name = (.+)$", out, re.M)
        if not _same_name(nm.group(1) if nm else "", name):
            return "unknown", ""
        if st.group(1) in ("F", "X") and re.search(r"^\s*Exit_status = ", out, re.M | re.I):
            owner = re.search(r"^\s*Job_Owner = ([^@\s]+)", out, re.M)
            return _ended(st.group(1), f"state {st.group(1)}", owner.group(1) if owner else "", b)
        return "alive", st.group(1)
    if system == "sge":
        out = _ask(["qstat", "-u", "*"])
        if out is None:                    # (no answer - a busy qmaster, a time-out: nothing is known)
            return "unknown", ""
        if any(x.split()[:1] == [jid] for x in out.splitlines()):
            return "alive", "listed"
        for rec in _qacct_records(_ask(["qacct", "-j", jid]) or ""):
            if rec.get("jobnumber") != jid or "exit_status" not in rec or not _same_name(rec.get("jobname", ""), name):
                continue
            task = rec.get("taskid", "undefined")
            if index not in (None, "", "0", 0):
                if task != str(index):
                    continue                   # (another task of the array)
            elif task not in ("undefined", ""):
                continue
            else:                              # (no array: the record of a run started no earlier than this one -
                st = _sge_time(rec.get("start_time", ""))        # a wrapped id names an older job)
                rs = _num(b.get("run_started"))
                if st is None or rs is None or st < rs - SKEW_S:
                    continue
            return _ended("ended", "ended (qacct)", rec.get("owner", ""), b)
        return "unknown", ""
    return "unknown", ""


def _qacct_records(out: str) -> list[dict]:
    """qacct -j: one record per job / task, blocks between '=====' lines of 'key value' rows."""
    recs = []
    for blk in re.split(r"^=+\s*$", out, flags=re.M):
        d = {}
        for line in blk.splitlines():
            k, _, v = line.strip().partition(" ")
            if k:
                d.setdefault(k, v.strip())
        if d:
            recs.append(d)
    return recs


def _sge_time(s: str) -> float | None:
    try:
        return time.mktime(time.strptime(s.strip(), "%a %b %d %H:%M:%S %Y"))
    except (ValueError, OverflowError):
        return None


def _key_of(b: dict) -> tuple:
    return tuple(str(b.get(k)) for k in ("system", "id", "index", "name", "user", "cluster", "run_started"))


def _batch_loop():
    while True:
        with _batch_cv:
            while not _batch_want:
                _batch_cv.wait()
            key, b = _batch_want.popitem()
            _batch_busy[0] += 1
        try:
            out = batch_lookup(b)
        except Exception:                 # noqa: BLE001 - a surprise says nothing
            out = ("unknown", "")
        with _batch_cv:
            _batch_cache[key] = (time.monotonic(), out)
            _batch_busy[0] -= 1
            _batch_cv.notify_all()


def batch_state(batch: dict | None) -> tuple[str, str]:
    """The last answer of the batch system about the heartbeat's job ("alive" | "gone" | "unknown", its words), asked
    again on the refresher thread when older than BATCH_CACHE_S; "unknown" until it has answered. Never waits."""
    if not batch or not batch.get("id"):
        return "unknown", ""
    key = _key_of(batch)
    with _batch_cv:
        hit = _batch_cache.get(key)
        if hit is None or time.monotonic() - hit[0] >= BATCH_CACHE_S:
            _batch_want[key] = dict(batch)
            if _batch_thread[0] is None or not _batch_thread[0].is_alive():
                _batch_thread[0] = threading.Thread(target=_batch_loop, name="run-batch", daemon=True)
                _batch_thread[0].start()
            _batch_cv.notify_all()
    return hit[1] if hit is not None else ("unknown", "")


def batch_wait(timeout: float = 30.0) -> bool:
    """Wait until the refresher has asked everything it was asked to (tests, scripts): True when it has."""
    end = time.monotonic() + timeout
    with _batch_cv:
        while _batch_want or _batch_busy[0]:
            left = end - time.monotonic()
            if left <= 0:
                return False
            _batch_cv.wait(left)
    return True


# ------------------------------------------------------------------------------------------------ the evidence
def _other_project(rec: dict, project) -> str | None:
    """The project folder the heartbeat names when it is another project's catalog (a copied row), else None. A folder
    this machine does not see (another machine's mount) proves nothing."""
    root = rec.get("root")
    if not root:
        return None
    if os.path.realpath(root) == os.path.realpath(project.root):
        return None
    a, b = os.path.join(root, "project.db"), os.path.join(project.root, "project.db")
    try:
        return None if os.path.samefile(a, b) else root
    except OSError:
        return None


def _tail(path: str) -> list[str]:
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            n = f.tell()
            f.seek(max(0, n - TAIL_BYTES))
            return f.read().decode("utf-8", "replace").splitlines()
    except OSError:
        return []


def _stamp(s: str) -> float | None:
    try:
        return time.mktime(time.strptime(s, "%Y-%m-%d %H:%M:%S"))
    except (ValueError, OverflowError):
        return None


def _log_run(job) -> dict:
    """The run log's account of this row's run: {started: bool, ended: the end line or "", code: its checkout}. Its
    last start line counts only when it is this pid's and host's and not older than the row's run_started (a run of the
    same job before, by the same process: an MCP server, a kernel)."""
    p = job.params or {}
    lines = _tail(job.log_path)
    out = dict(started=False, ended="", code=None)
    rs = _num(p.get("run_started"))
    for i in range(len(lines) - 1, -1, -1):
        m = _STARTED.match(lines[i])
        if m is None:
            continue
        t = _stamp(m.group(1))
        if m.group(2) != str(p.get("run_pid")) or m.group(3) != p.get("run_host") or (
                rs is not None and t is not None and t < rs - SKEW_S):
            return out                 # (the last run in the log is another one)
        out["started"] = True
        for ln in lines[i + 1:]:
            v = _VERSION.match(ln)
            if v is not None and out["code"] is None:
                out["code"] = os.path.dirname(v.group(1).strip())
            e = _ENDED.match(ln)
            if e is not None:
                out["ended"] = e.group(1)[:300]
        return out
    return out


def _mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


def last_own_write(job) -> float:
    """When the job's process last wrote one of its own files (run / process log, progress, summary, live maps, the
    beat, the job folder's subfolders): a few stats, no walk. Not job.json, the job folder itself or data/NNN, which
    the dashboard writes too (parameters, previews, caches)."""
    paths = [job.log_path, os.path.join(job.path, job.prefix + "process.log"), os.path.join(job.path, "progress.json"),
             os.path.join(job.path, "summary.json"), os.path.join(job.path, "live", "live3d.json"),
             os.path.join(job.path, "live.json"), beat_path(job)]
    try:
        paths += [e.path for e in os.scandir(job.path) if e.is_dir(follow_symlinks=False)]
    except OSError:
        pass
    return max(_mtime(p) for p in paths)


CACHE_S = 20.0               # a row's state is looked at again after this long (is_running is asked on polls)
_cache: dict = {}
_end_seen: dict = {}         # run -> when this machine first saw it ended (its clock)
_beat_seen: dict = {}        # run -> (heartbeat value, when this machine first saw it, whether it changed under our eyes)


def forget():
    for d in (_cache, _end_seen, _beat_seen, _take_failed):
        d.clear()
    with _batch_cv:
        _batch_cache.clear()
        _batch_want.clear()
    _local_cluster.clear()


def _key(job) -> tuple:
    p = job.params or {}
    return beat_path(job), str(p.get("run_pid")), p.get("run_host"), p.get("run_started")


def remote_state(project, job, now: float | None = None) -> tuple[str, str]:
    """(state, why) of a running row whose run_host is another machine and that is not on a cluster lane: "alive",
    "stale", "ended", "copied" or "lost" (module docstring). Kept CACHE_S per run (a few stats and a log tail)."""
    key = _key(job)
    hit = _cache.get(key)
    if now is None and hit is not None and time.monotonic() - hit[0] < CACHE_S:
        return hit[1]
    out = _remote_state(project, job, time.time() if now is None else now)
    for d in (_cache, _end_seen, _beat_seen):
        if len(d) > 4000:
            d.clear()
    if now is None:                    # (a look at another time - tests - is not this one's answer)
        _cache[key] = (time.monotonic(), out)
    return out


def _when(t: float) -> str:
    return time.strftime("%Y-%m-%d %H:%M", time.localtime(t)) if t else "its start"


def _over(key, now: float, state: str, why: str) -> tuple[str, str]:
    """An end seen: over only END_GRACE_S after this machine first saw it."""
    first = _end_seen.setdefault(key, now)
    return ("alive", "") if now - first < END_GRACE_S else (state, why)


def _remote_state(project, job, now: float) -> tuple[str, str]:
    p = job.params or {}
    host, pid = p.get("run_host"), p.get("run_pid")
    key = _key(job)
    rec = _read_json(beat_path(job))
    if rec is not None and _this_run(rec, job):
        bt = max(min(_num(rec.get("beat")) or 0.0, now), min(_mtime(beat_path(job)), now))
        seen = _beat_seen.get(key)         # (the value, when this machine first saw it, whether it saw it change)
        if seen is None:
            seen = (rec.get("beat"), now, False)
        elif seen[0] != rec.get("beat"):   # (moved on: a heartbeat only goes forward - one rewritten older is no beat)
            seen = (rec.get("beat"), now, (_num(rec.get("beat")) or 0.0) > (_num(seen[0]) or 0.0))
        _beat_seen[key] = seen
        # its age on this machine's clock: since it last changed under our eyes, else by its time (a time in the future,
        # a node's clock ahead, counts from when this machine first saw it)
        age = now - seen[1] if seen[2] else max(now - bt, now - seen[1])
        other = _other_project(rec, project)
        if other and now - seen[1] >= COPY_FROZEN_S:     # (unchanged that long on this clock: final, it may wait)
            return "copied", (f"its run (pid {pid} on {host}) belongs to the project {other}: this row was copied from "
                              f"that project's catalog while it ran there")
        b = rec.get("batch") or {}
        on = f"pid {pid} on {host}" + (f", {b.get('system')} job {b.get('id')}" if b.get("id") else "")
        if rec.get("ended"):
            return _over(key, now, "ended", f"its run ({on}) ended at {_when(_num(rec['ended']) or 0)} (its clock) "
                                            "without its status reaching this catalog")
        own = now - min(last_own_write(job), now)
        if age < BEAT_STALE_S or own < BEAT_STALE_S:
            return "alive", ""
        since = f"no heartbeat since {_when(now - age)} on {host}"
        st, said = batch_state(dict(b, run_started=rec.get("run_started")) if b else b)
        if st == "gone":
            return "lost", f"its process ({on}) stopped writing its heartbeat at {_when(now - age)}, and its batch job is gone ({said})"
        if st == "alive":
            return "stale", f"{since}; its {b.get('system')} job {b.get('id')} is listed ({said}): suspended or quiet"
        if age >= SILENT_S and own >= SILENT_S:
            return "lost", (f"its process ({on}) stopped writing its heartbeat at {_when(now - age)} and nothing of it has "
                            "been written since (killed, out of memory, out of time or the node restarted)")
        return "stale", since
    log = _log_run(job)
    if log["ended"]:
        return _over(key, now, "ended", f"its run (pid {pid} on {host}) ended (run log: {log['ended']}) without its "
                                        "status reaching this catalog")
    last = last_own_write(job)
    # since its start, or its claim (scheduler._claim_token: a job run again keeps its last run's run_started until the
    # new process writes its own - a run days ago read as a day's silence at once); never started: since its folder was
    # made (a row its maker is still working on)
    started = max(_num(p.get("run_started")) or 0.0, _num(p.get("run_claimed")) or 0.0) or _mtime(job.path)
    if now - last >= SILENT_S and now - started >= SILENT_S:
        return "lost", (f"nothing of it has been written since {_when(last)} and its process (pid {pid} on {host}, "
                        "another machine) left no heartbeat" + ("" if log["started"] else " and no start in its run log"))
    return "alive", ""


def is_remote(job) -> bool:
    """A running row this module judges: a process on another host, not on a cluster lane."""
    p = job.params or {}
    return (p.get("run_pid") is not None and p.get("run_host") != socket.gethostname()
            and p.get("run_device") != "cluster")


def note(project, job) -> str:
    """The job page's word on a running row of another host with no recent heartbeat, or on a run whose handed-over
    status cannot be claimed (_stuck_note); "" otherwise."""
    if job.status != "running":
        return ""
    stuck = _stuck_note(project, job)
    if stuck or not is_remote(job):
        return stuck
    st, why = remote_state(project, job)
    return why if st == "stale" else ""


def code_root(job) -> str | None:
    """The checkout the run of this row imported Celeris from (its heartbeat, else its run log's version line), None
    when not known."""
    rec = _read_json(beat_path(job))
    if rec is not None and _this_run(rec, job) and rec.get("code"):
        return rec["code"]
    return _log_run(job)["code"]


def same_checkout(code: str | None) -> bool:
    """Whether a run's checkout (as its machine saw it) may be this process's: False only when it exists here and is
    another checkout (samefile of celeris/__init__.py); a path this machine does not see counts as this checkout."""
    if not code:
        return True
    there, here = os.path.join(code, "celeris", "__init__.py"), os.path.join(_code_root(), "celeris", "__init__.py")
    try:
        return os.path.samefile(there, here)
    except OSError:
        return True


def holds_update(project, job) -> bool:
    """The weaker question the automatic update and its dialog ask (only they): may this running row's process read
    this checkout's new files? A row of this host: Project.is_running. Of another host: alive (a stale heartbeat does
    not hold it) and its checkout not known to be another one (same_checkout)."""
    if not is_remote(job):
        return project.is_running(job)
    if remote_state(project, job)[0] != "alive":
        return False
    return same_checkout(code_root(job))


# ------------------------------------------------------------------------------------------------ the hand-over
def hand_over(job, status: str, summary: dict | None, reason: str) -> bool:
    """This process's run of job could not write its final status: written to the job folder for the process serving
    the catalog (take_over). False when it is not this process's run or the file cannot be written."""
    p = job.params or {}
    if status not in FINAL or str(p.get("run_pid")) != str(os.getpid()) or p.get("run_host") != socket.gethostname():
        return False
    path = handover_path(job)
    old = _read_json(path)
    if old is not None and _this_run(old, job) and old.get("status") == "finished" and status != "finished":
        return True                    # (finished stays: a failed status is written only over a running row)
    try:
        _write_json(path, dict(status=status, summary=summary, pid=os.getpid(), host=socket.gethostname(),
                               run_started=p.get("run_started"), written=time.time(), reason=str(reason)[:2000]))
    except OSError:
        return False
    return True


def handed_over(job) -> dict | None:
    """The status this row's run handed over, None when none (or another run's)."""
    d = _read_json(handover_path(job))
    if d is None or not _this_run(d, job) or d.get("status") not in FINAL:
        return None
    return d


def run_ended(job) -> bool:
    """This row's run says it ended (its heartbeat's last write, run_log's end) - its process may still live: a
    notebook, an MCP server or a dashboard that ran it inline."""
    d = _read_json(beat_path(job))
    return d is not None and d.get("ended") is not None and _this_run(d, job)


def take_over(project, job):
    """Write the status this row's run handed over (the run is over): True when written, None when there is none,
    "busy" when another process claimed it first (the caller leaves the row alone this time). The file is claimed by a
    rename (written once) and the status written only while the row is still running."""
    import glob
    path = handover_path(job)
    _recover_claims(path)
    if glob.glob(glob.escape(path) + ".claim*"):
        return "busy"                  # (another reaper - the queue pass, the dashboard's thread - is writing it)
    if handed_over(job) is None:
        return None
    claim = f"{path}.claim{socket.gethostname()}_{os.getpid()}_{threading.get_ident()}" + _start_tag(os.getpid())
    with _claim_lock:
        try:
            os.rename(path, claim)
        except FileNotFoundError:      # (gone: another reaper has it)
            return "busy"
        except OSError as e:           # (held open, a retried rename, a folder of another user: try again later,
            _not_taken(project, job, path, e)             # and say so once it lasts)
            return "busy"              # (_not_taken runs under _claim_lock: its summary write may wait for a busy
        _claiming.add(claim)           # catalog, but once per run and error, and only another take_over of this
        _take_failed.pop(_fail_key(job), None)            # process waits meanwhile - no request, no running job)
    try:
        return _write_claimed(project, job, path, claim)
    finally:
        with _claim_lock:
            _claiming.discard(claim)


def _write_claimed(project, job, path: str, claim: str):
    try:
        os.utime(claim, None)          # (when it was claimed: _recover_claims)
    except OSError:
        pass
    d = _read_json(claim)
    if d is None or not _this_run(d, job) or d.get("status") not in FINAL:
        _put_back(claim, path)
        return None
    summ = d.get("summary")
    summ = dict(project.summary_of(job) if summ is None else summ)
    summ.pop("handover_stuck", None)
    summ["handed_over"] = dict(host=d.get("host"), pid=d.get("pid"), written=d.get("written"),
                               reason=d.get("reason"))
    try:                               # (still the run judged: a run started since by the same process is running too)
        project.set_status(job, d["status"], summ, _when=("running",),
                           _run=((job.params or {}).get("run_pid"), (job.params or {}).get("run_started")))
    except ValueError:                 # (stopped, queued or started again meanwhile: that stands)
        _put_back(claim, path + ".unused")
        return "busy"
    except BaseException:
        _put_back(claim, path)
        raise
    try:
        os.remove(claim)
    except OSError:
        pass
    return True


def _start_tag(pid: int) -> str:
    """The claimer's process start in a claim's name ("_s<start>", catalogdb._proc_start), "" where it cannot be read:
    with it a claim names one process, not a pid that a later process may have been given."""
    from .catalogdb import _proc_start
    st = _proc_start(pid)
    return "" if st is None else f"_s{st}"


def _claimer_alive(pid: int, start: str | None) -> bool:
    """The process that made a claim of this host still runs: its pid (project.is_process_alive - never os.kill(pid, 0),
    which ends a process on Windows) and, when the claim names it, the same process start (a pid used again).
    A claimer in a container with this host's name but its own pid namespace (docker --uts=host) has a pid that names
    another process here, so its claim may be put back while it writes. That stays safe: take_over runs only for a run
    that is over, and the second status write is refused (set_status _when=("running",): ValueError, the file goes to
    .unused), so the status is written once."""
    from .catalogdb import _proc_start
    from .project import is_process_alive
    if not is_process_alive(pid):
        return False
    if start is None:                  # (a claim of code before the start was named, or no /proc: the pid alone)
        return True
    now = _proc_start(pid)
    return now is None or str(now) == start


def _recover_claims(path: str):
    """A claim left by a process of this host that ended before it wrote the status (or one of another host's, an hour
    old): put back to be taken again. A claim is .claim<host>_<pid>_<thread>[_s<process start>]."""
    import glob
    mine = f"{path}.claim{socket.gethostname()}_"
    for c in glob.glob(glob.escape(path) + ".claim*"):
        if os.path.exists(path):
            continue
        if not c.startswith(mine):
            if time.time() - _mtime(c) > 3600:
                _put_back(c, path)
            continue
        parts = c[len(mine):].split("_")
        try:
            pid = int(parts[0])
        except ValueError:
            continue
        start = next((x[1:] for x in parts[2:] if x.startswith("s")), None)
        if pid == os.getpid() and (start is None or start == _start_tag(pid)[2:]):
            with _claim_lock:          # (this process's, no take_over of it in progress: one that failed midway)
                if c not in _claiming and os.path.exists(c):
                    _put_back(c, path)
            continue
        if not _claimer_alive(pid, start):
            _put_back(c, path)


_claiming: set = set()       # claims this process is writing now
_claim_lock = threading.Lock()
_take_failed: dict = {}      # (hand-over file, run) -> [first failed claim (this clock), tries, the error]
TAKE_STUCK_S = 600.0         # a hand-over that cannot be claimed this long (and TAKE_STUCK_TRIES tries) is noted
TAKE_STUCK_TRIES = 3


def _run_id(job) -> list:
    """The run a hand-over note is of (the file's name is the same for every run of the job)."""
    p = job.params or {}
    return [str(p.get("run_pid")), p.get("run_host"), _num(p.get("run_started"))]


def _fail_key(job) -> tuple:
    return (handover_path(job),) + tuple(_run_id(job))


def _not_taken(project, job, path: str, err: OSError):
    """A hand-over this process cannot claim (rename refused): after TAKE_STUCK_S and TAKE_STUCK_TRIES tries, the job's
    summary says why (`handover_stuck`, written once per error; the page's note() says it too) - the row stays running,
    as its status is there to be written once the file can be claimed."""
    now = time.time()
    f = _take_failed.setdefault(_fail_key(job), [now, 0, ""])
    f[1] += 1
    f[2] = f"{type(err).__name__}: {err}"[:300]
    if f[1] < TAKE_STUCK_TRIES or now - f[0] < TAKE_STUCK_S:
        return
    d = handed_over(job) or {}
    note = dict(file=os.path.basename(path), status=d.get("status"), error=f[2], since=f[0], tries=f[1],
                run=_run_id(job), by=f"pid {os.getpid()} on {socket.gethostname()}")
    try:
        summ = project.summary_of(job)
        old = summ.get("handover_stuck") or {}
        if old.get("error") == note["error"] and old.get("file") == note["file"] and old.get("run") == note["run"]:
            return
        project.write_summary(job, dict(summ, handover_stuck=note))
    except Exception:                  # noqa: BLE001 - a folder this process may not write: note() says it from memory
        pass


def _stuck_note(project, job) -> str:
    """The job page's word on a hand-over that cannot be claimed (_not_taken), "" when none. Asked on the page's polls:
    a stat, and the summary file (not through the catalog) only while a hand-over waits."""
    path = handover_path(job)
    if not os.path.exists(path):       # (none, or claimed now: nothing waits)
        return ""
    f = _take_failed.get(_fail_key(job))
    mine = f is not None and f[1] >= TAKE_STUCK_TRIES and time.time() - f[0] >= TAKE_STUCK_S
    if mine:
        n = dict(file=os.path.basename(path), error=f[2], since=f[0])
    else:                              # (noted by another process - a script, an MCP server, this dashboard before a
        n = (_read_json(os.path.join(job.path, "summary.json")) or {}).get("handover_stuck")         # restart)
        if isinstance(n, dict) and n.get("run") is not None and n.get("run") != _run_id(job):
            n = None                   # (another run's note)
    d = handed_over(job)
    if not isinstance(n, dict) or d is None:
        return ""
    n = dict(n, status=d.get("status"))
    who = "by this dashboard's reaper" if mine else (f"(noted by {n['by']})" if n.get("by") else "")
    return (f"its run handed its final status ({n.get('status') or '?'}) over in {n.get('file')}, which could not be "
            f"claimed {who + ' ' if who else ''}since {_when(_num(n.get('since')) or 0)} ({n.get('error')}): the file "
            "must be writable and renameable for the user of the process that serves the catalog")


def _put_back(src: str, dst: str):
    try:
        pathmap.replace(src, dst)
    except OSError:
        pass
