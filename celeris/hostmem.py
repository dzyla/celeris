# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Host-memory ledger, beside the GPU ledger (gpulock.py): what each Celeris process on this machine expects to hold in
host RAM, so that jobs running at the same time do not size themselves from the same free memory.

Why: a simulated Live collection (CB1-Gi, 400 movies / h, records/benchmarks/live-sim.md)
ran in a 92 GiB service. At 1.1M particles the continuous Refine3D had looked at the free memory when its round began
and grew to 44.5 GB of its own (51 kB per particle) beside a 3.4 GB pinned store; continuous 2D began a round later,
saw what was free at that moment and pinned its 26.2 GB square store (as 34.4 GB: PyTorch rounds a pinned block up
to a power of two) - with MotionCtf's 5.7 GB the sum passed the limit and the kernel killed the refinement. Each job
sized itself correctly from what was free when it looked; neither knew how much the other would still grow.

The ledger: a process records each reservation (`reserve`: bytes it expects to hold at its peak - a loaded particle
set's store plus its own per-particle memory, from the measured per-particle terms) in a small file of the ledger
folder, removed again (`release`, or when the process is gone). `available()` is what `gpu._ram` reports (MemAvailable,
or under a cgroup limit - systemd MemoryMax, a container, a Slurm job - that limit minus the cgroup's usage less its
clean page cache, gpu.cgroup_used) minus what the OTHER processes in the same memory domain have reserved and not yet
taken (their reservation minus their resident anonymous + shared memory, which the usage already counts). A process alone on the machine sees exactly what it saw
before. Nothing waits: jobs size their stores from it (the rest of a store goes to the disk tier). (A Live session
holds back a new 2D / ab initio / refinement process while too little is free for it to run at all:
livesession._mem_down.)

Folder: CELERIS_HOST_LEDGER (a folder; off / 0 = off), else <the GPU ledger's folder>/host when the GPU ledger is on.
Off: `available()` is `gpu._ram`'s, `reserve` does nothing. No import of torch here.

Containers sharing the folder: a pid names a process only in the PID namespace that wrote it (as the GPU ledger's
tickets, gpulock.pid_namespace). A record carries its namespace; a reader judges by pid (process gone -> removed,
resident memory credited) only records of its own, known namespace. Another namespace's record is kept and counted in
full while its owner renews its time `t` (a timer, every HEARTBEAT_S) and dropped when `t` is older than TTL_S."""
from __future__ import annotations

import json
import os
import threading
import time
import uuid

_OFF = ("off", "0", "no", "false", "none")
_lock = threading.Lock()
_mine: dict = {}                # token -> record of this process
HEARTBEAT_S = 60.0              # the owner renews `t` of its records this often
TTL_S = 5 * HEARTBEAT_S         # a record of another PID namespace not renewed for this long: its owner is gone (a
                                # few beats: a process stalled in a long call or on a slow disk is not dropped)
_beat: list = [None, None]      # the heartbeat thread and its stop event


def folder() -> str | None:
    """The ledger's folder (created), or None when it is off."""
    raw = os.environ.get("CELERIS_HOST_LEDGER")
    if raw is not None:
        if raw.strip().lower() in _OFF or not raw.strip():
            return None
        d = os.path.abspath(os.path.expanduser(raw.strip()))
    else:
        try:
            from .gpulock import ledger
            lg = ledger()
        except Exception:                        # noqa: BLE001 - a broken GPU ledger must not stop jobs
            lg = None
        if lg is None:
            return None
        d = os.path.join(lg.dir, "host")
    try:
        if not os.path.isdir(d):
            os.makedirs(d, exist_ok=True)
            os.chmod(d, 0o1777)                  # (every user's jobs write here, as the GPU ledger's folder)
    except OSError:
        return None
    return d


# ------------------------------------------------------------------ processes
_PROC = os.path.isdir("/proc/self")             # (Linux; macOS, where the GPU ledger - and so this one - is on too,
                                                # has no /proc: liveness by signal 0, resident memory from ps)


def _start(pid: int) -> str | None:
    """A process's start time (/proc/PID/stat field 22): a pid used again by another process is not the same one.
    Without /proc (macOS): "alive" while the process exists, else None - with a start of None in
    every record, a dead process's reservation would never be removed and would count in full against every other
    job. Windows: the start time the system keeps."""
    if not _PROC:
        if os.name == "nt":
            from .project import _process_started, is_process_alive
            t = _process_started(int(pid)) if is_process_alive(int(pid)) else None
            return None if t is None else f"{t:.1f}"
        from .project import is_process_alive     # (signal 0: the one liveness test, tests/test_portability.py)
        try:
            return "alive" if is_process_alive(int(pid)) else None
        except (OSError, ValueError):
            return None
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            return f.read().rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return None


def _resident(pid: int) -> int:
    """Bytes of a process's resident anonymous + shared memory (pinned host memory is shared memory): what the
    machine's / cgroup's usage already counts of its reservation. Mapped files (a disk-backed store) are not counted:
    the kernel reclaims them. Without /proc (macOS): its resident set from ps."""
    out = 0
    if not _PROC:
        if os.name == "nt":
            from . import winproc
            return winproc.own_bytes(int(pid))
        try:
            import subprocess
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(int(pid))], capture_output=True, text=True, timeout=5)
            return int(r.stdout.strip() or 0) * 1024
        except (OSError, ValueError, subprocess.SubprocessError):
            return 0
    try:
        with open(f"/proc/{pid}/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith(("RssAnon:", "RssShmem:")):
                    out += int(line.split()[1]) * 1024
    except (OSError, ValueError):
        return 0
    return out


def _cgroup(pid: int | str = "self") -> str:
    """A process's cgroup v2 path ("" when unknown)."""
    try:
        with open(f"/proc/{pid}/cgroup", encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split(":", 2)
                if len(p) == 3 and p[0] == "0" and p[1] == "":
                    return p[2]
    except OSError:
        pass
    return ""


def _limit_path(root: str = "/sys/fs/cgroup") -> str | None:
    """The cgroup (v2 path) whose memory limit is this process's tightest, or None without one: the processes that
    share this memory are the ones below it. (gpu.cgroup_memory finds the same limit for the available memory.)"""
    rel = _cgroup().strip("/")
    best = None
    segs = rel.split("/") if rel else []
    for i in range(len(segs), -1, -1):
        d = os.path.join(root, *segs[:i])
        try:
            with open(os.path.join(d, "memory.max"), encoding="utf-8") as f:
                v = f.read().strip()
        except OSError:
            continue
        if v == "max":
            continue
        try:
            lim = int(v)
        except ValueError:
            continue
        if lim > 0 and lim < 1 << 60 and (best is None or lim < best[0]):
            best = (lim, "/" + "/".join(segs[:i]))
    return None if best is None else best[1]


def _same_domain(pid: int, limit_path: str | None) -> bool:
    """Whether a process's memory counts against this process's limit (no limit: the machine's - every process)."""
    if not limit_path:
        return True
    cg = _cgroup(pid)
    return bool(cg) and (limit_path == "/" or cg == limit_path or cg.startswith(limit_path.rstrip("/") + "/"))


# ------------------------------------------------------------------ records
def _namespace() -> str:
    """This process's PID namespace ("" unknown), gpulock's."""
    try:
        from .gpulock import pid_namespace
        return pid_namespace()
    except Exception:                            # noqa: BLE001
        return ""


def _foreign(rec: dict, mine: str) -> bool:
    """Whether a record's pid cannot be judged here: written in another PID namespace, or one of the two is unknown
    where /proc exists. A record without the field (older writer) and a platform without namespaces: judged by pid."""
    if "pid_ns" not in rec:
        return False
    ns = rec.get("pid_ns") or ""
    return ns != mine or (ns == "" and _PROC)


def _own(rec: dict) -> bool:
    """Whether a record is one this process wrote (a fork's child inherits the parent's tokens: not its own)."""
    v = _mine.get(rec.get("token"))
    return v is not None and v[1].get("pid") == os.getpid() == rec.get("pid")


def _records(d: str) -> list[dict]:
    """Every live record of the folder (a dead process's files removed). Records of another PID namespace carry
    `_foreign`: kept without a look at the pid, dropped when not renewed for TTL_S."""
    out = []
    mine, now = _namespace(), time.time()
    try:
        names = os.listdir(d)
    except OSError:
        return out
    for n in names:
        if not n.endswith(".json"):
            continue
        f = os.path.join(d, n)
        try:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
            pid = int(r["pid"])
        except (OSError, ValueError, KeyError, TypeError):
            continue
        if _own(r):                              # this process's own: alive, whatever /proc says of its pid (a
            gone = False                         # procfs of another namespace mounted here names another process)
        elif _foreign(r, mine):
            try:
                gone = now - float(r.get("t") or 0) > TTL_S
            except (TypeError, ValueError):
                gone = True
            r["_foreign"] = True
        else:
            gone = _start(pid) != r.get("start")     # the process is gone (or its pid is another's now)
        if gone and r.get("_foreign"):
            gone = _drop_expired(f)
        elif gone:
            try:
                os.remove(f)
            except OSError:
                pass
        if gone:
            continue
        r["_file"] = f
        out.append(r)
    return out


def _drop_expired(f: str) -> bool:
    """Remove another namespace's record found expired, unless its owner renewed it since it was read (a plain
    remove after the read deleted a record renewed in between, its reservation uncounted until the next beat): the
    file is moved aside, judged again as moved, and put back when renewed. True: removed."""
    aside = f"{f}.{uuid.uuid4().hex[:8]}.gone"
    try:
        os.rename(f, aside)
    except OSError:
        return True                              # (gone already: another reader's)
    try:
        with open(aside, encoding="utf-8") as fh:
            expired = time.time() - float(json.load(fh).get("t") or 0) > TTL_S
    except (OSError, ValueError, TypeError, AttributeError):
        expired = True
    try:
        if expired or os.path.exists(f):         # (the owner wrote a newer record meanwhile: that one stays)
            os.remove(aside)
        else:
            os.rename(aside, f)
    except OSError:
        pass
    return expired


def _write(d: str, rec: dict) -> None:
    f = os.path.join(d, f"{rec['pid']}-{rec['token']}.json")
    tmp = f + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(rec, fh)
    pathmap.replace(tmp, f)


def renew() -> None:
    """Write the present time into this process's records (the heartbeat readers of another PID namespace go by); a
    record a reader dropped meanwhile comes back. Never raises."""
    try:
        with _lock:                              # (with release: a record given back is not written again)
            for d, rec in list(_mine.values()):
                if rec.get("pid") != os.getpid():   # (a fork's child: the parent's records are the parent's to renew
                    continue                         # - written from here they came back after the parent's release)
                rec["t"] = time.time()
                try:
                    _write(d, rec)
                except OSError:
                    pass
    except Exception:                            # noqa: BLE001 - the ledger must never stop a job
        pass


def _beat_run(stop: threading.Event) -> None:
    while not stop.wait(HEARTBEAT_S):
        with _lock:
            if not _mine:                        # nothing held: the thread ends, the next reserve starts one
                if _beat[1] is stop:
                    _beat[0] = _beat[1] = None
                return
        renew()


def _beat_start() -> None:
    """The heartbeat thread, started at the first reservation (a daemon: it never keeps the process alive)."""
    try:
        with _lock:
            t = _beat[0]
            if t is not None and t.is_alive():   # (not alive: this is a fork's child, threads are not inherited)
                return
            stop = threading.Event()
            t = threading.Thread(target=_beat_run, args=(stop,), name="hostmem-heartbeat", daemon=True)
            _beat[0], _beat[1] = t, stop
            t.start()
    except Exception:                            # noqa: BLE001
        pass


def _beat_stop() -> None:
    with _lock:
        stop, _beat[0], _beat[1] = _beat[1], None, None
    if stop is not None:
        stop.set()


def _remove(d: str, rec: dict) -> None:
    try:
        os.remove(os.path.join(d, f"{rec['pid']}-{rec['token']}.json"))
    except OSError:
        pass


def reserve(nbytes: float, what: str = "") -> str | None:
    """Record that this process expects to hold nbytes more host memory at its peak. Returns a token for release (None
    when the ledger is off)."""
    d = folder()
    if d is None or nbytes <= 0:
        return None
    pid = os.getpid()
    rec = dict(pid=pid, start=_start(pid), token=uuid.uuid4().hex[:12], bytes=int(nbytes), what=str(what),
               t=time.time(), pid_ns=_namespace())
    try:
        _write(d, rec)
    except OSError:
        return None
    with _lock:
        _mine[rec["token"]] = (d, rec)
    _beat_start()
    return rec["token"]


def release(token: str | None) -> None:
    """Give a reservation back (also done for every one of a process when it ends)."""
    if not token:
        return
    with _lock:
        v = _mine.pop(token, None)
        if v is not None and v[1].get("pid") == os.getpid():    # (a fork's child drops the token, not the parent's file)
            _remove(*v)


def others(d: str | None = None) -> dict:
    """What the other processes of this memory domain have reserved and not taken yet: {"hold": bytes not yet resident
    of their reservations, "holders": [what (GB) ...]}."""
    d = d if d is not None else folder()
    out = dict(hold=0.0, holders=[])
    if d is None:
        return out
    me, lim = os.getpid(), _limit_path()
    by_pid: dict = {}
    for r in _records(d):
        pid = int(r["pid"])
        if r.get("_foreign"):                    # its pid, cgroup and resident memory cannot be read here: in full
            by_pid.setdefault((r.get("pid_ns") or "?", pid), []).append(r)
        elif pid != me and _same_domain(pid, lim):
            by_pid.setdefault(pid, []).append(r)
    for pid, rs in by_pid.items():
        held = sum(float(r["bytes"]) for r in rs)
        out["hold"] += held if isinstance(pid, tuple) else max(0.0, held - _resident(pid))
        out["holders"].append(f"{', '.join(sorted({r.get('what') or '?' for r in rs}))} ({held / 1e9:.1f} GB)")
    return out


def available() -> float:
    """Bytes of host memory this process may plan with: gpu._ram's available (the cgroup's limit when tighter) less
    what other processes in its memory domain reserved and have not taken yet."""
    from . import gpu
    try:
        avail, _ = gpu._ram()
        limited = avail <= 0 and gpu.cgroup_memory() is not None
    except Exception:                            # noqa: BLE001
        return float("inf")
    avail = float(avail) if avail > 0 else 0.0 if limited else float("inf")    # (0 under a limit at its end is 0)
    try:
        return max(0.0, avail - others()["hold"])
    except Exception:                            # noqa: BLE001 - the ledger must never stop a job
        return avail


def _release_all() -> None:
    _beat_stop()
    with _lock:
        toks = list(_mine)
    for t in toks:
        release(t)


def discard_inherited() -> None:
    """Drop this process's old reservations after exec kept its PID but replaced the memory and tokens."""
    d = folder()
    if d is None:
        return
    pid = os.getpid()
    with _lock:
        for record in _records(d):
            if int(record["pid"]) == pid and not record.get("_foreign") and record.get("token") not in _mine:
                try:
                    os.unlink(record["_file"])
                except OSError:
                    pass


import atexit                                    # noqa: E402
from . import pathmap

atexit.register(_release_all)
