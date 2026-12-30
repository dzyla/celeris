# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The machine's GPU ledger: which Celeris job of which project and user holds which GPU, for a workstation with no
batch scheduler (docs/gpu-locks.md is the user's guide). scheduler.place alone knows only its own project's catalog, so
two dashboards of two projects could land on one GPU; here every Celeris process of every project and user of the
machine shares one folder of lock files.

    <dir>/gate                  held for the instant of a claim or a look (one at a time, all GPUs: nothing to order)
    <dir>/machine.json          the machine's settings: jobs_per_gpu, exclude (UUIDs), foreign_min_gb
    <dir>/grants.json           project -> when it last got a GPU (the order between projects)
    <dir>/gpus/<uuid>/slot-N    a slot, N < MAX_SLOTS: flock'ed by its holder, who wrote its JSON record (job, project,
                                user, pid + process start time, time, share)
    <dir>/tickets/<key>         a job waiting for a GPU: flock'ed (shared) by the process that waits for it; it counts
                                while that flock is held AND the process its record names (pid + start time) lives

A hold is an exclusive flock on a slot file. The kernel drops it when the last descriptor closes, so a dead holder
frees its slot by itself, there are no time-outs, and a live lock is never broken. The queue claims the slots and passes
the descriptors to the job's process (Popen pass_fds, Hold.env, adopt in that process): a dashboard restart loses
nothing, and a stop, a crash or a SIGKILL releases them. The process does not hand them on (not inheritable; closed in
forked children).

Slots are claimed without blocking and only under the gate: all of a job's GPUs or none, nothing held while waiting, so
no deadlock. A job's `limit` (jobs_per_gpu of the machine, or its own) is the most jobs it accepts on its GPU and fixes
its memory budget (share: engine.gpu_free / cap_memory): a job joins a GPU when holders + 1 <= the smallest limit there,
its own included. So 1 is exclusive both ways, and the budgets on a GPU never add up to more than the card.

Order: a job that cannot start leaves a ticket, and a later claim first gives way to the tickets ranked before it, by
walking them (_give_way). Rank = when it began to wait, but not before its project's last grant: a project that has just
got a GPU goes behind whoever was already waiting, so one with many queued jobs does not hold up another's single job.

A GPU is identified by its UUID (nvidia-smi; AMD: amdgpu.py, Intel: intelgpu.py - an installation lists the GPUs of its
own backend only, so on a machine with cards of two vendors each kind has its rows, by UUIDs of their own); the indices
are only what the queue and the pages call them. A MIG slice is a GPU here, by its MIG- UUID, with its own memory; its
card's row, which only knows the whole card, is not (mig_slices, gpu_table). Other programs are not in the ledger:
`gpu_table` reads nvidia-smi's compute processes and used memory, and a GPU with a program that is not a holder's
process is not scheduled on unless the job says so (gpu_busy_ok).

Off (`ledger()` is None; the queue then works as before, from its project's catalog alone): CELERIS_GPU_LOCKS or
lanes.yaml local gpu_locks = off, inside a batch job (the cluster gave it its GPUs), under CELERIS_DEVICE=cpu, or when the
folder cannot be used: not writable, a network file system (no reliable flock), a flock that does not exclude.
No import of torch here: every dashboard polls this."""
from __future__ import annotations

import atexit
import contextlib
import errno
import hashlib
import json
import os
import re
import signal
import subprocess
import threading
import time

from . import fsinfo

try:
    import fcntl
except ImportError:                             # Windows: no flock, so no ledger (as scratch.py)
    fcntl = None

DEFAULT_DIR = "/var/tmp/celeris-gpu-locks"      # kept over a reboot (machine.json), unlike /tmp on many systems
MAX_SLOTS = 8                                   # the most jobs on one GPU, whatever jobs_per_gpu says
SHARE_MIN_FREE_GB = 4.0                         # a job joins a GPU in use only with this much free (as scheduler.place)
FOREIGN_MIN_GB = 1.0                            # a program with less on the card does not count (desktop, viewers)
DESKTOP_PROGRAMS = ("firefox", "firefox-bin", "chrome", "chromium", "chromium-browse", "msedge", "brave", "opera",
                    "vivaldi-bin", "Xorg", "Xwayland", "gnome-shell", "kwin_wayland", "kwin_x11", "plasmashell",
                    "mutter", "compiz", "cinnamon", "electron", "code", "slack", "zoom", "Web Content")
# ... nor does a browser or the desktop at any size: the browser showing the dashboard (WebGL maps) held 1.2 GB of a
# 5090 and a queued job waited for it to end; jobs size their batches from the free memory anyway, which
# such programs' memory is not part of. On a 6 - 8 GB laptop card this would block every job.
UNLISTED_MIN_GB, UNLISTED_FRAC = 4.0, 0.15      # memory no listed process accounts for (containers, WSL), when no slot
                                                # is held there: at least this much and this share of the card counts
                                                # as another program (a desktop's own use stays below: 3.4 of 32 GB)
STALE_TICKET_S = 300.0                          # a ticket its process has not renewed for this long is passed over
FORGET_TICKET_S = 3600.0                        # ... and removed after this, once its process has gone
TABLE_AGE_S = 2.0                               # nvidia-smi is asked at most this often per process
GATE_WAIT_S = 10.0                              # the gate is held for milliseconds; a process stopped holding it: wait
NETWORK_FS = fsinfo.NETWORK_FS                  # (shared with catalogdb.py: fsinfo.py)
BATCH_ENV = ("SLURM_JOB_ID", "LSB_JOBID", "PBS_JOBID", "SGE_TASK_ID", "COBALT_JOBID")
_OFF = ("off", "0", "no", "false", "none", "")
_ON = ("on", "1", "yes", "true", "auto", "default")

process_wait_s = None                           # how long process_hold waits (None: as long as it takes; MCP: short)



def _wsl() -> bool:
    """Running under WSL (its kernel names Microsoft): nvidia-smi there lists no process of the host's."""
    try:
        with open("/proc/version", encoding="utf-8", errors="replace") as f:
            return "microsoft" in f.read().lower()
    except OSError:
        return False

class GpuBusy(RuntimeError):
    """process_hold gave up after its timeout; the message says what holds the GPUs."""


# ---------------------------------------------------------------------------------------------- small helpers
def user_name(uid: int | None = None) -> str:
    try:
        import pwd
    except ImportError:                         # Windows: no uids
        return os.environ.get("USERNAME") or os.environ.get("USER") or "user"
    uid = os.getuid() if uid is None else uid
    try:
        return pwd.getpwuid(uid).pw_name
    except KeyError:
        return str(uid)


def proc_start(pid: int) -> int | None:
    """The process's start time (clock ticks since boot): a pid + this names one process even when pids are reused."""
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            s = f.read()
        return int(s[s.rindex(")") + 2:].split()[19])
    except (OSError, ValueError, IndexError):
        return None


def proc_alive(pid, start=None) -> bool:
    """The process pid (started at `start`, clock ticks, when given) still runs. Another user's counts (EPERM); a pid
    that is gone, a zombie (ended, not yet reaped: its children may still hold its flocks) or a pid that now names a
    later process does not. No pid: True (nothing to judge by). Only for a pid of this process's own PID namespace."""
    pid = _num(pid)
    if pid is None or pid <= 0 or pid != int(pid):
        return True
    from .project import is_process_alive       # (EPERM: another user's process, alive)
    if not is_process_alive(int(pid)):
        return False
    try:
        with open(f"/proc/{int(pid)}/stat", encoding="utf-8") as f:
            st = f.read()
        fields = st[st.rindex(")") + 2:].split()
    except (OSError, ValueError):               # (no /proc, or hidden: its existence is all there is)
        return True
    if fields and fields[0] in ("Z", "X"):
        return False
    if start is not None and _num(start) is not None and len(fields) > 19 and fields[19].isdigit():
        return int(fields[19]) == int(_num(start))     # (else the pid was reused)
    return True


def pid_namespace() -> str:
    """This process's PID namespace, "" where that cannot be told or /proc numbers processes otherwise (a procfs of
    another namespace mounted here): pids recorded in another one (a container sharing the ledger's folder) name other
    processes here, so only a reader of the same, known namespace judges a ticket by its pid."""
    try:
        if os.readlink("/proc/self") != str(os.getpid()):
            return ""
        return os.readlink("/proc/self/ns/pid")
    except OSError:
        return ""


def _open(path: str) -> int:
    """path for reading and writing, made (mode 0666) if missing. An existing file is opened without O_CREAT: in a sticky
    folder Linux's fs.protected_regular refuses O_CREAT on another user's file. Never through a symbolic link."""
    flags = os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC
    while True:
        try:
            return os.open(path, flags)
        except FileNotFoundError:
            pass
        try:
            fd = os.open(path, flags | os.O_CREAT | os.O_EXCL, 0o666)
        except FileExistsError:
            continue
        os.fchmod(fd, 0o666)                    # (whatever the creator's umask)
        return fd


def _mkdir(path: str):
    """A folder every user can add to and no user can empty of another's files (1777). One that exists must be a
    folder, not a link: another account could point gpus/<uuid> or tickets at a folder of the user's, and slot /
    ticket files (0666, truncated and written) would land there."""
    import stat
    try:
        os.mkdir(path, 0o1777)
    except FileExistsError:
        if not stat.S_ISDIR(os.lstat(path).st_mode):
            raise OSError(errno.ELOOP, "the GPU ledger's folder is a link or not a folder", path)
        return
    os.chmod(path, 0o1777)


def _write(fd: int, rec: dict):
    data = json.dumps(rec, default=str).encode()
    os.ftruncate(fd, 0)
    os.pwrite(fd, data, 0)


def _read(fd: int) -> dict:
    try:
        d = json.loads(os.pread(fd, 1 << 16, 0).decode() or "{}")
        return d if isinstance(d, dict) else {}
    except (ValueError, OSError):
        return {}


def _flock(fd: int, how: int) -> bool:
    try:
        fcntl.flock(fd, how | fcntl.LOCK_NB)
        return True
    except OSError:                             # EWOULDBLOCK, or a file system's refusal: not ours
        return False


_fs_type = fsinfo.fs_type                        # (a module name: tests replace it)


def check_dir(d: str) -> str:
    """Why folder d cannot hold the ledger, "" when it can (it is made if missing)."""
    fs = ""
    try:
        parent = os.path.dirname(os.path.abspath(d))
        os.makedirs(parent, exist_ok=True)
        fs = _fs_type(parent)
        if fsinfo.is_network_type(fs):
            return f"{d} is on a network file system ({fs}), where file locks are not reliable: choose a local folder"
        if os.path.islink(d):
            return f"{d} is a symbolic link"
        _mkdir(d)
        fs = _fs_type(d)
        if fsinfo.is_network_type(fs):
            return f"{d} is on a network file system ({fs}), where file locks are not reliable: choose a local folder"
        if not os.access(d, os.W_OK | os.X_OK):
            return f"{d} is not writable by {user_name()}: its owner can chmod 1777 it, or choose another folder"
        for sub in ("gpus", "tickets"):
            _mkdir(os.path.join(d, sub))
        probe = os.path.join(d, f"probe-{os.getpid()}-{threading.get_ident()}")
        a = _open(probe)
        b = os.open(probe, os.O_RDWR | os.O_CLOEXEC)
        try:
            fcntl.flock(a, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if _flock(b, fcntl.LOCK_EX):        # two descriptors must exclude each other
                return f"file locks do not exclude each other on {d} ({fs}): choose a local folder"
        finally:
            os.close(a)
            os.close(b)
            os.unlink(probe)
    except OSError as e:
        return f"{d}: {e.strerror or e}"
    return ""


def _setting() -> tuple[str | None, bool]:
    """(the configured value, whether the environment gave it): CELERIS_GPU_LOCKS, else lanes.yaml local gpu_locks."""
    if "CELERIS_GPU_LOCKS" in os.environ:
        return os.environ["CELERIS_GPU_LOCKS"], True
    try:
        from .lanes import local_value
        v = local_value("gpu_locks")
    except Exception:                            # noqa: BLE001 - a broken lanes.yaml must not stop jobs
        v = None
    return (None if v is None else str(v)), False


def config() -> tuple[str | None, str]:
    """(the ledger's folder or None, why it is off: "" when on)."""
    if fcntl is None:
        return None, "no file locks on this system"
    raw, from_env = _setting()
    val = "" if raw is None else raw.strip()
    if raw is not None and val.lower() in _OFF:
        return None, "turned off (" + ("CELERIS_GPU_LOCKS" if from_env else "lanes.yaml local gpu_locks") + ")"
    named = raw is not None and val.lower() not in _ON
    d = os.path.abspath(os.path.expandvars(os.path.expanduser(val))) if named else DEFAULT_DIR
    if not (named and from_env):                # a folder named in the environment is meant, whatever else holds
        if any(k in os.environ for k in BATCH_ENV):
            return None, "inside a batch job: its scheduler gave it its GPUs"
        if (os.environ.get("CELERIS_DEVICE") or "").strip().lower() == "cpu":
            return None, "CELERIS_DEVICE=cpu: no GPU is used"
    return d, ""


_ledgers, _checked, _warned = {}, {}, set()
_mod_lock = threading.Lock()


def ledger() -> "Ledger | None":
    """The machine's ledger, or None when it is off (status() says why). A folder that cannot be used is reported once
    per process and looked at again after a minute."""
    d, _ = config()
    if d is None:
        return None
    with _mod_lock:
        err, t = _checked.get(d, (None, 0.0))
        if err is None or time.time() - t > 60.0:
            err = check_dir(d)
            _checked[d] = (err, time.time())
        if err:
            if err not in _warned:
                _warned.add(err)
                print(f"[gpu] GPU locks are off: {err}", flush=True)
            return None
        return _ledgers.setdefault(d, Ledger(d))


def status() -> dict:
    """{on, dir, why} for the pages."""
    d, why = config()
    if d is None:
        return dict(on=False, dir="", why=why)
    if ledger() is None:
        return dict(on=False, dir=d, why=_checked.get(d, ("", 0))[0] or "the folder cannot be used")
    return dict(on=True, dir=d, why="")


# ---------------------------------------------------------------------------------------------- what nvidia-smi says
_table = {}
_table_lock = threading.Lock()
_fill_lock = threading.Lock()


def _smi(query: str, field: str) -> list[list[str]]:
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{query}={field}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=8).stdout
    except (OSError, subprocess.SubprocessError):
        return []
    return [[x.strip() for x in ln.split(",")] for ln in out.strip().splitlines() if "," in ln]


def _num(x) -> float | None:
    try:
        return float(x)
    except (TypeError, ValueError):             # "[N/A]"
        return None


def _ticket_fields(t: dict) -> bool:
    """A ticket read from the shared folder (files anyone may write) put in the form the claims read, False when it
    cannot be: one malformed record made every claim and snapshot on the machine raise."""
    lim, at = _num(t.get("limit")), _num(t.get("t"))
    if (lim is not None and not 1 <= lim <= 1e6) or (at is not None and not abs(at) < 1e12):
        return False
    if not all(t.get(k) is None or isinstance(t[k], list) and all(isinstance(u, str) for u in t[k])
               for k in ("want", "pool")):
        return False
    t["limit"], t["t"] = int(lim or 1), at or 0.0
    return True


def _query_gpus(fields: str) -> list[list[str]]:
    """--query-gpu rows of `fields` + mig.mode.current as the last column (a driver that does not know the field: without)."""
    return _smi("gpu", fields + ",mig.mode.current") or _smi("gpu", fields)


def _run_smi(*args: str) -> str:
    try:
        return subprocess.run(["nvidia-smi", *args], capture_output=True, text=True, timeout=15).stdout
    except (OSError, subprocess.SubprocessError):
        return ""


def _mib(el, tag: str) -> float | None:
    x = None if el is None else el.findtext(tag)
    return _num((x or "").replace("MiB", "").strip())


def mig_slices() -> dict[str, list[dict]]:
    """A card's MIG slices this process may use, by the card's UUID: [{dev, uuid, profile, used_gb, free_gb, total_gb,
    procs: [{pid, mem_gb}] or None}]. What nvidia-smi offers on a slice (seen on a cluster node, driver 590): --query-gpu has only
    the whole card's memory; -L names the slices with their MIG- UUIDs, and only those the caller was given, nothing of its
    neighbours'; -q -x has each one's memory and its processes by GPU instance, but no UUID: the two meet in (card, device
    number). `nvidia-smi mig -lgi` is refused to a user. Without the XML a slice has no memory figures and procs None."""
    out, card = {}, None
    for ln in _run_smi("-L").splitlines():
        m = re.match(r"\s*GPU\s+\d+:.*\(UUID:\s*(GPU-[^)\s]+)\)", ln)
        if m:
            card = m.group(1)
            continue
        m = re.match(r"\s*MIG\s+(\S+)\s+Device\s+(\d+):\s*\(UUID:\s*(MIG-[^)\s]+)\)", ln)
        if m and card:
            out.setdefault(card, []).append(dict(dev=int(m.group(2)), uuid=m.group(3), profile=m.group(1), used_gb=None,
                                                 free_gb=None, total_gb=None, procs=None))
    if not out:
        return out
    import xml.etree.ElementTree as ET           # (the document is 50 kB per card: only on a machine with slices)
    try:
        root = ET.fromstring(_run_smi("-q", "-x"))
    except ET.ParseError:
        return out
    gb = lambda x: None if x is None else x / 1024      # noqa: E731
    for g in root.iter("gpu"):
        slices = out.get((g.findtext("uuid") or "").strip())
        if not slices:
            continue
        inst = {}
        for d in g.iterfind("mig_devices/mig_device"):
            s = next((x for x in slices if str(x["dev"]) == (d.findtext("index") or "").strip()), None)
            if s is not None:
                fb = d.find("fb_memory_usage")
                s.update(used_gb=gb(_mib(fb, "used")), free_gb=gb(_mib(fb, "free")), total_gb=gb(_mib(fb, "total")), procs=[])
                inst[(d.findtext("gpu_instance_id"), d.findtext("compute_instance_id"))] = s
        for p in g.iterfind("processes/process_info"):
            s = inst.get((p.findtext("gpu_instance_id"), p.findtext("compute_instance_id")))
            pid = (p.findtext("pid") or "").strip()
            if s is not None and pid.isdigit():
                s["procs"].append(dict(pid=int(pid), mem_gb=gb(_mib(p, "used_memory")) or 0.0))
    return out


def split_cards(rows: list[dict], card_mig: dict[int, bool]) -> list[dict]:
    """rows (one per nvidia-smi card, keys index and uuid) as the devices jobs can run on: a card in MIG mode is replaced by
    the slices this process may use (none: it is left out), each a copy of its card's row with parent_uuid, slice and a
    number, in order: 0, 1, ... as CUDA numbers its devices (a Slurm job's slice is its CUDA_VISIBLE_DEVICES=0).
    No card in MIG mode: rows as they are."""
    if not any(card_mig.values()):
        return rows
    slices, out = mig_slices(), []
    for r in rows:
        if not card_mig.get(r["index"]):
            out.append(dict(r, index=len(out)))
            continue
        for s in slices.get(r["uuid"], []):
            out.append(dict(r, index=len(out), uuid=s["uuid"], parent_uuid=r["uuid"], slice=s))
    return out


def exclusive_mode(compute_mode: str) -> bool:
    """nvidia-smi's compute_mode is one that lets a single process use the GPU at a time ("Exclusive_Process"; older
    drivers "Exclusive_Thread", "E. Process"): a second process there fails "CUDA-capable device(s) is/are busy or
    unavailable" (cluster GPU queues set it)."""
    m = str(compute_mode or "").strip().lower()
    return m.startswith("exclusive") or m.startswith("e. ")


def gpu_table(max_age: float = TABLE_AGE_S) -> list[dict]:
    """[{index, uuid, name, used_gb, free_gb, total_gb, procs: [{pid, mem_gb}], exclusive}] from nvidia-smi; [] without
    it. exclusive: the card's compute mode lets one process at a time use it (exclusive_mode). MIG: one row per slice
    this process may use (split_cards: + parent_uuid), with the slice's memory and processes."""
    with _table_lock:
        if _table and time.time() - _table["t"] < max_age:
            return _table["rows"]
    with _fill_lock:                             # one nvidia-smi at a time: the threads asking meanwhile take its answer
        with _table_lock:                        # (every dashboard tab's poll ran its own when the table expired)
            if _table and time.time() - _table["t"] < max_age:
                return _table["rows"]
        return _read_table()


def _read_table() -> list[dict]:
    """nvidia-smi's (or the amdgpu driver's, or an XPU installation's Intel) rows, then those of the worker environments
    (envs.py) when envs.yaml names any."""
    rows = _read_main_table()
    try:
        from . import envs
        extra = envs.rows([r.get("uuid") for r in rows]) if envs.enabled() else []
    except Exception:                            # noqa: BLE001 - an environment that cannot be read gives no slots
        extra = []
    rows = rows + extra
    with _table_lock:
        _table.update(t=time.time(), rows=rows)
    return rows


def own_rows(table: list[dict]) -> list[dict]:
    """table without the worker environments' rows: the main environment's GPUs (what nvidia-smi numbers)."""
    return [r for r in table if not r.get("env")]


def _read_main_table() -> list[dict]:
    rows, card_mig = [], {}
    from . import gpu
    ours = gpu.nvidia_ours()                     # (an XPU / ROCm build beside an NVIDIA card: those are not its GPUs)
    for p in _query_gpus("index,uuid,name,memory.used,memory.free,memory.total,compute_mode") if ours else []:
        if len(p) < 6 or not p[0].isdigit():
            continue
        gb = lambda x: None if _num(x) is None else _num(x) / 1024       # noqa: E731
        r = dict(index=int(p[0]), uuid=p[1], name=p[2], used_gb=gb(p[3]), free_gb=gb(p[4]), total_gb=gb(p[5]), procs=[],
                 exclusive=len(p) > 6 and exclusive_mode(p[6]))
        rows.append(r)
        card_mig[r["index"]] = len(p) > 7 and p[7].strip().lower() == "enabled"
    if not rows:                                 # no nvidia-smi: AMD GPUs from the amdgpu driver's sysfs files (the
        from . import amdgpu                     # same rows, numbered as HIP / PyTorch number them; + vendor "amd")
        if gpu.intel_ours():                     # (an XPU build beside an AMD card - a Ryzen's graphics - : not its GPU)
            from . import intelgpu               # an XPU installation: the Intel GPUs (Level Zero's UUIDs; numbered in
            return intelgpu.table()              # PCI order, which its jobs are given: scheduler._start; vendor "intel")
        if ours and gpu.cuda_build():            # an NVIDIA build whose nvidia-smi did not answer: the AMD card is not
            return []                            # its GPU either (claim_table: the backend's UUIDs name the cards)
        return amdgpu.table()
    rows = split_cards(rows, card_mig)
    by, unknown = {}, {}
    for r in rows:
        s = r.pop("slice", None)
        if s is None:
            by[r["uuid"]] = r
            continue
        r.update(name=f"{r['name']} MIG {s['profile']}", used_gb=s["used_gb"], free_gb=s["free_gb"], total_gb=s["total_gb"],
                 procs=[] if s["procs"] is None else s["procs"])
        if s["procs"] is None:
            unknown.setdefault(r["parent_uuid"], []).append(r)
    for u, rs in unknown.items():                # no XML: compute-apps names only the card: sure only with one slice there
        if len(rs) == 1:
            by[u] = rs[0]
    if by:
        for p in _smi("compute-apps", "pid,gpu_uuid,used_memory"):
            if len(p) >= 3 and p[0].isdigit() and p[1] in by:
                by[p[1]]["procs"].append(dict(pid=int(p[0]), mem_gb=(_num(p[2]) or 0.0) / 1024))
    return rows


def claim_table(table: list[dict] | None = None, positional_ok: bool = True) -> list[dict]:
    """The GPU table every claim names GPUs by: nvidia-smi's; without it the NVIDIA CUDA backend's devices by their
    own UUIDs, so the queue (any CUDA_VISIBLE_DEVICES form), the CLI and a Session lock one card under one name.
    Numbered as the callers number them: places in a UUID mask (rows "positional"), else the visible numbers. Rows
    made here carry "backend": True. [] - then "index-N" names, as before, and a queue under a UUID mask waits - when
    the identity is not sure: a device without a UUID, two devices with one UUID, ROCm / XPU / CPU, a MIG slice
    the mask does not name (the backend reports the slice's card, which every slice of it shares), or a UUID mask
    whose places are not the caller's numbers (positional_ok False: the queue's explicit physical numbers)."""
    rows = gpu_table() if table is None else table
    if rows:
        return rows
    try:
        from . import gpu
        probe = gpu.probe()
        found = probe["gpus"]
    except Exception:                          # noqa: BLE001 - no backend answer: the numbers alone
        return []
    vendor = str(probe.get("vendor") or "")
    if probe.get("kind") != "cuda" or "AMD" in vendor or "ROCm" in vendor or not found \
            or any(not r.get("uuid") for r in found):
        return []
    norm = [str(r["uuid"]).removeprefix("GPU-") for r in found]
    if len(set(norm)) != len(norm):
        return []
    vis = [x for x in (os.environ.get("CUDA_VISIBLE_DEVICES") or "").replace(" ", "").split(",") if x]
    uuid_mask = any(not x.lstrip("-").isdigit() for x in vis) and not os.environ.get("CELERIS_GPU_MAP")
    if uuid_mask and not positional_ok:
        return []
    mig = [" MIG " in f" {r.get('name') or ''} " or "MIG-" in str(r["uuid"]) for r in found]
    if any(mig):                               # (only a mask of MIG UUIDs, one per device, says which slice is which)
        if not (uuid_mask and len(vis) == len(found) and all(x.startswith("MIG-") for x in vis)):
            return []
    nums = None if uuid_mask else visible_indices([])
    out = []
    for k, r in enumerate(found):
        u = str(r["uuid"])
        card = u if u.startswith(("GPU-", "MIG-")) else f"GPU-{u}"
        row = dict(index=nums[k] if nums and k < len(nums) else k, name=r.get("name") or f"GPU {k}",
                   uuid=vis[k] if mig[k] else card, procs=[], total_gb=r.get("total_gb"), free_gb=r.get("free_gb"),
                   used_gb=None, backend=True, positional=uuid_mask)
        if mig[k]:
            row["parent_uuid"] = card
        out.append(row)
    return out


def legacy_names(u: str, table: list[dict]) -> tuple[list[str], bool]:
    """The "index-N" names an older Celeris (or this one where the identity was not sure) used for GPU u when nvidia-smi
    did not answer: ([its name], False) where the number is sure - rows of the backend numbered by the visible numbers
    -, ([], True) where it is not (places in a UUID mask: another process's index-0 may be any card), ([], False) with
    nvidia-smi (no index names there)."""
    row = next((r for r in table if r.get("uuid") == u), None)
    if row is None or not row.get("backend"):
        return [], False
    if row.get("positional"):
        return [], True
    return [f"index-{row['index']}"], False



def uuid_of_index(index: int, table: list[dict] | None = None) -> str:
    """The ledger's name of the GPU with this nvidia-smi number: its UUID; where nvidia-smi cannot tell (other
    accelerators) "index-N", which holds only as long as the numbering does."""
    for r in (gpu_table() if table is None else table):
        if r["index"] == int(index):
            return r["uuid"]
    return f"index-{int(index)}"


def index_of_uuid(uuid: str, table: list[dict] | None = None) -> int | None:
    """The number of the GPU with this UUID or prefix. A card's UUID (what the backend reports for a slice) that has been
    split: its first slice, as CUDA, given the card, would use."""
    rows = gpu_table() if table is None else table
    for r in rows:
        if r["uuid"] == uuid or r["uuid"].removeprefix("GPU-").startswith(uuid.removeprefix("GPU-")):
            return r["index"]
    for r in rows:
        if (r.get("parent_uuid") or "").removeprefix("GPU-") == uuid.removeprefix("GPU-"):
            return r["index"]
    m = re.fullmatch(r"index-(\d+)", uuid)
    return int(m.group(1)) if m else None


def number_of(uuid: str, table: list[dict] | None = None) -> int | None:
    """The ledger's number of a GPU this process names by its backend UUID: nvidia-smi's (index_of_uuid); for one
    nvidia-smi does not list (AMD, Intel: no nvidia-smi, an empty table) its place among this process's GPUs, through
    the visible list as the callers number them ("index-N" slots, as the queue's on such a machine); -1 when it is this
    process's GPU but nvidia-smi lists other cards (no number to hold it by); None when it is not a GPU of this
    process either. process_hold raised "unknown GPU" for every UUID of a machine without nvidia-smi."""
    rows = gpu_table() if table is None else table
    i = index_of_uuid(uuid, rows)
    if i is not None:
        return i
    from . import gpu
    try:
        mine = [gpu.uuid(k) for k in range(gpu.count())]
    except Exception:                          # noqa: BLE001 - a backend that cannot say: no number
        return None
    if uuid not in mine:
        return None
    if rows:
        return -1
    k = mine.index(uuid)
    vis = visible_indices(rows)
    return vis[k] if vis and k < len(vis) else k


def visible_indices(table: list[dict] | None = None) -> list[int] | None:
    """nvidia-smi numbers of this process's visible GPUs in its own order (CUDA_VISIBLE_DEVICES: numbers or UUIDs, the
    queue's CELERIS_GPU_MAP first; on ROCm ROCR_VISIBLE_DEVICES, then HIP_VISIBLE_DEVICES among those); None when it
    does not say."""
    m = (os.environ.get("CELERIS_GPU_MAP") or "").replace(" ", "")
    if m:
        return _ids(m, table)
    if table and any(r.get("vendor") == "intel" for r in own_rows(table)):
        # Intel (XPU): ZE_AFFINITY_MASK, numbers among the cards in the table's (PCI) order; "0.1" is a tile of card 0.
        # CUDA_VISIBLE_DEVICES is another backend's (on a machine with an NVIDIA card too)
        ze = (os.environ.get("ZE_AFFINITY_MASK") or "").replace(" ", "")
        if not ze:
            return None
        got = []
        for x in ze.split(","):
            x = x.split(".")[0]
            if x.isdigit() and int(x) not in got:
                got.append(int(x))
        return got
    amd = os.environ.get("HIP_VISIBLE_DEVICES"), os.environ.get("ROCR_VISIBLE_DEVICES")
    m = (os.environ.get("CUDA_VISIBLE_DEVICES") or "").replace(" ", "")
    if not any(amd):
        return _ids(m, table) if m else None
    # ROCm: ROCR_VISIBLE_DEVICES picks among the machine's GPUs first, HIP_VISIBLE_DEVICES (or, unset, CUDA_VISIBLE_
    # DEVICES) then among those, by their new numbers
    base = _ids(amd[1].replace(" ", ""), table) if amd[1] is not None else None
    sel = (amd[0] if amd[0] is not None else m).replace(" ", "")
    if not sel:
        return base
    if base is None:
        return _ids(sel, table)
    picked = []
    for x in sel.split(","):
        if x.isdigit():
            if int(x) < len(base):
                picked.append(base[int(x)])
        elif x:
            i = index_of_uuid(x, table)
            if i is not None and i in base:
                picked.append(i)
    return picked


def _ids(m: str, table) -> list[int]:
    """GPU numbers of a visible-devices value: numbers (up to a negative one, where CUDA stops) or UUIDs."""
    out = []
    for x in m.split(","):
        if x.lstrip("-").isdigit():
            if int(x) < 0:
                break
            out.append(int(x))
        elif x:
            i = index_of_uuid(x, table)
            if i is not None:
                out.append(i)
    return out


def slice_of(i: int, card_uuid: str, table: list[dict] | None = None) -> str | None:
    """The MIG UUID of this process's device i, which the backend reports as card_uuid (its card's, without "GPU-");
    None when nvidia-smi does not list such a slice."""
    rows = gpu_table() if table is None else table
    vis = visible_indices(rows)
    if vis and i < len(vis):
        row = next((r for r in rows if r["index"] == vis[i]), None)
        if row is not None and row.get("parent_uuid"):
            return row["uuid"]
    n = index_of_uuid(card_uuid, rows)
    row = next((r for r in rows if r["index"] == n), None)
    return row["uuid"] if row is not None and row.get("parent_uuid") else None


def is_slice(index: int, table: list[dict] | None = None) -> bool:
    return any(r["index"] == index and r.get("parent_uuid") for r in (gpu_table() if table is None else table))


def cuda_ids(gpus: list[int], table: list[dict] | None = None) -> str:
    """The CUDA_VISIBLE_DEVICES value for these GPU numbers: the numbers, or on a machine with MIG slices the UUIDs, the
    one form that says which slice of a card (the numbers are ours there: cards and slices count together)."""
    rows = gpu_table() if table is None else table
    if not any(r.get("parent_uuid") for r in rows):
        return ",".join(str(g) for g in gpus)
    return ",".join(uuid_of_index(g, rows) if any(r["index"] == g for r in rows) else str(g) for g in gpus)


def _process_info(pid: int) -> dict:
    d = dict(pid=pid, name="?", user="?")
    try:
        with open(f"/proc/{pid}/comm", encoding="utf-8") as f:
            d["name"] = f.read().strip()
        d["user"] = user_name(os.stat(f"/proc/{pid}").st_uid)
    except OSError:
        pass
    return d


# ---------------------------------------------------------------------------------------------- holds
_held_fds = set()                               # every descriptor of this module this process keeps


def _close_in_fork():
    """A forked child must not keep a slot alive after its parent has died (closing only: the flock is the parent's)."""
    for fd in list(_held_fds):
        try:
            os.close(fd)
        except OSError:
            pass
    _held_fds.clear()
    global _mod_lock, _table_lock, _fill_lock, _lease_lock, _turns, _held_local
    _mod_lock, _table_lock = threading.Lock(), threading.Lock()   # (another thread may have held them at the fork)
    _fill_lock, _lease_lock = threading.Lock(), threading.RLock()
    _turns = threading.Condition(_lease_lock)
    for h in _process_holds:                    # the parent's own holds: not the child's (their descriptors are closed
        h.fds = []                              # above, their numbers free for the child's files - a release here
    _process_holds.clear()                      # closed those), nor counted as held (held_here)
    _held_local = {}
    _term_depth[0] = 0
    for led in list(_ledgers.values()):         # the parent's tickets are not the child's: it must neither count them
        led._tickets = {}                       # as its own (_live_tickets) nor drop them (their fds are closed here,
        led._lock = threading.RLock()           # their numbers free for other files) - a Ledger kept in a variable too
    _ledgers.clear()
    _waits.clear()
    _exiting[0] = False


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_close_in_fork)


class Hold:
    """Slots held by this process, one per GPU. env() + fds go to the job's process (scheduler.start), or release()."""

    def __init__(self, led: "Ledger", key: str, gpus: list[int], uuids: list[str], fds: list[int], share: int):
        self.ledger, self.key, self.gpus, self.uuids, self.fds, self.share = led, key, gpus, uuids, fds, share
        self.pid = os.getpid()                   # (a forked child's copy of it owns none of its descriptors: _close)
        self.previous = None                     # (thread, device a process hold switched from, its set mark: put back)
        self.borrowers, self.pending = 0, False  # (inline jobs on it: Lease; released by its owner while they ran)
        self.turn_owner, self.turn_depth = None, 0    # (an exclusive hold: the job chain using it - Lease.token)

    def env(self) -> dict:
        return dict(CELERIS_GPU_HOLD_FDS=",".join(map(str, self.fds)), CELERIS_GPU_HELD="1",
                    CELERIS_GPU_SHARE=str(self.share), CELERIS_GPU_HOLD_DIR=self.ledger.dir)

    def _close(self):
        if os.getpid() != self.pid:              # a Hold of the parent, in a forked child: its descriptors were closed
            self.fds = []                        # at the fork (_close_in_fork) and their numbers may be the child's
            return                               # own files now - nothing to close (the flock is the parent's)
        for fd in self.fds:
            _held_fds.discard(fd)
            try:
                os.close(fd)
            except OSError:
                pass
        self.fds = []

    def handed_over(self, pid: int):
        """The job's process has its copies: its pid in the records, this process's copies closed."""
        try:
            with self.ledger._gate():
                for fd in self.fds:
                    _write(fd, dict(_read(fd), pid=pid, pid_start=proc_start(pid)))
        except (OSError, TimeoutError):
            pass                                 # (the job's process writes them too: adopt)
        self._close()

    release = _close


def adopt() -> list[int]:
    """In a job's process (first thing, scheduler.main): take over the descriptors the queue passed. Returns them."""
    raw = os.environ.pop("CELERIS_GPU_HOLD_FDS", None)
    d = os.environ.pop("CELERIS_GPU_HOLD_DIR", None)
    if not raw:
        return []
    fds = [int(x) for x in raw.split(",") if x]
    for fd in fds:
        os.set_inheritable(fd, False)            # subprocesses do not keep the slot; forked children: _close_in_fork
        _held_fds.add(fd)
    me = dict(pid=os.getpid(), pid_start=proc_start(os.getpid()))
    # under the gate, as the queue's handed_over and every look: a read between another writer's truncate and write
    # is {} and would be written back as the whole record (job, project, share gone)
    led = _ledgers.setdefault(d, Ledger(d)) if d and os.path.isdir(d) else ledger()
    try:
        gate = led._gate() if led is not None else contextlib.nullcontext()
        with gate:
            for fd in fds:
                _write(fd, dict(_read(fd), **me))
    except (OSError, TimeoutError):
        pass                                     # (the queue wrote the pid in handed_over)
    return fds


def held_by_job() -> bool:
    """This process runs under a hold its starter made (the queue's job process, or a process it started)."""
    return bool(os.environ.get("CELERIS_GPU_HELD"))


def project_key(root: str) -> str:
    return hashlib.sha1(os.path.abspath(str(root)).encode()).hexdigest()[:16]


def job_key(root: str, job_id: int) -> str:
    return f"{project_key(root)}_{int(job_id)}"


def _describe(rec: dict) -> str:
    """"project X job 012" for a holder or a ticket; another user's says whose."""
    who = rec.get("user")
    mine = who in (None, user_name())
    jid = rec.get("job_id")
    if isinstance(jid, int):
        what = f"project {rec.get('project') or '?'} job {jid:03d}"
    else:
        what = str(rec.get("job") or rec.get("label") or "a Celeris process")
    return what + ("" if mine else f" ({who})")


class Ledger:
    """The ledger in folder `dir` (ledger() makes one per folder and process). Thread-safe."""

    def __init__(self, dir: str):
        self.dir = dir
        self.gate_path = os.path.join(dir, "gate")
        self.machine_path = os.path.join(dir, "machine.json")
        self.grants_path = os.path.join(dir, "grants.json")
        self._lock = threading.RLock()
        self._tickets = {}                       # key -> descriptor (this process waits for that job)

    # ---- files
    def _gate(self):
        led = self

        class Gate:
            def __enter__(self):
                led._lock.acquire()
                try:                             # (the folder gone, no descriptor left: the thread lock goes back, or
                    self.fd = _open(led.gate_path)    # every other thread of the process waited for it for ever)
                except BaseException:
                    led._lock.release()
                    raise
                _held_fds.add(self.fd)
                t0 = time.monotonic()
                try:
                    while not _flock(self.fd, fcntl.LOCK_EX):
                        if time.monotonic() - t0 > GATE_WAIT_S:
                            raise TimeoutError(f"the GPU ledger's gate {led.gate_path} is held by a process that does "
                                               f"not let go: nothing is started until it does")
                        time.sleep(0.005)
                except BaseException:            # (also Ctrl-C in the wait: the thread lock and the descriptor go back)
                    self.__exit__()
                    raise
                return self

            def __exit__(self, *a):
                _held_fds.discard(self.fd)
                os.close(self.fd)
                led._lock.release()
        return Gate()

    def _slot_dir(self, uuid: str) -> str:
        return os.path.join(self.dir, "gpus", re.sub(r"[^\w.-]", "_", uuid))

    def _json(self, path: str) -> dict:
        try:
            fd = os.open(path, os.O_RDONLY | os.O_CLOEXEC)
        except OSError:
            return {}
        try:
            return _read(fd)
        finally:
            os.close(fd)

    def _put(self, path: str, d: dict):
        fd = _open(path)                         # written in place: another user cannot replace a file in this folder
        try:
            _write(fd, d)
        finally:
            os.close(fd)

    # ---- the machine's settings
    def settings(self) -> dict:
        """{jobs_per_gpu, exclude: [uuid], foreign_min_gb} (written under the gate: a reader that catches a write in
        progress reads again)."""
        for _ in range(3):
            try:
                with open(self.machine_path, encoding="utf-8") as f:
                    d = json.load(f)
                break
            except FileNotFoundError:
                d = {}
                break
            except (ValueError, OSError):
                d = {}
                time.sleep(0.01)
        return dict(jobs_per_gpu=max(1, min(MAX_SLOTS, int(d.get("jobs_per_gpu") or 1))),
                    exclude=[str(x) for x in d.get("exclude") or []],
                    foreign_min_gb=float(d.get("foreign_min_gb") or FOREIGN_MIN_GB))

    def set_settings(self, **values) -> dict:
        with self._gate():
            d = self.settings()
            d.update({k: v for k, v in values.items() if k in d and v is not None})
            d["jobs_per_gpu"] = max(1, min(MAX_SLOTS, int(d["jobs_per_gpu"])))
            self._put(self.machine_path, d)
        return self.settings()

    # ---- slots
    def uuids_held_by(self, keys: list[str]) -> list[str]:
        """The ledger names (UUIDs, or index-N) of the GPUs holding a slot of these job keys: how a job running now is
        found on a GPU table read later, whatever numbering its run_gpus were saved in."""
        keys = set(keys)
        try:
            names = sorted(os.listdir(os.path.join(self.dir, "gpus")))
        except OSError:
            return []
        with self._gate():
            return [n for n in names if any(str(h.get("key") or "") in keys for h in self._holders(n)[0])]

    def jobs_with_slots(self, root: str) -> set:
        """The job numbers of project `root` that hold a slot on any GPU (a queue's job, or an inline job's own hold)."""
        try:
            names = sorted(os.listdir(os.path.join(self.dir, "gpus")))
        except OSError:
            return set()
        with self._gate():
            return {int(h["job_id"]) for n in names for h in self._holders(n)[0]
                    if h.get("root") == root and isinstance(h.get("job_id"), int)}

    def held_by_me(self, uuids: list[str]) -> list[str]:
        """Those of uuids with a slot held by a process hold of this very process (its pid in the record, its key
        proc<pid>-...): released only by the code that took it - never while that code waits for more. (A slot the
        queue of this process claimed for a job is not counted: the job's end frees it.)"""
        me = os.getpid()
        pre = f"proc{me}-"
        with self._gate():
            return [u for u in uuids if any(_num(h.get("pid")) == me and str(h.get("key") or "").startswith(pre)
                                            for h in self._holders(u)[0])]

    def _holders(self, uuid: str) -> tuple[list[dict], list[int]]:
        """(the records of the held slots, the free slots) of a GPU. Under the gate: a look must not make a claim fail."""
        d = self._slot_dir(uuid)
        held, free = [], []
        for n in range(MAX_SLOTS):
            try:
                fd = os.open(os.path.join(d, f"slot-{n}"), os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                free.append(n)
                continue
            try:
                if _flock(fd, fcntl.LOCK_EX):
                    free.append(n)
                else:
                    held.append(dict(_read(fd), slot=n))
            finally:
                os.close(fd)
        return held, free

    def _foreign(self, row: dict | None, holders: list[dict], trees: set[int], min_gb: float) -> list[dict]:
        """Programs on the GPU that are not a holder's: compute processes with at least min_gb on it, or used memory no
        listed process accounts for (a container's, WSL's: nvidia-smi lists nothing) while no slot is held."""
        if not row:
            return []
        out = []
        for p in row["procs"]:
            if p["pid"] not in trees and p["mem_gb"] >= min_gb:
                info = _process_info(p["pid"])
                if info["name"] not in DESKTOP_PROGRAMS:
                    out.append(dict(info, mem_gb=round(p["mem_gb"], 1)))
        if row.get("used_gb") is not None and row.get("total_gb") and not holders:
            rest = row["used_gb"] - sum(p["mem_gb"] for p in row["procs"])
            # (under WSL nvidia-smi lists no process at all: the unlisted memory is Windows' own - its desktop and its
            # browsers, the Studio and the dashboard's viewers included - so it holds the card back only when what is left
            # is too little to share; a workstation's 8.6 GB of desktop sent Studio's fit to the CPU)
            free = row["total_gb"] - row["used_gb"]
            if rest >= max(UNLISTED_MIN_GB, UNLISTED_FRAC * row["total_gb"]) and not (_wsl() and free >= SHARE_MIN_FREE_GB):
                out.append(dict(pid=None, name="memory nvidia-smi lists no process for", user="", mem_gb=round(rest, 1)))
        return out

    def _trees(self, holders: list[dict]) -> set[int]:
        """The processes of the holders' process trees."""
        from .monitor import _children, proc_tree
        pids = {int(h["pid"]) for h in holders if h.get("pid")}
        if not pids:
            return set()
        kids, out = _children(), set()
        for p in pids:
            out.update(proc_tree(p, kids))
        return out

    # ---- tickets
    def _live_tickets(self, me: str | None = None) -> list[dict]:
        """Tickets whose process still waits and has renewed them lately. Under the gate. Long-dead ones are removed."""
        d = os.path.join(self.dir, "tickets")
        out, now, ns = [], time.time(), pid_namespace()     # (a pid is judged only in the namespace that wrote it)
        try:
            names = os.listdir(d)
        except OSError:
            return []
        for name in names:
            path = os.path.join(d, name)
            try:
                fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_CLOEXEC)
            except OSError:
                continue
            try:
                t = _read(fd)
                if name in self._tickets:        # this process's own (its shared lock would stand in the way)
                    alive = True
                else:                            # a flock someone holds, and the process that wrote it lives: a child
                    alive = not _flock(fd, fcntl.LOCK_EX) and (not ns or t.get("pid_ns") != ns or
                                                               proc_alive(t.get("pid"), t.get("pid_start")))
                    # (a child forked outside Python's fork hooks - a C library's fork - keeps the flock after its
                    # parent died: the reproduction kept 2 GPUs of 3 reserved for a SIGTERMed waiter)
                seen = _num(t.get("seen")) or 0.0     # (records anyone may write: never float() / int() on them)
                if not alive:
                    if name.startswith("proc") or now - seen > FORGET_TICKET_S:
                        # (a process hold's key names its process: nobody takes its place again; a queue's ticket
                        # waits an hour for a restarted dashboard)
                        try:
                            os.unlink(path)
                        except OSError:
                            pass                 # (another user's, in the sticky folder: it stays, passed over)
                    continue
                if t.get("key") and now - seen <= STALE_TICKET_S and name != me and _ticket_fields(t):
                    out.append(t)
            finally:
                os.close(fd)
        return out

    def _ticket(self, key: str, info: dict) -> dict:
        """This process waits for `key`: its ticket, renewed. A dead process's ticket of the same job keeps its place
        (a dashboard restarted). Under the gate."""
        path = os.path.join(self.dir, "tickets", key)
        fd = self._tickets.get(key)
        if fd is not None and os.fstat(fd).st_nlink == 0:     # (removed by someone: start again)
            self.drop_ticket(key)
            fd = None
        if fd is None:
            fd = _open(path)
            _held_fds.add(fd)                    # (at once: a fork from now on closes it in the child)
            self._tickets[key] = fd
            _flock(fd, fcntl.LOCK_SH)
        now = time.time()
        old = _read(fd)
        if not now - (_num(old.get("seen")) or 0.0) <= FORGET_TICKET_S:   # an old run's: a new place in the line
            old = {}
        t = dict(old, **info, key=key, t=_num(old.get("t")) or now, seen=now, pid=os.getpid(),
                 pid_start=proc_start(os.getpid()), pid_ns=pid_namespace(), user=user_name())
        _write(fd, t)
        return t

    def drop_ticket(self, key: str):
        """Stop waiting for `key`."""
        with self._lock:
            fd = self._tickets.pop(key, None)
            if fd is None:
                return
            _held_fds.discard(fd)
            os.close(fd)                         # (the file: for the next look, or another dashboard of this project)
            try:
                os.unlink(os.path.join(self.dir, "tickets", key))
            except OSError:
                pass

    def keep_tickets(self, prefix: str, keep) -> None:
        """Drop this process's tickets starting with prefix (a project's) but those in keep: jobs no longer waiting."""
        with self._lock:
            for k in [k for k in self._tickets if k.startswith(prefix) and k not in keep]:
                self.drop_ticket(k)

    @staticmethod
    def _rank(t: dict, grants: dict) -> tuple:
        return max(_num(t.get("t")) or 0.0, _num(grants.get(t.get("root") or t.get("key") or "")) or 0.0), str(t.get("key"))

    # ---- what a claim sees
    def _view(self, uuids: list[str], table: list[dict], settings: dict) -> dict:
        rows = {r["uuid"]: r for r in table}
        allh = {u: self._holders(u) for u in uuids}
        # GPUs named by the backend's UUIDs (no nvidia-smi): slots and exclusions an older Celeris (or a process that
        # could not tell its GPUs apart) made under "index-N" count where N names this GPU for sure; where it does not
        # (a UUID mask's places), any such slot held blocks every GPU until it ends
        loose = None
        named = None
        for u in uuids:
            if u not in rows and re.fullmatch(r"index-\d+", u):
                # a number no table row names (nvidia-smi and the backend did not answer this time): which card it is
                # cannot be told, so every slot held under a GPU's UUID counts here too - else a claim made while
                # nvidia-smi failed once took a card a job holds under its UUID
                if named is None:
                    named = [h for n in self._uuid_names() for h in self._holders(n)[0]]
                allh[u] = (allh[u][0] + named, allh[u][1])
            names, unsure = legacy_names(u, table)
            if unsure:
                if loose is None:
                    loose = [h for n in self._index_names() for h in self._holders(n)[0]]
                allh[u] = (allh[u][0] + loose, allh[u][1])
            for n in names:
                allh[u] = (allh[u][0] + self._holders(n)[0], allh[u][1])
        excl = set(settings["exclude"])
        trees = self._trees([h for u in allh for h in allh[u][0]]) if any((rows.get(u) or {}).get("procs") for u in uuids) else set()
        trees = trees | {os.getpid()}    # the claimant's own GPU memory is not another program's: a script that used
        view = {}                        # the GPU, then opened a Session (process_hold) waited for itself for ever
        for u in uuids:
            held, free = allh[u]
            lims = [int(_num(h.get("share")) or 1) for h in held]    # (a record being written, or spoilt: exclusive)
            one = bool((rows.get(u) or {}).get("exclusive"))         # (exclusive-process mode: one job, whatever the
            # limits say; a process there that holds no slot - a job started without the ledger, any small CUDA
            # program - takes the card as a job would, whatever its memory and busy_ok: a second one fails there)
            # (its own holders' process trees only: a process holding a slot on another GPU is a stranger here)
            procs = (rows.get(u) or {}).get("procs") or []
            other = False
            if one and procs:
                own = self._trees(held) | {os.getpid()}
                other = any(p["pid"] not in own for p in procs)
            view[u] = dict(uuid=u, index=index_of_uuid(u, table), holders=held, free=free, n=len(held) + int(other),
                           limit=1 if one else min(lims) if lims else MAX_SLOTS, exclusive=one,
                           excluded=u in excl or self._excluded_by_index(u, table, excl),
                           foreign=self._foreign(rows.get(u), held, trees, settings["foreign_min_gb"]),
                           kept=None, free_gb=(rows.get(u) or {}).get("free_gb"))
        return view

    def _uuid_names(self) -> list[str]:
        """The slot folders named by a GPU's UUID (not "index-N")."""
        try:
            return [n for n in os.listdir(os.path.join(self.dir, "gpus")) if not re.fullmatch(r"index-\d+", n)]
        except OSError:
            return []

    def _index_names(self) -> list[str]:
        try:
            return [n for n in os.listdir(os.path.join(self.dir, "gpus")) if re.fullmatch(r"index-\d+", n)]
        except OSError:
            return []

    @staticmethod
    def _excluded_by_index(u: str, table: list[dict], excl: set) -> bool:
        """An "index-N" exclusion (saved from the page while GPUs had no UUID) on the backend row numbered N: the
        page and the queue number GPUs alike."""
        row = next((r for r in table if r.get("uuid") == u), None)
        return bool(row is not None and row.get("backend") and f"index-{row['index']}" in excl)

    @staticmethod
    def _admits(v: dict, limit: int, busy_ok: bool) -> bool:
        """Slots and limits only: does a job with this limit fit on this GPU?"""
        if v["excluded"] or v["kept"] is not None or (v["foreign"] and not busy_ok):
            return False
        return v["n"] + 1 <= min(limit, v["limit"]) and bool(v["free"])

    def _give_way(self, view: dict, tickets: list[dict], rank: tuple, grants: dict) -> int:
        """Give the tickets ranked before `rank` what they would take, in order, on the view. Returns how many are
        ranked after it (they get room left for them: scheduler.place's others_waiting)."""
        later = 0
        for t in sorted(tickets, key=lambda x: self._rank(x, grants)):
            if self._rank(t, grants) > rank:
                later += 1
                continue
            limit, ok = int(t.get("limit") or 1), bool(t.get("busy_ok"))
            want = [u for u in (t.get("want") or []) if u in view]
            if t.get("want"):
                fit = [u for u in want if self._admits(view[u], limit, ok)]
                if len(fit) == len(t["want"]):
                    for u in fit:
                        self._take_on_view(view[u], t, limit)
                elif all(not view[u]["excluded"] and (ok or not view[u]["foreign"]) for u in want) \
                        and len(want) == len(t["want"]):
                    for u in fit:                # all or wait: what it can have now is kept until the rest frees up,
                        view[u]["kept"] = t      # unless another program blocks the rest (its end is not in sight)
            else:
                fit = [u for u in (t.get("pool") or []) if u in view and self._admits(view[u], limit, ok)]
                if fit:
                    self._take_on_view(view[min(fit, key=lambda u: view[u]["n"])], t, limit)
        return later

    @staticmethod
    def _take_on_view(v: dict, t: dict, limit: int):
        v["n"] += 1
        v["limit"] = min(v["limit"], limit)
        if v["free"]:
            v["free"] = v["free"][1:]
        if not v["free"] or v["n"] >= v["limit"]:
            v["kept"] = t

    def _why(self, view: dict, uuids: list[str], limit: int, busy_ok: bool) -> str:
        """What the GPUs wait for, one clause per GPU: "GPU 2: project X job 012, {t:1762...}" ({t:...}: a time; the
        page and format_wait turn it into "1 h")."""
        out = []
        for u in uuids:
            v = view.get(u)
            if v is None:
                continue
            g = "GPU " + (str(v["index"]) if v["index"] is not None else u)
            if v["excluded"]:
                out.append(f"{g}: left out on this machine")
            elif v["foreign"] and not busy_ok:
                f = v["foreign"][0]
                who = f" of {f['user']}" if f.get("user") and f["user"] != "?" else ""
                out.append(f"{g}: another program in use ({f['name']}{who}, {f['mem_gb']:.0f} GB)")
            elif v["kept"] is not None:
                out.append(f"{g}: kept for {_describe(v['kept'])}, waiting longer")
            elif v["holders"]:
                h = sorted(v["holders"], key=lambda x: _num(x.get("since")) or 0.0)
                when = f", {{t:{_num(h[0].get('since')) or time.time():.0f}}}"
                more = f" and {len(h) - 1} more" if len(h) > 1 else ""
                one = " (exclusive-process mode: one job at a time)" if v.get("exclusive") else ""
                out.append(f"{g}: {_describe(h[0])}{more}{when}{one}")
            elif v.get("exclusive") and v["n"]:
                out.append(f"{g}: a program that holds no slot uses it (exclusive-process mode: one process at a time)")
            elif (v.get("free_gb") or 99.0) < SHARE_MIN_FREE_GB:
                out.append(f"{g}: {v['free_gb']:.1f} GB free")
        return "; ".join(out)

    # ---- the claim
    def claim(self, key: str, info: dict, pool: list[int], choose, limit: int, want: list[int] | None = None,
              busy_ok: bool = False, ticket: bool = True, force: list[int] | None = None,
              table: list[dict] | None = None) -> "tuple[Hold | None, str]":
        """Slots for one job, all of them or none: (Hold, "") or (None, what it waits for).
        pool: the GPUs (nvidia-smi numbers) this queue may use; want: the ones the job asks for, None any of the pool.
        choose(use, free_gb, later): the GPUs to take, or None (scheduler.place): use = {GPU: jobs} of the GPUs it may
        use (a GPU it fits on holds its job count, one without room `limit`), later = tickets ranked after this job.
        ticket: on a refusal the job takes its place in the line. force: these GPUs whatever their slots say (a streaming
        Class2D beside its extraction). No other program's memory is touched here: the sample comes first, the gate
        is held for file operations only."""
        table = claim_table() if table is None else table
        uuid = lambda g: uuid_of_index(g, table)     # noqa: E731
        by_index = {g: uuid(g) for g in sorted(set(pool) | set(want or []) | set(force or []))}
        limit = max(1, min(MAX_SLOTS, int(limit)))
        with self._gate():
            settings = self.settings()
            uuids = list(by_index.values())
            tickets = self._live_tickets(me=key) if force is None else []
            seen = {u for t in tickets for u in (t.get("want") or t.get("pool") or [])}      # (a ticket's other GPUs too)
            view = self._view(list(dict.fromkeys(uuids + sorted(seen))), table, settings)
            if info.get("job_id") is not None and any(h.get("job_id") == info["job_id"] and h.get("root") == info.get("root")
                                                      for v in view.values() for h in v["holders"]):
                return None, "it already holds its GPU"       # another queue of this project has just started it
            if force is not None:
                got = list(force)
                busy = [g for g in got if view[by_index[g]].get("exclusive") and view[by_index[g]]["n"]]
                if busy:                         # (a second process there fails "busy or unavailable": it waits)
                    return None, self._why(view, [by_index[g] for g in busy], 1, busy_ok)
            else:
                grants = self._json(self.grants_path)
                mine = dict(t=float((_read(self._tickets[key]) if key in self._tickets else {}).get("t") or time.time()),
                            key=key, root=info.get("root") or key)
                rank = self._rank(mine, grants)
                later = self._give_way(view, tickets, rank, grants)
                use, free_gb = {}, {}
                for g, u in by_index.items():
                    v = view[u]
                    free_gb[g] = v["free_gb"] if v["free_gb"] is not None else 99.0
                    if v["excluded"] or v["kept"] is not None or (v["foreign"] and not busy_ok):
                        continue                 # not to be had: scheduler.place does not see it
                    crowded = v["foreign"] and free_gb[g] < SHARE_MIN_FREE_GB     # beside a program: as beside a job
                    use[g] = v["n"] if self._admits(v, limit, busy_ok) and not crowded else max(v["n"], limit)
                got = choose(use, free_gb, later)
            if got:
                fds = []
                try:
                    # GPUs in exclusive-process mode are the job's alone: their whole memory (share 1), and no other
                    # job joins them (_view); with a shared one among them the share is that one's (one per process)
                    share = 1 if all(view[by_index[g]].get("exclusive") for g in got) else limit
                    rec = dict(info, user=user_name(), pid=os.getpid(), pid_start=proc_start(os.getpid()),
                               since=time.time(), share=share, key=key)
                    for g in got:
                        v = view[by_index[g]]
                        fd = self._take_slot(by_index[g], v["free"], dict(rec, gpu=g))
                        if fd is None:
                            raise OSError("no free slot")
                        fds.append(fd)
                except OSError:                  # (cannot happen under the gate unless a process ignores it)
                    for fd in fds:
                        _held_fds.discard(fd)
                        os.close(fd)
                    got = None
                except BaseException:            # (an interruption: every slot taken so far given back, then raised -
                    for fd in fds:               # the first GPU's stayed locked by a Hold nobody had)
                        _held_fds.discard(fd)
                        os.close(fd)
                    raise
            if not got:
                who = [by_index[g] for g in (want if want is not None else pool) if g in by_index]
                why = self._why(view, who, limit, busy_ok)
                if ticket:
                    self._ticket(key, dict(info, limit=limit, busy_ok=busy_ok, why=why,
                                           want=[by_index[g] for g in want] if want else None,
                                           pool=[by_index[g] for g in pool if g in by_index]))
                return None, why
            try:                                 # (the slots are taken: whatever fails from here gives them back -
                self.drop_ticket(key)            # a Hold nobody has kept them locked until the process ended)
                if force is None and info.get("root"):
                    grants[info["root"]] = time.time()
                    old = time.time() - 7 * 86400
                    try:                         # (a rank for the next claims only: a full disk does not refuse this)
                        self._put(self.grants_path, {k: v for k, v in grants.items() if float(v) > old})
                    except OSError:
                        pass
                return Hold(self, key, list(got), [by_index[g] for g in got], fds, share), ""
            except BaseException:
                for fd in fds:
                    _held_fds.discard(fd)
                    os.close(fd)
                raise

    def _take_slot(self, uuid: str, free: list[int], rec: dict) -> int | None:
        d = self._slot_dir(uuid)
        _mkdir(d)
        for n in free:
            fd = _open(os.path.join(d, f"slot-{n}"))
            _held_fds.add(fd)                    # (before the flock: a fork from now on closes it in the child)
            if _flock(fd, fcntl.LOCK_EX):
                try:
                    _write(fd, rec)
                except BaseException:            # (its record not written: the slot given back, not kept locked)
                    _held_fds.discard(fd)
                    os.close(fd)
                    raise
                return fd
            _held_fds.discard(fd)
            os.close(fd)
        return None

    # ---- a look, for the pages
    def snapshot(self, table: list[dict] | None = None, indices: list[int] | None = None) -> dict:
        """{dir, jobs_per_gpu, foreign_min_gb, gpus: [{index, name, excluded, used, limit, holders, foreign, free_gb,
        total_gb}], waiting: [{job, project, user, since, why}]}. UUIDs stay here: the pages speak of GPU numbers."""
        table = claim_table() if table is None else table      # (the names claims use: no nvidia-smi, the UUIDs)
        idx = sorted({r["index"] for r in table} | set(indices or []))
        with self._gate():
            settings = self.settings()
            uuids = {g: uuid_of_index(g, table) for g in idx}
            view = self._view(list(uuids.values()), table, settings)
            tickets = self._live_tickets()
        rows = {r["index"]: r for r in table}
        gpus = []
        for g in idx:
            v, r = view[uuids[g]], rows.get(g, {})
            gpus.append(dict(index=g, name=r.get("name") or f"GPU {g}", excluded=v["excluded"], used=v["n"],
                             limit=v["limit"] if v["holders"] or v.get("exclusive") else settings["jobs_per_gpu"],
                             exclusive=bool(v.get("exclusive")), foreign=v["foreign"],
                             free_gb=r.get("free_gb"), total_gb=r.get("total_gb"),
                             holders=[dict(job=h.get("job"), job_id=h.get("job_id"), project=h.get("project"),
                                           user=h.get("user"), pid=h.get("pid"), since=h.get("since"),
                                           share=h.get("share"), what=_describe(h), slot=h.get("slot"))
                                      for h in v["holders"]]))
        return dict(dir=self.dir, jobs_per_gpu=settings["jobs_per_gpu"], foreign_min_gb=settings["foreign_min_gb"],
                    gpus=gpus, waiting=[dict(job=t.get("job"), project=t.get("project"), user=t.get("user"),
                                             since=t.get("t"), why=t.get("why") or "", what=_describe(t))
                                        for t in sorted(tickets, key=lambda x: float(x.get("t") or 0))])


# ---------------------------------------------------------------------------------------------- text
def _ago(s: float) -> str:
    return f"{s:.0f} s" if s < 90 else f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def format_wait(why: str) -> str:
    """A reason with its {t:...} times as durations: "GPU 2: project X job 012, 1.0 h"."""
    return re.sub(r"\{t:(\d+)\}", lambda m: _ago(max(0.0, time.time() - float(m.group(1)))), why or "")


# ---------------------------------------------------------------------------------------------- a process's own hold
_process_holds = []                             # holds this process made for itself (CLI, Session, inline jobs)
_seq = iter(range(1 << 30))
_waits = {}                                     # key -> Ledger: the process holds this process waits for now
_ENDING = tuple(getattr(signal, n) for n in ("SIGTERM", "SIGHUP") if hasattr(signal, n))
_term_depth = [0]                               # (process_hold calls in the main thread waiting under _on_term)


def _drop_waits():
    """This process stops waiting: its process holds' tickets go (a queue's tickets stay: a restarted dashboard keeps
    their place). Liveness never depends on the file (flock + process), this only tidies the folder."""
    for key, led in list(_waits.items()):
        _waits.pop(key, None)
        try:
            led.drop_ticket(key)
        except OSError:
            pass


atexit.register(_drop_waits)
_exiting = [False]                              # threading's exit hooks have run: the program is ending


def _mark_exiting():
    _exiting[0] = True


def _watch_exit():
    """The program's end must reach a wait in another thread: threading runs its exit hooks, newest first, before it
    joins the non-daemon threads - a ThreadPoolExecutor's hook joins its workers there, while the main thread still
    counts as alive - so this one is made the newest (again) when a wait starts."""
    hooks = getattr(threading, "_threading_atexits", None)
    reg = getattr(threading, "_register_atexit", None)
    if reg is None or (hooks and getattr(hooks[-1], "func", hooks[-1]) is _mark_exiting):    # (kept as a partial)
        return
    try:
        reg(_mark_exiting)
    except RuntimeError:                         # (already shutting down)
        _exiting[0] = True


def _ending() -> bool:
    # (_SHUTTING_DOWN: set before the hooks run - a hook registered just too late for them is not needed)
    return _exiting[0] or getattr(threading, "_SHUTTING_DOWN", False) or not threading.main_thread().is_alive()


def _on_term(signum, frame):
    """SIGTERM / SIGHUP while process_hold waits in the main thread and nothing else handles them: the ticket files go,
    then the signal does what it did before (the default: the process ends by it, the kernel closes the descriptors).
    No lock is taken here: another thread may hold the ledger's while it waits for this one."""
    for key, led in list(_waits.items()):
        try:
            os.unlink(os.path.join(led.dir, "tickets", key))
        except OSError:
            pass
    for s in _ENDING:
        if signal.getsignal(s) is _on_term:
            signal.signal(s, signal.SIG_DFL)
    os.kill(os.getpid(), signum)


@contextlib.contextmanager
def _tidy_on_term():
    """While a process hold waits in the main thread: a SIGTERM / SIGHUP left at its default first drops the ticket.
    A handler of the program's own is left alone (its own exit runs process_hold's finally)."""
    mine = []
    if threading.current_thread() is threading.main_thread():
        for s in _ENDING:
            try:
                if signal.getsignal(s) in (signal.SIG_DFL, _on_term):
                    signal.signal(s, _on_term)
                    mine.append(s)
            except (ValueError, OSError):        # (not the main interpreter)
                pass
    _term_depth[0] += bool(mine)
    try:
        yield
    finally:
        if mine:
            _term_depth[0] -= 1
            if _term_depth[0] <= 0:
                for s in mine:
                    if signal.getsignal(s) is _on_term:
                        signal.signal(s, signal.SIG_DFL)


def _covered(uuids: list[str]) -> bool:
    return bool(uuids) and set(uuids) <= set(held_here())


def held_here() -> list[str]:
    """The GPUs (nvidia-smi UUIDs) this process holds by its own process holds (a script's eval_gpu.held_gpu, the CLI,
    a Session, an inline job)."""
    return list(dict.fromkeys(u for h in _process_holds if h.fds for u in h.uuids))


def held_numbers() -> list[int]:
    """held_here's GPUs by their nvidia-smi numbers."""
    return list(dict.fromkeys(g for h in _process_holds if h.fds for g in h.gpus))


_held_local: dict = {}                          # held_local's answer per set of holds (gpu.default asks it often)


def held_local() -> list[int]:
    """held_here's GPUs by this process's own indices (CUDA_VISIBLE_DEVICES / the queue's map may renumber them), the
    visible ones only; [] when it holds none (gpu.held)."""
    global _held_local
    nums = set(held_numbers())
    if not nums:
        return []
    key = (tuple(sorted(nums)),) + tuple(os.environ.get(k, "") for k in _VISIBILITY)    # (what this process sees)
    got = _held_local.get(key)
    if got is None:
        got = _held_local_of(nums)
        _held_local = {key: got}                # (swapped, not cleared: another thread may be reading it)
    return list(got)


_VISIBILITY = ("CELERIS_GPU_MAP", "CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")


def _held_local_of(nums: set) -> list[int]:
    from . import gpu
    table = gpu_table()
    vis = visible_indices(table)
    out = []
    for i in range(gpu.count()):
        u = gpu.uuid(i) or uuid_of_index(vis[i] if vis and i < len(vis) else i, table)
        if number_of(u, table) in nums:
            out.append(i)
    return out


def process_hold(uuids: list[str] | None = None, candidates: list[str] | None = None, count: int | None = 1,
                 label: str = "", info: dict | None = None, log=print, timeout: float | None = None,
                 limit: int | None = None, busy_ok: bool = False, turn=None) -> Hold | None:
    """This process takes slots for itself and waits for them, saying what it waits for (the CLI, a Session, an inline
    job): `uuids` all of them, or from `candidates` the first `count` that fit (count None: every one that fits, at
    least one). None when no hold is needed: the ledger is off, this process runs under a hold, it already has them;
    or when its GPUs have no number in the ledger (said in the log; a GPU nvidia-smi does not list gets one from
    number_of where it can). GpuBusy after timeout (default process_wait_s). turn: a job chain token (Lease.token) whose
    turn an exclusive new hold is from the moment it exists (no other job of this process borrows it first)."""
    led = ledger()
    if led is None or held_by_job():
        return None
    smi = gpu_table(0.0)
    table = claim_table(smi)                       # (no nvidia-smi: the backend's UUIDs, as the queue's claims)
    idx = {u: number_of(u, table) for u in (uuids or candidates or [])}
    unknown = [u for u, v in idx.items() if v is None]
    if unknown:                                    # (a UUID nvidia-smi does not list, nor is it a GPU of this process)
        if smi:
            raise ValueError(f"unknown GPU: {unknown}")
        log(f"[gpu] no GPU lock taken: no GPU numbers for {unknown}")    # (rather than stop the run)
        return None
    if any(v < 0 for v in idx.values()):           # this process's GPU, but nvidia-smi lists other cards: no number
        log("[gpu] no GPU lock taken: nvidia-smi does not list this process's GPU (" +
            ", ".join(u for u, v in idx.items() if v < 0) + ")")
        return None
    canon = lambda u: uuid_of_index(idx[u], table)          # noqa: E731 - the backend's spelling -> nvidia-smi's
    asked = [canon(u) for u in uuids or []]
    offered, enough = {canon(u) for u in candidates or []}, count or 1

    def covered_now() -> bool:                   # (also after a refusal: another thread of this process may have
        return _covered(asked) or bool(candidates) and len(set(held_here()) & offered) >= enough   # taken them)
    if covered_now():
        return None
    have = set(held_here())
    mine = have & offered
    if uuids:                                      # the ones it holds already are not asked for again: a request for its
        uuids = [u for u in uuids if canon(u) not in have]     # own GPU and another waited on itself for ever, every
                                                   # other GPU of the machine kept for it (seen on a workstation)
    if candidates and mine:                        # the same for candidates: the ones held count towards `count`
        candidates = [u for u in candidates if canon(u) not in have]
        count = None if count is None else count - len(mine)
    pool = [idx[u] for u in (uuids or candidates)]
    want = pool if uuids else None
    # clamped as claim does: above MAX_SLOTS, choose saw room on a GPU claim had marked full (an exclusive job's)
    lim = max(1, min(MAX_SLOTS, int(limit or led.settings()["jobs_per_gpu"])))
    key = f"proc{os.getpid()}-{proc_start(os.getpid())}-{next(_seq)}"
    meta = dict(info or {}, label=label or (info or {}).get("label") or f"{user_name()}'s process {os.getpid()}",
                root=(info or {}).get("root"))

    def choose(use, free_gb, later):
        def room(g):
            n = use.get(g)
            return n is not None and (n == 0 or (n < lim and free_gb.get(g, 99.0) >= SHARE_MIN_FREE_GB))
        if want is not None:
            return list(want) if all(room(g) for g in want) else None
        fit = [g for g in pool if room(g)]
        return (fit if count is None else fit[:count] if len(fit) >= count else None) or None

    timeout = process_wait_s if timeout is None else timeout
    t0, said, last = time.monotonic(), "", 0.0
    _waits[key] = led
    _watch_exit()
    term = _tidy_on_term()                         # (a SIGTERM: the ticket goes, then the signal does what it did)
    term.__enter__()
    try:                                           # however the wait ends (Ctrl-C, an error), its ticket goes with it
        while True:
            if _ending():
                # the program is ending (its main thread is done: a SIGTERM handler's sys.exit, the end of a script)
                # and waits for this thread: waiting on for ever kept the process - and its ticket, with the GPUs it
                # reserves - alive after its stop
                raise GpuBusy("the process is ending: it stopped waiting for a GPU")
            # (numbers from a backend table stay that table's: nvidia-smi answering meanwhile numbers the cards in
            # another order; nvidia-smi's own table is read again, as ever, for what runs on the GPUs)
            now = table if not smi and table else gpu_table()
            hold, why = led.claim(key, meta, pool, choose, lim, want=want, busy_ok=busy_ok, table=now)
            if hold is not None:
                if said:
                    log(f"[gpu] got GPU {','.join(map(str, hold.gpus))} after {_ago(time.monotonic() - t0)}")
                with _lease_lock:                  # (its job's turn before anyone can borrow it)
                    if turn is not None:
                        _reserve(hold, turn)
                    _process_holds.append(hold)
                os.environ["CELERIS_GPU_SHARE"] = str(hold.share)
                hold.previous = _current_held()
                return hold
            if covered_now():                      # another thread of this process took them meanwhile: its hold
                return None                        # covers this request (own_hold borrows it), no GpuBusy below
            text = format_wait(why) or "no GPU"
            held_now = sorted(held_numbers())      # (after every refusal: another thread may have taken one meanwhile)
            if held_now:                           # more GPUs while holding some: waiting could wait for a job that
                raise GpuBusy(                     # waits for these (an older all-or-wait ticket keeps the others)
                    f"this process holds GPU {', '.join(map(str, held_now))} and asked for more, which are not free: "
                    f"{text} (it does not wait while holding GPUs: release them first, or run on those)")
            if want is not None and not said:      # (its first refusal) a GPU this very process fills outside its holds
                self_ = led.held_by_me([canon(u) for u in uuids])     # (a claim of its own queue): never granted while
                if self_:                                              # it lives - said at once, nothing kept waiting
                    raise GpuBusy(f"GPU {', '.join(str(idx[u]) for u in uuids if canon(u) in self_)} is held by this "
                                  f"process itself (pid {os.getpid()}): a request for it beside other GPUs can never be "
                                  f"granted ({text})")
            now = time.monotonic()
            if timeout is not None and now - t0 >= timeout:
                raise GpuBusy(f"no free slot after {timeout:.0f} s: {text} (other jobs hold the GPU; "
                              f"CELERIS_GPU_LOCKS=off runs without locks)")
            if why != said or now - last >= 60.0:
                log(f"[gpu] waiting for a GPU slot: {text}")
                said, last = why, now
            time.sleep(min(2.0, 0.5 + (now - t0) / 30))
    finally:
        _waits.pop(key, None)
        led.drop_ticket(key)                       # (a granted claim has dropped it already)
        term.__exit__(None, None, None)


def _current_held():
    """This thread's current device one this process holds (the first) when it is not: "cuda" in every helper and
    Triton's launches go to a held GPU (gpu.default)."""
    from . import gpu
    h = held_local()
    if h and gpu.available():
        cur = gpu._current()
        if cur not in h:
            before = bool(getattr(gpu._CHOSEN, "set", False))     # (its own set_device mark, not a use() context's)
            gpu.set_device(gpu.device(h[0]))
            return threading.get_ident(), cur, before   # (put back on release, on this thread: release_process_holds)
    return None


class Lease:
    """A job's use of GPUs in this process (scheduler.own_hold): holds it borrows from the process (a script's held_gpu)
    and slots it took for itself (own). Until release_process_holds(lease) the borrowed holds outlive their owner's
    release - the job still runs on their GPUs - and an exclusive hold (share 1) serves one job chain at a time
    (token: the job, its nested inline jobs and its GPU workers - `chain`)."""

    def __init__(self, holds: list, own: list | None = None, token=None):
        self.holds, self.own = list(holds), list(own or [])
        self.token = token if token is not None else _token()
        self.turns: list = []                   # (the exclusive holds whose turn this lease has)
        self.gpus: list = []
        self._gpus()

    def _gpus(self):
        self.gpus = sorted({g for h in self.holds + self.own for g in h.gpus})

    def absorb(self, other: "Lease"):
        """other's holds, slots and turns become this lease's (one lease gives everything back at the job's end)."""
        self.holds += other.holds
        self.own += other.own
        self.turns += other.turns
        other.holds, other.own, other.turns = [], [], []
        self._gpus()


class _Chain:
    """A job chain's token: one inline job (and what it runs in this process: nested inline jobs, GPU workers)."""


_CHAIN = threading.local()
_lease_lock = threading.RLock()                 # borrowing, giving back and the owner's release: one step each
_turns = threading.Condition(_lease_lock)       # (a turn given back: the waiting borrows look again)


def current_chain():
    """The job chain this thread works for (None: none)."""
    return getattr(_CHAIN, "tok", None)


def new_chain() -> _Chain:
    return _Chain()


@contextlib.contextmanager
def chain(tok):
    """with chain(tok): this thread works for job chain tok (a GPU worker of the job: abinitio.on_devices,
    multigpu.map_devices) - its borrows of the job's exclusive holds are the job's own, not another job's."""
    prev = getattr(_CHAIN, "tok", None)
    _CHAIN.tok = tok
    try:
        yield
    finally:
        _CHAIN.tok = prev


def work_for(tok):
    """A worker thread of its own (it ends with its work): from now on it works for job chain tok (None: none)."""
    _CHAIN.tok = tok


def _token():
    t = current_chain()
    return t if t is not None else ("thread", threading.get_ident())


def _reserve(h, tok) -> bool:
    """(under _lease_lock) an exclusive hold's turn for tok; False when another chain has it."""
    if h.share > 1:
        return True
    if h.turn_owner not in (None, tok):
        return False
    h.turn_owner, h.turn_depth = tok, h.turn_depth + 1
    return True


def borrow(gpus: list[int] | None = None, log=print, token=None, timeout: float | None = None) -> Lease | None:
    """A lease on this process's open holds (those covering `gpus`, nvidia-smi numbers; None: all of them) for job
    chain `token` (default: this thread's chain, else this thread); None when there is none. Waits for an exclusive
    hold another chain uses - unless this chain already has turns (a nested request: it would wait keeping them, and
    the other may wait for these): GpuBusy. timeout (default process_wait_s): GpuBusy after it."""
    tok = token if token is not None else _token()
    timeout = process_wait_s if timeout is None else timeout
    t0, said = time.monotonic(), False
    with _turns:                                # (selection, references and turns in one step: no release between)
        while True:
            holds = [h for h in _process_holds if h.fds and (gpus is None or set(h.gpus) & set(gpus))]
            if not holds:
                return None
            busy = [h for h in holds if h.share <= 1 and h.turn_owner not in (None, tok)]
            if not busy:
                lease = Lease(holds, token=tok)
                for h in holds:
                    h.borrowers += 1
                    if h.share <= 1:
                        _reserve(h, tok)
                        lease.turns.append(h)
                return lease
            have = [h for h in _process_holds if h.fds and h.turn_owner == tok]
            gb = ", ".join(str(g) for h in busy for g in h.gpus)
            if have:
                raise GpuBusy(f"GPU {gb} is used by another job of this process while this one has GPU "
                              f"{', '.join(str(g) for h in have for g in h.gpus)}: a nested request would wait keeping "
                              f"them (each job waiting for the other's)")
            if timeout is not None and time.monotonic() - t0 >= timeout:
                raise GpuBusy(f"GPU {gb}: another job of this process used it for {timeout:.0f} s")
            if not said:
                log(f"[gpu] waiting for GPU {gb}: another job of this process uses it")
                said = True
            _turns.wait(1.0 if timeout is None else max(0.01, min(1.0, timeout - (time.monotonic() - t0))))


def release_process_holds(hold: "Hold | Lease | None" = None):
    """Release one hold this process made for itself, or all of them; a Lease: its borrowing ends (a hold its owner
    released meanwhile goes with the last borrower), its turns are given back and the slots it took for itself are
    released. A hold an inline job still borrows is released when that job ends."""
    with _turns:
        if isinstance(hold, Lease):
            for h in hold.turns:
                h.turn_depth -= 1
                if h.turn_depth <= 0:
                    h.turn_owner, h.turn_depth = None, 0
            hold.turns = []
            for h in hold.holds:
                h.borrowers -= 1
                if h.borrowers <= 0 and h.pending:
                    _release_hold(h)
            hold.holds = []
            own, hold.own = hold.own, []
            for h in own:
                release_process_holds(h)
        else:
            for h in ([hold] if hold is not None else list(reversed(_process_holds))):
                if h.borrowers > 0:              # a job runs on it: released when that job ends (Lease)
                    h.pending = True
                    continue
                _release_hold(h)
        _share_env()
        _turns.notify_all()


def _release_hold(h):
    h.release()
    if h in _process_holds:
        _process_holds.remove(h)
    prev, h.previous = getattr(h, "previous", None), None
    if prev is not None and prev[1] is not None and prev[0] == threading.get_ident():
        from . import gpu                         # the caller's device before this hold made its GPU current: put back
        gpu._backend_set_device(gpu.device(prev[1]))     # on the thread that took the hold (another thread's device is
        gpu._CHOSEN.set = prev[2]                         # its own business)


def _share_env():
    if not _process_holds:
        os.environ.pop("CELERIS_GPU_SHARE", None)
