# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Scratch disk: a cache of particle stack files on a fast local disk (as RELION's --scratch_dir).

Particle stacks on a network or a slow filesystem (NFS / Lustre on a cluster, a Windows drive under WSL: 9p,
110-240 MB/s) are copied whole to a local directory the first time a job reads them and read from there afterwards,
by every job and project on the machine.

Configuration (`config`): CELERIS_SCRATCH = the directory (set but empty: off), CELERIS_SCRATCH_GB = the quota (0 or
unset: the disk's free space less a reserve).
Without them, the project's own setting (project.json "scratch": {dir, gb}) applies, else the user's setting for every
project on this machine (the local lane in ~/.config/celeris/lanes.yaml, `local: {scratch, scratch_gb}`); both are set
on the dashboard's Project -> Compute & storage page (`set_setting`). A cluster lane exports the variables in its
submit script (an empty CELERIS_SCRATCH when the lane has no scratch folder), so the node's own disk is used there and
never this machine's settings. Per job, the
setting `scratch` = auto (copy when the stacks are on another filesystem than the scratch directory) / on (copy even
from the same filesystem) / off.

Layout: <dir>/celeris-<uid>/files/<key>_<name> with key = hash of (real path, size, mtime): a changed source gets a
new key and is never served stale (the old copy ages out). A copy is written to <key>_<name>.part, which its copier
keeps locked (flock) while it writes, its disk space reserved first (posix_fallocate: a full disk fails before any data
is copied), checked against the source (size, first and last bytes, source unchanged during the copy) and renamed into
place. Least recently used files are evicted to stay under the quota, never a file a live job holds: every process
lists the keys it uses in its own lease file (leases/<owner>.lease), which it keeps locked while it lives, so a crashed
job's leases and partial copies are recognised (no lock) and removed. One lock file serialises leases and evictions of
all processes on the node. Any failure (directory missing or unwritable, disk or quota full, an error while copying)
reads the original instead, logged once; scratch never fails a job.

Readers: sources._StackReader (every particle source: RELION, cryoSPARC, plain stacks, project jobs; the engine's
streaming loader, 3D jobs) stages its files per reading pass (`stage`: the reader threads copy the files in the order
they read them, so reading starts with the first copy, not after the last); other readers of particle stacks call
`local_path`.
"""
from __future__ import annotations

import errno
import glob
import hashlib
import json
import os
import re
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from . import pathmap

try:
    import fcntl
except ImportError:                     # (not POSIX: scratch is off)
    fcntl = None

ENV_DIR = ("CELERIS_SCRATCH",)
ENV_GB = ("CELERIS_SCRATCH_GB",)
MODES = ("auto", "on", "off")
COPY_STREAMS = 8            # files copied at once by one reading pass (9p: 4 streams 385 MB/s, 8: 536; the reader has 8)
BLOCK = 4 << 20             # copy block (bytes)
COPY_STRIPES = 8            # threads per file. A cluster, BeeGFS -> a node's disk, 1 GB stacks, Cache.copy, serial 16 MB vs
                            # this: one file at a time 667 / 756 -> 981 / 856 MB/s, 8 files at once 1111 -> 1721 MB/s.
                            # That is until the page cache takes it: with sync 73 - 92 -> 107 - 116 MB/s, the node's
                            # hard disk being the limit (a 1 GbE NAS: no change, 110 MB/s, the link's)
COPY_READS = 32             # blocks being read at once in the process (COPY_STREAMS files x COPY_STRIPES threads)
_READS = threading.BoundedSemaphore(COPY_READS)
RESERVE_FRAC, RESERVE_MAX = 0.05, 10e9      # left free on the scratch disk: 5 % of it, at most 10 GB


def room(path: str) -> float:
    """Bytes a writer may still put on path's disk under the scratch cache's rule: its free space less the reserve
    (RESERVE_FRAC of the disk, at most RESERVE_MAX); unknown: no limit. (shutil.disk_usage: also on Windows.)"""
    import shutil
    d = path
    while d and not os.path.exists(d):
        d = os.path.dirname(d)
    try:
        u = shutil.disk_usage(d or ".")
    except (OSError, AttributeError, ValueError):
        return float("inf")
    return float(u.free - min(RESERVE_MAX, RESERVE_FRAC * u.total))


class NoRoom(ValueError):
    """Not enough disk space for a write (one plain sentence with the size needed)."""


_PROMISED: dict = {}                    # disk (st_dev) -> bytes promised to writes of this process still running
_PROMISE_LOCK = threading.Lock()


def _device(path: str):
    d = path
    while d and not os.path.exists(d):
        d = os.path.dirname(d)
    try:
        return os.stat(d or ".").st_dev
    except OSError:
        return None


@contextmanager
def promise(path: str, nbytes: float, what: str, fix: str = ""):
    """Hold room for a write of nbytes under path while it runs: NoRoom (one sentence with the size needed, then fix)
    when room(path) less what other writes of this process were promised on that disk is smaller - so the workers of
    one job (one tilt series per GPU) cannot together write past the disk's reserve. A job writing its results without
    it stops only when the disk is full (other jobs and programs on that disk then fail too)."""
    nbytes = max(0.0, float(nbytes))
    key = _device(path)
    with _PROMISE_LOCK:
        free = room(path) - _PROMISED.get(key, 0.0)
        if nbytes > free:
            raise NoRoom(f"Not enough disk space for {what}: {nbytes / 1e9:.2f} GB are needed and "
                         f"{max(free, 0.0) / 1e9:.2f} GB is free beyond the disk's reserve"
                         + (f"; {fix}" if fix else "") + ".")
        _PROMISED[key] = _PROMISED.get(key, 0.0) + nbytes
    try:
        yield
    finally:
        with _PROMISE_LOCK:
            left = _PROMISED.get(key, 0.0) - nbytes
            if left > 0:
                _PROMISED[key] = left
            else:
                _PROMISED.pop(key, None)


BUSY_WAIT = 600.0           # s: longest wait for a file another job is copying (then the original is read)
PROGRESS_S = 20.0           # s: a copy still running says how far it is in the job's log this often
USAGE_TTL = 10.0            # s: the cache's size is re-measured (a scan) at most this often per process for a copy


@dataclass
class Config:
    dir: str = ""           # scratch directory ("": off)
    gb: float = 0.0         # quota in GB (0: the disk's free space less the reserve)
    source: str = ""        # where it came from: "env" / "project" / "user" / "" (off)

    @property
    def on(self) -> bool:
        return bool(self.dir)


def _env(names):
    for n in names:
        if n in os.environ:
            return os.environ[n]
    return None


def _gb(v) -> float:
    try:
        return max(0.0, float(v or 0))
    except (TypeError, ValueError):
        return 0.0


def _root_of(project) -> str | None:
    if project is None:
        return None
    return project if isinstance(project, str) else getattr(project, "root", None)


def project_setting(project) -> dict:
    """The project's own scratch setting for jobs run on this machine: {dir, gb} (empty dir: none, the user's applies)."""
    root = _root_of(project)
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as f:
            s = json.load(f).get("scratch") or {}
    except (OSError, ValueError, TypeError):
        s = {}
    return dict(dir=str(s.get("dir") or ""), gb=_gb(s.get("gb")))


def user_setting() -> dict:
    """The user's scratch setting for every project on this machine: {dir, gb} (the local lane of lanes.yaml; a
    broken file reads as none)."""
    try:
        from .lanes import local_settings
        s = local_settings()
    except Exception:                                     # noqa: BLE001 - a broken lanes.yaml must not stop jobs
        return dict(dir="", gb=0.0)
    d = s["scratch"].strip()
    return dict(dir=os.path.abspath(os.path.expandvars(os.path.expanduser(d))) if d else "", gb=_gb(s["scratch_gb"]))


def _write_project_json(root: str, change):
    from . import projectfile                       # (one change at a time, never over a file it could not read)
    return projectfile.change(root, change)


def set_project_setting(project, dir: str = "", gb: float = 0.0) -> dict:
    """Save the project's own scratch setting (project.json "scratch"; written atomically). An empty dir removes it:
    the user's setting then applies."""
    dir = os.path.abspath(os.path.expanduser(dir.strip())) if dir and dir.strip() else ""
    out = dict(dir=dir, gb=_gb(gb))

    def change(d):
        if dir:
            d["scratch"] = out
        else:
            d.pop("scratch", None)
    _write_project_json(_root_of(project), change)
    return out


def set_setting(project, dir: str = "", gb: float = 0.0, scope: str = "user") -> dict:
    """The one scratch setting of the Compute & storage page, stored in one place: scope "user" = every project on this
    machine (lanes.yaml local; the project's own setting is removed, so it does not hide it), "project" = this project
    only (project.json). Returns usage(project)."""
    if scope == "user":
        from .lanes import save_local
        save_local(dict(scratch=dir.strip() if dir else "", scratch_gb=_gb(gb)))
        if project is not None and project_setting(project)["dir"]:
            set_project_setting(project, "")
    elif scope == "project":
        set_project_setting(project, dir, gb)
    else:
        raise ValueError("scope: user or project")
    return usage(project)


def migrate(project) -> bool:
    """Tidy a project.json written by older dashboards (whose Scratch page saved an empty folder as "off"): an empty
    or user-equal "scratch" entry is removed, so the setting lives in one place. True when it changed the file."""
    root = _root_of(project)
    try:
        with open(os.path.join(root, "project.json"), encoding="utf-8") as f:
            raw = json.load(f).get("scratch", None)
    except (OSError, ValueError, TypeError):
        return False
    if raw is None:
        return False
    p, u = project_setting(project), user_setting()
    if p["dir"] and (p["dir"], p["gb"]) != (u["dir"], u["gb"]):
        return False
    _write_project_json(root, lambda d: d.pop("scratch", None))
    return True


def config(project=None) -> Config:
    """The scratch directory and quota for this process, the first that is set of: the environment (CELERIS_SCRATCH,
    CELERIS_SCRATCH_GB; set but empty = off), the project's own setting (project.json
    "scratch"), the user's setting for every project on this machine (lanes.yaml local); else off. A quota the
    administrator locked (siteconfig: local.scratch_gb) is the quota whichever of these gives the folder."""
    c = _config(project)
    from . import siteconfig
    if c.dir and siteconfig.locked_local("scratch_gb"):
        c = Config(c.dir, _gb(siteconfig.read_file()["locked"]["local.scratch_gb"]), c.source)
    return c


def _config(project=None) -> Config:
    d = _env(ENV_DIR)
    if d is not None:
        d = d.strip()
        return Config(os.path.abspath(os.path.expanduser(d)) if d else "", _gb(_env(ENV_GB)), "env" if d else "")
    if project is not None:
        s = project_setting(project)
        if s["dir"]:
            return Config(s["dir"], s["gb"], "project")
    u = user_setting()
    if u["dir"]:
        return Config(u["dir"], u["gb"], "user")
    return Config()


def job_env(dir: str, gb: float = 0.0) -> dict:
    """The environment variables that give a job (e.g. in a cluster submit script) this scratch directory and quota;
    dir "" turns scratch off for it (overriding the project's setting)."""
    return {"CELERIS_SCRATCH": dir or "", "CELERIS_SCRATCH_GB": f"{_gb(gb):g}"}


def _fmt(b: float) -> str:
    for u, s in (("TB", 1e12), ("GB", 1e9), ("MB", 1e6), ("kB", 1e3)):
        if abs(b) >= s:
            return f"{b / s:.1f} {u}"
    return f"{int(b)} B"


# ----------------------------------------------------------------------------------------------------------- cache
_FOLDERS = {}                                           # a stack's directory -> its folder in the cache


def _key_of(name: str) -> str:
    """The key of a cache file's name (relative to files/)."""
    return os.path.basename(name).split("_", 1)[0]


def _folder(path: str) -> str:
    """The cache folder of a stack: <project>/<job's folder name> when it lies in a project's jobs/ or data/ (the job
    that wrote it, so jobs reading the same stack share one copy), else outside/<its directory's name>. From the path
    alone, so every reader finds the same copy."""
    d = os.path.dirname(path)
    f = _FOLDERS.get(d)
    if f is None:
        m = re.search(r"^(.*)/(?:jobs|data)/(\d+)(?:_[^/]*)?(?:/|$)", d)
        if m:
            root, num = m.group(1), m.group(2)
            job = sorted(glob.glob(os.path.join(glob.escape(root), "jobs", num + "_*")))
            f = os.path.join(os.path.basename(root) or "project", os.path.basename(job[0]) if job else num)
        else:
            f = os.path.join("outside", os.path.basename(d) or "root")
        _FOLDERS[d] = f
    return f


def _own_dir(path: str, top: bool = False):
    """Make `path` (mode 0700) or accept it only as a real folder of this account: in a shared scratch folder (1777)
    another account could make celeris-<uid> first, or a link of that name, and then read the copies or swap them.
    OSError otherwise (scratch then reads the originals)."""
    import stat
    if top:
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    try:
        os.mkdir(path, 0o700)
    except FileExistsError:
        pass
    st = os.lstat(path)
    if not stat.S_ISDIR(st.st_mode) or (hasattr(os, "getuid") and st.st_uid != os.getuid()):
        raise OSError(errno.EPERM, "the scratch cache folder is not a folder of this account (a link, or another "
                                   "account's)", path)
    if top and st.st_mode & 0o077:
        os.chmod(path, 0o700)


class Cache:
    """The cache directory of one scratch configuration, as seen by one owner (a job scope, or the process). Raises
    OSError when the directory cannot be made or written."""

    def __init__(self, cfg: Config):
        if fcntl is None:
            raise OSError(errno.ENOTSUP, "file locks are not available on this system")
        self.cfg = cfg
        self.root = os.path.join(cfg.dir, f"celeris-{os.getuid()}")
        self.files = os.path.join(self.root, "files")
        self.leases = os.path.join(self.root, "leases")
        _own_dir(self.root, top=True)
        _own_dir(self.files)
        _own_dir(self.leases)
        self.dev = os.stat(self.files).st_dev
        self.owner = f"{socket.gethostname().split('.')[0]}-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._lease_path = os.path.join(self.leases, self.owner + ".lease")
        with self._locked():                            # (made and locked under the node lock: another owner's _live()
            self._lease = open(self._lease_path, "a", encoding="utf-8")     # in between took it, unlocked, for a
            fcntl.flock(self._lease, fcntl.LOCK_EX)     # dead owner's and removed it) - held while the owner lives
        self.held = set()                               # keys leased by this owner
        self._mu = threading.Lock()
        self._used, self._used_t = 0.0, -1e9
        self._gen = None                                # the reservation mark (_mark) this owner's estimate is of
        self.closed = False

    # -------------------------------------------------------------- names
    @staticmethod
    def key(path: str, st: os.stat_result) -> str:
        """path: the file's real path (links resolved: the same file reached through a link shares the copy)."""
        return hashlib.sha1(f"{path}\0{st.st_size}\0{st.st_mtime_ns}".encode()).hexdigest()[:24]

    def final(self, path: str, key: str) -> str:
        """The copy's path, in a folder per source job (_folder). A copy from before the folders stays where it is."""
        name = f"{key}_{os.path.basename(path)[-80:]}"
        flat = os.path.join(self.files, name)
        return flat if os.path.exists(flat) else os.path.join(self.files, _folder(path), name)

    @contextmanager
    def _locked(self):
        """The node-wide lock of this cache (leases, reservations, evictions)."""
        with open(os.path.join(self.root, "lock"), "a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)

    # -------------------------------------------------------------- leases
    def _lease_keys(self, keys):
        """Lease keys (call with the lock held)."""
        new = [k for k in keys if k not in self.held]
        if new:
            self._lease.write("".join(k + "\n" for k in new))
            self._lease.flush()
            self.held.update(new)

    def _live(self) -> tuple[set, set]:
        """(keys leased by live owners, live owners); removes the lease files of owners that are gone (call with the
        lock held)."""
        keys, live = set(self.held), {self.owner}
        for n in os.listdir(self.leases):
            if not n.endswith(".lease") or n[:-6] == self.owner:
                continue
            p = os.path.join(self.leases, n)
            try:
                f = open(p, "r", encoding="utf-8")
            except OSError:
                continue
            with f:
                try:
                    fcntl.flock(f, fcntl.LOCK_SH | fcntl.LOCK_NB)
                except OSError:                     # locked: its owner lives
                    live.add(n[:-6])
                    keys.update(x.strip() for x in f if x.strip())
                    continue
                try:
                    os.unlink(p)                    # the owner is gone: its leases with it
                except OSError:
                    pass
        return keys, live

    # -------------------------------------------------------------- contents
    def _scan(self):
        """[(name, size, last use, is a partial copy)] of the cache files."""
        out = []
        for d, _, names in os.walk(self.files):
            for n in names:
                p = os.path.join(d, n)
                try:
                    st = os.stat(p)
                except OSError:
                    continue
                out.append((os.path.relpath(p, self.files), st.st_size, st.st_mtime, n.endswith(".part")))
        return out

    def _prune(self, name: str):
        """Remove the folders a removed file leaves empty (call with the lock held: _claim makes them under it)."""
        d = os.path.dirname(name)
        while d:
            try:
                os.rmdir(os.path.join(self.files, d))
            except OSError:
                return
            d = os.path.dirname(d)

    def _stale_part(self, p: str) -> bool:
        """A partial copy nobody writes any more (its copier keeps it locked while it copies): removed. Call with the
        lock held."""
        try:
            f = open(p, "rb")
        except OSError:
            return True
        with f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                return False                            # being written
            _rm(p)
            return True

    def _live_entries(self):
        """The cache files less the partial copies of copiers that are gone (removed; call with the lock held)."""
        return [e for e in self._scan() if not (e[3] and self._stale_part(os.path.join(self.files, e[0])))]

    def _disk(self):
        v = os.statvfs(self.files)
        return v.f_bavail * v.f_frsize, v.f_blocks * v.f_frsize

    def _limit(self, used: float) -> float:
        """Bytes the cache may hold in all: the quota, and what the disk has (its free space plus the cache's own files)
        less the reserve."""
        free, total = self._disk()
        lim = used + free - min(RESERVE_MAX, RESERVE_FRAC * total)
        return min(lim, self.cfg.gb * 1e9) if self.cfg.gb > 0 else lim

    def _evict(self, need: float) -> bool:
        """Make room for need more bytes, least recently used first, never a leased file (call with the lock held).
        True when they fit."""
        leased, _ = self._live()
        entries = self._live_entries()
        used = sum(e[1] for e in entries)
        lim = self._limit(used)
        if used + need > lim:
            for name, size, _, part in sorted(entries, key=lambda e: e[2]):
                if used + need <= lim:
                    break
                if part or _key_of(name) in leased:
                    continue
                if _rm(os.path.join(self.files, name)):
                    used -= size
                    self._prune(name)
        self._used, self._used_t, self._gen = used, time.time(), self._mark()
        return used + need <= lim

    def _mark(self, bump: bool = False) -> int:
        """The cache's reservation counter (a small file beside the lock; call with the lock held), bumped by every
        reservation: an owner's estimate of the cache's size is of the counter it last saw - another owner's
        reservation since (another job: its own estimate) makes it stale. 0 when the file cannot be read."""
        p = os.path.join(self.root, "reserved")
        try:
            with open(p, encoding="utf-8") as f:
                n = int(f.read().strip() or 0)
        except (OSError, ValueError):
            n = 0
        if bump:
            n += 1
            try:
                with open(p, "w", encoding="utf-8") as f:
                    f.write(str(n))
            except OSError:
                n = -1                                  # (not recorded: the next reservation measures again)
        return n

    def _reserve(self, need: float) -> bool:
        """Room for need bytes: from this owner's estimate of the cache's size while it is recent, no other owner has
        reserved since (_mark) and the bytes fit, else measured and made by eviction (call with the lock held). Two
        owners' recent estimates, each blind to the other's reservations, let them together past the quota."""
        if time.time() - self._used_t < USAGE_TTL and self._gen == self._mark() \
                and self._used + need <= self._limit(self._used):
            self._used += need
            self._gen = self._mark(bump=True)
            return True
        ok = self._evict(need)
        if ok:
            self._used += need
            self._gen = self._mark(bump=True)
        return ok

    def lookup(self, path: str, st: os.stat_result) -> str | None:
        """The cached copy of path (as it is now: st), or None."""
        f = self.final(path, self.key(path, st))
        try:
            return f if os.stat(f).st_size == st.st_size else None
        except OSError:
            return None

    def acquire(self, items) -> dict:
        """Lease the cached copies of [(path, st)] that exist: {path: cached copy}."""
        found = {}
        with self._mu, self._locked():
            for path, st in items:
                k = self.key(path, st)
                f = self.final(path, k)
                try:
                    if os.stat(f).st_size != st.st_size:
                        continue
                except OSError:
                    continue
                self._lease_keys([k])
                found[path] = f
        now = time.time()
        for f in found.values():
            try:
                os.utime(f, (now, now))                     # last use: the LRU order
            except OSError:
                pass
        return found

    def copy(self, path: str, st: os.stat_result, wait: float = BUSY_WAIT, progress=None,
             waiting=None) -> tuple[str | None, str]:
        """Copy path into the cache: (cached copy, "") or, when another job copied it meanwhile, (cached copy,
        "there"), or (None, why not: "full" / "busy" / an error). A file another job is copying is waited for (up to
        wait seconds: reading the slow original at the same time would only slow both down). progress(bytes) is called
        after each block, waiting() once when another job holds the file."""
        k = self.key(path, st)
        final = self.final(path, k)
        part = final + ".part"
        t_end = time.time() + wait
        while True:
            with self._mu, self._locked():
                try:
                    if os.stat(final).st_size == st.st_size:
                        self._lease_keys([k])
                        return final, "there"
                except OSError:
                    pass
                if not (os.path.exists(part) and not self._stale_part(part)):
                    fd, why = self._claim(part, k, st.st_size)      # ours to copy (both locks still held)
                    if fd is None:
                        return None, why
                    break
            if time.time() > t_end:
                return None, "busy"
            if waiting is not None:
                waiting()
                waiting = None
            time.sleep(0.1)
        try:
            with os.fdopen(fd, "wb", buffering=0) as dst:
                n = _copy_stripes(path, dst.fileno(), st.st_size, progress)
                dst.truncate(n)
                st2 = os.stat(path)
                if n != st.st_size or st2.st_size != st.st_size or st2.st_mtime_ns != st.st_mtime_ns:
                    _rm(part)
                    return None, "the file changed while it was copied"
                if not _same_ends(path, part, n):
                    _rm(part)
                    return None, "the copy differs from the file"
                try:                                    # on the disk before it takes its name: after a power cut the
                    os.fsync(dst.fileno())              # rename can survive while the data does not - a preallocated
                except OSError as e:                    # file of the right size holding zeros, served by size alone
                    from .tables import NO_FSYNC        # (a file system without fsync: the rename alone; a storage
                    if e.errno not in NO_FSYNC:         # error: no copy, the original is read)
                        raise
                pathmap.replace(part, final)                 # (still locked: nobody takes it for a stale part)
            now = time.time()
            os.utime(final, (now, now))
            return final, ""
        except OSError as e:
            _rm(part)
            if e.errno == errno.ENOSPC:
                self._used_t = -1e9
                return None, "full"
            return None, f"{e.strerror or e}"

    def _claim(self, part: str, k: str, size: int):
        """Reserve room for a copy and create its partial file, locked: (fd, "") or (None, why not). Call with both
        locks held."""
        if not self._reserve(size):
            return None, "full"
        self._lease_keys([k])
        try:
            os.makedirs(os.path.dirname(part), exist_ok=True)
            fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        except OSError as e:
            return None, f"{e.strerror or e}"
        fcntl.flock(fd, fcntl.LOCK_EX)                  # while it is written (released when fd is closed)
        try:
            if size and hasattr(os, "posix_fallocate"):
                os.posix_fallocate(fd, 0, size)         # the space, before any data: a full disk fails here
            elif size:
                os.ftruncate(fd, size)
        except OSError as e:
            if e.errno not in (errno.EOPNOTSUPP, errno.EINVAL):
                _rm(part)
                os.close(fd)
                if e.errno == errno.ENOSPC:
                    self._used_t = -1e9
                    return None, "full"
                return None, f"{e.strerror or e}"
            try:                                        # no preallocation here: the file still reads at its full size,
                os.ftruncate(fd, size)                  # so another owner's scan counts the copy it reserved (a zero-
            except OSError:                             # length part would let a second owner reserve the same room
                pass                                    # again)
        return fd, ""

    def usage(self) -> dict:
        with self._mu, self._locked():
            leased, live = self._live()
            entries = self._live_entries()
        fin = [e for e in entries if not e[3]]
        held = [e for e in fin if _key_of(e[0]) in leased]
        free, total = self._disk()
        used = sum(e[1] for e in entries)
        return dict(dir=self.cfg.dir, cache=self.root, quota_gb=self.cfg.gb, files=len(fin),
                    bytes=sum(e[1] for e in fin), in_use_files=len(held), in_use_bytes=sum(e[1] for e in held),
                    copying=len(entries) - len(fin), copying_bytes=sum(e[1] for e in entries if e[3]),
                    jobs=len(live) - 1, disk_free=free, disk_total=total,
                    limit=self._limit(used))

    def clear(self) -> dict:
        """Remove every file no live job holds."""
        n = b = 0
        with self._mu, self._locked():
            leased, _ = self._live()
            for name, size, _, part in self._live_entries():
                if not part and _key_of(name) not in leased and _rm(os.path.join(self.files, name)):
                    n, b = n + 1, b + size
                    self._prune(name)
            self._used_t = -1e9
        return dict(removed_files=n, removed_bytes=b)

    def close(self):
        """Release this owner's leases."""
        if self.closed:
            return
        self.closed = True
        try:
            with self._locked():
                self._lease.close()
                _rm(self._lease_path)
        except OSError:
            pass


def _rm(p) -> bool:
    try:
        os.unlink(p)
        return True
    except OSError:
        return False


def _copy_stripes(path: str, dst: int, size: int, progress=None) -> int:
    """Copy size bytes of path to the descriptor dst, a big file by several threads at once, block by block at its own
    offset (pread / pwrite), at most COPY_READS blocks being read in the process. Returns the bytes copied: fewer when
    the file ended early (the caller's check refuses that)."""
    src = os.open(path, os.O_RDONLY)
    blocks = iter(range(0, size, BLOCK))
    mu = threading.Lock()
    done, err = [0], []

    def work():
        while not err:
            with mu:
                at = next(blocks, None)
            if at is None:
                return
            try:
                got = 0
                while got < min(BLOCK, size - at):
                    with _READS:
                        b = os.pread(src, BLOCK - got, at + got)
                    if not b:
                        break
                    view, w = memoryview(b), 0
                    while w < len(b):
                        w += os.pwrite(dst, view[w:], at + got + w)
                    got += len(b)
                    if progress is not None:
                        progress(len(b))
                with mu:
                    done[0] += got
            except OSError as e:
                err.append(e)

    try:
        k = min(COPY_STRIPES, (size + BLOCK - 1) // BLOCK)
        if k <= 1:
            work()
        else:
            ts = [threading.Thread(target=work, daemon=True) for _ in range(k)]
            for t in ts:
                t.start()
            for t in ts:
                t.join()
    finally:
        os.close(src)
    if err:
        raise err[0]
    return done[0]


def _same_ends(a: str, b: str, n: int, k: int = 1 << 16) -> bool:
    """The first and last k bytes of two files agree (a check of the copy that reads little of the source)."""
    with open(a, "rb") as fa, open(b, "rb") as fb:
        for off in sorted({0, max(0, n - k)}):
            fa.seek(off)
            fb.seek(off)
            if fa.read(k) != fb.read(k):
                return False
    return True


# ----------------------------------------------------------------------------------------------------------- scopes
class _Progress:
    """What a running copy tells the job's log every PROGRESS_S seconds (a reader waiting for a copy is otherwise
    silent, for minutes on a big stack): bytes and files so far, the speed, the time left, or that no data is coming."""

    def __init__(self, log, total: int, files: int, every: float = PROGRESS_S):
        self.log, self.total, self.files, self.every = log, total, files, every
        self.mu = threading.Lock()
        self.done = self.done_files = self.active = 0
        self.t0 = self.t_data = None
        self._seen = 0
        self._stop = threading.Event()
        self._thread = None

    def begin(self):
        with self.mu:
            self.active += 1
            if self.t0 is None:
                self.t0 = self.t_data = time.time()
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, daemon=True, name="scratch-progress")
                self._thread.start()

    def end(self, copied: bool):
        with self.mu:
            self.active -= 1
            self.done_files += bool(copied)

    def add(self, n: int):
        with self.mu:
            self.done += n
            self.t_data = time.time()

    def text(self) -> str:
        with self.mu:
            done, t0, t_data, files = self.done, self.t0, self.t_data, self.done_files
        now = time.time()
        head = f"[scratch] copying: {_fmt(done)} of {_fmt(self.total)} ({100 * done / max(1, self.total):.0f} %"
        if self.files > 1:
            head += f", {files} of {self.files} files"
        if now - t_data >= self.every:
            return f"{head}), no data for {now - t_data:.0f} s: the source is slow or not answering"
        rate = done / max(now - t0, 1e-6)
        return f"{head}), {rate / 1e6:.0f} MB/s, about {max(0, self.total - done) / max(rate, 1):.0f} s left"

    def _run(self):
        while not self._stop.wait(self.every):
            if self.active > 0:                     # between copies the reader is reading, not waiting
                try:
                    self.log(self.text())
                except Exception:                   # noqa: BLE001 - the job's log may be closed; never fail a read
                    return

    def close(self):
        self._stop.set()


class _Stats:
    def __init__(self):
        self.mu = threading.Lock()
        self.hit_files = self.hit_bytes = 0          # read from copies that were there
        self.copy_files = self.copy_bytes = 0        # copied now (then read from scratch)
        self.copy_s = 0.0                            # summed copy time of the copies (they run in parallel)
        self.copy_wall = [None, None]                # first copy start, last copy end
        self.orig_files = self.orig_bytes = 0        # read from the original

    def add(self, kind, size, t0=None, t1=None):
        with self.mu:
            if kind == "hit":
                self.hit_files += 1
                self.hit_bytes += size
            elif kind == "copy":
                self.copy_files += 1
                self.copy_bytes += size
                self.copy_s += t1 - t0
                self.copy_wall[0] = t0 if self.copy_wall[0] is None else min(self.copy_wall[0], t0)
                self.copy_wall[1] = t1 if self.copy_wall[1] is None else max(self.copy_wall[1], t1)
            else:
                self.orig_files += 1
                self.orig_bytes += size

    def text(self) -> str:
        parts = []
        if self.hit_files:
            parts.append(f"{_fmt(self.hit_bytes)} were on scratch ({self.hit_files} files)")
        if self.copy_files:
            wall = max(1e-6, self.copy_wall[1] - self.copy_wall[0])
            parts.append(f"{_fmt(self.copy_bytes)} copied to scratch ({self.copy_files} files, {self.copy_bytes / wall / 1e6:.0f} "
                         f"MB/s in {wall:.0f} s)")
        if self.orig_files:
            parts.append(f"{_fmt(self.orig_bytes)} read from the original ({self.orig_files} files)")
        return "; ".join(parts) or "nothing read"

    def merge(self, o: "_Stats"):
        with self.mu:
            for a in ("hit_files", "hit_bytes", "copy_files", "copy_bytes", "copy_s", "orig_files", "orig_bytes"):
                setattr(self, a, getattr(self, a) + getattr(o, a))
            for i, f in ((0, min), (1, max)):
                v = [x for x in (self.copy_wall[i], o.copy_wall[i]) if x is not None]
                self.copy_wall[i] = f(v) if v else None


class Scope:
    """Scratch for one job (or the process): its configuration and mode, its cache owner (leases), its statistics."""

    def __init__(self, cfg: Config, mode: str = "auto", log=print):
        self.cfg, self.mode, self.log = cfg, (mode if mode in MODES else "auto"), log
        self.stats = _Stats()            # everything read through scratch by this scope
        self.passes, self.direct = 0, False     # reading passes (stage) logged, reads through local_path
        self.cache = None
        self.why_not = ""                # why scratch is not used ("" when it is)
        self._said = set()
        self._full = False
        if self.mode == "off":
            self.why_not = "off for this job"
        elif cfg.on and self.mode == "auto" and _on_network(cfg.dir):
            # a scratch directory on a network / shared drive (NFS, 9p - a Windows drive under WSL): every copy goes
            # over the same kind of link as the original read, so auto does not copy (E: -> H:
            # under WSL, a Class2D's load at ~2 MB/s while MotionCtf used the link); "on" still copies
            self.why_not = f"{cfg.dir} is on a network or shared drive: copying there would not be faster"
            self.say("net", f"[scratch] {self.why_not}: reading the original files (set scratch to a local disk, "
                            f"or scratch on for this job to copy anyway)")
        elif not cfg.on:
            self.why_not = "no scratch directory"
            if self.mode == "on":
                self.say("off", "[scratch] warning: scratch is on for this job but no scratch directory is set "
                                "(CELERIS_SCRATCH, or Project > Compute & storage): reading the original files")
        else:
            try:
                self.cache = Cache(cfg)
            except OSError as e:
                self.why_not = f"{cfg.dir} is not usable ({e.strerror or e})"
                self.say("bad", f"[scratch] {self.why_not}: reading the original files")

    def say(self, what, text):
        if what not in self._said:
            self._said.add(what)
            self.log(text)

    def wants(self, st: os.stat_result) -> bool:
        """A file (its stat) is worth a copy: scratch is usable, and (auto) it is on another filesystem."""
        return self.cache is not None and not self.cache.closed and (self.mode == "on" or st.st_dev != self.cache.dev)

    def copy(self, path, st, stats, prog=None) -> str:
        """The cached copy of path, copied now, or path (scratch full / busy / failing). prog: the reading pass's
        _Progress; without one (a single file: local_path) the copy reports by itself."""
        if self._full:
            stats.add("orig", st.st_size)
            return path
        t0 = time.time()
        own = prog is None
        if own:
            prog = _Progress(self.log, st.st_size, 1)
        prog.begin()
        f, why = None, "failed"
        try:
            f, why = self.cache.copy(path, st, progress=prog.add, waiting=lambda: self.say(
                "wait", f"[scratch] another job is copying {os.path.basename(path)}: waiting for its copy "
                        f"(at most {BUSY_WAIT / 60:.0f} min per file, then the original is read)"))
        finally:
            prog.end(f is not None and why == "")
            if own:
                prog.close()
        if why == "there":                      # copied by another job meanwhile
            stats.add("hit", st.st_size)
            return f
        if f is None:
            stats.add("orig", st.st_size)
            if why == "full":
                self._full = True
                self.say("full", f"[scratch] {self.cache.root} is full (quota {self.cfg.gb:g} GB or the disk): the "
                                 f"remaining files are read from the original")
            elif why != "busy":
                self.say("err:" + why, f"[scratch] could not copy {os.path.basename(path)} ({why}): reading the original")
            return path
        stats.add("copy", st.st_size, t0, time.time())
        return f

    def close(self):
        if self.cache is not None:
            self.cache.close()


_scopes: list[Scope] = []
_default: Scope | None = None
_glock = threading.Lock()


def current() -> Scope:
    """The innermost job scope, else the process's own (configured from the environment, kept until it exits)."""
    global _default
    if _scopes:
        return _scopes[-1]
    with _glock:
        if _default is None:
            _default = Scope(config(), "auto", log=lambda *m: print(*m, flush=True))
        return _default


@contextmanager
def job_scope(project=None, mode: str = "auto", log=print):
    """with job_scope(project, job.params.get("scratch", "auto"), log): the job's reads of particle stacks go through
    scratch (project.logged wraps every job's run in one). Nested scopes use the outer one. At the end, the job's
    leases are released and what came from scratch is logged."""
    if _scopes:
        yield _scopes[-1]
        return
    s = Scope(config(project), mode, log)
    _scopes.append(s)
    try:
        yield s
    finally:
        _scopes.remove(s)
        st = s.stats
        if (s.direct or s.passes > 1) and (st.hit_files or st.copy_files or (st.orig_files and s.cache is not None)):
            try:
                log(f"[scratch] this job: {st.text()}")
            except Exception:                   # noqa: BLE001 - the job's log may already be closed
                pass
        s.close()


@contextmanager
def detached():
    """A job run inside another job's process gets its own scope (its own `scratch` setting) instead of the outer one:
    RefineChain's stages, whose settings carry the chain's scratch or a stage override (the chain reads no stacks)."""
    saved = list(_scopes)
    _scopes.clear()
    try:
        yield
    finally:
        _scopes[:] = saved


def local_path(path: str, copy: bool = True) -> str:
    """Where to read a particle stack from: its copy on scratch (copied now when copy and it is worth it), or path
    itself. Never raises for scratch's sake."""
    from . import pathmap
    path = pathmap.native(path)  # (recorded on WSL or Windows: pathmap)
    s = current()
    if s.cache is None:
        return path
    try:
        rp = os.path.realpath(path)
        st = os.stat(rp)
    except OSError:
        return path
    if not s.wants(st):
        return path
    s.direct = True
    try:
        got = s.cache.acquire([(rp, st)])
        if rp in got:
            s.stats.add("hit", st.st_size)
            return got[rp]
        if not copy:
            return path
        f = s.copy(rp, st, s.stats)
        return path if f == rp else f
    except OSError as e:
        s.say("err", f"[scratch] {e}: reading the original files")
        return path


class Staging:
    """One reading pass over a set of stack files: the files already on scratch are leased at once; the others are
    copied when the reader first asks for them (path(), from the reader threads: they copy in the order they read, at
    most COPY_STREAMS at once) and read from scratch; files that do not fit are read from the original."""

    def __init__(self, scope: Scope, paths, log=None):
        self.scope, self.log = scope, log or scope.log
        self.stats = _Stats()
        self.local, self.st = {}, {}
        self._mu = threading.Lock()
        self._busy = {}
        self._sem = threading.Semaphore(COPY_STREAMS)
        self.prog = None
        self.on = scope.cache is not None
        if not self.on:
            if scope.mode != "off" and not scope.cfg.on:
                scope.say("none", "[scratch] no scratch folder set (Project > Compute & storage): the particle stacks "
                                  "are read where they are")
            return
        from concurrent.futures import ThreadPoolExecutor
        from . import pathmap
        paths = list(dict.fromkeys(pathmap.native(p) for p in paths))     # (as path() looks them up)
        with ThreadPoolExecutor(16) as ex:
            sts = list(ex.map(_stat, paths))
        self.real = {p: s[0] for p, s in zip(paths, sts) if s is not None and scope.wants(s[1])}
        self.st = {p: s[1] for p, s in zip(paths, sts) if p in self.real}
        if not self.st:
            self.on = False
            scope.say("same", f"[scratch] the particle stacks are on the same disk as {scope.cfg.dir}: read where they are")
            return
        try:
            got = scope.cache.acquire([(self.real[p], self.st[p]) for p in self.st])
            self.local = {p: got[self.real[p]] for p in self.st if self.real[p] in got}
        except OSError as e:
            scope.say("err", f"[scratch] {e}: reading the original files")
            self.on = False
            return
        have = sum(self.st[p].st_size for p in self.local)
        tot = sum(s.st_size for s in self.st.values())
        if len(self.local) < len(self.st):
            self.log(f"[scratch] {len(self.st)} stack files ({_fmt(tot)}): {len(self.local)} on scratch "
                     f"({_fmt(have)}), the others are copied to {scope.cfg.dir} as they are read")
            self.prog = _Progress(self.log, tot - have, len(self.st) - len(self.local))
        else:
            self.log(f"[scratch] all {len(self.st)} stack files ({_fmt(tot)}) are on scratch ({scope.cfg.dir})")

    def path(self, p: str) -> str:
        """Where to read p from (thread-safe)."""
        from . import pathmap
        p = pathmap.native(p)  # (recorded on WSL or Windows: pathmap)
        if not self.on or p not in self.st:
            return p
        st = self.st[p]
        if p in self.local:
            self.stats.add("hit", st.st_size)
            return self.local[p]
        with self._mu:                                  # one copy per file, whoever asks first
            ev = self._busy.get(p)
            mine = ev is None
            if mine:
                ev = self._busy[p] = threading.Event()
        if not mine:
            ev.wait()
            f = self.local.get(p, p)
            self.stats.add("hit" if f != p else "orig", st.st_size)
            return f
        try:
            with self._sem:
                f = self.scope.copy(self.real[p], st, self.stats, self.prog)
            if f == self.real[p]:
                return p
            self.local[p] = f
            return f
        except Exception as e:                          # noqa: BLE001 - scratch never fails a read
            self.scope.say("err", f"[scratch] {e}: reading the original files")
            return p
        finally:
            ev.set()

    def close(self):
        if self.prog is not None:
            self.prog.close()
        if not self.on:
            return
        st = self.stats
        if st.copy_files or st.orig_files:
            self.log(f"[scratch] {st.text()}")
        self.scope.passes += 1
        self.scope.stats.merge(st)
        self.on = False


def _stat(p):
    """(real path, its stat) or None."""
    try:
        rp = os.path.realpath(p)
        return rp, os.stat(rp)
    except OSError:
        return None


def stage(paths, log=None) -> Staging:
    """A reading pass over these stack files (see Staging)."""
    return Staging(current(), paths, log)


# ----------------------------------------------------------------------------------------------------------- reports
def usage(project=None) -> dict:
    """The scratch configuration and the cache's use: {configured, dir, gb, source, ...Cache.usage(), error}."""
    cfg = config(project)
    out = dict(configured=cfg.on, dir=cfg.dir, gb=cfg.gb, source=cfg.source, project=project_setting(project)
               if project is not None else None, user=user_setting(), env=_env(ENV_DIR) is not None,
               env_name=next((n for n in ENV_DIR if n in os.environ), ""))
    if not cfg.on:
        return out
    try:
        c = Cache(cfg)
    except OSError as e:
        return dict(out, error=f"{cfg.dir}: {e.strerror or e}")
    try:
        return dict(out, **c.usage())
    finally:
        c.close()


def clear(project=None) -> dict:
    """Empty the cache of every file no running job holds."""
    cfg = config(project)
    if not cfg.on:
        return dict(removed_files=0, removed_bytes=0)
    c = Cache(cfg)
    try:
        return c.clear()
    finally:
        c.close()


def _on_network(path: str) -> bool:
    """The scratch directory lies on a network / shared file system (fsinfo.on_network; False when unknown)."""
    try:
        from . import fsinfo
        return bool(fsinfo.on_network(path))
    except Exception:          # noqa: BLE001 - unknown: treat as local
        return False
