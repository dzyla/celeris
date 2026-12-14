# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""This account's running dashboards on this machine, so a new start finds one already running instead of starting a
second one beside it, and an open refused because another dashboard serves the project can say whether that one answers.

Each served dashboard keeps a record in <config>/dashboard/running-<host>-<port>.json ({pid, start, port, base, key,
workdir, project, time}; written at start by webapp.main, mode 0600, removed at its end, ignored once its process has
ended: pid and start time, so a reused pid is not taken for it). `ping` asks a dashboard's GET /api/ping (public,
answered by the event loop): "answers" (its info: pid, port), "silent" (it accepts the connection but sends nothing
within the time: suspended, or hung), "closed" (nothing listens there).

Trust: only `verify` makes a dashboard this account's - its record in this account's private folder, written by this
account, its process alive (pid + start time) and run by this account, and, when it answers, its ping carrying
HMAC(record key, a fresh challenge) (the key itself is never sent). Only such a dashboard gets a login link (`--open`
hand-over) or is ended (`stop`, --replace); a link in the page is built from its private record, never from the
project's. A project's .catalog-owner.json (in a folder others may write) and a ping alone are never trusted for
either: they only make an open refuse, the address shown as text. On Windows the private folder itself must be this
account's and writable by no other account (windows_folder_problem: its owner and access list), else no record is
believed. `starting`: one start at a time, an OS-held lock (flock / msvcrt.locking) that ends with its process.

Why (Windows): a dashboard that an update had restarted ran on, unseen, after its window's prompt came back;
the next start took the next port with a warning nobody read, and its page could not open the project the first one
served - the refusal was drawn under the Open dialog: a click that did nothing.
"""
from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import os
import platform
import secrets
import signal
import socket
import stat
import subprocess
import time
import urllib.error
import urllib.request
from . import pathmap

PING_PATH = "/api/ping"
PING_S = 3.0                       # a dashboard that has not answered /api/ping by then is taken as not answering (Windows
                                   # refuses a connection to a closed port only after ~2 s of retries)
STOP_WAIT_S = 20.0
START_WAIT_S = 60.0                # a start waits this long at most for another start of this account (starting)


def _host_tag() -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in socket.gethostname()) or "host"


def _dir(create: bool = True) -> str:
    from . import webauth
    return webauth.private_dir(create)


def record_path(port: int) -> str:
    return os.path.join(_dir(), f"running-{_host_tag()}-{int(port)}.json")


def url_host(host: str) -> str:
    """The host part of a URL that reaches a dashboard listening on host, from this machine."""
    if host in ("0.0.0.0", "::", "localhost", "127.0.0.1", ""):
        return "127.0.0.1"
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


# ---------------------------------------------------------------------------------------------- this dashboard's record
_key = [None]                      # this process's record key (write): /api/ping's proof


def proof(challenge: str) -> str | None:
    """/api/ping's answer to a challenge: HMAC(this dashboard's record key, challenge); None without a record."""
    k = _key[0]
    if not k or not challenge:
        return None
    return hmac.new(k.encode(), str(challenge)[:200].encode(), hashlib.sha256).hexdigest()


def write(port: int, listen_host: str, scheme: str = "http", workdir: str = "", project: str | None = None) -> str | None:
    """This process's record as the dashboard serving port (None when the config folder cannot hold it)."""
    from .catalogdb import _proc_start
    _key[0] = _key[0] or secrets.token_hex(24)
    rec = dict(pid=os.getpid(), start=_proc_start(os.getpid()), port=int(port), listen=listen_host,
               base=f"{scheme}://{url_host(listen_host)}:{int(port)}", key=_key[0], workdir=workdir,
               project=os.path.abspath(project) if project else None, time=time.time())
    try:
        p = record_path(port)
        tmp = f"{p}.tmp{os.getpid()}"
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        from . import winacl
        winacl.protect(tmp)                 # (Windows: the private list before the key is written into it)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1)
        pathmap.replace(tmp, p)
        return p
    except OSError:
        return None


def remove(port: int):
    """This process's record removed (another process's is left alone)."""
    try:
        p = record_path(port)
        with open(p, encoding="utf-8") as f:
            rec = json.load(f)
        if int(rec.get("pid") or 0) == os.getpid():
            os.remove(p)
    except (OSError, ValueError, TypeError):
        pass


# ---------------------------------------------------------------------------------------------- the others
def _alive(rec: dict) -> bool:
    """The record's process still runs: its pid, and its start time (catalogdb._alive: a reused pid is not it)."""
    from . import catalogdb
    return int(rec.get("pid") or 0) > 0 and catalogdb._alive(dict(rec, host=catalogdb._host()))


def _own_file(p: str) -> bool:
    """A regular file (not a link) this account wrote (POSIX: its owner; Windows: the private folder in the profile)."""
    try:
        st = os.lstat(p)
    except OSError:
        return False
    if not stat.S_ISREG(st.st_mode):
        return False
    if os.name == "nt":                     # (its owner and its own access list: what the folder passes on is not enough)
        from . import winacl
        return not winacl.problem(p)
    return not hasattr(os, "getuid") or st.st_uid == os.getuid()


def recovery_record(port: int) -> dict:
    """Read this host's process record even after a crash, before startup replaces or removes it."""
    if records_problem():
        return {}
    try:
        path = record_path(port)
        if _own_file(path):
            with open(path, encoding="utf-8") as f:
                rec = json.load(f)
            if isinstance(rec, dict) and rec.get("key") and int(rec.get("port") or 0) == port:
                return rec
    except (OSError, ValueError, TypeError):
        pass
    return {}


def running() -> list[dict]:
    """This account's other live dashboards on this host. Verify a live record before trusting the process.

    Keep recovery proof for a dead dashboard. Startup may select its fallback port after this scan.
    """
    out = []
    if records_problem():                    # (a folder others may write in: no record in it is believed)
        return out
    try:
        d = _dir(create=False)
        names = os.listdir(d)
    except OSError:
        return out
    pre = f"running-{_host_tag()}-"
    for n in sorted(names):
        if not (n.startswith(pre) and n.endswith(".json")):
            continue
        p = os.path.join(d, n)
        if not _own_file(p):
            continue
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or int(rec.get("pid") or 0) == os.getpid():
            continue
        if _alive(rec):
            out.append(rec)
        elif not (rec.get("key") and rec.get("workdir")):
            with contextlib.suppress(OSError):
                os.remove(p)
    return out


def ping(base: str, timeout: float = PING_S, challenge: str = "") -> tuple[str, dict | None]:
    """("answers", info) / ("silent", None) / ("closed", None) for the dashboard at base (http://127.0.0.1:8765).
    A dashboard of a version before /api/ping answers 401 / 404: "answers" with info None (an open refuses then; never
    trusted for anything else). challenge: asked for its proof (verify)."""
    import ssl
    from urllib.parse import quote
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),     # (never through a proxy: this machine;
                                         urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    url = base.rstrip("/") + PING_PATH + (f"?c={quote(challenge)}" if challenge else "")     # (a self-signed
    try:                                                                                     # certificate answers too)
        with opener.open(url, timeout=timeout) as r:
            try:
                info = json.loads(r.read(4096).decode("utf-8", "replace"))
            except ValueError:
                info = None
            return "answers", info if isinstance(info, dict) else None
    except urllib.error.HTTPError:
        return "answers", None
    except urllib.error.URLError as e:
        # nothing listens: closed; anything else (no answer in time, a connection reset, ...) counts as not answering -
        # never as gone, which would let a second dashboard take a project the first one still holds
        return ("closed", None) if isinstance(e.reason, ConnectionRefusedError) else ("silent", None)
    except ConnectionRefusedError:
        return "closed", None
    except (TimeoutError, socket.timeout, OSError):
        return "silent", None


def base_of(url: str) -> str:
    """http://host:port of a dashboard URL (an owner record's .../project), with a listen-all host made reachable."""
    from urllib.parse import urlsplit
    u = urlsplit(url or "")
    try:
        port = u.port
    except ValueError:
        return ""
    if u.scheme not in ("http", "https") or not port:
        return ""
    return f"{u.scheme}://{url_host(u.hostname or '')}:{port}"


def state_of(rec: dict, base: str = "") -> str:
    """"answers", "silent" or "gone" (nothing of that process listens there any more: a stale record) for a dashboard
    record (running() record, or a project's owner record with its url). Says nothing about whose it is: verify."""
    base = base or rec.get("base") or base_of(rec.get("url") or "")
    if not base:
        return "answers"                               # (nothing to ask: taken as serving, as before)
    how, info = ping(base)
    if how == "answers":
        if info and info.get("pid") and str(info["pid"]) != str(rec.get("pid") or 0):
            return "gone"                              # (another process serves that port now)
        return "answers"
    return "silent" if how == "silent" else "gone"


def _runs(pid: int) -> bool:
    """The process runs (a zombie - ended, its parent has not read its end yet - does not)."""
    from .project import is_process_alive
    if not is_process_alive(pid):
        return False
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except (OSError, IndexError):
        return True


def _windows_user_sid(h):
    """The user SID (bytes) of a process handle's token, None when it cannot be read."""
    import ctypes
    from ctypes import wintypes
    adv = ctypes.WinDLL("advapi32", use_last_error=True)
    adv.OpenProcessToken.argtypes = [wintypes.HANDLE, wintypes.DWORD, ctypes.POINTER(wintypes.HANDLE)]
    adv.GetTokenInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD,
                                        ctypes.POINTER(wintypes.DWORD)]
    adv.GetLengthSid.argtypes = [ctypes.c_void_p]
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    tok = wintypes.HANDLE()
    if not adv.OpenProcessToken(h, 0x0008, ctypes.byref(tok)):          # TOKEN_QUERY
        return None
    try:
        n = wintypes.DWORD()
        adv.GetTokenInformation(tok, 1, None, 0, ctypes.byref(n))        # TokenUser
        if not n.value:
            return None
        buf = ctypes.create_string_buffer(n.value)
        if not adv.GetTokenInformation(tok, 1, buf, n, ctypes.byref(n)):
            return None
        sid = ctypes.cast(buf, ctypes.POINTER(ctypes.c_void_p))[0]       # TOKEN_USER.User.Sid
        return ctypes.string_at(sid, adv.GetLengthSid(sid))
    finally:
        k32.CloseHandle(tok)


def owned_by_me(pid: int) -> bool | None:
    """The process runs as this OS account (True / False), None when it cannot be told."""
    pid = int(pid)
    if os.name == "nt":
        try:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            h = k32.OpenProcess(0x1000, False, pid)                     # PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return None
            try:
                theirs = _windows_user_sid(h)
            finally:
                k32.CloseHandle(h)
            mine = _windows_user_sid(k32.GetCurrentProcess())
            return None if theirs is None or mine is None else theirs == mine
        except Exception:                                  # noqa: BLE001
            return None
    try:
        return os.stat(f"/proc/{pid}").st_uid == os.getuid()
    except OSError:
        pass
    try:
        out = subprocess.run(["ps", "-o", "uid=", "-p", str(pid)], capture_output=True, text=True, timeout=5).stdout
        return int(out.strip()) == os.getuid() if out.strip() else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def _names_celeris(pid: int) -> bool | None:
    """The process's command line is a Celeris dashboard's (Linux: /proc), None where it cannot be read."""
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace")
    except OSError:
        return None
    return "celeris" in cmd and ("webapp" in cmd or "celeris-web" in cmd or "celeris web" in cmd)


def verify(rec: dict) -> str | None:
    """"answers" / "silent" when a running() record is proven this account's dashboard, else None. Its process alive
    (pid + start time) and run by this account; answering, with HMAC(its key, a fresh challenge); not answering, it
    must still be the recorded process by start time and, where the system shows it, by its command line."""
    pid = int(rec.get("pid") or 0)
    if pid <= 0 or not rec.get("key") or not _alive(rec) or owned_by_me(pid) is not True:
        return None
    challenge = secrets.token_hex(16)
    how, info = ping(rec.get("base") or "", challenge=challenge)
    if how == "answers":
        want = hmac.new(str(rec["key"]).encode(), challenge.encode(), hashlib.sha256).hexdigest()
        got = str(info.get("proof") or "") if info else ""
        return "answers" if got.isascii() and hmac.compare_digest(got.encode("ascii"), want.encode("ascii")) else None
    if how == "silent" and _names_celeris(pid) is not False:
        return "silent"
    return None


def verified(port: int | None = None, pid: int | None = None) -> tuple[dict | None, str | None]:
    """(record, how) of this account's dashboard on port (or with pid) proven by verify; (None, None) without one."""
    for r in running():
        if port is not None and int(r.get("port") or 0) != int(port):
            continue
        if pid is not None and int(r.get("pid") or 0) != int(pid):
            continue
        how = verify(r)
        if how:
            return r, how
    return None, None


def others() -> list[dict]:
    """This account's other dashboards on this machine, each proven by verify: {url, pid, port, project (the one it
    opened last, from its record), projects (all it serves; an older dashboard's record: its one), started, answers}. What a start and the page show (the user is told of the
    other running dashboards and offered to stop them); nothing about an unproven one."""
    out = []
    for r in running():
        how = verify(r)
        if how:
            out.append(dict(url=(r.get("base") or "") + "/project", pid=int(r["pid"]), port=int(r.get("port") or 0),
                            project=r.get("project"), started=r.get("time"), answers=how == "answers",
                            projects=list(r.get("projects") or ([r["project"]] if r.get("project") else []))))
    return out


def note_project(root: str | None, roots=None):
    """This dashboard's record names the projects it serves now (others() shows them; the record is private): project =
    the most recently opened one, projects = all of them (root alone: that one)."""
    if not _key[0]:
        return
    try:
        names = os.listdir(_dir())
    except OSError:
        return
    for name in names:
        if not (name.startswith(f"running-{_host_tag()}-") and name.endswith(".json")):
            continue
        p = os.path.join(_dir(), name)
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            if int(rec.get("pid") or 0) != os.getpid() or rec.get("key") != _key[0]:
                continue
            rec["project"] = os.path.abspath(root) if root else None
            rec["projects"] = [os.path.abspath(r) for r in (roots if roots is not None else [root] if root else [])]
            tmp = f"{p}.tmp{os.getpid()}"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            from . import winacl
            winacl.protect(tmp)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(rec, f, indent=1)
            pathmap.replace(tmp, p)
        except (OSError, ValueError, TypeError):
            continue


def stop_own(pid: int, port: int) -> tuple[bool, str]:
    """End this account's dashboard (pid, port) - only one proven by verify (its private record, its process this
    account's, its proof or, silent, its start time and command line); stop() rechecks it before every signal.
    (ended, why not)."""
    for r in running():
        if int(r.get("pid") or 0) == int(pid) and int(r.get("port") or 0) == int(port):
            if not verify(r):
                break
            if stop(r):
                return True, ""
            return False, (f"process {pid} was not ended (it did not end, or this system gives no safe way to end "
                           f"exactly that process from here): end it by hand ({end_command(int(pid))})")
    return False, ("that is not a dashboard of yours this one can recognise (its record, its owner, its answer): "
                   "nothing was stopped")


_SYS_PIDFD_OPEN, _SYS_PIDFD_SEND_SIGNAL = 434, 424      # (Linux: the same numbers on every architecture but alpha)


def _pidfd_open(pid: int) -> int:
    """os.pidfd_open, or the system call itself where this Python was built without it (conda's, on an old glibc)."""
    if hasattr(os, "pidfd_open"):
        return os.pidfd_open(pid)
    import ctypes
    import errno
    import platform
    if platform.system() != "Linux" or platform.machine().lower().startswith("alpha"):
        raise OSError(errno.ENOSYS, "no pidfd here")
    libc = ctypes.CDLL(None, use_errno=True)
    fd = libc.syscall(_SYS_PIDFD_OPEN, ctypes.c_int(int(pid)), ctypes.c_uint(0))
    if fd < 0:
        e = ctypes.get_errno()
        raise (ProcessLookupError if e == errno.ESRCH else OSError)(e, os.strerror(e))
    return fd


def _pidfd_send_signal(fd: int, sig: int):
    if hasattr(signal, "pidfd_send_signal"):
        return signal.pidfd_send_signal(fd, sig)
    import ctypes
    libc = ctypes.CDLL(None, use_errno=True)
    if libc.syscall(_SYS_PIDFD_SEND_SIGNAL, ctypes.c_int(fd), ctypes.c_int(int(sig)), None, ctypes.c_uint(0)) < 0:
        e = ctypes.get_errno()
        raise OSError(e, os.strerror(e))


class _Pinned:
    """A process held by a handle that names it alone (Linux pidfd; Windows a process handle), its identity (start
    time) checked once when the handle is taken and its end seen through the handle after: a signal then reaches
    the checked process, never a later one with its pid (a check and a kill by pid are two steps).
    status(): "live" (held and the record's), "gone" (seen ended, or the pid is another process now), "unknown"
    (cannot be held or looked at: no pidfd - Linux < 5.3, macOS -, access refused): never signalled then."""

    def __init__(self, rec: dict):
        self.rec, self.pid, self.fd, self.h, self.state = rec, int(rec.get("pid") or 0), None, None, "unknown"
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.OpenProcess.restype = wintypes.HANDLE
            k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            self.h = k32.OpenProcess(0x0001 | 0x1000 | 0x00100000, False, self.pid)   # TERMINATE, QUERY, SYNCHRONIZE
            if not self.h:                              # (87, invalid parameter: no such process; else: not ours to see)
                self.state = "gone" if ctypes.get_last_error() == 87 else "unknown"
                return
            self.state = "live" if self._win_same() else "gone"
            return
        try:
            self.fd = _pidfd_open(self.pid)
        except ProcessLookupError:
            self.state = "gone"
            return
        except OSError:                                 # (ENOSYS: an older kernel - no stable target)
            self.state = "gone" if not (_alive(rec) and _runs(self.pid)) else "unknown"
            return
        # held now: the pid can no longer name another process for this fd; is it the record's? (start time)
        self.state = "live" if _alive(rec) and _runs(self.pid) and not self._fd_ended() else "gone"

    def _fd_ended(self) -> bool:
        import select
        p = select.poll()
        p.register(self.fd, select.POLLIN)
        return bool(p.poll(0))                          # (a pidfd is readable once its process has ended)

    def _win_same(self) -> bool:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetProcessTimes.argtypes = [wintypes.HANDLE] + [ctypes.POINTER(wintypes.FILETIME)] * 4
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        if k32.WaitForSingleObject(self.h, 0) != 0x102:              # (signalled: it has ended)
            return False
        c, e, k, u = (wintypes.FILETIME() for _ in range(4))
        if not k32.GetProcessTimes(self.h, ctypes.byref(c), ctypes.byref(e), ctypes.byref(k), ctypes.byref(u)):
            return False
        born = round(((c.dwHighDateTime << 32) + c.dwLowDateTime) / 1e7 - 11644473600, 3)
        st = self.rec.get("start")
        return st is None or born == st

    def status(self) -> str:
        """The held process now: "live" / "gone" / "unknown" (see the class)."""
        if self.state != "live":
            return self.state
        if os.name == "nt":
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            if k32.WaitForSingleObject(self.h, 0) != 0x102:
                self.state = "gone"
        elif self._fd_ended():
            self.state = "gone"
        return self.state

    def signal(self, sig) -> bool:
        if self.status() != "live":
            return False
        try:
            if os.name == "nt":
                import ctypes
                from ctypes import wintypes
                k32 = ctypes.WinDLL("kernel32", use_last_error=True)
                k32.TerminateProcess.argtypes = [wintypes.HANDLE, wintypes.UINT]
                return bool(k32.TerminateProcess(self.h, 15))
            _pidfd_send_signal(self.fd, sig)           # (only through the handle: never by pid)
            return True
        except OSError:
            return False

    def close(self):
        if self.fd is not None:
            with contextlib.suppress(OSError):
                os.close(self.fd)
        if self.h:
            import ctypes
            from ctypes import wintypes
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            k32.CloseHandle.argtypes = [wintypes.HANDLE]
            k32.CloseHandle(self.h)


def supports_replace() -> bool:
    """Only Linux and Windows can hold the process handle needed to replace a running dashboard."""
    return platform.system() in ("Linux", "Windows")


def stop(rec: dict, wait: float = STOP_WAIT_S) -> bool:
    """End the dashboard process of a record proven this account's (verify; --replace). True when it has ended (seen
    ended through its handle, or its pid is another process now); False when it did not or cannot be targeted safely
    here (no pidfd: Linux < 5.3, macOS; Windows access refused) - the caller says to end it by hand. Its jobs run in
    processes of their own and go on. Signals only through a handle naming that one process (_Pinned)."""
    p = _Pinned(rec)
    try:
        st = p.status()
        if st != "live":
            return st == "gone"
        p.signal(signal.SIGTERM)                       # (Windows: TerminateProcess; elsewhere uvicorn's own shutdown)
        if hasattr(signal, "SIGCONT"):
            p.signal(signal.SIGCONT)                   # (a stopped process acts on the TERM only once continued)
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait:
            if p.status() == "gone":
                return True
            time.sleep(0.2)
        if hasattr(signal, "SIGKILL") and p.signal(signal.SIGKILL):
            t0 = time.monotonic()
            while time.monotonic() - t0 < 5:
                if p.status() == "gone":
                    return True
                time.sleep(0.2)
        return p.status() == "gone"
    finally:
        p.close()


class StartBusy(RuntimeError):
    """Another start of this account's dashboard holds the start lock for longer than a start waits."""


_LOCK_AT = 1 << 30                 # Windows: the byte locked (past the holder's note at the file's start, which stays readable)


def _try_lock(fd: int) -> bool:
    """An exclusive lock the system holds for this open file (never by the file's presence): released when the file is
    closed or the process ends however it ends - no stale lock to take over, no file to delete."""
    if os.name == "nt":
        import msvcrt
        import errno
        os.lseek(fd, _LOCK_AT, os.SEEK_SET)
        try:
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            return True
        except OSError as e:                # (held by another: EACCES / EDEADLOCK; anything else is a real failure)
            if e.errno in (errno.EACCES, errno.EDEADLK, getattr(errno, "EDEADLOCK", errno.EDEADLK)):
                return False
            raise
    import fcntl
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:                 # (held by another; ENOLCK, EOPNOTSUPP, ... are raised: never "busy")
        return False


def _unlock(fd: int):
    with contextlib.suppress(OSError):
        if os.name == "nt":
            import msvcrt
            os.lseek(fd, _LOCK_AT, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(fd, fcntl.LOCK_UN)


@contextlib.contextmanager
def starting(wait: float = START_WAIT_S, say=None):
    """One start at a time for this account on this machine, from the look for a running dashboard until the new one
    answers its own ping (it has published its record and claimed its project): two starts at once both found none and
    served side by side. An OS-held lock (flock / msvcrt.locking) on <private folder>/start-<host>.lock, a file that is
    never deleted: a start that ended in any way has given it back. Held by another start for longer than wait:
    StartBusy (never a start without it)."""
    p = os.path.join(_dir(), f"start-{_host_tag()}.lock")
    fd = os.open(p, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        t0 = time.monotonic()
        while not _try_lock(fd):
            if time.monotonic() - t0 > wait:
                raise StartBusy(f"Another start of your Celeris dashboard ({_holder(p)}) has not finished within "
                                f"{int(wait)} s. Wait for it, or end it, then start again.")
            if say is not None and time.monotonic() - t0 > 2.0:
                say(f"Another start of your Celeris dashboard ({_holder(p)}) is under way: waiting for it "
                    f"(at most {int(wait)} s) ...")
                say = None
            time.sleep(0.2)
        try:
            os.lseek(fd, 0, os.SEEK_SET)               # (who holds it, for the others' message)
            os.write(fd, json.dumps(dict(pid=os.getpid(), time=time.time())).encode().ljust(80))
        except OSError:
            pass
        try:
            yield
        finally:
            _unlock(fd)
    finally:
        os.close(fd)


def _holder(p: str) -> str:
    try:
        with open(p, encoding="utf-8") as f:
            pid = json.loads(f.read(200).strip() or "{}").get("pid")
        return f"process {int(pid)}" if pid else "a process of yours"
    except (OSError, ValueError, TypeError, AttributeError):
        return "a process of yours"


# ---------------------------------------------------------------------------------------------- Windows specifics
def windows_folder_problem(path: str) -> str:
    """Why a file or folder may not hold this account's private records on Windows ("" when it may): winacl.problem
    (its owner this account, no entry letting another account read or change it or what is made in it)."""
    from . import winacl
    return winacl.problem(path)


def records_problem() -> str:
    """Why this account's dashboard records cannot be trusted here ("" when they can): POSIX - webauth.private_dir
    checks the folder's owner and makes it 0700; Windows - windows_folder_problem."""
    try:
        d = _dir(create=True)
    except OSError as e:
        return f"the private folder cannot be used ({e})"
    return windows_folder_problem(d) if os.name == "nt" else ""


SHELLS = ("cmd.exe", "powershell.exe", "pwsh.exe", "bash.exe", "wsl.exe", "sh.exe", "zsh.exe", "nu.exe", "tcc.exe")


def started_without_a_shell(names: list[str]) -> bool:
    """Of the processes attached to this console (their program names), none is a shell: the window was made for this
    command (a shortcut, a double click) and closes with it - an error message would vanish unread."""
    return bool(names) and not any(n.replace("\\", "/").rsplit("/", 1)[-1].lower() in SHELLS for n in names)


def console_programs() -> list[str]:
    """The program files of the processes attached to this process's console (Windows), [] elsewhere or unknown."""
    if os.name != "nt":
        return []
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.OpenProcess.restype = wintypes.HANDLE
        k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.QueryFullProcessImageNameW.argtypes = [wintypes.HANDLE, wintypes.DWORD, wintypes.LPWSTR,
                                                   ctypes.POINTER(wintypes.DWORD)]
        pids = (wintypes.DWORD * 64)()
        n = k32.GetConsoleProcessList(pids, 64)
        out = []
        for pid in pids[:min(n, 64)]:
            h = k32.OpenProcess(0x1000, False, pid)
            if not h:
                continue
            try:
                buf, size = ctypes.create_unicode_buffer(1024), wintypes.DWORD(1024)
                if k32.QueryFullProcessImageNameW(h, 0, buf, ctypes.byref(size)):
                    out.append(buf.value)
            finally:
                k32.CloseHandle(h)
        return out
    except Exception:                                    # noqa: BLE001
        return []


def end_command(pid: int) -> str:
    """How a user ends a process by hand, in this system's shell."""
    return f"Stop-Process -Id {pid}" if os.name == "nt" else f"kill {pid}"
