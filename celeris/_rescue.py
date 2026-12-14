#!/usr/bin/env python3
# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris rescue: the update history, the guard that watches a dashboard restart after an update, and a way back that needs
nothing of Celeris itself. Standard library only, and never imports the package: it works when celeris/__init__.py, cli.py or the
dashboard no longer start.

    python /path/to/checkout/celeris/_rescue.py            what is checked out, the update history, what to do next
    python /path/to/checkout/celeris/_rescue.py back       the checkout back to the last commit a dashboard started on
    python /path/to/checkout/celeris/_rescue.py back COMMIT   ... to that commit (an earlier commit of the branch)
    python /path/to/checkout/celeris/_rescue.py latest     git pull --ff-only origin <branch> (origin's newest, a fix say)

`latest` is refused unless the administrator's machine-wide policy allows updates (siteconfig.py, `updates: allowed` or no
file; read from celeris/siteconfig.py beside this file, by its path: a policy that cannot be read refuses). `back` stays
allowed under every policy: it takes an update back, it never takes a new one.

`back` and `latest` follow the updater's rules (selfupdate.refusals / rollback): only this account's own checkout on a branch, no
local changes to tracked files, fast-forward or the taking back of one (git reset --keep to an earlier commit of the branch: the
newer commits stay on origin and in the reflog). Neither starts a dashboard: it prints the command the last one was started with.

History: <the checkout's git folder>/celeris-update-history.json, written by every update (dashboard, celeris update, this script)
and by the guard: entries {id, at, by, from, to, result, words, ...} and `good`, the commits a dashboard was seen serving on.

The guard (`guard CONFIG.json`, started by selfupdate.start_guard just before the exec of an update's restart; not by hand) runs
from a copy of this file in the user's cache folder, so neither the pull nor taking it back changes the code that runs it. It
waits up to `timeout` seconds for the restarted dashboard (same pid) to say it is serving (a marker file it writes once it
answers its own HTTP requests - its port alone says nothing: the exec keeps the listening socket open) and to answer GET
/api/project/update and /project with no server error (one that wrote the marker and then ended was stopped by someone, not a
failed start: left alone). If the process ends before that or hangs, it stops that pid (SIGTERM, then SIGKILL; by pid and its start time only, never a pattern), puts the checkout back to the commit before
the update (take_back), runs the pip command that restores the old install when pip ran, and starts the old command line again
(same arguments, environment and folder, a session of its own, its output to the same place: the guard holds the dashboard's
stdout / stderr). The entry in the history says what happened; the next dashboard shows it in its header.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import time

try:
    import fcntl
except ImportError:                          # (Windows: no lock; one writer at a time is then the caller's matter)
    fcntl = None

HISTORY = "celeris-update-history.json"
UPDATE_LOCK = "celeris-update.lock"
KEEP = 60                                    # entries kept
KEEP_GOOD = 20
RESTART_ENV = "CELERIS_WEB_RESTART"          # (selfupdate.RESTART_ENV)
# the relaunch's environment leaves out: the listening socket the exec kept (webapp.LISTEN_FD_ENV: its process is gone), GPU
# slots the dashboard held (selfupdate._HOLD_ENV)
NOT_RELAUNCHED = ("CELERIS_WEB_LISTEN_FD", "CELERIS_GPU_HELD", "CELERIS_GPU_SHARE", "CELERIS_GPU_HOLD_FDS",
                  "CELERIS_GPU_HOLD_DIR")
PULL_S, PIP_S = 180.0, 900.0
_SHA = re.compile(r"[0-9a-f]{40,64}")


# --------------------------------------------------------------------------------------------- git, from files where possible
def _env() -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_") or k in ("GIT_SSH_COMMAND", "GIT_SSH")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="true", SSH_ASKPASS="true", SSH_ASKPASS_REQUIRE="never", GCM_INTERACTIVE="never",
               GIT_EDITOR="true", GIT_MERGE_AUTOEDIT="no", LC_ALL="C", LANGUAGE="C")
    m = _siteconfig()
    if m is None or not m.may_check_updates():  # (no contact allowed, or the policy not known: a partial clone's local
        env.update(GIT_NO_LAZY_FETCH="1", GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="protocol.allow",   # command never
                   GIT_CONFIG_VALUE_0="never")  # fetches a missing object from its promisor remote; no transport runs)
    return env


def run(cmd, cwd=None, timeout=60.0, env=None):
    """(exit code, stdout, stderr); 127 missing program, 124 too slow (its group killed). No stdin, a session of its own."""
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=_env() if env is None else env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                             start_new_session=True)
    except OSError as e:
        return 127, "", f"{cmd[0]}: {e}"
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(p.pid, signal.SIGKILL)
        except (OSError, AttributeError):
            if os.name == "nt":                          # (what git started holds the pipes: ended with it)
                try:
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, timeout=15)
                except (OSError, subprocess.TimeoutExpired):
                    pass
            p.kill()
        try:
            out, err = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:
            out, err = "", ""
        return 124, out, (err + f"\nno answer after {timeout:.0f} s").strip()
    return p.returncode, out, err


def git(root, *args, timeout=60.0):
    return run(["git", "-C", root, *args], timeout=timeout)


_KEY = r"([\w.-]*?(?:token|password|passwd|pwd|secret)[\"']?)"
_SECRET_RULES = (                          # (pattern, replacement): scrub; over-redaction is the safe side
    (re.compile(r"([A-Za-z][\w+.-]*://)[^/\s@?#]+@"), r"\1"),                     # user:token@ of a URL's authority
    (re.compile(r"(?i)\b((?:proxy-)?authorization[\"']?\s*[:=]\s*)(?:([\"'])(?:\\.|(?!\2)[^\\\n])*\2|[^\r\n]*)"),
     r"\1[redacted]"),                                                            # the whole header value (Digest too)
    (re.compile(r"(?i)\b(x-celeris-password[\"']?\s*[:=]\s*[\"']?)[^\s'\",;]+"), r"\1[redacted]"),
    (re.compile(r"(?i)([?&;\s\"'{,(]|^)" + _KEY + r"(\s*[=:]\s*)([\"'])(?:\\.|(?!\4)[^\\\n])*\4"),
     r"\1\2\3\4[redacted]\4"),                                                    # a quoted value: quotes, escapes
    (re.compile(r"(?i)([?&;\s\"'{,(]|^)" + _KEY + r"(\s*[=:]\s*)(?![\"'\s])[^&\s'\"})]+"),
     r"\1\2\3[redacted]"),                                                         # token=x, password = x
)


def scrub(text: str) -> str:
    """No secret in words shown or kept (the update progress, its history, git's and pip's output, the dashboard's
    request lines): a URL's user:token@, Authorization / X-Celeris-Password headers, token= / password= values (query
    strings, command lines, config lines). The one redactor of the dashboard and the updater."""
    text = text or ""
    for rx, rep in _SECRET_RULES:
        text = rx.sub(rep, text)
    return text


def _read(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def git_dirs(root):
    """(the checkout's git folder, the common one), from files."""
    dot = os.path.join(root, ".git")
    if os.path.isdir(dot):
        return dot, dot
    m = re.match(r"gitdir:\s*(.+)", _read(dot).strip())
    if not m:
        return None
    g = os.path.normpath(os.path.join(root, m[1]))
    common = _read(os.path.join(g, "commondir")).strip()
    return g, (os.path.normpath(os.path.join(g, common)) if common else g)


def own(root) -> bool:
    if not hasattr(os, "getuid"):
        return True
    d = git_dirs(root)
    try:
        return all(os.stat(p).st_uid == os.getuid() for p in ([root] + ([d[1]] if d else [])))
    except OSError:
        return False


def head(root):
    """(branch or None, commit) by git."""
    code, out, _ = git(root, "rev-parse", "HEAD")
    commit = out.strip() if code == 0 else ""
    code, out, _ = git(root, "symbolic-ref", "-q", "--short", "HEAD")
    return (out.strip() or None) if code == 0 else None, commit


def tracked_changes(root):
    """[] when no tracked file differs from HEAD, else their names; None when git status failed."""
    code, out, _ = git(root, "-c", "core.fsmonitor=false", "status", "--porcelain", "--untracked-files=no")
    if code:
        return None
    return [ln[3:] for ln in out.splitlines() if ln.strip()]


def is_ancestor(root, a, b) -> bool:
    return git(root, "merge-base", "--is-ancestor", a, b)[0] == 0


def subject(root, commit) -> str:
    code, out, _ = git(root, "log", "-1", "--format=%s (%cs)", commit)
    return out.strip() if code == 0 else ""


def take_back(root, branch, expect, to):
    """The checkout back from `expect` (the commit an update moved it to) to `to`, with the updater's rules: this account's own
    checkout, still on `branch` at `expect`, no local changes to tracked files, `to` an earlier commit of the branch; git reset
    --keep (refuses rather than touch a changed file). (succeeded, words)."""
    if not own(root):
        return False, f"{root} is not this account's own checkout, so nothing was changed in it."
    if not (_SHA.fullmatch(to or "") and _SHA.fullmatch(expect or "")):
        return False, "There is no known commit to go back to."
    b, h = head(root)
    if b != branch:
        return False, f"The checkout is no longer on {branch} ({b or 'detached'}), so it was left as it is."
    if h == to:
        return True, f"The checkout is already at {to[:7]}."
    if h != expect:
        return False, f"The checkout moved since the update ({h[:7]}, not {expect[:7]}), so it was left as it is."
    ch = tracked_changes(root)
    if ch is None or ch:
        return False, ("git status failed" if ch is None else f"Local changes in {', '.join(ch[:4])}") + ", so the checkout was left as it is."
    if not is_ancestor(root, to, h):
        return False, f"{to[:7]} is not an earlier commit of {branch}, so the checkout was left as it is."
    code, out, err = git(root, "reset", "--quiet", "--keep", to)
    if code:
        return False, scrub((out + err).strip()) or "git reset failed"
    return True, f"The checkout was put back to {to[:7]}."


# --------------------------------------------------------------------------------------------- the history
def history_file(root):
    d = git_dirs(root)
    return os.path.join(d[1], HISTORY) if d else None


class _Lock:
    def __init__(self, path):
        self.path, self.fd = path + ".lock", None

    def __enter__(self):
        if fcntl is not None:
            try:
                self.fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o600)
                fcntl.flock(self.fd, fcntl.LOCK_EX)
            except OSError:
                self.fd = None
        return self

    def __exit__(self, *a):
        if self.fd is not None:
            os.close(self.fd)


def _load(path):
    try:
        with open(path) as f:
            d = json.load(f)
    except (OSError, ValueError):
        d = {}
    if not isinstance(d, dict):
        d = {}
    d.setdefault("entries", [])
    d.setdefault("good", [])
    return d


def _save(path, d):
    d["entries"] = d["entries"][-KEEP:]
    d["good"] = d["good"][-KEEP_GOOD:]
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as f:
            json.dump(d, f, indent=1)
        os.replace(tmp, path)
    except OSError:
        try:
            os.unlink(tmp)
        except OSError:
            pass


def read_history(root) -> dict:
    p = history_file(root)
    return _load(p) if p else dict(entries=[], good=[])


def record(root, **entry) -> str:
    """A new entry; its id. Words are scrubbed of URL credentials."""
    p = history_file(root)
    if not p:
        return ""
    entry.setdefault("at", time.time())
    entry["id"] = entry.get("id") or f"{int(entry['at'] * 1000)}-{os.getpid()}"
    if "words" in entry:
        entry["words"] = scrub(entry["words"])[-4000:]
    with _Lock(p):
        d = _load(p)
        d["entries"].append(entry)
        _save(p, d)
    return entry["id"]


def amend(root, eid, **fields):
    p = history_file(root)
    if not p or not eid:
        return
    if "words" in fields:
        fields["words"] = scrub(fields["words"])[-4000:]
    with _Lock(p):
        d = _load(p)
        for e in d["entries"]:
            if e.get("id") == eid:
                e.update(fields)
        _save(p, d)


def amend_if(root, eid, expect, **fields) -> bool:
    """amend, only while the entry's result is still `expect` (read and written under the history's lock): True when it
    was changed. A verdict written meanwhile (the guard's) is never overwritten."""
    p = history_file(root)
    if not p or not eid:
        return False
    if "words" in fields:
        fields["words"] = scrub(fields["words"])[-4000:]
    with _Lock(p):
        d = _load(p)
        e = next((x for x in d["entries"] if x.get("id") == eid), None)
        if e is None or e.get("result") != expect:
            return False
        e.update(fields)
        _save(p, d)
    return True


def mark_good(root, commit, how="served"):
    """commit started fine (a dashboard was seen serving on it); settles a "rollback_failed" to it (settle_rollback)."""
    p = history_file(root)
    if not p or not _SHA.fullmatch(commit or ""):
        return
    with _Lock(p):
        d = _load(p)
        d["good"] = [g for g in d["good"] if g.get("commit") != commit] + [dict(commit=commit, at=time.time(), how=how)]
        _save(p, d)
    settle_rollback(root, commit, how)


def settle_rollback(root, commit, how) -> int:
    """commit loads (how: "served", "guard", "checked"): an earlier "rollback_failed" entry whose reset to it was done (reset: True)
    - only its check after the reset failed - becomes "rolled_back", with why; only while the checkout is at commit (a dashboard
    still running an old commit says nothing of what is on disk). A refused reset stays as recorded. Entries settled."""
    p = history_file(root)
    if not p or not _SHA.fullmatch(commit or "") or head(root)[1] != commit:
        return 0
    n = 0
    with _Lock(p):
        d = _load(p)
        for e in d["entries"]:
            if e.get("result") == "rollback_failed" and e.get("reset") is True and e.get("from") == commit:
                e["result"] = "rolled_back"
                e["words"] = (f"{e.get('words') or ''}\n{commit[:7]} was seen loading at {_when(time.time())} ({how}): the rollback "
                              "worked, only the check right after it failed.")[-4000:]
                n += 1
        if n:
            _save(p, d)
    return n


def served_since(root, commit, t) -> bool:
    """A dashboard was seen serving on commit at or after time t (mark_good)."""
    return any(g.get("commit") == commit and float(g.get("at") or 0) >= t for g in read_history(root)["good"])


def last_good(root, below=None):
    """The newest commit a dashboard started on that is an earlier commit than `below` (HEAD): (commit, at) or (None, None)."""
    h = below or head(root)[1]
    d = read_history(root)
    seen = [(g["commit"], g.get("at") or 0) for g in d["good"]]
    seen += [(e["from"], e.get("at") or 0) for e in d["entries"] if _SHA.fullmatch(e.get("from") or "")]   # (it was running)
    for c, at in sorted(seen, key=lambda x: -x[1]):
        if c != h and is_ancestor(root, c, h):
            return c, at
    return None, None


# --------------------------------------------------------------------------------------------- processes and the port
def proc_start(pid):
    """(state, start time in clock ticks) of a process from /proc, or None when it is not there."""
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            s = f.read()
        rest = s[s.rindex(")") + 2:].split()
        return rest[0], int(rest[19])
    except (OSError, ValueError, IndexError):
        return None


def _thread_runs(pid, ticks) -> bool:
    """A thread of pid's process not ended. A thread other than the main one that calls execve (selfupdate.restart runs on the
    dashboard's "update" thread) has the kernel end the main thread first, which reads as a zombie in /proc/<pid>/stat until
    the exec'ing thread takes its pid over - longer on a loaded machine: the guard read it as the dashboard gone ("the
    dashboard process ended") while the restarted dashboard served, and marked the restart put back."""
    try:
        tids = os.listdir(f"/proc/{int(pid)}/task")
    except (OSError, ValueError):
        return False
    for t in tids:
        try:
            with open(f"/proc/{int(pid)}/task/{t}/stat") as f:
                s = f.read()
            if s[s.rindex(")") + 2:].split()[0] not in ("Z", "X"):
                st = proc_start(pid)            # (still the process whose start time was read: a pid freed by the zombie
                return st is not None and st[1] == ticks   # and given to a new process lists that one's tasks)
        except (OSError, ValueError, IndexError):
            continue
    st = proc_start(pid)                        # (the exec'ing thread may have taken the pid over while the list was read:
    return st is not None and st[0] not in ("Z", "X") and st[1] == ticks   # its own entry gone, the main one running;
                                                                           # the same start time: not a reused pid)


def alive(pid, start=None) -> bool:
    """The same process still there (not a zombie - a zombie main thread beside a running thread is a process still there,
    _thread_runs; start time as recorded, so a reused pid is not it)."""
    st = proc_start(pid)
    if st is None:
        if sys.platform == "win32":             # (os.kill(pid, 0) on Windows terminates the process: ask, never signal)
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.OpenProcess(0x00101000, False, int(pid))   # SYNCHRONIZE | PROCESS_QUERY_LIMITED_INFORMATION
            if not h:
                return False
            try:
                return k32.WaitForSingleObject(h, 0) == 0x102     # WAIT_TIMEOUT: still running
            finally:
                k32.CloseHandle(h)
        if not os.path.isdir("/proc"):
            try:
                os.kill(int(pid), 0)        # is-process-alive (POSIX without /proc, e.g. macOS)
                return True
            except OSError:
                return False
        return False
    return (st[0] not in ("Z", "X") or _thread_runs(pid, st[1])) and (start is None or st[1] == start)


def _signal(pid, start, sig) -> str:
    """sig to pid if it is still the process recorded: "sent", "gone", or "failed" (not signalled, still there). Linux:
    through a pidfd opened before the check, so the signal reaches the process checked, never one given its pid after;
    by number only where the kernel has no pidfd (and elsewhere)."""
    import errno
    if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
        try:
            fd = os.pidfd_open(int(pid))
        except ProcessLookupError:
            return "gone"
        except OSError as e:
            if e.errno != errno.ENOSYS:          # (too many files open, ...: not by number after an earlier check)
                return "failed"
            fd = None                            # (an old kernel: by number)
        if fd is not None:
            try:
                if not alive(pid, start):
                    return "gone"
                signal.pidfd_send_signal(fd, sig)
                return "sent"
            except ProcessLookupError:
                return "gone"
            except OSError:
                return "failed"
            finally:
                os.close(fd)
    try:
        os.kill(int(pid), sig)
        return "sent"
    except ProcessLookupError:
        return "gone"
    except OSError:
        return "failed"


def stop(pid, start, grace=10.0) -> str:
    """SIGTERM, then SIGKILL after grace, to this one process if it is still the one recorded."""
    for sig, wait in ((signal.SIGTERM, grace), (signal.SIGKILL, 5.0)):
        if not alive(pid, start):
            return ""
        got = _signal(pid, start, sig)
        if got == "gone":
            return ""
        if got == "failed":
            return f"pid {pid} could not be signalled"
        t0 = time.monotonic()
        while time.monotonic() - t0 < wait and alive(pid, start):
            time.sleep(0.2)
    return "" if not alive(pid, start) else f"pid {pid} could not be stopped"


def _connect_host(host):
    return {"0.0.0.0": "127.0.0.1", "::": "::1", "": "127.0.0.1"}.get(host, host)


def _get(scheme, host, port, path, accept, timeout):
    import http.client
    if scheme == "https":                    # (the dashboard's own certificate, often self-signed: only "does it answer")
        import ssl
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        c = http.client.HTTPSConnection(host, int(port), timeout=timeout, context=ctx)
    else:
        c = http.client.HTTPConnection(host, int(port), timeout=timeout)
    try:
        c.request("GET", path, headers={"Accept": accept, "User-Agent": "celeris-update-guard"})
        r = c.getresponse()
        r.read(200000)
        return r.status
    finally:
        c.close()


def answers(host, port, timeout=8.0):
    """(True, "") when the dashboard on host:port answers GET /api/project/update (200, or 401 behind a password) and /project with
    no server error, over http or https (the guard does not know which: both are tried); else (False, what it said)."""
    import http.client
    h = _connect_host(host)
    said = ""
    for scheme in ("http", "https"):
        try:
            for path, accept, ok in (("/api/project/update", "application/json", (200, 401)), ("/project", "text/html", None)):
                st = _get(scheme, h, port, path, accept, timeout)
                if (ok and st not in ok) or st >= 500:
                    return False, f"GET {path}: HTTP {st}"
            return True, ""
        except (OSError, http.client.HTTPException) as e:
            said = said or f"{type(e).__name__}: {e}"
            if isinstance(e, (socket.timeout, TimeoutError, ConnectionRefusedError)):
                break                        # (no answer at all: the other scheme would not answer either)
    return False, said


def port_free(host, port) -> bool:
    h = _connect_host(host)
    fam = socket.AF_INET6 if ":" in h else socket.AF_INET
    with socket.socket(fam) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host if host not in ("",) else "127.0.0.1", int(port)))
            return True
        except OSError:
            return False


# --------------------------------------------------------------------------------------------- the guard
def _say(text):
    try:
        print(f"celeris update guard: {text}", file=sys.stderr, flush=True)
    except (OSError, ValueError):
        pass


def _marker_ok(path, pid) -> bool:
    try:
        with open(path) as f:
            return int(json.load(f).get("pid") or 0) == int(pid)
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def guard(cfg_path, daemon=True) -> int:
    """See the module's docstring. cfg: root, branch, old, new, pid, start, host, port, argv, cwd, marker, timeout, pip_back, entry,
    relaunch_state. Its environment is the dashboard's (the relaunch's)."""
    with open(cfg_path) as f:
        cfg = json.load(f)
    if cfg.get("checkout_locked"):
        # The dashboard may exit before rollback finishes. Keep its open lock as stdin in the guard.
        gitdir, _ = git_dirs(cfg["root"])
        if not os.path.samestat(os.fstat(0), os.stat(os.path.join(gitdir, UPDATE_LOCK))):
            _say("Could not keep the checkout update lock.")
            return 1
    if daemon and hasattr(os, "fork") and os.fork() > 0:
        os._exit(0)                                     # (the dashboard waits only for this first process)
    root, pid, start, eid = cfg["root"], int(cfg["pid"]), cfg.get("start"), cfg.get("entry", "")
    old, new = cfg["old"], cfg["new"]
    t0, limit = time.monotonic(), float(cfg.get("timeout") or 120.0)
    why, served = "", False
    while True:
        if os.path.exists(cfg["marker"] + ".cancel"):   # (the exec failed: the old process goes on)
            _cleanup(cfg_path, cfg)
            return 0
        served = served or _marker_ok(cfg["marker"], pid)
        if not alive(pid, start):
            if served:                                  # (it got as far as serving: then stopped by someone, not a failed start)
                amend(root, eid, result="started", words="It served, then its process ended (stopped?) before the guard's check.")
                mark_good(root, new, "guard")
                _cleanup(cfg_path, cfg)
                return 0
            why = "the dashboard process ended"
            break
        if served:
            ok, said = answers(cfg["host"], cfg["port"])
            if ok:
                amend(root, eid, result="started", checked_s=round(time.monotonic() - t0, 1))
                mark_good(root, new, "guard")
                _cleanup(cfg_path, cfg)
                return 0
            why = said
        if time.monotonic() - t0 > limit:
            why = f"no answer on port {cfg['port']} after {limit:.0f} s" + (f" ({why})" if why else "")
            break
        time.sleep(0.5)
    words = [f"The dashboard did not start on {new[:7]}: {why}."]
    _say(words[0])
    if alive(pid, start):
        left = stop(pid, start)
        words.append(left or f"Stopped it (pid {pid}).")
    if old == new:                                  # (a restart asked for on the commit it ran: nothing to put back - edits
        ok, text = True, ("A restart on the commit it ran: nothing to put back, so the same code was started once "   # are
                          "more (if it does not start either, the code on disk is the cause).")                          # never touched)
    else:
        ok, text = take_back(root, cfg["branch"], new, old)
    words.append(text)
    if not ok:
        words.append(f"Not started again. Run: python {os.path.join(root, 'celeris', '_rescue.py')}")
        amend(root, eid, result="did_not_start", words=" ".join(words))
        _say(" ".join(words[1:]))
        _cleanup(cfg_path, cfg)
        return 1
    if cfg.get("pip_back"):
        code, text, offline = pip_back(cfg["pip_back"], root)
        words.append("pip put the old install back." if code == 0 else
                     (OFFLINE_PIP_FAILED + " " if offline else "") + f"pip did not put the old install back: {scrub(text)[-800:]}")
    t1 = time.monotonic()
    while time.monotonic() - t1 < 30 and not port_free(cfg["host"], cfg["port"]):
        time.sleep(0.5)
    if not port_free(cfg["host"], cfg["port"]):
        ok2, _ = answers(cfg["host"], cfg["port"])
        words.append("Something else answers on the port now, so the old command was not started again." if ok2 else
                     f"Port {cfg['port']} is still taken, so the old command was not started again.")
        amend(root, eid, result="put_back", running=ok2, words=" ".join(words))
        _cleanup(cfg_path, cfg)
        return 1
    env = {k: v for k, v in os.environ.items() if k not in NOT_RELAUNCHED}
    env[RESTART_ENV] = json.dumps(dict(cfg.get("relaunch_state") or {}, recovered=eid))
    try:
        p = subprocess.Popen(cfg["argv"], cwd=cfg.get("cwd") or None, env=env, stdin=subprocess.DEVNULL, start_new_session=True)
    except OSError as e:
        words.append(f"Starting the old command again failed: {e}")
        amend(root, eid, result="put_back", running=False, words=" ".join(words))
        _cleanup(cfg_path, cfg)
        return 1
    words.append(f"Started the dashboard again on {old[:7]} (pid {p.pid}).")
    amend(root, eid, result="put_back", new_pid=p.pid, words=" ".join(words))
    _say(" ".join(words[1:]))
    t2 = time.monotonic()
    while time.monotonic() - t2 < limit:
        if p.poll() is not None:
            amend(root, eid, running=False, words=" ".join(words + [f"It exited too (code {p.returncode}): run python {os.path.join(root, 'celeris', '_rescue.py')}"]))
            break
        if answers(cfg["host"], cfg["port"])[0]:
            amend(root, eid, running=True)
            mark_good(root, old, "guard")
            break
        time.sleep(0.5)
    _cleanup(cfg_path, cfg)
    return 0


def _cleanup(cfg_path, cfg):
    here = os.path.dirname(os.path.abspath(__file__))      # (the guard's own copy: code-<tag>/ with _rescue.py and siteconfig.py)
    mine = here if os.path.basename(here).startswith("code-") and os.path.dirname(cfg_path or "") == os.path.dirname(here) else None
    for p in (cfg_path, cfg.get("marker"), (cfg.get("marker") or "") + ".cancel",
              *((os.path.join(mine, n) for n in ("_rescue.py", "siteconfig.py")) if mine else ())):
        try:
            if p:
                os.unlink(p)
        except OSError:
            pass
    if mine:
        shutil.rmtree(mine, ignore_errors=True)


# --------------------------------------------------------------------------------------------- by hand
def _root_here() -> str:
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _when(t) -> str:
    try:
        return time.strftime("%Y-%m-%d %H:%M", time.localtime(float(t)))
    except (TypeError, ValueError):
        return "?"


def _import_check(root) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    code, out, err = run([sys.executable, "-c", "import celeris.webapp, celeris.scheduler"], cwd=root, timeout=300.0, env=env)
    if code == 0:
        return f"{sys.executable} imports the code on disk."
    last = [ln for ln in (out + err).strip().splitlines() if ln.strip()]
    return f"With {sys.executable} the code on disk does not import: {last[-1] if last else f'exit {code}'}"


def _last_command(root):
    for e in reversed(read_history(root)["entries"]):
        if e.get("argv"):
            return e["argv"], e.get("cwd")
    return None, None


def _restart_hint(root):
    argv, cwd = _last_command(root)
    if argv:
        import shlex
        print(f"\nStart the dashboard again (as it was started){f' in {cwd}' if cwd else ''}:\n  {' '.join(shlex.quote(a) for a in argv)}")
    else:
        print("\nThen start the dashboard again (celeris-web ...).")


def status(root) -> int:
    b, h = head(root)
    print(f"Celeris checkout {root}")
    if not h:
        print("  not a git checkout (or git is missing): nothing to do here")
        return 1
    print(f"  branch {b or '(detached)'} at {h[:7]} {subject(root, h)}")
    ch = tracked_changes(root)
    if ch:
        print(f"  local changes in {len(ch)} tracked file(s): {', '.join(ch[:6])}")
    d = read_history(root)
    if d["entries"]:
        print("\nUpdate history (newest last):")
        for e in d["entries"][-12:]:
            fr, to = (e.get("from") or "")[:7] or "?", (e.get("to") or "")[:7] or "?"
            print(f"  {_when(e.get('at'))}  {fr} -> {to}  {e.get('result', '?'):<14} {e.get('by', '')}")
            if e.get("words") and e.get("result") not in ("started", "updated"):
                print(f"      {e['words'][:400]}")
    else:
        print("\nNo update history in this checkout.")
    g, at = last_good(root, h)
    here = __file__ if os.path.isabs(__file__) else os.path.abspath(__file__)
    print("\nWhat you can do:")
    if g:
        print(f"  python {here} back      # back to {g[:7]} {subject(root, g)}, a dashboard started on it {_when(at)}")
    no = update_refused()
    if no:
        print(f"  ({no})")
    else:
        print(f"  python {here} latest    # git pull --ff-only origin {b or '<branch>'}: origin's newest (a fix, say)")
    print(f"  {_import_check(root)}")
    return 0


def back(root, to=None) -> int:
    b, h = head(root)
    if not b:
        print("The checkout is not on a branch: check one out by hand.")
        return 1
    if to:
        code, out, _ = git(root, "rev-parse", "--verify", "--quiet", f"{to}^{{commit}}")
        if code:
            print(f"{to} is not a commit here.")
            return 1
        to = out.strip()
    else:
        to, at = last_good(root, h)
        if not to:
            print("No earlier commit of this branch is known to have started: give one (python _rescue.py back COMMIT).")
            return 1
    ok, text = take_back(root, b, h, to)
    print(text)
    record(root, by="rescue", **{"from": h, "to": to}, result="back" if ok else "refused", words=text)
    if ok:
        print(f"  {subject(root, to)}")
        print(_import_check(root))
        print("If pyproject.toml's dependencies changed, run pip install -e . (or the dependencies) in the dashboard's environment.")
        _restart_hint(root)
    return 0 if ok else 1


def _siteconfig():
    """celeris/siteconfig.py (standard library only): the package's module when this process imported it, else loaded
    from the file beside this one by its path (never the package). None when it cannot be loaded."""
    m = sys.modules.get("celeris.siteconfig") or _SITE[0]
    if m is not None:
        return m
    try:
        import importlib.util
        p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "siteconfig.py")
        spec = importlib.util.spec_from_file_location("_celeris_siteconfig", p)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        _SITE[0] = m
        return m
    except Exception:                                    # noqa: BLE001 - refused then (fail closed)
        return None


_SITE = [None]


def offline_pip(cmd: list, env: dict) -> tuple[list, dict, bool]:
    """(cmd, env, offline) of a rollback's pip: when the administrator's policy allows no update (off, notify, or not
    known), with no package index and no network - --no-index, --no-build-isolation (no build requirements fetched),
    PIP_NO_INDEX, no pip or uv configuration file and none of the user's PIP_ / UV_ settings (an index or find-links URL),
    UV_OFFLINE for a uv pip. What is not installed already cannot be put back then; the caller says so."""
    if not update_refused():
        return list(cmd), dict(env), False
    env = {k: v for k, v in env.items() if not k.startswith(("PIP_", "UV_", "GIT_CONFIG")) and k.lower() not in _PROXY_ENV}
    env.update(PIP_NO_INDEX="1", PIP_CONFIG_FILE=os.devnull, PIP_NO_INPUT="1", PIP_DISABLE_PIP_VERSION_CHECK="1",
               UV_OFFLINE="1", UV_NO_CONFIG="1", GIT_TERMINAL_PROMPT="0",
               GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="protocol.allow", GIT_CONFIG_VALUE_0="never")
    for k in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY"):     # (a requirement given by URL, or a build backend's own request:
        env[k] = env[k.lower()] = DEAD_PROXY               #  refused at once by a proxy that is not there)
    cmd = list(cmd)
    at = cmd.index("install") + 1 if "install" in cmd else len(cmd)
    cmd[at:at] = ["--no-index", "--no-build-isolation"]
    return cmd, env, True


_PROXY_ENV = ("http_proxy", "https_proxy", "all_proxy", "no_proxy", "ftp_proxy")
DEAD_PROXY = "http://127.0.0.1:9"               # (the discard port, closed: every connection through it is refused)


def pip_back(cmd: list, root: str, timeout: float = PIP_S) -> tuple[int, str, bool]:
    """Run a rollback's pip (the guard's after a restart, celeris update's after a failed update) as offline_pip makes it:
    (exit code, its words, whether it ran offline)."""
    cmd, env, offline = offline_pip(cmd, dict(os.environ))
    code, out, err = run(cmd, cwd=root, timeout=timeout, env=env)
    return code, (out + err).strip(), offline


OFFLINE_PIP_FAILED = ("pip could not put the old install back without the network (the administrator's policy allows no "
                      "download), so the checkout was put back and the installed packages were left as they are: ask the "
                      "administrator to install the packages this commit needs.")


def update_refused() -> str:
    """Why an update (a pull) is refused by the administrator's policy, or "" (siteconfig.may_apply_updates)."""
    m = _siteconfig()
    if m is None:
        return ("The administrator's update policy could not be read (celeris/siteconfig.py beside this script is missing "
                "or broken), so no update is made.")
    try:
        if m.may_apply_updates():
            return ""
        return m.update_policy()["text"]
    except Exception as e:                               # noqa: BLE001 - fail closed
        return f"The administrator's update policy could not be read ({e}), so no update is made."


def latest(root) -> int:
    no = update_refused()
    if no:
        print(no)
        print(f"Going back to an earlier commit stays possible: python {os.path.abspath(__file__)} back")
        return 1
    b, h = head(root)
    if not b:
        print("The checkout is not on a branch: check one out by hand.")
        return 1
    if not own(root):
        print(f"{root} is not this account's own checkout.")
        return 1
    ch = tracked_changes(root)
    if ch is None or ch:
        print(f"Local changes in {', '.join((ch or ['?'])[:6])}: commit them or put them away by hand first.")
        return 1
    no = update_refused()                       # (again, just before the pull: the policy may have changed meanwhile)
    if no:
        print(no)
        return 1
    env = _env()
    env["GIT_SSH_COMMAND"] = (os.environ.get("GIT_SSH_COMMAND") or "ssh") + " -oBatchMode=yes -oConnectTimeout=8"
    code, out, err = run(["git", "-C", root, "pull", "--ff-only", "--no-rebase", "--no-recurse-submodules", "origin", b], timeout=PULL_S, env=env)
    text = scrub((out + err).strip())
    print(text)
    nb, nh = head(root)
    record(root, by="rescue", **{"from": h, "to": nh}, result="pulled" if code == 0 else "pull_failed", words=text)
    if code:
        print("The pull failed; nothing changed.")
        return 1
    print(f"At {nh[:7]} {subject(root, nh)}")
    print(_import_check(root))
    print("If pyproject.toml's dependencies changed, run pip install -e . (or the dependencies) in the dashboard's environment.")
    _restart_hint(root)
    return 0


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    os.environ.pop("CELERIS_OOM_ADJ", None)          # (oomguard.ENV: the dashboard it brings back keeps its own score)
    if argv[:1] == ["guard"] and len(argv) >= 2:
        return guard(argv[1], daemon="--no-fork" not in argv)
    root = _root_here()
    if "--root" in argv:
        i = argv.index("--root")
        root = os.path.abspath(argv[i + 1])
        del argv[i:i + 2]
    if argv[:1] in (["-h"], ["--help"], ["help"]):
        print(__doc__)
        return 0
    if not argv or argv[0] == "status":
        return status(root)
    if argv[0] == "back":
        return back(root, argv[1] if len(argv) > 1 else None)
    if argv[0] == "latest":
        return latest(root)
    print(f"unknown command {argv[0]!r}: status, back [COMMIT], latest")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
