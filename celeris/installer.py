# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Release installer: install folder, install.json, a clean environment for uv and the install steps. <prefix>/app is a
copy of the release (source "release") or, with --git, a git clone that the dashboard updates itself (git_app, source "git").
`python -m celeris.installer` (started by install.sh / install.bat) runs the guided install (install_flow.py).

Runs before any environment exists: standard library only (plus install_survey / install_build, also stdlib only)."""
from __future__ import annotations

import contextlib
import glob
import json
import ntpath
import os
import pathlib
import platform
import posixpath
import re
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

from . import install_shortcuts
from .install_build import Build, index_url, torch_requirement, torch_version
from .install_survey import System

RECORD = "install.json"
_PREVIOUS_RECORD = ".celeris-app-old-install.json"
_UV_KEEP = ("UV_NATIVE_TLS", "UV_SYSTEM_CERTS", "UV_HTTP_TIMEOUT")   # the only user uv settings that do not change what is installed
_JUNK = (".ds_store", "thumbs.db", "desktop.ini")      # one of these files (any size) does not make a folder non-empty
LOG = "install.log"         # the installer's own log: a folder holding only it (an install that stopped early) is empty
_LOG_LINE = "If you need help, send this file: {}"
PROBE = ".celeris-probe"   # the cluster test job's files in the prefix (install_flow): <PROBE>.sh / .out / .sched


def default_prefix(system: System, env: dict | None = None) -> str:
    """The default install folder for the system's OS (paths built for that OS, whatever the host)."""
    env = os.environ if env is None else env
    if system.os == "windows":
        base = env.get("LOCALAPPDATA")
        if not base:
            home = env.get("USERPROFILE") or os.path.expanduser("~")
            base = ntpath.join(home, "AppData", "Local")
        return ntpath.join(base, "Celeris")
    home = env.get("HOME") or os.path.expanduser("~")
    if system.os == "macos":
        return posixpath.join(home, "Library", "Application Support", "Celeris")
    xdg = env.get("XDG_DATA_HOME")
    return posixpath.join(xdg or posixpath.join(home, ".local", "share"), "celeris")


def target_state(prefix: str) -> str:
    """"empty" (missing, or only OS litter, install.log and the cluster test job's files), "celeris" (holds
    install.json) or "other"."""
    if not os.path.exists(prefix):
        return "empty"
    if not os.path.isdir(prefix):
        return "other"
    names = os.listdir(prefix)
    if RECORD in names:
        return "celeris"
    for n in names:
        p = os.path.join(prefix, n)
        mine = n.lower() in _JUNK or n == LOG or n.startswith(PROBE)   # a cluster test job's late files count as the log
        if not mine or not os.path.isfile(p):
            return "other"
    return "empty"


def read_record(prefix: str, *, name: str = RECORD) -> dict | None:
    """The install record, or None when there is none or it cannot be read."""
    try:
        with open(os.path.join(prefix, name), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) else None


def installed_cuda_uuids(*, unsupported: bool = False) -> frozenset[str]:
    """CUDA UUIDs identified by this install's probe, with the optional GPU- prefix removed."""
    prefix, env = os.path.split(os.path.abspath(sys.prefix))
    if env != "env":
        return frozenset()
    rec = read_record(prefix) or {}
    uuids = rec.get("unsupported_cuda_uuids" if unsupported else "supported_cuda_uuids")
    if not rec.get("complete") or not isinstance(uuids, list):
        return frozenset()
    return frozenset(uuid.removeprefix("GPU-") for uuid in uuids if isinstance(uuid, str) and uuid)


def cuda_blocked_rule():
    """Which CUDA cards this install's PyTorch build cannot run: a test taking one card's UUIDs (its own and, for a MIG
    slice, its card's; GPU- prefix optional) and returning True to skip it, or None when the record says nothing.
    A record with "unsupported_cuda_uuids" (even empty) skips a card any of whose UUIDs it lists; an older record with
    only "supported_cuda_uuids" keeps its meaning: a card none of whose UUIDs it lists is skipped."""
    prefix, env = os.path.split(os.path.abspath(sys.prefix))
    if env != "env":
        return None
    rec = read_record(prefix) or {}
    if not rec.get("complete"):
        return None

    def ids(uuids) -> frozenset[str]:
        return frozenset(u.removeprefix("GPU-") for u in uuids if isinstance(u, str) and u)

    deny = rec.get("unsupported_cuda_uuids")
    if isinstance(deny, list):
        bad = ids(deny)
        return (lambda card: bool(ids(card) & bad)) if bad else None
    allow = rec.get("supported_cuda_uuids")
    if isinstance(allow, list) and ids(allow):
        good = ids(allow)
        return lambda card: not ids(card) & good
    return None


def write_record(prefix: str, rec: dict, *, name: str = RECORD) -> None:
    """Write a record atomically using a temporary file in the same folder."""
    os.makedirs(prefix, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".install-", suffix=".tmp", dir=prefix)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=2, ensure_ascii=False)
            f.flush()
            os.fsync(f.fileno())
        if os.name == "posix":                     # mkstemp makes 0600; install.json gets the normal mode
            umask = os.umask(0)
            os.umask(umask)
            os.chmod(tmp, 0o644 & ~umask)
        os.replace(tmp, os.path.join(prefix, name))
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def clean_env(env: dict, prefix: str) -> dict:
    """A copy of env for running uv / pip and the GPU test: nothing from the user's Python setups, no CELERIS_DEVICE
    (the GPU test finds the device itself), uv's folders inside the prefix."""
    out = {k: v for k, v in env.items()
           if k not in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CELERIS_DEVICE")
           and not k.upper().startswith(("CONDA_", "PIP_"))
           and (not k.upper().startswith("UV_") or k.upper() in _UV_KEEP)}
    out["UV_PYTHON_INSTALL_DIR"] = os.path.join(prefix, "python")
    out["UV_CACHE_DIR"] = os.path.join(prefix, "cache")
    return out


def release_version(source_dir: str) -> str:
    """The version in <source_dir>/pyproject.toml."""
    with open(os.path.join(source_dir, "pyproject.toml"), encoding="utf-8") as f:
        text = f.read()
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    if not m:
        raise ValueError("no version in pyproject.toml")
    return m.group(1)


class InstallError(Exception):
    """A step failed; `message` is the plain sentence shown to the user."""

    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


class StepTimeout(InstallError):
    """A command ran longer than its timeout (it was stopped)."""


class Runner:
    """Runs install commands (argument lists, never a shell string) and appends all their output to install.log. They
    run in the prefix (never in the unpacked release, whose celeris/ folder Python would otherwise import)."""

    def __init__(self, prefix: str, env: dict, log_path: str):
        self.prefix, self.env, self.log_path = prefix, env, log_path

    def _cwd(self) -> str | None:
        return self.prefix if os.path.isdir(self.prefix) else None

    def _failure(self, step: str) -> InstallError:
        return InstallError(f"{step} did not finish. {_LOG_LINE.format(self.log_path)}")

    def _header(self, log, cmd: list[str], step: str) -> None:
        log.write(f"\n=== {step} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n$ {' '.join(cmd)}\n".encode("utf-8"))

    def run(self, cmd: list[str], step: str, on_line: Callable[[str], None] | None = None) -> int:
        """Run cmd (stdout and stderr together); each line goes to install.log as it arrives and to on_line."""
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        with open(self.log_path, "ab") as log:
            self._header(log, cmd, step)
            try:
                proc = subprocess.Popen(cmd, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                        stderr=subprocess.STDOUT, cwd=self._cwd())
            except OSError as e:
                log.write(f"{e}\n".encode("utf-8"))
                raise self._failure(step) from e
            for raw in proc.stdout:
                log.write(raw)
                log.flush()
                if on_line is not None:
                    on_line(raw.decode("utf-8", "replace").rstrip("\r\n"))
            code = proc.wait()
            log.write(f"[exit {code}]\n".encode("utf-8"))
        if code != 0:
            raise self._failure(step)
        return code

    def output(self, cmd: list[str], step: str, check: bool = True, timeout: float | None = None) -> str:
        """Run cmd and return its stdout; stderr goes to install.log only. check False: a non-zero exit returns the
        output too (a program that reports its failure on stdout: doctor --json). After timeout seconds the command is
        stopped and StepTimeout raised."""
        os.makedirs(os.path.dirname(self.log_path) or ".", exist_ok=True)
        with open(self.log_path, "ab") as log:
            self._header(log, cmd, step)
            try:
                done = subprocess.run(cmd, env=self.env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                                      stderr=subprocess.PIPE, timeout=timeout, cwd=self._cwd())
            except subprocess.TimeoutExpired as e:
                log.write((e.stdout or b"") + (e.stderr or b"") + f"[stopped after {timeout} s]\n".encode("utf-8"))
                raise StepTimeout(f"{step} did not finish. {_LOG_LINE.format(self.log_path)}") from e
            except OSError as e:
                log.write(f"{e}\n".encode("utf-8"))
                raise self._failure(step) from e
            log.write(done.stdout + done.stderr)
            log.write(f"[exit {done.returncode}]\n".encode("utf-8"))
        if check and done.returncode != 0:
            raise self._failure(step)
        return done.stdout.decode("utf-8", "replace")


def env_python(prefix: str) -> str:
    """The environment's Python executable."""
    if os.name == "nt":
        return os.path.join(prefix, "env", "Scripts", "python.exe")
    return os.path.join(prefix, "env", "bin", "python")


_NOT_COPIED = shutil.ignore_patterns(".git", ".celeris-bootstrap", "__pycache__", "*.pyc")


def _rmtree(path: str) -> None:
    """Remove a folder, also its read-only files (a git clone's objects on Windows); what cannot be removed stays."""
    def again(func, p, _exc):
        try:
            os.chmod(p, 0o700)
            func(p)
        except OSError:
            pass
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or not os.path.isdir(path):
        try:
            os.remove(path)
        except OSError:
            pass
        return
    if sys.version_info >= (3, 12):
        shutil.rmtree(path, onexc=again)
    else:
        shutil.rmtree(path, onerror=again)


def _project_folders(path: str) -> list[str]:
    """Find project databases anywhere in a tree without following directory links."""
    if not os.path.isdir(path) or os.path.islink(path) or os.path.isjunction(path):
        return []

    def unreadable(error):
        raise error

    projects = []
    for folder, dirs, files in os.walk(path, onerror=unreadable):
        dirs[:] = [name for name in dirs if not os.path.isjunction(os.path.join(folder, name))]
        if any(name.casefold() == "project.db" for name in files + dirs):
            projects.append(folder)
    return projects


def _keep_project_tree(path: str, report: Callable[[str], None], *, move: bool = False) -> bool:
    """Keep a whole tree when it contains a project or could not be checked for one."""
    try:
        projects = _project_folders(path)
    except OSError:
        projects = None
    if projects == []:
        return False
    dest = path
    if move:
        saved = tempfile.mkdtemp(prefix="kept-projects-", dir=os.path.dirname(path))
        dest = os.path.join(saved, os.path.basename(path))
        os.rename(path, dest)
    if projects is None:
        report(f" Kept {dest}. Check it for projects before removing it.")
    else:
        for project in projects:
            kept = dest if project == path else os.path.join(dest, os.path.relpath(project, path))
            report(f" Kept project at {kept}. Open it from this folder.")
    return True


def _remove_tree(path: str, report: Callable[[str], None]) -> None:
    if not _keep_project_tree(path, report, move=True):
        _rmtree(path)


def _swap_app(prefix: str, new: str, log_path: str, report: Callable[[str], None],
              original: dict | None = None) -> str:
    """Activate app.new and save the previous app and record until the install passes.
    A retry keeps the original app.old and its record while replacing the failed candidate."""
    app, old = os.path.join(prefix, "app"), os.path.join(prefix, "app.old")
    recover_swap(prefix, report=report)
    pending = os.path.isdir(old)
    had = os.path.lexists(app)
    if had and not pending:
        rec = read_record(prefix) or {}
        # A retry reads the candidate's install.json. Keep the record of the app being moved to app.old.
        write_record(prefix, rec if original is None else original, name=_PREVIOUS_RECORD)
        if rec.get("complete"):
            write_record(prefix, {**rec, "complete": False})
    try:
        if had and pending:
            _clear_tree(app, report)                 # (a git checkout as the failed candidate: kept, renamed)
            if os.path.lexists(app):
                raise OSError(f"{app} could not be removed")
        elif had:
            os.rename(app, old)
        os.rename(new, app)
    except OSError as e:
        recover_swap(prefix, report=report)
        raise InstallError("Celeris could not replace its files; close Celeris (the dashboard) and run install "
                           f"again. {_LOG_LINE.format(log_path)}") from e
    return app


def previous_record(prefix: str, fallback: dict) -> dict:
    """The kept app's record, with any repair or fallback required by the interrupted install."""
    snapshot = read_record(prefix, name=_PREVIOUS_RECORD)
    rec = dict(fallback if snapshot is None else snapshot)
    now = read_record(prefix) or {}
    if now.get("torch_repair"):
        rec["torch_repair"] = True
    for key in ("xpu_fallback", "gpu_fallback"):
        if key in now:
            rec[key] = now[key]
    return {**rec, "complete": False}


def recover_swap(prefix: str, *, report: Callable[[str], None] = print) -> None:
    """Put app.old and its record back when an interrupted rename left app missing.
    A complete install with app still in place can discard its backup, keeping any projects."""
    app, old = os.path.join(prefix, "app"), os.path.join(prefix, "app.old")
    if not os.path.isdir(old):
        return
    if not os.path.lexists(app):
        try:
            if os.path.isfile(os.path.join(prefix, _PREVIOUS_RECORD)):
                write_record(prefix, previous_record(prefix, read_record(prefix) or {}))
            os.rename(old, app)
        except OSError:
            pass
        else:
            _rmtree(os.path.join(prefix, _PREVIOUS_RECORD))
    elif (read_record(prefix) or {}).get("complete"):
        drop_previous(prefix, report=report)


def restore_previous(prefix: str, rec: dict, *, report: Callable[[str], None] = print) -> bool:
    """Restore app.old and its record after an upgrade or repair fails.
    Return False when there is no backup or it could not be restored."""
    app, old = os.path.join(prefix, "app"), os.path.join(prefix, "app.old")
    if not os.path.isdir(old):
        return False
    # a git checkout as the candidate is parked at once under its own preserved name (never app.new, which the next
    # install clears): a stop at any point leaves it there
    failed = _preserved_name(prefix) if os.path.lexists(os.path.join(app, ".git")) else os.path.join(prefix, "app.new")
    # a git checkout in app (the candidate) is taken out of use only when git sees nothing in it that would be lost
    unreadable = os.path.lexists(os.path.join(app, ".git")) and _clone_state(app) is None
    lost = [f"{app} holds a git folder that cannot be read."] if unreadable else clone_would_lose(app, None)
    if lost:
        report(" " + " ".join(lost) + f" The files installed before were not put back; they stay in {old}.")
        return False
    try:
        _clear_tree(os.path.join(prefix, "app.new"), report)
    except OSError:
        return False
    candidate = read_record(prefix)
    record_written = False
    try:
        if os.path.lexists(app):
            os.rename(app, failed)
        # Put the saved metadata in place before app.old disappears, so a retry can finish the same rollback.
        write_record(prefix, rec)
        record_written = True
        os.rename(old, app)
    except OSError:
        if not os.path.lexists(app) and os.path.isdir(failed):
            try:
                if record_written:
                    if candidate is None:
                        os.unlink(os.path.join(prefix, RECORD))
                    else:
                        write_record(prefix, candidate)
                os.rename(failed, app)
            except OSError:
                pass
        return False
    _rmtree(os.path.join(prefix, _PREVIOUS_RECORD))
    if os.path.basename(failed) == "app.new":
        _remove_tree(failed, report)
    elif os.path.lexists(failed):
        report(f" The checkout of the failed update was kept in {failed}; remove it when you no longer need it.")
    return True


def _preserved_name(prefix: str) -> str:
    """A new name app.failed-<time>[-k] in prefix for a git checkout the installer takes out of use."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dest, k = os.path.join(prefix, f"app.failed-{stamp}"), 1
    while os.path.lexists(dest):
        k += 1
        dest = os.path.join(prefix, f"app.failed-{stamp}-{k}")
    return dest


def _clear_tree(path: str, report: Callable[[str], None]) -> None:
    """Clear a staging folder (app.new) or a failed candidate (app): a git checkout is never removed - it may hold
    work git does not list (ignored files) - but renamed to app.failed-<time>; anything else is removed as before.
    OSError when a checkout could not be moved out of the way."""
    if not os.path.lexists(os.path.join(path, ".git")):
        _remove_tree(path, report)
        return
    dest = _preserved_name(os.path.dirname(path))
    os.rename(path, dest)
    report(f" A git checkout left in {path} was kept as {dest}; remove it when you no longer need it.")

def drop_previous(prefix: str, *, report: Callable[[str], None] = print) -> None:
    """Remove the app backup and its record after the new install passes, keeping any projects in the backup."""
    old = os.path.join(prefix, "app.old")
    _remove_tree(old, report)
    if not os.path.lexists(old):
        _rmtree(os.path.join(prefix, _PREVIOUS_RECORD))


def _replace_app(prefix: str, source: str, log_path: str, report: Callable[[str], None], original: dict) -> str:
    """Copy source to <prefix>/app: into app.new, then swap (_swap_app: the old app stays as app.old). A git checkout
    in app (an install from git) is replaced only when nothing in it would be lost (no local changes, no commits that
    origin lacks)."""
    lost = clone_would_lose(os.path.join(prefix, "app"), log_path)
    if lost:
        raise InstallError(" ".join(lost) + " Then run install again, or keep updating from git (install --git).")
    new = os.path.join(prefix, "app.new")
    try:
        _clear_tree(new, report)               # (a checkout an interrupted older run left there: kept)
    except OSError as e:
        raise InstallError(f"{new} holds a git checkout that could not be moved out of the way ({e}).") from e
    shutil.copytree(source, new, ignore=_NOT_COPIED)
    return _swap_app(prefix, new, log_path, report, original)


# ---- an install from git: <prefix>/app is a clone that the dashboard updates itself (selfupdate) ----

DEFAULT_GIT = "https://github.com/dzyla/celeris.git"
DEFAULT_BRANCH = "main"
T_LS_REMOTE, T_FETCH, T_CLONE = 45.0, 600.0, 1800.0      # seconds


def default_git_url(source: str) -> str:
    """origin of the checkout the installer runs from (read from its files: no git command), else DEFAULT_GIT."""
    from . import selfupdate as su
    dirs = su._git_dirs(os.path.abspath(source))
    url = su._origin_url(dirs[1]) if dirs else ""
    return su.clean_url(url) if url else DEFAULT_GIT


def url_problem(url: str) -> str:
    """Why a repository address cannot be used, in plain words ("" : it can). A user name with a password or token in
    the address would be stored in the clone's settings and shown in logs: refused."""
    if not url.strip():
        return "No repository address was given."
    if url.strip().startswith("-"):
        return f"{url} is not a repository address."
    m = re.match(r"^([a-zA-Z][a-zA-Z0-9+.-]*)://([^/@]*)@", url.strip())
    if m and (m[1].lower() in ("http", "https") or ":" in m[2]):
        return ("The repository address holds a user name or a token. Give it without them (for example "
                "https://github.com/dzyla/celeris.git); a private repository is then read with this computer's ssh key "
                "(git@github.com:... addresses) or a git credential helper.")
    return ""


def same_repository(a: str, b: str) -> bool:
    """Two addresses of one repository (a trailing / or .git, and a user:token@ of https, ignored)."""
    from . import selfupdate as su

    def norm(u: str) -> str:
        u = su.clean_url(u.strip()).rstrip("/")
        u = u[:-4] if u.endswith(".git") else u
        return os.path.normcase(os.path.normpath(u)) if os.path.isabs(u) else u
    return norm(a) == norm(b)


def _git_env() -> dict:
    """git that never asks (no terminal, no password prompt, ssh in batch mode), as the dashboard's updates run it."""
    from . import selfupdate as su
    env = su._git_env()
    env["GIT_SSH_COMMAND"] = su._ssh_batch(None)
    return env


def run_git(args: list[str], log_path: str | None, step: str, cwd: str | None = None,
            timeout: float = 60.0) -> tuple[int, str, str]:
    """(exit code, stdout, stderr) of git with args; the command and its output go to install.log."""
    from . import selfupdate as su
    code, out, err = su._run(["git", *args], cwd=cwd or tempfile.gettempdir(), timeout=timeout, env=_git_env())
    err = su.scrub(err)
    if log_path:
        try:
            os.makedirs(os.path.dirname(log_path) or ".", exist_ok=True)
            with open(log_path, "a", encoding="utf-8") as log:
                text = su.scrub(out) + err
                if text and not text.endswith("\n"):
                    text += "\n"
                command = su.scrub(" ".join(args))
                log.write(f"\n=== {step} ({time.strftime('%Y-%m-%d %H:%M:%S')}) ===\n$ git {command}\n"
                          f"{text}[exit {code}]\n")
        except OSError:
            pass
    return code, out, err


def git_failure(url: str, branch: str, code: int, err: str) -> str:
    """git's failure to reach a repository, in plain words (git's own last line goes to the log)."""
    from . import selfupdate as su
    low, shown = err.lower(), su.clean_url(url)
    if code == 127:
        return "git is not installed on this computer (or not on the PATH). Install git, then run install again."
    if "host key verification failed" in low:
        host = re.sub(r"^.*@", "", re.sub(r"^ssh://", "", shown)).split(":")[0].split("/")[0]
        return (f"ssh does not know the host key of {host} yet. Connect once by hand (ssh -T git@{host}) and confirm "
                "the key, or use the https address of the repository, then run install again.")
    if any(x in low for x in su._NEEDS_CREDENTIALS):
        return (f"The repository {shown} could not be read with this computer's credentials. A private repository needs "
                "this computer's ssh key added to the account that may read it (for git@... addresses) or a git "
                "credential helper (for https addresses), then run install again.")
    if code == 124:
        return f"The repository {shown} did not answer. Check the internet connection, then run install again."
    if "remote branch" in low and "not found" in low:
        return f"The repository {shown} has no branch {branch}."
    return f"The repository {shown} could not be read ({(err.strip().splitlines() or ['git failed'])[-1]})."


def check_repository(url: str, branch: str, log_path: str | None) -> str:
    """The commit at branch in the repository, asked without credentials prompts (git ls-remote, ssh in batch mode,
    short timeout). Raises InstallError in plain words."""
    bad = url_problem(url)
    if bad:
        raise InstallError(bad)
    code, out, err = run_git(["ls-remote", "--heads", "--", url, f"refs/heads/{branch}"], log_path,
                             "Checking the repository", timeout=T_LS_REMOTE)
    if code:
        raise InstallError(git_failure(url, branch, code, err))
    if not out.split():
        from . import selfupdate as su
        raise InstallError(f"The repository {su.clean_url(url)} has no branch {branch}.")
    return out.split()[0]


def _clone_state(app: str) -> dict | None:
    """selfupdate.install of <prefix>/app when it is a git checkout, else None."""
    if not os.path.lexists(os.path.join(app, ".git")):
        return None
    from . import selfupdate as su
    inst = su.install(app)
    return inst if inst["kind"] == "checkout" else None


def clone_would_lose(app: str, log_path: str | None) -> list[str]:
    """Why replacing the git checkout in app would lose work (local changes, untracked files, commits on HEAD, any
    local branch, tag or stash that no remote has, or a check that failed), in plain words; [] when app is no checkout
    or nothing would be lost."""
    inst = _clone_state(app)
    if inst is None:
        return []
    if not inst["owner_ok"]:
        return [f"{app} belongs to {inst['owner']}: only that account can change it."]
    out = []
    # --untracked-files=all: a user's status.showUntrackedFiles=no must not hide new files from this check
    code, st, err = run_git(["-C", app, "-c", "core.fsmonitor=false", "status", "--porcelain",
                             "--untracked-files=all"], log_path, "Looking for local changes")
    if code:
        out.append(f"git status failed in {app}: {err.strip()}")
    elif st.strip():
        names = [ln[3:] for ln in st.splitlines()]
        out.append(f"{app} has local changes in {len(names)} file{'s' * (len(names) != 1)} "
                   f"({', '.join(names[:4])}{', ...' if len(names) > 4 else ''}). Commit and push them, or put them "
                   "away by hand: the installer does not remove them.")
    # one checked count: HEAD and every ref (branches, tags, the stash, notes) against every remote-tracking ref; no
    # remote refs - every commit counts; a failed count refuses
    code, n, err = run_git(["-C", app, "rev-list", "--count", "HEAD", "--all", "--not", "--remotes"], log_path,
                           "Looking for local commits")
    k = int(n.strip()) if code == 0 and n.strip().isdigit() else -1
    if k < 0:
        out.append(f"The installer could not check {app} for local commits ({(err.strip().splitlines() or ['git failed'])[-1]}).")
    elif k:
        out.append(f"{app} has {k} local commit{'s' * (k != 1)} that no remote has (on any branch, tag or stash). "
                   "Push them, or remove them by hand: the installer does not remove them.")
    return out


def git_app(prefix: str, url: str, branch: str, log_path: str | None, *,
            report: Callable[[str], None] = print,
            before_merge: Callable[[str, str], None] | None = None) -> dict:
    """<prefix>/app as a clone of url at branch: a clone of the same repository and branch is fetched and fast-forwarded
    (never reset: local changes or commits refuse an update as the dashboard's update does); anything else (a release
    copy, another repository or branch, nothing) is replaced by a new clone, swapped in as a release copy is, and only
    when nothing would be lost. Runs only git (no code from the repository). Returns {commit, before, behind, ahead,
    how: "cloned" / "updated" / "up_to_date"}. before_merge records the two revisions before the live checkout moves,
    so a failed dependency install or GPU test can restore it. Raises InstallError in plain words."""
    from . import selfupdate as su
    bad = url_problem(url)
    if bad:
        raise InstallError(bad)
    app = os.path.join(prefix, "app")
    inst = _clone_state(app)
    if inst is not None and same_repository(inst["origin"], url) and inst["branch"] == branch:
        return _update_clone(inst, branch, log_path, before_merge)
    if inst is None and os.path.lexists(os.path.join(app, ".git")):
        raise InstallError(f"{app} holds a git folder that cannot be read. Move it away, then run install again.")
    lost = clone_would_lose(app, log_path)
    if lost:
        raise InstallError(" ".join(lost) + " Then run install again.")
    new = os.path.join(prefix, "app.new")
    try:
        _clear_tree(new, report)               # (a checkout an interrupted older run left there: kept)
    except OSError as e:
        raise InstallError(f"{new} holds a git checkout that could not be moved out of the way ({e}).") from e
    code, _, err = run_git(["clone", "--branch", branch, "--no-recurse-submodules", "--", url, new], log_path,
                           "Getting Celeris from git", cwd=prefix, timeout=T_CLONE)
    if code:
        _remove_tree(new, report)
        raise InstallError(git_failure(url, branch, code, err))
    old = inst["head"] if inst else ""
    _swap_app(prefix, new, log_path, report)
    head = su._head(*su._git_dirs(app))[1]
    return dict(commit=head, before=old, behind=0, ahead=0, how="cloned")


def _update_clone(inst: dict, branch: str, log_path: str | None,
                  before_merge: Callable[[str, str], None] | None) -> dict:
    from . import selfupdate as su
    app, before = inst["root"], inst["head"]
    if not inst["owner_ok"] or not inst["writable"]:
        raise InstallError(" ".join(su.refusals(inst)) + " Then run install again.")
    ref = f"refs/remotes/origin/{branch}"
    code, _, err = run_git(["-C", app, "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "origin",
                            f"+refs/heads/{branch}:{ref}"], log_path, "Getting Celeris from git", timeout=T_FETCH)
    if code:
        raise InstallError(git_failure(inst["origin"], branch, code, err))
    code, out, err = run_git(["-C", app, "rev-list", "--left-right", "--count", f"HEAD...{ref}"], log_path,
                             "Comparing with origin")
    if code:
        raise InstallError(f"git could not compare {app} with origin ({err.strip()}).")
    ahead, behind = (int(x) for x in out.split())
    res = dict(commit=before, before=before, behind=behind, ahead=ahead, how="up_to_date")
    state = "diverged" if ahead and behind else "ahead" if ahead else "behind" if behind else "up_to_date"
    problems = su.refusals(inst, dict(state=state, ahead=ahead, behind=behind))
    if problems:
        raise InstallError(" ".join(problems) + " Then run install again.")
    if not behind:
        return res
    target = ref
    if before_merge is not None:
        code, out, _ = run_git(["-C", app, "rev-parse", "--verify", ref], log_path, "Reading the update revision")
        if code:
            raise InstallError(f"Git could not read the update revision in {app}. Run install again.")
        target = out.strip()
        before_merge(before, target)
    code, _, err = run_git(["-C", app, "merge", "--ff-only", "--no-edit", target], log_path, "Updating Celeris from git",
                           timeout=T_FETCH)
    if code:
        raise InstallError(f"git could not fast-forward {app} ({(err.strip().splitlines() or ['?'])[-1]}). "
                           "Nothing was changed in it; run install again.")
    head = su._head(*su._git_dirs(app))[1]
    return dict(res, commit=head, how="updated")


def restore_git_head(prefix: str, branch: str, before: str, after: str) -> tuple[bool, str]:
    """Restore the fast-forward after a failed reinstall, preserving any changes made meanwhile."""
    from . import selfupdate as su
    inst = su.install(os.path.join(prefix, "app"))
    if inst["branch"] != branch:
        return False, "The checkout changed branches."
    return su.rollback(inst, before, expect=after)


def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S")


# Every uv command reads no uv.toml / pyproject settings (--no-config); the environment's Python is uv's own copy in
# <prefix>/python (UV_PYTHON_INSTALL_DIR), never a Python found on the computer. --python-preference: uv 0.5 has no
# --managed-python.
NO_CONFIG = "--no-config"
MANAGED_PYTHON = ["--python-preference", "only-managed"]
MAC_ARM_PYTHON = "cpython-3.12-macos-aarch64-none"   # Apple Silicon: the arm64 Python also when uv itself runs under Rosetta


PYTHON_VERSION = "3.12"           # the one Python the environment has (pyproject's requires-python, CI)
_VERSION_CMD = "import sys; print('%d.%d' % sys.version_info[:2])"


def env_python_version(prefix: str, runner) -> str | None:
    """The environment's Python version ("3.12"): None when it has no Python, "" when that Python does not answer."""
    py = env_python(prefix)
    if not os.path.exists(py):
        return None
    try:
        text = runner.output([py, "-I", "-c", _VERSION_CMD], "Reading the Python version", check=False, timeout=60)
    except InstallError:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if re.fullmatch(r"\d+\.\d+", ln.strip())]
    return lines[-1] if lines else ""


_TORCH_IMPORT = "import torch; print(torch.__version__)"
_TORCH_META = "import importlib.metadata as m; print(m.version('torch'))"
# torch/version.py read as text (PyPI wheels' metadata has no "+cu128"), else the metadata; torch is not imported
_TORCH_BUILD = ("import importlib.metadata as m, importlib.util as u, os, re\n"
                "v = None\n"
                "try:\n"
                "    s = u.find_spec('torch')\n"
                "    t = open(os.path.join(os.path.dirname(s.origin), 'version.py'), encoding='utf-8').read()\n"
                "    v = re.search(r'^__version__\\s*(?::\\s*str\\s*)?=\\s*[\\x27\\x22]([^\\x27\\x22]+)', t, re.M)\n"
                "except Exception:\n"
                "    pass\n"
                "print(v.group(1) if v else m.version('torch'))")


def macos_version() -> str:
    """This Mac's version ("13.6.1"); "" on other systems."""
    return platform.mac_ver()[0] if sys.platform == "darwin" else ""


def installed_torch(prefix: str, runner) -> str:
    """The PyTorch version the environment imports ("2.11.0+cu130"); "" when it has no Python or torch does not import."""
    py = env_python(prefix)
    if not os.path.exists(py):
        return ""
    try:
        text = runner.output([py, "-I", "-c", _TORCH_IMPORT], "Reading the installed PyTorch", check=False, timeout=300)
    except InstallError:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if re.fullmatch(r"\d+\.\d+[\w.+-]*", ln.strip())]
    return lines[-1] if lines else ""


ENVCHECK = os.path.join(os.path.dirname(os.path.abspath(__file__)), "install_envcheck.py")
ENVCHECK_TIMEOUT_S = 900          # thousands of files on a slow external drive, then one import
FAT_FILESYSTEMS = ("msdos", "exfat", "vfat", "fat", "fat12", "fat16", "fat32")
COPY_FILESYSTEMS = FAT_FILESYSTEMS + ("fuseblk",)     # (Linux exFAT through FUSE; NTFS-3g too: copies are harmless)


@dataclass
class EnvCheck:
    """install_envcheck's answer: the distributions there, the broken ones (a RECORD'ed file missing, or METADATA uv
    cannot read), ours (what the installer installs: Celeris' requirements, transitively), torch_side (PyTorch's,
    from its index) and the import of celeris.cli (None: not run or Python stopped in it; {}: it imports)."""
    dists: list
    broken: list
    ours: list
    torch_side: list
    torch_known: bool = True
    editable: list = field(default_factory=list)
    cli: dict | None = None
    versions: dict = field(default_factory=dict)      # {name: version} of the readable dist-infos
    unrecorded: list = field(default_factory=list)     # dist-infos without a readable RECORD (files not checkable)
    unrecorded_tops: dict = field(default_factory=dict)  # {name: top-level modules} of those

    @property
    def ours_broken(self) -> list:
        """The broken packages the installer installs itself: the only ones it repairs."""
        return [b for b in self.broken if b["name"] in self.ours]

    @property
    def others_broken(self) -> list:
        """Broken packages the installer did not install (extras, seeded pip, the user's own): left as they are."""
        return [b for b in self.broken if b["name"] not in self.ours]

    @property
    def incomplete(self) -> bool:
        return bool(self.ours_broken)

    def cli_owner(self) -> dict | None:
        """The broken package of ours whose missing files hold the module celeris.cli's ModuleNotFoundError names
        ("nvidia.cudnn": nvidia-cudnn's, not another nvidia-* package's), else None. A dist-info without a readable
        RECORD (an install stopped before its files) owns the module of its own name."""
        missing = (self.cli or {}).get("missing") or ""      # (set only for a module not found)
        if not missing:
            return None
        owner = next((b for b in self.ours_broken if missing in (b.get("modules") or [])
                      or ("." not in missing and not b.get("listed") and b.get("unreadable")
                          and (b["name"] == norm(missing) or missing in (b.get("tops") or [])))), None)
        if owner:
            return owner
        top = missing.split(".")[0]          # a package of ours without RECORD (its files cannot be checked)
        name = next((n for n, tops in self.unrecorded_tops.items() if n in self.ours and top in tops), None)
        return ({"name": name, "why": f"its module {missing} is missing and it has no file list (RECORD)",
                 "unreadable": False, "listed": 0, "tops": [top], "modules": [missing], "dist_info": ""}
                if name else None)

    def summary(self, most: int = 3) -> str:
        """One plain phrase: "matplotlib is missing; scipy: 3 of its 900 files are missing (...)"."""
        owner, items = self.cli_owner(), []
        if owner:
            items.append(f"{self.cli['missing']} is missing")
        items += [f"{b['name']}: {b['why']}" for b in self.ours_broken if b is not owner]
        more = len(items) - most
        return "; ".join(items[:most]) + (f"; and {more} more" if more > 0 else "")


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def check_environment(prefix: str, runner, imports: bool = True) -> EnvCheck | None:
    """Check the environment's packages in its own Python (install_envcheck.py): None when it has no Python or the
    check gave no answer (a dry run, a timeout). Python stopping in the import of celeris.cli keeps the packages'
    answer with cli None."""
    py = env_python(prefix)
    if not os.path.exists(py):
        return None
    try:
        text = runner.output([py, "-I", ENVCHECK, "--pyproject", os.path.join(prefix, "app", "pyproject.toml"),
                              "--cache", os.path.join(prefix, "cache")] + ([] if imports else ["--no-imports"]),
                             "Checking the Python environment", check=False, timeout=ENVCHECK_TIMEOUT_S)
    except InstallError:
        return None
    result, cli = None, None
    for ln in text.splitlines():
        try:
            obj = json.loads(ln)
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("result"), dict):
            result = obj["result"]
        elif isinstance(obj, dict) and isinstance(obj.get("cli"), dict):
            cli = obj["cli"]
    if result is None:
        return None
    return EnvCheck(list(result.get("dists") or []), list(result.get("broken") or []), list(result.get("ours") or []),
                    list(result.get("torch_side") or ["torch"]), bool(result.get("torch_known", True)),
                    list(result.get("editable") or []), cli, dict(result.get("versions") or {}),
                    list(result.get("unrecorded") or []), dict(result.get("unrecorded_tops") or {}))


def log_note(runner, text: str) -> None:
    """A line in the runner's install.log (a runner without a log: nothing)."""
    path = getattr(runner, "log_path", None) or getattr(getattr(runner, "runner", None), "log_path", None)
    if not isinstance(path, str):
        return
    try:
        with open(path, "a", encoding="utf-8") as f:
            f.write(text + "\n")
    except OSError:
        pass


def _user_torch(installed: str, build: Build, record: dict) -> bool:
    """A PyTorch of another index than this install's ("+cu134" on a cu132 install) while the record's build is this
    one: installed by the user, never replaced (torch_step's rule; a build switch or a recorded repair replaces it)."""
    tag = installed.partition("+")[2]
    old = record.get("build") if isinstance(record.get("build"), dict) else None
    return bool(tag and build.index and tag != build.index and old is not None and old.get("index") == build.index
                and not record.get("torch_repair"))


def torch_metadata_version(prefix: str, runner) -> str:
    """PyTorch's version from its metadata ("" when it has none), without importing it."""
    py = env_python(prefix)
    if not os.path.exists(py):
        return ""
    try:
        text = runner.output([py, "-I", "-c", _TORCH_BUILD], "Reading the installed PyTorch", check=False, timeout=120)
    except InstallError:
        return ""
    lines = [ln.strip() for ln in text.splitlines() if re.fullmatch(r"\d+\.\d+[\w.+-]*", ln.strip())]
    return lines[-1] if lines else ""


def current_torch(prefix: str, runner, build: Build, found: EnvCheck | None) -> str:
    """installed_torch; a PyTorch of another index that does not import (one of its requirements broken) is still the
    user's: its version from its metadata, so that torch_step and the repair keep it."""
    installed = installed_torch(prefix, runner)
    if installed:
        return installed
    # (no check answer, a timeout: the metadata read directly, so a user's PyTorch is never taken as missing)
    meta = str(found.versions.get("torch") or "") if found else torch_metadata_version(prefix, runner)
    return meta if _user_torch(meta, build, read_record(prefix) or {}) else ""


@dataclass
class RepairPlan:
    torch_requirement: str | None = None     # the PyTorch step runs with it (None: no repair needs that step)
    torch_again: list = field(default_factory=list)   # --reinstall-package in the PyTorch step (from its index)
    again: list = field(default_factory=list)          # --reinstall-package in the Celeris step
    kept: list = field(default_factory=list)           # broken packages of a PyTorch installed by the user


def repair_plan(found: EnvCheck, build: Build, installed: str, requirement: str | None = None,
                record: dict | None = None) -> RepairPlan:
    """How the broken packages of ours are installed again. PyTorch's own (transitively) through the PyTorch step
    from its index: with the step's own requirement, else the installed version, and never for a PyTorch the user
    installed from another index. The others with the Celeris step (uv reinstalls a dist-info it cannot read that it
    is asked to reinstall; one it stops on is removed by uv_step)."""
    broken = found.ours_broken
    names = {b["name"] for b in broken}
    side = set(found.torch_side) | {"torch"}
    plan = RepairPlan()
    torch_names = names & side
    if torch_names and _user_torch(installed, build, record or {}):
        plan.kept, torch_names = sorted(torch_names), set()
    if torch_names:
        plan.torch_requirement = requirement or (f"torch=={installed}" if installed
                                                 else torch_requirement(build.index, macos_version()))
        plan.torch_again = sorted(torch_names)
    plan.again = sorted(names - side - {"celeris"} - set(found.editable))
    return plan


def _remove_unreadable(prefix: str, folders: list) -> None:
    """Remove dist-info folders uv cannot read: only inside <prefix>/env."""
    env_dir = os.path.realpath(os.path.join(prefix, "env"))
    for folder in folders:
        path = os.path.realpath(folder or "")
        if path.endswith(".dist-info") and path.startswith(env_dir + os.sep) and os.path.isdir(path):
            _rmtree(path)


# uv's error for a dist-info it cannot read names its METADATA: "failed to open file `<...>/x-1.0.dist-info/METADATA`"
# (missing), "Failed to parse `METADATA` file: <...>/x-1.0.dist-info/METADATA" (empty, no Name); other wording: a
# path without spaces
_UNREADABLE_IN_UV = (re.compile(r"`([^`]+?\.dist-info)[\\/]METADATA`"),
                     re.compile(r"file: (.+?\.dist-info)[\\/]METADATA\s*$", re.M),
                     re.compile(r"([^\s`'\"]+\.dist-info)[\\/]METADATA"))


def uv_step(runner, cmd: list[str], step: str, prefix: str, found: EnvCheck | None,
            report: Callable[[str], None], spare=()) -> int:
    """runner.run(cmd, step); when uv stops on a dist-info it cannot read that the check found unreadable, uv's error
    names it as part of what it installs: that folder is removed and the step runs again (uv installs the package).
    A package uv names but the check did not find unreadable, one in spare (a user's PyTorch's), or a dist-info
    outside the environment, stops as before."""
    unreadable = {os.path.realpath(b["dist_info"]) for b in (found.broken if found else [])
                  if b.get("unreadable") and b["name"] not in set(spare)}
    log_path = getattr(runner, "log_path", None) or getattr(getattr(runner, "runner", None), "log_path", None)
    while True:
        try:
            start = os.path.getsize(log_path) if isinstance(log_path, str) and os.path.exists(log_path) else 0
        except OSError:
            start = 0
        try:
            return runner.run(cmd, step)
        except InstallError:
            if not unreadable or not isinstance(log_path, str):
                raise
            try:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    f.seek(start)
                    said = f.read()
            except OSError:
                raise
            said_paths = [m for rx in _UNREADABLE_IN_UV for m in rx.findall(said)]
            named = {os.path.realpath(p) for m in said_paths
                     for p in (m, os.path.join(prefix, m))} & unreadable      # (absolute; or relative: either base)
            if not named:
                raise
            report(" uv cannot read the package records of "
                   f"{', '.join(sorted(os.path.basename(n) for n in named))}: they are installed again.")
            _remove_unreadable(prefix, sorted(named))
            unreadable -= named


def torch_command(prefix: str, uv: str, build: Build, requirement: str, reinstall=(), pins: str | None = None) -> list[str]:
    """uv's install of PyTorch from the build's index; reinstall: the packages uv installs again; pins: a constraints
    file (write_build_pins), given relative to the prefix (the runner's folder: no space of the path split)."""
    cmd = [uv, "pip", "install", NO_CONFIG, "--python", env_python(prefix), requirement]
    if build.index:
        cmd += ["--index-url", index_url(build.index)]
    if pins:
        cmd += ["--constraint", os.path.relpath(pins, prefix)]
    for name in reinstall:
        cmd += ["--reinstall-package", name]          # uv keeps an installed torch of that version, whatever its build
    return cmd


def _reinstall_flags(names) -> list[str]:
    return [x for n in sorted(names) for x in ("--reinstall-package", n)]


def spared(found: EnvCheck | None, build: Build, installed: str, record: dict) -> set:
    """Packages never removed or replaced: a user's PyTorch's own (torch_step keeps that PyTorch)."""
    return set(found.torch_side) | {"torch"} if found and _user_torch(installed, build, record) else set()


def repair_environment(prefix: str, build: Build, runner, uv: str, found: EnvCheck,
                       report: Callable[[str], None]) -> RepairPlan:
    """Install the broken packages of ours again (repair_plan); returns the plan."""
    installed = current_torch(prefix, runner, build, found)
    record = read_record(prefix) or {}
    plan = repair_plan(found, build, installed, record=record)
    spare = spared(found, build, installed, record)
    if plan.kept:
        report(f" PyTorch {installed} was installed by you from another index, so its packages are left as they are: "
               f"{', '.join(plan.kept)}.")
    if plan.torch_requirement:
        uv_step(runner, torch_command(prefix, uv, build, plan.torch_requirement, plan.torch_again),
                "Installing PyTorch", prefix, found, report, spare)
    write_pins(prefix)                        # (also an environment made before the pins: written again)
    uv_step(runner, editable_command(prefix, uv) + _reinstall_flags(plan.again), "Installing Celeris", prefix, found,
            report, spare)
    return plan


def delete_env_advice(prefix: str) -> str:
    """What to do with an environment that stays incomplete: delete <prefix>/env, after moving out any project kept
    in it (the installer's own removals keep them too: _remove_tree). A tree that cannot be read whole may hold one."""
    env_dir = os.path.join(prefix, "env")
    try:
        projects = _project_folders(env_dir)
    except OSError:
        projects = None
    if projects is None:
        first = (f"The folder {env_dir} could not be read completely: move out any project you keep in it, then "
                 "delete it")
    elif projects:
        first = (f"Move {'the project' if len(projects) == 1 else 'the projects'} in it out first "
                 f"({', '.join(projects)}), then delete the folder {env_dir}")
    else:
        first = f"Delete the folder {env_dir} (it holds the Python packages the installer put there)"
    return f"{first} and run install again.{drive_hint(prefix)}"


def no_links_text(prefix: str) -> str:
    """A drive that cannot store symbolic links: no new Python environment can be made there."""
    return (f"The drive holding {prefix} cannot store symbolic links (file system: {filesystem(prefix) or 'unknown'}), "
            "which a new Python environment needs; the environment there was left as it is. Choose a folder on a drive "
            "formatted as APFS or Mac OS Extended (Linux: ext4, XFS or Btrfs); your projects and data can stay on "
            "this drive.")


def env_incomplete_text(prefix: str, found: EnvCheck, log_path: str | None) -> str:
    """The message for an environment that stays incomplete after it was installed again."""
    return (f"The Python environment is incomplete: {found.summary()}, also after installing it again. "
            f"{delete_env_advice(prefix)}" + (f" {_LOG_LINE.format(log_path)}" if log_path else ""))


def drive_hint(prefix: str) -> str:
    """A sentence for an install folder on an exFAT / FAT drive ("" on any other)."""
    fs = filesystem(prefix)
    if fs not in FAT_FILESYSTEMS:
        return ""
    return (f" The install folder is on a drive formatted as {fs}, where Python environments can break: install to a "
            "drive formatted as APFS or Mac OS Extended (Windows: NTFS; Linux: ext4, XFS or Btrfs); your data can "
            "stay on this drive.")


def parse_mounts(text: str, darwin: bool) -> list[tuple[str, str]]:
    """(mount point, file system) of each line of macOS' `mount` output or of Linux' /proc/self/mounts."""
    mounts = []
    for ln in text.splitlines():
        if darwin:                              # /dev/disk4s1 on /Volumes/data (exfat, local, nodev, nosuid)
            m = re.match(r"^.*? on (/.*) \(([^,()]+)", ln)
            if m:
                mounts.append((m.group(1), m.group(2).strip()))
        else:                                   # /dev/sdb1 /media/a\040b exfat rw,relatime 0 0
            fields = ln.split()
            if len(fields) >= 3:
                mounts.append((re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), fields[1]), fields[2]))
    return mounts


def _darwin_mounts():
    """macOS: the mount table, from /sbin/mount (parse_mounts' BSD form)."""
    return parse_mounts(subprocess.run(["/sbin/mount"], capture_output=True, text=True, timeout=30).stdout, True)


def filesystem(path: str, mounts: list[tuple[str, str]] | None = None, case_insensitive: bool | None = None) -> str:
    """The file system of the drive holding path, lower case ("apfs", "exfat", "msdos", "ntfs", "ext4"); "" when it
    cannot be told. mounts: parse_mounts' table (read from the system when None; Windows asks the volume). Paths are
    compared without case on macOS (/volumes/X is /Volumes/X there)."""
    if case_insensitive is None:
        case_insensitive = sys.platform == "darwin"
    p = path                                    # (a table given: the path as it is, for the tests)
    if mounts is None:
        p = os.path.abspath(path)
        while not os.path.exists(p) and os.path.dirname(p) != p:
            p = os.path.dirname(p)
        p = os.path.realpath(p)
    try:
        if mounts is None and os.name == "nt":
            import ctypes
            root, name = ctypes.create_unicode_buffer(300), ctypes.create_unicode_buffer(300)
            k32 = ctypes.windll.kernel32
            if not k32.GetVolumePathNameW(p, root, 300):
                return ""
            if not k32.GetVolumeInformationW(root.value, None, 0, None, None, None, name, 300):
                return ""
            return name.value.lower()
        if mounts is None and sys.platform == "darwin":
            mounts = _darwin_mounts()
        elif mounts is None:
            with open("/proc/self/mounts", encoding="utf-8", errors="replace") as f:
                mounts = parse_mounts(f.read(), False)
    except (OSError, ValueError, subprocess.SubprocessError, AttributeError):
        return ""
    fold = (lambda s: s.casefold()) if case_insensitive else (lambda s: s)
    best = ("", "")
    for where, kind in mounts:
        w, q = fold(where), fold(p)
        if (q == w or q.startswith(w.rstrip("/") + "/")) and len(where) >= len(best[0]):
            best = (where, kind)
    return best[1].lower()


def symlinks_work(folder: str) -> bool | None:
    """A symbolic link can be made in folder (the environment's bin/python is one on macOS and Linux); None: no test
    folder could be made there (the folder check reports an unwritable folder)."""
    if os.name == "nt":
        return True
    try:
        d = tempfile.mkdtemp(prefix=".celeris-", dir=folder)
    except OSError:
        return None
    try:
        os.symlink("target", os.path.join(d, "link"))
        return os.path.islink(os.path.join(d, "link"))
    except OSError:
        return False
    finally:
        _rmtree(d)


@dataclass
class TorchStep:
    requirement: str | None    # what uv installs ("torch==2.14.1"); None: the installed PyTorch is kept
    reinstall: bool = False    # --reinstall-package torch (another build of a version uv would keep)
    line: str = ""             # what the plan says about PyTorch ("" when nothing changes)


def torch_step(build: Build, old: dict, installed: str, fresh: bool, repair: bool, macos: str = "") -> TorchStep:
    """What happens to PyTorch. A new environment, or one whose torch does not import: the pinned version
    (install_build.TORCH). Another build index than the record's: the pin, reinstalled. Same index: a torch of another
    index ("+cu134" on a cu132 install: installed by the user) is kept; a repair (the same release again) keeps the
    installed torch; an upgrade (another release, or a git install) moves it to the pin. A failed build switch can
    leave that build's PyTorch beside the restored app, so the recorded repair replaces it."""
    want, pin = torch_requirement(build.index, macos), torch_version(build.index, macos)
    old_build = old.get("build") if isinstance(old.get("build"), dict) else None
    if fresh:
        return TorchStep(want)
    if not installed:
        return TorchStep(want, True, f"PyTorch does not import: {pin or 'the newest version'} is installed again.")
    if old_build is None or old_build.get("index") != build.index or old.get("torch_repair"):
        return TorchStep(want, True, f"PyTorch {installed} is replaced by {pin or 'the newest version'} of the "
                                     f"{build.index or 'default'} build.")
    base, _, tag = installed.partition("+")
    if tag and build.index and tag != build.index:
        return TorchStep(None, False, f"PyTorch {installed} is kept: it is not from the {build.index} index this "
                                      "install uses (installed by you).")
    if not pin or base == pin:
        return TorchStep(None)
    if repair:
        return TorchStep(None, False, f"PyTorch {installed} is kept (a new install of this release gets {pin}).")
    return TorchStep(want, False, f"PyTorch {installed} is updated to {pin}, the version this release installs.")


def torch_plan(prefix: str, build: Build, runner, repair: bool, fresh: bool | None = None) -> TorchStep:
    """torch_step for the install in prefix: its record, the torch it imports, this computer's macOS version. fresh None:
    an environment without Python, or with another Python than PYTHON_VERSION (made again)."""
    if fresh is None:
        fresh = not os.path.exists(env_python(prefix)) or env_python_version(prefix, runner) != PYTHON_VERSION
    installed = "" if fresh else installed_torch(prefix, runner)
    if not fresh and not installed:          # (a user's PyTorch that does not import: kept, as _install_env does)
        meta = torch_metadata_version(prefix, runner)
        installed = meta if _user_torch(meta, build, read_record(prefix) or {}) else ""
    return torch_step(build, read_record(prefix) or {}, installed, fresh, repair, macos_version())


def install_into(prefix: str, source: str, build: Build, runner: Runner, uv: str,
                 apple_silicon: bool = False, git: dict | None = None,
                 keep: bool = False, *, report: Callable[[str], None] = print, checked: bool = False) -> dict:
    """Install Celeris into prefix; returns the record, written with complete False (the caller sets True after the
    device test). A failure raises InstallError and leaves no record or the old record with complete False. A build whose
    PyTorch index differs from the record's (a driver update, --gpu, --torch-index) reinstalls PyTorch from the new
    index; Celeris is then installed under the constraint pinning that PyTorch. apple_silicon: the survey found an
    M-series Mac (any build, also --gpu cpu): the environment gets the arm64 Python. An environment whose Python is not
    PYTHON_VERSION (made by an older installer) is made again. git ({url, branch, commit}): <prefix>/app is already the
    clone (git_app); the record's source is "git". keep (a dry run): the commands only, no file of the
    install is written, replaced or removed. The app replaced stays as <prefix>/app.old: the caller drops it after its
    test (drop_previous) or puts it back after a failure (restore_previous). The environment is checked before and
    after uv (check_environment): broken packages are installed again, and an install that did not finish before (the
    record not complete) installs every package of the Celeris step again; checked (a second install_into in the same
    run, the CPU build after a failed GPU test): this run already did that."""
    if not keep:
        recover_swap(prefix, report=report)
    old = read_record(prefix) or {}
    if old.get("complete") and not keep:
        write_record(prefix, {**old, "complete": False})
    log_path = os.path.join(prefix, LOG)
    app = os.path.join(prefix, "app")
    try:
        version_now = release_version(app if git and os.path.exists(os.path.join(app, "pyproject.toml")) else source)
    except (OSError, ValueError) as e:
        if git:
            raise InstallError("The repository's pyproject.toml has no readable version: this branch may not be Celeris. "
                               f"{_LOG_LINE.format(log_path)}") from e
        raise InstallError("The installer files are damaged (pyproject.toml has no readable version). "
                           f"Download the installer again. {_LOG_LINE.format(log_path)}") from e
    if not git and not keep:
        app = _replace_app(prefix, source, log_path, report, old)
    return _install_env(prefix, build, runner, uv, app, old, version_now, apple_silicon, git, keep, report,
                        checked=checked)


# The tested package set (every dependency of the native install pinned, not only PyTorch): the main
# container image's constraints file, read from <prefix>/app when Celeris is installed, so the native install and the
# image cannot drift apart (tests/test_install_pins.py: every dependency of pyproject.toml is pinned there). Left out:
# PyTorch, Triton and the CUDA libraries, which come with the installer's PyTorch build (install_build.TORCH), and,
# under a PyTorch version no image was tested with (cu128 2.11, cu118 2.7, rocm 2.13), PyTorch's own requirements,
# which that PyTorch's index chose. A package outside the file (a platform's own dependency: colorama on Windows) is
# not pinned.
PINS = "container/constraints-cu132.txt"
TESTED = ("container/constraints-cu132.txt", "container/constraints-cu126.txt")   # (their torch versions were tested)
PINS_OUT = "constraints.txt"                    # in <prefix>/env: the Celeris step's constraints
BUILD_OUT = "build-constraints.txt"             # in <prefix>/env: the PyTorch step's (build_pin_lines)
# The PyTorch builds an image was made with: its index -> that image's constraints file. A native install of the same
# build (index and PyTorch version) gets the image's triton / nvidia-* / cuda-* versions too; every one of them is on
# that PyTorch index (38 of 38 checked). Other builds take what their PyTorch wheel asks for.
BUILD_PINS = {"cu132": "container/constraints-cu132.txt", "cu126": "container/constraints-cu126.txt"}
_BUILD_SIDE = re.compile(r"^(torch|triton|nvidia-.*|cuda-.*|pytorch-triton.*)$")
TORCH_REQUIRES = {"filelock", "typing-extensions", "setuptools", "sympy", "mpmath", "networkx", "jinja2", "markupsafe",
                  "fsspec"}                     # PyTorch's requirements, with sympy's and jinja2's


def canonical(name: str) -> str:
    """A package name as pip compares them (PEP 503)."""
    return re.sub(r"[-_.]+", "-", name).lower()


def read_pins(path: str) -> dict[str, str]:
    """{canonical name: "name==version"} of a constraints file; {} when it cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            lines = f.read().splitlines()
    except OSError:
        return {}
    out = {}
    for ln in lines:
        ln = ln.split("#", 1)[0].strip()
        if "==" in ln:
            out[canonical(ln.split("==", 1)[0])] = ln
    return out


def pin_lines(app: str, torch_version: str) -> list[str]:
    """The tested pins for an install of app under this PyTorch ("2.15.0+cu132"; "" unknown): PINS without the PyTorch
    build's own packages, and without PyTorch's requirements when no image was tested with this PyTorch version."""
    tested = {v.split("==", 1)[1].split("+", 1)[0] for path in TESTED
              if (v := read_pins(os.path.join(app, path)).get("torch"))}
    keep_torch_side = bool(torch_version) and torch_version.split("+", 1)[0] in tested
    return [ln for name, ln in sorted(read_pins(os.path.join(app, PINS)).items())
            if not _BUILD_SIDE.match(name) and (keep_torch_side or name not in TORCH_REQUIRES)]


def build_pin_lines(app: str, index: str | None, requirement: str | None) -> list[str]:
    """The PyTorch build's own packages (triton, nvidia-*, cuda-*) at an image's versions when this build is that
    image's (BUILD_PINS: its index, and the requirement's PyTorch version, "torch==2.15.0"); [] otherwise."""
    path = BUILD_PINS.get(index or "")
    m = re.match(r"\s*torch==([^\s+;]+)", requirement or "")
    if not path or not m:
        return []
    pins = read_pins(os.path.join(app, path))
    if pins.get("torch", "").split("==", 1)[-1].split("+", 1)[0] != m.group(1):
        return []
    return [ln for name, ln in sorted(pins.items()) if _BUILD_SIDE.match(name) and name != "torch"]


def write_build_pins(prefix: str, lines: list[str]) -> str | None:
    """<prefix>/env/build-constraints.txt for the PyTorch step (build_pin_lines); None when there are none."""
    path = os.path.join(prefix, "env", BUILD_OUT)
    if not lines:
        with contextlib.suppress(OSError):
            os.remove(path)
        return None
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(ln + "\n" for ln in lines))
    return path


def write_pins(prefix: str, torch_version: str | None = None, app: str | None = None,
               build_lines: list[str] = ()) -> str:
    """<prefix>/env/constraints.txt: PyTorch's version (torch_version, else the one in torch-constraint.txt),
    pin_lines of app (<prefix>/app) and build_lines (the PyTorch step's build pins, when it had them). Returns its
    path."""
    env_dir = os.path.join(prefix, "env")
    if torch_version is None:
        torch_version = ""
        try:
            with open(os.path.join(env_dir, "torch-constraint.txt"), encoding="utf-8") as f:
                m = re.match(r"\s*torch==(\S+)", f.read())
            torch_version = m.group(1) if m else ""
        except OSError:
            pass
    lines = (([f"torch=={torch_version}"] if torch_version else [])
             + pin_lines(app or os.path.join(prefix, "app"), torch_version) + list(build_lines))
    os.makedirs(env_dir, exist_ok=True)
    path = os.path.join(env_dir, PINS_OUT)
    with open(path, "w", encoding="utf-8") as f:
        f.write("".join(ln + "\n" for ln in lines))
    return path


def editable_command(prefix: str, uv: str) -> list[str]:
    """uv's install of <prefix>/app into the environment, under the constraints that keep its PyTorch and pin every
    other package to the tested set (write_pins). uv and pip split a constraint's path at spaces ("C:\\Users\\<first>
    <last>\\..."): uv gets it relative to the prefix (the runner's folder), pip.ini / pip.conf (PyTorch only) as a
    file URL."""
    constraint = os.path.join(prefix, "env", PINS_OUT)
    return [uv, "pip", "install", NO_CONFIG, "--python", env_python(prefix), "--constraint",
            os.path.relpath(constraint, prefix), "-e", os.path.join(prefix, "app")]


def restore_git_environment(prefix: str, previous: dict, runner: Runner, uv: str, apple_silicon: bool,
                            previous_torch: str) -> None:
    """Reinstall the restored checkout's dependencies and put back its PyTorch build after a failed reinstall."""
    old = previous.get("build")
    if not isinstance(old, dict) or not old.get("kind"):
        write_pins(prefix)                    # (the restored app's pins)
        runner.run(editable_command(prefix, uv), "Restoring Celeris dependencies")
        return
    build = Build(old["kind"], old.get("index"), True, "", env=old.get("env") or {})
    app = os.path.join(prefix, "app")
    git = {key: previous.get(key) for key in ("url", "branch", "commit")}
    _install_env(prefix, build, runner, uv, app, read_record(prefix) or {}, previous["version"], apple_silicon,
                 git, False, print, previous_torch=previous_torch, checked=True)


def _install_env(prefix: str, build: Build, runner, uv: str, app: str, old: dict, version_now: str,
                 apple_silicon: bool, git: dict | None, keep: bool, report: Callable[[str], None],
                 *, previous_torch: str = "", checked: bool = False) -> dict:
    """install_into's steps after <prefix>/app holds the new files: the environment, PyTorch, Celeris, its check, the
    record."""
    env_dir = os.path.join(prefix, "env")
    py = env_python(prefix)
    log_path = os.path.join(prefix, LOG)
    unfinished = not old.get("complete")      # (read before this attempt marks the record unfinished)
    old_build = old.get("build")
    if not keep and isinstance(old_build, dict) and old_build.get("index") != build.index:
        # A failed CPU install can restore the CUDA app while leaving CPU PyTorch. Record the switch before changing it.
        old = {**old, "complete": False, "torch_repair": True}
        write_record(prefix, old)
    fresh = not os.path.exists(py) or env_python_version(prefix, runner) != PYTHON_VERSION
    links = symlinks_work(prefix) if fresh and not keep else True
    if links is False:
        # (before an environment there is removed: a new one cannot be made on this drive)
        raise InstallError(no_links_text(prefix))
    if links is None and os.path.isdir(env_dir):
        raise InstallError(f"No folder can be made in {prefix}, so its Python environment cannot be made again; the "
                           f"one there was left as it is. {_LOG_LINE.format(log_path)}")
    if fresh:
        if os.path.isdir(env_dir) and not keep:    # an interrupted install, or another Python: made again
            _remove_tree(env_dir, report)
        python = MAC_ARM_PYTHON if apple_silicon or build.kind == "mps" else PYTHON_VERSION
        runner.run([uv, "venv", NO_CONFIG, "--seed", "--python", python, *MANAGED_PYTHON, env_dir],
                   "Creating the Python environment")
    found = None
    if not fresh and not keep:
        # An earlier install stopped while uv copied files leaves packages uv takes as installed (issue 5), and a
        # dist-info uv cannot read stops every uv command: found before uv runs.
        found = check_environment(prefix, runner, imports=False)
    repair = (not git and old.get("source") == "release" and str(old.get("version") or "") == version_now
              and not old.get("started"))
    installed = "" if fresh else current_torch(prefix, runner, build, found)
    if previous_torch:
        # The reinstall can have changed PyTorch before doctor ran. Restore the installed version, even if the
        # installer's current pin has changed.
        step = (TorchStep(f"torch=={previous_torch}", reinstall=True)
                if fresh or installed != previous_torch else TorchStep(None))
    else:
        step = torch_step(build, read_record(prefix) or {}, installed, fresh, repair, macos_version())
    record = read_record(prefix) or {}
    if (found and installed and "torch" not in found.dists and not step.requirement
            and not _user_torch(installed, build, record)):
        # PyTorch imports but its dist-info is gone (its version cannot be read): the same version again
        report(f" PyTorch {installed} has no package record: it is installed again.")
        step = TorchStep(f"torch=={installed}", True)
    spare = spared(found, build, installed, record)
    plan = (repair_plan(found, build, installed, step.requirement, record) if found and found.incomplete
            else RepairPlan())
    if found and found.incomplete:
        if plan.torch_again or plan.again:
            report(" These packages of the Python environment are incomplete (an earlier install probably stopped "
                   f"while it copied them), so they are installed again: {', '.join(plan.torch_again + plan.again)}.")
        if plan.kept:
            report(f" PyTorch {installed} was installed by you from another index, so its packages are left as "
                   f"they are: {', '.join(plan.kept)}.")
    requirement = step.requirement or plan.torch_requirement
    build_lines = build_pin_lines(app, build.index, requirement) if requirement and not spare else []
    if requirement:
        again = list(dict.fromkeys((["torch"] if step.reinstall else []) + plan.torch_again))
        uv_step(runner, torch_command(prefix, uv, build, requirement, again, write_build_pins(prefix, build_lines)),
                "Installing PyTorch", prefix, found, report, spare)
    version = runner.output([py, "-I", "-c", "import importlib.metadata as m; print(m.version('torch'))"],
                            "Reading the PyTorch version")
    lines = [ln.strip() for ln in version.splitlines() if ln.strip()]
    if not lines:
        raise InstallError(f"Reading the PyTorch version did not finish. {_LOG_LINE.format(log_path)}")
    version = lines[-1]
    constraint = os.path.join(env_dir, "torch-constraint.txt")
    if not keep:
        os.makedirs(env_dir, exist_ok=True)
        with open(constraint, "w", encoding="utf-8") as f:
            f.write(f"torch=={version}\n")
        with open(os.path.join(env_dir, "pip.ini" if os.name == "nt" else "pip.conf"), "w", encoding="utf-8") as f:
            f.write(f"[install]\nconstraint = {pathlib.Path(os.path.abspath(constraint)).as_uri()}\n")
        write_pins(prefix, version, app, build_lines)
    again = set(plan.again)
    ours_unrecorded = set(found.unrecorded) & set(found.ours) - {"celeris"} if found else set()
    if found and unfinished and not checked and found.torch_known and (found.incomplete or ours_unrecorded):
        # The record says the last install did not finish, and it left broken packages or dist-infos without RECORD
        # (their files cannot be checked): every package of ours outside PyTorch's is installed again. PyTorch's own
        # stay: they come from its index. (A healthy environment, also after a release -> git switch, is left.)
        again |= (set(found.ours) & set(found.dists)) - set(found.torch_side) - {"celeris"} - set(found.editable)
    uv_step(runner, editable_command(prefix, uv) + _reinstall_flags(again), "Installing Celeris", prefix, found, report,
            spare)
    if not keep:
        # The CPU wheel can still expose Metal. A missing or outdated NVIDIA driver
        # needs only the installer's CPU check, never a lasting device override.
        force_cpu = build.kind == "cpu" and build.code not in ("driver_old", "driver_missing")
        write_build_env(prefix, {"CELERIS_DEVICE": "cpu"} if force_cpu else build.env)
        after = check_environment(prefix, runner)
        if after and after.incomplete:
            report(f" The Python environment is incomplete ({after.summary()}): the packages are installed again.")
            repair_environment(prefix, build, runner, uv, after, report)
            after = check_environment(prefix, runner)
            if after and after.incomplete and after.cli_owner():
                raise InstallError(env_incomplete_text(prefix, after, log_path))
            if after and after.incomplete:
                # celeris.cli does not miss a module of theirs: named, not stopped; the device test decides
                log_note(runner, f"Still incomplete after installing them again: {after.summary()}.")
                report(" These packages stay incomplete after installing them again: "
                       f"{', '.join(b['name'] for b in after.ours_broken)}."
                       + (" Celeris itself imports without them." if after.cli == {} else
                          " The device test follows."))
        if after and after.others_broken:          # (not installed by the installer: left as they are)
            report(" Packages not installed by the installer are incomplete and left as they are: "
                   f"{', '.join(b['name'] for b in after.others_broken)}.")
    runner.run([py, "-I", "-c", "from celeris import terms; terms.record('installer')"], "Recording the licence")
    rec = {"source": "git" if git else "release", "version": version_now, "build": asdict(build), "complete": False,
           "created": old.get("created") or _now(), "updated": _now(), "made": list(old.get("made") or [])}
    if old.get("torch_repair"):
        rec["torch_repair"] = True
    for key in ("xpu_fallback", "gpu_fallback"):              # the CPU build chosen because a GPU test failed
        if old.get(key) and build.kind == "cpu":
            rec[key] = {**old[key], "cpu_installed": True}
    if git:
        rec.update(url=git["url"], branch=git["branch"], commit=git.get("commit") or "")
    if not keep:
        write_record(prefix, rec)
    return rec


BUILD_ENV_PTH = "celeris_build_env.pth"


def write_build_env(prefix: str, env: dict | None) -> str | None:
    """The environment a build needs in every process of the install (Build.env: HSA_OVERRIDE_GFX_VERSION for an AMD
    GPU run as another architecture), as a .pth file in the environment's site-packages: Python runs its import line at
    start-up (also with -I), so the dashboard, its job processes and the GPU test all have it, and a value the user set
    wins (setdefault). ROCR_VISIBLE_DEVICES only where HIP_VISIBLE_DEVICES is not set: the queue's job processes get
    HIP_VISIBLE_DEVICES in the machine's GPU numbers with ROCR_VISIBLE_DEVICES removed (scheduler._start), which ROCR
    set again would renumber. An empty env removes the file (a later install with another build). Returns the path."""
    sites = sorted(glob.glob(os.path.join(prefix, "env", "lib", "python3*", "site-packages")) +
                   glob.glob(os.path.join(prefix, "env", "Lib", "site-packages")))
    if not sites:
        return None
    path = os.path.join(sites[0], BUILD_ENV_PTH)
    if not env:
        if os.path.exists(path):
            os.remove(path)
        return None
    pairs = "; ".join(("'HIP_VISIBLE_DEVICES' in os.environ or " if k == "ROCR_VISIBLE_DEVICES" else "") +
                      f"os.environ.setdefault({str(k)!r}, {str(v)!r})" for k, v in sorted(env.items()))
    with open(path, "w", encoding="utf-8") as f:
        f.write(f"import os; {pairs}\n")
    return path


_PEP440 = re.compile(r"""^v?(?:(?P<epoch>\d+)!)?(?P<release>\d+(?:\.\d+)*)
    (?:[-_.]?(?P<pre_l>alpha|a|beta|b|preview|pre|c|rc)[-_.]?(?P<pre_n>\d+)?)?
    (?:-(?P<post_n1>\d+)|[-_.]?(?P<post_l>post|rev|r)[-_.]?(?P<post_n2>\d+)?)?
    (?:[-_.]?(?P<dev_l>dev)[-_.]?(?P<dev_n>\d+)?)?(?:\+[a-z0-9]+(?:[-_.][a-z0-9]+)*)?$""", re.X | re.I)
_PRE = {"a": 0, "alpha": 0, "b": 1, "beta": 1, "c": 2, "rc": 2, "pre": 2, "preview": 2}


def version_key(v: str) -> tuple:
    """A version as a key that orders as PEP 440 does (packaging.version's order, without the package: the installer
    runs before any environment): 0.4.1.dev1 < 0.4.1a1 < 0.4.1rc1 < 0.4.1 < 0.4.1.post1 < 0.4.2; "0.4" == "0.4.0"; a
    local part (+cu130) is left out. A string that is no version sorts below every version."""
    m = _PEP440.match(str(v or "").strip())
    if not m:
        return (-1, str(v))
    release = [int(x) for x in m["release"].split(".")]
    while len(release) > 1 and release[-1] == 0:
        release.pop()
    post = m["post_n1"] if m["post_n1"] is not None else (int(m["post_n2"] or 0) if m["post_l"] else None)
    dev = int(m["dev_n"] or 0) if m["dev_l"] else None
    if m["pre_l"]:
        pre = (1, _PRE[m["pre_l"].lower()], int(m["pre_n"] or 0))
    elif dev is not None and post is None:
        pre = (0, 0, 0)                          # a dev release of X: before X's pre-releases
    else:
        pre = (2, 0, 0)                          # no pre-release: after them
    return (0, int(m["epoch"] or 0), tuple(release), pre, (1, int(post)) if post is not None else (0, 0),
            (0, dev) if dev is not None else (1, 0))


# ---- is Celeris running from this folder? ----

def _list_processes(host: str | None = None) -> list[tuple[int, int, str, str]]:
    """(pid, parent pid, executable, command line) of the processes on this computer; raises OSError when they cannot be read."""
    host = host or {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux")
    out: list[tuple[int, int, str, str]] = []
    if host == "linux":
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            try:
                exe = os.path.realpath(os.readlink(f"/proc/{name}/exe"))
            except OSError:
                exe = ""
            try:
                with open(f"/proc/{name}/cmdline", "rb") as f:
                    cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            except OSError:
                cmd = ""
            try:
                with open(f"/proc/{name}/stat", "rb") as f:
                    ppid = int(f.read().decode("utf-8", "replace").rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                ppid = 0
            out.append((int(name), ppid, exe, cmd))
    elif host == "macos":
        done = subprocess.run(["ps", "-axo", "pid=,ppid=,comm=,args="], stdin=subprocess.DEVNULL, capture_output=True,
                              timeout=30)
        for ln in done.stdout.decode("utf-8", "replace").splitlines():
            parts = ln.split(None, 2)
            if len(parts) == 3 and parts[0].isdigit() and parts[1].isdigit():
                out.append((int(parts[0]), int(parts[1]), "", parts[2]))      # comm and args together: the path is searched in the text
    else:
        exe = shutil.which("powershell.exe") or "powershell.exe"
        body = ("[Console]::OutputEncoding = [Text.Encoding]::UTF8\n"
                "Get-CimInstance Win32_Process | Select-Object ProcessId, ParentProcessId, ExecutablePath, CommandLine | "
                "ConvertTo-Json -Compress")
        done = subprocess.run(install_shortcuts.powershell_cmd(exe, body), stdin=subprocess.DEVNULL,
                              capture_output=True, timeout=60)
        if done.returncode != 0:
            raise OSError(f"PowerShell exit {done.returncode}")
        data = json.loads(done.stdout.decode("utf-8", "replace") or "[]")
        for d in data if isinstance(data, list) else [data]:
            out.append((int(d.get("ProcessId") or 0), int(d.get("ParentProcessId") or 0), d.get("ExecutablePath") or "", d.get("CommandLine") or ""))
    return out


def _mentions(text: str, root: str, ci: bool) -> bool:
    """True when text holds root as a whole path start (followed by a separator, the end, a space or a quote)."""
    if ci:
        text, root = text.lower(), root.lower()
    i = text.find(root)
    while i >= 0:
        j = i + len(root)
        if j >= len(text) or text[j] in "/\\ \t\"'":
            return True
        i = text.find(root, i + 1)
    return False


def dashboard_running(prefix: str, host: str | None = None, own_pid: int | None = None) -> bool:
    """True when any process runs from <prefix>/env (the dashboard, a job, celeris-web, the environment's python), from
    the Python it was made from (<prefix>/python) or from the launchers on the PATH (<prefix>/bin, Windows). This process and its ancestors are never counted. When the processes cannot be
    inspected: False (the install is not blocked), and the reason goes to install.log."""
    host = host or {"Windows": "windows", "Darwin": "macos"}.get(platform.system(), "linux")
    own = os.getpid() if own_pid is None else own_pid
    ci = host == "windows"
    join = ntpath.join if ci else os.path.join
    roots = {join(prefix, "env"), join(prefix, "python"), join(prefix, "bin")}
    roots |= {os.path.realpath(r) for r in roots} if host != "windows" else set()
    try:
        procs = _list_processes(host)
    except (OSError, ValueError, subprocess.SubprocessError) as e:
        try:
            with open(os.path.join(prefix, LOG), "a", encoding="utf-8") as f:
                f.write(f"could not look at the running programs ({e}); the install goes on\n")
        except OSError:
            pass
        return False
    parent = {pid: ppid for pid, ppid, _, _ in procs}
    skip = {own}                                   # this process and its ancestors (uninstall.bat's cmd.exe, a launcher)
    while parent.get(own) and parent[own] not in skip:
        own = parent[own]
        skip.add(own)
    for pid, _, exe, cmd in procs:
        if pid in skip:
            continue
        if any(_mentions(t, r, ci) for t in (exe, cmd) if t for r in roots):
            return True
    return False


# What the installer puts in the prefix (globals: uv, app, env, python, cache, the log and the record; app.new / app.old
# of a swap; Windows' uninstall.bat and bin, the launchers on the PATH; the shortcuts' icon). Anything else in the prefix was put there by someone else and is kept.
LAYOUT = ("uv", "uv.exe", "uvx", "uvx.exe", "app", "app.new", "app.old", "env", "python", "cache", "uninstall.bat",
          "bin", "celeris.ico", "celeris.png", LOG)


def _ours(name: str) -> bool:
    return (name in LAYOUT or name.lower() in _JUNK or (name.startswith(".install-") and name.endswith(".tmp"))
            or name.startswith(".celeris-"))


def project_install_folder(root: str) -> str | None:
    """The enclosing install when a new project would use a folder the installer can remove."""
    def managed(prefix: pathlib.Path) -> bool:
        if not (prefix / RECORD).is_file():
            return False
        rec = read_record(prefix) or {}
        build = rec.get("build")
        if (rec.get("source") in ("release", "git") and isinstance(rec.get("version"), str)
                and isinstance(build, dict) and {"kind", "index", "uses", "unused"} <= build.keys()):
            return True
        return any((prefix / app / "celeris" / "__init__.py").is_file() for app in ("app", "app.new", "app.old"))

    for location in dict.fromkeys((root, os.path.realpath(root))):
        path = pathlib.Path(location)
        if managed(path):
            return str(path)
        for prefix in path.parents:
            name = path.relative_to(prefix).parts[0]
            if _ours(os.path.normcase(name)) and managed(prefix):
                return str(prefix)
    return None


def remove_install(prefix: str, *, report: Callable[[str], None] = print) -> tuple[list[str], list[str]]:
    """Remove the installer's files from prefix, install.json last, then prefix when nothing else is in it.
    Returns (kept: user files or trees that may have projects, left: its names that could not be removed now, such as the
    running python.exe on Windows; install.json stays while any is left)."""
    kept, left = [], []
    for name in sorted(os.listdir(prefix)):
        if name == RECORD:
            continue
        p = os.path.join(prefix, name)
        if not _ours(name) or _keep_project_tree(p, report):
            kept.append(name)
            continue
        if os.path.isdir(p) and not os.path.islink(p):
            _rmtree(p)
        else:
            try:
                os.remove(p)
            except OSError:
                pass
        if os.path.lexists(p):
            left.append(name)
    if left:
        return kept, left + [RECORD]
    try:
        os.remove(os.path.join(prefix, RECORD))
    except FileNotFoundError:
        pass
    if not kept:
        try:
            os.rmdir(prefix)
        except OSError:                         # the caller sees the folder still there
            pass
    return kept, left


def deferred_removal(prefix: str, items: list[tuple[str, bool]]) -> str:
    """Windows: the command line of a cmd that waits ~3 s (this Python has exited by then), removes items
    ((name, is_folder) in prefix), then prefix when it is empty. Started detached by the uninstall."""
    parts = ["ping -n 4 127.0.0.1 >nul"]
    for name, folder in items:
        p = ntpath.join(prefix, name)
        parts.append(f'rmdir /s /q "{p}"' if folder else f'del /f /q "{p}"')
    parts.append(f'rmdir "{prefix}"')
    return f'cmd.exe /d /s /c "{" & ".join(parts)}"'


def start_deferred_removal(prefix: str, left: list[str]) -> bool:
    """Start deferred_removal for left, detached from this process (Windows); False when it cannot start."""
    items = [(n, os.path.isdir(os.path.join(prefix, n))) for n in left]
    flags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
    try:
        subprocess.Popen(deferred_removal(prefix, items), creationflags=flags, cwd=os.path.expanduser("~"),
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return True
    except OSError:
        return False


def main(argv: list[str] | None = None) -> int:
    """The guided install (install_flow.main)."""
    from .install_flow import main as flow_main
    return flow_main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
