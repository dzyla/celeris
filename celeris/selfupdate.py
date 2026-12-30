# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A newer Celeris on GitHub: notice it, say so in the dashboard's header, and update + restart on one click (docs/guide-shared.md
"Updating Celeris"). Also `celeris update` (cli.py) or `python -m celeris.selfupdate`, for when the program does not start; and when
even those do not start, `python <checkout>/celeris/_rescue.py [status|back|latest]` (standard library only, no import of the package).

What an install can do (install()):

    checkout, how "editable"    pip install -e: git pull --ff-only, `pip install -e` when pyproject's needs changed (also the
                                release installer's --git install: <prefix>/app a clone, <prefix>/install.json source "git")
    checkout, how "pythonpath"  PYTHONPATH / the working folder: git pull --ff-only, `pip install <the new needs>` (the package
                                itself is not installed in that environment, and installing it might hide another install)
    wheel                       site-packages: how to update by hand, no button (a pip install from git still gets a check)
    copy                        a code copy without .git (a cluster's, a tarball): how to update by hand, no button
    copy, how "release"         the release installer's <prefix>/app (<prefix>/install.json, source "release"): the check asks
                                GitHub's latest release (anonymous, 5 s); a newer one is shown in the header with a link, no button

The check runs on a thread (Updates.loop: at most every CHECK_EVERY_S, or on "Check now"), never on a poll, never asking
anything: GIT_TERMINAL_PROMPT=0, ssh BatchMode, no terminal (own session), short timeouts. It looks at the checkout's own origin
and its current branch and nothing else: no URL or ref comes from a request. Offline or a private repository without
credentials: "cannot check", silently.

Updating never touches what the user did: it refuses (refusals()) local changes, local commits, a detached head, a folder this
user cannot write or does not own; never stash or checkout, and the one reset is the taking back of its own fast-forward
(rollback()). A failed pull has changed nothing and shows git's words. A pull whose pip install fails or whose code does not load
in a new process is taken back to the commit before the pull, and the queue goes on only if that commit loads; otherwise new
jobs stay paused (Updates.paused, shown in the header) until the code on disk loads: never do new jobs start on code that failed.
It runs the remote's code by design: whoever can push to origin's branch runs code here on the next update. Words shown or kept
(git's errors, the progress log, the history) are scrubbed of URL credentials (scrub). An update only fast-forwards: a branch whose
history origin replaced (a release force-pushed as a new single commit: check's `unrelated`) is refused with what to do by hand.

verify_code: a new process with this environment runs _VERIFY on the code on disk: imports celeris.webapp and celeris.scheduler,
builds the app with webapp.create on an empty project, workdir, config folder and password of its own under the user's cache folder,
serves it on a free 127.0.0.1 port, asks GET /project, /, /api/project/update (with and without the password) and /api/project,
reads every /web/ script and stylesheet the page loads, checks the scripts with `node --check` when node is on PATH, and compiles
celeris/_rescue.py. T_VERIFY bounds it: a hang fails it.

The guard (start_guard; _rescue.guard), for what verify_code cannot see (a crash or a hang in webapp.main): just before the exec,
a copy of the _rescue.py this process loaded starts from the user's cache folder (python -I, detached; under a systemd user service
in a scope of its own). It waits guard_timeout() (GUARD_S, CELERIS_UPDATE_GUARD_S) for the same pid to write its marker (_serving:
once the new process answers its own HTTP requests) and to answer; if the process ends first or hangs, the guard stops it (by pid
and start time), puts the checkout back (rollback's rules), runs restore_command when pip ran, starts the old command line again
(environment, folder and output as before, the port in its restart state) and records it. A guard that ends without a verdict
(its session killed) leaves its marker: past guard_timeout() + GUARD_GONE_S the served process notes "started" and the commit
good itself (_guard_gone; the deadline is the restart state's guard_until, from the old process's timeout, and the entry is
changed only while it is still "restarting"). The history
(<git folder>/celeris-update-history.json: _rescue.record / amend / mark_good) holds every attempt of the dashboard, `celeris update`,
the guard and the rescue script, and the commits a dashboard was seen serving on; the header shows a failed one (notice "failed").

Automatic updates (opt-in, off by default: auto_setting(), CELERIS_UPDATE_AUTO in the dashboard's environment over lanes.yaml local
update_auto): Updates.loop checks at most every auto_every_s() (CELERIS_UPDATE_EVERY_S, 1 h) and auto_tick() applies a new commit by
the button's own path (begin -> quiet -> refusals -> pull -> pip -> verify -> drain -> restart) only while the dashboard is idle: the
busy hook (webapp: no job of its project running here, none on a cluster node that imported this same checkout - started.json's
celeris_root -, no Live session running, no request changing something) says nothing, before and again after the queue is held.
Otherwise it waits for the next tick and, after auto_notice_s() (CELERIS_UPDATE_AUTO_WAIT_H, 24 h), says so in the header - never
forced. A refused one is shown and logged, not retried until something changes; a commit whose update failed after the pull (pip,
verify: rolled back) is never tried again automatically (workdir/.update_auto.json) until origin has a newer one.

Restart (restart()): os.execv with the original command line (sys.orig_argv) and environment: same pid, so whatever started the
dashboard (a terminal, systemd, nohup) still has it. Python's descriptors close on exec (but the listening socket:
webapp.listen_socket), so the GPU slots this process held are released, while a job's copies keep its slots. Jobs started by this process stay its children
across the exec: adopt_children() reaps them in the new process (is_process_alive would read an ended job's zombie as alive for
ever). Without exec (Windows; macOS, BSD: no /proc): the dashboard runs as the child of a small supervisor process (supervise(),
started by webapp.main), which waits for it and starts it again after an update's restart (the child leaves its state in a file
and ends with RESTART_EXIT). The command the user typed therefore keeps running in its window: before, the restart started a new
process and ended the old one, the prompt came back while the new dashboard went on unseen, and the user's next start ran a
second dashboard beside it (Windows). Old processes: a new process, then exit (never with a supervisor).

The code against the disk (boot(), CodeWatch): the process records at its start the commit and every .py file of its package
(stat, then SHA-1 on a thread); the page's GET compares (at most every CODE_CHECK_S) and the header's notice "restart" names what
moved - the commit (a pull by hand) and / or files (an edit not committed, a pip install --upgrade of a wheel, a copy over the
folder). The page's scripts are served from disk; a page reloads itself on a new process (GET .../boot), so its scripts and the
server's code are of one version. Restart dashboard (Updates.begin_restart; POST /api/project/update/restart; `celeris web
restart`, cli_restart): the update's path from the verification on (_restart_onto), without the pull, whatever changed.

An update asked for by a script or an agent (`celeris web update`, cli_update / request_update; cel.update_dashboard): the same
dashboard found as cli_restart finds it, POST /check (origin asked now, or the answer of a check within MIN_CHECK_S, said so), then
POST /update/run {confirm, by: "cli", reason, agent} = Updates.begin(by=), the button's own path with every refusal; the CLI follows
GET /update's progress and GET /update/boot until the new process answers on a new commit (exit 0; also 0 when already current),
or the update is refused, fails or is put back by the guard (1, with the reason). Opt-in by the owner (requests_setting:
CELERIS_UPDATE_REQUESTS in the dashboard's environment over lanes.yaml local update_requests, the Compute & storage switch; off by
default; lanes.yaml is the account's: every dashboard of it): while it is off, /run with by "cli" is refused with REQUESTS_OFF,
which names the owner's switch and nothing more; the page's own dialog is unaffected. The CLI waits for the guard's verdict
(payload restart_entry reaching "started"), never stops at the first new boot; it takes a moved HEAD only when the check says
up_to_date (HEAD = origin's commit); an update already going on is followed. Exit 3 = nothing verified. Who asked
(audit.requester() + via, the --reason, the agent the CLI's environment names) is requested_by in the restart state: the new process
logs it, the project's audit trail keeps it (software.updated), the header shows "Updated to <commit> at <time> on request: ...".
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

from . import netssl
from . import siteconfig
from . import _rescue

UPSTREAM = "https://github.com/dzyla/celeris"
RELEASES = UPSTREAM + "/releases"
LATEST_RELEASE_API = "https://api.github.com/repos/dzyla/celeris/releases/latest"
IMAGE = "ghcr.io/dzyla/celeris"       # the published container images: IMAGE:X.Y.Z and IMAGE:X.Y.Z-cu126
IMAGE_ENV = "CELERIS_IMAGE_SUFFIX"    # set in both images (Dockerfile): "" for the main one, "-cu126" for the other
T_RELEASE = 5.0
CHECK_EVERY_S = 6 * 3600.0
AUTO_EVERY_S = 3600.0               # automatic updates: how often origin is asked (CELERIS_UPDATE_EVERY_S)
AUTO_NOTICE_H = 24.0                # ... and how long an update may wait for an idle dashboard before the header says so
FIRST_CHECK_S = 20.0                # after a start: the dashboard is up and busy first
T_LOCAL, T_REMOTE, T_FETCH, T_PULL, T_PIP, T_VERIFY = 15.0, 15.0, 60.0, 180.0, 900.0, 180.0     # seconds
RESTART_ENV = "CELERIS_WEB_RESTART"                  # what the new process must know, as JSON (take_restart_state)
SUPERVISOR_ENV = "CELERIS_WEB_SUPERVISOR"            # a supervised dashboard's restart: the file its state goes to (supervise)
RESTART_EXIT = 75                                    # ... and its exit code then (keep both: an old supervisor runs new code)
GUARD_S = 120.0                     # the guard's wait for the restarted dashboard (CELERIS_UPDATE_GUARD_S)
GUARD_GONE_S = 40.0                 # _serving: past the guard's own deadline by this much (its last answers() and stop())
                                    # with no verdict, the guard is gone
MIN_CHECK_S = 10.0                  # "Check now" sooner than this after the last check: that check's answer (CELERIS_UPDATE_MIN_CHECK_S)
try:                                # the guard's source as this process loaded it (a pull replaces the file on disk)
    with open(_rescue.__file__, encoding="utf-8") as _f:
        _RESCUE_SRC = _f.read()
except OSError:
    _RESCUE_SRC = ""
try:                                # and the policy reader it loads from beside itself (_rescue._siteconfig)
    with open(siteconfig.__file__, encoding="utf-8") as _f:
        _SITECONFIG_SRC = _f.read()
except OSError:
    _SITECONFIG_SRC = ""
PYTHON = None                      # the interpreter of a restart, when not sys.executable (the tests' stand-in for it)
PIP = None                          # the pip command, when not this interpreter's (tests)
_GIT_LOCAL = ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_ALTERNATE_OBJECT_DIRECTORIES",
              "GIT_COMMON_DIR", "GIT_PREFIX", "GIT_CONFIG", "GIT_NAMESPACE")     # (a dashboard started from a git hook)
_NEEDS_CREDENTIALS = ("authentication failed", "could not read username", "could not read password", "terminal prompts disabled",
                      "permission denied", "repository not found", "host key verification failed", "http 401", "http 403",
                      "the requested url returned error: 401", "the requested url returned error: 403")
_OFF = ("off", "0", "no", "false", "none")
# set while this process holds GPU slots (gpulock.process_hold) or was given them: not true of the process after a restart
_HOLD_ENV = ("CELERIS_GPU_HELD", "CELERIS_GPU_SHARE", "CELERIS_GPU_HOLD_FDS", "CELERIS_GPU_HOLD_DIR")


# --------------------------------------------------------------------------------------------- running commands
def _git_env() -> dict:
    env = {k: v for k, v in os.environ.items() if k not in _GIT_LOCAL}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_ASKPASS="true", SSH_ASKPASS="true", SSH_ASKPASS_REQUIRE="never", GCM_INTERACTIVE="never",
               GIT_EDITOR="true", GIT_MERGE_AUTOEDIT="no", LC_ALL="C", LANGUAGE="C")
    if not siteconfig.may_check_updates():  # (the administrator's policy: not even a local command of a partial clone fetches a
        env.update(GIT_NO_LAZY_FETCH="1",   # missing object from its promisor remote; git before 2.44 ignores that, and
                   GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="protocol.allow", GIT_CONFIG_VALUE_0="never")   # no transport runs)
    return env


def _end_tree(p):
    """End a command that took too long and everything it started (an ssh or git-remote-https under git). Windows has no
    process groups: taskkill walks the children while the command itself still lives."""
    try:
        if hasattr(os, "killpg"):
            os.killpg(p.pid, 9)
            return
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                       stderr=subprocess.DEVNULL, timeout=15)
    except (OSError, subprocess.TimeoutExpired):
        pass
    try:
        p.kill()
    except OSError:
        pass


def _run(cmd: list, cwd=None, timeout: float = T_LOCAL, env: dict | None = None) -> tuple[int, str, str]:
    """(exit code, stdout, stderr); 127 when the program is missing, 124 when it took too long (its whole group is killed: an ssh
    under git). No stdin and a session of its own: nothing can ask on the dashboard's terminal."""
    try:
        p = subprocess.Popen(cmd, cwd=cwd, env=_git_env() if env is None else env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                             stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace",
                             start_new_session=True)
    except OSError as e:
        return 127, "", f"{cmd[0]}: {e}"
    try:
        out, err = p.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        _end_tree(p)
        try:
            out, err = p.communicate(timeout=5)
        except subprocess.TimeoutExpired:                # (a process that got away holds the pipes: not waited for)
            out, err = "", ""
        return 124, out, (err + f"\n{cmd[0]} {cmd[1] if len(cmd) > 1 else ''}: no answer after {timeout:.0f} s").strip()
    return p.returncode, out, err


def _ssh_batch(root: str | None) -> str:
    """ssh that never asks, on top of the checkout's own core.sshCommand."""
    base = os.environ.get("GIT_SSH_COMMAND") or ""
    if not base and root:
        code, out, _ = _run(["git", "-C", root, "config", "--get", "core.sshCommand"])
        base = out.strip() if code == 0 else ""
    return f"{base or 'ssh'} -oBatchMode=yes -oConnectTimeout=8"


def _git(root: str, *args, timeout: float = T_LOCAL, remote: bool = False) -> tuple[int, str, str]:
    env = _git_env()
    if remote and not siteconfig.may_check_updates():      # (the administrator's policy: no contact with origin at all)
        return 1, "", siteconfig.update_policy()["text"]
    if remote:
        env["GIT_SSH_COMMAND"] = _ssh_batch(root)
    return _run(["git", "-C", root, *args], timeout=timeout, env=env)


# --------------------------------------------------------------------------------------------- what is installed
def package_root() -> str:
    import celeris
    return os.path.dirname(os.path.dirname(os.path.abspath(celeris.__file__)))


def _dist() -> tuple[str, dict]:
    """(the installed distribution's version, its direct_url.json): ("", {}) when none is installed in this environment."""
    try:
        from importlib.metadata import PackageNotFoundError, distribution
        try:
            d = distribution("celeris")
        except PackageNotFoundError:
            return "", {}
        try:
            url = json.loads(d.read_text("direct_url.json") or "{}")
        except ValueError:
            url = {}
        return str(d.version or ""), url
    except Exception:                       # noqa: BLE001 - odd metadata must not stop the dashboard
        return "", {}


def _read(path: str) -> str:
    try:
        with open(path, errors="replace", encoding="utf-8") as f:
            return f.read()
    except OSError:
        return ""


def _git_dirs(root: str) -> tuple[str, str] | None:
    """(the checkout's git folder, the common one: another for a linked worktree), read from files: no git command runs on a
    folder of another user (its config could run programs, which is why git itself refuses that)."""
    dot = os.path.join(root, ".git")
    if os.path.isdir(dot):
        return dot, dot
    m = re.match(r"gitdir:\s*(.+)", _read(dot).strip())
    if not m:
        return None
    g = os.path.normpath(os.path.join(root, m[1]))
    common = _read(os.path.join(g, "commondir")).strip()
    return g, os.path.normpath(os.path.join(g, common)) if common else g


def _head(gitdir: str, common: str) -> tuple[str | None, str]:
    """(branch, or None on a detached head; commit), from the files."""
    head = _read(os.path.join(gitdir, "HEAD")).strip()
    m = re.match(r"ref:\s*refs/heads/(.+)", head)
    if not m:
        return None, head if re.fullmatch(r"[0-9a-f]{40,64}", head) else ""
    b = m[1]
    for base in (gitdir, common):
        c = _read(os.path.join(base, "refs", "heads", b)).strip()
        if c:
            return b, c
    p = re.search(rf"^([0-9a-f]{{40,64}}) refs/heads/{re.escape(b)}$", _read(os.path.join(common, "packed-refs")), re.M)
    return b, p[1] if p else ""


def _origin_url(common: str) -> str:
    """origin's URL, from the config file."""
    m = re.search(r'^\[remote "origin"\](.*?)(?=^\[|\Z)', _read(os.path.join(common, "config")), re.M | re.S)
    u = re.search(r"^\s*url\s*=\s*(.+?)\s*$", m[1], re.M) if m else None
    if not u:
        return ""
    q = re.match(r'"((?:\\.|[^"\\])*)"', u[1])
    v = q[1] if q else re.split(r"\s*[#;]", u[1])[0]         # (a comment may follow)
    return re.sub(r'\\([\\"])', r"\1", v)                   # (git quotes a value with # or ; and doubles a backslash)


def clean_url(url: str) -> str:
    """A URL for showing: no user:token@ of an https remote."""
    return re.sub(r"^(https?://)[^/@]+@", r"\1", url)


scrub = _rescue.scrub                   # git's words for showing or keeping: no user:token@ of any URL in them


def compare_link(url: str, old: str, new: str) -> str:
    """The commit list on GitHub (its compare page); other hosts: none, the dialog lists the commits anyway."""
    m = re.search(r"github\.com[:/]+([\w.-]+)/([\w.-]+?)(?:\.git)?/?$", url)
    if not (m and old and new):
        return ""
    return f"https://github.com/{m[1]}/{m[2]}/compare/{old}...{new}"


def _owner(path: str) -> tuple[bool, str]:
    """(this user owns path, the owner's name). Windows has no owners here."""
    if not hasattr(os, "getuid"):
        return True, ""
    try:
        uid = os.stat(path).st_uid
    except OSError:
        return False, "?"
    try:
        import pwd
        name = pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        name = str(uid)
    return uid == os.getuid(), name


def install(root: str | None = None) -> dict:
    """How this code is installed, from files only (no subprocess): cheap enough for any request."""
    root = os.path.abspath(root or package_root())
    version, url = _dist()
    dirs = _git_dirs(root)
    out = dict(root=root, version=version, kind="copy", how="", branch=None, head="", origin="", owner_ok=False, owner="",
               writable=False, url=url)
    if dirs is None:
        if os.path.basename(root) in ("site-packages", "dist-packages"):
            out["kind"] = "wheel"
            if IMAGE_ENV in os.environ:     # Celeris's own container image (Dockerfile)
                out["container"] = IMAGE + ":<version>" + os.environ[IMAGE_ENV].strip()
        if not version:
            m = re.search(r'^version\s*=\s*"([^"]+)"', _read(os.path.join(root, "pyproject.toml")), re.M)
            out["version"] = m[1] if m else ""
        rec = _release_record(root)
        if rec:
            out.update(how="release", release_version=str(rec.get("version") or ""))
        return out
    gitdir, common = dirs
    out["branch"], out["head"] = _head(gitdir, common)
    # the checkout's own version: an editable install's metadata keeps the version of its last pip install (a pull that
    # changed only the version needs no pip run)
    m = re.search(r'^version\s*=\s*"([^"]+)"', _read(os.path.join(root, "pyproject.toml")), re.M)
    if m:
        out["version"] = m[1]
    editable = (url.get("dir_info") or {}).get("editable") and _same_dir(url.get("url", ""), root)
    out.update(kind="checkout", how="editable" if editable else "pythonpath", gitdir=gitdir, common=common, origin=_origin_url(common))
    out["owner_ok"], out["owner"] = _owner(root)
    if out["owner_ok"]:
        out["owner_ok"] = _owner(common)[0]
    out["writable"] = all(os.access(p, os.W_OK) for p in (root, gitdir, common, os.path.join(root, "celeris")))
    return out


def _release_record(root: str) -> dict | None:
    """<prefix>/install.json of the release installer, when this copy is its <prefix>/app (else None)."""
    try:
        with open(os.path.join(os.path.dirname(root), "install.json"), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    return rec if isinstance(rec, dict) and rec.get("source") == "release" else None


def _same_dir(file_url: str, root: str) -> bool:
    from urllib.parse import urlparse
    from urllib.request import url2pathname
    p = urlparse(file_url)
    try:
        host = f"//{p.netloc}" if p.netloc.lower() not in ("", "localhost") else ""    # (Windows: a network share)
        if host and os.name != "nt":
            return False
        return p.scheme == "file" and os.path.samefile(url2pathname(host + p.path), root)    # (file:///C:/x is C:\\x)
    except OSError:
        return False


def from_releases(inst: dict) -> bool:
    """The install learns of updates from GitHub's releases (a release install, a wheel not installed from git, the
    container image), not from a git origin."""
    if inst["kind"] == "checkout":
        return False
    if inst["kind"] == "copy":
        return inst.get("how") == "release"
    return not ((inst.get("url") or {}).get("vcs_info") and (inst.get("url") or {}).get("url")) and bool(inst.get("version"))


def by_hand(inst: dict, result: dict | None = None) -> str:
    """How to update an install without a button; result: the check's answer (release_available names the version)."""
    new = (result or {}).get("version") if (result or {}).get("state") == "release_available" else ""
    if inst["kind"] == "wheel" and inst.get("container"):
        image = inst["container"].replace("<version>", new or "<version>")
        return (f"This is the Celeris container image. To update: pull {image}" + ("" if new else f" (the newest version is "
                f"on {RELEASES})") + " and start the container from it with the same folders mounted (-v): projects and "
                "settings in those folders are kept. A pip install inside the container is lost when it is recreated.")
    if inst["kind"] == "wheel":
        url = inst.get("url") or {}
        if url.get("vcs_info") and url.get("url"):      # installed from git: updated from git (its branch: the check's)
            rev = (url.get("vcs_info") or {}).get("requested_revision") or ""
            plain = bool(re.fullmatch(r"[\w.\-/]+", rev))   # (pip reads # and @ in a revision as URL parts)
            spec = clean_url(url["url"]) + (f"@{rev}" if rev and plain else "")
            if rev and not plain:
                return (f'This install is a pip package from the branch {rev}, not a git checkout. To update: install '
                        f'that branch of {clean_url(url["url"])} with pip (its name needs quoting in a pip URL) in this '
                        "environment, then restart the dashboard.")
            return (f'This install is a pip package, not a git checkout. To update: pip install --upgrade "git+{spec}" '
                    "in this environment, then restart the dashboard.")
        wheel = f"celeris-{new}-py3-none-any.whl" if new else "the newest release's wheel (celeris-<version>-py3-none-any.whl)"
        return (f"This install is a pip package. To update: download {wheel} from {(result or {}).get('link') or RELEASES}, "
                "run pip install --upgrade with that file in this environment (PyTorch stays as it is), then restart the "
                "dashboard.")
    if inst["kind"] == "copy" and inst.get("how") == "release":
        return (f"To update: download the newest release from {RELEASES}, unpack it and run install "
                "(install.bat on Windows, install.command on a Mac, install.sh on Linux).")
    if inst["kind"] == "copy":
        return (f"{inst['root']} is a copy of the code without git history. To update: replace it with a new copy, or clone "
                f"{UPSTREAM} and run from there, then restart the dashboard.")
    return ""


def describe_version(inst: dict) -> dict:
    """{commit, short, date, label, package} for the header and reports; date only where git may run (a checkout this user owns)."""
    commit = inst.get("head") or ((inst.get("url") or {}).get("vcs_info") or {}).get("commit_id") or ""
    date = ""
    if inst["kind"] == "checkout" and inst["owner_ok"] and commit:
        code, out, _ = _git(inst["root"], "log", "-1", "--format=%cI", commit)
        date = out.strip() if code == 0 else ""
    short = commit[:7]
    label = " · ".join(x for x in (short or (f"version {inst['version']}" if inst["version"] else "version unknown"), date[:10]) if x)
    return dict(commit=commit, short=short, date=date, label=label, package=inst.get("version") or "")


# --------------------------------------------------------------------------------------------- the code this process runs
CODE_CHECK_S = 5.0                  # the package's files are looked at no more often than this (CodeWatch.changes)


def package_dir() -> str:
    """The folder of the celeris package (package_root()/celeris: a checkout's, or site-packages' for a wheel)."""
    return os.path.join(package_root(), "celeris")


def _loaded_dir() -> str:
    import celeris
    return os.path.dirname(os.path.abspath(celeris.__file__))


def _code_files(pkg: str) -> dict:
    """{path in the package: (mtime_ns, size)} of its .py files: the package's folder and its subfolders (no __pycache__,
    no hidden folder), never more - a wheel's package_root is all of site-packages."""
    out, stack = {}, [""]
    while stack:
        rel = stack.pop()
        try:
            it = os.scandir(os.path.join(pkg, rel) if rel else pkg)
        except OSError:
            continue
        with it:
            for e in it:
                r = f"{rel}/{e.name}" if rel else e.name
                try:
                    if e.is_dir(follow_symlinks=False):
                        if e.name != "__pycache__" and not e.name.startswith("."):
                            stack.append(r)
                    elif e.name.endswith(".py"):
                        st = e.stat()
                        out[r] = (st.st_mtime_ns, st.st_size)
                except OSError:
                    pass
    return out


def _sha1(path: str) -> str | None:
    import hashlib
    try:
        with open(path, "rb") as f:
            return hashlib.sha1(f.read()).hexdigest()
    except OSError:
        return None


class CodeWatch:
    """The package's .py files as this process found them at its start, against the files on disk now: what a `git pull`
    without a restart, an edit not committed, a `pip install --upgrade` of a wheel or a copy over the folder changed (the
    commit alone sees only the first). At the start: every file's (mtime, size), then on a thread each one's SHA-1 (kept only
    when its stat did not change while it was read). changes(): a file whose stat differs is hashed once (per stat) and
    counts only when its content differs from the start's (a touch, or an edit put back, is no change); a file added or
    removed counts; for the package this process imported, so does a file modified after that import (`celeris._IMPORTED_NS`:
    between the import and this record - a licence question waiting at the terminal - the process may have loaded either
    version). At most every CODE_CHECK_S: one stat per file of the package (356 files: ~5 ms on a local disk)."""

    def __init__(self, pkg: str | None = None):
        self.pkg = os.path.abspath(pkg or package_dir())
        self.at = time.time()
        self.files = _code_files(self.pkg)
        t0 = None
        try:
            if os.path.samefile(self.pkg, _loaded_dir()):
                import celeris
                t0 = getattr(celeris, "_IMPORTED_NS", None)
        except OSError:
            pass
        self.early = {r for r, (m, _) in self.files.items() if t0 is not None and m > t0}
        self.hashes: dict = {}               # path -> SHA-1 of the content at the start (the thread)
        self._seen: dict = {}                # path -> ((mtime, size), SHA-1) of a file found changed, hashed once per stat
        self._last, self._last_t = None, 0.0
        self.lock = threading.Lock()
        threading.Thread(target=self._hash_start, daemon=True, name="code-watch").start()

    def _hash_start(self):
        for r, st in list(self.files.items()):
            p = os.path.join(self.pkg, r)
            h = _sha1(p)
            try:
                s = os.stat(p)
            except OSError:
                continue
            if h and (s.st_mtime_ns, s.st_size) == st:
                self.hashes[r] = h

    def changes(self, max_age: float | None = None) -> dict:
        """{files: changed / added / removed paths in the package, sorted; n; added; removed; loaded: those of the changed
        files this process has imported; digest: names the set (a dismissed notice comes back for another set)}."""
        now = time.monotonic()
        max_age = CODE_CHECK_S if max_age is None else max_age
        with self.lock:
            if self._last is not None and now - self._last_t < max_age:
                return self._last
            cur = _code_files(self.pkg)

            def now_hash(r):                 # (the file's content now: hashed once per stat)
                seen = self._seen.get(r)
                if seen is None or seen[0] != cur[r]:
                    seen = self._seen[r] = (cur[r], _sha1(os.path.join(self.pkg, r)))
                return seen[1]
            changed, added = [], []
            for r, st in cur.items():
                b = self.files.get(r)
                if b is None:
                    added.append(r)
                elif r in self.early:
                    changed.append(r)
                elif st != b:
                    h0 = self.hashes.get(r)      # (None: its stat changed before the start's hash was read - counted)
                    if h0 is None or now_hash(r) != h0:
                        changed.append(r)
            removed = [r for r in self.files if r not in cur]
            files = sorted(changed + added + removed)
            mods = set(sys.modules)
            loaded = [r for r in files if _module_name(r) in mods]
            import hashlib                   # (the set by content: a touch does not bring back a dismissed notice)
            digest = hashlib.sha1("\0".join(f"{r}:{now_hash(r) if r in cur else '-'}" for r in files).encode()).hexdigest()[:12] if files else ""
            self._last = dict(files=files, n=len(files), added=sorted(added), removed=sorted(removed), loaded=loaded, digest=digest)
            self._last_t = now
            return self._last


def _module_name(rel: str) -> str:
    parts = ["celeris", *rel[:-3].split("/")]
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


_BOOT = None
_BOOT_LOCK = threading.Lock()


def boot() -> dict:
    """This process's code as it started: {version (describe_version), watch (CodeWatch)}, recorded once, at the first call -
    webapp.main calls it first thing, before the licence question can wait at the terminal. For a package folder that is not
    the one this process imported (tests: package_root pointed at a clone) a new record each call."""
    global _BOOT
    pkg = package_dir()
    try:
        own = os.path.samefile(pkg, _loaded_dir())
    except OSError:
        own = False
    if not own:
        return dict(version=describe_version(install()), watch=CodeWatch(pkg))
    with _BOOT_LOCK:
        if _BOOT is None:
            _BOOT = dict(version=describe_version(install()), watch=CodeWatch(pkg))
        return _BOOT


# --------------------------------------------------------------------------------------------- the check
def _no_remote(state: str, err: str) -> dict:
    return dict(state=state, error=scrub(err.strip())[-600:], behind=0, ahead=0, remote_commit="", commits=[], newest=None, link="")


def _remote_commit(inst: dict, url: str, ref: str, in_checkout: bool) -> tuple[str | None, dict | None]:
    """The commit at ref on origin, or the "cannot check" result. Another user's checkout: asked from outside it, over
    network protocols only - its origin URL is that user's to set, and a file: (or local path) remote would run git's
    upload-pack on a repository folder they made, under this account."""
    if not siteconfig.may_check_updates():
        return None, _policy_result()
    if in_checkout:
        code, out, err = _git(inst["root"], "ls-remote", "origin", ref, timeout=T_REMOTE, remote=True)
    else:
        env = _git_env()
        env.update(GIT_SSH_COMMAND=_ssh_batch(None), GIT_ALLOW_PROTOCOL="https:http:ssh:git")
        code, out, err = _run(["git", "ls-remote", "--", url, ref], cwd=tempfile.gettempdir(), timeout=T_REMOTE, env=env)
    if code:
        low = err.lower()
        return None, _no_remote("no_access" if any(x in low for x in _NEEDS_CREDENTIALS) else "offline", err)
    return (out.split()[0] if out.split() else ""), None


def _check_identity(inst: dict) -> str:
    """The installed version and update source, including for wheels with no checkout HEAD."""
    import hashlib

    direct = inst.get("url") or {}
    vcs = direct.get("vcs_info") or {}
    fields = (inst.get("head"), inst.get("release_version") or inst.get("version"), inst.get("kind"), inst.get("how"),
              inst.get("origin"), inst.get("branch"), direct.get("url") if vcs else None,
              vcs.get("commit_id"), vcs.get("requested_revision"))
    return hashlib.sha256(json.dumps(fields).encode()).hexdigest()


def check(inst: dict | None = None, fetch: bool = True) -> dict:
    """Ask origin. state: up_to_date / behind / ahead / diverged / differs (origin has another commit, and this user cannot look
    closer) / no_branch / no_origin / detached / offline / no_access (origin needs credentials this account lacks) / no_git
    (nothing to ask: a copy, a wheel without a version) / release_available (a release install, a wheel or the container
    image: a newer release is out). Never raises for a remote that is not there."""
    inst = inst or install()
    res = _check(inst, fetch) if siteconfig.may_check_updates() else _policy_result()
    res.update(checked_at=time.time(), head=inst.get("head") or "", branch=inst.get("branch"),
               origin=clean_url(inst.get("origin") or ""), install_identity=_check_identity(inst))
    return res


def _policy_result() -> dict:
    """The check's answer under the administrator's policy `updates: off`: nothing was asked (state "policy")."""
    return dict(_no_remote("policy", ""), error=siteconfig.update_policy()["text"])


def _latest_release() -> tuple[int, dict]:
    """(HTTP status, JSON body) of GitHub's latest release, asked without credentials and without a prompt; (0, {}) when the
    network or the answer is not there. Never raises."""
    req = urllib.request.Request(LATEST_RELEASE_API, headers={"User-Agent": "celeris", "Accept": "application/vnd.github+json"})
    try:
        with netssl.urlopen(req, timeout=T_RELEASE, purpose="update") as r:
            body = json.loads(r.read().decode("utf-8"))
            return int(getattr(r, "status", 200) or 200), body if isinstance(body, dict) else {}
    except urllib.error.HTTPError as e:
        return e.code, {}
    except Exception:                       # noqa: BLE001 - offline, DNS, timeout, a broken answer: "cannot check"
        return 0, {}


def _check_release(inst: dict) -> dict:
    from celeris.installer import version_key
    status, body = _latest_release()
    if status in (401, 403, 404):
        return _no_remote("no_access", f"HTTP {status}")
    tag = body.get("tag_name") if status == 200 else None
    if not isinstance(tag, str) or not tag.strip():
        return _no_remote("offline", f"no release information (HTTP {status})" if status else "cannot reach GitHub")
    tag = tag.strip()
    version = tag[1:] if tag[:1] in "vV" else tag
    if version_key(version) > version_key(inst.get("release_version") or inst.get("version") or ""):
        return dict(_no_remote("release_available", ""), tag=tag, version=version, link=str(body.get("html_url") or RELEASES))
    return _no_remote("up_to_date", "")


def _check(inst: dict, fetch: bool) -> dict:
    if inst["kind"] == "copy" and inst.get("how") == "release":
        return _check_release(inst)
    if inst["kind"] != "checkout":
        vcs = (inst.get("url") or {}).get("vcs_info") or {}
        url = (inst.get("url") or {}).get("url") or ""
        if not (vcs.get("commit_id") and url):
            # a wheel (the release's, or the container image's) with a version: the newest release on GitHub
            return _check_release(inst) if inst["kind"] == "wheel" and inst.get("version") else _no_remote("no_git", "")
        rev = vcs.get("requested_revision")
        got, bad = _remote_commit(inst, url, f"refs/heads/{rev}" if rev else "HEAD", False)
        if bad:
            return bad
        return dict(_no_remote("up_to_date" if got == vcs["commit_id"] else "differs", ""), remote_commit=got or "")
    if not inst["branch"]:
        return _no_remote("detached", "")
    if not inst["origin"]:
        return _no_remote("no_origin", "")
    trusted = inst["owner_ok"]
    ref = f"refs/heads/{inst['branch']}"
    got, bad = _remote_commit(inst, inst["origin"], ref, trusted)
    if bad:
        return bad
    if not got:
        return _no_remote("no_branch", "")
    res = dict(_no_remote("up_to_date", ""), remote_commit=got)
    if got == inst["head"]:
        return res
    if not (trusted and inst["writable"] and fetch):
        return dict(res, state="differs")
    code, _, err = _git(inst["root"], "fetch", "--quiet", "--no-tags", "--no-recurse-submodules", "origin",
                        f"+{ref}:refs/remotes/origin/{inst['branch']}", timeout=T_FETCH, remote=True)
    if code:
        return dict(res, state="differs", error=scrub(err.strip())[-600:])
    code, out, err = _git(inst["root"], "rev-list", "--left-right", "--count", f"HEAD...{got}")
    if code:
        return dict(res, state="differs", error=scrub(err.strip())[-600:])
    ahead, behind = (int(x) for x in out.split())
    res.update(ahead=ahead, behind=behind, state="diverged" if ahead and behind else "behind" if behind else "ahead" if ahead else "up_to_date")
    if ahead and behind:                    # origin's branch replaced by a history without this commit (a new squashed release
        res["unrelated"] = _git(inst["root"], "merge-base", "HEAD", got)[0] != 0   # force-pushed): no fast-forward will ever reach it
    if behind:
        code, out, _ = _git(inst["root"], "log", "-n", "30", "--format=%H%x00%s%x00%cI%x00%an", f"HEAD..{got}")
        res["commits"] = [dict(zip(("commit", "subject", "date", "author"), line.split("\0"))) for line in out.splitlines() if line]
        res["newest"] = res["commits"][0] if res["commits"] else None
        res["link"] = compare_link(inst["origin"], inst["head"], got)
        res["torch_note"] = torch_note(inst, got)
    return res


def refusals(inst: dict, result: dict | None = None, *, launcher: bool = True) -> list[str]:
    """Why pulling here is refused, in plain words; empty: it may go ahead. Runs git status: not for a poll. launcher
    False (celeris update --check, itself possibly a running celeris.exe): no running Windows launcher is looked for."""
    if inst["kind"] != "checkout":
        return [by_hand(inst)]
    if not inst["owner_ok"]:
        return [f"{inst['root']} belongs to {inst['owner']}: only that account can update it."]
    if not inst["writable"]:
        return [f"This account cannot write to {inst['root']} or its .git folder."]
    out = []
    if why := transport_refusal(inst.get("origin") or ""):
        out.append(why)
    if not inst["branch"]:
        out.append(f"The checkout is not on a branch (detached head at {inst['head'][:7]}). Check out a branch by hand first.")
    code, st, err = _git(inst["root"], "-c", "core.fsmonitor=false", "status", "--porcelain", "--untracked-files=no")
    if code:
        out.append(f"git status failed: {err.strip()}")
    elif st.strip():
        names = [ln[3:] for ln in st.splitlines()]
        out.append(f"Local changes in {len(names)} tracked file{'s' * (len(names) != 1)} ({', '.join(names[:4])}{', ...' if len(names) > 4 else ''}). "
                   "Commit them or put them away by hand: an update does not touch them.")
    r = result or {}
    if r.get("state") == "diverged" and r.get("unrelated"):
        out.append(f"origin's {inst['branch']} was replaced by a history that does not contain this checkout's commit (a release "
                   "published as a new single commit, force-pushed): an update only fast-forwards. Clone the repository again, or "
                   f"run git fetch origin and git reset --hard origin/{inst['branch']} in {inst['root']} by hand once nothing "
                   "of yours is in it.")
    elif r.get("state") == "diverged":
        out.append(f"This branch has {r['ahead']} local commit{'s' * (r['ahead'] != 1)} not on origin and is {r['behind']} behind it (diverged). "
                   "Merge or rebase by hand: an update only fast-forwards.")
    elif r.get("state") == "ahead":
        out.append(f"This branch has {r['ahead']} local commit{'s' * (r['ahead'] != 1)} not on origin, and nothing new to take.")
    elif r.get("state") == "no_branch":
        out.append(f"origin has no branch {inst['branch']}.")
    if launcher and r.get("state") == "behind" and _on_windows() and r.get("remote_commit"):
        changed = needs_changed(inst, inst["head"], r["remote_commit"])
        if changed and reinstall_command(inst, changed):
            if exe := _blocking_launcher(inst):
                out.append(launcher_refusal(exe))
    return out


def _on_windows() -> bool:
    return sys.platform == "win32"


def _windows_scripts(executable: str | None = None) -> str:
    """The active Scripts directory, including Conda where python.exe is beside Scripts."""
    import ntpath
    import sysconfig

    if executable is None:
        return sysconfig.get_path("scripts")
    directory = ntpath.dirname(executable)
    return directory if ntpath.basename(directory).lower() == "scripts" else ntpath.join(directory, "Scripts")


def launchers_running(procs=None, scripts: str | None = None) -> list[str] | None:
    """Windows: the programs of this environment's Scripts folder (celeris-web.exe, celeris.exe, ...) that run now, in any
    process of this computer; pip, installing Celeris again, would have to replace them. None when the processes
    cannot be read (then only the program that started this process is known: running_launcher). procs: (pid, parent,
    executable, command line) rows, as installer._list_processes gives them."""
    import ntpath
    from .install_shortcuts import LAUNCHERS
    scripts = ntpath.normcase(ntpath.normpath(scripts or _windows_scripts()))
    if procs is None:
        try:
            from .installer import _list_processes
            procs = _list_processes("windows")
        except Exception:                   # noqa: BLE001 - not readable: the caller falls back
            return None
    names = {n.lower() for n in LAUNCHERS}
    out = []
    for _, _, exe, _ in procs:
        e = ntpath.normcase(exe or "")
        if e and ntpath.dirname(e) == scripts and ntpath.basename(e) in names and exe not in out:
            out.append(exe)
    return out


# --------------------------------------------------------------------------------------------- pull, reinstall, verify
_PLAIN = re.compile(r"^(http|git|ftp)://", re.I)


def transport_refusal(url: str) -> str:
    """Why origin's address is not updated from: http://, git:// and ftp:// neither encrypt nor name the server, so
    whoever stands between this machine and it chooses the code that runs here. "" for https, ssh and a local path
    (and for http to this machine itself: a mirror on localhost)."""
    if not _PLAIN.match(url or ""):
        return ""
    host = re.sub(r"^[a-z]+://(?:[^/@]*@)?", "", url, flags=re.I).split("/")[0].rsplit(":", 1)[0].strip("[]").lower()
    if host in ("localhost", "127.0.0.1", "::1"):
        return ""
    return (f"origin is {clean_url(url)}: that transport neither encrypts nor proves which server answers, so an update "
            "from it is refused. Give the checkout an https:// or ssh address (git remote set-url origin ...).")


def pull(inst: dict) -> tuple[bool, str]:
    """git pull --ff-only of the fixed remote and branch; (succeeded, git's words). A failure changes nothing. Refused
    unless the administrator's policy allows updates (siteconfig: updates allowed)."""
    if not siteconfig.may_apply_updates():
        return False, siteconfig.update_policy()["text"]
    if why := transport_refusal(inst.get("origin") or ""):
        return False, why
    if signed_setting()[0]:                 # the commit origin offers, checked before anything of it is in the checkout
        code, out, err = _git(inst["root"], "fetch", "--no-recurse-submodules", "origin", inst["branch"], timeout=T_PULL,
                              remote=True)
        if code:
            return False, scrub((out + err).strip())
        code, sha, err = _git(inst["root"], "rev-parse", "--verify", "FETCH_HEAD^{commit}")
        sha = sha.strip()
        if code or not re.fullmatch(r"[0-9a-f]{40,64}", sha):
            return False, scrub(err.strip()) or "git did not name the commit it fetched"
        code, _, err = _git(inst["root"], "verify-commit", sha)
        if code:
            return False, (f"The new commit {sha[:7]} of origin's {inst['branch']} carries no signature that this account's git "
                           "trusts (git verify-commit), and updates take signed commits only (update_signed): nothing was "
                           "changed." + (f" git: {scrub(err.strip())[-300:]}" if err.strip() else ""))
        code, out, err = _git(inst["root"], "merge", "--ff-only", sha, timeout=T_PULL)
    else:
        code, out, err = _git(inst["root"], "pull", "--ff-only", "--no-rebase", "--no-recurse-submodules", "origin",
                              inst["branch"], timeout=T_PULL, remote=True)
    text = scrub((out + err).strip())
    if code == 0 and inst.get("head"):
        text = "\n".join(x for x in (text, settle(inst["root"], inst["head"])) if x)
    return code == 0, text


SETTLE_S = 20.0                     # settle(): how long the files git just wrote may take to read as HEAD has them


def settle(root: str, old: str, limit: float | None = None) -> str:
    """After git moved the checkout from commit `old` to HEAD (a pull, a rollback): wait until every file the move changed reads as
    HEAD has it (git diff HEAD on those paths: git reads a file again whose size or time differs from its index), at most `limit`
    s. On Windows, the check right after an update and the one after its rollback each loaded celeris/__init__.py and audit.py
    with nothing in them, while both commits loaded a minute later: the check starts only once git's files read whole. "" when
    they do (or git cannot say), else what still differs (the check that follows says what that does)."""
    limit = SETTLE_S if limit is None else limit
    code, out, _ = _git(root, "diff", "--name-only", "-z", old, "HEAD")
    moved = set(out.split("\0")) - {""} if code == 0 else set()
    t0 = time.monotonic()
    while moved:
        code, out, _ = _git(root, "diff", "--name-only", "-z", "HEAD")
        if code:
            return ""
        left = sorted(moved & set(out.split("\0")))
        if not left:
            return ""
        if time.monotonic() - t0 >= limit:
            return (f"{len(left)} file(s) the update changed still differ from the commit {limit:.0f} s after git wrote them: "
                    + ", ".join(left[:8]) + (" ..." if len(left) > 8 else ""))
        time.sleep(0.5)
    return ""


def rollback(inst: dict, to: str, expect: str = "") -> tuple[bool, str]:
    """Take an update's own fast-forward back: the branch to commit `to` (git reset --keep), after a pull whose pip install failed or
    whose code does not load. Only in this account's own checkout on a branch (install(): never another user's, where no git command
    runs), only when `to` is an earlier commit of the branch (nothing that was not on it before is dropped; the pulled commits stay
    in origin's ref), and --keep refuses rather than touch a file changed by hand. expect: the commit the update pulled to - the
    checkout must still be there (a commit made in it while the new code was checked is a descendant of `to` too, and the reset
    took it off the branch). (succeeded, words)."""
    if inst["kind"] != "checkout" or not inst["owner_ok"] or not inst["writable"] or not inst["branch"]:
        return False, f"{inst['root']} is not this account's own checkout on a branch, so nothing was changed in it."
    if not re.fullmatch(r"[0-9a-f]{40,64}", to or ""):
        return False, "There is no known commit to go back to."
    if inst["head"] == to:
        return True, ""
    if expect and inst["head"] != expect:
        return False, (f"{inst['branch']} is at {inst['head'][:7]} now, not at {expect[:7]} the update pulled to (a commit made or "
                       "checked out since), so the checkout was left as it is.")
    code, _, err = _git(inst["root"], "merge-base", "--is-ancestor", to, "HEAD")
    if code:
        return False, (f"{to[:7]} is not an earlier commit of {inst['branch']} (now {inst['head'][:7]}), so the checkout was left as it is."
                       + (f" {err.strip()}" if err.strip() else ""))
    code, out, err = _git(inst["root"], "reset", "--quiet", "--keep", to)
    text = scrub((out + err).strip())
    if code == 0:
        text = "\n".join(x for x in (text, settle(inst["root"], inst["head"])) if x)
    return code == 0, text


def _project_needs(text: str) -> tuple[set, set]:
    """(dependencies, scripts) of a pyproject.toml's text: tomllib where Python has it; an environment made before Celeris
    required Python 3.12 may still run 3.10, which has none, when it updates - there the list is read up to its own closing
    bracket (one inside a string, as an extra's "uvicorn[standard]", does not end it: the dependencies after it were
    not seen, and pip did not run when one of them changed)."""
    try:
        import tomllib
        try:
            d = tomllib.loads(text).get("project") or {}
            return ({str(x) for x in d.get("dependencies") or []},
                    {f"{k} = {json.dumps(v)}" for k, v in (d.get("scripts") or {}).items()})
        except (tomllib.TOMLDecodeError, AttributeError, TypeError):
            pass                                  # (a file tomllib refuses: read as below)
    except ImportError:
        pass
    deps = set()
    m = re.search(r"^dependencies\s*=\s*\[", text, re.M)
    if m:
        for q in re.finditer(r"\"((?:[^\"\\]|\\.)*)\"|'([^']*)'|(\])|#[^\n]*", text[m.end():]):
            if q[3]:
                break
            if q[1] is not None or q[2] is not None:
                deps.add(q[1] if q[1] is not None else q[2])
    m = re.search(r"^\[project\.scripts\]\s*\n(.*?)(?=^\[|\Z)", text, re.M | re.S)
    scripts = {ln.strip() for ln in m[1].splitlines() if ln.strip()} if m else set()
    return deps, scripts


def needs_changed(inst: dict, old: str, new: str) -> dict | None:
    """What pyproject asks for that it did not ask for at commit old: {deps (new or changed), gone, scripts}; None when the same
    (or a commit is not there to compare)."""
    if not old or not new or old == new:
        return None
    a = _git(inst["root"], "show", f"{old}:pyproject.toml")
    b = _git(inst["root"], "show", f"{new}:pyproject.toml")
    if a[0] or b[0]:
        return None
    (d0, s0), (d1, s1) = _project_needs(a[1]), _project_needs(b[1])
    if d0 == d1 and s0 == s1:
        return None
    return dict(deps=sorted(d1 - d0), gone=sorted(d0 - d1), scripts=s0 != s1)


# ------------------------------------------------------------------ PyTorch of an install made by the installer
# An update never installs, upgrades or puts back PyTorch: only the installer moves it (installer.torch_step). When the
# installer of the code on disk (or of origin's newest commit) would install another PyTorch for the install's build
# than the one installed, the update notice, `celeris update` and `celeris doctor` say so (torch_note).
def _installer_env(root: str, sources: tuple = ("git", "release")) -> tuple[dict, str] | None:
    """(record, environment folder) of the installer's install whose <prefix>/app is root, when its environment
    <prefix>/env runs this process; None otherwise (a checkout or environment of the user's own: its PyTorch is the
    user's)."""
    prefix = os.path.dirname(os.path.abspath(root))
    try:
        with open(os.path.join(prefix, "install.json"), encoding="utf-8") as f:
            rec = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(rec, dict) or rec.get("source") not in sources or not isinstance(rec.get("build"), dict):
        return None
    env = os.path.join(prefix, "env")
    try:
        same = os.path.samefile(sys.prefix, env)
    except OSError:
        same = False
    return (rec, env) if same else None


def _torch_pins(text: str) -> dict:
    """TORCH and MACOS_TORCH of an install_build.py's text (literals only); {} when it has none."""
    import ast
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return {}
    out = {}
    for node in tree.body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id in ("TORCH", "MACOS_TORCH")):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def _installed_torch() -> str:
    try:
        import importlib.metadata as md
        return md.version("torch")
    except Exception:                       # noqa: BLE001 - not installed, broken metadata
        return ""


def _macos() -> str:
    import platform
    return platform.mac_ver()[0] if sys.platform == "darwin" else ""


def torch_note(inst: dict, commit: str | None = None, installed: str | None = None, macos: str | None = None) -> str:
    """One line when the installer of `commit` (None: the code that runs) installs another PyTorch for this install's
    build than the one installed: "PyTorch X is installed; this release is tested with Y (cu132 build). Run the
    installer again ..."; "" otherwise - also for a torch of another index (the user's own choice, which the installer
    keeps) and for every install the installer did not make."""
    from . import install_build
    found = _installer_env(inst.get("root") or "")
    if not found:
        return ""
    index = found[0]["build"].get("index")
    macos = _macos() if macos is None else macos
    if commit is None:
        pin = install_build.torch_version(index, macos)
    else:
        code, text, _ = _git(inst["root"], "show", f"{commit}:celeris/install_build.py")
        pins = _torch_pins(text) if code == 0 else {}
        pin = install_build.torch_version(index, macos, pins.get("TORCH") or {}, pins.get("MACOS_TORCH")) if pins else None
    installed = _installed_torch() if installed is None else installed
    base, _, tag = installed.partition("+")
    if not pin or not installed or base == pin or (tag and index and tag != index):
        return ""
    return (f"PyTorch {installed} is installed; this release is tested with {pin} ({index or 'default'} build). Run the "
            "installer again (install.sh / the installer app) to move to it.")


def python_hint(version_info=None) -> str:
    """After a failed pip install: the reason when this environment's Python is not 3.12 (pyproject's requires-python; an
    environment made before Celeris required it), else ""."""
    v = tuple((version_info or sys.version_info)[:2])
    if v == (3, 12):
        return ""
    return (f" This environment runs Python {v[0]}.{v[1]} and Celeris requires Python 3.12: run the installer again (it makes "
            "the environment again with Python 3.12), or make a new 3.12 environment and install Celeris into it.")


def _pip() -> list:
    return list(PIP) if PIP else [_python(), "-m", "pip"]


def reinstall_command(inst: dict, changed: dict) -> list | None:
    """editable: `pip install -e ROOT` in this environment. A checkout on PYTHONPATH: only the new dependencies; nothing to do when
    none is new (the package is not installed here)."""
    if inst["how"] == "editable":
        return [*_pip(), "install", "--no-input", "--disable-pip-version-check", "-e", inst["root"]]
    return [*_pip(), "install", "--no-input", "--disable-pip-version-check", *changed["deps"]] if changed["deps"] else None


def running_launcher(platform: str | None = None, argv0: str | None = None, executable: str | None = None) -> str:
    """Windows: the program of this environment's Scripts folder that started this process (celeris-web.exe of the
    Start menu shortcut, celeris.exe), "" otherwise. Such a launcher waits for Python to end, and pip, reinstalling
    the package, would have to replace the running .exe: Windows refuses that."""
    platform = sys.platform if platform is None else platform
    argv0 = (sys.argv[0] if sys.argv else "") if argv0 is None else argv0
    if platform != "win32" or not argv0 or not argv0.lower().endswith(".exe"):
        return ""
    import ntpath
    scripts = ntpath.normcase(ntpath.normpath(_windows_scripts(executable)))
    return argv0 if ntpath.normcase(ntpath.dirname(ntpath.abspath(argv0))) == scripts else ""


def _blocking_launcher(inst: dict) -> str:
    """A running Windows launcher that pip would replace when reinstalling Celeris from an editable checkout."""
    if inst["how"] != "editable":
        return ""
    running = launchers_running() if _on_windows() else None
    return running[0] if running else running_launcher()


def launcher_refusal(exe: str, python: str | None = None) -> str:
    """Why pip cannot run for an update while exe runs, and what to do instead."""
    python = python or _python()
    # PowerShell treats curly apostrophes in paths as single quotes too.
    quoted = re.sub(r"['‘’‚‛]", lambda m: m[0] * 2, python)
    return (f"This update changes the packages Celeris needs (pyproject.toml), so pip must install Celeris again, and "
            f"Windows does not let it replace {os.path.basename(exe)} while that program runs. Close the dashboard "
            "and any Celeris command windows. Open a new window and run the command for your shell, then start Celeris again.\n"
            f"In PowerShell\n& '{quoted}' -m celeris update\n"
            f'In Command Prompt (cmd)\n"{python}" -m celeris update')


def restore_command(inst: dict, old: str) -> list | None:
    """What puts the install of commit `old` back once its checkout is (the guard's, when pip ran for the update): editable, pip
    install -e again; on PYTHONPATH, old's dependencies as old's pyproject states them."""
    if inst["how"] == "editable":
        return [*_pip(), "install", "--no-input", "--disable-pip-version-check", "-e", inst["root"]]
    code, text, _ = _git(inst["root"], "show", f"{old}:pyproject.toml")
    deps = sorted(_project_needs(text)[0]) if code == 0 else []
    return [*_pip(), "install", "--no-input", "--disable-pip-version-check", *deps] if deps else None


# verify_code's script, run by the dashboard's interpreter in a new process on the code on disk: imports, builds the app
# (webapp.create's keywords project_dir, password, host, served, port are the contract), serves it on a free 127.0.0.1 port,
# asks its pages, reads the page's scripts (node --check when node is on PATH) and compiles celeris/_rescue.py. Its own empty
# project, workdir, config folder and password under a temporary folder: nothing of the user's is read or written.
_VERIFY = r'''
import http.client, inspect, json, os, py_compile, re, secrets, shutil, socket, subprocess, sys, threading, time, traceback, types
cfg = json.loads(sys.argv[1])
tmp, fails, notes = cfg["tmp"], [], []
if cfg.get("root"):                 # (python -c puts the working folder first: the install's own folder instead)
    sys.path[:1] = [cfg["root"]] if sys.path[:1] == [""] else [cfg["root"], *sys.path[:1]]
def emptied():
    """celeris modules loaded with nothing in them (a file read while it was being written)."""
    said = []
    for name, m in list(sys.modules.items()):
        f = getattr(m, "__file__", None) or ""
        if (name == "celeris" or name.startswith("celeris.")) and f.endswith(".py") and not any(
                not k.startswith("__") and not isinstance(v, types.ModuleType) for k, v in vars(m).items()):
            try:
                size = f"{os.path.getsize(f)} bytes"
            except OSError as e:
                size = f"not readable: {e}"
            said.append(f"{name} loaded with nothing in it from {f} (the file now: {size}).")
    return said
def out(code):
    sys.stdout.write("\n@@CELERIS-VERIFY@@" + json.dumps(dict(fails=fails, notes=notes)) + "\n")
    sys.stdout.flush()
    os._exit(code)
for k in list(os.environ):
    if k.startswith("CELERIS_WEB_"):
        os.environ.pop(k)
conf = os.path.join(tmp, "config")
os.makedirs(conf)
os.makedirs(os.path.join(tmp, "workdir"))
own = dict(CELERIS_CONFIG_DIR=conf, CELERIS_PROJECTS=os.path.join(conf, "projects.json"), CELERIS_GPU_LOCKS="off",
           CELERIS_UPDATE_CHECK="off", CELERIS_UPDATE_AUTO="off", CELERIS_LANES=os.path.join(conf, "lanes.yaml"),
           CELERIS_PRESETS=os.path.join(conf, "presets.yaml"), CELERIS_WORKFLOWS=os.path.join(conf, "workflows.yaml"),
           CELERIS_AUDIT_ANCHOR_DIR=os.path.join(tmp, "anchors"), CELERIS_CACHE_DIR=os.path.join(tmp, "cache"))
os.environ.update(own)
before = dict(os.environ)
try:
    import celeris, celeris.webapp as web, celeris.scheduler  # noqa: F401
    from celeris.project import Project
except BaseException:
    fails.append("Importing celeris.webapp and celeris.scheduler failed:\n" + traceback.format_exc()[-3000:])
    fails.extend(emptied())
    out(1)
# the package's import applied the administrator's locked settings (siteconfig.apply_env), which may name the user's or the
# administrator's own files (a locked CELERIS_PROJECTS ...): this process alone takes its temporary ones back - nothing
# outside it can, so no lock is lifted - and refuses to go on should a reader still name a file outside its folder. Every
# setting the import applied (the administrator's locks and defaults) is put back as it was before the import: this check
# writes where it would without an administrator's file, and its own paths are in its temporary folder
try:
    _applied = json.loads(os.environ.get("CELERIS_SITE_APPLIED") or "{}").get("set") or {}
except (ValueError, AttributeError):
    _applied = {}
for _k in list(_applied) if isinstance(_applied, dict) else []:
    if _k in before:
        os.environ[_k] = before[_k]
    else:
        os.environ.pop(_k, None)
os.environ.pop("CELERIS_SITE_APPLIED", None)
os.environ.update(own)
try:
    from celeris import userprojects as _up
    for _what, _p in (("project list", _up.path()), ("Celeris folder", _up.config_dir()),
                      ("audit anchor folder", os.environ.get("CELERIS_AUDIT_ANCHOR_DIR") or "")):
        if not os.path.realpath(_p).startswith(os.path.realpath(tmp) + os.sep):
            fails.append(f"The check's {_what} would be {_p}, outside its temporary folder: it was not run.")
            out(1)
except ImportError:
    pass
if cfg.get("root"):
    got = getattr(celeris, "__file__", None)
    got = os.path.dirname(os.path.abspath(got)) if got else "(a folder without __init__.py)"
    if os.path.normcase(os.path.realpath(got)) != os.path.normcase(os.path.realpath(os.path.join(cfg["root"], "celeris"))):
        fails.append(f"The check loaded celeris from {got}, not from the install in {cfg['root']}.")
        out(1)
try:
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen(64)
    port = sock.getsockname()[1]
    root = os.path.join(tmp, "project")
    Project(root)
    pw = secrets.token_urlsafe(18)
    kw = dict(project_dir=root, password=pw, host="127.0.0.1", served=False, port=port)
    have = inspect.signature(web.create).parameters
    app = web.create(os.path.join(tmp, "workdir"), **{k: v for k, v in kw.items() if k in have})
except BaseException:
    fails.append("Building the dashboard (webapp.create) failed:\n" + traceback.format_exc()[-3000:])
    fails.extend(emptied())
    out(1)
srv = []
try:
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, log_level="error"))
    def serve():
        try:
            server.run(sockets=[sock])
        except BaseException:
            srv.append(traceback.format_exc())
    th = threading.Thread(target=serve, daemon=True)
    th.start()
    t0 = time.time()
    while not server.started and th.is_alive() and time.time() - t0 < 90:
        time.sleep(0.05)
    if not server.started:
        fails.append("Serving the dashboard failed: " + (srv[0][-3000:] if srv else "it did not listen within 90 s"))
        out(1)
except BaseException:
    fails.append("Serving the dashboard failed:\n" + traceback.format_exc()[-3000:])
    out(1)
def get(path, auth=True, accept="application/json"):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=90)
    h = {"Accept": accept, "Accept-Encoding": "identity"}
    if auth:
        h["X-Celeris-Password"] = pw
    try:
        c.request("GET", path, headers=h)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()
def want(path, ok, **kw):
    try:
        st, body = get(path, **kw)
    except BaseException as e:
        fails.append(f"GET {path}: {type(e).__name__}: {e}")
        return b""
    if st not in ok:
        fails.append(f"GET {path}: HTTP {st} (wanted {' or '.join(map(str, ok))}) {body[:1500].decode(errors='replace')}")
        return b""
    return body
page = want("/project", (200,), accept="text/html").decode(errors="replace")
want("/", (200, 302, 303, 307), accept="text/html")
want("/api/project/update", (200,))
want("/api/project/update", (401,), auth=False)
want("/api/project", (200,))
files = []
for tag, path in re.findall(r'(<script[^>]*?\bsrc="(/web/[^"?#]+)[^"]*"[^>]*>)', page) + re.findall(r'(<link[^>]*?\bhref="(/web/[^"?#]+)[^"]*"[^>]*>)', page):
    try:
        st, body = get(path, accept="*/*")
    except BaseException as e:
        fails.append(f"GET {path}: {type(e).__name__}: {e}")
        continue
    if st == 404 and "onerror" in tag:
        continue
    if st != 200:
        fails.append(f"GET {path}: HTTP {st}")
    elif path.endswith(".js") and "type=\"module\"" not in tag:
        files.append((path, body))
for i, body in enumerate(re.findall(r"<script(?![^>]*\b(?:src|type)=)[^>]*>(.*?)</script>", page, re.S)):
    files.append((f"/project inline script {i + 1}", body.encode()))
node = shutil.which("node")
if node and files:
    d = os.path.join(tmp, "js")
    os.makedirs(d)
    for i, (path, body) in enumerate(files):
        f = os.path.join(d, f"{i}.js")
        with open(f, "wb") as fh:
            fh.write(body)
        try:
            r = subprocess.run([node, "--check", f], capture_output=True, text=True, timeout=60)
        except subprocess.TimeoutExpired:
            notes.append(f"node --check {path}: no answer")
            continue
        if r.returncode:
            fails.append(f"{path} does not parse (node --check):\n" + (r.stderr or r.stdout).replace(f, path)[-1500:])
elif files:
    notes.append(f"node is not on PATH: {len(files)} page scripts were read, not syntax-checked")
rescue = os.path.join(os.path.dirname(os.path.abspath(celeris.__file__)), "_rescue.py")
if os.path.isfile(rescue):
    try:
        py_compile.compile(rescue, cfile=os.path.join(tmp, "rescue.pyc"), doraise=True)
    except py_compile.PyCompileError as e:
        fails.append(f"celeris/_rescue.py (the next update's guard and the rescue script) does not compile: {e.msg[-1500:]}")
else:
    notes.append("celeris/_rescue.py is not there: the next update has no guard")
try:
    server.should_exit = True
    th.join(10)
    getattr(web, "stop_background", lambda *a: None)(5.0)
except BaseException:
    pass
out(1 if fails else 0)
'''


def cache_dir(*parts) -> str:
    """The user's cache folder for Celeris (CELERIS_CACHE_DIR, else $XDG_CACHE_HOME/celeris, else ~/.cache/celeris), owner-only."""
    base = (os.environ.get("CELERIS_CACHE_DIR")
            or os.path.join(os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache"), "celeris"))
    d = os.path.join(base, *parts)
    os.makedirs(d, mode=0o700, exist_ok=True)
    return d


VERIFY_AGAIN_S = 3.0                # verify_code: the pause before its second check


def _verify_once(env: dict) -> tuple[int, list, list]:
    """One run of _VERIFY in a new process: (exit code, fails, notes). Its working folder and bytecode cache (-X pycache_prefix)
    are its own temporary folder: the install's folder comes first on sys.path whatever folder the dashboard was started from (a
    `celeris` folder there was checked instead), and the sources are compiled as they are on disk now - no bytecode written
    beside them by an earlier process is read, and none this check compiles is left for the dashboard and jobs."""
    try:
        tmp = tempfile.mkdtemp(prefix="verify-", dir=cache_dir("update-verify"))
    except OSError:
        tmp = tempfile.mkdtemp(prefix="celeris-verify-")
    try:
        code, out, err = _run([_python(), "-X", f"pycache_prefix={os.path.join(tmp, 'pyc')}", "-c", _VERIFY,
                               json.dumps(dict(tmp=tmp, root=package_root()))], cwd=tmp, timeout=T_VERIFY, env=env)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    m = re.search(r"@@CELERIS-VERIFY@@(.*)$", out, re.M)
    try:
        rep = json.loads(m[1]) if m else {}
    except ValueError:
        rep = {}
    fails, notes = rep.get("fails") or [], rep.get("notes") or []
    if code == 124:
        fails.append(f"The check did not finish in {T_VERIFY:.0f} s: the new code hangs while it starts.")
    elif not code and not m:
        fails.append(f"The check ended without its report:\n{out.strip()[-3000:]}\n{err.strip()[-2000:]}".strip())
        code = 1
    elif code and not fails:
        fails.append(f"The check ended with exit code {code}:\n{(out[:m.start()] if m else out).strip()[-3000:]}\n{err.strip()[-2000:]}".strip())
    return code, fails, notes


def verify_code() -> tuple[bool, str]:
    """A new process loads the code on disk with this environment, builds and serves the dashboard on a free local port and asks
    its pages (_VERIFY): a dashboard that would not start is not restarted into. A failure is checked once more in another new
    process after VERIFY_AGAIN_S (not a hang): code that does not load fails both; a file read while it was still being written
    (seen on Windows) fails only the first, which is then a note. (passed, what failed)."""
    env = {k: v for k, v in os.environ.items() if k not in _HOLD_ENV and k != RESTART_ENV}
    if env.get("PYTHONPATH"):               # (the check runs in another folder: relative entries as this process reads them)
        here = os.getcwd()
        env["PYTHONPATH"] = os.pathsep.join(os.path.join(here, x) if x else here for x in env["PYTHONPATH"].split(os.pathsep))
    code, fails, notes = _verify_once(env)
    if (code or fails) and code != 124:
        first = fails
        time.sleep(VERIFY_AGAIN_S)
        code, fails, notes = _verify_once(env)
        if code or fails:
            notes = notes + ["checked twice, each time in a new process"]
        else:
            notes = notes + ["a first check failed and a second one in a new process passed; the first said: " + "\n".join(first)[-1500:]]
    text = "\n".join(fails + [f"({n})" for n in notes])
    return code == 0 and not fails, scrub(text)


# --------------------------------------------------------------------------------------------- the guard of a restart
def guard_timeout() -> float:
    try:
        return float(os.environ.get("CELERIS_UPDATE_GUARD_S") or GUARD_S)
    except ValueError:
        return GUARD_S


def _scope_prefix() -> list:
    """Under a systemd user service (a unit's processes end with its main process): the guard goes into a scope of its own."""
    if not os.environ.get("INVOCATION_ID") or not shutil.which("systemd-run"):
        return []
    cg = _rescue._read("/proc/self/cgroup")
    if ".service" not in cg or "/user@" not in cg:
        return []                           # (a system service: systemd-run --user would not reach its manager)
    return ["systemd-run", "--user", "--scope", "--quiet", "--collect"]


def guard_code(d: str, tag: str) -> str:
    """The guard's code in its own folder d/code-<tag>: _rescue.py and the siteconfig.py it loads from beside itself (the
    administrator's policy; without it the guard would refuse every update and run git with no transport), both as this
    process loaded them. Returns the script's path."""
    os.makedirs(d, mode=0o700, exist_ok=True)
    code_dir = tempfile.mkdtemp(prefix=f"code-{tag}-", dir=d)     # (a new folder of its own, 0700)
    for name, text in (("siteconfig.py", _SITECONFIG_SRC), ("_rescue.py", _RESCUE_SRC)):
        fd = os.open(os.path.join(code_dir, name), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    return os.path.join(code_dir, "_rescue.py")


def start_guard(inst: dict, old: str, new: str, port: int | None, host: str, pip_back: list | None, entry: str,
                relaunch: dict, checkout_lock=None) -> tuple[bool, str]:
    """Start the guard of the restart about to happen (_rescue.guard): (started, the marker file the restarted process writes once
    it serves, or why not). The guard runs a copy of the _rescue.py this process loaded (python -I: nothing of the checkout is
    imported), detached: its own session, and its first process ends at once. It inherits the open checkout lock
    so an updater cannot change the checkout while the guard may still put it back."""
    if not uses_exec():
        return False, "no exec on this system"
    if not port:
        return False, "the port is not known"
    if not _RESCUE_SRC or not _SITECONFIG_SRC:
        return False, "the guard's source could not be read at the start"
    d = cache_dir("update-guard")
    now = time.time()
    for name in os.listdir(d):              # (what earlier guards left: their own kinds of file only, a day old)
        p = os.path.join(d, name)
        try:
            if name.startswith(("code-", "guard-", "started-", "rescue-")) and now - os.path.getmtime(p) > 86400:
                shutil.rmtree(p) if os.path.isdir(p) and not os.path.islink(p) else os.unlink(p)
        except OSError:
            pass
    tag = f"{os.getpid()}-{int(now * 1000)}"
    cfgp, marker = (os.path.join(d, f"{n}-{tag}{e}") for n, e in (("guard", ".json"), ("started", ".json")))
    script = guard_code(d, tag)
    st = _rescue.proc_start(os.getpid())
    cfg = dict(root=inst["root"], branch=inst["branch"], old=old, new=new, pid=os.getpid(), start=st[1] if st else None, host=host,
               port=int(port), argv=restart_argv(), cwd=os.getcwd(), marker=marker, timeout=guard_timeout(), pip_back=pip_back,
               entry=entry, relaunch_state=dict(relaunch, port=int(port)), checkout_locked=checkout_lock is not None)
    for path, text in ((cfgp, json.dumps(cfg)),):
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
    env = {k: v for k, v in os.environ.items() if k not in _HOLD_ENV and k != RESTART_ENV}
    cmd = [_python(), "-I", "-B", script, "guard", cfgp]
    why = ""
    pre = _scope_prefix()
    for prefix in ([pre] if pre else []) + [[]]:
        try:                                # (close_fds: the listening socket the exec keeps is not the guard's to hold)
            p = subprocess.Popen(prefix + cmd, env=env, cwd=d, stdin=checkout_lock or subprocess.DEVNULL,
                                 start_new_session=True, close_fds=True)
        except OSError as e:
            why = str(e)
            continue
        try:
            code = p.wait(30)               # (the guard forks and its first process ends: nothing is left to reap)
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()
            code = -1
        if code == 0:
            return True, marker
        why = f"exit code {code}"
    shutil.rmtree(os.path.dirname(script), ignore_errors=True)    # (no guard: nothing of it is left)
    for p in (cfgp,):
        try:
            os.unlink(p)
        except OSError:
            pass
    return False, f"the guard did not start ({why})"


def write_marker(state: dict):
    """In the process after a restart, once it answers its own requests: the guard's marker (this pid)."""
    path = state.get("guard_marker")
    if not path:
        return
    try:
        tmp = f"{path}.{os.getpid()}.tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(dict(pid=os.getpid(), at=time.time()), f)
        os.replace(tmp, path)
    except OSError:
        pass


# --------------------------------------------------------------------------------------------- restart
def _python() -> str:
    return PYTHON or sys.executable


def restart_argv() -> list:
    """The command that started this process (python -m celeris.webapp ..., .../bin/celeris-web ...), with the absolute interpreter."""
    return [_python(), *sys.orig_argv[1:]]


def uses_exec() -> bool:
    """exec keeps the pid but also the children, whose ends only /proc lets the new process find (adopt_children)."""
    return sys.platform != "win32" and os.path.isdir("/proc/self/task")


_restart_state = None


def take_restart_state() -> dict:
    """In the process after a restart: what the one before asked it to remember; {} after a plain start. Leaves the environment
    clean (job processes inherit it)."""
    global _restart_state
    if _restart_state is None:
        raw = os.environ.pop(RESTART_ENV, "")
        try:
            _restart_state = json.loads(raw) if raw else {}
        except ValueError:
            _restart_state = {}
        if raw and isinstance(_restart_state, dict) and uses_exec():
            from . import hostmem
            hostmem.discard_inherited()
    return _restart_state


def restart(state: dict):
    """Replace this process by the same command, on code read anew. Does not return, unless the exec failed (OSError)."""
    for k in _HOLD_ENV:                     # (this process's own holds: closed by the exec, and no more true after it)
        os.environ.pop(k, None)
    argv = restart_argv()
    if os.environ.get("CELERIS_WEB_PORT"):       # (the port it serves on - a fallback port too: a supervisor's child set
        state = dict(state, port=int(os.environ["CELERIS_WEB_PORT"]))   # it in its own environment only)
    sys.stdout.flush()
    sys.stderr.flush()
    if uses_exec():
        os.environ[RESTART_ENV] = json.dumps(state)
        os.execv(argv[0], argv)
    sup = os.environ.get(SUPERVISOR_ENV)
    if sup:                                 # (supervised: the supervisor starts the new process once this one has ended)
        tmp = f"{sup}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f)
        os.replace(tmp, sup)
        os._exit(RESTART_EXIT)
    os.environ[RESTART_ENV] = json.dumps(dict(state, wait_pid=os.getpid()))     # (no exec: a new process waits for this one to end)
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if sys.platform == "win32" else 0
    subprocess.Popen(argv, creationflags=flags, close_fds=True)
    os._exit(0)


def needs_supervisor() -> bool:
    """A dashboard started here runs under supervise(): no exec to restart in place, and not already supervised."""
    return not uses_exec() and not os.environ.get(SUPERVISOR_ENV)


def _ends_with_me(proc):
    """Windows: the child ends when this process ends, however it ends (a job object closed with its last handle). Its
    own children - the dashboard's jobs - break away from the job and go on."""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)

        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ("r", "w", "o", "rb", "wb", "ob")]

        class Basic(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD), ("SchedulingClass", wintypes.DWORD)]

        class Extended(ctypes.Structure):
            _fields_ = [("Basic", Basic), ("Io", IO), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = Extended()
        info.Basic.LimitFlags = 0x2000 | 0x1000         # KILL_ON_JOB_CLOSE | SILENT_BREAKAWAY_OK
        k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info))
        k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(int(proc._handle)))
        return job                                       # (kept open for this process's life)
    except Exception:                                    # noqa: BLE001 - without it: as before (the child may outlive us)
        return None


def supervise(cmd: list, env: dict | None = None, out=None, cwd: str | None = None) -> int:
    """Run the dashboard command as a child and wait for it; after an update's restart (exit RESTART_EXIT with its state
    in the SUPERVISOR_ENV file) start it again with that state; otherwise end with its exit code. Ctrl+C reaches the
    child (same console and process group): this process lets it pass and ends when the child has. Closing the window
    ends both; SIGTERM / SIGHUP are passed on to the child; on Windows the child ends with this process."""
    import signal
    out = out or sys.stdout
    fd, state_file = tempfile.mkstemp(prefix="celeris-web-restart-", suffix=".json")
    os.close(fd)
    os.remove(state_file)
    env = dict(os.environ if env is None else env)
    env[SUPERVISOR_ENV] = state_file
    child = [None]

    def passed_on(sig, frame):                           # (a handler of its own, not SIG_IGN: an ignored signal stays
        p = child[0]                                     # ignored in the child after exec)
        if p is not None and sig != getattr(signal, "SIGINT", None) and p.poll() is None:
            try:
                p.send_signal(sig)
            except OSError:
                pass
    for s in ("SIGINT", "SIGBREAK", "SIGTERM", "SIGHUP"):
        if hasattr(signal, s) and not (os.name == "nt" and s == "SIGTERM"):
            try:
                signal.signal(getattr(signal, s), passed_on)
            except (OSError, ValueError):     # (not the main thread: tests)
                pass
    try:
        while True:
            child[0] = subprocess.Popen(cmd, env=env, cwd=cwd)
            _ends_with_me(child[0])                      # (its handle stays open while this process lives)
            code = child[0].wait()
            state = None
            if code == RESTART_EXIT:
                try:
                    with open(state_file, encoding="utf-8") as f:
                        state = json.load(f)
                    os.remove(state_file)
                except (OSError, ValueError):
                    state = None
            if not isinstance(state, dict):
                if code not in (0, 1, 2, RESTART_EXIT):     # (1, 2: the dashboard said why itself)
                    print(f"The dashboard was stopped (exit code {code}).", file=out, flush=True)
                return code
            print("Restarting the dashboard..." if state.get("kind") == "restart" else "Restarting the dashboard on the updated code...",
                  file=out, flush=True)
            env[RESTART_ENV] = json.dumps(state)
    finally:
        try:
            os.remove(state_file)
        except OSError:
            pass


def wait_before_serving(host: str, port: int, state: dict, limit: float = 30.0):
    """After a restart: until the process before has ended (a spawned restart) and the port can be bound (uvicorn exits if not)."""
    t0 = time.monotonic()
    pid = state.get("wait_pid")
    while pid and time.monotonic() - t0 < limit:
        from .project import is_process_alive
        if not is_process_alive(int(pid)):
            break
        time.sleep(0.2)
    while time.monotonic() - t0 < limit:
        try:
            fam = socket.AF_INET6 if ":" in host else socket.AF_INET
            with socket.socket(fam) as s:
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                s.bind((host, port))
            return
        except OSError:
            time.sleep(0.2)


def _children() -> list[int]:
    me, out = os.getpid(), []
    for d in os.listdir("/proc"):
        if d.isdigit():
            try:
                with open(f"/proc/{d}/stat", encoding="utf-8") as f:
                    s = f.read()
                if int(s[s.rindex(")") + 2:].split()[1]) == me:
                    out.append(int(d))
            except (OSError, ValueError, IndexError):
                pass
    return out


def adopt_children(on_exit=None) -> list[int]:
    """After an exec: this process's children (job processes started before it, which it now has no Popen for) are waited for, each
    on a thread, so an ended one does not stay a zombie that reads as alive; on_exit(pid) then. Call before starting any child:
    Popen's own waiting is not to be disturbed (only these pids are waited for). Linux only (uses_exec)."""
    kids = _children() if os.path.isdir("/proc/self/task") else []

    def wait(pid):
        try:
            os.waitpid(pid, 0)
        except OSError:
            pass
        if on_exit:
            on_exit(pid)
    for pid in kids:
        threading.Thread(target=wait, args=(pid,), daemon=True, name=f"reap-{pid}").start()
    return kids


# --------------------------------------------------------------------------------------------- settings
def check_setting() -> tuple[bool, str]:
    """(check automatically?, who said so: "policy" / "env" / "setting" / ""): off under the administrator's policy
    `updates: off` (siteconfig), else CELERIS_UPDATE_CHECK, else lanes.yaml local update_check (the Compute & storage page;
    the administrator's default or locked value through lanes.local_value)."""
    if not siteconfig.may_check_updates():
        return False, "policy"
    if siteconfig.locked_local("update_check"):         # (the administrator's locked value: lanes.local_value gives it)
        from .lanes import local_value
        v = local_value("update_check")
        return (v if isinstance(v, bool) else str(v).strip().lower() not in _OFF), "admin"
    if "CELERIS_UPDATE_CHECK" in os.environ:
        return os.environ["CELERIS_UPDATE_CHECK"].strip().lower() not in _OFF, "env"
    try:
        from .lanes import local_value
        v = local_value("update_check")
    except Exception:                       # noqa: BLE001 - a broken lanes.yaml must not stop anything
        v = None
    if v is None:
        return True, ""
    return (v if isinstance(v, bool) else str(v).strip().lower() not in _OFF), "setting"


def save_check_setting(on: bool):
    from .lanes import save_local_value
    save_local_value("update_check", bool(on))


def _env(*names) -> str | None:
    return next((os.environ[k] for k in names if k in os.environ), None)


def auto_setting() -> tuple[bool, str]:
    """(apply updates by itself?, who said so: "env" / "setting" / ""): CELERIS_UPDATE_AUTO in this dashboard's environment (so two
    dashboards of one machine can differ), else lanes.yaml local update_auto (the Compute & storage page); off by default.
    Containers update by replacing the image ("container"). The administrator can also turn this off ("policy")."""
    if not siteconfig.may_apply_updates():
        return False, "policy"
    if IMAGE_ENV in os.environ and install().get("container"):
        return False, "container"
    if siteconfig.locked_local("update_auto"):             # (the administrator's locked value: lanes.local_value gives it)
        from .lanes import local_value
        v = local_value("update_auto")
        return (v if isinstance(v, bool) else str(v).strip().lower() not in (*_OFF, "")), "admin"
    v = _env("CELERIS_UPDATE_AUTO")
    if v is not None:
        return v.strip().lower() not in (*_OFF, ""), "env"
    try:
        from .lanes import local_value
        v = local_value("update_auto")
    except Exception:                       # noqa: BLE001 - a broken lanes.yaml must not stop anything
        v = None
    if v is None:
        return False, ""
    return (v if isinstance(v, bool) else str(v).strip().lower() not in (*_OFF, "")), "setting"


def save_auto_setting(on: bool):
    from .lanes import save_local_value
    save_local_value("update_auto", bool(on))


def requests_setting() -> tuple[bool, str]:
    """(may scripts and agents update this dashboard - `celeris web update`, cel.update_dashboard -, who said so: "env" /
    "setting" / ""): CELERIS_UPDATE_REQUESTS in this dashboard's environment, else lanes.yaml local update_requests (the Compute &
    storage page; this account's file, so every dashboard of the account); off by default. The page's own Update button does
    not depend on it. Off whatever they say unless the administrator's policy allows updates (siteconfig: "policy")."""
    if not siteconfig.may_apply_updates():
        return False, "policy"
    if siteconfig.locked_local("update_requests"):             # (the administrator's locked value: lanes.local_value gives it)
        from .lanes import local_value
        v = local_value("update_requests")
        return (v if isinstance(v, bool) else str(v).strip().lower() not in (*_OFF, "")), "admin"
    v = _env("CELERIS_UPDATE_REQUESTS")
    if v is not None:
        return v.strip().lower() not in (*_OFF, ""), "env"
    try:
        from .lanes import local_value
        v = local_value("update_requests")
    except Exception:                       # noqa: BLE001 - a broken lanes.yaml must not stop anything
        v = None
    if v is None:
        return False, ""
    return (v if isinstance(v, bool) else str(v).strip().lower() not in (*_OFF, "")), "setting"


def signed_setting() -> tuple[bool, str]:
    """(does an update take only a signed commit?, who said so: "admin" / "env" / "setting" / ""): the administrator's locked
    value, else CELERIS_UPDATE_SIGNED, else lanes.yaml local update_signed; off by default (origin's commits are signed only
    where a site set that up). On: pull() fetches, asks `git verify-commit` about the commit it would take - the keys and
    allowed signers of this account's git configuration decide - and fast-forwards to exactly that commit or changes nothing."""
    try:
        from .lanes import local_value
        if siteconfig.locked_local("update_signed"):
            v = local_value("update_signed")
            return (v if isinstance(v, bool) else str(v).strip().lower() not in (*_OFF, "")), "admin"
        v = _env("CELERIS_UPDATE_SIGNED")
        if v is not None:
            return v.strip().lower() not in (*_OFF, ""), "env"
        v = local_value("update_signed")
    except Exception:                       # noqa: BLE001 - a setting that cannot be read asks for the check: nothing
        return True, "unreadable"           # unsigned is taken because lanes.yaml broke
    if v is None:
        return False, ""
    return (v if isinstance(v, bool) else str(v).strip().lower() not in (*_OFF, "")), "setting"


def save_requests_setting(on: bool):
    from .lanes import save_local_value
    save_local_value("update_requests", bool(on))


REQUESTS_OFF = ("Updates asked for by scripts and agents (celeris web update) are not allowed: that is the dashboard owner's switch "
                "on Project > Compute & storage (lanes.yaml local update_requests).")


def _positive(names, default: float) -> float:
    try:
        v = float(_env(*names) or "nan")
    except ValueError:
        return default
    return v if v > 0 else default


def auto_every_s() -> float:
    """How often an automatic update asks origin: CELERIS_UPDATE_EVERY_S (seconds), default 1 h."""
    return _positive(("CELERIS_UPDATE_EVERY_S",), AUTO_EVERY_S)


def auto_notice_s() -> float:
    """How long an automatic update waits for an idle dashboard before the header says so: CELERIS_UPDATE_AUTO_WAIT_H (hours), 24."""
    return 3600.0 * _positive(("CELERIS_UPDATE_AUTO_WAIT_H",), AUTO_NOTICE_H)


def policy_payload() -> dict:
    """The administrator's update policy as the page shows it: {level (off / notify / allowed), managed (not allowed),
    text, by, path, contact}."""
    p = siteconfig.update_policy()
    return dict(level=p["level"], managed=p["level"] != "allowed", text=p["text"], by=p["by"], path=p["path"],
                contact=p["contact"])


POLICY_ACTIONS = ("check", "update", "restart", "setting")


# --------------------------------------------------------------------------------------------- one dashboard's view of it
class Updates:
    """The dashboard's update state: the last check (kept in workdir/.update_check.json so that a restart does not ask again), the
    version this process runs, and the update in progress. hooks (from webapp.create; the defaults are for a dashboard that cannot
    restart): quiet() -> release (the queue and the live ticks stop between passes), context() -> {blocks, notes},
    state() -> what the next process must know, drain() (requests that change something finish), busy() -> why an automatic
    update must wait now (running jobs, a Live session, a request in progress), log(line) (the dashboard's log)."""

    def __init__(self, workdir: str, password: bool = False, host: str = "127.0.0.1", served: bool = False, hooks: dict | None = None,
                 port: int | None = None):
        self.workdir, self.password, self.host, self.served, self.port = workdir, password, host, served, port
        self.hooks = hooks or {}
        self.boot = time.time()
        b = boot()                          # (the commit and files as this process started: not the checkout's now)
        self.running, self.watch = b["version"], b["watch"]
        self.after = take_restart_state()
        self.lock = threading.Lock()
        self.checking = threading.Lock()
        self.progress = dict(phase="idle", log=[], error="")
        self.paused = ""                    # why new jobs are not started (the code on disk failed and could not be put back), or ""
        self._held = None                   # then: the quiet hook's release, kept until the code on disk loads
        self._old = ""                      # the checkout's commit when the update began
        self.wake = threading.Event()
        self.result = self._load() if check_setting()[0] or auto_setting()[0] else None
        self.auto = dict(state="off", target="", since=None, reasons=[], text="")    # the automatic update's last look (auto_tick)
        self._auto_logged = None
        self._broken = self._load_broken()  # {commit, why, at}: its update failed after the pull; not tried again automatically

    # ---- the check
    def _path(self):
        return os.path.join(self.workdir, ".update_check.json")

    def _load(self):
        try:
            with open(self._path(), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return None
        return d if isinstance(d, dict) else None

    def _save(self):
        tmp = f"{self._path()}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self.result, f)
            os.replace(tmp, self._path())
        except OSError:
            pass

    def _auto_path(self):
        return os.path.join(self.workdir, ".update_auto.json")

    def _load_broken(self) -> dict:
        try:
            with open(self._auto_path(), encoding="utf-8") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return {}
        return d.get("broken") or {} if isinstance(d, dict) else {}

    def _save_broken(self):
        tmp = f"{self._auto_path()}.{os.getpid()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(dict(broken=self._broken), f)
            os.replace(tmp, self._auto_path())
        except OSError:
            pass

    def check_now(self, min_age: float = 0.0) -> dict:
        """Ask the update source and reuse a recent answer only for the same install and source."""
        with self.checking:                 # (two clicks, or the thread: one after the other)
            inst = install()
            r = self._current_result(inst)
            if min_age > 0 and r and time.time() - float(r.get("checked_at") or 0) < min_age:
                return self.result
            self.result = check(inst)
            self._save()
        return self.result

    def _current_result(self, inst: dict) -> dict | None:
        r = self.result
        return r if r and r.get("install_identity") == _check_identity(inst) else None

    def loop(self):
        """The background check: FIRST_CHECK_S after the start, then at most every CHECK_EVERY_S (also over restarts); with
        automatic updates on, every auto_every_s(), and auto_tick() after each look (at least every 10 min while one waits)."""
        if self.wake.wait(FIRST_CHECK_S):
            self.wake.clear()
        while True:
            auto = auto_setting()[0]
            every = min(CHECK_EVERY_S, auto_every_s()) if auto else CHECK_EVERY_S
            if check_setting()[0] or auto:
                r = self._current_result(install())
                if r is None or time.time() - float(r.get("checked_at") or 0) >= every:
                    try:
                        self.check_now()
                    except Exception:       # noqa: BLE001 - silent: there is always the next time
                        pass
            try:
                self.auto_tick()
            except Exception as e:          # noqa: BLE001 - the next tick tries again
                self._auto_set("failed", self.auto.get("target") or "", text=f"{type(e).__name__}: {e}")
            self.wake.wait(min(600.0, every))
            self.wake.clear()

    def start(self):
        threading.Thread(target=self.loop, daemon=True, name="update-check").start()
        if self.port:
            threading.Thread(target=self._serving, daemon=True, name="update-serving").start()

    def _serving(self, limit: float = 900.0, guard_wait: float | None = None):
        """Once this dashboard answers its own requests (not just its port: an update's exec keeps the listening socket open): the
        guard's marker after an update's restart, and the history notes the commit as one a dashboard started on (what
        `_rescue.py back` goes back to)."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < limit:
            if _rescue.answers(self.host, int(self.port))[0]:
                break
            time.sleep(0.5)
        else:
            return
        write_marker(self.after)
        inst = install()
        if inst["kind"] != "checkout" or not inst["owner_ok"] or not inst["writable"]:
            return
        if self.after.get("guard_marker"):  # a guard watches this restart: its own check writes "started" and marks the commit
            if guard_wait is None:          # good (the verdict `celeris web update` waits for), or puts the checkout back
                until = self.after.get("guard_until")       # (the old process's: the guard's timeout is the old code's)
                guard_wait = max(0.0, float(until) - time.time()) if until else guard_timeout() + GUARD_GONE_S
            self._guard_gone(inst, guard_wait)
            return
        try:
            if self.running["commit"]:
                _rescue.mark_good(inst["root"], self.running["commit"])
            eid = self.after.get("entry")
            if eid and any(e.get("id") == eid and e.get("result") == "restarting" for e in _rescue.read_history(inst["root"])["entries"]):
                _rescue.amend(inst["root"], eid, result="started")      # (no guard watches it: none would note it)
        except Exception:                   # noqa: BLE001 - a note only
            pass

    def _guard_gone(self, inst: dict, wait: float):
        """A guarded restart that serves: the guard's verdict comes within its own timeout. Still "restarting" after `wait` s,
        with the marker this process wrote still there (the guard's _cleanup removes it on every path that ends with a
        verdict), the guard ended without one (its session killed, out of memory, killed by hand): the entry is noted
        "started" and the commit good here, as without a guard - else the entry stayed "restarting" and `_rescue.py back` /
        last_good skipped the commit."""
        eid, marker = self.after.get("entry"), self.after.get("guard_marker")
        t0 = time.monotonic()
        while True:
            try:
                e = next((x for x in _rescue.read_history(inst["root"])["entries"] if x.get("id") == eid), None)
            except Exception:               # noqa: BLE001 - a note only
                return
            if not e or e.get("result") != "restarting":
                return                      # (the guard's verdict, or no entry to amend)
            if time.monotonic() - t0 >= wait:
                break
            time.sleep(min(1.0, max(0.05, wait / 20)))
        if not os.path.exists(marker):      # (removed: the guard is ending with its verdict now)
            return
        try:                                # (only while still "restarting": a verdict written since stays)
            if _rescue.amend_if(inst["root"], eid, "restarting", result="started",
                                words="It served; the guard gave no verdict (its process ended?).") and self.running["commit"]:
                _rescue.mark_good(inst["root"], self.running["commit"])
        except Exception:                   # noqa: BLE001 - a note only
            pass

    def history(self, inst: dict, n: int = 8) -> list:
        """The checkout's last update entries (this account's own checkout only)."""
        if inst["kind"] != "checkout" or not inst["owner_ok"]:
            return []
        try:
            return _rescue.read_history(inst["root"])["entries"][-n:]
        except Exception:                   # noqa: BLE001
            return []

    def _record(self, inst: dict, **entry) -> str:
        if inst["kind"] != "checkout" or not inst["owner_ok"] or not inst["writable"]:
            return ""
        try:
            return _rescue.record(inst["root"], by="dashboard", **entry)
        except Exception:                   # noqa: BLE001 - the history must never stop an update
            return ""

    # ---- may this dashboard do it
    def network_open(self) -> bool:
        """Listening on the network without a password: anyone who reaches the port may call the API."""
        return not self.password and self.host not in ("127.0.0.1", "localhost", "::1")

    def button_refused(self, inst: dict, auto: bool = False) -> str:
        """Why this dashboard has no update button at all, in plain words ("" : it has). Not a matter of the moment's state.
        auto: for the automatic update, which no request starts (the setting's own POST is refused on such a dashboard)."""
        pol = siteconfig.update_policy()
        if pol["level"] != "allowed":
            return pol["text"]
        if not auto and self.network_open():
            return "This dashboard listens on the network without a password: updating from the page is off."
        if inst["kind"] != "checkout":
            return by_hand(inst)
        if not inst["owner_ok"]:
            return f"{inst['root']} belongs to {inst['owner']}: only that account can update it. Ask them, or run your own checkout."
        if not self.served:
            return "This dashboard was not started by celeris-web, so it cannot restart itself. Run celeris update, then restart it."
        return ""

    def payload(self, detail: bool = False) -> dict:
        """What the page shows. detail (the dialog; runs git status): refusals, blocks and notes for right now."""
        inst = install()
        on, off_by = check_setting()
        r = self._current_result(inst)
        code = self.code_state(inst)
        restart_needed = bool(code["commit_moved"] or code["n_files"])
        refused = self.button_refused(inst)
        hist = self.history(inst)
        d = dict(boot=self.boot, pid=os.getpid(), version=self.running, install={**{k: inst.get(k) for k in ("kind", "how", "root", "branch", "owner", "writable", "container")},
                                                                                 "releases": from_releases(inst)},
                 origin=clean_url(inst.get("origin") or ""), head=inst["head"], check=dict(on=on, off_by=off_by), result=r, restart_needed=restart_needed,
                 code=code, by_hand=by_hand(inst, r), no_button=refused, no_restart=self.restart_refused(inst), progress=dict(self.progress),
                 restarted=self.after or None, paused=self.paused or None,
                 notice=self._notice(r, restart_needed, hist, code), auto=self.auto_payload(), requests=self.requests_payload(),
                 rescue=os.path.join(inst["root"], "celeris", "_rescue.py") if inst["kind"] == "checkout" else "",
                 restart_entry=self.restart_entry(inst), policy=policy_payload())
        if detail:
            d["history"] = hist
            ctx = self.hooks["context"]() if "context" in self.hooks else dict(blocks=[], notes=[])
            if d["auto"]["on"]:
                d["auto"]["busy_now"] = self._busy()
            state = (r or {}).get("state")          # (nothing to pull, a restart waiting: it pulls nothing, so nothing to refuse)
            pulling = state == "behind" or (state in ("ahead", "diverged", "no_branch") and not restart_needed)
            d.update(blocks=ctx["blocks"], notes=ctx["notes"], refusals=refusals(inst, r) if pulling and not refused else [])
        return d

    def code_state(self, inst: dict, max_age: float | None = None) -> dict:
        """The code this process runs against the files on disk (CodeWatch: at most every CODE_CHECK_S): {commit_moved (the
        checkout's HEAD is not the commit it started on), running, head, files (changed / added / removed .py paths in the
        package, the first 40), n_files, loaded (those of them this process has imported), n_loaded, digest}."""
        ch = self.watch.changes(max_age)
        moved = bool(inst["kind"] == "checkout" and inst["head"] and self.running["commit"] and inst["head"] != self.running["commit"])
        return dict(commit_moved=moved, running=self.running["commit"], head=inst.get("head") or "", files=ch["files"][:40],
                    n_files=ch["n"], loaded=ch["loaded"][:40], n_loaded=len(ch["loaded"]), digest=ch["digest"])

    def boot_payload(self) -> dict:
        """The page's cheap poll (GET /api/project/update/boot): which process answers - a new boot = the dashboard restarted."""
        return dict(boot=self.boot, pid=os.getpid(), commit=self.running["commit"], label=self.running["label"])

    def auto_payload(self) -> dict:
        on, by = auto_setting()
        return dict(on=on, by=by, every_s=auto_every_s(), notice_s=auto_notice_s(), broken=self._broken or None,
                    settable=by != "container" and not self.network_open(), **(self.auto if on else dict(state="off")))

    def restart_entry(self, inst: dict) -> dict | None:
        """The history entry of the restart that started this process ({id, result, words}; result "restarting" until the guard,
        or _serving when no guard watches, says "started" - or put_back / did_not_start): what `celeris web update` waits for.
        A process the guard started again after a put-back carries that entry as `recovered`. None without one."""
        eid = (self.after or {}).get("entry") or (self.after or {}).get("recovered")
        if not eid or not self.port or inst["kind"] != "checkout" or not inst["owner_ok"]:
            return None                     # (no port: no guard and no _serving to note "started" - nothing to wait for)
        try:
            e = next((e for e in reversed(_rescue.read_history(inst["root"])["entries"]) if e.get("id") == eid), None)
        except Exception:                   # noqa: BLE001 - a note only
            return None
        return None if e is None else dict(id=eid, result=e.get("result") or "", words=scrub(str(e.get("words") or ""))[-1500:],
                                           to=e.get("to") or "")

    def requests_payload(self) -> dict:
        on, by = requests_setting()
        return dict(on=on, by=by, settable=not self.network_open())

    def _notice(self, r: dict | None, restart_needed: bool, hist: list | None = None, code: dict | None = None) -> dict | None:
        """The header's notice; key = what a viewer dismisses (one version, one failed update; a pause cannot be dismissed). A
        failed update (taken back before the restart, or put back by the guard after it) is shown for a week, until origin offers
        another commit (the automatic update's own notices first)."""
        if self.paused:
            return dict(kind="paused", key="paused", text=self.paused)
        a = self.auto
        if auto_setting()[0] and a.get("target"):
            if a["state"] == "waiting" and a.get("since") and time.time() - a["since"] >= auto_notice_s():
                return dict(kind="auto_wait", key=f"autowait:{a['target']}", since=a["since"], target=a["target"],
                            text="; ".join(a.get("reasons") or []))
            if a["state"] in ("refused", "broken"):
                return dict(kind="auto_" + a["state"], key=f"auto{a['state']}:{a['target']}", target=a["target"], text=a.get("text") or "")
        last = next((e for e in reversed(hist or []) if e.get("by") in ("dashboard", "guard", "cli")), None)
        offer = r.get("remote_commit") if r and r.get("state") == "behind" else ""
        newer = bool(offer and last and offer != last.get("to"))          # (a fix to take: that notice instead)
        if (last and last.get("result") in ("put_back", "did_not_start", "rolled_back", "rollback_failed") and not newer
                and time.time() - float(last.get("at") or 0) < 7 * 86400):
            return dict(kind="failed", key="failed:" + str(last.get("id")), result=last["result"], to=last.get("to") or "",
                        back=last.get("from") or "", text=last.get("words") or "", at=last.get("at"), what=last.get("what") or "update")
        if restart_needed:                  # the commit moved (a pull by hand) and / or the package's files changed on disk
            c = code or dict(commit_moved=True, head="", files=[], n_files=0, n_loaded=0, digest="")
            return dict(kind="restart", key=f"restart:{self.running['commit']}:{c['head'] if c['commit_moved'] else ''}:{c['digest']}",
                        commit_moved=c["commit_moved"], head=c["head"], files=c["files"][:8], n_files=c["n_files"], n_loaded=c["n_loaded"])
        if r and r.get("state") == "behind":
            return dict(kind="update", key=r["remote_commit"], behind=r["behind"], newest=r.get("newest"), link=r.get("link"))
        if r and r.get("state") == "release_available":
            return dict(kind="release", key=r["tag"], tag=r["tag"], version=r["version"], link=r["link"])
        if r and r.get("state") == "differs" and (r.get("remote_commit") or "") != self.running["commit"]:
            return dict(kind="differs", key=r["remote_commit"])
        return None

    # ---- the update
    def _phase(self, phase: str, line: str = ""):
        with self.lock:
            self.progress["phase"] = phase
            if line:
                self.progress["log"] = (self.progress["log"] + [scrub(line)])[-200:]

    def _fail(self, text: str):
        with self.lock:
            self.progress.update(phase="failed", error=scrub(text))

    # ---- the automatic update
    def _busy(self) -> list[str]:
        """Why an automatic update must wait now (the busy hook and the restart's blocks), in words; [] : the dashboard is idle."""
        out = list(self.hooks["busy"]()) if "busy" in self.hooks else []
        if "context" in self.hooks:
            out += self.hooks["context"]()["blocks"]
        return out

    def _log(self, line: str):
        line = f"[update] {line}"
        print(line, flush=True)
        if "log" in self.hooks:
            try:
                self.hooks["log"](line)
            except Exception:               # noqa: BLE001 - a log line must not stop the update
                pass

    def _auto_set(self, state: str, target: str = "", text: str = "", reasons: list | None = None) -> str:
        """Record the automatic update's state; a line in the log when it changes (a waiting one: once per commit, and once more when
        it has waited auto_notice_s())."""
        a = self.auto
        since = a.get("since") if a.get("state") == state and a.get("target") == target and a.get("since") else time.time()
        self.auto = dict(state=state, target=target, since=since, reasons=list(reasons or []), text=text, at=time.time())
        long = state == "waiting" and time.time() - since >= auto_notice_s()
        key = (state, target, long) if state in ("waiting", "idle", "off", "applying") else (state, target, text)
        if key != self._auto_logged and state not in ("idle", "off"):
            self._auto_logged = key
            short = target[:7]
            self._log({"waiting": f"automatic update to {short} waits ({'; '.join(reasons or [])})"
                                  + (f" - for {(time.time() - since) / 3600:.0f} h now: it is not forced" if long else ""),
                       "refused": f"automatic update to {short} refused: {text}",
                       "broken": f"automatic update to {short} not tried again: {text}",
                       "failed": f"automatic update to {short} failed (tried again at the next look): {text}",
                       "applying": f"updating automatically to {short}"}.get(state, f"automatic update: {state} {text}"))
        elif state in ("idle", "off"):
            self._auto_logged = None
        return state

    def auto_tick(self) -> str:
        """One look of the automatic update (Updates.loop, after each check): when on and origin has a new commit (or the code on
        disk is newer than what runs), the button's own path - but only while _busy() says nothing. Returns the state: off / idle /
        waiting / refused / broken (this commit failed before) / applying / failed."""
        if not auto_setting()[0]:
            return self._auto_set("off")
        inst = install()
        r = self._current_result(inst)
        restart_needed = bool(inst["kind"] == "checkout" and inst["head"] and self.running["commit"] and inst["head"] != self.running["commit"])
        behind = bool(r and r.get("state") == "behind")
        target = r["remote_commit"] if behind else inst["head"] if restart_needed else ""
        if not target:
            return self._auto_set("idle")
        if self.progress["phase"] not in ("idle", "failed", "resumed"):
            return self.auto["state"]                    # (one is going on: the button's, or this one's)
        if self._broken.get("commit") == target:
            return self._auto_set("broken", target, text=f"its update failed at {time.strftime('%Y-%m-%d %H:%M', time.localtime(self._broken.get('at') or 0))} "
                                                         f"({self._broken.get('why') or 'see the log'}); waiting for a newer commit on origin")
        no = self.button_refused(inst, auto=True) or (" ".join(refusals(inst, r)) if behind else "")
        if no:
            return self._auto_set("refused", target, text=no)
        busy = self._busy()
        if busy:
            return self._auto_set("waiting", target, reasons=busy)
        self._auto_set("applying", target)
        ok, why = self.begin(auto=True)
        if not ok:
            return self._auto_set("waiting", target, reasons=[why])
        return "applying"

    def _auto_ended(self):
        """After an automatic update that did not restart: what became of it."""
        p = self.progress
        if self.auto.get("state") != "applying":
            return
        if self._broken.get("commit") and float(self._broken.get("at") or 0) >= float(self.auto.get("since") or 0):
            self._auto_set("broken", self._broken["commit"], text=self._broken.get("why") or p.get("error") or "")
        elif p.get("phase") == "failed":
            self._auto_set("failed", self.auto["target"], text=(p.get("error") or "")[:600])
        else:
            self._auto_set("idle")

    def begin(self, auto: bool = False, by: dict | None = None) -> tuple[bool, str]:
        """Start the update on a thread. (False, why) when it is refused now; the rest is reported in progress. auto: from auto_tick
        (no request: the network rule of button_refused does not apply; the busy hook is asked again once the queue is held).
        by: an update asked for by a script or an agent (`celeris web update`: audit.requester() + via / reason / agent), kept
        as requested_by in the restart state and logged; the same path and refusals as the button."""
        inst = install()
        no = self.button_refused(inst, auto=auto)
        if no:
            return False, no
        ctx = self.hooks["context"]() if "context" in self.hooks else dict(blocks=[])
        if ctx["blocks"]:
            return False, " ".join(ctx["blocks"])
        return self._begin_work(inst, auto=auto, by=by)

    def _begin_work(self, inst: dict, auto: bool = False, requested: dict | None = None,
                    by: dict | None = None) -> tuple[bool, str]:
        checkout_lock = None
        with self.lock:
            busy = self.progress["phase"] not in ("idle", "failed", "resumed")
        if busy:
            return False, "An update or a restart is already going on." if requested is not None else "An update is already going on."
        if inst["kind"] == "checkout" and inst["owner_ok"] and (
            inst["writable"] or requested is None or inst["head"] != self.running["commit"]
        ):
            checkout_lock, no = _try_checkout_update_lock(inst)     # (outside self.lock: it may wait for the last guard)
            if no:
                return False, no
        with self.lock:
            if self.progress["phase"] not in ("idle", "failed", "resumed"):
                if checkout_lock is not None:
                    checkout_lock.close()
                return False, "An update or a restart is already going on." if requested is not None else "An update is already going on."
            self.progress = dict(phase="starting", log=[], error="", auto=auto)
            if requested is not None:
                self.progress["restart"] = True
            if by is not None:
                self.progress["requested_by"] = dict(by)
        try:
            threading.Thread(target=self._work, args=(auto,), kwargs=dict(requested=requested, by=by, checkout_lock=checkout_lock),
                             daemon=True, name="update").start()
        except Exception as e:
            if checkout_lock is not None:
                checkout_lock.close()
            self._fail(str(e))
            return False, str(e)
        return True, ""

    def _work(self, auto: bool = False, requested: dict | None = None, by: dict | None = None, checkout_lock=None):
        release, self._held = self._held, None          # (paused after an earlier failure: that pause goes on)
        try:
            if release is None:
                self._phase("waiting", "Waiting for the queue to finish its pass; no job starts from here until the restart.")
                release = self.hooks["quiet"]() if "quiet" in self.hooks else None
            busy = self._busy() if auto else []         # (a job may have started between the look and the queue's pause)
            if busy:
                with self.lock:
                    self.progress.update(phase="idle", error="")
                self._auto_set("waiting", self.auto.get("target") or "", reasons=busy)
                return
            if requested is not None:
                self._restart_now(requested, checkout_lock)
            else:
                self._update(auto, by=by, checkout_lock=checkout_lock)
        except Exception as e:              # noqa: BLE001 - told on the page
            self._fail(f"{type(e).__name__}: {e}")
        finally:
            if checkout_lock is not None:
                checkout_lock.close()
            if release and self.paused:
                self._held = release        # the code on disk does not load: no new job starts on it (paused says why)
            elif release:
                release()                   # (still here: it failed with the code on disk loading, or it was taken back. The queue goes on)
            if auto:
                self._auto_ended()

    def _back(self, new: str, what: str, detail: str, pip_back: list | None = None):
        """The code pulled to `new` cannot be used (what: why, in words): the checkout goes back to the commit before the pull (only
        the update's own fast-forward is taken back: commits made in the checkout since the dashboard started stay), and new jobs
        start again only if that loads; else they stay paused (self.paused) until the code on disk loads."""
        to = self._old
        self._broken = dict(commit=new, why=what, at=time.time())      # (not tried again automatically: auto_tick)
        self._save_broken()
        self._phase("rollback", f"Putting the checkout back to {to[:7]}, the commit before the update.")
        inst = install()
        ok, text = rollback(inst, to, expect=new)
        reset = ok
        if text:
            self._phase("rollback", text)
        if ok and pip_back:
            # A fast-forward can change a package pin. Restore it before checking whether the code from before the update loads.
            env = {k: v for k, v in os.environ.items() if k not in _HOLD_ENV}
            cmd, env, offline = _rescue.offline_pip(pip_back, env)
            self._phase("rollback", " ".join(cmd))
            code, out, err = _run(cmd, cwd=inst["root"], timeout=T_PIP, env=env)
            output = (out + err).strip()[-3000:]
            if output:
                self._phase("rollback", output)
            if code:
                problem = (_rescue.OFFLINE_PIP_FAILED if offline else
                           f"pip could not restore the packages for {to[:7]}. Check its output and rerun the command in the update log.")
                detail = "\n".join(part for part in (detail, problem) if part)
        if ok:
            self._phase("rollback", f"Loading {to[:7]} in a separate process.")
            ok, vtext = verify_code()
            if not ok:
                text = f"{to[:7]} does not load either: {vtext[-1500:]}"
        if ok:
            self.paused = ""
            self._record(install(), **{"from": to, "to": new}, result="rolled_back", reset=True,
                         words=f"{what} Put back to {to[:7]}.\n{detail}")
            return self._fail(f"{what} The checkout was put back to {to[:7]}, the commit before the update, and that loads: jobs go on "
                              f"starting with it, and this dashboard was not restarted.\n{detail}")
        self.paused = (f"{what} Putting the checkout back to {to[:7]} did not work: {text} New jobs are not started until the code on disk "
                       "loads: fix the checkout (or wait for a fixed commit on origin), then press the button again.")
        self._record(install(), **{"from": to, "to": new}, result="rollback_failed", reset=reset,
                     words=f"{self.paused}\n{detail}")
        return self._fail(f"{self.paused}\n{detail}")

    def _update(self, auto: bool = False, by: dict | None = None, checkout_lock=None):
        inst = install()
        old = self._old = inst["head"]
        self._phase("checking", f"Asking origin about {inst['branch']}.")
        with self.checking:
            res = self.result = check(inst)
            self._save()
        need_restart = bool(self.running["commit"] and old != self.running["commit"])
        if res["state"] == "behind":
            no = refusals(inst, res)
            if no:
                return self._fail(" ".join(no))
            self._phase("pulling", f"git pull --ff-only origin {inst['branch']}")
            ok, text = pull(inst)
            if text:
                self._phase("pulling", text)
            if not ok:
                return self._fail(text or "git pull failed")
        elif not need_restart:
            if self.paused:                 # (paused by an earlier failure, nothing to pull: the code on disk as it is now decides)
                self._phase("verifying", f"Loading the code on disk ({old[:7]}) in a separate process.")
                ok, text = verify_code()
                if not ok:
                    return self._fail(f"{self.paused}\nIt still does not load:\n{text[-3000:]}")
                self.paused = ""
                if inst["kind"] == "checkout" and inst["owner_ok"] and inst["writable"]:
                    try:                    # (a "rollback_failed" to this commit: it loads after all)
                        _rescue.settle_rollback(inst["root"], old, "checked")
                    except Exception:       # noqa: BLE001 - a note only
                        pass
                with self.lock:
                    self.progress.update(phase="resumed", error="")
                return self._phase("resumed", f"The code on disk ({old[:7]}) loads: new jobs start again.")
            no = refusals(inst, res)
            words = {"up_to_date": "Already up to date.", "offline": f"Cannot reach origin: {res['error']}",
                     "no_access": f"origin needs credentials this account does not have: {res['error']}",
                     "differs": f"origin has another commit, but it could not be looked at: {res['error']}"}
            return self._fail(" ".join(no) or words.get(res["state"], f"Nothing to update ({res['state']})."))
        return self._restart_onto(old, auto=auto, by=by, checkout_lock=checkout_lock)

    def _restart_onto(self, old: str, auto: bool = False, back: bool = True, requested: dict | None = None,
                      by: dict | None = None, checkout_lock=None):
        """From the pull (or none) to the exec: pip when pyproject's needs changed against the commit this process runs, verify_code,
        drain, the guard, restart. back: a failure takes the checkout back to `old` (_back: the update's own pull; a commit pulled
        by hand is left - `old` is it - and new jobs stay paused until the code on disk loads); False (the Restart of the code on
        disk as it is, no commit moved): a failure says so and changes nothing. requested: a restart asked for (begin_restart):
        {by: audit.requester()}, kept in the restart state (kind "restart"). by: an update asked for (begin(by=)): requested_by
        of the restart state, with no kind (an update)."""
        inst = install()
        new = inst["head"]
        here = f"the code on disk ({new[:7]})" if new else "the code on disk"

        pip_back = None

        def failed(what: str, detail: str):
            if back:
                return self._back(new, what, detail, pip_back=pip_back)
            return self._fail(f"{what}\n{detail}".strip())
        try:
            changed = needs_changed(inst, self.running["commit"] or old, new) if new else None
            if changed and not siteconfig.may_apply_updates():
                return failed(f"The dependencies changed and packages are not installed here: {siteconfig.update_policy()['text']}", "")
            if changed:
                cmd = reinstall_command(inst, changed)
                if cmd and (exe := _blocking_launcher(inst)):
                    return failed(launcher_refusal(exe), "")
                if cmd:
                    restore = restore_command(inst, self.running["commit"] or old)
                    self._phase("installing", " ".join(cmd))
                    pip_back = restore
                    code, out, err = _run(cmd, cwd=inst["root"], timeout=T_PIP, env={k: v for k, v in os.environ.items() if k not in _HOLD_ENV})
                    text = (out + err).strip()
                    if text:
                        self._phase("installing", text[-3000:])
                    if code:
                        return failed(f"The code was pulled to {new[:7]} but pip failed (fix what it says, then press the button again)."
                                      + python_hint(), text[-3000:])
            self._phase("verifying", f"Loading the new code ({new[:7]}) in a separate process." if back else
                                     f"Loading {here} in a separate process.")
            ok, text = verify_code()
        except Exception as e:              # noqa: BLE001 - whatever stopped it, the pulled code is not left to the queue
            return failed(f"The {'update' if requested is None else 'restart'} stopped before the restart ({type(e).__name__}: {e}).", "")
        if not ok:
            if back:
                return failed(f"The code pulled to {new[:7]} does not load in a new process, so this dashboard was not restarted "
                              f"(it runs {self.running['short'] or self.running['label']}).", text[-3000:])
            return failed(f"{here[0].upper()}{here[1:]} does not load in a new process, so this dashboard was not restarted (it runs "
                          f"{self.running['label']}). Jobs started now load that code too: fix it, then restart.", text[-3000:])
        if text:                            # (a note: a first check that failed, say)
            self._phase("verifying", text[-3000:])
        if self.paused:                     # (paused by an earlier failure: the code on disk loads now, so new jobs may start
            self.paused = ""                # again whatever happens next - _work then lets the queue go if this does not restart)
            self._phase("verifying", f"{here[0].upper()}{here[1:]} loads: new jobs start again.")
        self._phase("restarting", "Restarting the dashboard.")
        undrain = self.hooks.get("undrain") or (lambda: None)
        if "drain" in self.hooks and self.hooks["drain"]() is False:
            return self._fail(f"{'The code is at ' + new[:7] + ', but the' if new else 'The'} dashboard was not restarted: a request that changes "
                              "something was still running after a minute. Press the button again when it has finished.")
        state = {}
        try:                                # anything that fails from here to the exec lets the requests through again:
            # an error other than the exec's own OSError (the guard's folder not writable, the state hook, the
            # state not serialisable) left the dashboard draining - 503 to every change, the Restart button too
            ctx = self.hooks["context"]() if "context" in self.hooks else dict(blocks=[])
            if ctx["blocks"]:                   # (started while this ran)
                undrain()
                return self._fail(f"{'The code is at ' + new[:7] + ', but the' if new else 'The'} dashboard was not restarted: " + " ".join(ctx["blocks"]))
            no = self.restart_policy_refused(install(), fresh=True)    # (the administrator's policy as it is now, on the
            if no:                                                       # files as they are now: it may have changed meanwhile)
                undrain()
                return failed(f"The dashboard was not restarted: {no}", "")
            time.sleep(0.8)                     # (the page sees this phase)
            keep = dict(self.hooks["state"]() if "state" in self.hooks else {})
            back_to = self.running["commit"] or old
            what = {} if requested is None else dict(what="restart")
            if by is not None:
                what["asked_by"] = requester_text(by)
            eid = self._record(inst, **{"from": back_to, "to": new}, result="restarting", argv=restart_argv(), cwd=os.getcwd(), port=self.port,
                               auto=auto, **what) if new else ""
            state = dict(keep, from_commit=self.running["commit"], to_commit=new, at=time.time(), auto=auto, entry=eid)
            if requested is not None:
                code = self.watch.changes(0.0)
                state.update(kind="restart", requested_by=requested.get("by") or {}, files_changed=code["n"])
            elif by is not None:
                state["requested_by"] = dict(by)
            if uses_exec() and self.port and eid:           # (the guard: _rescue.guard; without exec or a port, none - as before)
                ok, marker = start_guard(inst, back_to, new, self.port, self.host, pip_back, eid, keep, checkout_lock)
                if not ok:
                    _rescue.amend(inst["root"], eid, result="not_restarted", words=f"The guard of the restart did not start: {marker}")
                    undrain()
                    return failed(f"The guard that puts the checkout back if the restarted dashboard does not start could not be "
                                  f"started ({marker}), so this dashboard was not restarted.", "")
                state["guard_marker"] = marker
                state["guard_until"] = time.time() + guard_timeout() + GUARD_GONE_S    # (the guard's own timeout, as it got it)
                self._phase("restarting", f"A guard watches the restart: if the dashboard does not answer within {guard_timeout():.0f} s, it "
                                          + (f"puts the checkout back to {back_to[:7]} and " if back_to != new else "")
                                          + "starts the dashboard again.")
            if auto:
                self._log(f"updated automatically from {self.running['short']} to {new[:7]}: restarting")
            elif requested is not None:
                who = (requested.get("by") or {}).get("name") or ""
                self._log(f"restart asked for{' by ' + who if who else ''}: restarting on {here}")
            elif by is not None:
                self._log(f"update to {new[:7]} asked for by {requester_text(by)}: restarting")
            if "release" in self.hooks:         # (what the next process does not carry: given back just before it starts)
                try:
                    self.hooks["release"](keep)
                except Exception as e:          # noqa: BLE001 - the restart goes on
                    self._log(f"release before the restart: {type(e).__name__}: {e}")
            try:
                restart(state)
            except OSError as e:
                os.environ.pop(RESTART_ENV, None)
                if state.get("guard_marker"):   # (this process goes on: the guard must not take it for a hung restart)
                    try:
                        with open(state["guard_marker"] + ".cancel", "w", encoding="utf-8"):
                            pass
                    except OSError:
                        pass
                if eid:
                    _rescue.amend(inst["root"], eid, result="not_restarted", words=f"The restart failed: {e}")
                undrain()
                self._fail(f"The restart failed: {e}. " + (f"The code is at {new[:7]}; this" if new else "This") + f" dashboard runs {self.running['label']}.")
        except Exception:
            os.environ.pop(RESTART_ENV, None)
            if state.get("guard_marker"):   # (this process goes on: the guard must not take it for a hung restart)
                try:
                    with open(state["guard_marker"] + ".cancel", "w", encoding="utf-8"):
                        pass
                except OSError:
                    pass
            undrain()
            raise

    # ---- a restart asked for (Restart dashboard, celeris web restart): always there, whatever changed
    def restart_refused(self, inst: dict | None = None) -> str:
        """Why this dashboard cannot restart itself from a request ("": it can). Not a matter of git: a wheel, a copy or another
        account's checkout restart as well (without the guard, which needs this account's own checkout)."""
        if self.network_open():
            return "This dashboard listens on the network without a password: restarting it from the page is off."
        if not self.served:
            return "This dashboard was not started by celeris-web, so it cannot restart itself."
        return self.restart_policy_refused(inst or install())

    def restart_policy_refused(self, inst: dict, fresh: bool = False) -> str:
        """Under the administrator's policy (updates off or notify) a restart onto new code - the checkout's commit moved
        or the package's files changed since this process started - is refused: it would apply an update. A restart on
        the code it runs stays allowed. "" : not refused."""
        pol = siteconfig.update_policy()
        if pol["level"] == "allowed":
            return ""
        c = self.code_state(inst, 0.0 if fresh else None)
        if c["commit_moved"] or c["n_files"]:
            return (pol["text"] + " The code on disk differs from the code this dashboard runs: restarting onto it is the "
                    "administrator's step (restart the dashboard by hand once the update is approved).")
        return ""

    def begin_restart(self, by: dict | None = None) -> tuple[bool, str]:
        """Restart on the code on disk on a thread, by the update's own path without the pull: the queue held, the code on disk
        loaded in a new process (verify_code), requests that change something drained, the guard (this account's checkout),
        exec - even when nothing changed. A commit pulled by hand is taken as the update's restart was (pip when pyproject's
        needs changed; a failure leaves new jobs paused until the code on disk loads). (False, why) when refused now."""
        inst = install()
        no = self.restart_refused(inst)
        if no:
            return False, no
        ctx = self.hooks["context"]() if "context" in self.hooks else dict(blocks=[])
        if ctx["blocks"]:
            return False, " ".join(ctx["blocks"])
        return self._begin_work(inst, requested=dict(by=by or {}))

    def _restart_now(self, requested: dict, checkout_lock=None):
        inst = install()
        old = self._old = inst["head"]
        moved = bool(inst["kind"] == "checkout" and old and self.running["commit"] and old != self.running["commit"])
        return self._restart_onto(old, back=moved, requested=requested, checkout_lock=checkout_lock)


def requester_text(by: dict | None) -> str:
    """Who asked for an update or a restart, in words: "alice (agent Claude Code, model ...): agent: nightly update"."""
    by = by or {}
    who = by.get("name") or by.get("os_user") or "someone"
    ag = by.get("agent") or {}
    if ag:
        bits = [ag.get("name") or "an agent"] + [f"{k} {ag[k]}" for k in ("model", "session") if ag.get(k)]
        who += f" ({'agent ' if ag.get('name') else ''}{', '.join(bits)})"
    return who + (f": {by['reason']}" if by.get("reason") else "")


# --------------------------------------------------------------------------------------------- celeris update
LOCK_WAIT_S = 5.0          # the last update's restart guard holds the lock until its check of the new dashboard (a poll
                           # of 0.5 s after the dashboard answers): an update asked for right then waits for it


def _try_checkout_update_lock(inst: dict, wait_s: float = LOCK_WAIT_S):
    """Keep the checkout and its environment under one lock through verification and any rollback."""
    from . import flocks

    fh = None
    t0 = time.monotonic()
    try:
        fh = open(os.path.join(inst["gitdir"], _rescue.UPDATE_LOCK), "a+b")
        while True:
            try:
                if flocks.flock(fh, flocks.LOCK_EX | flocks.LOCK_NB):
                    return fh, ""
                break
            except BlockingIOError:
                if time.monotonic() - t0 >= wait_s:
                    raise
                time.sleep(0.25)
        no = "This filesystem cannot lock the checkout. Update from a checkout on a filesystem that supports locks."
    except BlockingIOError:
        no = "Another update of this checkout is running. Try again when it finishes."
    except OSError as e:
        no = f"Could not lock the checkout for an update: {e}"
    if fh is not None:
        fh.close()
    return None, no


def _machine_jobs() -> list[str]:
    """Jobs holding GPUs on this machine (the ledger), for the warning; [] when it is off."""
    try:
        from . import gpulock
        led = gpulock.ledger()
        if led is None:
            return []
        out = []
        for g in led.snapshot()["gpus"]:
            out += [f"{h.get('project', '?')} {h.get('job', '?')}" for h in g.get("holders", [])]
        return sorted(set(out))
    except Exception:                       # noqa: BLE001 - a warning only
        return []


def _cli_back(old: str, new: str = "", why: str = "", pip_back: list | None = None) -> int:
    """celeris update after a failed pip install or verification: the checkout back to the commit before the pull (rollback), its
    install put back when pip ran for the update (pip_back: restore_command made before pip ran), and that commit checked; 1.
    "rollback_failed" when the reset was refused (reset: False) or the commit put back fails its check (reset: True) and no
    dashboard served on it since the reset; a dashboard serving on it later settles the entry (_rescue.settle_rollback)."""
    inst = install()
    t_reset = time.time()
    reset, text = rollback(inst, old, expect=new)
    words, ok = [why, text], False
    if reset and pip_back:
        cmd, env, offline = _rescue.offline_pip(pip_back, dict(os.environ))   # (the administrator's policy: no network)
        print(scrub(" ".join(cmd)))
        code, out, err = _run(cmd, cwd=inst["root"], timeout=T_PIP, env=env)
        print(scrub((out + err).strip())[-3000:])
        if code:
            print(_rescue.OFFLINE_PIP_FAILED if offline else f"pip could not put back the install of {old[:7]}.{python_hint()}")
            words.append((_rescue.OFFLINE_PIP_FAILED + " " if offline else "") +
                         f"pip could not put back the install of {old[:7]} (exit code {code}): {(out + err).strip()[-800:]}")
    if reset:
        ok, vtext = verify_code()
        words.append(vtext)
        if not ok and _rescue.served_since(inst["root"], old, t_reset):
            ok = True
            words.append(f"A dashboard served on {old[:7]} since the rollback: it loads.")
        print(f"The checkout was put back to {old[:7]}, the commit before the update" + (", and that loads." if ok else
              f", but checking it failed too:\n{vtext[-3000:]}\n{old[:7]} is the code that ran before the update: if the dashboard "
              f"starts on it, the update history notes that it loads. If it does not start, python "
              f"{os.path.join(inst['root'], 'celeris', '_rescue.py')} shows what to do."))
        if ok and vtext:
            print(vtext[-3000:])
    else:
        print(f"The checkout could not be put back to {old[:7]}: {text}\nNew jobs started from this folder use what is on disk now: fix it by hand "
              f"(python {os.path.join(inst['root'], 'celeris', '_rescue.py')} shows how).")
    try:
        _rescue.record(inst["root"], by="cli", **{"from": old, "to": new}, result="rolled_back" if ok else "rollback_failed",
                       reset=reset, words="\n".join(w for w in words if w))
    except Exception:                       # noqa: BLE001 - a note only
        pass
    return 1


def _cli_by_hand(inst: dict, check_only: bool) -> int:
    """celeris update for an install without git (a release install, a wheel, the container image): the newest release
    on GitHub, and how to install it by hand. 0: up to date, or (--check) a newer release named; 1: a newer release
    (installed by hand) or nothing to ask; 2: GitHub could not be asked."""
    res = check(inst)
    st = res["state"]
    if st == "release_available":
        print(f"Celeris {res['version']} is available ({res.get('link') or RELEASES}); this install has "
              f"{inst.get('release_version') or inst.get('version') or 'an older version'}.")
        print(by_hand(inst, res))
        return 0 if check_only else 1
    if st == "up_to_date":
        print("Up to date: no newer release on GitHub.")
        return 0
    if st in ("offline", "no_access"):
        print(f"Cannot ask GitHub for the newest release ({res.get('error') or st}). Releases: {RELEASES}")
        print(by_hand(inst))
        return 2
    if st == "policy":
        print(res.get("error") or siteconfig.update_policy()["text"])
        return 1
    print(by_hand(inst))
    return 1


def cli(argv=None) -> int:
    """celeris update [--check] [--yes]: the dashboard's checks and steps. Exit codes (the same for every kind of install,
    docs/guide-shared.md "Updating Celeris"): 0 = up to date, updated, or (--check) what is new was printed; 1 = refused,
    failed, or a newer release installed by hand (without --check); 2 = origin / GitHub could not be asked. A running
    dashboard keeps its code until restarted: its header then offers that."""
    ap = argparse.ArgumentParser(prog="celeris update", description=("Update this Celeris installation: a Git checkout fast-forwards from its "
                                 "origin; a release install (wheel, installer, container) is told how to update"))
    ap.add_argument("--check", action="store_true", help="only say what is new")
    ap.add_argument("--yes", "-y", action="store_true", help="do not ask before updating")
    a = ap.parse_args(argv)
    inst = install()
    print(f"Celeris {describe_version(inst)['label']}: {inst['kind']}" + (f" ({inst['how']}, branch {inst['branch']})" if inst["kind"] == "checkout" else "") + f" in {inst['root']}")
    pol = siteconfig.update_policy()
    if pol["level"] == "off" or (pol["level"] == "notify" and not a.check):
        print(pol["text"] + ("" if pol["level"] == "off" else " (celeris update --check only says what is new.)"))
        return 1
    if inst["kind"] != "checkout":
        return _cli_by_hand(inst, a.check)
    if a.check or not (inst["owner_ok"] and inst["writable"]):
        return _cli_checkout(a, inst, pol)
    checkout_lock, no = _try_checkout_update_lock(inst)
    if no:
        print(no)
        return 1
    with checkout_lock:
        return _cli_checkout(a, install(), pol)


def _cli_checkout(a, inst: dict, pol: dict) -> int:
    res = check(inst)
    st = res["state"]
    if st in ("offline", "no_access"):
        print(("origin needs credentials this account does not have: " if st == "no_access" else "Cannot reach origin: ") + res["error"])
        return 2
    print({"up_to_date": "Up to date.", "behind": f"{res['behind']} new commit{'s' * (res['behind'] != 1)} on origin/{inst['branch']}.",
           "ahead": f"{res['ahead']} local commit{'s' * (res['ahead'] != 1)} not on origin; nothing new.",
           "diverged": f"Diverged: {res['ahead']} local, {res['behind']} on origin.", "differs": "origin has another commit; this account cannot look closer.",
           "no_branch": f"origin has no branch {inst['branch']}.", "no_origin": "This checkout has no remote called origin.",
           "detached": "The checkout is not on a branch."}.get(st, st))
    for c in res["commits"][:15]:
        print(f"  {c['commit'][:7]} {c['date'][:10]} {c['subject']}")
    if res.get("link"):
        print(f"  all of it: {res['link']}")
    if res.get("torch_note"):
        print(f"  {res['torch_note']}")
    no = refusals(inst, res, launcher=not a.check) if st != "up_to_date" else []
    if no:
        print("\nNot updating:")
        for x in no:
            print(f"  {x}")
    if st == "up_to_date":
        return 0
    if st != "behind" or no:
        return 1 if st != "behind" or no else 0
    if a.check or not siteconfig.may_apply_updates():
        if not siteconfig.may_apply_updates():
            print(pol["text"])
        return 0 if a.check else 1
    jobs = _machine_jobs()
    if jobs:
        print(f"\nRunning on this machine: {', '.join(jobs)}. They go on with what they have loaded; a part of the program first loaded later comes from the new version.")
    print(f"\nThis runs code from {clean_url(inst['origin'])}.")
    if not a.yes:
        if not sys.stdin.isatty():
            print("Not asking without a terminal: use --yes.")
            return 1
        try:
            said = input("Update now? [y/N] ")
        except EOFError:                                 # (Windows: the empty device NUL calls itself a terminal)
            print("Not asking without a terminal: use --yes.")
            return 1
        if said.strip().lower() not in ("y", "yes"):
            return 1
    old = inst["head"]
    ok, text = pull(inst)
    print(text)
    if not ok:
        print("The pull failed; nothing changed.")
        return 1
    inst = install()
    if inst["head"] != old and not siteconfig.may_apply_updates():   # (the policy changed during the pull: taken back)
        print(siteconfig.update_policy()["text"])
        return _cli_back(old, inst["head"], "the administrator's policy changed during the update")
    changed = needs_changed(inst, old, inst["head"])
    pip_back = None
    if changed and (cmd := reinstall_command(inst, changed)):
        pip_back = restore_command(inst, old)              # (before pip: it may leave the install described otherwise)
        if not siteconfig.may_apply_updates():             # (again just before pip: the policy changed meanwhile)
            print(siteconfig.update_policy()["text"])
            return _cli_back(old, inst["head"], "the administrator's policy changed during the update")
        if exe := _blocking_launcher(inst):
            why = launcher_refusal(exe)
            print(why)
            return _cli_back(old, inst["head"], why)
        print(scrub(" ".join(cmd)))
        code, out, err = _run(cmd, cwd=inst["root"], timeout=T_PIP, env=dict(os.environ))
        print(scrub((out + err).strip())[-3000:])
        if code:
            print(f"pip failed for {inst['head'][:7]}: its dependencies are not installed.{python_hint()}")
            return _cli_back(old, inst["head"], "pip failed", pip_back=pip_back)
    ok, text = verify_code()
    if not ok:
        print(f"The new code does not load:\n{text[-3000:]}")
        return _cli_back(old, inst["head"], f"The new code does not load:\n{text[-1500:]}", pip_back=pip_back)
    if not siteconfig.may_apply_updates():                 # (the policy changed while the new code was checked: as the
        print(siteconfig.update_policy()["text"])          # dashboard does before its restart, the update is taken back)
        return _cli_back(old, inst["head"], "the administrator's policy changed while the new code was checked",
                         pip_back=pip_back)
    if text:
        print(text[-3000:])
    try:
        _rescue.record(inst["root"], by="cli", **{"from": old, "to": inst["head"]}, result="updated", words="")
    except Exception:                       # noqa: BLE001 - a note only
        pass
    print(f"Updated to {describe_version(inst)['label']}. A running dashboard keeps its code until restarted: its header offers that "
          "(or: celeris web restart).")
    return 0


# --------------------------------------------------------------------------------------------- celeris web restart
def _dashboard_call(base: str, path: str, headers: dict, body: dict | None = None, timeout: float = 20.0) -> tuple[int, dict]:
    """(HTTP status, JSON) of one call to this account's own dashboard at base (never through a proxy; a self-signed
    certificate answers too, as dashboards.ping); (0, {"detail": why}) when it does not answer."""
    import ssl
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                                         urllib.request.HTTPSHandler(context=ssl._create_unverified_context()))
    h = {"Accept": "application/json", **headers}
    data = None
    if body is not None:
        data = json.dumps(body).encode()
        h.update({"Content-Type": "application/json", "X-Celeris-Update": "1"})
    rq = urllib.request.Request(base.rstrip("/") + path, data=data, method="POST" if body is not None else "GET", headers=h)
    try:
        with opener.open(rq, timeout=timeout) as r:
            return r.status, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        try:
            d = json.loads(e.read() or b"{}")
        except ValueError:
            d = {}
        return e.code, d if isinstance(d, dict) else {}
    except (urllib.error.URLError, OSError, ValueError) as e:
        return 0, dict(detail=str(getattr(e, "reason", e)))


def _dashboard_for(port, password_file: str, user: str, what: str = "restart"):
    """This account's running dashboard on this machine, as cli_restart and request_update find it: (base, pid, headers, boot)
    of the one proven this account's (dashboards.verify) and answering; else (exit code, status, why): 1 no_dashboard / unreachable
    (it does not answer) / refused (its password, HTTP), 2 unclear (several: --port). password_file is used for this lookup only:
    the caller's environment is as before afterwards (cel.update_dashboard runs in a long-lived process)."""
    key = "CELERIS_WEB_PASSWORD_FILE"
    had = os.environ.get(key)
    if password_file:
        os.environ[key] = password_file
    try:
        return _find_dashboard(port, user, what)
    finally:
        if password_file:
            if had is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = had


def _find_dashboard(port, user: str, what: str):
    from . import dashboards, webauth
    proven = []
    for r in dashboards.running():
        if port is not None and int(r.get("port") or 0) != int(port):
            continue
        how = dashboards.verify(r)
        if how:
            proven.append((r, how))
    if not proven:
        return 1, "no_dashboard", "No dashboard of yours runs on this machine" + (f" on port {port}" if port is not None else "") + "."
    if len(proven) > 1:
        return 2, "unclear", "\n".join(["Several dashboards of yours run here; say which with --port:"] + [
            f"  {r.get('base')}  (process {r.get('pid')}" + (f", project {r['project']}" if r.get("project") else "") + ")"
            for r, _ in proven])
    rec, how = proven[0]
    base, pid = rec.get("base") or "", rec.get("pid")
    if how != "answers":
        command = dashboards.end_command(int(pid or 0))
        advice = (f"Start it again with --replace (that ends it and starts a new one), or end it by hand ({command})."
                  if dashboards.supports_replace() else f"End it by hand ({command}), then start it again.")
        return 1, "unreachable", (f"The dashboard at {base} (process {pid}) does not answer, so it cannot {what} itself. "
                                  f"{advice}")
    try:
        headers = webauth.client_headers()
    except OSError as e:
        return 1, "refused", f"The password could not be read: {e}"
    if user:
        headers["X-Celeris-User"] = user
    code, before = _dashboard_call(base, "/api/project/update/boot", headers)
    if code != 200:
        return 1, ("refused" if code else "unreachable"), (
            f"The dashboard at {base} refused (HTTP {code}): {before.get('detail') or 'is this its password? (--password-file)'}"
            if code else f"The dashboard at {base} does not answer: {before.get('detail')}")
    return base, pid, headers, before


def _wait_args(ap, what: str, timeout: float):
    ap.add_argument("--port", type=int, default=None, help="the dashboard's port (needed when several run)")
    ap.add_argument("--password-file", default="", help="the dashboard's password file, when it was started with one "
                    "(default: CELERIS_WEB_PASSWORD, else this account's generated password)")
    ap.add_argument("--user", default="", help="a user of the dashboard's project, when the project has users (their "
                    "password: --password-file or CELERIS_WEB_PASSWORD)")
    ap.add_argument("--no-wait", action="store_true", help=f"ask for the {what} and return")
    ap.add_argument("--timeout", type=float, default=timeout, help=f"seconds to wait for the restarted dashboard (default {timeout:.0f})")


def cli_restart(argv=None, out=None) -> int:
    """celeris web restart [--port N] [--password-file F] [--user LOGIN] [--no-wait]: restart this account's running dashboard on
    this machine by its own safe path (POST /api/project/update/restart: the queue held, the code on disk loaded in a new
    process, requests drained, the guard, exec - same pid, port, command line), then wait for the new process (its boot) and
    say what it runs. Only a dashboard proven this account's (dashboards.verify). 0 = restarted (or asked, --no-wait), 1 = refused
    or failed, 2 = which dashboard is not clear."""
    out = out or sys.stdout

    def say(s):
        print(s, file=out, flush=True)
    ap = argparse.ArgumentParser(prog="celeris web restart", description="Restart a running Celeris dashboard of this account "
                                 "on this machine (its jobs go on): the same command, port and project, on the code on disk")
    _wait_args(ap, "restart", 300.0)
    a = ap.parse_args(argv)
    found = _dashboard_for(a.port, a.password_file, a.user)
    if len(found) == 3:
        say(found[2])
        return found[0]
    base, pid, headers, before = found
    code, d = _dashboard_call(base, "/api/project/update/restart", headers, dict(confirm=True), timeout=60.0)
    if code != 200:
        say(f"Not restarted (HTTP {code}): {d.get('detail') or d}" if code else f"Not restarted: {d.get('detail')}")
        return 1
    say(f"Restarting the dashboard at {base} (process {pid}, running {before.get('label')}): its jobs go on.")
    if a.no_wait:
        return 0
    t0, last = time.monotonic(), ""
    while time.monotonic() - t0 < a.timeout:
        time.sleep(0.5)
        code, b = _dashboard_call(base, "/api/project/update/boot", headers, timeout=10.0)
        if code == 200 and b.get("boot") != before.get("boot"):
            say(f"Restarted at {time.strftime('%H:%M:%S', time.localtime(float(b['boot'])))}: process {b.get('pid')}, running "
                f"{b.get('label')}.")
            return 0
        if code == 200:
            code, u = _dashboard_call(base, "/api/project/update", headers, timeout=10.0)
            p = (u.get("progress") or {}) if code == 200 else {}
            if p.get("phase") == "failed":
                say(f"Not restarted: {p.get('error')}")
                return 1
            line = (p.get("log") or [""])[-1]
            if line and line != last:
                say(f"  {line}")
                last = line
    say(f"The dashboard did not come back within {a.timeout:.0f} s: look at the terminal or log it was started from "
        f"(python {os.path.join(package_dir(), '_rescue.py')} status shows what the guard did).")
    return 1


# --------------------------------------------------------------------------------------------- celeris web update
_STATE_WORDS = {"up_to_date": "origin has nothing newer", "ahead": "this checkout has local commits not on origin",
                "diverged": "this checkout and origin have diverged", "differs": "origin has another commit this account cannot look at",
                "no_branch": "origin has no such branch", "no_origin": "this checkout has no remote called origin",
                "detached": "the checkout is not on a branch", "unrelated": "origin's history was replaced (a force-pushed release)",
                "offline": "origin cannot be reached", "no_access": "origin needs credentials this account does not have",
                "no_git": "this install has no git origin to update from (a pip package or a copy): update it by hand",
                "release_available": "a newer release is out; a release install is updated by hand (download and install)"}
EXIT_UPDATED, EXIT_REFUSED, EXIT_UNCLEAR, EXIT_UNVERIFIED = 0, 1, 2, 3
_GUARD_FAILED = ("put_back", "did_not_start", "not_restarted", "rolled_back", "rollback_failed")
_GOING_ON = "An update is already going on."
STOPPED_S = 10.0                    # celeris web update: /boot unanswered this long (or a third of --timeout) = stopped answering
_PULLED = re.compile(r"Updating ([0-9a-f]{7,40})\.\.([0-9a-f]{7,40})")      # git pull's fast-forward line


def _new_lines(log: list, last: str) -> list:
    """The progress lines after the last one printed (the server keeps only the last 200: an index would stop moving)."""
    if not log:
        return []
    if last and last in log:
        k = len(log) - 1 - log[::-1].index(last)
        return log[k + 1:]
    return log[-1:] if last else log


def request_update(port: int | None = None, wait: bool = True, reason: str = "", check_only: bool = False, timeout: float = 600.0,
                   user: str = "", password_file: str = "", say=None, _attempt: int = 1) -> dict:
    """Update this account's running dashboard on this machine to its origin's newest commit, as its Update button does, for scripts
    and agents (`celeris web update`, cel.update_dashboard). POST /api/project/update/check (origin asked now; within
    MIN_CHECK_S of the last check that check's answer, said as such), then POST /update/run {confirm, by: "cli", reason, agent}
    - refused unless the owner's update_requests switch is on (requests_setting) - and the update's own path (Updates.begin:
    quiet, refusals, pull --ff-only, pip rule, verify_code, drain, guard, rollback). An update already going on (the page's, an
    automatic one) is followed instead; a Restart going on (progress restart) is waited for, then the request is made again
    once (also when a followed update fails or goes back to waiting, or lands on an older commit). It waits for the guard's
    verdict, not the first answer of the new process: the restart's history entry (payload restart_entry) must reach "started"
    (written by the guard when one watches); a put-back (put_back / did_not_start, or the old commit answering again) is a
    failure; "updated" only on origin's newest commit (the check's remote_commit, or a fresh check up_to_date there, or - origin
    not reached by that check - the commit the update's own pull fast-forwarded to, git's "Updating <before>..<new>").
    say(line): one line per stage.
    Returns {status, code, before, after, message, base}. status: updated / current / asked (wait False) / checked (check_only,
    it would update) / timeout (still going on) / busy (something else went on twice) / refused / failed / put_back / offline / not_asked / unclear / no_dashboard /
    unreachable. code (the CLI's exit code): 0 the dashboard runs origin's newest commit (updated, or already current); 1 refused,
    failed or put back; 2 which dashboard is not clear, or origin was not asked; 3 nothing verified (asked with wait False,
    check_only that would update, or a timeout while the update goes on)."""
    say = say or (lambda s: None)
    res = dict(status="", code=EXIT_REFUSED, before="", after="", message="", base="")

    def end(status, code, message, **kw):
        res.update(status=status, code=code, message=message, **kw)
        if message:
            say(message)
        return res
    pol = siteconfig.update_policy()                  # (this machine's administrator: refused before any dashboard is asked)
    if pol["level"] == "off" or (pol["level"] == "notify" and not check_only):
        return end("refused", EXIT_REFUSED, f"Not updated: {pol['text']}")
    found = _dashboard_for(port, password_file, user, what="update")
    if len(found) == 3:
        return end(found[1], found[0], found[2])
    base, pid, headers, boot0 = found
    res.update(base=base, before=boot0.get("commit") or "")
    say(f"Dashboard at {base} (process {pid}) runs {boot0.get('label')}.")
    t_ask = time.time()
    code, d = _dashboard_call(base, "/api/project/update/check", headers, {}, timeout=120.0)
    if code != 200:
        return end("not_asked", EXIT_UNCLEAR, f"Origin was not asked (HTTP {code}): {d.get('detail') or d}" if code
                   else f"Origin was not asked: {d.get('detail')}")
    r, running, head = d.get("result") or {}, (d.get("version") or {}).get("commit") or "", d.get("head") or ""
    res["before"] = running or res["before"]
    st = r.get("state") or "unknown"
    asked = float(r.get("checked_at") or 0)
    when = (f"the answer of the check {max(0.0, t_ask - asked):.0f} s ago (asked again within {MIN_CHECK_S:.0f} s of a check)"
            if d.get("check_cached") or (asked and asked < t_ask - 1.0) else "asked now")
    if st == "behind":
        say(f"Origin ({r.get('branch') or (d.get('install') or {}).get('branch') or 'its branch'}): {r.get('behind')} new "
            f"commit{'s' * (r.get('behind') != 1)}, newest {str(r.get('remote_commit') or '')[:7]} ({when}).")
    else:
        say(f"Origin: {_STATE_WORDS.get(st, st)} ({when}).")
    if st in ("offline", "no_access"):
        return end("offline", EXIT_UNCLEAR, f"Not updated: {_STATE_WORDS[st]}: {r.get('error') or ''}".rstrip(": "))
    moved = bool(head and running and head != running)
    if st != "behind":
        if st != "up_to_date":                  # (a local, diverged or detached HEAD is not origin's commit: never "updated")
            return end("refused", EXIT_REFUSED, f"Not updated: {_STATE_WORDS.get(st, st)}." + (f" {r.get('error')}" if r.get("error") else "")
                       + (f" The checkout's HEAD ({head[:7]}) is not what the dashboard runs ({running[:7]}): celeris web restart "
                          "restarts it onto the code on disk." if moved else ""))
        if not moved:
            return end("current", EXIT_UPDATED, f"Already at {running[:7] or boot0.get('label')}: nothing to update.", after=running)
        say(f"The checkout is at origin's commit {head[:7]}, the dashboard still runs {running[:7]}: restarting onto it.")
    if check_only:
        code, dd = _dashboard_call(base, "/api/project/update?detail=1", headers, timeout=60.0)
        dd = dd if code == 200 else d
        no = [x for x in [dd.get("no_button") or ""] + list(dd.get("refusals") or []) + list(dd.get("blocks") or []) if x]
        if not (dd.get("requests") or {}).get("on"):
            no.insert(0, REQUESTS_OFF)
        if no:
            return end("refused", EXIT_REFUSED, "celeris web update would be refused: " + " ".join(no))
        return end("checked", EXIT_UNVERIFIED, "celeris web update would update it (nothing refuses it now; nothing was changed).")
    target = (r.get("remote_commit") or "") if st == "behind" else head        # (origin's newest commit, as this check saw it)
    again_kw = dict(port=port, wait=wait, reason=reason, timeout=timeout, user=user, password_file=password_file, say=say)
    t_start = time.monotonic()

    def again(why: str):
        """Something else was going on (a Restart, an automatic update that went back to waiting, an update to an older commit):
        once, the whole request again on what runs now; a second time, nothing verified (exit 3)."""
        if _attempt > 1:
            return end("busy", EXIT_UNVERIFIED, f"{why} Run celeris web update again to update it.")
        say(f"{why} Asking again.")
        r2 = request_update(**dict(again_kw, timeout=max(1.0, timeout - (time.monotonic() - t_start))), _attempt=_attempt + 1)
        res.update(r2)
        return res
    from . import audit
    body = dict(confirm=True, by="cli", reason=str(reason or "")[:300], agent=audit.agent_from_env())
    code, d = _dashboard_call(base, "/api/project/update/run", headers, body, timeout=60.0)
    following = ""                                    # "": ours; "update": the page's / an automatic one; "restart": a Restart
    if code == 409 and _GOING_ON in str(d.get("detail") or ""):
        code, d = _dashboard_call(base, "/api/project/update", headers, timeout=20.0)
        if code != 200:
            return end("refused", EXIT_REFUSED, f"Not updated: {_GOING_ON} (and its progress could not be read: HTTP {code})")
        following = "restart" if (d.get("progress") or {}).get("restart") else "update"
        say("A restart of the dashboard is going on (Restart dashboard, celeris web restart): waiting for it." if following == "restart"
            else f"{_GOING_ON} (the page's or an automatic one): following it.")
    elif code != 200:
        return end("refused", EXIT_REFUSED, f"Not updated (HTTP {code}): {d.get('detail') or d}" if code else f"Not updated: {d.get('detail')}")
    else:
        say("Update started: the queue finishes its pass, then pull, check of the new code in a separate process, restart.")
    if not wait:
        if following == "restart":
            return end("busy", EXIT_UNVERIFIED, "Not asked: a restart is going on. Run celeris web update again when it has finished.")
        return end("asked", EXIT_UNVERIFIED, "")
    boot_run = d.get("boot", boot0.get("boot"))       # (the process that took the request: another restart before it is not ours)
    res["before"] = (d.get("version") or {}).get("commit") or res["before"]
    before = res["before"]
    rescue = f"python {os.path.join(package_dir(), '_rescue.py')} status"

    seen = []                                         # (every progress line of the old process: its pull's words)

    def pulled(new: str) -> bool:
        """The old process's pull fast-forwarded from the commit it ran to `new` (git's "Updating <before>..<new>")."""
        for line in seen:
            for m in _PULLED.finditer(str(line)):
                if before.startswith(m.group(1)) and new.startswith(m.group(2)):
                    return True
        return False

    def newest(new: str):
        """The restarted dashboard runs origin's newest commit: the one the check saw, or a fresh check there says up_to_date
        (True); origin not reached by that check, but the update's own pull took `new` from origin after the first check
        (origin moved meanwhile): "pulled"; else False."""
        if new and new == target:
            return True
        code, c = _dashboard_call(base, "/api/project/update/check", headers, {}, timeout=120.0)
        if code == 200 and (c.get("result") or {}).get("state") == "up_to_date" and (c.get("version") or {}).get("commit") == new:
            return True
        if (code != 200 or (c.get("result") or {}).get("state") in ("offline", "no_access")) and new != before and pulled(new):
            return "pulled"
        return False
    t0, last, phase, landed, busy, down = time.monotonic(), "", "", "", False, None
    while time.monotonic() - t0 < timeout:
        time.sleep(0.5)
        code, b = _dashboard_call(base, "/api/project/update/boot", headers, timeout=10.0)
        if code != 200:
            down = down if down is not None else time.monotonic()      # (since when /boot has not answered)
            continue                                  # (between the exec and the new process's first answer, or a put-back)
        down = None
        new = b.get("commit") or ""
        if b.get("boot") == boot_run:                 # still the old process: its progress
            code, u = _dashboard_call(base, "/api/project/update", headers, timeout=10.0)
            if code == 200 and u.get("boot", boot_run) != boot_run:
                continue        # (restarted between the two questions: the new process is idle, the update did not stop)
            p = (u.get("progress") or {}) if code == 200 else {}
            phase = p.get("phase") or phase
            for line in _new_lines(p.get("log") or [], last):
                say(f"  {line}")
                seen.append(line)
                last = line
            if p.get("phase") in ("idle", "resumed") and (busy or following):     # (an automatic update waiting again for an idle
                return again("The update that was going on stopped without a restart (an automatic update waits for an idle "
                             "dashboard).")                                         # dashboard: nothing goes on)
            busy = busy or p.get("phase") not in ("idle", "failed", "resumed", None)
            if p.get("phase") == "failed":
                if following == "restart":
                    return again(f"The restart that was going on did not restart the dashboard ({p.get('error')}).")
                # someone else's update refused before its pull (a block that has cleared since) need not refuse ours: asked
                # again once; one that failed after its pull (pip or the new code, put back) failed on the commit itself
                broken = ((u.get("auto") or {}).get("broken") or {}).get("commit")
                after_pull = bool(_PULLED.search("\n".join(map(str, seen)))) or bool(target and broken == target)
                if following == "update" and _attempt == 1 and not after_pull:
                    return again(f"The update that was going on failed: {p.get('error')}")
                return end("failed", EXIT_REFUSED, f"Not updated: {p.get('error')}", after=(u.get("version") or {}).get("commit") or "")
            continue
        at = time.strftime('%H:%M:%S', time.localtime(float(b.get("boot") or 0)))
        code, u = _dashboard_call(base, "/api/project/update", headers, timeout=20.0)
        if code != 200:
            continue
        ent = u.get("restart_entry") or {}            # (the guard's relaunch after a put-back carries it as `recovered`)
        if following == "restart":                    # someone's Restart: once it is settled, ask for the update on what runs now
            if ent.get("result") == "restarting":
                continue
            return again(f"The dashboard restarted at {at} on {b.get('label')} (a restart, not this update).")
        if new == before:                            # the old commit answers again: the guard put it back
            why = f" {ent.get('words')}" if ent.get("words") else ""
            return end("put_back", EXIT_REFUSED, f"Not updated: the dashboard came back at {at} on {b.get('label')}, the commit it ran "
                                                 f"before: the update was put back.{why} ({rescue} shows why.)", after=new)
        if not landed:
            say(f"  The new process answers at {at} (process {b.get('pid')}, {b.get('label')}); waiting for the guard's check.")
            landed = new
        if not ent or ent.get("result") == "started":  # (no entry: no history and no guard to wait for)
            ok = newest(new)
            if not ok:
                return again(f"The dashboard restarted at {at} on {b.get('label')}, which is not origin's newest commit "
                             f"({target[:7] or 'origin moved'}).")
            if ok == "pulled":
                return end("updated", EXIT_UPDATED, f"Updated: the dashboard restarted at {at} (process {b.get('pid')}) and runs "
                                                    f"{b.get('label')}, the commit its pull took from origin (origin moved during "
                                                    "the update and could not be asked again).", after=new)
            return end("updated", EXIT_UPDATED, f"Updated: the dashboard restarted at {at} (process {b.get('pid')}) and runs {b.get('label')}.",
                       after=new)
        if ent.get("result") in _GUARD_FAILED:
            return end("put_back", EXIT_REFUSED, f"Not updated: the restart onto {new[:7]} was not kept ({ent['result']}). "
                                                 f"{ent.get('words') or ''} ({rescue} shows why.)".replace("  ", " "), after=new)
    if landed and down is not None and time.monotonic() - down >= min(STOPPED_S, timeout / 3):
        return end("timeout", EXIT_UNVERIFIED, f"The dashboard answered on {landed[:7]}, then stopped answering for "      # (not
                                               f"{time.monotonic() - down:.0f} s; the guard's verdict was not seen within "  # one
                                               f"{timeout:.0f} s: the guard notes the update started if the dashboard passed "  # slow
                                               f"its check, or puts it back if not ({rescue} shows which).", after=landed)   # poll)
    if landed:
        return end("timeout", EXIT_UNVERIFIED, f"The dashboard answers on {landed[:7]}, but the guard had not accepted the restart after "
                                               f"{timeout:.0f} s: run celeris web update again to see the result ({rescue}).", after=landed)
    if phase and phase not in ("restarting",):
        return end("timeout", EXIT_UNVERIFIED, f"Still {phase} after {timeout:.0f} s: the update goes on in the dashboard; run celeris "
                                               "web update again to see the result.")
    return end("timeout", EXIT_UNVERIFIED, f"The dashboard did not come back within {timeout:.0f} s: look at the terminal or log it was "
                                           f"started from ({rescue} shows what the guard did).")


def cli_update(argv=None, out=None) -> int:
    """celeris web update [--port N] [--password-file F] [--user LOGIN] [--reason TEXT] [--no-wait] [--check-only]: update this
    account's running dashboard on this machine to origin's newest commit by its own path (request_update), when its owner allows
    it (the switch "Let scripts and agents update the dashboards of your account": lanes.yaml local update_requests,
    CELERIS_UPDATE_REQUESTS). Exit codes: 0 = it runs origin's newest commit (updated and accepted by the guard, or already
    current); 1 = refused, failed or put back (the reason printed; --check-only: it would be refused); 2 = which dashboard is not
    clear, or origin could not be asked; 3 = nothing verified (--no-wait: the update was started; --check-only: it would update;
    --timeout passed while the update goes on; or a restart / another update was going on on both tries)."""
    out = out or sys.stdout

    def say(s):
        print(s, file=out, flush=True)
    ap = argparse.ArgumentParser(prog="celeris web update", description="Update a running Celeris dashboard of this account on this "
                                 "machine to its origin's newest commit, as its Update button does (same checks, refusals and "
                                 "roll-back; its jobs go on), if the dashboard's owner allows it (Project > Compute & storage). "
                                 "Exit codes: 0 runs origin's newest commit (updated, or already current), 1 refused / failed / put "
                                 "back, 2 which dashboard unclear or origin not asked, 3 nothing verified (--no-wait, --check-only "
                                 "that would update, a timeout while the update goes on, something else going on twice).")
    _wait_args(ap, "update", 600.0)
    ap.add_argument("--reason", default="", help="why, kept with who asked and shown on the dashboard (e.g. \"scheduled maintenance\")")
    ap.add_argument("--check-only", action="store_true", help="only ask origin and say whether an update would be made or refused")
    a = ap.parse_args(argv)
    return request_update(a.port, wait=not a.no_wait, reason=a.reason, check_only=a.check_only, timeout=a.timeout, user=a.user,
                          password_file=a.password_file, say=say)["code"]


if __name__ == "__main__":
    raise SystemExit(cli())
