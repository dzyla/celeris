# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The update notice (selfupdate.py): a real bare remote and clone for every git state (behind, ahead, diverged, dirty, detached,
offline, no credentials, no .git, a dependency change), the endpoints' rules, and real restarts: the dashboard process on a local
port, with a running job in the ledger (tests/fake_gpu), updated and exec'ed. CPU only; the restarts take a minute each (torch
imports). No network: every remote is a local folder or a local port.

    pytest -q tests/test_selfupdate.py
"""
import http.server
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from celeris import _rescue
from celeris import selfupdate as su

HANG_S = 600.0     # a hang guard: the waits return as soon as the dashboard or job gets there (4-core runners are slower)
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FAKE = os.path.join(REPO, "tests", "fake_gpu")
RESCUE = os.path.join(REPO, "celeris", "_rescue.py")
PYPROJECT = '''[project]
name = "celeris"
version = "0.2.0"
dependencies = ["numpy", "scipy"]

[project.scripts]
celeris = "celeris.cli:main"

[tool.setuptools]
packages = ["celeris"]
'''


def g(cwd, *args, check=True):
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t", GIT_CONFIG_GLOBAL=os.devnull,
               GIT_CONFIG_SYSTEM=os.devnull)
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True, env=env)
    if check and r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def commit(tree, name, text, msg):
    write(os.path.join(tree, name), text)
    g(tree, "add", name)
    g(tree, "commit", "-q", "-m", msg)
    return g(tree, "rev-parse", "HEAD")


class Repo:
    """bare remote <- upstream (where "someone" pushes), bare remote <- clone (the install)."""

    def __init__(self, tmp, fill=None):
        self.remote, self.up, self.clone = str(tmp / "remote.git"), str(tmp / "up"), str(tmp / "clone")
        os.makedirs(self.up)
        subprocess.run(["git", "init", "-q", "--bare", "-b", "main", self.remote], check=True)
        subprocess.run(["git", "init", "-q", "-b", "main", self.up], check=True)
        if fill:
            fill(self.up)
        else:
            write(os.path.join(self.up, "celeris", "__init__.py"), "")
            write(os.path.join(self.up, "pyproject.toml"), PYPROJECT)
        g(self.up, "add", "-A")
        g(self.up, "commit", "-q", "-m", "first")
        g(self.up, "remote", "add", "origin", self.remote)
        g(self.up, "push", "-q", "origin", "main")
        subprocess.run(["git", "clone", "-q", "-b", "main", self.remote, self.clone], check=True, capture_output=True)

    def push(self, name="celeris/new.py", text="x = 1\n", msg="a new thing"):
        c = commit(self.up, name, text, msg)
        g(self.up, "push", "-q", "origin", "main")
        return c

    def head(self):
        return g(self.clone, "rev-parse", "HEAD")

    def local_commit(self, msg="mine"):
        return commit(self.clone, "celeris/mine.py", "y = 2\n", msg)


@pytest.fixture
def repo(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))      # (verify_code's and the guard's folders)
    for k in ("CELERIS_UPDATE_CHECK", "CELERIS_UPDATE_AUTO", "CELERIS_UPDATE_EVERY_S", "CELERIS_UPDATE_AUTO_WAIT_H"):
        monkeypatch.delenv(k, raising=False)
    # origin is a local folder here: its ls-remote answers at once on a quiet machine, and 15 s (the network's limit) ran
    # out on a loaded runner - "offline", nothing pulled (a test of the limit itself sets its own). The same for the
    # fetch and the local git commands (T_LOCAL, bound as the default of _run / _git): "differs" for "behind".
    monkeypatch.setattr(su, "T_REMOTE", HANG_S)
    monkeypatch.setattr(su, "T_FETCH", HANG_S)
    monkeypatch.setattr(su._run, "__defaults__", tuple(HANG_S if d == su.T_LOCAL else d for d in su._run.__defaults__))
    monkeypatch.setitem(su._git.__kwdefaults__, "timeout", HANG_S)
    return Repo(tmp_path)


def inst(repo):
    return su.install(repo.clone)


# ------------------------------------------------------------------------------------------------- how it is installed
def test_install_kinds(repo, tmp_path, monkeypatch):
    i = inst(repo)
    assert i["kind"] == "checkout" and i["how"] == "pythonpath" and i["branch"] == "main" and i["head"] == repo.head()
    assert i["owner_ok"] and i["writable"] and i["origin"] == repo.remote and not su.by_hand(i)
    # the copy and the wheel below as no installed package describes them (not this test environment's own celeris:
    # installed with a version, a wheel asks GitHub's latest release - see the end), and never the network
    monkeypatch.setattr(su, "_dist", lambda: ("", {}))
    asked = []
    monkeypatch.setattr(su, "_latest_release", lambda: (asked.append(1), (200, {"tag_name": "v99.0.0"}))[1])
    plain = tmp_path / "copy"                                 # a code copy, as on a cluster
    os.makedirs(plain / "celeris")
    write(str(plain / "pyproject.toml"), PYPROJECT)
    i = su.install(str(plain))
    assert i["kind"] == "copy" and "without git history" in su.by_hand(i) and su.check(i)["state"] == "no_git"
    assert su.refusals(i) == [su.by_hand(i)]
    sp = tmp_path / "lib" / "site-packages"
    os.makedirs(sp / "celeris")
    i = su.install(str(sp))
    assert i["kind"] == "wheel" and "pip install --upgrade" in su.by_hand(i) and su.check(i)["state"] == "no_git"
    assert not asked                                          # (no version: nothing to compare a release with)
    monkeypatch.setattr(su, "_dist", lambda: ("0.4.0", {}))   # a wheel with its version: the newest release
    i = su.install(str(sp))
    assert i["kind"] == "wheel" and su.check(i)["state"] == "release_available" and asked
    assert su.describe_version(i)["label"].startswith("version ")


def test_packed_refs_and_a_linked_worktree(repo, tmp_path):
    g(repo.clone, "pack-refs", "--all")
    assert inst(repo)["head"] == repo.head()
    wt = str(tmp_path / "wt")
    g(repo.clone, "worktree", "add", "-q", "-b", "side", wt)
    os.makedirs(os.path.join(wt, "celeris"), exist_ok=True)
    i = su.install(wt)
    assert i["kind"] == "checkout" and i["branch"] == "side" and i["head"] == repo.head() and i["origin"] == repo.remote


def test_version_label_is_commit_and_date(repo):
    v = su.describe_version(inst(repo))
    assert v["short"] == repo.head()[:7] and v["date"][:4].isdigit() and v["label"] == f"{v['short']} · {v['date'][:10]}"


def test_links_only_for_github_and_no_tokens():
    a, b = "a" * 40, "b" * 40
    for u in ("git@github.com:dzyla/celeris.git", "https://github.com/dzyla/celeris", "https://x:tok@github.com/dzyla/celeris.git", "ssh://git@github.com/dzyla/celeris.git"):
        assert su.compare_link(u, a, b) == f"https://github.com/dzyla/celeris/compare/{a}...{b}"
    assert su.compare_link("https://github.com/someone/fork.git", a, b) == f"https://github.com/someone/fork/compare/{a}...{b}"
    assert su.compare_link("/some/folder.git", a, b) == ""
    assert su.clean_url("https://x:tok@github.com/d/c") == "https://github.com/d/c"


def test_origin_at_the_old_name_follows_the_redirect(repo, tmp_path):
    """As GitHub after a repository is renamed: origin keeps the old name, the server redirects it to the new one; check and pull go through,
    and origin is left as it was written."""
    web = tmp_path / "srv"
    os.makedirs(web)
    subprocess.run(["git", "clone", "-q", "--bare", repo.remote, str(web / "celeris.git")], check=True, capture_output=True)
    g(web / "celeris.git", "update-server-info")

    class Redirect(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *a, **kw):
            super().__init__(*a, directory=str(web), **kw)

        def do_GET(self):
            if self.path.startswith("/old-name.git/"):
                self.send_response(301)
                self.send_header("Location", self.path.replace("/old-name.git/", "/celeris.git/", 1))
                self.end_headers()
            else:
                super().do_GET()

        def log_message(self, *a):
            pass
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        old = f"http://127.0.0.1:{srv.server_port}/old-name.git"
        g(repo.clone, "remote", "set-url", "origin", old)
        assert su.check(inst(repo))["state"] == "up_to_date"
        new = repo.push(msg="after the rename")
        g(repo.up, "push", "-q", str(web / "celeris.git"), "main")
        g(web / "celeris.git", "update-server-info")
        r = su.check(inst(repo))
        assert r["state"] == "behind" and r["behind"] == 1 and r["newest"]["subject"] == "after the rename" and r["remote_commit"] == new
        assert su.refusals(inst(repo), r) == []
        ok, text = su.pull(inst(repo))
        assert ok, text
        assert repo.head() == new and inst(repo)["origin"] == old
    finally:
        srv.shutdown()


# ------------------------------------------------------------------------------------------------- the check and its refusals
def test_up_to_date(repo):
    r = su.check(inst(repo))
    assert r["state"] == "up_to_date" and r["behind"] == 0 and su.refusals(inst(repo), r) == []


def test_behind_tells_how_many_and_what(repo):
    repo.push(msg="older")
    new = repo.push("celeris/n2.py", msg="the newest subject")
    before = repo.head()
    r = su.check(inst(repo))
    assert r["state"] == "behind" and r["behind"] == 2 and r["remote_commit"] == new
    assert r["newest"]["subject"] == "the newest subject" and [c["subject"] for c in r["commits"]] == ["the newest subject", "older"]
    assert su.refusals(inst(repo), r) == []
    assert repo.head() == before and not os.path.exists(os.path.join(repo.clone, "celeris", "new.py"))   # a check changes no file


def test_ahead_and_diverged_refused(repo):
    repo.local_commit()
    r = su.check(inst(repo))
    assert r["state"] == "ahead" and r["ahead"] == 1
    assert "not on origin" in su.refusals(inst(repo), r)[0]
    repo.push()
    r = su.check(inst(repo))
    assert r["state"] == "diverged" and (r["ahead"], r["behind"]) == (1, 1)
    no = su.refusals(inst(repo), r)
    assert len(no) == 1 and "diverged" in no[0] and "fast-forwards" in no[0]


def test_local_changes_refused_untracked_files_not(repo):
    repo.push()
    write(os.path.join(repo.clone, "runs", "results.txt"), "mine")          # (a dashboard's workdir beside the code, say)
    assert su.refusals(inst(repo), su.check(inst(repo))) == []
    with open(os.path.join(repo.clone, "pyproject.toml"), "a", encoding="utf-8") as f:
        f.write("# edited\n")
    no = su.refusals(inst(repo), su.check(inst(repo)))
    assert len(no) == 1 and "Local changes in 1 tracked file (pyproject.toml)" in no[0]
    with open(os.path.join(repo.clone, "pyproject.toml"), encoding="utf-8") as f:
        assert "# edited" in f.read()                                        # untouched


def test_detached_head_refused(repo):
    g(repo.clone, "checkout", "-q", "--detach")
    i = inst(repo)
    assert i["branch"] is None and su.check(i)["state"] == "detached"
    assert "detached head" in su.refusals(i)[0]


def test_branch_not_on_origin(repo):
    g(repo.clone, "checkout", "-q", "-b", "only-here")
    assert su.check(inst(repo))["state"] == "no_branch"


def test_folder_not_writable_refused(repo, monkeypatch):
    i = dict(inst(repo), writable=False)
    assert "cannot write" in su.refusals(i)[0]
    repo.push()
    assert su.check(i)["state"] == "differs"                  # (no fetch into a folder it cannot write)


def test_another_users_checkout_runs_no_git_in_it(repo, monkeypatch, tmp_path):
    new = repo.push()
    i = dict(inst(repo), owner_ok=False, owner="anna")
    calls = []
    real = su._run

    def spy(cmd, cwd=None, **kw):
        calls.append((cmd, cwd, dict(kw.get("env") or {})))
        if "ls-remote" in cmd:          # (its origin is a local folder here: a file: remote, which it may not use)
            return 0, f"{new}\trefs/heads/main\n", ""
        return real(cmd, cwd=cwd, **kw)
    monkeypatch.setattr(su, "_run", spy)
    assert su.check(i)["state"] == "differs"
    assert all("-C" not in c for c, _, _ in calls) and all(d != repo.clone for _, d, _ in calls)
    # network protocols only: a file: remote of anna's runs git upload-pack on a folder she made, as this account
    ls = [e for c, _, e in calls if "ls-remote" in c]
    assert ls and all("file" not in e.get("GIT_ALLOW_PROTOCOL", "file").split(":") for e in ls)
    assert "belongs to anna" in su.refusals(i)[0]
    u = su.Updates(str(tmp_path), served=True)
    assert "belongs to anna" in u.button_refused(i)
    assert not su.describe_version(i)["date"] and su.describe_version(i)["short"]


def test_another_users_local_remote_is_not_asked(repo):
    """Her origin is a folder on this machine (file:): not asked at all - 'cannot check', never 'differs'."""
    repo.push()
    i = dict(inst(repo), owner_ok=False, owner="anna")
    assert su.check(i)["state"] in ("offline", "no_access")


def test_offline_is_quiet(repo):
    g(repo.clone, "remote", "set-url", "origin", "http://127.0.0.1:9/nothing.git")
    t0 = time.time()
    r = su.check(inst(repo))
    assert r["state"] == "offline" and r["error"] and time.time() - t0 < 12


class _Refuse(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(401)
        self.send_header("WWW-Authenticate", 'Basic realm="private"')
        self.end_headers()

    def log_message(self, *a):
        pass


def test_private_repo_without_credentials_cannot_check_and_never_asks(repo):
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Refuse)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        g(repo.clone, "remote", "set-url", "origin", f"http://127.0.0.1:{srv.server_port}/private.git")
        t0 = time.time()
        r = su.check(inst(repo))
        assert r["state"] == "no_access" and time.time() - t0 < 12 and r["error"]
    finally:
        srv.shutdown()


def test_a_remote_that_hangs_is_given_up_on(repo, monkeypatch):
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(5)                                               # accepts by the backlog, never answers
    monkeypatch.setattr(su, "T_REMOTE", 1.5)
    try:
        g(repo.clone, "remote", "set-url", "origin", f"http://127.0.0.1:{s.getsockname()[1]}/slow.git")
        t0 = time.time()
        r = su.check(inst(repo))
        assert r["state"] == "offline" and time.time() - t0 < 5 and "no answer" in r["error"]
    finally:
        s.close()


# ------------------------------------------------------------------------------------------------- pull, install, the setting
def test_pull_fast_forwards(repo):
    new = repo.push()
    ok, text = su.pull(inst(repo))
    assert ok and repo.head() == new and os.path.exists(os.path.join(repo.clone, "celeris", "new.py")) and text


def test_an_update_takes_only_a_signed_commit_when_asked_and_never_a_plain_transport(repo, monkeypatch):
    """An update ran whatever origin's branch held, over whatever transport origin named. With update_signed
    (CELERIS_UPDATE_SIGNED, lanes.yaml local, an administrator's lock) the commit is fetched, asked about with git
    verify-commit and only then fast-forwarded to - an unsigned one changes nothing. An origin over http://, git://
    or ftp:// (no encryption, no server identity) is refused whatever the setting."""
    new = repo.push()
    before = repo.head()
    monkeypatch.setenv("CELERIS_UPDATE_SIGNED", "on")
    assert su.signed_setting() == (True, "env")
    ok, text = su.pull(inst(repo))
    assert not ok and repo.head() == before and "signature" in text and new[:7] in text
    assert not os.path.exists(os.path.join(repo.clone, "celeris", "new.py"))
    real = su._git
    monkeypatch.setattr(su, "_git", lambda root, *a, **k: (0, "", "") if a[:1] == ("verify-commit",) else real(root, *a, **k))
    ok, text = su.pull(inst(repo))                                        # (a signature git accepts: taken)
    assert ok and repo.head() == new
    monkeypatch.setattr(su, "_git", real)
    monkeypatch.delenv("CELERIS_UPDATE_SIGNED")
    assert su.signed_setting() == (False, "")
    for url, refused in (("http://example.org/x.git", True), ("git://example.org/x.git", True),
                         ("HTTP://user:tok@example.org/x.git", True), ("https://example.org/x.git", False),
                         ("git@example.org:x.git", False), ("/srv/git/x.git", False), ("http://localhost:8080/x.git", False),
                         ("ssh://git@example.org/x.git", False)):
        assert bool(su.transport_refusal(url)) is refused, url
    assert "tok" not in su.transport_refusal("http://user:tok@example.org/x.git")
    i = dict(inst(repo), origin="http://example.org/x.git")
    repo.push("celeris/more.py")
    head = repo.head()
    assert any("transport" in w for w in su.refusals(i, su.check(inst(repo))))
    ok, text = su.pull(i)
    assert not ok and "transport" in text and repo.head() == head


def test_a_failed_pull_changes_nothing_and_says_why(repo):
    repo.push("celeris/clash.py", "from origin\n")
    write(os.path.join(repo.clone, "celeris", "clash.py"), "my own, untracked\n")
    before = repo.head()
    assert su.refusals(inst(repo), su.check(inst(repo))) == []            # (only git can tell)
    ok, text = su.pull(inst(repo))
    assert not ok and "would be overwritten" in text and repo.head() == before
    with open(os.path.join(repo.clone, "celeris", "clash.py"), encoding="utf-8") as f:
        assert f.read() == "my own, untracked\n"
    assert g(repo.clone, "status", "--porcelain", "--untracked-files=no") == ""


def test_dependency_change_is_noticed_a_version_bump_is_not(repo):
    old = repo.head()
    bumped = repo.push("pyproject.toml", PYPROJECT.replace("0.2.0", "0.3.0"), "version")
    i = inst(repo)
    g(repo.clone, "fetch", "-q", "origin")
    assert su.needs_changed(i, old, bumped) is None
    more = repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "tifffile>=2"'), "needs")
    g(repo.clone, "fetch", "-q", "origin")
    c = su.needs_changed(i, old, more)
    assert c == dict(deps=["tifffile>=2"], gone=[], scripts=False)
    assert su.reinstall_command(dict(i, how="editable"), c)[-2:] == ["-e", repo.clone]
    assert su.reinstall_command(dict(i, how="pythonpath"), c)[-1] == "tifffile>=2"
    assert su.reinstall_command(dict(i, how="pythonpath"), dict(c, deps=[])) is None
    sc = repo.push("pyproject.toml", PYPROJECT.replace('celeris = "celeris.cli:main"', 'celeris = "celeris.cli:main"\nother = "celeris.x:main"'), "script")
    g(repo.clone, "fetch", "-q", "origin")
    assert su.needs_changed(i, old, sc)["scripts"] is True


def test_the_setting_env_over_lanes_yaml(repo, monkeypatch):
    assert su.check_setting() == (True, "")
    su.save_check_setting(False)
    assert su.check_setting() == (False, "setting")
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "on")
    assert su.check_setting() == (True, "env")
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    assert su.check_setting() == (False, "env")
    monkeypatch.delenv("CELERIS_UPDATE_CHECK")
    su.save_check_setting(True)
    assert su.check_setting() == (True, "setting")


# ------------------------------------------------------------------------------------------------- the update's steps, no exec
@pytest.fixture
def flow(repo, tmp_path, monkeypatch):
    """Updates on the clone, with the restart and the code check recorded instead of done."""
    monkeypatch.setattr(su, "package_root", lambda: repo.clone)
    done = []
    monkeypatch.setattr(su, "restart", lambda state: done.append(state))
    monkeypatch.setattr(su, "verify_code", lambda: (True, ""))
    return repo, done, str(tmp_path / "w")


IMPORT_CHECK_S = HANG_S        # _imports' stand-in for verify_code: one new process importing the clone's celeris (60 s
                               # ran out on a 4-core runner: the stand-in failed with no words, "does not load" missing)


def _finish(u, s=None):
    """The update thread's end. Bound: the main time-outs on the update's path (origin asked and fetched, the pull, the
    code check of the new and of the put-back commit) and a minute for the rest (local git calls, settling), not a
    guess: 30 s ran out on a loaded GPU shard of our cluster (the test took 41 s) and left the update thread running
    past the test and its monkeypatches."""
    s = su.T_REMOTE + su.T_FETCH + su.T_PULL + 2 * IMPORT_CHECK_S + 60 if s is None else s
    t0 = time.time()
    while time.time() - t0 < s:
        if not any(t.name == "update" for t in threading.enumerate()):
            return u.progress
        time.sleep(0.02)
    raise AssertionError("the update did not end")


def _updates(w, **kw):
    os.makedirs(w, exist_ok=True)
    released = []
    hooks = dict(quiet=lambda: (lambda: released.append(1)), state=lambda: dict(project="/p"))
    hooks.update(kw)
    u = su.Updates(w, served=True, hooks=hooks)
    u.released = released
    return u


def test_update_pulls_and_restarts_keeping_state(flow):
    repo, done, w = flow
    new = repo.push()
    u = _updates(w)
    old = u.running["commit"]
    ok, why = u.begin()
    assert ok, why
    _finish(u)
    assert repo.head() == new and len(done) == 1
    assert done[0]["project"] == "/p" and done[0]["from_commit"] == old and done[0]["to_commit"] == new
    assert u.released == [1]                                  # (the fake restart returned, so the queue was let go)


def test_a_change_still_running_holds_the_restart(flow):
    """The drain hook says a request that changes something did not finish: no restart, the page says why, changes are
    accepted again (undrain) - it restarted after 10 s whatever was running."""
    repo, done, w = flow
    repo.push()
    undrained = []
    u = _updates(w, drain=lambda: False, undrain=lambda: undrained.append(1))
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "still running" in p["error"] and not done


def test_a_refused_update_leaves_all_as_it_was(flow):
    repo, done, w = flow
    repo.push()
    with open(os.path.join(repo.clone, "pyproject.toml"), "a", encoding="utf-8") as f:
        f.write("# edited\n")
    u = _updates(w)
    before = repo.head()
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "Local changes" in p["error"] and repo.head() == before and not done and u.released == [1]


def test_nothing_to_do_says_so(flow):
    repo, done, w = flow
    u = _updates(w)
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "up to date" in p["error"] and not done


def test_a_commit_pulled_by_hand_only_needs_the_restart(flow):
    repo, done, w = flow
    u = _updates(w)
    new = repo.push()
    g(repo.clone, "pull", "-q", "--ff-only", "origin", "main")
    assert u.payload()["restart_needed"] and u.payload()["notice"]["kind"] == "restart"
    with open(os.path.join(repo.clone, "pyproject.toml"), "a", encoding="utf-8") as f:
        f.write("# edited\n")                                 # (nothing is pulled, so local changes do not matter)
    assert u.begin()[0]
    _finish(u)
    assert done and done[0]["to_commit"] == new


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in pip is a shell script")
def test_pip_only_when_needs_changed_and_its_failure_stops_the_restart(flow, monkeypatch, tmp_path):
    repo, done, w = flow
    log = tmp_path / "pip.log"
    pip = tmp_path / "fakepip"
    pip.write_text(f'#!/bin/bash\necho "$@" >> {log}\nexit ${{FAKE_PIP_EXIT:-0}}\n', encoding="utf-8")
    pip.chmod(0o755)
    monkeypatch.setattr(su, "PIP", [str(pip)])
    repo.push()                                               # no change in pyproject
    u = _updates(w)
    assert u.begin()[0]
    _finish(u)
    assert len(done) == 1 and not log.exists()
    done.clear()
    new = repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "newdep"'), "needs")
    u = _updates(w)
    before = repo.head()
    monkeypatch.setenv("FAKE_PIP_EXIT", "3")
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "pip failed" in p["error"] and not done
    assert "newdep" in log.read_text(encoding="utf-8")
    assert repo.head() == before and "put back" in p["error"] and u.released == [1] and not u.paused   # (new jobs: the code that runs)
    assert not u.payload()["restart_needed"]
    monkeypatch.setenv("FAKE_PIP_EXIT", "0")                  # fixed: the button again pulls, installs and restarts
    assert u.begin()[0]
    _finish(u)
    assert len(done) == 1 and log.read_text(encoding="utf-8").count("newdep") == 2 and repo.head() == new


def _imports(repo, broken=None):
    """verify_code's stand-in: a new process imports the clone's celeris, as a job started now would. broken[0]: the environment
    itself is broken (nothing loads)."""
    def verify():
        if broken and broken[0]:
            return False, "ImportError: the environment is broken"
        env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
        env["PYTHONPATH"] = repo.clone
        r = subprocess.run([sys.executable, "-c", "import celeris"], cwd=repo.clone, env=env, capture_output=True, text=True,
                           timeout=IMPORT_CHECK_S)
        return r.returncode == 0, (r.stdout + r.stderr).strip()
    return verify


BAD_INIT = "import a_module_that_is_not_there\n"


def _launch_source(repo):
    """What a job started now would load: the clone's celeris/__init__.py, and whether it imports."""
    with open(os.path.join(repo.clone, "celeris", "__init__.py"), encoding="utf-8") as f:
        text = f.read()
    return text, _imports(repo)()[0]


def test_code_that_does_not_load_is_taken_back_and_the_queue_goes_on_with_what_runs(flow, monkeypatch):
    """U07: a pulled commit whose code does not load in a new process was left on disk and the queue let go, so new jobs started
    on it. Now the checkout goes back to the commit before the pull, that is loaded once more, and only then the queue goes on."""
    repo, done, w = flow
    before = repo.head()
    bad = repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    monkeypatch.setattr(su, "verify_code", _imports(repo))
    u = _updates(w)
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "does not load" in p["error"] and "a_module_that_is_not_there" in p["error"] and not done
    assert repo.head() == before and repo.head() != bad and "put back" in p["error"]
    assert _launch_source(repo) == ("", True)                  # new jobs: the code that runs, not the failed candidate
    assert u.released == [1] and not u.paused and u.payload()["paused"] is None and u.payload()["notice"]["kind"] != "paused"
    assert g(repo.clone, "status", "--porcelain", "--untracked-files=no") == ""


def test_a_rollback_that_does_not_load_keeps_new_jobs_paused(flow, monkeypatch):
    """When the commit put back does not load either (here: a broken environment), the queue stays paused, the header says why, and
    the next press works under the same pause: the queue goes on only once the code on disk loads."""
    repo, done, w = flow
    before = repo.head()
    repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    broken = [True]
    monkeypatch.setattr(su, "verify_code", _imports(repo, broken))
    quiets = []
    u = _updates(w)
    real_quiet = u.hooks["quiet"]
    u.hooks["quiet"] = lambda: (quiets.append(1), real_quiet())[1]
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and repo.head() == before and not done
    assert u.released == [] and u.paused and "New jobs are not started" in u.paused                # still paused
    d = u.payload()
    assert d["paused"] == u.paused and d["notice"]["kind"] == "paused" and "New jobs are not started" in d["notice"]["text"]
    broken[0] = False                                           # the environment fixed; origin still has the broken commit
    assert u.begin()[0]
    p = _finish(u)
    assert "does not load" in p["error"] and "put back" in p["error"] and repo.head() == before and not done
    assert u.released == [1] and quiets == [1] and not u.paused and u.payload()["notice"]["kind"] != "paused"


def test_a_refused_rollback_keeps_new_jobs_paused_until_the_code_loads(flow, monkeypatch):
    """The checkout could not be put back (rollback refused): new jobs stay paused on the failed tree. Fixed by hand (origin and the
    checkout back at the commit that runs), the button checks the code on disk and lets the queue go on."""
    repo, done, w = flow
    before = repo.head()
    bad = repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    monkeypatch.setattr(su, "verify_code", _imports(repo))
    monkeypatch.setattr(su, "rollback", lambda inst, to, **kw: (False, "refused here"))
    u = _updates(w)
    assert u.begin()[0]
    p = _finish(u)
    assert repo.head() == bad and u.released == [] and "refused here" in u.paused and "refused here" in p["error"]
    g(repo.up, "reset", "-q", "--hard", before)
    g(repo.up, "push", "-q", "-f", "origin", "main")
    g(repo.clone, "reset", "-q", "--hard", before)
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "resumed" and u.released == [1] and not u.paused and not done
    assert any("loads: new jobs start again" in x for x in p["log"])


def test_rollback_only_takes_back_a_fast_forward_in_its_own_checkout(repo):
    before = repo.head()
    new = repo.push()
    assert su.pull(inst(repo))[0] and repo.head() == new
    assert not su.rollback(dict(inst(repo), owner_ok=False), before)[0] and repo.head() == new       # another user's checkout
    assert not su.rollback(inst(repo), "")[0] and repo.head() == new
    g(repo.up, "checkout", "-q", "-b", "elsewhere", before)
    other = commit(repo.up, "celeris/other.py", "z = 3\n", "not on main")
    g(repo.up, "push", "-q", "origin", "elsewhere")
    g(repo.clone, "fetch", "-q", "origin")
    ok, why = su.rollback(inst(repo), other)                   # not an earlier commit of the branch
    assert not ok and "not an earlier commit" in why and repo.head() == new
    ok, why = su.rollback(inst(repo), before)
    assert ok and repo.head() == before and su.rollback(inst(repo), before) == (True, "")


def test_cli_takes_a_failed_update_back(flow, capsys, monkeypatch):
    repo, done, w = flow
    before = repo.head()
    repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    monkeypatch.setattr(su, "verify_code", _imports(repo))
    assert su.cli(["--yes"]) == 1
    out = capsys.readouterr().out
    assert "does not load" in out and "put back" in out and "and that loads" in out
    assert repo.head() == before and _launch_source(repo) == ("", True)


def test_cli_a_rollback_whose_check_failed_is_settled_once_the_commit_serves(flow, capsys, monkeypatch):
    """The checks after the update and after its rollback both failed (on Windows: files read while git still wrote them): the
    history says "rollback_failed" only until a dashboard serves on the commit put back; then "rolled_back", with why."""
    repo, done, w = flow
    before = repo.head()
    new = repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    monkeypatch.setattr(su, "verify_code", lambda: (False, "AttributeError: module 'celeris.audit' has no attribute 'SCHEMA'"))
    assert su.cli(["--yes"]) == 1
    out = capsys.readouterr().out
    assert "but checking it failed too" in out and "is the code that ran before the update" in out and repo.head() == before
    last = _rescue.read_history(repo.clone)["entries"][-1]
    assert last["result"] == "rollback_failed" and last["from"] == before and last["to"] == new
    _rescue.mark_good(repo.clone, new)                       # (another commit: nothing settled)
    assert _rescue.read_history(repo.clone)["entries"][-1]["result"] == "rollback_failed"
    refused = _rescue.record(repo.clone, by="cli", **{"from": before, "to": new}, result="rollback_failed", reset=False,
                             words="git refused the reset")
    g(repo.clone, "checkout", "-q", "--detach", new)         # (the checkout elsewhere: a dashboard still running `before` says nothing)
    _rescue.mark_good(repo.clone, before)
    assert all(e["result"] == "rollback_failed" for e in _rescue.read_history(repo.clone)["entries"][-2:])
    g(repo.clone, "checkout", "-q", "main")
    _rescue.mark_good(repo.clone, before)                    # (Updates._serving: a dashboard answers on it)
    h = {e["id"]: e for e in _rescue.read_history(repo.clone)["entries"]}
    assert last["id"] in h and h[last["id"]]["result"] == "rolled_back" and "the rollback worked" in h[last["id"]]["words"]
    assert "SCHEMA" in h[last["id"]]["words"] and h[refused]["result"] == "rollback_failed"     # (a refused reset stays)


def test_cli_a_dashboard_serving_during_the_rollback_check_counts(flow, capsys, monkeypatch):
    """A dashboard started on the commit put back while `celeris update` still checks it (mark_good before the entry is written):
    the rollback is recorded "rolled_back"."""
    repo, done, w = flow
    before = repo.head()
    repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    calls = []

    def verify():
        calls.append(1)
        if len(calls) == 2:                                   # (the check of `before`, after the reset)
            _rescue.mark_good(repo.clone, before)
        return False, "it failed"
    monkeypatch.setattr(su, "verify_code", verify)
    assert su.cli(["--yes"]) == 1
    assert "and that loads" in capsys.readouterr().out and repo.head() == before
    last = _rescue.read_history(repo.clone)["entries"][-1]
    assert last["result"] == "rolled_back" and last["reset"] is True and "served on" in last["words"]


def _empty_after(monkeypatch, verb: str, path: str, whole: str, delay: float = 1.0):
    """After the next successful `git <verb>`, the file reads empty (as while git still writes it) until `delay` s later."""
    real = su._git

    def git(root, *args, **kw):
        r = real(root, *args, **kw)
        if args and args[0] == verb and r[0] == 0:
            open(path, "w").close()
            threading.Timer(delay, lambda: write(path, whole)).start()
        return r
    monkeypatch.setattr(su, "_git", git)


def test_pull_and_rollback_wait_for_the_files_git_wrote(repo, monkeypatch):
    """pull() and rollback() themselves wait (settle): a file read empty just after git wrote it reads whole when they return."""
    path = os.path.join(repo.clone, "celeris", "audit.py")
    first = repo.push("celeris/audit.py", "SCHEMA = 1\n" * 50, "a module")
    ok, _ = su.pull(inst(repo))
    assert ok and repo.head() == first
    second = repo.push("celeris/audit.py", "SCHEMA = 2\n" * 50, "the module changed")
    _empty_after(monkeypatch, "pull", path, "SCHEMA = 2\n" * 50)
    t0 = time.monotonic()
    ok, _ = su.pull(inst(repo))
    assert ok and repo.head() == second and time.monotonic() - t0 >= 0.9
    assert open(path, encoding="utf-8").read() == "SCHEMA = 2\n" * 50
    _empty_after(monkeypatch, "reset", path, "SCHEMA = 1\n" * 50)
    t0 = time.monotonic()
    ok, _ = su.rollback(inst(repo), first, expect=second)
    assert ok and repo.head() == first and time.monotonic() - t0 >= 0.9
    assert open(path, encoding="utf-8").read() == "SCHEMA = 1\n" * 50


def test_settle_waits_until_the_files_git_wrote_read_as_the_commit(repo):
    """pull and rollback return only once the files they changed read as HEAD has them (at most SETTLE_S): a file still empty is
    named; one that is complete within the limit is waited for."""
    before = repo.head()
    repo.push("celeris/audit.py", "SCHEMA = 1\n" * 50, "a module")
    ok, text = su.pull(inst(repo))
    assert ok and repo.head() != before and "differ" not in text
    path = os.path.join(repo.clone, "celeris", "audit.py")
    with open(path, encoding="utf-8") as f:
        whole = f.read()
    open(path, "w").close()                                  # (as read while git was still writing it)
    t0 = time.monotonic()
    said = su.settle(repo.clone, before, limit=1.0)
    assert "celeris/audit.py" in said and "1 file(s)" in said and time.monotonic() - t0 >= 1.0

    def finish():
        time.sleep(1.0)
        with open(path, "w", encoding="utf-8") as f:
            f.write(whole)
    th = threading.Thread(target=finish)
    th.start()
    assert su.settle(repo.clone, before, limit=20.0) == ""
    th.join()
    assert su.settle(repo.clone, repo.head(), limit=0.0) == ""     # (nothing moved)
    write(os.path.join(repo.clone, "celeris", "mine.py"), "z = 1\n")   # (a local file the move did not touch: not waited for)
    g(repo.clone, "add", "celeris/mine.py")
    assert su.settle(repo.clone, before, limit=0.0) == ""


def test_the_check_runs_in_its_own_folder_and_needs_its_report(tmp_path, monkeypatch):
    """verify_code's process: its working folder and bytecode cache are its temporary folder, a relative PYTHONPATH entry is read
    from the dashboard's folder, and an exit code 0 without the check's report (something ended the process early) fails."""
    seen = []

    def run(cmd, cwd=None, timeout=None, env=None):
        seen.append((cmd, cwd, env))
        return 0, "", ""
    monkeypatch.setattr(su, "_run", run)
    monkeypatch.setattr(su, "VERIFY_AGAIN_S", 0.0)
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["deps", str(tmp_path / "abs")]))
    monkeypatch.chdir(tmp_path)
    ok, text = su.verify_code()
    assert not ok and "without its report" in text and len(seen) == 2
    cmd, cwd, env = seen[0]
    assert cmd[1] == "-X" and cmd[2] == f"pycache_prefix={os.path.join(cwd, 'pyc')}" and cwd.startswith(str(tmp_path / "cache"))
    assert env["PYTHONPATH"].split(os.pathsep) == [str(tmp_path / "deps"), str(tmp_path / "abs")]
    assert json.loads(cmd[-1])["root"] == su.package_root()


def test_a_failed_check_is_checked_once_more_in_a_new_process(monkeypatch):
    """verify_code: a failure is checked again after VERIFY_AGAIN_S in another new process; passing then, the first failure is a
    note; failing twice, it fails; a hang is not run twice."""
    monkeypatch.setattr(su, "VERIFY_AGAIN_S", 0.0)
    runs = []

    def once(answers):
        def f(env):
            runs.append(1)
            return answers[len(runs) - 1]
        return f
    monkeypatch.setattr(su, "_verify_once", once([(1, ["celeris.audit loaded with nothing in it"], []), (0, [], [])]))
    ok, text = su.verify_code()
    assert ok and len(runs) == 2 and "a first check failed" in text and "loaded with nothing in it" in text
    runs.clear()
    monkeypatch.setattr(su, "_verify_once", once([(1, ["broken"], []), (1, ["still broken"], [])]))
    ok, text = su.verify_code()
    assert not ok and len(runs) == 2 and "still broken" in text and "checked twice" in text
    runs.clear()
    monkeypatch.setattr(su, "_verify_once", once([(124, ["The check did not finish"], [])]))
    ok, text = su.verify_code()
    assert not ok and len(runs) == 1
    runs.clear()
    monkeypatch.setattr(su, "_verify_once", once([(0, [], [])]))
    assert su.verify_code() == (True, "") and len(runs) == 1


def test_blocks_refuse_before_anything_happens(flow):
    repo, done, w = flow
    repo.push()
    before = repo.head()
    u = _updates(w, context=lambda: dict(blocks=["a 2D run is inside the dashboard"], notes=[]))
    ok, why = u.begin()
    assert not ok and "2D run" in why and repo.head() == before and not done


def test_notice_keys_and_a_check_kept_over_a_restart(flow):
    repo, done, w = flow
    new = repo.push()
    u = _updates(w)
    assert u.payload()["notice"] is None                      # not checked: nothing to say, and no network on a page's call
    u.check_now()
    n = u.payload()["notice"]
    assert n["kind"] == "update" and n["key"] == new and n["behind"] == 1
    v = _updates(w)                                           # the file kept it: the 6 h count goes on
    assert v.result and v.result["remote_commit"] == new


def test_off_keeps_no_old_answer_and_the_loop_does_not_ask(flow, monkeypatch):
    repo, done, w = flow
    repo.push()
    u = _updates(w)
    u.check_now()
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    v = _updates(w)
    assert v.result is None and v.payload()["notice"] is None and v.payload()["check"] == dict(on=False, off_by="env")


# ------------------------------------------------------------------------------------------------- the endpoints
@pytest.fixture
def client(flow, monkeypatch):
    from fastapi.testclient import TestClient

    from celeris import webapp
    repo, done, w = flow
    return TestClient(webapp.create(w)), repo, done


def test_endpoints_are_gated_and_take_no_ref(client):
    c, repo, done = client
    repo.push()
    d = c.get("/api/project/update").json()
    assert d["version"]["commit"] == repo.head() and "not started by celeris-web" in d["no_button"]   # (TestClient: not served)
    assert c.post("/api/project/update/run", json={"confirm": True}).status_code == 400                # no header
    assert c.post("/api/project/update/run", json={}, headers={"X-Celeris-Update": "1"}).status_code == 400   # not confirmed
    r = c.post("/api/project/update/run", json={"confirm": True}, headers={"X-Celeris-Update": "1"})
    assert r.status_code == 409 and "cannot restart itself" in r.json()["detail"]
    r = c.post("/api/project/update/run", json={"confirm": True}, headers={"X-Celeris-Update": "1", "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403                               # as every other POST
    assert c.get("/api/project/update", headers={"X-Celeris-Project": "/some/other/project"}).status_code == 200   # any project's page
    assert not done


def test_the_dialog_says_what_runs_and_a_2d_run_inside_blocks(flow, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from celeris import webapp
    from celeris.project import Project
    repo, done, w = flow
    prj = Project(str(tmp_path / "proj"))

    def job(status, **params):
        j = prj.new_job("Sharpen", params, [], "")
        prj.set_status(j, status, {})
        return j
    runner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        r = job("running")
        prj.set_status(r, "running", {}, pid=runner.pid)
        c = job("running", run_device="cluster")
        job("queued")
        job("queued")
        job("finished")
        with open(os.path.join(prj.root, "live.json"), "w", encoding="utf-8") as f:
            json.dump(dict(stages=dict(class2d=dict(state="running"))), f)
        apps = []
        real = webapp.App

        def keep(*a):
            apps.append(real(*a))
            return apps[-1]
        monkeypatch.setattr("celeris.webapp_settings.App", keep)
        api = TestClient(webapp.create(w, project_dir=prj.root))
        d = api.get("/api/project/update?detail=1").json()
        notes = " | ".join(d["notes"])
        assert "1 job is running" in notes and r.name in notes and "go on through the restart" in notes and "first needs later comes from the new version" in notes
        assert "2 queued jobs start with the new code" in notes
        assert "1 job runs on a cluster" in notes and c.name in notes and "own lane's environment" in notes
        assert "Live session is running" in notes and d["blocks"] == []
        apps[0].job = dict(kind="classify", name="k25", done=False)      # the Session 2D API's job
        d = api.get("/api/project/update?detail=1").json()
        assert len(d["blocks"]) == 1 and "k25" in d["blocks"][0] and "inside the dashboard's own process" in d["blocks"][0]
        apps[0].job["done"] = True
        assert api.get("/api/project/update?detail=1").json()["blocks"] == []
    finally:
        runner.kill()
        runner.wait()


def test_no_password_on_the_network_has_no_button(tmp_path, flow):
    repo, done, w = flow
    u = su.Updates(w, password=False, host="0.0.0.0", served=True)
    assert "without a password" in u.button_refused(su.install(repo.clone))
    u = su.Updates(w, password=True, host="0.0.0.0", served=True)
    assert u.button_refused(su.install(repo.clone)) == ""


def test_needs_the_login_as_every_other_call(flow):
    from fastapi.testclient import TestClient

    from celeris import webapp
    repo, done, w = flow
    os.makedirs(w, exist_ok=True)
    app = webapp.create(w, password="pw")
    webapp.add_login(app, w, "pw")
    c = TestClient(app)
    assert c.get("/api/project/update").status_code == 401
    assert c.post("/api/project/update/run", json={"confirm": True}, headers={"X-Celeris-Update": "1"}).status_code == 401
    assert c.get("/api/project/update", headers={"X-Celeris-Password": "pw"}).status_code == 200


def test_cli_says_and_refuses(flow, capsys, monkeypatch):
    repo, done, w = flow
    assert su.cli(["--check"]) == 0
    assert "Up to date" in capsys.readouterr().out
    new = repo.push(msg="cli subject")
    assert su.cli(["--check"]) == 0
    out = capsys.readouterr().out
    assert "1 new commit" in out and "cli subject" in out and repo.head() != new
    with open(os.path.join(repo.clone, "pyproject.toml"), "a", encoding="utf-8") as f:
        f.write("# edited\n")
    assert su.cli(["--yes"]) == 1
    assert "Local changes" in capsys.readouterr().out and repo.head() != new
    g(repo.clone, "checkout", "-q", "pyproject.toml")
    monkeypatch.setattr(sys, "stdin", open(os.devnull, encoding="utf-8"))
    assert su.cli([]) == 1                                    # no terminal, no --yes: not asking
    assert "--yes" in capsys.readouterr().out and repo.head() != new
    assert su.cli(["--yes"]) == 0
    assert repo.head() == new and "Updated to" in capsys.readouterr().out


# ------------------------------------------------------------------------------------------------- the real restart
def _fill(tree):
    """The real program, as a repository of its own."""
    shutil.copytree(os.path.join(REPO, "celeris"), os.path.join(tree, "celeris"), ignore=shutil.ignore_patterns("__pycache__"))
    shutil.copy(os.path.join(REPO, "pyproject.toml"), tree)


NEW_ROUTE = '''    @r.get("/added-by-the-update")
    def added():
        return dict(yes=True)

    return r
'''


def _push_new_route(repo):
    p = os.path.join(repo.up, "celeris", "selfupdate_api.py")
    with open(p, encoding="utf-8") as f:
        text = f.read()
    assert "    return r\n" in text
    return repo.push("celeris/selfupdate_api.py", text.replace("    return r\n", NEW_ROUTE), "A new route")


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Web:
    def __init__(self, port, headers=None):
        self.base, self.headers = f"http://127.0.0.1:{port}", headers or {}

    def get(self, path):
        with urllib.request.urlopen(urllib.request.Request(self.base + path, headers=self.headers), timeout=HANG_S) as r:
            return json.load(r)

    def post(self, path, body=None, headers=None):
        rq = urllib.request.Request(self.base + path, data=json.dumps(body or {}).encode(), method="POST",
                                    headers={"Content-Type": "application/json", "X-Celeris-Update": "1", **self.headers, **(headers or {})})
        with urllib.request.urlopen(rq, timeout=120) as r:
            return json.load(r)

    def wait_up(self, s=HANG_S):
        t0 = time.time()
        while time.time() - t0 < s:
            try:
                return self.get("/api/project/update")
            except (OSError, urllib.error.URLError):
                time.sleep(0.25)
        raise AssertionError("the dashboard did not answer")


def _wait(cond, s=60.0):
    t0 = time.time()
    while time.time() - t0 < s:
        if cond():
            return True
        time.sleep(0.1)
    return False


def _cmdline(pid):
    with open(f"/proc/{pid}/cmdline", "rb") as f:
        return f.read().split(b"\0")


def _fds(pid):
    out = []
    for fd in os.listdir(f"/proc/{pid}/fd"):
        try:
            out.append(os.readlink(f"/proc/{pid}/fd/{fd}"))
        except OSError:
            pass
    return out


def _proc_state(pid):
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as f:
            s = f.read()
        return s[s.rindex(")") + 2]
    except OSError:
        return None


def _update_and_wait(web, boot, s=2 * HANG_S):     # (the update: remote, fetch, pull, code checks, restart -
                                                    # 240 s ran out on a 4-core runner)
    web.post("/api/project/update/run", dict(confirm=True), headers={"X-Celeris-Update": "1"})
    t0 = time.time()
    while time.time() - t0 < s:
        try:
            d = web.get("/api/project/update")
            assert d["progress"]["phase"] != "failed", d["progress"]["error"]
            if d["boot"] != boot:
                return d
        except (OSError, urllib.error.URLError):
            pass
        time.sleep(0.5)
    raise AssertionError("did not come back")


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="exec + /proc: Linux")
def test_real_restart_with_a_running_job_in_the_ledger(tmp_path, monkeypatch):
    """Everything at once: password file, workdir, project; a job holding a GPU slot goes on through the update's exec and stays
    known; the dashboard keeps its pid and command line, holds no slot, runs the new code; a queued job then uses it; the old job's
    end is seen (no zombie reading as alive); the session cookie still works."""
    from celeris import gpulock, scheduler  # noqa: F401
    from celeris.project import Project
    repo = Repo(tmp_path, fill=_fill)
    head0 = repo.head()
    smi = tmp_path / "smi.json"
    gpus = [{"index": i, "uuid": f"GPU-{i}aaaaaaa-0000", "name": f"Fake {i}", "memory.used": 500, "memory.free": 15500, "memory.total": 16000,
             "utilization.gpu": 0, "temperature.gpu": 40, "power.draw": 10, "power.limit": 100} for i in range(2)]
    smi.write_text(json.dumps(dict(gpus=gpus, apps=[])), encoding="utf-8")
    locks = str(tmp_path / "locks")
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CELERIS", "GIT_"))}
    env["CELERIS_ACCEPT_LICENSE"] = "1"         # (a dashboard asks for the licence terms at every start: terms.py)
    env.update(PYTHONPATH=repo.clone, PATH=FAKE + os.pathsep + os.environ["PATH"], FAKE_SMI_FILE=str(smi), FAKE_JOB_PYTHON=sys.executable,
               CELERIS_GPU_LOCKS=locks, CELERIS_QUEUE_GPUS="0,1", CELERIS_UPDATE_CHECK="off", CELERIS_LANES=str(tmp_path / "lanes.yaml"),
               CUDA_VISIBLE_DEVICES="", CELERIS_CONFIG_DIR=str(tmp_path / "config"), CELERIS_PROJECTS=str(tmp_path / "config" / "projects.json"),
               CELERIS_CACHE_DIR=str(tmp_path / "cache"))
    prj = Project(str(tmp_path / "proj"))
    job = prj.new_job("Refine3D", dict(sleep_s=1000, gpus="0"), [], "")
    prj.set_status(job, "queued", {})
    pwfile = tmp_path / "pw.txt"
    pwfile.write_text("sesame\n", encoding="utf-8")
    port = _free_port()
    wd = str(tmp_path / "webdir")
    log = open(tmp_path / "dash.log", "ab")
    dash = subprocess.Popen([sys.executable, "-u", os.path.join(FAKE, "dashboard.py"), "--host", "127.0.0.1", "--port", str(port), "--workdir", wd, "--project", prj.root,
                             "--password-file", str(pwfile)], env=env, cwd=str(tmp_path), stdout=log, stderr=log)
    monkeypatch.setenv("CELERIS_GPU_LOCKS", locks)
    monkeypatch.setenv("PATH", env["PATH"])
    monkeypatch.setenv("FAKE_SMI_FILE", str(smi))
    gpulock._table.clear()
    gpulock._checked.clear()
    pid_job = None
    try:
        web = Web(port, {"X-Celeris-Password": "sesame"})
        d0 = web.wait_up()
        assert d0["version"]["commit"] == head0 and not d0["no_button"]
        rq = urllib.request.Request(f"http://127.0.0.1:{port}/login", data=b"password=sesame&next=/project", method="POST",
                                    headers={"X-Celeris-Client": "test"})
        opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
        opener.open(rq, timeout=HANG_S)
        assert _wait(lambda: os.path.exists(os.path.join(prj.job(job.id).path, "job_env.json")), HANG_S), open(tmp_path / "dash.log", encoding="utf-8").read()[-2000:]
        pid_job = int(prj.job(job.id).params["run_pid"])
        assert _proc_state(pid_job) in ("S", "R")
        holders = gpulock.ledger().snapshot()["gpus"][0]["holders"]
        assert [h["pid"] for h in holders] == [pid_job]
        cmd0 = _cmdline(dash.pid)

        new = _push_new_route(repo)
        with pytest.raises(urllib.error.HTTPError):
            web.get("/api/project/update/added-by-the-update")
        web.post("/api/project/session", dict(stage="class2d", state="running"), headers={"X-Celeris-Project": prj.root})
        web.post("/api/project/update/check")
        d = web.get("/api/project/update?detail=1")
        assert d["notice"]["kind"] == "update" and d["notice"]["behind"] == 1 and d["notice"]["newest"]["subject"] == "A new route"
        assert d["refusals"] == [] and d["blocks"] == []
        assert any("1 job is running" in x and job.name in x for x in d["notes"]), d["notes"]
        assert any("Live session" in x for x in d["notes"]), d["notes"]

        d = _update_and_wait(web, d["boot"])

        def ticked():
            with open(os.path.join(prj.root, "live.json"), encoding="utf-8") as f:
                return json.load(f).get("ticked") or 0
        assert _wait(lambda: ticked() > d["boot"], HANG_S), "the live session did not tick after the restart"

        assert dash.poll() is None and d["version"]["commit"] == new and repo.head() == new              # the same process object: exec
        assert d["restarted"]["from_commit"] == head0 and d["restarted"]["to_commit"] == new
        assert web.get("/api/project/update/added-by-the-update") == dict(yes=True)                      # reloaded code
        assert _cmdline(dash.pid)[1:] == cmd0[1:]                                                        # argv, so password file, workdir, project, port
        assert os.path.isabs(_cmdline(dash.pid)[0].decode())
        assert b"\0" not in pwfile.read_bytes() and web.wait_up()
        with opener.open(f"http://127.0.0.1:{port}/api/project/update", timeout=HANG_S) as r:              # the login still holds
            assert r.status == 200
        no = urllib.request.Request(f"http://127.0.0.1:{port}/api/project/update")
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(no, timeout=HANG_S)
        assert e.value.code == 401                                                                       # and the password still applies
        assert web.get("/api/project/queue")["n_gpus"] == 2                                              # (the project is open)

        assert _proc_state(pid_job) in ("S", "R")                                                        # the job goes on
        assert prj.job(job.id).status == "running"
        assert [h["pid"] for h in gpulock.ledger().snapshot()["gpus"][0]["holders"]] == [pid_job]
        fds = _fds(dash.pid)                                                                             # no slot of the dashboard's, no second copy
        assert not [x for x in fds if "/gpus/" in x and "slot-" in x], fds

        after = prj.new_job("Sharpen", dict(sleep_s=0, gpus="1"), [], "")                                # a job queued now: new code
        prj.set_status(after, "queued", {})
        assert _wait(lambda: prj.job(after.id).status == "finished", HANG_S), open(tmp_path / "dash.log", encoding="utf-8").read()[-2000:]
        with open(os.path.join(prj.job(after.id).path, "job.json"), encoding="utf-8") as f:
            assert new[:7] in json.load(f)["celeris"]

        os.killpg(pid_job, signal.SIGKILL)                                                               # a job's end after the exec
        assert _wait(lambda: _proc_state(pid_job) is None, HANG_S), f"zombie? {_proc_state(pid_job)}"
        assert _wait(lambda: prj.job(job.id).status == "failed", HANG_S)
        assert _wait(lambda: not gpulock.ledger().snapshot()["gpus"][0]["holders"], HANG_S)
    finally:
        if pid_job:
            try:
                os.killpg(pid_job, signal.SIGKILL)
            except OSError:
                pass
        dash.terminate()
        try:
            dash.wait(20)
        except subprocess.TimeoutExpired:
            dash.kill()
            dash.wait()
        log.close()
        gpulock._table.clear()


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="exec + /proc: Linux")
def test_real_restart_as_python_m_celeris_webapp(tmp_path):
    """A checkout run by path: PYTHONPATH=<checkout> python -m celeris.webapp; and a second update on top of the first."""
    repo = Repo(tmp_path, fill=_fill)
    port = _free_port()
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CELERIS", "GIT_"))}
    env["CELERIS_ACCEPT_LICENSE"] = "1"         # (a dashboard asks for the licence terms at every start: terms.py)
    env.update(PYTHONPATH=repo.clone, CELERIS_GPU_LOCKS="off", CELERIS_DEVICE="cpu", CELERIS_UPDATE_CHECK="off", CELERIS_LANES=str(tmp_path / "lanes.yaml"),
               CELERIS_CONFIG_DIR=str(tmp_path / "config"), CELERIS_PROJECTS=str(tmp_path / "config" / "projects.json"),  # never the user's
               CELERIS_CACHE_DIR=str(tmp_path / "cache"), CELERIS_WEB_NO_PASSWORD="1")         # (the password across a restart: tests/test_web_password.py)
    log = open(tmp_path / "dash.log", "ab")
    dash = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--workdir", str(tmp_path / "w")], env=env, cwd=str(tmp_path), stdout=log, stderr=log)
    try:
        web = Web(port)
        d = web.wait_up()
        assert d["install"]["how"] == "pythonpath" and not d["no_button"]
        cmd0 = _cmdline(dash.pid)
        new = _push_new_route(repo)
        web.post("/api/project/update/check")
        d = _update_and_wait(web, web.get("/api/project/update")["boot"])
        assert d["version"]["commit"] == new and web.get("/api/project/update/added-by-the-update") == dict(yes=True)
        assert _cmdline(dash.pid)[1:] == cmd0[1:] and dash.poll() is None
        # a commit that does not load: refused, the dashboard stays
        bad = repo.push("celeris/webapp.py", "this is not python\n", "broken")
        web.post("/api/project/update/check")
        web.post("/api/project/update/run", dict(confirm=True), headers={"X-Celeris-Update": "1"})
        # (the update may take each of its own time-outs before it says "failed": origin asked and fetched, the pull, the
        # broken commit's load check twice and the put-back commit's once - a 180 s wait, below them, ran out in a loaded
        # CPU shard of our cluster with no phase to say where)
        last = {}
        limit = su.T_REMOTE + su.T_FETCH + su.T_PULL + 3 * su.T_VERIFY + su.VERIFY_AGAIN_S + 60
        assert _wait(lambda: last.update(web.get("/api/project/update")["progress"]) or last.get("phase") == "failed",
                     limit), last
        d = web.get("/api/project/update")
        assert "does not load" in d["progress"]["error"] and "NameError" in d["progress"]["error"]        # (Python's own words)
        assert "put back" in d["progress"]["error"] and d["paused"] is None                               # taken back, it loads
        assert d["version"]["commit"] == new and d["head"] == new and repo.head() == new and not d["restart_needed"] and dash.poll() is None
        assert bad != new
    finally:
        dash.terminate()
        try:
            dash.wait(20)
        except subprocess.TimeoutExpired:
            dash.kill()
            dash.wait()
        log.close()


# ------------------------------------------------------------------------------------------------- automatic updates (opt-in)
def test_auto_setting_off_by_default_env_over_lanes_yaml(repo, monkeypatch):
    assert su.auto_setting() == (False, "")
    su.save_auto_setting(True)
    assert su.auto_setting() == (True, "setting")
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "off")         # one dashboard's environment wins over the user's file
    assert su.auto_setting() == (False, "env")
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "")
    assert su.auto_setting() == (False, "env")
    su.save_auto_setting(False)
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "1")
    assert su.auto_setting() == (True, "env")
    assert su.auto_every_s() == 3600.0 and su.auto_notice_s() == 24 * 3600.0
    monkeypatch.setenv("CELERIS_UPDATE_EVERY_S", "120")
    monkeypatch.setenv("CELERIS_UPDATE_AUTO_WAIT_H", "2")
    assert su.auto_every_s() == 120.0 and su.auto_notice_s() == 7200.0
    monkeypatch.setenv("CELERIS_UPDATE_EVERY_S", "soon")
    assert su.auto_every_s() == 3600.0


def _auto(w, monkeypatch, **kw):
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "on")
    logged = []
    u = _updates(w, log=logged.append, **kw)
    u.logged = logged
    u.check_now()
    return u


def test_auto_off_never_updates(flow):
    repo, done, w = flow
    before = repo.head()
    repo.push()
    u = _updates(w)
    u.check_now()
    assert u.auto_tick() == "off" and repo.head() == before and not done and u.payload()["auto"]["on"] is False


def test_auto_applies_an_update_when_idle_by_the_buttons_path(flow, monkeypatch):
    repo, done, w = flow
    new = repo.push()
    u = _auto(w, monkeypatch, busy=lambda: [])
    old = u.running["commit"]
    assert u.auto_tick() == "applying"
    _finish(u)
    assert repo.head() == new and len(done) == 1 and done[0]["auto"] is True
    assert done[0]["from_commit"] == old and done[0]["to_commit"] == new and u.released == [1]
    assert any("updating automatically" in x for x in u.logged) and any("updated automatically" in x for x in u.logged)


def test_auto_nothing_new_is_idle(flow, monkeypatch):
    repo, done, w = flow
    u = _auto(w, monkeypatch, busy=lambda: [])
    assert u.auto_tick() == "idle" and not done and u.logged == []


def test_auto_waits_for_running_jobs_and_says_so_after_hours(flow, monkeypatch):
    """Busy (a job running, a Live session, a request): no pull, the next tick looks again; after CELERIS_UPDATE_AUTO_WAIT_H the
    header says it waits - never forced; idle again: it updates."""
    repo, done, w = flow
    before = repo.head()
    new = repo.push()
    busy = ["1 job running (005_refine3d)"]
    u = _auto(w, monkeypatch, busy=lambda: list(busy))
    assert u.auto_tick() == "waiting" and u.auto_tick() == "waiting"
    assert repo.head() == before and not done and u.released == []          # (the queue was never held)
    assert sum("waits" in x for x in u.logged) == 1                          # once, not every tick
    assert u.payload()["notice"]["kind"] == "update"                         # (not long yet)
    u.auto["since"] -= 25 * 3600
    n = u.payload()["notice"]
    assert n["kind"] == "auto_wait" and "005_refine3d" in n["text"] and n["target"] == new
    assert u.auto_tick() == "waiting" and repo.head() == before and not done
    assert any("not forced" in x for x in u.logged)
    busy.clear()
    assert u.auto_tick() == "applying"
    _finish(u)
    assert repo.head() == new and len(done) == 1


def test_auto_looks_again_once_the_queue_is_held(flow, monkeypatch):
    """A job started between the look and the queue's pause: no pull, the queue goes on, it waits."""
    repo, done, w = flow
    before = repo.head()
    repo.push()
    calls = []

    def busy():
        calls.append(1)
        return [] if len(calls) == 1 else ["1 job running (007_class2d)"]
    u = _auto(w, monkeypatch, busy=busy)
    assert u.auto_tick() == "applying"
    _finish(u)
    assert repo.head() == before and not done and u.released == [1] and u.auto["state"] == "waiting"
    assert u.progress["phase"] == "idle"


def test_auto_refused_is_shown_and_logged_never_forced(flow, monkeypatch):
    repo, done, w = flow
    repo.push()
    with open(os.path.join(repo.clone, "pyproject.toml"), "a", encoding="utf-8") as f:
        f.write("# edited\n")
    before = repo.head()
    u = _auto(w, monkeypatch, busy=lambda: [])
    assert u.auto_tick() == "refused" and u.auto_tick() == "refused"
    assert repo.head() == before and not done and u.released == []
    n = u.payload()["notice"]
    assert n["kind"] == "auto_refused" and "Local changes" in n["text"]
    assert sum("refused" in x for x in u.logged) == 1


def test_auto_blocks_of_the_restart_wait_too(flow, monkeypatch):
    repo, done, w = flow
    repo.push()
    u = _auto(w, monkeypatch, context=lambda: dict(blocks=["a 2D run is inside the dashboard"], notes=[]))
    assert u.auto_tick() == "waiting" and not done and "2D run" in u.auto["reasons"][0]


def test_auto_a_broken_commit_is_not_tried_again_until_a_newer_one(flow, monkeypatch):
    repo, done, w = flow
    before = repo.head()
    bad = repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    verify = _imports(repo)
    tries = []

    def counted():
        tries.append(1)
        return verify()
    monkeypatch.setattr(su, "verify_code", counted)
    u = _auto(w, monkeypatch, busy=lambda: [])
    assert u.auto_tick() == "applying"
    p = _finish(u)
    assert p["phase"] == "failed" and repo.head() == before and not done and u.auto["state"] == "broken" and u.auto["target"] == bad
    n_tries = len(tries)
    u.check_now()
    assert u.auto_tick() == "broken" and u.auto_tick() == "broken" and len(tries) == n_tries and repo.head() == before
    assert u.payload()["notice"]["kind"] == "auto_broken"
    v = _auto(w, monkeypatch, busy=lambda: [])                # kept over a restart of the dashboard
    assert v.auto_tick() == "broken" and len(tries) == n_tries
    good = repo.push("celeris/__init__.py", "", "fixed")      # a newer commit: tried
    v.check_now()
    assert v.auto_tick() == "applying"
    _finish(v)
    assert repo.head() == good and len(done) == 1 and done[0]["auto"] is True


def test_auto_a_failed_pull_is_tried_again(flow, monkeypatch):
    repo, done, w = flow
    repo.push()
    u = _auto(w, monkeypatch, busy=lambda: [])
    monkeypatch.setattr(su, "pull", lambda inst: (False, "fatal: could not read from remote"))
    assert u.auto_tick() == "applying"
    _finish(u)
    assert u.auto["state"] == "failed" and "could not read" in u.auto["text"] and not done
    monkeypatch.undo()
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "on")
    monkeypatch.setattr(su, "package_root", lambda: repo.clone)
    monkeypatch.setattr(su, "restart", lambda state: done.append(state))
    monkeypatch.setattr(su, "verify_code", lambda: (True, ""))
    assert u.auto_tick() == "applying"
    _finish(u)
    assert len(done) == 1


def test_auto_needs_no_request_but_its_switch_is_guarded(flow, monkeypatch):
    """No password on the network: no button (a request could start it), but the automatic update is no request; its switch on
    the page is refused there, and refused wherever CELERIS_UPDATE_AUTO decides."""
    from fastapi.testclient import TestClient

    from celeris import webapp
    repo, done, w = flow
    i = su.install(repo.clone)
    u = su.Updates(w, password=False, host="0.0.0.0", served=True)
    assert u.button_refused(i) and u.button_refused(i, auto=True) == ""
    from fastapi import FastAPI

    from celeris.selfupdate_api import router
    bare = FastAPI()                                          # (the dashboard itself serves such a network little else)
    bare.include_router(router(u))
    H = {"X-Celeris-Update": "1"}
    r = TestClient(bare).post("/api/project/update/setting", json={"auto": True}, headers=H)
    assert r.status_code == 409 and "without a password" in r.json()["detail"] and su.auto_setting() == (False, "")
    c = TestClient(webapp.create(w))
    d = c.post("/api/project/update/setting", json={"auto": True}, headers=H).json()
    assert d["auto"]["on"] and d["auto"]["by"] == "setting" and su.check_setting()[0]
    d = c.post("/api/project/update/setting", json={"auto": False}, headers=H).json()
    assert not d["auto"]["on"]
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "on")
    assert c.post("/api/project/update/setting", json={"auto": False}, headers=H).status_code == 409
    assert su.auto_setting() == (True, "env")


def test_auto_busy_hook_counts_this_projects_jobs_and_nodes_on_this_checkout(flow, tmp_path, monkeypatch):
    """The dashboard's busy hook: a job of its project running here, a cluster job whose node imported this same checkout (or
    did not say which), a running Live session; not a queued job, a pending cluster job, or a node running another copy."""
    from fastapi.testclient import TestClient

    from celeris import webapp
    from celeris.project import Project
    repo, done, w = flow
    monkeypatch.setenv("CELERIS_UPDATE_AUTO", "on")
    prj = Project(str(tmp_path / "proj"))

    def job(status, **params):
        j = prj.new_job("Sharpen", params, [], "")
        prj.set_status(j, status, {})
        return j

    def started(j, **rec):
        d = os.path.join(prj.job(j.id).path, "cluster")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, "started.json"), "w", encoding="utf-8") as f:
            json.dump(dict(host="node1", time=time.time(), **rec), f)
    job("queued")
    job("finished")
    api = TestClient(webapp.create(w, project_dir=prj.root))

    def busy():
        return api.get("/api/project/update?detail=1").json()["auto"]["busy_now"]
    assert busy() == []
    c = job("running", run_device="cluster", cluster_submitted=time.time())       # pending: no started.json yet
    assert busy() == []
    started(c, celeris_root=str(tmp_path / "another_copy"))
    assert busy() == []
    started(c, celeris_root=repo.clone)
    assert len(busy()) == 1 and "cluster job" in busy()[0] and c.name in busy()[0]
    started(c)                                                                     # an older node runner: not known
    assert len(busy()) == 1 and c.name in busy()[0]
    prj.set_status(prj.job(c.id), "finished", {})
    runner = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        r = job("running")
        prj.set_status(r, "running", {}, pid=runner.pid)
        b = busy()
        assert len(b) == 1 and "1 job running" in b[0] and r.name in b[0]
        with open(os.path.join(prj.root, "live.json"), "w", encoding="utf-8") as f:
            json.dump(dict(stages=dict(class2d=dict(state="running"))), f)
        assert any("Live session" in x for x in busy())
    finally:
        runner.kill()
        runner.wait()
    os.remove(os.path.join(prj.root, "live.json"))
    assert busy() == []


def test_node_runner_records_its_code_folder(tmp_path):
    """cluster.run_node's started.json names the folder the node imported Celeris from (the busy hook's evidence)."""
    import inspect

    from celeris import cluster
    assert "celeris_root=" in inspect.getsource(cluster.run_node)


# ------------------------------------------------------------------------------------------------- releases as single commits
def test_a_release_added_on_top_fast_forwards(repo):
    """The public repository as one commit per release: each release a new commit on top of the one before (its parent) is an
    ordinary fast-forward."""
    first = repo.head()
    g(repo.up, "checkout", "-q", "--orphan", "release")          # (a squash: the tree of the next release, one commit)
    write(os.path.join(repo.up, "celeris", "new.py"), "x = 1\n")
    g(repo.up, "add", "-A")
    tree = g(repo.up, "write-tree")
    rel = g(repo.up, "commit-tree", tree, "-p", first, "-m", "Release 0.3")
    g(repo.up, "push", "-q", "origin", f"{rel}:refs/heads/main")
    r = su.check(inst(repo))
    assert r["state"] == "behind" and r["behind"] == 1 and not r.get("unrelated") and su.refusals(inst(repo), r) == []
    assert su.pull(inst(repo))[0] and repo.head() == rel


def test_a_release_force_pushed_as_a_new_squash_is_refused_with_words(repo):
    """A release force-pushed as a new single commit with no parent: origin's branch no longer contains this commit, so no
    fast-forward reaches it; the check says diverged + unrelated and the update is refused with what to do by hand."""
    before = repo.head()
    g(repo.up, "checkout", "-q", "--orphan", "squashed")
    write(os.path.join(repo.up, "celeris", "new.py"), "x = 1\n")
    g(repo.up, "add", "-A")
    g(repo.up, "commit", "-q", "-m", "Release 0.3 (squashed)")
    g(repo.up, "push", "-q", "-f", "origin", "squashed:main")
    r = su.check(inst(repo))
    assert r["state"] == "diverged" and r["unrelated"] and r["ahead"] == 1 and r["behind"] == 1
    no = su.refusals(inst(repo), r)
    assert len(no) == 1 and "replaced by a history" in no[0] and "reset --hard origin/main" in no[0]
    ok, text = su.pull(inst(repo))
    assert not ok and repo.head() == before                     # (git itself refuses it too)


# ------------------------------------------------------------------------------------------------- the served check, the page
def test_verify_serves_the_page_and_checks_its_scripts(tmp_path, monkeypatch):
    """verify_code builds and serves the dashboard of the code on disk and reads its pages: the code here passes; a dash.js that
    does not parse fails (node --check), and so does a _rescue.py that does not compile (the next update's guard)."""
    tree = tmp_path / "tree"
    _fill(str(tree))
    write(str(tmp_path / "other" / "celeris" / "__init__.py"), BAD_INIT)    # (another celeris on PYTHONPATH: the install's comes first)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path / "other"))
    monkeypatch.setenv("CELERIS_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(su, "package_root", lambda: str(tree))
    monkeypatch.setattr(su, "VERIFY_AGAIN_S", 0.0)
    monkeypatch.setattr(su, "T_VERIFY", HANG_S)     # (a hang guard here: each check serves the dashboard of the code and
    #                                                 reads its pages - 180 s ran out twice on a 4-core runner)
    write(str(tmp_path / "here" / "celeris" / "__init__.py"), BAD_INIT)     # (a celeris folder where the dashboard was started:
    monkeypatch.chdir(tmp_path / "here")                                    # not what is checked)
    ok, text = su.verify_code()
    assert ok, text
    assert not (tree / "celeris" / "__pycache__").exists()     # (compiled from the sources, into the check's own folder)
    if shutil.which("node"):
        with open(tree / "celeris" / "web" / "dash.js", "a", encoding="utf-8") as f:
            f.write("\nfunction (\n")
        ok, text = su.verify_code()
        assert not ok and "/web/dash.js does not parse" in text, text
        shutil.copy(os.path.join(REPO, "celeris", "web", "dash.js"), tree / "celeris" / "web" / "dash.js")
    with open(tree / "celeris" / "_rescue.py", "a", encoding="utf-8") as f:
        f.write("\ndef broken(:\n")
    ok, text = su.verify_code()
    assert not ok and "_rescue.py" in text and "SyntaxError" in text, text   # (selfupdate imports it: the dashboard itself fails)
    shutil.copy(os.path.join(REPO, "celeris", "_rescue.py"), tree / "celeris" / "_rescue.py")
    open(tree / "celeris" / "audit.py", "w").close()          # (read while git still wrote it, as seen on Windows)
    ok, text = su.verify_code()
    assert not ok and "celeris.audit loaded with nothing in it" in text and "checked twice" in text, text
    assert not os.listdir(tmp_path / "cache" / "update-verify")                   # (its folder removed)


def test_posts_need_the_header_and_check_now_is_rate_limited(client, monkeypatch):
    c, repo, done = client
    calls = []
    real = su.check
    monkeypatch.setattr(su, "check", lambda *a, **kw: (calls.append(1), real(*a, **kw))[1])
    for path, body in (("/check", {}), ("/setting", {"check": False}), ("/run", {"confirm": True})):
        assert c.post("/api/project/update" + path, json=body).status_code == 400, path    # a cross-site form cannot send it
    h = {"X-Celeris-Update": "1"}
    assert c.post("/api/project/update/check", json={}, headers=h).status_code == 200
    assert c.post("/api/project/update/check", json={}, headers=h).status_code == 200
    assert len(calls) == 1                                    # the second click: the first click's answer
    monkeypatch.setenv("CELERIS_UPDATE_MIN_CHECK_S", "0.001")
    time.sleep(0.01)
    assert c.post("/api/project/update/check", json={}, headers=h).status_code == 200 and len(calls) == 2


def test_git_words_never_show_url_credentials(repo):
    g(repo.clone, "remote", "set-url", "origin", "http://someone:s3cret-token@127.0.0.1:9/nothing.git")
    r = su.check(inst(repo))
    assert r["state"] == "offline" and "s3cret" not in json.dumps(r)
    assert su.scrub("fatal: unable to access 'https://u:tok@github.com/x/y/'") == "fatal: unable to access 'https://github.com/x/y/'"


def test_update_js_needs_no_other_script():
    import re
    with open(os.path.join(REPO, "celeris", "web", "update.js"), encoding="utf-8") as f:
        js = f.read()
    body = re.sub(r"//.*", "", js)
    for name in ("api", "esc", "$", "$$", "toast", "PROJECT", "taskAnswer"):  # dash.js's globals
        assert not re.search(rf"(?<![\w.$]){re.escape(name)}\(", body), name
    assert js.count("'X-Celeris-Update': '1'") == 2 and "'.top .proj'" in js and "float" in js and "n.kind === 'failed'" in js
    with open(os.path.join(REPO, "celeris", "web", "project.html"), encoding="utf-8") as f:
        page = f.read()
    assert page.index('src="/web/update.js"') < min(page.index(f'src="/web/{n}"') for n in ("dash.js", "ask.js", "plots.js"))
    if shutil.which("node"):
        assert subprocess.run(["node", "--check", os.path.join(REPO, "celeris", "web", "update.js")]).returncode == 0


# ------------------------------------------------------------------------------------------------- the history, the rescue script
def test_failed_updates_are_in_the_history_and_the_header(flow, monkeypatch):
    """An update taken back before the restart is recorded (rolled_back) and the header says so until origin offers another
    commit; one the guard put back after the restart likewise (put_back). The payload names the rescue script."""
    repo, done, w = flow
    before = repo.head()
    bad = repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    monkeypatch.setattr(su, "verify_code", _imports(repo))
    u = _updates(w)
    assert u.begin()[0]
    _finish(u)
    d = u.payload(detail=True)
    assert d["rescue"] == os.path.join(repo.clone, "celeris", "_rescue.py") and d["history"][-1]["result"] == "rolled_back"
    n = d["notice"]
    assert n["kind"] == "failed" and n["result"] == "rolled_back" and n["to"] == bad and n["back"] == before
    assert "a_module_that_is_not_there" in n["text"] and n["key"].startswith("failed:")
    fix = repo.push("celeris/__init__.py", "", "the fix")
    u.check_now()
    n = u.payload()["notice"]
    assert n["kind"] == "update" and n["key"] == fix                   # (a fix to take: that notice instead)
    _rescue.record(repo.clone, by="guard", **{"from": before, "to": fix}, result="put_back",
                   words="The dashboard did not start on it: the dashboard process ended.")
    n = u.payload()["notice"]
    assert n["kind"] == "failed" and n["result"] == "put_back" and "did not start" in n["text"]


def test_a_restart_records_its_entry_and_starts_a_guard(flow, monkeypatch):
    """Before the exec: an entry "restarting" with the command line, and the guard started for this pid and port with the
    commit to go back to; its marker and the entry go into the restart's state. A guard that cannot start stops the restart."""
    repo, done, w = flow
    before = repo.head()
    new = repo.push()
    started = []
    monkeypatch.setattr(su, "start_guard", lambda *a: (started.append(a), (True, "/x/started-1.json"))[1])
    monkeypatch.setattr(su, "uses_exec", lambda: True)
    u = _updates(w)
    u.port = 8941
    assert u.begin()[0]
    _finish(u)
    assert len(done) == 1 and done[0]["guard_marker"] == "/x/started-1.json"
    e = _rescue.read_history(repo.clone)["entries"][-1]
    assert e["result"] == "restarting" and e["from"] == before and e["to"] == new and e["port"] == 8941 and e["argv"]
    assert done[0]["entry"] == e["id"]
    inst_, old, to, port = started[0][:4]
    assert old == before and to == new and port == 8941 and started[0][7] == dict(project="/p")
    g(repo.clone, "reset", "-q", "--hard", before)              # again, with a guard that does not start
    monkeypatch.setattr(su, "start_guard", lambda *a: (False, "the guard did not start (exit code 1)"))
    done.clear()
    u = _updates(w)
    u.port = 8941
    assert u.begin()[0]
    p = _finish(u)
    assert not done and p["phase"] == "failed" and "guard" in p["error"] and repo.head() == before
    assert [x["result"] for x in _rescue.read_history(repo.clone)["entries"][-2:]] == ["not_restarted", "rolled_back"]


def _with_rescue(tree):
    for n in ("__init__", "webapp", "scheduler"):               # (what the rescue's import check loads)
        write(os.path.join(tree, "celeris", f"{n}.py"), "")
    write(os.path.join(tree, "pyproject.toml"), PYPROJECT)
    shutil.copy(RESCUE, os.path.join(tree, "celeris", "_rescue.py"))
    shutil.copy(os.path.join(REPO, "celeris", "siteconfig.py"), os.path.join(tree, "celeris", "siteconfig.py"))   # (beside it, as installed)


def _rescue_cli(repo, *args, cwd=None):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("GIT_", "PYTHONPATH"))}
    return subprocess.run([sys.executable, "-I", os.path.join(repo.clone, "celeris", "_rescue.py"), *args], capture_output=True, text=True,
                          env=env, cwd=cwd or str(repo.clone), timeout=300)


def test_rescue_status_back_latest_when_the_package_does_not_import(tmp_path, monkeypatch):
    """python celeris/_rescue.py (no import of the package): status shows the checkout, the history and the way back; back
    refuses local changes, then puts the checkout back to the last commit a dashboard started on and says how to start it again;
    back to a commit that is not there refuses; latest pulls origin's fix."""
    monkeypatch.setenv("CELERIS_LANES", str(tmp_path / "lanes.yaml"))
    repo = Repo(tmp_path, fill=_with_rescue)
    good = repo.head()
    _rescue.mark_good(repo.clone, good)
    bad = repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    fix = repo.push("celeris/__init__.py", "", "the fix")
    g(repo.clone, "fetch", "-q", "origin")
    g(repo.clone, "merge", "-q", "--ff-only", bad)               # (as a pull by hand)
    _rescue.record(repo.clone, by="cli", **{"from": good, "to": bad}, result="updated", argv=["celeris-web", "--port", "8941"], cwd="/x")
    r = _rescue_cli(repo)
    assert r.returncode == 0, r.stderr
    assert f"at {bad[:7]}" in r.stdout and "a deliberate import error" in r.stdout and f"back to {good[:7]}" in r.stdout
    assert f"{good[:7]} -> {bad[:7]}" in r.stdout and "does not import" in r.stdout and "a_module_that_is_not_there" in r.stdout
    r = _rescue_cli(repo, "status", cwd=str(tmp_path))          # from anywhere, by its own path
    assert r.returncode == 0 and f"at {bad[:7]}" in r.stdout
    write(os.path.join(repo.clone, "celeris", "__init__.py"), "# edited by hand\n")
    r = _rescue_cli(repo, "back")
    assert r.returncode == 1 and "Local changes" in r.stdout and repo.head() == bad       # (refuses rather than touch a change)
    g(repo.clone, "checkout", "-q", "celeris/__init__.py")
    r = _rescue_cli(repo, "back")
    assert r.returncode == 0 and f"put back to {good[:7]}" in r.stdout and repo.head() == good, r.stdout + r.stderr
    assert "celeris-web --port 8941" in r.stdout and "in /x" in r.stdout                  # how to start it again
    r = _rescue_cli(repo, "back", "f" * 40)
    assert r.returncode == 1 and repo.head() == good
    g(repo.clone, "merge", "-q", "--ff-only", bad)               # (at the commit that does not import again: latest from there)
    imp = subprocess.run([sys.executable, "-I", "-c", f"import sys; sys.path.insert(0, {repo.clone!r}); import celeris"],
                         capture_output=True, text=True, timeout=120)
    assert imp.returncode != 0 and "a_module_that_is_not_there" in imp.stderr
    r = _rescue_cli(repo, "latest")
    assert r.returncode == 0 and repo.head() == fix and "imports the code on disk" in r.stdout, r.stdout + r.stderr
    assert [e["result"] for e in _rescue.read_history(repo.clone)["entries"]] == ["updated", "refused", "back", "pulled"]


def test_take_back_follows_the_rollback_rules(repo):
    before = repo.head()
    new = repo.push()
    g(repo.clone, "pull", "-q", "--ff-only", "origin", "main")
    assert not _rescue.take_back(repo.clone, "other", new, before)[0] and repo.head() == new
    ok, why = _rescue.take_back(repo.clone, "main", "c" * 40, before)
    assert not ok and "moved since the update" in why and repo.head() == new
    ok, why = _rescue.take_back(repo.clone, "main", new, before)
    assert ok and repo.head() == before


# ------------------------------------------------------------------------------------------------- the guard, for real
MAIN = "def main(argv=None):\n"
CRASH = MAIN + "    raise SystemExit('a deliberate crash at start-up')\n"
HANG = MAIN + "    import time as _t\n    _t.sleep(100000)\n"


def _push_fault(repo, kind, msg):
    """One commit: webapp.py as in this checkout, with a crash or a hang at the start of main() (which verify_code does not run),
    or as it is ("none": the fix)."""
    text = open(os.path.join(REPO, "celeris", "webapp.py"), encoding="utf-8").read()
    assert text.count(MAIN) == 1
    if kind != "none":
        text = text.replace(MAIN, CRASH if kind == "crash" else HANG)
    return repo.push("celeris/webapp.py", text, msg)


def _kill(pid):
    """By pid only: the processes this test started (the dashboard, a relaunch the guard made)."""
    try:
        os.kill(int(pid), signal.SIGTERM)
    except (OSError, TypeError, ValueError):
        return
    t0 = time.time()
    while time.time() - t0 < 15 and _rescue.alive(pid):
        time.sleep(0.2)
    if _rescue.alive(pid):
        try:
            os.kill(int(pid), signal.SIGKILL)
        except OSError:
            pass


def _teardown(pids, repo, guards, limit=150.0):
    """Stop this test's dashboards, then wait for a guard still watching (a test that failed mid-restart) and stop what it starts."""
    for p in list(pids):
        _kill(p)
    t0 = time.time()
    while time.time() - t0 < limit:
        for e in _rescue.read_history(repo.clone)["entries"]:
            if e.get("new_pid") and e["new_pid"] not in pids:
                pids.add(e["new_pid"])
                _kill(e["new_pid"])
        if not (os.path.isdir(guards) and any(n.startswith("guard-") for n in os.listdir(guards))):
            break
        time.sleep(1.0)


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="exec + /proc: Linux")
def test_real_guard_puts_back_a_dashboard_that_crashes_or_hangs(tmp_path):
    """Faults the served check cannot see (it builds the app but does not run webapp.main): a crash at start-up, then a hang at
    start-up. Each time the guard stops the restarted process (the crash: its pid is gone; the hang: stopped by pid after the
    guard's time), puts the checkout back, starts the old command line again (password file, workdir, port), and that dashboard's
    header says what happened; the rescue script lists both. Then a good commit updates the relaunched dashboard."""
    repo = Repo(tmp_path, fill=_fill)
    head0 = repo.head()
    port = _free_port()
    pw = tmp_path / "pw.txt"
    pw.write_text("sesame\n", encoding="utf-8")
    cache = tmp_path / "cache"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CELERIS", "GIT_"))}
    env.update(PYTHONPATH=repo.clone, CELERIS_ACCEPT_LICENSE="1", CELERIS_GPU_LOCKS="off", CELERIS_DEVICE="cpu", CELERIS_UPDATE_CHECK="off",
               CELERIS_LANES=str(tmp_path / "lanes.yaml"), CELERIS_CACHE_DIR=str(cache), CELERIS_CONFIG_DIR=str(tmp_path / "config"),
               CELERIS_PROJECTS=str(tmp_path / "config" / "projects.json"), CELERIS_UPDATE_MIN_CHECK_S="0", CELERIS_UPDATE_GUARD_S="60",
               CUDA_VISIBLE_DEVICES="")
    log = open(tmp_path / "dash.log", "ab")
    argv = ["-m", "celeris.webapp", "--port", str(port), "--workdir", str(tmp_path / "w"), "--password-file", str(pw)]
    dash = subprocess.Popen([sys.executable, *argv], env=env, cwd=str(tmp_path), stdout=log, stderr=log)
    pids = {dash.pid}
    guards = str(cache / "update-guard")

    def logtail():
        log.flush()
        return open(tmp_path / "dash.log", encoding="utf-8", errors="replace").read()[-4000:]
    try:
        web = Web(port, {"X-Celeris-Password": "sesame"})
        boot = web.wait_up()["boot"]
        watched = dash.pid
        for kind in ("crash", "hang"):
            bad = _push_fault(repo, kind, f"a deliberate {kind} at start-up")
            web.post("/api/project/update/check")
            web.post("/api/project/update/run", dict(confirm=True))
            t0 = time.time()

            def put_back():
                e = _rescue.read_history(repo.clone)["entries"]
                return e and e[-1].get("to") == bad and "running" in e[-1]
            assert _wait(put_back, HANG_S), logtail()      # (240 s ran out in a CPU shard that took 1 h)
            e = _rescue.read_history(repo.clone)["entries"][-1]
            assert e["result"] == "put_back" and e["running"] is True and e["new_pid"] and e["from"] == head0, e
            assert ("the dashboard process ended" if kind == "crash" else f"no answer on port {port}") in e["words"], e["words"]
            assert f"put back to {head0[:7]}" in e["words"]
            if kind == "hang":
                assert f"Stopped it (pid {watched})" in e["words"] and time.time() - t0 > 55
            assert not _rescue.alive(watched)                                   # the restarted process is gone
            pids.add(e["new_pid"])
            watched = e["new_pid"]
            assert repo.head() == head0
            d = web.wait_up()
            assert d["boot"] != boot and d["version"]["commit"] == head0
            n = d["notice"]
            assert n["kind"] == "failed" and n["result"] == "put_back" and n["to"] == bad and n["back"] == head0, n
            assert d["restarted"]["recovered"] == e["id"]
            boot = d["boot"]
            assert _wait(lambda: not os.listdir(guards), HANG_S)                 # the guard ended and cleaned up
            with open(f"/proc/{watched}/cmdline", "rb") as f:                 # the old command line, password file and all
                assert [x.decode() for x in f.read().split(b"\0")[1:-1]] == argv
        r = _rescue_cli(repo)
        assert r.returncode == 0 and r.stdout.count("put_back") == 2 and "the dashboard process ended" in r.stdout, r.stdout + r.stderr
        assert "celeris update guard" in logtail()                            # (its words in the dashboard's own output)
        good = _push_fault(repo, "none", "the fix: webapp.py as before")
        web.post("/api/project/update/check")
        web.post("/api/project/update/run", dict(confirm=True))
        assert _wait(lambda: (lambda d: d.get("boot", boot) != boot)(_state(web)), HANG_S), logtail()
        d = web.wait_up()
        assert d["version"]["commit"] == good and repo.head() == good and _rescue.alive(watched) and d["notice"] is None
        assert _wait(lambda: _rescue.read_history(repo.clone)["entries"][-1]["result"] == "started", HANG_S), _rescue.read_history(repo.clone)
        assert good in [x["commit"] for x in _rescue.read_history(repo.clone)["good"]]
    finally:
        _teardown(pids, repo, guards)
        try:
            dash.wait(20)
        except subprocess.TimeoutExpired:
            pass
        log.close()


def _state(web) -> dict:
    """GET /api/project/update, {} while the dashboard is down (restarting)."""
    try:
        return web.get("/api/project/update")
    except (OSError, urllib.error.URLError, ValueError):
        return {}


def test_a_rollback_never_takes_back_a_commit_made_after_the_pull(flow, capsys, monkeypatch):
    """An update pulled to N; while its new code was being checked a developer committed D in the checkout; the
    check failed and rollback reset the branch to the commit before the pull - D (a descendant of it) was taken off
    the branch. The rollback now needs the checkout to be at N still; else it leaves it as it is and says so."""
    repo, done, w = flow
    before = repo.head()
    repo.push("celeris/__init__.py", BAD_INIT, "a deliberate import error")
    mine = []

    def verify():                                   # (a commit made in the checkout while the new code is checked)
        if not mine:
            mine.append(commit(repo.clone, "celeris/mine.py", "x = 1\n", "a developer's commit"))
        return False, "ImportError: boom"
    monkeypatch.setattr(su, "verify_code", verify)
    assert su.cli(["--yes"]) == 1
    out = capsys.readouterr().out
    assert repo.head() == mine[0], (repo.head(), before)
    assert "could not be put back" in out and mine[0][:7] in out


# ------------------------------------------------------- PyTorch of the installer's install: a note, never installed
BUILD = 'TORCH = {"cu130": "%s", None: "%s"}\nMACOS_TORCH = ((15, None), (14, "2.14.1"), (0, "2.11.0"))\n'
INSTALLER_ENV = su._installer_env
NOTE = ("PyTorch 2.11.0+cu130 is installed; this release is tested with 2.14.1 (cu130 build). Run the installer again "
        "(install.sh / the installer app) to move to it.")


@pytest.fixture
def torch_repo(repo, monkeypatch, tmp_path):
    """repo whose install is the installer's git install of build cu130 (install_build.TORCH cu130 2.11.0 at `old`)."""
    old = repo.push("celeris/install_build.py", BUILD % ("2.11.0", "2.15.0"), "pins")
    g(repo.clone, "pull", "-q", "--ff-only")
    monkeypatch.setattr(su, "_installer_env", lambda root, sources=("git", "release"): (
        {"source": "git", "build": {"kind": "cuda", "index": "cu130"}}, str(tmp_path / "env")))
    monkeypatch.setattr(su, "_installed_torch", lambda: "2.11.0+cu130")
    return repo, old


def test_a_changed_torch_pin_is_noted_never_installed(torch_repo):
    """origin's installer pins another PyTorch for the install's build: the update's check carries one line (the dashboard
    notice and celeris update show it); the update itself installs nothing for it (no dependency change)."""
    repo, old = torch_repo
    new = repo.push("celeris/install_build.py", BUILD % ("2.14.1", "2.15.0"), "new pin")
    i = inst(repo)
    res = su.check(i)
    assert res["state"] == "behind" and res["torch_note"] == NOTE
    assert su.torch_note(i, new) == NOTE and su.torch_note(i, old) == ""
    assert su.needs_changed(i, old, new) is None
    assert su.torch_note(i) == NOTE                        # (the code that runs: install_build.TORCH cu130 = 2.14.1)


@pytest.mark.parametrize("installed", ["2.14.1+cu130", "2.15.0+cu132", ""])
def test_torch_note_silent_when_pinned_own_or_missing(torch_repo, monkeypatch, installed):
    """The pin is installed, the installed torch is of another index (the user's choice, kept by the installer), or none."""
    repo, _ = torch_repo
    new = repo.push("celeris/install_build.py", BUILD % ("2.14.1", "2.15.0"), "new pin")
    g(repo.clone, "fetch", "-q", "origin")
    assert su.torch_note(inst(repo), new) == NOTE                     # (2.11.0+cu130 installed: the note)
    monkeypatch.setattr(su, "_installed_torch", lambda: installed)
    assert su.torch_note(inst(repo), new) == ""


def test_torch_note_only_for_the_installers_installs(torch_repo, monkeypatch):
    repo, _ = torch_repo
    new = repo.push("celeris/install_build.py", BUILD % ("2.14.1", "2.15.0"), "new pin")
    g(repo.clone, "fetch", "-q", "origin")
    assert su.torch_note(inst(repo), new) == NOTE
    monkeypatch.setattr(su, "_installer_env", lambda root, sources=("git", "release"): None)
    assert su.torch_note(inst(repo), new) == ""
    assert INSTALLER_ENV(repo.clone) is None                            # (no install.json beside the checkout)


def test_torch_note_by_macos(torch_repo, monkeypatch):
    """Apple silicon: the version for the Mac's macOS (14: 2.14.1, the last whose Metal runs on 14)."""
    repo, _ = torch_repo
    new = repo.push("celeris/install_build.py", BUILD % ("2.14.1", "2.16.0"), "default pin")
    g(repo.clone, "fetch", "-q", "origin")
    monkeypatch.setattr(su, "_installer_env", lambda root, sources=("git", "release"): (
        {"source": "git", "build": {"kind": "mps", "index": None}}, "e"))
    assert su.torch_note(inst(repo), new, installed="2.14.1", macos="14.5") == ""
    assert "this release is tested with 2.16.0 (default build)" in su.torch_note(inst(repo), new, installed="2.15.0",
                                                                                 macos="15.1")


def test_running_launcher_is_found_only_on_windows():
    py = "C:\\Users\\anna\\AppData\\Local\\Celeris\\env\\Scripts\\python.exe"
    web = "C:\\Users\\anna\\AppData\\Local\\Celeris\\env\\Scripts\\celeris-web.exe"
    assert su.running_launcher("win32", web, py) == web
    assert su.running_launcher("win32", "C:\\Users\\anna\\AppData\\Local\\Celeris\\bin\\celeris-web.exe", py) == ""
    assert su.running_launcher("win32", "-m", py) == "" and su.running_launcher("win32", "", py) == ""
    assert su.running_launcher("linux", "/x/env/bin/celeris-web", "/x/env/bin/python") == ""
    text = su.launcher_refusal(web, py)
    assert "celeris-web.exe" in text and f'"{py}" -m celeris update' in text


@pytest.mark.skipif(sys.platform == "win32", reason="the stand-in pip is a shell script")
def test_windows_launcher_running_refuses_a_pip_update_and_puts_the_pull_back(flow, monkeypatch, tmp_path):
    """Windows, the dashboard started by env\\Scripts\\celeris-web.exe: an update that needs pip is refused before pip
    runs (it would have to replace the running .exe) and the pull is taken back; one without pip goes on."""
    repo, done, w = flow
    monkeypatch.setattr(su, "_dist", lambda: ("", {"url": Path(repo.clone).as_uri(), "dir_info": {"editable": True}}))
    log = tmp_path / "pip.log"
    pip = tmp_path / "fakepip"
    pip.write_text(f'#!/bin/bash\necho "$@" >> {log}\n', encoding="utf-8")
    pip.chmod(0o755)
    monkeypatch.setattr(su, "PIP", [str(pip)])
    monkeypatch.setattr(su, "running_launcher", lambda: "C:\\x\\env\\Scripts\\celeris-web.exe")
    repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "newdep"'), "needs")
    u = _updates(w)
    before = repo.head()
    assert u.begin()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "celeris-web.exe" in p["error"] and "-m celeris update" in p["error"]
    assert not log.exists() and not done and repo.head() == before
    repo.push()                                               # no change in pyproject: no pip, the update goes on
    monkeypatch.setattr(su, "needs_changed", lambda *a, **k: None)
    u = _updates(w)
    assert u.begin()[0]
    _finish(u)
    assert len(done) == 1


def test_launchers_running_reads_every_process_of_this_environment():
    scripts = "C:\\Users\\anna\\AppData\\Local\\Celeris\\env\\Scripts"
    procs = [(10, 1, scripts + "\\celeris-web.exe", ""), (11, 10, scripts + "\\python.exe", ""),
             (12, 1, "C:\\Other\\env\\Scripts\\celeris.exe", ""), (13, 1, scripts.upper() + "\\CELERIS.EXE", ""),
             (14, 1, "", "")]
    assert su.launchers_running(procs, scripts) == [scripts + "\\celeris-web.exe", scripts.upper() + "\\CELERIS.EXE"]
    assert su.launchers_running([], scripts) == []


def test_windows_launcher_refuses_before_the_pull_from_any_entry_point(flow, monkeypatch):
    """Windows, a dependency change, celeris-web.exe of this environment running (the dashboard started from the
    Start menu): refusals() says so before anything is pulled - the dashboard's dialog and button, celeris update and
    python -m celeris update all ask refusals first."""
    repo, done, w = flow
    monkeypatch.setattr(su, "_dist", lambda: ("", {"url": Path(repo.clone).as_uri(), "dir_info": {"editable": True}}))
    monkeypatch.setattr(su, "_on_windows", lambda: True)
    monkeypatch.setattr(su, "launchers_running", lambda: ["C:\\x\\env\\Scripts\\celeris-web.exe"])
    repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "newdep"'), "needs")
    inst = su.install()
    res = su.check(inst)
    assert res["state"] == "behind"
    no = su.refusals(inst, res)
    assert any("celeris-web.exe" in x and "-m celeris update" in x for x in no)
    before = repo.head()
    assert su.cli(["--yes"]) == 1 and repo.head() == before                     # nothing pulled
    monkeypatch.setattr(su, "launchers_running", lambda: [])
    assert not any("celeris-web.exe" in x for x in su.refusals(inst, res))


def test_windows_update_check_is_not_refused_by_its_own_launcher(flow, monkeypatch):
    """celeris.exe update --check on Windows with a dependency change: the check runs from celeris.exe itself, prints
    what is new and exits 0; only an update is refused while a launcher runs."""
    repo, done, w = flow
    monkeypatch.setattr(su, "_dist", lambda: ("", {"url": Path(repo.clone).as_uri(), "dir_info": {"editable": True}}))
    monkeypatch.setattr(su, "_on_windows", lambda: True)
    monkeypatch.setattr(su, "launchers_running", lambda: ["C:\\x\\env\\Scripts\\celeris.exe"])
    repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "newdep"'), "needs")
    before = repo.head()
    assert su.cli(["--check"]) == 0 and repo.head() == before
    assert su.cli(["--yes"]) == 1 and repo.head() == before


def test_the_update_command_keeps_the_installed_branch():
    """A pip install from git@release-0.4: the check asks for that branch, and the command it shows installs it too
    (it named the repository's default branch)."""
    from celeris import selfupdate
    inst = {"kind": "wheel", "url": {"url": "https://github.com/example/celeris.git",
                                     "vcs_info": {"vcs": "git", "requested_revision": "release-0.4", "commit_id": "a" * 40}}}
    assert '@release-0.4"' in selfupdate.by_hand(inst)


def test_the_guard_never_takes_a_reused_pid_for_the_dashboard(monkeypatch):
    """The dashboard's main thread a zombie at start tick 100; then a new process with that pid (tick 200) has a
    running task: read as the dashboard alive, the guard went on to signal the new process."""
    import io

    from celeris import _rescue
    real_listdir = os.listdir
    monkeypatch.setattr(_rescue, "proc_start", lambda pid: ("S", 200))
    monkeypatch.setattr(_rescue.os, "listdir",
                        lambda p: ["4242"] if str(p) == "/proc/4242/task" else real_listdir(p))
    monkeypatch.setattr(_rescue, "open", lambda p, *a, **k: io.StringIO("4242 (python) S 1 1 1 0 -1 0 0 0 0 0 0 0 0 0 0 20 0 1 0 200 0 0"),
                        raising=False)
    assert not _rescue._thread_runs(4242, 100)


def test_the_update_command_never_mangles_an_odd_branch_name():
    """A branch pip would read as a URL fragment (release#hotfix) is not put after @: named beside the command."""
    from celeris import selfupdate
    inst = {"kind": "wheel", "url": {"url": "https://github.com/example/celeris.git",
                                     "vcs_info": {"vcs": "git", "requested_revision": "release#hotfix", "commit_id": "a" * 40}}}
    txt = selfupdate.by_hand(inst)
    assert "@release#hotfix" not in txt and "release#hotfix" in txt


def test_the_guard_signals_only_through_its_pidfd(monkeypatch):
    """No pidfd (too many open files): no signal by number after an earlier check (the pid may be reused); a signal
    refused: the process is not reported stopped."""
    import errno

    from celeris import _rescue
    if not hasattr(os, "pidfd_open"):
        pytest.skip("no pidfd here")
    killed = []
    monkeypatch.setattr(_rescue.os, "kill", lambda pid, sig: killed.append(pid))
    monkeypatch.setattr(_rescue, "alive", lambda pid, start=None: True)

    def emfile(pid):
        raise OSError(errno.EMFILE, "too many open files")
    monkeypatch.setattr(_rescue.os, "pidfd_open", emfile)
    assert _rescue.stop(4242, 1, grace=0.1) and not killed

    def eperm(fd, sig):
        raise PermissionError(errno.EPERM, "not permitted")
    monkeypatch.setattr(_rescue.os, "pidfd_open", lambda pid: os.open(os.devnull, os.O_RDONLY))
    monkeypatch.setattr(_rescue.signal, "pidfd_send_signal", eperm)
    assert _rescue.stop(4242, 1, grace=0.1)
