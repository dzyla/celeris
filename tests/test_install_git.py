# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The installer's git source (installer.git_app, install_flow --git / --branch / --release): <prefix>/app as a clone the
dashboard updates itself. A real local bare repository is the remote; uv / pip / the GPU test are the fake Runner of
test_installer_screens (CPU, no network). Also: an environment with another Python than 3.12 is made again."""
import json
import os
import pathlib
import subprocess

import pytest

from celeris import install_flow as F
from celeris import installer
from celeris import selfupdate as su
from test_installer_screens import FakeRunner, world  # noqa: F401  (the world fixture)

PYPROJECT = '[project]\nname = "celeris"\nversion = "{}"\n'


def g(cwd, *args):
    r = subprocess.run(["git", "-C", str(cwd), *args], capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(r.stderr)
    return r.stdout.strip()


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


@pytest.fixture
def repo(world, tmp_path, monkeypatch):
    """A bare remote (main and a branch "next") filled from an upstream work tree; git finds no user configuration."""
    empty = tmp_path / "gitconfig"
    empty.write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(empty))
    monkeypatch.setenv("GIT_CONFIG_SYSTEM", str(empty))
    for k, v in dict(GIT_AUTHOR_NAME="t", GIT_AUTHOR_EMAIL="t@t", GIT_COMMITTER_NAME="t", GIT_COMMITTER_EMAIL="t@t").items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(F, "_git_program", lambda: "git")
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: False)
    remote, up = str(tmp_path / "remote.git"), str(tmp_path / "up")
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", remote], check=True)
    subprocess.run(["git", "init", "-q", "-b", "main", up], check=True)
    _write(os.path.join(up, "pyproject.toml"), PYPROJECT.format("2.0.0"))
    _write(os.path.join(up, "celeris", "__init__.py"), "")
    g(up, "add", "-A")
    g(up, "commit", "-q", "-m", "first")
    g(up, "remote", "add", "origin", remote)
    g(up, "push", "-q", "origin", "main")
    g(up, "push", "-q", "origin", "main:next")
    world.update(remote=remote, up=up, app=os.path.join(world["prefix"], "app"))
    return world


def _push(w, name="celeris/b.py", text="y = 2\n", version=None):
    _write(os.path.join(w["up"], name), text)
    if version:
        _write(os.path.join(w["up"], "pyproject.toml"), PYPROJECT.format(version))
    g(w["up"], "add", "-A")
    g(w["up"], "commit", "-q", "-m", "more")
    g(w["up"], "push", "-q", "origin", "main")
    return g(w["up"], "rev-parse", "HEAD")


def _run(w, *extra):
    return F.main(["--yes", "--prefix", w["prefix"], "--source", w["source"], "--no-open", "--uv", "uv", "--gpu", "cpu",
                   *extra])


def _calls():
    return [c for r in FakeRunner.made for c in r.calls]


def test_interrupted_git_swap_keeps_the_release_backup(world, monkeypatch):
    prefix = pathlib.Path(world["prefix"])
    app = prefix / "app"
    app.mkdir(parents=True)
    (app / "release-marker").touch()
    installer.write_record(str(prefix), dict(source="release", version="1.2.3", complete=True))

    def clone(args, *a, **k):
        git_dir = pathlib.Path(args[-1]) / ".git"
        git_dir.mkdir(parents=True)
        (git_dir / "HEAD").write_text("a" * 40, encoding="utf-8")
        return 0, "", ""

    rename = installer.os.rename

    def interrupt_after_swap(src, dst):
        rename(src, dst)
        if pathlib.Path(src).name == "app.new":
            raise KeyboardInterrupt

    monkeypatch.setattr(installer, "run_git", clone)
    with monkeypatch.context() as m:
        m.setattr(installer.os, "rename", interrupt_after_swap)
        with pytest.raises(KeyboardInterrupt):
            installer.git_app(str(prefix), "https://example.org/celeris.git", "main", world["log"])

    installer.recover_swap(str(prefix))
    assert (prefix / "app.old" / "release-marker").is_file()
    assert installer.read_record(str(prefix)) == dict(source="release", version="1.2.3", complete=False)


def test_clone_install(repo, monkeypatch, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    out = capsys.readouterr().out
    app, head = repo["app"], g(repo["up"], "rev-parse", "HEAD")
    assert os.path.isdir(os.path.join(app, ".git")) and g(app, "rev-parse", "HEAD") == head
    rec = installer.read_record(repo["prefix"])
    assert rec["source"] == "git" and rec["url"] == repo["remote"] and rec["branch"] == "main"
    assert rec["commit"] == head and rec["version"] == "2.0.0" and rec["complete"] is True
    assert " 1/6  Celeris from git" in out and " 6/6  Shortcuts" in out
    assert "Checking the repository" in out and "Updates come from git" in out and "Automatic updates are on" in out
    assert "download the newer release" not in out
    calls = _calls()
    assert [c for c in calls if "-e" in c][0][-1] == app                 # the clone, installed editable
    py = installer.env_python(repo["prefix"])
    assert [py, "-I", "-c", "from celeris import selfupdate; selfupdate.save_auto_setting(True)"] in calls
    inst = su.install(app)                                              # the dashboard sees a checkout it can update
    assert inst["kind"] == "checkout" and inst["branch"] == "main" and inst["head"] == head
    assert inst["origin"] == repo["remote"] and inst["owner_ok"] and inst["writable"]
    monkeypatch.setattr(su, "_dist", lambda: ("2.0.0", {"url": pathlib.Path(app).as_uri(), "dir_info": {"editable": True}}))
    assert su.install(app)["how"] == "editable"
    assert su.check(su.install(app))["state"] == "up_to_date"


def test_rerun_fast_forwards_and_keeps_the_setting(repo, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    new = _push(repo, version="2.1.0")
    FakeRunner.made = []
    assert _run(repo) == 0                                              # an install from git stays one
    out = capsys.readouterr().out
    assert "Celeris from git is installed here: it will be updated from" in out and "updated (1 new)" in out
    assert g(repo["app"], "rev-parse", "HEAD") == new
    rec = installer.read_record(repo["prefix"])
    assert rec["commit"] == new and rec["version"] == "2.1.0" and rec["source"] == "git"
    assert not any("save_auto_setting" in " ".join(c) for c in _calls())   # --yes on a repair: the user's setting stays
    FakeRunner.made = []
    assert _run(repo) == 0 and "up to date" in capsys.readouterr().out


def test_local_change_refused(repo, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    head = g(repo["app"], "rev-parse", "HEAD")
    _push(repo)
    _write(os.path.join(repo["app"], "celeris", "__init__.py"), "# mine\n")
    capsys.readouterr()
    assert _run(repo) == 1
    out = capsys.readouterr().out
    assert "Local changes in 1 tracked file (celeris/__init__.py)" in out and "Traceback" not in out
    assert g(repo["app"], "rev-parse", "HEAD") == head
    assert open(os.path.join(repo["app"], "celeris", "__init__.py"), encoding="utf-8").read() == "# mine\n"


@pytest.mark.parametrize("failure", ["dependencies", "doctor"])
def test_failed_git_reinstall_restores_checkout_and_package(repo, monkeypatch, failure):
    installed = {"commit": None, "torch": ""}
    run, output = FakeRunner.run, FakeRunner.output

    def install_package(self, cmd, step, on_line=None):
        pin = next((arg.removeprefix("torch==") for arg in cmd if arg.startswith("torch==")), "")
        if pin:
            installed["torch"] = pin if "+" in pin else pin + "+cpu"
        if "-e" in cmd:
            installed["commit"] = g(cmd[-1], "rev-parse", "HEAD")
            if installed["commit"] == candidate and failure == "dependencies":
                raise installer.InstallError("Dependencies could not be installed.")
        return run(self, cmd, step, on_line)

    def read_package(self, cmd, *args, **kwargs):
        if installer._TORCH_IMPORT in cmd or any("m.version('torch')" in arg for arg in cmd):
            return installed["torch"] + "\n"
        return output(self, cmd, *args, **kwargs)

    candidate = None
    monkeypatch.setattr(FakeRunner, "run", install_package)
    monkeypatch.setattr(FakeRunner, "output", read_package)
    assert _run(repo, "--git", repo["remote"]) == 0
    before = g(repo["app"], "rev-parse", "HEAD")
    assert installed["commit"] == before
    _write(installer.env_python(repo["prefix"]), "")
    installed["torch"] = "2.9.1+cpu"
    candidate = _push(repo, version="2.1.0")
    if failure == "doctor":
        FakeRunner.doctor = {"ok": False, "problem": "The GPU test failed."}
    assert _run(repo) == 1
    assert g(repo["app"], "rev-parse", "HEAD") == before
    assert installed["commit"] == before
    assert installed["torch"] == "2.9.1+cpu"
    assert installer.read_record(repo["prefix"])["commit"] == before


def test_git_rollback_does_not_pin_an_untested_cpu_build(repo):
    from test_installer_screens import _main, _win5080
    from celeris.install_survey import network_urls

    repo["system"] = _win5080()
    assert _main(repo, "--git", repo["remote"]) == 0
    before = g(repo["app"], "rev-parse", "HEAD")
    _push(repo, version="2.1.0")
    repo["net"][network_urls("cpu")[0]] = "offline"
    FakeRunner.doctor = {"ok": False, "problem": "GPU failed"}
    assert _main(repo) == 1
    rec = installer.read_record(repo["prefix"])
    assert rec["complete"] and rec["commit"] == before and rec["build"]["kind"] == "cuda"
    assert "gpu_fallback" not in rec
    repo["net"][network_urls("cpu")[0]] = "ok"
    FakeRunner.doctor = {"ok": True}
    assert _main(repo) == 0
    assert installer.read_record(repo["prefix"])["build"]["kind"] == "cuda"


def test_diverged_refused(repo, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    _push(repo)
    _write(os.path.join(repo["app"], "celeris", "c.py"), "z = 3\n")
    g(repo["app"], "add", "-A")
    g(repo["app"], "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "local")
    mine = g(repo["app"], "rev-parse", "HEAD")
    capsys.readouterr()
    assert _run(repo) == 1
    assert "diverged" in capsys.readouterr().out and g(repo["app"], "rev-parse", "HEAD") == mine


def test_release_git_release_switch_keeps_env(repo, capsys):
    prefix = repo["prefix"]
    assert _run(repo) == 0                                              # a release install (the copy)
    assert installer.read_record(prefix)["source"] == "release"
    assert not os.path.exists(os.path.join(repo["app"], ".git"))
    py = installer.env_python(prefix)
    _write(py, "")                                                      # the environment's Python (3.12: FakeRunner)
    _write(os.path.join(prefix, "env", "marker"), "env")
    capsys.readouterr()
    FakeRunner.made = []
    assert _run(repo, "--git", repo["remote"]) == 0
    out = capsys.readouterr().out
    assert "will be switched to updates from git" in out
    assert os.path.isdir(os.path.join(repo["app"], ".git"))
    assert open(os.path.join(prefix, "env", "marker"), encoding="utf-8").read() == "env"
    assert not any(c[1:2] == ["venv"] for c in _calls())
    rec = installer.read_record(prefix)
    assert rec["source"] == "git" and rec["version"] == "2.0.0"
    FakeRunner.made = []
    assert _run(repo, "--release") == 0
    out = capsys.readouterr().out
    assert "will be replaced by release 1.2.3, and updates then come from releases" in out
    assert not os.path.exists(os.path.join(repo["app"], ".git")) and os.path.exists(os.path.join(repo["app"], "celeris", "a.py"))
    assert open(os.path.join(prefix, "env", "marker"), encoding="utf-8").read() == "env"
    rec = installer.read_record(prefix)
    assert rec["source"] == "release" and rec["version"] == "1.2.3" and "url" not in rec and "commit" not in rec
    assert su.install(repo["app"])["kind"] == "copy" and su.install(repo["app"])["how"] == "release"
    assert not os.path.exists(os.path.join(prefix, "app.new")) and not os.path.exists(os.path.join(prefix, "app.old"))


def test_switch_back_refused_with_local_work(repo, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    _write(os.path.join(repo["app"], "notes.txt"), "mine")             # untracked: a new clone would lose it
    capsys.readouterr()
    assert _run(repo, "--release") == 1
    assert "has local changes in 1 file (notes.txt)" in capsys.readouterr().out
    assert os.path.exists(os.path.join(repo["app"], "notes.txt"))
    os.remove(os.path.join(repo["app"], "notes.txt"))
    _write(os.path.join(repo["app"], "celeris", "c.py"), "z = 3\n")
    g(repo["app"], "add", "-A")
    g(repo["app"], "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "local")
    assert _run(repo, "--release") == 1
    assert "1 local commit that no remote has" in capsys.readouterr().out
    assert os.path.isdir(os.path.join(repo["app"], ".git"))


def test_other_branch_is_a_new_clone(repo):
    assert _run(repo, "--git", repo["remote"]) == 0
    _push(repo)
    assert _run(repo, "--git", repo["remote"], "--branch", "next") == 0
    assert g(repo["app"], "rev-parse", "--abbrev-ref", "HEAD") == "next"
    assert installer.read_record(repo["prefix"])["branch"] == "next"


def test_unreachable_repository_installs_this_folder(repo, tmp_path, capsys):
    """A new install whose repository cannot be read (no server, no such branch) installs the folder it runs from."""
    assert _run(repo, "--git", str(tmp_path / "nothing.git")) == 0
    out = capsys.readouterr().out
    assert "could not be read" in out and "will be installed from this folder" in out and "Traceback" not in out
    assert installer.read_record(repo["prefix"])["source"] == "release"
    assert not os.path.isdir(os.path.join(repo["app"], ".git"))


def test_missing_branch_installs_this_folder(repo, capsys):
    assert _run(repo, "--git", repo["remote"], "--branch", "nope") == 0
    out = capsys.readouterr().out
    assert "has no branch nope" in out and "installed from this folder" in out
    assert installer.read_record(repo["prefix"])["source"] == "release"


def test_existing_git_install_unreachable_still_stops(repo, tmp_path, capsys):
    """An install that follows git is never switched to a copy because its server is down for a moment."""
    assert _run(repo, "--git", repo["remote"]) == 0
    head = g(repo["app"], "rev-parse", "HEAD")
    capsys.readouterr()
    assert _run(repo, "--git", str(tmp_path / "nothing.git")) == 1
    out = capsys.readouterr().out
    assert "could not be read" in out and "run install again with --release" in out
    assert g(repo["app"], "rev-parse", "HEAD") == head


def _emptied_remote(w):
    """The install's repository is replaced by an empty one (a renamed repository whose old address now names a new,
    empty one): "has no branch main"."""
    import shutil
    import stat

    def _writable(fn, path, _exc):                  # (git's object files are read-only: Windows refuses to delete them)
        os.chmod(path, stat.S_IWRITE)
        fn(path)
    shutil.rmtree(w["remote"], onexc=_writable)
    subprocess.run(["git", "init", "-q", "--bare", "-b", "main", w["remote"]], check=True)


def _answering(monkeypatch, answer):
    """Someone at the window or terminal: Enter for every question, `answer` for the one offering this folder."""
    asked = []
    ask = F.Console.ask

    def fake(self, question, default, **ui):
        if ui.get("title") == "Install this folder's files instead?":
            asked.append(question)
            self.say(question + answer)
            return answer
        return ask(self, question, default, **ui)
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: "")
    monkeypatch.setattr(F.Console, "ask", fake)
    return asked


def _plain(w):
    return F.main(["--prefix", w["prefix"], "--source", w["source"], "--no-open", "--uv", "uv", "--gpu", "cpu"])


def test_git_install_whose_repository_is_gone_offers_this_folder(repo, monkeypatch, capsys):
    """An install from git whose repository has no branch any more, run again in the window (which cannot pass
    --release): the question, and yes installs the folder the installer runs from; updates then come from releases."""
    assert _run(repo, "--git", repo["remote"]) == 0
    _emptied_remote(repo)
    capsys.readouterr()
    asked = _answering(monkeypatch, "y")
    assert _plain(repo) == 0
    out = capsys.readouterr().out
    assert len(asked) == 1 and "has no branch main" in asked[0] and repo["source"] in asked[0]
    assert "will be installed from this folder" in out and "Traceback" not in out
    assert installer.read_record(repo["prefix"])["source"] == "release"
    assert not os.path.isdir(os.path.join(repo["app"], ".git"))


def test_git_install_whose_repository_is_gone_stops_on_no(repo, monkeypatch, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    head = g(repo["app"], "rev-parse", "HEAD")
    _emptied_remote(repo)
    capsys.readouterr()
    _answering(monkeypatch, "n")
    assert _plain(repo) == 1
    out = capsys.readouterr().out
    assert "has no branch main" in out and "--release" in out
    assert g(repo["app"], "rev-parse", "HEAD") == head and installer.read_record(repo["prefix"])["source"] == "git"


def test_git_install_whose_repository_is_gone_keeps_local_work(repo, monkeypatch, capsys):
    """Yes to the question is --release: a clone with local changes is still not replaced."""
    assert _run(repo, "--git", repo["remote"]) == 0
    _write(os.path.join(repo["app"], "notes.txt"), "mine")
    _emptied_remote(repo)
    capsys.readouterr()
    _answering(monkeypatch, "y")
    assert _plain(repo) == 1
    assert "has local changes in 1 file (notes.txt)" in capsys.readouterr().out
    assert os.path.exists(os.path.join(repo["app"], "notes.txt")) and os.path.isdir(os.path.join(repo["app"], ".git"))


def test_git_install_whose_repository_is_gone_with_yes_stops(repo, capsys):
    """--yes never turns an install that follows git into a copy; the message names --release."""
    assert _run(repo, "--git", repo["remote"]) == 0
    _emptied_remote(repo)
    capsys.readouterr()
    assert _run(repo) == 1
    out = capsys.readouterr().out
    assert "has no branch main" in out and "--release" in out
    assert installer.read_record(repo["prefix"])["source"] == "git"


@pytest.mark.parametrize("record", ["damaged", "release", "dry run"])
def test_a_clone_under_a_wrong_record_is_never_replaced(repo, tmp_path, capsys, record):
    """The record is not trusted alone: a git checkout in app (under a damaged or stale record) stops the install when
    the repository cannot be read; the folder's files are never installed over it."""
    assert _run(repo, "--git", repo["remote"]) == 0
    head = g(repo["app"], "rev-parse", "HEAD")
    _write(os.path.join(repo["app"], "notes.txt"), "mine")
    if record == "damaged":
        _write(os.path.join(repo["prefix"], "install.json"), "{")
    elif record == "release":
        installer.write_record(repo["prefix"], {"source": "release", "version": "1.2.3", "complete": True})
    else:
        installer.write_record(repo["prefix"], {"version": "1.2.3", "dry_run": True, "complete": False})
    capsys.readouterr()
    assert _run(repo, "--git", str(tmp_path / "nothing.git")) == 1
    out = capsys.readouterr().out
    assert "could not be read" in out and "installed from this folder" not in out
    assert g(repo["app"], "rev-parse", "HEAD") == head and os.path.exists(os.path.join(repo["app"], "notes.txt"))


def test_a_backup_under_an_unreadable_record_is_no_new_install(repo, tmp_path, capsys):
    """app.old (an interrupted swap's backup, put back by recover_swap) under an unreadable record: stopped."""
    assert _run(repo) == 0
    os.rename(repo["app"], repo["app"] + ".old")
    _write(os.path.join(repo["prefix"], "install.json"), "{")
    capsys.readouterr()
    assert _run(repo, "--git", str(tmp_path / "nothing.git")) == 1
    out = capsys.readouterr().out
    assert "could not be read" in out and "--release" in out and "installed from this folder" not in out
    assert os.path.isdir(repo["app"] + ".old") or os.path.isdir(repo["app"])


@pytest.mark.parametrize("reachable", [False, True])
def test_an_install_made_while_waiting_is_not_replaced(repo, tmp_path, monkeypatch, capsys, reachable):
    """The folder is checked again after Continue: an app that appeared meanwhile stops the install (the fallback, and
    the clone whose failure would fall back), nothing written."""
    marker = os.path.join(repo["app"], "marker.txt")
    real = F._check_network

    def meanwhile(*a, **k):                                 # another install, between the questions and Continue
        _write(marker, "theirs")
        return real(*a, **k)
    monkeypatch.setattr(F, "_check_network", meanwhile)
    from celeris import siteconfig
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)     # (no question about the policy itself)
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: "")
    url = repo["remote"] if reachable else str(tmp_path / "nothing.git")
    assert F.main(["--prefix", repo["prefix"], "--source", repo["source"], "--no-open", "--gpu", "cpu", "--uv", "uv",
                   "--git", url]) == 1
    assert "while this installer waited" in capsys.readouterr().out
    assert open(marker, encoding="utf-8").read() == "theirs" and installer.read_record(repo["prefix"]) is None
    assert os.listdir(repo["app"]) == ["marker.txt"]


def test_git_over_a_release_install_stops_with_the_release_option(repo, tmp_path, capsys):
    """An existing release install asked to follow git, with the repository out of reach: stopped, nothing changed;
    the message names --release for this folder's files."""
    assert _run(repo) == 0
    marker = os.path.join(repo["app"], "marker.txt")
    _write(marker, "kept")
    before = installer.read_record(repo["prefix"])
    capsys.readouterr()
    assert _run(repo, "--git", str(tmp_path / "nothing.git")) == 1
    out = capsys.readouterr().out
    assert "could not be read" in out and "--release" in out and "will be installed from this folder" not in out
    assert open(marker, encoding="utf-8").read() == "kept" and installer.read_record(repo["prefix"]) == before


def test_dry_run_fallback_copies_nothing(repo, tmp_path, capsys):
    assert _run(repo, "--git", str(tmp_path / "nothing.git"), "--dry-run") == 0
    out = capsys.readouterr().out
    assert "would be installed from this folder" in out and "Dry run done" in out
    assert out.index("would be installed from this folder") < out.index("Continue? [Y/n]")
    assert not os.path.exists(repo["app"]) and not os.path.exists(os.path.join(repo["prefix"], "env"))
    assert installer.target_state(repo["prefix"]) == "empty"


def test_clone_failure_after_the_check_installs_this_folder(repo, monkeypatch, capsys):
    real = installer.run_git

    def no_clone(args, *a, **k):
        if args[:1] == ["clone"]:
            return 128, "", "fatal: the remote end hung up unexpectedly\n"
        return real(args, *a, **k)
    monkeypatch.setattr(installer, "run_git", no_clone)
    assert _run(repo, "--git", repo["remote"]) == 0
    out = capsys.readouterr().out
    assert "will be installed from this folder" in out and "Traceback" not in out
    rec = installer.read_record(repo["prefix"])
    assert rec["source"] == "release" and rec["complete"] is True and "started" not in rec and "url" not in rec
    assert not os.path.isdir(os.path.join(repo["app"], ".git")) and os.path.exists(os.path.join(repo["app"], "celeris", "a.py"))
    assert not os.path.exists(os.path.join(repo["prefix"], "app.new"))


def test_clone_failure_over_a_release_install_stops(repo, monkeypatch, capsys):
    assert _run(repo) == 0
    marker = os.path.join(repo["app"], "marker.txt")
    _write(marker, "kept")
    real = installer.run_git
    monkeypatch.setattr(installer, "run_git", lambda args, *a, **k: (128, "", "fatal: hung up\n") if args[:1] == ["clone"]
                        else real(args, *a, **k))
    capsys.readouterr()
    assert _run(repo, "--git", repo["remote"]) == 1
    out = capsys.readouterr().out
    assert "will be installed from this folder" not in out and "hung up" in out and "--release" in out
    assert open(marker, encoding="utf-8").read() == "kept" and installer.read_record(repo["prefix"])["source"] == "release"


def test_policy_off_installs_this_folder_and_says_why(repo, monkeypatch, capsys):
    """updates: off: no repository is read; a new install with --git gets this folder's files, the policy named as the
    reason (not "when the repository can be reached")."""
    monkeypatch.setenv("CELERIS_UPDATES", "off")
    assert _run(repo, "--git", repo["remote"]) == 0
    out = capsys.readouterr().out
    assert "does not look for new versions" in out and "will be installed from this folder" in out
    assert "can be reached" not in out and "Checking the repository" not in out
    assert installer.read_record(repo["prefix"])["source"] == "release"
    assert not os.path.isdir(os.path.join(repo["app"], ".git"))
    capsys.readouterr()
    assert _run(repo, "--git", repo["remote"]) == 1                    # over the install it made: stopped, policy named
    out = capsys.readouterr().out
    assert "does not look for new versions" in out and "--release" in out


def test_policy_off_does_not_offer_git(repo, monkeypatch, capsys):
    monkeypatch.setenv("CELERIS_UPDATES", "off")
    from celeris import siteconfig
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)     # (no question about the policy itself)
    answers = iter(["", ""])                               # licence, continue: no updates question
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", repo["prefix"], "--source", repo["source"], "--no-open", "--gpu", "cpu", "--uv", "uv"]) == 0
    out = capsys.readouterr().out
    assert "2  from git" not in out and installer.read_record(repo["prefix"])["source"] == "release"


def _private_checkout(w, tmp_path):
    """The folder the installer runs from is a clone of a repository this computer cannot read (a private one)."""
    subprocess.run(["git", "init", "-q", w["source"]], check=True)
    g(w["source"], "remote", "add", "origin", str(tmp_path / "private.git"))
    assert installer.default_git_url(w["source"]).endswith("private.git")


@pytest.mark.parametrize("folder", ["checkout", "zip"])
def test_downloaded_folder_question_git_installs_this_folder(repo, tmp_path, monkeypatch, capsys, folder):
    """The plain case: a downloaded folder (a clone of a private repository, or an unpacked zip whose default address
    does not exist), "From git" chosen with the default address: installed from the folder."""
    if folder == "checkout":
        _private_checkout(repo, tmp_path)
    else:
        monkeypatch.setattr(installer, "DEFAULT_GIT", str(tmp_path / "no-such-repository.git"))
    answers = iter(["", "2", "", "", ""])                   # licence, updates, repository (Enter), branch (Enter), continue
    from celeris import siteconfig
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: False)     # (no question about the policy itself)
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", repo["prefix"], "--source", repo["source"], "--no-open", "--gpu", "cpu", "--uv", "uv"]) == 0
    out = capsys.readouterr().out
    assert "could not be read" in out and "will be installed from this folder" in out
    assert out.index("will be installed from this folder") < out.index("Continue? [Y/n]")
    rec = installer.read_record(repo["prefix"])
    assert rec["source"] == "release" and rec["complete"] is True
    assert os.path.exists(os.path.join(repo["app"], "celeris", "a.py")) and not os.path.exists(os.path.join(repo["app"], ".git"))


@pytest.mark.parametrize("folder", ["checkout", "zip"])
def test_downloaded_folder_yes_git_installs_this_folder(repo, tmp_path, monkeypatch, capsys, folder):
    if folder == "checkout":
        _private_checkout(repo, tmp_path)
    else:
        monkeypatch.setattr(installer, "DEFAULT_GIT", str(tmp_path / "no-such-repository.git"))
    assert _run(repo, "--git") == 0                                     # --yes --git: the default address
    assert "will be installed from this folder" in capsys.readouterr().out
    rec = installer.read_record(repo["prefix"])
    assert rec["source"] == "release" and rec["complete"] is True
    assert os.path.exists(os.path.join(repo["app"], "celeris", "a.py"))
    assert _run(repo) == 0 and installer.read_record(repo["prefix"])["source"] == "release"   # --yes alone: releases


def test_git_and_release_together_refused(repo, capsys):
    assert _run(repo, "--git", repo["remote"], "--release") == 1
    assert "--git and --release cannot be used together." in capsys.readouterr().out


def test_no_git_program_installs_this_folder(repo, monkeypatch, capsys):
    monkeypatch.setattr(F, "_git_program", lambda: None)
    assert _run(repo, "--git", repo["remote"]) == 0
    out = capsys.readouterr().out
    assert "git is not installed on this computer" in out and "installed from this folder" in out
    assert installer.read_record(repo["prefix"])["source"] == "release"


def test_yes_without_git_option_is_a_release_install(repo):
    assert _run(repo) == 0
    assert installer.read_record(repo["prefix"])["source"] == "release"


def test_no_auto_update(repo, capsys):
    assert _run(repo, "--git", repo["remote"], "--no-auto-update") == 0
    py = installer.env_python(repo["prefix"])
    assert [py, "-I", "-c", "from celeris import selfupdate; selfupdate.save_auto_setting(False)"] in _calls()
    assert "Automatic updates are off" in capsys.readouterr().out


def test_question_chooses_git(repo, monkeypatch, capsys):
    answers = iter(["", "2", repo["remote"], "", "n", ""])   # licence, updates, repository, branch, automatic, continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", repo["prefix"], "--source", repo["source"], "--no-open", "--gpu", "cpu", "--uv", "uv"]) == 0
    out = capsys.readouterr().out
    assert "1  from releases" in out and "2  from git" in out and "ssh key" in out and "credential helper" in out
    assert installer.read_record(repo["prefix"])["source"] == "git"
    assert any("save_auto_setting(False)" in " ".join(c) for c in _calls())


def test_question_default_is_releases(repo, monkeypatch):
    answers = iter(["", "", ""])                           # licence, updates (Enter), continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", repo["prefix"], "--source", repo["source"], "--no-open", "--gpu", "cpu", "--uv", "uv"]) == 0
    assert installer.read_record(repo["prefix"])["source"] == "release"


def test_dry_run_clones_nothing(repo, capsys):
    assert _run(repo, "--git", repo["remote"], "--dry-run") == 0
    out = capsys.readouterr().out
    assert "dry run: git clone --branch main" in out and not os.path.exists(repo["app"])
    assert installer.read_record(repo["prefix"])["dry_run"] is True


# ---- the address, failures in words, the default origin ----

@pytest.mark.parametrize("url, ok", [("git@github.com:dzyla/celeris.git", True), ("https://github.com/dzyla/celeris.git", True),
                                     ("ssh://git@host/x.git", True), ("https://user:tok@github.com/x.git", False),
                                     ("https://ghp_abc@github.com/x.git", False), ("ssh://u:pw@host/x", False),
                                     ("", False), ("--upload-pack=x", False)])
def test_url_problem(url, ok):
    assert (installer.url_problem(url) == "") is ok


def test_failures_in_words():
    f = installer.git_failure
    assert "ssh -T git@github.com" in f("git@github.com:dzyla/celeris.git", "main", 128, "Host key verification failed.\n")
    msg = f("git@github.com:dzyla/celeris.git", "main", 128, "git@github.com: Permission denied (publickey).\n")
    assert "ssh key" in msg and "credential helper" in msg
    assert "did not answer" in f("https://github.com/x.git", "main", 124, "")
    assert "git is not installed" in f("x", "main", 127, "")


def test_default_url(tmp_path, monkeypatch):
    (tmp_path / "gitconfig").write_text("", encoding="utf-8")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    plain = tmp_path / "release"
    plain.mkdir()
    assert installer.default_git_url(str(plain)) == installer.DEFAULT_GIT == "https://github.com/dzyla/celeris.git"
    co = tmp_path / "co"
    subprocess.run(["git", "init", "-q", str(co)], check=True)
    g(co, "remote", "add", "origin", "https://user:tok@example.org/lab/celeris.git")
    assert installer.default_git_url(str(co)) == "https://example.org/lab/celeris.git"       # never the token


# ---- an environment with another Python is made again ----

def test_flow_says_the_environment_is_made_again(world, monkeypatch, capsys):
    os.makedirs(world["prefix"], exist_ok=True)
    installer.write_record(world["prefix"], {"source": "release", "version": "1.2.3", "complete": True,
                                             "build": {"kind": "cpu", "index": "cpu"}})
    _write(installer.env_python(world["prefix"]), "")
    _write(os.path.join(world["prefix"], "env", "old"), "3.10")
    FakeRunner.python = "3.10"
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: False)
    assert F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--no-open", "--uv", "uv",
                   "--gpu", "cpu"]) == 0
    out = capsys.readouterr().out
    assert "has Python 3.10; Celeris needs Python 3.12, so the environment will be made again" in out
    assert out.index("environment will be made again") < out.index("Continue? [Y/n]")
    venv = next(c for c in _calls() if c[1:2] == ["venv"])
    assert venv[venv.index("--python") + 1] == "3.12"
    assert not os.path.exists(os.path.join(world["prefix"], "env", "old"))
    assert json.loads(open(os.path.join(world["prefix"], "install.json"), encoding="utf-8").read())["complete"] is True


def test_pip_failure_names_an_old_python():
    assert su.python_hint((3, 12, 4)) == ""
    assert "runs Python 3.10 and Celeris requires Python 3.12: run the installer again" in su.python_hint((3, 10, 0))


def _local_commit(app, name="celeris/d.py"):
    _write(os.path.join(app, name), "w = 4\n")
    g(app, "add", "-A")
    g(app, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "local")


@pytest.mark.parametrize("retry", [(), ("--release",)])
def test_rollback_keeps_a_clone_with_local_commits(repo, capsys, retry):
    """An interrupted release-to-git switch leaves app.old; a refused retry over a clone holding a local commit stops
    without putting app.old back, so the commit is kept."""
    prefix = repo["prefix"]
    assert _run(repo) == 0
    assert _run(repo, "--git", repo["remote"]) == 0
    old = os.path.join(prefix, "app.old")
    _write(os.path.join(old, "celeris", "__init__.py"), "")               # the release copy an interruption kept
    installer.write_record(prefix, dict(source="release", version="1.2.3", complete=True),
                           name=installer._PREVIOUS_RECORD)
    installer.write_record(prefix, {**installer.read_record(prefix), "complete": False})
    _push(repo)
    _local_commit(repo["app"])
    mine = g(repo["app"], "rev-parse", "HEAD")
    capsys.readouterr()
    assert _run(repo, *retry) == 1
    out = capsys.readouterr().out
    assert "were not put back" in out
    assert g(repo["app"], "rev-parse", "HEAD") == mine and os.path.isdir(old)


def test_switch_refused_with_unpushed_branch_or_tag(repo, capsys):
    """Commits on another local branch, or only under a tag, are lost with the old clone as well: refused."""
    assert _run(repo, "--git", repo["remote"]) == 0
    g(repo["app"], "checkout", "-q", "-b", "feature")
    _local_commit(repo["app"])
    g(repo["app"], "checkout", "-q", "main")                            # main is clean and pushed
    capsys.readouterr()
    assert _run(repo, "--release") == 1
    assert "1 local commit that no remote has" in capsys.readouterr().out
    assert g(repo["app"], "rev-parse", "--verify", "feature")
    g(repo["app"], "checkout", "-q", "--detach", "feature")
    g(repo["app"], "tag", "keep")
    g(repo["app"], "checkout", "-q", "main")
    g(repo["app"], "branch", "-q", "-D", "feature")                     # only the tag holds the commit now
    assert _run(repo, "--release") == 1
    assert "1 local commit that no remote has" in capsys.readouterr().out
    assert g(repo["app"], "rev-parse", "--verify", "keep")


def test_switch_refused_when_the_check_fails(repo, monkeypatch, capsys):
    assert _run(repo, "--git", repo["remote"]) == 0
    real = installer.run_git

    def broken(args, *a, **k):
        if "rev-list" in args:
            return 128, "", "fatal: bad object"
        return real(args, *a, **k)
    monkeypatch.setattr(installer, "run_git", broken)
    capsys.readouterr()
    assert _run(repo, "--release") == 1
    assert "could not check" in capsys.readouterr().out
    assert os.path.isdir(os.path.join(repo["app"], ".git"))


def test_switch_refused_with_a_stash_or_a_detached_commit(repo, capsys):
    """A stash, or a commit on a detached HEAD, is lost with the old clone too."""
    assert _run(repo, "--git", repo["remote"]) == 0
    _write(os.path.join(repo["app"], "celeris", "__init__.py"), "x = 1\n")
    g(repo["app"], "-c", "user.name=t", "-c", "user.email=t@t", "stash", "-q")    # the work tree is clean again
    capsys.readouterr()
    assert _run(repo, "--release") == 1
    assert "local commit" in capsys.readouterr().out
    g(repo["app"], "stash", "drop", "-q")
    g(repo["app"], "checkout", "-q", "--detach")
    _local_commit(repo["app"])
    assert _run(repo, "--release") == 1
    assert "1 local commit that no remote has" in capsys.readouterr().out


def test_switch_refused_without_remote_refs_and_allowed_from_a_shallow_clone(repo, capsys):
    """No remote-tracking refs: every commit counts as unpublished (refused). A shallow clean clone of the remote
    holds nothing the remote lacks (allowed)."""
    assert _run(repo, "--git", repo["remote"]) == 0
    g(repo["app"], "remote", "remove", "origin")
    capsys.readouterr()
    assert installer.clone_would_lose(repo["app"], None)                # no remote: refused
    shallow = repo["app"] + ".shallow"
    subprocess.run(["git", "clone", "-q", "--depth", "1", "file://" + repo["remote"], shallow], check=True)
    assert installer._clone_state(shallow) is not None and g(shallow, "rev-parse", "--is-shallow-repository") == "true"
    assert installer.clone_would_lose(shallow, None) == []


def test_switch_refused_when_the_stash_check_fails(repo, monkeypatch, capsys):
    """A stash whose lookup fails (a timeout) must still refuse the replacement - one checked count of every ref."""
    assert _run(repo, "--git", repo["remote"]) == 0
    _write(os.path.join(repo["app"], "celeris", "__init__.py"), "x = 1\n")
    g(repo["app"], "-c", "user.name=t", "-c", "user.email=t@t", "stash", "-q")
    real = installer.run_git

    def broken(args, *a, **k):
        if "rev-parse" in args:
            return 124, "", ""
        return real(args, *a, **k)
    monkeypatch.setattr(installer, "run_git", broken)
    assert installer.clone_would_lose(repo["app"], None)


@pytest.mark.parametrize("inline", [False, True])
def test_git_credentials_are_redacted_from_install_log(world, monkeypatch, inline):
    monkeypatch.setattr(F, "_git_program", lambda: "git")
    url = "https://example-user:example-token@example.org/celeris.git"
    options = [f"--git={url}"] if inline else ["--git", url]
    assert _run(world, *options) == 1
    log = pathlib.Path(world["log"]).read_text(encoding="utf-8")
    assert "example-user" not in log and "example-token" not in log
    assert "https://example.org/celeris.git" in log
    assert "user name or a token" in log


def test_git_diagnostics_are_redacted_from_install_log(tmp_path, monkeypatch):
    url = "https://example-user:example-token@example.org/celeris.git"
    monkeypatch.setattr(su, "_run", lambda *a, **k: (128, "", f"fatal: unable to access {url}\n"))
    log = tmp_path / "install.log"
    installer.run_git(["fetch", "origin"], str(log), "Getting Celeris from git")
    text = log.read_text(encoding="utf-8")
    assert "example-user" not in text and "example-token" not in text
    assert "https://example.org/celeris.git" in text


@pytest.mark.parametrize("committed", [False, True])
def test_git_reinstall_refuses_local_work_with_no_remote_commits(repo, capsys, committed):
    assert _run(repo, "--git", repo["remote"]) == 0
    if committed:
        _local_commit(repo["app"])
    else:
        _write(os.path.join(repo["app"], "celeris", "__init__.py"), "# mine\n")
    head = g(repo["app"], "rev-parse", "HEAD")
    capsys.readouterr()
    assert _run(repo) == 1
    out = capsys.readouterr().out
    assert ("1 local commit" if committed else "Local changes in 1 tracked file") in out
    assert g(repo["app"], "rev-parse", "HEAD") == head


def test_failed_retry_restores_the_record_of_the_kept_app(repo, monkeypatch):
    prefix = pathlib.Path(repo["prefix"])
    assert _run(repo) == 0
    original = installer.read_record(str(prefix))
    marker = prefix / "app" / "release-marker"
    marker.touch()

    output = FakeRunner.output

    def interrupted(self, cmd, *args, **kwargs):
        if "doctor" in cmd:
            raise SystemExit("interrupted before doctor completed")
        return output(self, cmd, *args, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(FakeRunner, "output", interrupted)
        with pytest.raises(SystemExit, match="interrupted before doctor completed"):
            _run(repo, "--git", repo["remote"])

    candidate = installer.read_record(str(prefix))
    assert candidate["source"] == "git" and not candidate["complete"]
    assert not marker.exists()
    FakeRunner.doctor = {"ok": False, "problem": "The GPU test failed."}
    assert _run(repo) == 1
    assert marker.is_file()
    assert installer.read_record(str(prefix)) == {**original, "complete": False}


def test_untracked_files_hidden_by_the_users_git_settings_still_count(repo):
    """status.showUntrackedFiles=no must not hide a new file from the check that guards a checkout's removal."""
    assert _run(repo, "--git", repo["remote"]) == 0
    g(repo["app"], "config", "status.showUntrackedFiles", "no")
    _write(os.path.join(repo["app"], "notes", "mine.txt"), "work\n")
    lost = installer.clone_would_lose(repo["app"], None)
    assert lost and "notes/mine.txt" in lost[0]


def test_a_rollback_keeps_the_failed_checkout_under_a_name_of_its_own(repo, capsys):
    """Restoring app.old after a failed update never deletes a git checkout: files git does not list (ignored ones) may
    be someone's work. It stays as app.failed-<time> beside the restored app."""
    assert _run(repo, "--git", repo["remote"]) == 0
    prefix = repo["prefix"]
    _write(os.path.join(repo["app"], ".git", "info", "exclude"), "secret.dat\n")
    _write(os.path.join(repo["app"], "secret.dat"), "only copy\n")
    assert installer.clone_would_lose(repo["app"], None) == []       # git sees nothing to lose
    _write(os.path.join(prefix, "app.old", "marker"), "old")
    assert installer.restore_previous(prefix, {"version": "1.0.0", "complete": True})
    assert pathlib.Path(prefix, "app", "marker").read_text(encoding="utf-8") == "old"
    kept = [n for n in os.listdir(prefix) if n.startswith("app.failed-")]
    assert len(kept) == 1
    assert pathlib.Path(prefix, kept[0], "secret.dat").read_text(encoding="utf-8") == "only copy\n"
    assert kept[0] in capsys.readouterr().out


def test_an_interrupted_rollback_leaves_the_checkout_under_its_preserved_name(repo, monkeypatch):
    """Rollback parks the git candidate at once under app.failed-<time>: killed before app.old is put back, the
    checkout (ignored files too) is there, never in app.new, which the next install clears; the next start puts
    app.old back."""
    assert _run(repo, "--git", repo["remote"]) == 0
    prefix = repo["prefix"]
    _write(os.path.join(repo["app"], ".git", "info", "exclude"), "secret.dat\n")
    _write(os.path.join(repo["app"], "secret.dat"), "only copy\n")
    _write(os.path.join(prefix, "app.old", "marker"), "old")
    real = os.rename

    def killed(a, b):
        if str(a).endswith("app.old"):
            raise KeyboardInterrupt
        return real(a, b)
    monkeypatch.setattr(os, "rename", killed)
    with pytest.raises(KeyboardInterrupt):
        installer.restore_previous(prefix, {"version": "1.0.0", "complete": True})
    monkeypatch.setattr(os, "rename", real)
    kept = [n for n in os.listdir(prefix) if n.startswith("app.failed-")]
    assert len(kept) == 1 and not os.path.lexists(os.path.join(prefix, "app.new"))
    assert pathlib.Path(prefix, kept[0], "secret.dat").read_text(encoding="utf-8") == "only copy\n"
    installer.recover_swap(prefix, report=lambda *a: None)
    assert pathlib.Path(prefix, "app", "marker").read_text(encoding="utf-8") == "old"


def test_a_checkout_left_in_app_new_is_kept_not_cleared(repo, capsys):
    """An older Celeris interrupted mid-rollback left the checkout in app.new: the next install renames it to
    app.failed-<time> instead of clearing it."""
    assert _run(repo, "--git", repo["remote"]) == 0
    prefix = repo["prefix"]
    staged = os.path.join(prefix, "app.new")
    subprocess.run(["git", "clone", "-q", "file://" + repo["remote"], staged], check=True)
    _write(os.path.join(staged, "notes.txt"), "work\n")
    installer._clear_tree(staged, print)
    kept = [n for n in os.listdir(prefix) if n.startswith("app.failed-")]
    assert len(kept) == 1 and not os.path.lexists(staged)
    assert pathlib.Path(prefix, kept[0], "notes.txt").read_text(encoding="utf-8") == "work\n"
    assert kept[0] in capsys.readouterr().out
