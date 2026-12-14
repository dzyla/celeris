# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Upgrade, repair, an older source, and refusing while Celeris runs from the folder (CPU, no network, fake runner)."""
import os

import pytest

from celeris import install_flow as F
from celeris import installer
from test_installer_screens import FakeRunner, _main, world  # noqa: F401  (the world fixture)

DONE = {"source": "release", "build": {"kind": "cpu"}, "complete": True, "created": "2026-01-01 10:00:00",
        "updated": "2026-01-01 10:00:00", "made": [{"type": "link", "where": "/x/a"}]}


def _old(world, version, **extra):
    os.makedirs(world["prefix"], exist_ok=True)
    installer.write_record(world["prefix"], {**DONE, "version": version, **extra})


@pytest.fixture(autouse=True)
def _nothing_running(monkeypatch):
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: False)


def test_upgrade_reported_and_record_updated(world, monkeypatch, capsys):
    _old(world, "0.3.0")
    monkeypatch.setattr(F.install_shortcuts, "make", lambda *a, **k: [{"type": "link", "where": "/x/a"},
                                                                     {"type": "link", "where": "/x/b"}])
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    assert ("Celeris 0.3.0 is installed here: it will be upgraded to 1.2.3. Your projects and settings are kept."
            in out)
    assert out.index("will be upgraded") < out.index("Continue? [Y/n]")
    rec = installer.read_record(world["prefix"])
    assert rec["version"] == "1.2.3" and rec["complete"] is True
    assert rec["created"] == DONE["created"] and rec["updated"] != DONE["updated"]
    assert rec["made"] == [{"type": "link", "where": "/x/a"}, {"type": "link", "where": "/x/b"}]


def test_repair_same_version(world, capsys):
    _old(world, "1.2.3")
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    assert "Celeris 1.2.3 is installed here: it will be repaired." in out
    assert out.index("will be repaired") < out.index("Continue? [Y/n]")
    assert installer.read_record(world["prefix"])["complete"] is True


def test_older_release_asks_default_no(world, capsys):
    _old(world, "2.0.0")
    assert _main(world, "--gpu", "cpu") == 0                       # --yes takes the default, No
    out = capsys.readouterr().out
    assert "This folder has a newer Celeris (2.0.0). Replace it with 1.2.3? [y/N] n" in out
    assert "Nothing was changed." in out and FakeRunner.made == []
    assert installer.read_record(world["prefix"])["version"] == "2.0.0"


def test_older_release_yes_answer_replaces(world, monkeypatch, capsys):
    _old(world, "2.0.0")
    answers = iter(["", "y", ""])                                  # licence, replace?, continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", world["prefix"], "--source", world["source"], "--no-open", "--gpu", "cpu",
                   "--uv", "uv"]) == 0
    assert installer.read_record(world["prefix"])["version"] == "1.2.3"


@pytest.mark.parametrize("before", [None, "dry run"])
def test_a_first_install_that_stopped_can_be_run_again_or_removed(world, monkeypatch, capsys, before):
    """The failure message says "run install again": the folder it left was refused as holding other files."""
    monkeypatch.setenv("DISPLAY", ":0")          # a desktop: the menu entries' icon is in the folder too
    if before:
        assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    real = F.install_into

    def stops(prefix, *a, **k):
        for d in ("app", "env", "cache", "python"):
            os.makedirs(os.path.join(prefix, d), exist_ok=True)
        raise installer.InstallError("Installing PyTorch did not finish.")

    monkeypatch.setattr(F, "install_into", stops)
    assert _main(world, "--gpu", "cpu") == 1
    rec = installer.read_record(world["prefix"])
    assert rec["started"] and rec["complete"] is False and not rec.get("dry_run")
    capsys.readouterr()
    monkeypatch.setattr(F, "install_into", real)
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    assert "did not finish: it will be completed" in out and "is installed here" not in out
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] is True and "started" not in rec

    installer.write_record(world["prefix"], {"started": True, "version": "1.2.3", "complete": False})
    assert F.main(["--yes", "--prefix", world["prefix"], "--uninstall"]) == 0
    assert not os.path.exists(world["prefix"])


def test_dry_run_record_is_a_fresh_install(world, capsys):
    _old(world, "9.9.9", dry_run=True, complete=False)
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    out = capsys.readouterr().out
    assert "newer Celeris" not in out and "is installed here" not in out


def test_missing_old_version_is_an_upgrade(world, capsys):
    _old(world, "")
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    assert "newer Celeris" not in out and "Celeris is installed here: it will be upgraded to 1.2.3." in out


def test_replacing_newer_says_replaced(world, capsys, monkeypatch):
    _old(world, "2.0.0")
    answers = iter(["", "y", ""])
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", world["prefix"], "--source", world["source"], "--no-open", "--gpu", "cpu",
                   "--uv", "uv"]) == 0
    assert ("Celeris 2.0.0 is installed here: it will be replaced by 1.2.3. Your projects and settings are kept."
            in capsys.readouterr().out)


@pytest.mark.skipif(os.name == "nt", reason="POSIX paths in a Linux process list")
def test_ancestors_are_not_counted(monkeypatch, tmp_path):
    prefix = str(tmp_path / "Celeris")
    env = f"{prefix}/env/bin/python"
    me = 500
    _procs(monkeypatch, [(me, 400, "", "python -m celeris.install"), (400, 300, "", f"{env} uninstall.py"),
                         (300, 1, f"{env}", ""), (1, 0, "", "init")])
    assert installer.dashboard_running(prefix, "linux", own_pid=me) is False
    _procs(monkeypatch, [(me, 400, "", "python"), (400, 300, "", f"{env} x"), (300, 1, env, ""),
                         (77, 1, "", f"{env} celeris-web")])
    assert installer.dashboard_running(prefix, "linux", own_pid=me) is True


def test_version_order():
    k = installer.version_key
    assert k("0.10.0") > k("0.9.0") and k("1.2.3") == k("1.2.3") and k("1.2") < k("1.2.1")
    assert k("1.2.3rc1") != k("1.2.3") and k("1.2.3rc1") < k("1.2.3")     # PEP 440: a release candidate comes before


def test_running_dashboard_stops_with_message(world, monkeypatch, capsys):
    _old(world, "0.3.0")
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: True)
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert F.MESSAGES["dashboard_running"] in out and out.rstrip().endswith(
        "If you need help, send this file: " + world["log"])
    assert FakeRunner.made == [] and installer.read_record(world["prefix"])["version"] == "0.3.0"


def test_running_dashboard_blocks_uninstall(world, monkeypatch, capsys):
    _old(world, "1.2.3")
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: True)
    assert F.main(["--yes", "--prefix", world["prefix"], "--uninstall"]) == 1
    assert F.MESSAGES["dashboard_running"] in capsys.readouterr().out
    assert installer.read_record(world["prefix"]) is not None


# ---- dashboard_running: the process list is faked ----

def _procs(monkeypatch, procs):
    monkeypatch.setattr(installer, "_list_processes", lambda host=None: procs)


def test_detects_env_processes(monkeypatch, tmp_path):
    prefix = str(tmp_path / "My Celeris")
    env = os.path.join(prefix, "env")
    _procs(monkeypatch, [(10, 0, "/usr/bin/bash", "bash"),
                         (11, 0, "/opt/python", f"{env}/bin/python {env}/bin/celeris-web --port 8765")])
    assert installer.dashboard_running(prefix, "linux") is True
    _procs(monkeypatch, [(12, 0, f"{env}/bin/python3.12", "")])
    assert installer.dashboard_running(prefix, "linux") is True


@pytest.mark.skipif(os.name == "nt", reason="POSIX paths in a Linux process list")
def test_other_folders_and_own_process_not_counted(monkeypatch, tmp_path):
    prefix = str(tmp_path / "Celeris")
    _procs(monkeypatch, [(20, 0, "", f"{prefix}2/env/bin/python x"), (21, 0, "", f"{prefix}/env2/bin/python x"),
                         (22, 0, "", f"{prefix}/app/run.py")])
    assert installer.dashboard_running(prefix, "linux") is False
    _procs(monkeypatch, [(os.getpid(), 0, "", f"{prefix}/env/bin/python install.py")])
    assert installer.dashboard_running(prefix, "linux") is False
    assert installer.dashboard_running(prefix, "linux", own_pid=1) is True


def test_windows_paths_compare_without_case(monkeypatch, tmp_path):
    _procs(monkeypatch, [(30, 0, r"C:\USERS\ANNA\APPDATA\LOCAL\CELERIS\ENV\SCRIPTS\celeris-web.exe", "")])
    assert installer.dashboard_running(r"C:\Users\anna\AppData\Local\Celeris", "windows") is True


def test_cannot_inspect_processes_does_not_block(monkeypatch, tmp_path):
    def boom(host=None):
        raise OSError("no /proc")
    monkeypatch.setattr(installer, "_list_processes", boom)
    assert installer.dashboard_running(str(tmp_path), "linux") is False
    assert "could not look at the running programs" in (tmp_path / "install.log").read_text(encoding="utf-8")


def test_real_process_listing_runs():
    pids = [p for p, _, _, _ in installer._list_processes()]
    assert os.getpid() in pids


def test_a_dry_run_over_an_install_changes_nothing_of_it(world):      # noqa: F811
    """--dry-run prints the commands; over an install it had replaced app and marked the record as a dry run's, so the
    next installer took the folder for an empty one."""
    prefix = world["prefix"]
    assert _main(world, "--gpu", "cpu") == 0

    def tree():
        out = {}
        for root, _, files in os.walk(prefix):
            for f in files:
                if f != "install.log":
                    with open(os.path.join(root, f), "rb") as fh:
                        out[os.path.relpath(os.path.join(root, f), prefix)] = fh.read()
        return out
    with open(os.path.join(prefix, "app", "celeris", "mine.py"), "w", encoding="utf-8") as f:
        f.write("edited = True\n")
    before = tree()
    assert os.path.join("app", "celeris", "mine.py") in before and installer.read_record(prefix)["complete"] is True
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    assert tree() == before
    assert _main(world, "--uninstall", "--dry-run") == 0             # (--yes is _main's: it had removed the install)
    assert tree() == before
    with open(os.path.join(prefix, "install.json"), "w", encoding="utf-8") as f:
        f.write("{damaged")                                          # (still an install, not an empty folder)
    before = tree()
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    assert tree() == before


def _env_python(world):
    py = installer.env_python(world["prefix"])
    os.makedirs(os.path.dirname(py), exist_ok=True)
    open(py, "w").close()


@pytest.mark.parametrize("version, said, moved", [
    ("0.3.0", "PyTorch 2.9.1+cpu is updated to 2.15.0, the version this release installs.", True),
    ("1.2.3", "PyTorch 2.9.1+cpu is kept (a new install of this release gets 2.15.0).", False)])
def test_plan_names_the_torch_change(world, monkeypatch, capsys, version, said, moved):
    """Before Continue the plan says what happens to the installed PyTorch: an upgrade moves it to the release's
    version, a repair keeps it."""
    monkeypatch.setattr(installer, "macos_version", lambda: "")
    _old(world, version, build={"kind": "cpu", "index": "cpu"})
    _env_python(world)
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    assert said in out and out.index(said) < out.index("Continue? [Y/n]")
    torch = [c for r in FakeRunner.made for c in r.calls if "install" in c and "torch==2.15.0" in c]
    assert bool(torch) == moved


def _old_app(world, version):
    _old(world, version)
    app = os.path.join(world["prefix"], "app")
    os.makedirs(app, exist_ok=True)
    with open(os.path.join(app, "marker"), "w", encoding="utf-8") as f:
        f.write(version)


def test_upgrade_drops_the_kept_files_after_the_test(world):
    _old_app(world, "0.3.0")
    assert _main(world, "--gpu", "cpu") == 0
    assert not os.path.exists(os.path.join(world["prefix"], "app.old"))
    assert not os.path.exists(os.path.join(world["prefix"], "app", "marker"))


@pytest.mark.parametrize("how", ["gpu test", "dependencies"])
def test_a_failed_upgrade_puts_the_old_files_back_marked_unfinished(world, monkeypatch, capsys, how):
    """The new release fails its GPU test or a dependency step: the old app goes back, and since the attempt may have
    changed the environment, the record is the old version marked unfinished (never complete)."""
    _old_app(world, "0.3.0")
    if how == "gpu test":
        FakeRunner.doctor = {"ok": False, "problem": "The GPU ran out of memory.", "fix": ""}
    else:
        real = FakeRunner.run

        def fails(self, cmd, step, on_line=None):
            if "-e" in cmd:
                raise installer.InstallError("Installing Celeris did not finish.")
            return real(self, cmd, step, on_line)
        monkeypatch.setattr(FakeRunner, "run", fails)
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert "The files of Celeris 0.3.0, installed here before, were put back" in out and "run install again" in out
    assert open(os.path.join(world["prefix"], "app", "marker"), encoding="utf-8").read() == "0.3.0"
    assert not os.path.exists(os.path.join(world["prefix"], "app.old"))
    rec = installer.read_record(world["prefix"])
    assert rec["version"] == "0.3.0" and rec["complete"] is False


def test_a_gpu_fallback_that_cannot_finish_puts_the_old_files_back(world, capsys):
    """An AMD GPU run by override fails its test, and the CPU build's index cannot be reached: the first attempt's
    app.old (the old release) goes back; the failed GPU test stays recorded so the next run takes the CPU build."""
    from test_installer_screens import _igpu, _linux
    from celeris.install_survey import network_urls
    _old_app(world, "0.3.0")
    world["system"] = _linux([_igpu()])
    world["net"][network_urls("cpu")[0]] = "offline"
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}           # PyTorch fell back to the CPU on the ROCm build
    assert _main(world) == 1
    out = capsys.readouterr().out
    assert "were put back" in out and "works on the processor with the GPU build" not in out
    assert open(os.path.join(world["prefix"], "app", "marker"), encoding="utf-8").read() == "0.3.0"
    rec = installer.read_record(world["prefix"])
    assert rec["version"] == "0.3.0" and rec["complete"] is False and rec["gpu_fallback"]["arch"] == "gfx1103"


def test_retry_repairs_torch_replaced_by_a_failed_cpu_install(world, monkeypatch):
    from celeris.install_survey import GPU
    from test_installer_screens import _linux

    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    world["system"] = _linux([GPU("nvidia", "GTX 1080", 8.0, "550.54.15", "6.1")])
    _old_app(world, "0.3.0")
    _old(world, "0.3.0", build={"kind": "cuda", "index": "cu126"})
    _env_python(world)
    installed = "2.14.1+cu126"
    run, output = FakeRunner.run, FakeRunner.output

    def install_torch(self, cmd, step, on_line=None):
        nonlocal installed
        if step == "Installing PyTorch":
            version = next(arg.split("==")[1] for arg in cmd if arg.startswith("torch=="))
            installed = version + "+" + cmd[cmd.index("--index-url") + 1].rsplit("/", 1)[-1]
        return run(self, cmd, step, on_line)

    def read_torch(self, cmd, step, **kw):
        if step in ("Reading the installed PyTorch", "Reading the PyTorch version"):
            return installed + "\n"
        if "doctor" in cmd:
            return '{"ok": true, "kind": "cuda"}' if installed.endswith("+cu126") else '{"ok": false}'
        return output(self, cmd, step, **kw)

    monkeypatch.setattr(FakeRunner, "run", install_torch)
    monkeypatch.setattr(FakeRunner, "output", read_torch)
    assert _main(world, "--gpu", "cpu") == 1
    assert installed.endswith("+cpu")
    assert installer.read_record(world["prefix"])["build"]["index"] == "cu126"
    assert _main(world) == 0
    assert installed.endswith("+cu126")
    assert installer.read_record(world["prefix"])["complete"] is True


def test_interactive_repair_keeps_cpu_at_the_selected_mac_folder(world, monkeypatch):
    from celeris.install_survey import GPU, System

    monkeypatch.delenv("CELERIS_DEVICE", raising=False)
    world["system"] = System("macos", "macOS 15.0", "arm64", False, None, "Apple M1", 8, 32.0, None,
                             [GPU("apple", "Apple M1", 0.0, "", "")])
    _old(world, "1.2.3", build={"kind": "cpu", "index": "cpu", "env": {"CELERIS_DEVICE": "cpu"}})
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F.Console, "ask", lambda self, prompt, default, **kw:
                        world["prefix"] if kw.get("kind") == "folder" else default)

    assert F.main(["--source", world["source"], "--no-open", "--uv", "uv"]) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == "cpu"
    assert FakeRunner.made[-1].env["CELERIS_DEVICE"] == "cpu"


def test_interactive_linux_install_shows_summary_and_licence_before_folder(world, monkeypatch):
    prompts = []

    def answer(self, prompt, default, **kw):
        kind = kw.get("kind")
        prompts.append(kind)
        return world["prefix"] if kind == "folder" else default

    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F.Console, "summary", lambda *a, **kw: prompts.append("summary"))
    monkeypatch.setattr(F.Console, "ask", answer)
    assert F.main(["--source", world["source"], "--no-open", "--uv", "uv"]) == 0
    assert prompts.index("summary") < prompts.index("accept") < prompts.index("folder")


def test_version_key_orders_as_pep_440():
    order = ["0.3.9", "0.4.0", "0.4.1.dev1", "0.4.1a1", "0.4.1b2", "0.4.1rc1", "0.4.1", "0.4.1.post1", "0.4.2.dev0",
             "0.4.2", "0.4.10", "1!0.1"]
    keys = [installer.version_key(v) for v in order]
    assert keys == sorted(keys) and len(set(keys)) == len(keys)
    assert installer.version_key("0.4") == installer.version_key("0.4.0") == installer.version_key("v0.4.0")
    assert installer.version_key("0.4.1+cu130") == installer.version_key("0.4.1")
    assert installer.version_key("garbage") < installer.version_key("0.0.1")
    try:
        from packaging.version import Version
    except ImportError:
        return
    assert sorted(order, key=Version) == sorted(order, key=installer.version_key)


@pytest.mark.parametrize("uninstall", [False, True])
def test_installer_preserves_projects_in_app_trees(world, capsys, uninstall):
    from pathlib import Path

    prefix = Path(world["prefix"])
    _old_app(world, "0.3.0")
    for tree in ("app", "app.old", "app.new"):
        project = prefix / tree / "nested" / tree
        project.mkdir(parents=True)
        (project / "project.db").write_text(tree, encoding="utf-8")
        (project / "data.txt").write_text("project data", encoding="utf-8")
    if uninstall:
        assert _main(world, "--uninstall") == 0
    else:
        assert _main(world, "--gpu", "cpu") == 0
        assert (prefix / "app" / "celeris" / "a.py").is_file()
    out = capsys.readouterr().out
    kept = {p.read_text(encoding="utf-8"): p for p in prefix.rglob("project.db")}
    assert set(kept) == {"app", "app.old", "app.new"}
    for db in kept.values():
        assert db.with_name("data.txt").read_text(encoding="utf-8") == "project data"
        assert str(db.parent) in out


def test_uninstall_preserves_mixed_case_project_database(world):
    from pathlib import Path

    prefix = Path(world["prefix"])
    _old_app(world, "0.3.0")
    db = prefix / "app" / "data" / "Project.DB"
    db.parent.mkdir()
    db.write_bytes(b"project data")
    assert _main(world, "--uninstall") == 0
    kept, = prefix.rglob("Project.DB")
    assert kept.read_bytes() == b"project data"
