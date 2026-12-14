# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Shortcuts, PATH, the Windows Settings > Apps entry and uninstall (celeris/install_shortcuts.py, install_flow
--uninstall, `celeris uninstall`): files in a temporary home, Windows / WSL commands recorded by a fake `run` (CPU, no
network, nothing outside tmp_path is touched)."""
import base64
import ntpath
import os
import shlex
import subprocess

import pytest

from celeris import install_flow as F
from celeris import install_shortcuts as S
from celeris import installer
from celeris.install_survey import System

posix_only = pytest.mark.skipif(os.name == "nt", reason="POSIX files, modes and symlinks")
ODD = "Cel eris José O’Brien's"         # a space, a non-ASCII letter, a typographic and a plain apostrophe


def _system(os_name, wsl=False, cluster=None):
    return System(os_name, os_name, "x86_64", wsl, cluster, "", 4, 32.0, None, [])


class FakeRun:
    """Records each command; answers with codes[i] (default 0)."""

    def __init__(self, codes=None):
        self.cmds, self.codes = [], list(codes or [])

    def __call__(self, cmd):
        self.cmds.append(list(cmd))
        return self.codes.pop(0) if self.codes else 0

    def scripts(self):
        return [S.script_of(c) for c in self.cmds]


def _prefix(tmp_path):
    p = tmp_path / ODD / "Celeris"
    (p / "env" / "bin").mkdir(parents=True)
    return str(p)


def _no_celeris_env(tmp_path, **kw):
    empty = tmp_path / "emptybin"
    empty.mkdir(exist_ok=True)
    return {"PATH": str(empty), **kw}


def _desktop_argv(value: str) -> list[str]:
    """An Exec value read as the Desktop Entry spec says: string escapes, then quoting, then %%."""
    s, i, out = "", 0, []
    while i < len(value):                       # the string-level escapes of a desktop file value
        if value[i] == "\\" and i + 1 < len(value):
            s += {"s": " ", "n": "\n", "t": "\t", "r": "\r", "\\": "\\"}.get(value[i + 1], "\\" + value[i + 1])
            i += 2
        else:
            s += value[i]
            i += 1
    arg, quoted, i, have = "", False, 0, False
    while i < len(s):
        c = s[i]
        if quoted:
            if c == "\\":
                assert s[i + 1] in '"`$\\'
                arg += s[i + 1]
                i += 2
                continue
            if c == '"':
                quoted = False
            else:
                arg += c
        elif c == '"':
            quoted, have = True, True
        elif c == " ":
            if have:
                out.append(arg)
            arg, have = "", False
        else:
            assert c not in "\t\n\"'\\><~|&;$*?#()`", f"unquoted reserved character in {value!r}"
            arg, have = arg + c, True
        i += 1
    if have:
        out.append(arg)
    return [a.replace("%%", "%") for a in out]


def _desktop_exec(path):
    with open(path, encoding="utf-8") as f:
        return next(ln[5:].rstrip("\n") for ln in f if ln.startswith("Exec="))


@posix_only
def test_macos_command_files(tmp_path):
    prefix, home = _prefix(tmp_path), str(tmp_path / "home")
    made = S.make(prefix, _system("macos"), home, FakeRun(), env=_no_celeris_env(tmp_path))
    apps = os.path.join(home, "Applications")
    start, stop = os.path.join(apps, "Celeris.command"), os.path.join(apps, "Uninstall Celeris.command")
    assert {"type": "shortcut", "where": start} in made and {"type": "shortcut", "where": stop} in made
    for p in (start, stop):
        assert os.stat(p).st_mode & 0o777 == 0o755
    # the files really run the environment's programs with these paths: fake programs echo their arguments
    for name in ("celeris-web", "python"):
        prog = os.path.join(prefix, "env", "bin", name)
        with open(prog, "w", encoding="utf-8") as f:
            f.write('#!/bin/sh\nprintf "%s|" "$0" "$@" "${PYTHONPATH-unset}"\n')
        os.chmod(prog, 0o755)
    env = {**os.environ, "PYTHONPATH": "/elsewhere"}
    out = subprocess.run(["sh", start], capture_output=True, text=True, env=env).stdout
    assert out == f"{os.path.join(prefix, 'env', 'bin', 'celeris-web')}|--open|unset|"
    out = subprocess.run(["sh", stop], capture_output=True, text=True, env=env).stdout
    py = os.path.join(prefix, "env", "bin", "python")
    assert out == f"{py}|-I|-m|celeris.installer|--uninstall|--prefix|{prefix}|unset|"


@posix_only
def test_linux_desktop_entries_only_with_display(tmp_path):
    prefix, home = _prefix(tmp_path), str(tmp_path / "home")
    apps = os.path.join(home, ".local", "share", "applications")
    made = S.make(prefix, _system("linux"), home, FakeRun(), env=_no_celeris_env(tmp_path))
    assert not os.path.exists(apps) and all(m["type"] == "link" for m in made)
    # cluster mode: a login node reached with ssh -X has DISPLAY, but no desktop
    S.make(prefix, _system("linux", cluster="slurm"), home, FakeRun(), env=_no_celeris_env(tmp_path, DISPLAY=":0"),
           cluster=True)
    assert not os.path.exists(apps)
    # a workstation that has a scheduler's commands (and its own GPU) is no login node: its menu gets the entries
    made = S.make(prefix, _system("linux", cluster="slurm"), home, FakeRun(),
                  env=_no_celeris_env(tmp_path, DISPLAY=":0"))
    assert {"type": "shortcut", "where": os.path.join(apps, "celeris.desktop")} in made
    S.remove(made, FakeRun(), _system("linux"), prefix)
    xdg = str(tmp_path / "xdg data")
    made = S.make(prefix, _system("linux"), home, FakeRun(),
                  env=_no_celeris_env(tmp_path, WAYLAND_DISPLAY="wayland-0", XDG_DATA_HOME=xdg))
    start = os.path.join(xdg, "applications", "celeris.desktop")
    stop = os.path.join(xdg, "applications", "celeris-uninstall.desktop")
    assert {"type": "shortcut", "where": start} in made and {"type": "shortcut", "where": stop} in made
    argv = _desktop_argv(_desktop_exec(start))
    assert argv[-2:] == [os.path.join(prefix, "env", "bin", "celeris-web"), "--open"]
    assert argv[0] == "env" and "PYTHONPATH" in argv
    argv = _desktop_argv(_desktop_exec(stop))
    i = argv.index("-c")                        # sh -c '<script>' <python> <prefix>: the paths are arguments
    assert argv[i + 2:] == [os.path.join(prefix, "env", "bin", "python"), prefix]
    assert '"$0" -I -m celeris.installer --uninstall --prefix "$1"' in argv[i + 1]
    with open(start, encoding="utf-8") as f:
        text = f.read()
    assert text.startswith("[Desktop Entry]\n") and "Name=Celeris\n" in text and "Type=Application\n" in text


def test_desktop_arg_quoting():
    for s in ("/plain/path", "/a b/c", "/a\\b", '/q"uote', "/d$ollar", "/back`tick", "/per%cent", "/it's", "/é ü"):
        assert _desktop_argv(S.desktop_arg(s)) == [s]
    assert S.desktop_arg("/plain/path") == "/plain/path"


@posix_only
def test_links_skipped_when_celeris_on_path(tmp_path):
    prefix, home = _prefix(tmp_path), str(tmp_path / "home")
    made = S.make(prefix, _system("linux"), home, FakeRun(), env=_no_celeris_env(tmp_path))
    bin_ = os.path.join(home, ".local", "bin")
    for name in ("celeris", "celeris-web"):
        link = os.path.join(bin_, name)
        assert {"type": "link", "where": link} in made
        assert os.readlink(link) == os.path.join(prefix, "env", "bin", name)
    other = tmp_path / "other bin"
    other.mkdir()
    (other / "celeris").write_text("#!/bin/sh\n", encoding="utf-8")
    os.chmod(other / "celeris", 0o755)
    home2 = str(tmp_path / "home2")
    made = S.make(prefix, _system("linux"), home2, FakeRun(), env={"PATH": str(other)})
    assert made == [] and not os.path.exists(os.path.join(home2, ".local", "bin"))


def _decoded(cmd):
    i = cmd.index("-EncodedCommand")
    return base64.b64decode(cmd[i + 1]).decode("utf-16-le")


def _ps(s):
    for q in "'‘’‚‛":
        s = s.replace(q, q + q)
    return f"'{s}'"


def _scripts(prefix):
    """env/Scripts with the programs make() copies to bin (Windows)."""
    scripts = os.path.join(prefix, "env", "Scripts")
    os.makedirs(scripts)
    for name in S.LAUNCHERS + ("python.exe", "pip.exe"):
        with open(os.path.join(scripts, name), "w", encoding="utf-8") as f:
            f.write(name)


def test_windows_powershell_script_text(tmp_path):
    prefix, home = str(tmp_path / ODD), str(tmp_path / "home José")
    os.makedirs(prefix)
    _scripts(prefix)
    run = FakeRun()
    failed = []
    made = S.make(prefix, _system("windows"), home, run, env={"SystemRoot": r"C:\Windows"}, version="1.2.3",
                  failed=failed)
    assert failed == []
    web = ntpath.join(prefix, "env", "Scripts", "celeris-web.exe")
    bat = ntpath.join(prefix, "uninstall.bat")
    scripts = ntpath.join(prefix, "env", "Scripts")
    bin_ = ntpath.join(prefix, "bin")
    for cmd in run.cmds:                        # no path on any command line: only the encoded script
        assert cmd[0] == r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"
        assert "-NoProfile" in cmd and "-NonInteractive" in cmd and cmd[-2] == "-EncodedCommand"
        assert not any(prefix in c or "José" in c for c in cmd)
        assert S.script_of(cmd) == _decoded(cmd)
    text = "\n".join(run.scripts())
    for p in (web, bat, bin_, home, prefix):
        assert _ps(p) in text                   # every path single-quoted, every apostrophe doubled
    for raw in ("O’Brien", "Brien's"):
        assert raw not in text
    assert "[Environment]::GetFolderPath('Desktop')" in text and "[Environment]::GetFolderPath('Programs')" in text
    assert "WScript.Shell" in text and "'--open'" in text
    assert r"'HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Celeris'" in text
    for name, value in (("DisplayName", "'Celeris'"), ("DisplayVersion", "'1.2.3'"), ("Publisher", "'Celeris'"),
                        ("InstallLocation", _ps(prefix)), ("UninstallString", _ps(f'"{bat}"'))):
        assert f"-Name '{name}' -Value {value} -PropertyType String" in text
    for name in ("NoModify", "NoRepair"):
        assert f"-Name '{name}' -Value 1 -PropertyType DWord" in text
    assert {"type": "shortcut", "where": "{Desktop}\\Celeris.lnk"} in made
    assert {"type": "shortcut", "where": "{Programs}\\Celeris.lnk"} in made
    assert {"type": "shortcut", "where": "{Programs}\\Uninstall Celeris.lnk"} in made
    assert {"type": "path", "where": bin_} in made and not any(m["where"] == scripts for m in made)
    # bin holds only Celeris' programs: the PATH entry does not put the environment's python.exe / pip.exe first
    assert sorted(os.listdir(os.path.join(prefix, "bin"))) == sorted(S.LAUNCHERS)
    for name in S.LAUNCHERS:
        copy = os.path.join(prefix, "bin", name)
        assert {"type": "file", "where": copy} in made and open(copy, encoding="utf-8").read() == name
    assert {"type": "uninstall_entry", "where": S.UNINSTALL_KEY} in made
    assert {"type": "file", "where": os.path.join(prefix, "uninstall.bat")} in made
    with open(os.path.join(prefix, "uninstall.bat"), "rb") as f:
        b = f.read()
    assert b.startswith(b"@echo off\r\nchcp 65001") and b"\r\n" in b and b"\n" not in b.replace(b"\r\n", b"")
    t = b.decode("utf-8")
    assert f'"{ntpath.join(scripts, "python.exe")}" -I -m celeris.installer --uninstall --prefix "{prefix}"' in t
    assert "pause" in t


def test_windows_path_entry_only_when_absent_and_failures_kept(tmp_path):
    prefix = str(tmp_path / "Celeris")
    os.makedirs(prefix)
    _scripts(prefix)
    # order of commands: desktop, Start menu, uninstall shortcut, PATH, Settings entry
    run = FakeRun([1, 0, 0, S.ALREADY, 0])
    failed = []
    made = S.make(prefix, _system("windows"), str(tmp_path), run, env={}, version="1", failed=failed)
    assert not any(m["type"] == "path" for m in made)               # the entry was there: not ours to remove
    assert {"type": "shortcut", "where": "{Desktop}\\Celeris.lnk"} not in made
    assert [w for w, _ in failed] == ["the desktop shortcut"]


def test_windows_no_programs_no_path_entry(tmp_path):
    """Nothing to copy into bin (the environment has no Scripts): no PATH entry to an empty folder; named as failed."""
    prefix = str(tmp_path / "Celeris")
    os.makedirs(prefix)
    run, failed = FakeRun(), []
    made = S.make(prefix, _system("windows"), str(tmp_path), run, env={}, version="1", failed=failed)
    assert not any(m["type"] == "path" for m in made)
    assert not any("$k.SetValue('Path'" in (S.script_of(c) or "") for c in run.cmds)
    assert [w for w, _ in failed] == [f"the program {n} in {os.path.join(prefix, 'bin')}" for n in S.LAUNCHERS]


def test_windows_launchers_removed_with_the_install(tmp_path):
    prefix = str(tmp_path / "Celeris")
    os.makedirs(prefix)
    _scripts(prefix)
    made = S.make(prefix, _system("windows"), str(tmp_path), FakeRun(), env={}, version="1")
    S.remove(made, FakeRun(), _system("windows"), prefix, env={"SystemRoot": r"C:\Windows"})
    assert os.listdir(os.path.join(prefix, "bin")) == []
    assert "bin" in installer.LAYOUT                    # the folder goes with the install


def test_wsl_windows_shortcut_through_powershell(tmp_path):
    prefix, home = _prefix(tmp_path), str(tmp_path / "home")
    winbin = tmp_path / "win bin"
    winbin.mkdir()
    ps = winbin / "powershell.exe"
    ps.write_text("", encoding="utf-8")
    os.chmod(ps, 0o755)
    run = FakeRun()
    made = S.make(prefix, _system("linux", wsl=True), home, run,
                  env={"PATH": str(winbin), "WSL_DISTRO_NAME": "Ubuntu-24.04"})
    assert len(run.cmds) == 1 and run.cmds[0][0] == str(ps)
    script = run.scripts()[0]
    web = os.path.join(prefix, "env", "bin", "celeris-web")
    assert "wsl.exe" in script and _ps(f"-d Ubuntu-24.04 --cd ~ -- {shlex.quote(web)} --open") in script
    assert {"type": "shortcut", "where": "{Desktop}\\Celeris (WSL).lnk"} in made


@posix_only
def test_remove_only_what_was_made(tmp_path):
    prefix, home = _prefix(tmp_path), str(tmp_path / "home")
    xdg = str(tmp_path / "xdg")
    made = S.make(prefix, _system("linux"), home, FakeRun(), env=_no_celeris_env(tmp_path, DISPLAY=":0",
                                                                                     XDG_DATA_HOME=xdg))
    apps = os.path.join(xdg, "applications")
    foreign = os.path.join(apps, "other.desktop")
    with open(foreign, "w", encoding="utf-8") as f:
        f.write("[Desktop Entry]\nExec=/usr/bin/other\n")
    # a link the user pointed elsewhere since: not ours any more
    web_link = os.path.join(home, ".local", "bin", "celeris-web")
    os.remove(web_link)
    os.symlink("/usr/bin/true", web_link)
    failed = []
    S.remove(made, FakeRun(), _system("linux"), prefix, failed=failed)
    assert failed == []
    assert os.listdir(apps) == ["other.desktop"]
    assert not os.path.lexists(os.path.join(home, ".local", "bin", "celeris"))
    assert os.readlink(web_link) == "/usr/bin/true"


def test_remove_windows_items_checks_and_exact_entry(tmp_path):
    prefix = str(tmp_path / ODD)
    scripts = ntpath.join(prefix, "env", "Scripts")
    made = [{"type": "shortcut", "where": "{Desktop}\\Celeris.lnk"}, {"type": "path", "where": scripts},
            {"type": "uninstall_entry", "where": S.UNINSTALL_KEY}, {"type": "lane", "where": "x"}]
    run = FakeRun()
    S.remove(made, run, _system("windows"), prefix, env={"SystemRoot": r"C:\Windows"})
    assert len(run.cmds) == 3                   # a type it does not know (a lane) is left alone
    lnk, path, entry = run.scripts()
    assert "GetFolderPath('Desktop')" in lnk and "'Celeris.lnk'" in lnk and _ps(prefix) in lnk
    assert "TargetPath.StartsWith" in lnk and "Remove-Item" in lnk
    assert _ps(scripts) in path and "DoNotExpandEnvironmentNames" in path
    assert "$k.DeleteValue('Path')" in path     # a user PATH left empty is removed, never written as ''
    assert "InstallLocation" in entry and _ps(prefix) in entry
    failed = []
    S.remove(made[:1], FakeRun([1]), _system("windows"), prefix, failed=failed)
    assert failed == [('the shortcut "Celeris" on the desktop', "PowerShell exit 1")]


def _installed(tmp_path, home):
    """A release install in a temporary prefix, its shortcuts made in a temporary home (Linux desktop)."""
    prefix = _prefix(tmp_path)
    for d in ("app/celeris", "python/cpython-3.12", "cache/wheels"):
        os.makedirs(os.path.join(prefix, d))
    for name in ("uv", "install.log", "env/bin/celeris", "env/bin/celeris-web", "env/bin/python"):
        with open(os.path.join(prefix, name), "w", encoding="utf-8") as f:
            f.write("x\n")
    made = S.make(prefix, _system("linux"), home, FakeRun(),
                  env=_no_celeris_env(tmp_path, DISPLAY=":0", XDG_DATA_HOME=os.path.join(home, "xdg")))
    installer.write_record(prefix, {"version": "1.2.3", "complete": True, "made": made})
    return prefix, made


@posix_only
def test_uninstall_keeps_projects_and_config(tmp_path, monkeypatch, capsys):
    home = str(tmp_path / "home")
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)          # (~ on Windows)
    prefix, made = _installed(tmp_path, home)
    config = os.path.join(home, ".config", "celeris", "projects.json")
    project = os.path.join(home, "projects", "p1", "project.db")
    for p in (config, project):
        os.makedirs(os.path.dirname(p))
        with open(p, "w", encoding="utf-8") as f:
            f.write("{}")
    assert F.main(["--uninstall", "--prefix", prefix, "--yes"]) == 0
    out = capsys.readouterr().out
    assert not os.path.exists(prefix)
    assert open(config, encoding="utf-8").read() == "{}" and open(project, encoding="utf-8").read() == "{}"
    assert not any(os.path.lexists(m["where"]) for m in made)
    assert out.rstrip().splitlines()[-1] == " Celeris is removed."
    assert "Traceback" not in out


@posix_only
def test_uninstall_keeps_what_the_installer_did_not_make(tmp_path, monkeypatch, capsys):
    home = str(tmp_path / "home")
    monkeypatch.setenv("HOME", home)
    monkeypatch.setenv("USERPROFILE", home)          # (~ on Windows)
    prefix, _ = _installed(tmp_path, home)
    os.makedirs(os.path.join(prefix, "my projects", "p1"))
    assert F.main(["--uninstall", "--prefix", prefix, "--yes"]) == 0
    assert sorted(os.listdir(prefix)) == ["my projects"]
    out = capsys.readouterr().out
    assert "my projects" in out and out.rstrip().endswith("Celeris is removed.")


def test_uninstall_asks_default_no(tmp_path, monkeypatch, capsys):
    prefix = str(tmp_path / "Celeris")
    installer.write_record(prefix, {"version": "1.2.3", "complete": True, "made": []})
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: "\n")
    assert F.main(["--uninstall", "--prefix", prefix]) == 1
    out = capsys.readouterr().out
    assert f"Remove Celeris from {prefix}? Your projects and data are not touched. [y/N] " in out
    assert os.path.exists(os.path.join(prefix, "install.json")) and "Nothing was removed." in out


def test_uninstall_without_terminal_or_yes(tmp_path, monkeypatch, capsys):
    prefix = str(tmp_path / "Celeris")
    installer.write_record(prefix, {"version": "1.2.3", "complete": True, "made": []})
    monkeypatch.setattr(F, "_terminal_ok", lambda: False)
    assert F.main(["--uninstall", "--prefix", prefix]) == 1
    out = capsys.readouterr().out
    assert ("Nothing was removed: run the uninstall from a terminal, or with --yes to remove Celeris without "
            "asking.") in out and "accept the defaults" not in out
    assert os.path.exists(os.path.join(prefix, "install.json"))


def test_inside_prefix_includes_the_prefix_itself(tmp_path):
    prefix = str(tmp_path / "Celeris")
    assert F._inside(prefix, prefix) and F._inside(os.path.join(prefix, "env"), prefix)
    assert not F._inside(prefix + "2", prefix) and not F._inside(str(tmp_path), prefix)


def test_uninstall_without_record(tmp_path, capsys):
    prefix = str(tmp_path / "not celeris")
    os.makedirs(prefix)
    assert F.main(["--uninstall", "--prefix", prefix, "--yes"]) == 1
    out = capsys.readouterr().out
    assert prefix in out and "Traceback" not in out and os.path.isdir(prefix)


def test_windows_cleanup_command_after_exit(tmp_path):
    prefix = r"C:\Users\José O'Brien\AppData\Local\Cel 100%"
    cmd = installer.deferred_removal(prefix, [("env", True), ("install.json", False)])
    assert cmd.startswith('cmd.exe /d /s /c "ping -n 4 127.0.0.1 >nul')
    assert f'rmdir /s /q "{prefix}\\env"'.replace("%", "%%") not in cmd     # % is not doubled for cmd /c
    assert f'rmdir /s /q "{prefix}\\env"' in cmd and f'del /f /q "{prefix}\\install.json"' in cmd
    assert cmd.endswith(f'rmdir "{prefix}""')    # the folder itself only when empty


def test_celeris_uninstall_command(tmp_path, monkeypatch, capsys):
    from celeris import cli, selfupdate
    prefix = tmp_path / "Celeris"
    (prefix / "app").mkdir(parents=True)
    monkeypatch.setattr(selfupdate, "package_root", lambda: str(prefix / "app"))
    with pytest.raises(SystemExit) as e:
        cli.main(["uninstall"])
    assert e.value.code == 1
    assert capsys.readouterr().out.strip() == ("This Celeris was not installed by the installer; remove it the way it "
                                               "was installed.")
    installer.write_record(str(prefix), {"version": "1", "made": []})
    seen = []
    monkeypatch.setattr(F, "main", lambda argv: seen.append(argv) or 0)
    with pytest.raises(SystemExit) as e:
        cli.main(["uninstall"])
    assert e.value.code == 0 and seen == [["--uninstall", "--prefix", str(prefix)]]


def test_shortcuts_carry_the_celeris_icon(tmp_path):
    """Every shortcut shows the Celeris icon (web/celeris.ico / celeris.png, copied into the install and removed with
    it): Windows .lnk IconLocation and the Settings > Apps DisplayIcon, the WSL .lnk through \\\\wsl$, Linux .desktop
    Icon=, macOS through NSWorkspace (osascript)."""
    from PIL import Image
    web = os.path.join(os.path.dirname(S.__file__), "web")
    assert Image.open(os.path.join(web, "celeris.ico")).info["sizes"] >= {(16, 16), (32, 32), (48, 48), (256, 256)}
    assert Image.open(os.path.join(web, "celeris.png")).size == (256, 256)
    # Windows
    prefix, home = str(tmp_path / "win"), str(tmp_path / "home")
    os.makedirs(prefix)
    _scripts(prefix)
    run = FakeRun()
    made = S.make(prefix, _system("windows"), home, run, env={"SystemRoot": r"C:\Windows"}, version="1")
    ico = os.path.join(prefix, "celeris.ico")
    assert {"type": "file", "where": ico} in made and os.path.getsize(ico) > 1000
    text = "\n".join(run.scripts())
    assert text.count(f"$s.IconLocation = {_ps(ico + ',0')}") == 3
    assert f"-Name 'DisplayIcon' -Value {_ps(ico)} -PropertyType String" in text
    # WSL
    winbin = tmp_path / "win bin"
    winbin.mkdir()
    (winbin / "powershell.exe").write_text("", encoding="utf-8")
    os.chmod(winbin / "powershell.exe", 0o755)
    run = FakeRun()
    lp = _prefix(tmp_path)
    S.make(lp, _system("linux", wsl=True), home, run, env={"PATH": str(winbin), "WSL_DISTRO_NAME": "Ubuntu-24.04"})
    unc = "\\\\wsl$\\Ubuntu-24.04" + os.path.join(lp, "celeris.ico").replace("/", "\\")
    assert f"$s.IconLocation = {_ps(unc + ',0')}" in run.scripts()[0]
    if os.name == "nt":                              # (a desktop entry's Icon escapes the backslashes of a Windows path)
        return
    # Linux desktop entries
    made = S.make(lp, _system("linux"), home, FakeRun(), env=_no_celeris_env(tmp_path, DISPLAY=":0"))
    png = os.path.join(lp, "celeris.png")
    entry = open(os.path.join(home, ".local", "share", "applications", "celeris.desktop"), encoding="utf-8").read()
    assert f"Icon={png}\n" in entry and {"type": "file", "where": png} in made
    # macOS: one osascript per .command file, the paths as JSON strings
    run = FakeRun()
    S.make(lp, _system("macos"), home, run, env=_no_celeris_env(tmp_path))
    osa = [c for c in run.cmds if c[0] == "osascript"]
    assert len(osa) == 2 and all(c[1:4] == ["-l", "JavaScript", "-e"] for c in osa)
    import json
    assert json.dumps(png) in osa[0][4] and "Celeris.command" in osa[0][4]      # (JSON: non-ASCII escaped, as JS reads it)
    failed = []
    S.make(lp, _system("macos"), home, FakeRun([1, 1]), env=_no_celeris_env(tmp_path), failed=failed)
    assert [f[0] for f in failed] == ["the icon of Celeris.command", "the icon of Uninstall Celeris.command"]
