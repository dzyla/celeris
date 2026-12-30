# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Release bootstrap scripts (install.sh / .command / .bat / .ps1): POSIX syntax, arguments passed through unchanged to
`python -m celeris.installer`, the uv choice, plain messages, line endings and file modes. CPU, no network: a stub `uv`
on PATH prints what it was given."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SH = shutil.which("sh")
posix = pytest.mark.skipif(os.name == "nt" or SH is None, reason="POSIX sh scripts (install.bat / .ps1 on Windows)")

SHOWN = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "UV_PYTHON_INSTALL_DIR", "UV_CACHE_DIR", "UV",
         "UV_PYTHON_DOWNLOADS", "UV_NATIVE_TLS", "UV_SYSTEM_CERTS", "UV_HTTP_TIMEOUT", "UV_PYTHON_PREFERENCE", "CELERIS_INSTALL_CWD")
STUB = ("#!/bin/sh\n"
        'if [ "$1" = "--version" ]; then echo "uv VERSION (stub)"; exit 0; fi\n'
        "printf 'cwd=%s\\n' \"$(pwd)\"\n"
        + "".join(f"printf '{v}=%s\\n' \"${{{v}-unset}}\"\n" for v in SHOWN)
        + "for a in \"$@\"; do printf 'arg=%s\\n' \"$a\"; done\n"
        "exit 7\n")
RUN = ["run", "--isolated", "--no-config", "--no-project", "--python", "3.12", "--", "python", "-m", "celeris.installer"]


def _stub(folder: Path, version: str = "0.9.2") -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / "uv"
    p.write_text(STUB.replace("VERSION", version), encoding="utf-8")
    p.chmod(0o755)
    return p


def _release(tmp_path: Path) -> Path:
    """An unpacked release folder whose path has a space and a non-ASCII letter."""
    rel = tmp_path / "Celeris release é"
    rel.mkdir()
    for name in ("install.sh", "install.command"):
        shutil.copy2(ROOT / name, rel / name)
    (rel / "celeris").mkdir()
    (rel / "celeris" / "installer.py").write_text("", encoding="utf-8")
    return rel


def _env(path: str, **extra) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("UV")}
    env.pop("CELERIS_INSTALL_CWD", None)
    env.update(PATH=path, PYTHONPATH="/somewhere/else", PYTHONHOME="/py/home", VIRTUAL_ENV="/a/venv",
               CONDA_PREFIX="/a/conda", UV_PYTHON_DOWNLOADS="never", UV_NATIVE_TLS="1", UV_SYSTEM_CERTS="1", UV_HTTP_TIMEOUT="99",
               UV="/not/this/uv", UV_PYTHON_PREFERENCE="only-system", **extra)
    return env


def _parse(out: str) -> tuple[dict, list[str]]:
    vals, args = {}, []
    for line in out.splitlines():
        k, _, v = line.partition("=")
        if k == "arg":
            args.append(v)
        elif k and _:
            vals[k] = v
    return vals, args


def _tools(folder: Path, names=("dirname", "mkdir", "env", "cat", "sed", "rm", "chmod", "uname", "id")) -> str:
    """A PATH folder holding only the basic tools (no curl, no wget, no uv)."""
    folder.mkdir(parents=True, exist_ok=True)
    for n in names:
        src = shutil.which(n)
        if src:
            (folder / n).symlink_to(src)
    return str(folder)


@posix
@pytest.mark.parametrize("name", ["install.sh", "install.command"])
def test_sh_is_posix(name):
    r = subprocess.run([SH, "-n", str(ROOT / name)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    if shutil.which("shellcheck"):
        r = subprocess.run(["shellcheck", "-s", "sh", str(ROOT / name)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout + r.stderr


@posix
def test_scripts_pass_arguments(tmp_path):
    rel = _release(tmp_path)
    stub = _stub(tmp_path / "bin")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    args = ["--prefix", "/data/My Programs/Celeris é", "--yes", "--help"]
    r = subprocess.run([SH, str(rel / "install.sh"), *args], cwd=elsewhere, capture_output=True, text=True,
                       env=_env(f"{stub.parent}{os.pathsep}{os.environ['PATH']}"))
    assert r.returncode == 7, r.stdout + r.stderr          # the installer's exit code, passed on
    vals, got = _parse(r.stdout)
    assert got == RUN + args
    assert os.path.samefile(vals["cwd"], rel)
    for v in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "CONDA_PREFIX", "UV_PYTHON_DOWNLOADS"):
        assert vals[v] == "unset"
    assert (vals["UV_NATIVE_TLS"], vals["UV_HTTP_TIMEOUT"]) == ("1", "99")    # the installer's _UV_KEEP
    assert vals["UV_SYSTEM_CERTS"] == "1"
    assert vals["UV"] == str(stub)                                           # absolute: the installer's --uv
    boot = rel / ".celeris-bootstrap"
    assert vals["UV_PYTHON_INSTALL_DIR"] == str(boot / "python")
    assert vals["UV_CACHE_DIR"] == str(boot / "cache")
    assert vals["UV_PYTHON_PREFERENCE"] == "only-managed"                   # uv's own Python, never the computer's
    assert os.path.samefile(vals["CELERIS_INSTALL_CWD"], elsewhere)          # where a relative --prefix starts


@posix
def test_command_waits_and_passes_the_code(tmp_path):
    rel = _release(tmp_path)
    stub = _stub(tmp_path / "bin")
    r = subprocess.run([SH, str(rel / "install.command"), "--gpu", "cpu", "two words"], cwd=tmp_path,
                       stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       env=_env(f"{stub.parent}{os.pathsep}{os.environ['PATH']}"))
    assert r.returncode == 7, r.stdout + r.stderr
    vals, got = _parse(r.stdout)
    assert got == RUN + ["--gpu", "cpu", "two words"]
    assert os.path.samefile(vals["CELERIS_INSTALL_CWD"], tmp_path)           # not the release folder it moves to
    assert vals["UV_PYTHON_PREFERENCE"] == "only-managed"
    assert r.stdout.rstrip().endswith("Press Enter to close this window.")


@posix
@pytest.mark.parametrize("old", ["0.4.30", "0.5.0", "0.5.31"])
def test_old_uv_ignored_and_no_downloader(tmp_path, old):
    rel = _release(tmp_path)
    path = _tools(tmp_path / "tools")
    _stub(tmp_path / "tools", version=old)                  # too old (< 0.6): install.sh downloads its own uv
    r = subprocess.run([SH, str(rel / "install.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=_env(path))
    assert r.returncode != 0
    assert "This computer has neither curl nor wget: install one of them, then run install again." in r.stdout + r.stderr
    assert "sudo apt install curl" in r.stdout + r.stderr
    assert "arg=" not in r.stdout


@posix
@pytest.mark.parametrize("version", ["0.6.0", "1.0.0"])
def test_uv_from_0_6_on_path_used(tmp_path, version):
    rel = _release(tmp_path)
    path = _tools(tmp_path / "tools")
    stub = _stub(tmp_path / "tools", version=version)
    r = subprocess.run([SH, str(rel / "install.sh")], cwd=tmp_path, capture_output=True, text=True, env=_env(path))
    assert r.returncode == 7, r.stdout + r.stderr
    vals, got = _parse(r.stdout)
    assert got == RUN and vals["UV"] == str(stub)


@posix
@pytest.mark.parametrize("how", ["uname", "termux"])
def test_android_stops_with_what_works(tmp_path, how):
    """Termux on Android: uv, its Python builds and PyTorch have no Android builds, so the download failed with a
    message about the internet connection. install.sh now says so and names the proot-distro route, before any
    download, and also when a uv (Termux's own package) is on PATH."""
    rel = _release(tmp_path)
    tools = tmp_path / "tools"
    path = _tools(tools, names=("dirname", "mkdir", "env", "cat", "sed", "rm", "chmod", "id"))
    _stub(tools)                                            # a recent uv on PATH must not be used either
    extra = {}
    if how == "uname":
        fake = tools / "uname"
        fake.write_text('#!/bin/sh\nif [ "$1" = "-o" ]; then echo Android; else echo Linux; fi\n', encoding="utf-8")
        fake.chmod(0o755)
    else:
        (tools / "uname").symlink_to(shutil.which("uname"))
        extra["TERMUX_VERSION"] = "0.118.1"
    r = subprocess.run([SH, str(rel / "install.sh")], cwd=tmp_path, capture_output=True, text=True,
                       env=_env(path, **extra))
    out = r.stdout + r.stderr
    assert r.returncode == 1, out
    assert "cannot be installed directly on Android" in out and "proot-distro install debian" in out
    assert "arg=" not in r.stdout and "Downloading uv" not in out
    assert not (rel / ".celeris-bootstrap").exists()


def test_downloaded_uv_is_one_release():
    """Both launchers download the same fixed uv release (a new uv cannot change a published version's install)."""
    sh = (ROOT / "install.sh").read_text(encoding="ascii")
    ps1 = (ROOT / "install.ps1").read_text(encoding="ascii")
    v_sh = re.search(r"^UV_VERSION=(\d+\.\d+\.\d+)$", sh, re.M).group(1)
    assert f"$uvVersion = '{v_sh}'" in ps1
    assert 'https://astral.sh/uv/$UV_VERSION/install.sh' in sh and "https://astral.sh/uv/install.sh" not in sh


def test_ps1_minimum_uv_is_0_6():
    ps1 = (ROOT / "install.ps1").read_text(encoding="ascii")
    assert "([int]$Matches[1] -gt 0) -or ([int]$Matches[2] -ge 6)" in ps1


@posix
def test_downloaded_uv_reused(tmp_path):
    rel = _release(tmp_path)
    _stub(rel / ".celeris-bootstrap")                       # left by an earlier run
    r = subprocess.run([SH, str(rel / "install.sh"), "--dry-run"], cwd=tmp_path, capture_output=True, text=True,
                       env=_env(_tools(tmp_path / "tools")))
    assert r.returncode == 7, r.stdout + r.stderr
    vals, got = _parse(r.stdout)
    assert got == RUN + ["--dry-run"]
    assert vals["UV"] == str(rel / ".celeris-bootstrap" / "uv")


@posix
@pytest.mark.parametrize("name", ["install.sh", "install.command"])
def test_not_unpacked(tmp_path, name):
    """Started next to nothing else (a file taken out of the zip alone): a plain message, the installer never runs."""
    rel = tmp_path / "Temp é"
    rel.mkdir()
    shutil.copy2(ROOT / name, rel / name)
    stub = _stub(tmp_path / "bin")
    r = subprocess.run([SH, str(rel / name)], cwd=tmp_path, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                       env=_env(f"{stub.parent}{os.pathsep}{os.environ['PATH']}"))
    assert r.returncode == 1
    assert "Unpack the whole zip first, then run install from the unpacked folder." in r.stdout
    assert "arg=" not in r.stdout


def test_windows_scripts():
    """ASCII only (PowerShell 5.1 reads a file without a byte-order mark in the ANSI code page); the commands."""
    bat = (ROOT / "install.bat").read_bytes()
    ps1 = (ROOT / "install.ps1").read_bytes()
    for text in (bat, ps1):
        text.decode("ascii")
    bat_t, ps1_t = bat.decode(), ps1.decode()
    assert 'powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*' in bat_t
    assert "chcp 65001" in bat_t and "pause" in bat_t
    assert "https://astral.sh/uv/$uvVersion/install.ps1" in ps1_t and "UV_UNMANAGED_INSTALL" in ps1_t
    assert "run --isolated --no-config --no-project --python 3.12 -- python -m celeris.installer @args" in ps1_t
    cwd = ps1_t.index("$env:CELERIS_INSTALL_CWD = (Get-Location -PSProvider FileSystem).ProviderPath")
    assert cwd < ps1_t.index("Set-Location -LiteralPath $PSScriptRoot")      # the folder it was started from
    assert ps1_t.index("$env:UV_PYTHON_PREFERENCE = 'only-managed'") > ps1_t.index("Remove-Item -LiteralPath \"Env:$name\"")
    assert "exit $LASTEXITCODE" in ps1_t


def test_install_txt():
    text = (ROOT / "INSTALL.txt").read_text(encoding="utf-8")
    assert text.startswith("First unpack (extract) the whole zip.")
    for s in ("install.bat", "install.command", "sh install.sh", "More info", "Run anyway", "Open Anyway"):
        assert s in text


WIN_STUB = "\r\n".join([
    "@echo off",
    'if "%~1"=="--version" goto version',
    "echo PYTHONPATH=[%PYTHONPATH%]",
    "echo UV_PYTHON_DOWNLOADS=[%UV_PYTHON_DOWNLOADS%]",
    "echo UV=[%UV%]",
    "echo UV_PYTHON_PREFERENCE=[%UV_PYTHON_PREFERENCE%]",
    "echo CELERIS_INSTALL_CWD=[%CELERIS_INSTALL_CWD%]",
    ":loop",
    'if "%~1"=="" goto done',
    "echo arg=[%~1]",
    "shift",
    "goto loop",
    ":done",
    "exit /b 7",
    ":version",
    "echo uv 0.9.2 stub",
    "exit /b 0", ""])


def _bat(folder: Path, *args, path: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("UV")}
    env.update(PATH=path, PYTHONPATH=r"C:\somewhere\else", UV_PYTHON_DOWNLOADS="never")
    # As a double-click starts it: cmd /c ""<bat>" args" (outer quotes: cmd /c drops the first and the last quote).
    line = "cmd.exe /c \"" + " ".join(f'"{a}"' for a in (folder / "install.bat", *args)) + "\""
    return subprocess.run(line, stdin=subprocess.DEVNULL, capture_output=True, env=env, timeout=300)


@pytest.mark.skipif(os.name != "nt", reason="install.bat / install.ps1 run on Windows")
def test_bat_passes_arguments(tmp_path):
    rel = tmp_path / "Celeris release é"
    (rel / "celeris").mkdir(parents=True)
    (rel / "celeris" / "installer.py").write_text("", encoding="utf-8")
    for name in ("install.bat", "install.ps1"):
        shutil.copy2(ROOT / name, rel / name)
    stub = tmp_path / "bin" / "uv.cmd"
    stub.parent.mkdir()
    stub.write_bytes(WIN_STUB.encode("ascii"))
    r = _bat(rel, "--prefix", r"D:\My Programs\Celeris", "--yes", path=f"{stub.parent};{os.environ['PATH']}")
    out = r.stdout.decode("utf-8", "replace")
    assert r.returncode == 7, out + r.stderr.decode("utf-8", "replace")
    got = [ln.strip()[5:-1] for ln in out.splitlines() if ln.strip().startswith("arg=[")]
    assert got == RUN + ["--prefix", r"D:\My Programs\Celeris", "--yes"]
    assert "PYTHONPATH=[]" in out and "UV_PYTHON_DOWNLOADS=[]" in out
    assert f"UV=[{stub}]" in out
    assert "UV_PYTHON_PREFERENCE=[only-managed]" in out
    assert f"CELERIS_INSTALL_CWD=[{os.getcwd()}]" in out                     # _bat starts it in the test's folder

    alone = tmp_path / "Temp"                              # install.bat taken out of the zip alone
    alone.mkdir()
    shutil.copy2(ROOT / "install.bat", alone / "install.bat")
    r = _bat(alone, path=f"{stub.parent};{os.environ['PATH']}")
    assert r.returncode == 1
    assert b"Unpack the zip first: right-click it, choose Extract All" in r.stdout


def _git(*a) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(ROOT), *a], capture_output=True, text=True)


def test_line_endings_and_modes():
    if shutil.which("git") is None or _git("rev-parse", "--is-inside-work-tree").stdout.strip() != "true":
        pytest.skip("not inside a git work tree")
    modes = {line.split("\t")[1]: line.split()[0] for line in
             _git("ls-files", "-s", "install.sh", "install.command").stdout.splitlines()}
    assert modes == {"install.sh": "100755", "install.command": "100755"}
    rules = (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()
    for rule in ("*.sh text eol=lf", "*.command text eol=lf", "*.bat text eol=crlf", "*.ps1 text eol=crlf"):
        assert rule in rules
    for name, eol in (("install.sh", "lf"), ("install.command", "lf"), ("install.bat", "crlf"),
                      ("install.ps1", "crlf")):
        assert _git("check-attr", "eol", name).stdout.strip().endswith(f"eol: {eol}")


def test_powershell_script_keeps_the_same_uv_settings():
    """install.ps1 cannot run here: its allowlist must name what installer._UV_KEEP and install.sh keep."""
    from celeris import installer
    ps = (ROOT / "install.ps1").read_text(encoding="utf-8")
    sh = (ROOT / "install.sh").read_text(encoding="utf-8")
    for name in installer._UV_KEEP:
        assert f"'{name}'" in ps and name in sh
