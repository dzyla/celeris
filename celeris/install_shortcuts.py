# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Shortcuts, PATH entries and the Windows Settings > Apps entry of a release install, and their removal.

make() returns each item it made as {"type", "where"} (install.json `made`); remove() undoes exactly those. Windows
items are made by PowerShell scripts passed with -EncodedCommand (base64 of UTF-16LE: no path is ever on a command
line); inside a script every path is a single-quoted string (ps_quote). macOS / Linux files are written directly. A
failure is never fatal: it is added to `failed` as (what, detail) and the rest is made.

Runs before any environment exists: standard library only."""
from __future__ import annotations

import base64
import contextlib
import errno
import json
import ntpath
import os
import re
import shlex
import shutil
import stat
import tempfile
from collections.abc import Callable

UNINSTALL_KEY = r"HKCU:\Software\Microsoft\Windows\CurrentVersion\Uninstall\Celeris"
ALREADY = 10                 # exit code of the PATH script when the entry is there already (nothing added)
CLEARED = ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV")   # a shortcut runs Celeris without these (as the installer does)
_FOLDER = re.compile(r"^\{(Desktop|Programs)\}\\(.+)$")  # "{Desktop}\Celeris.lnk": a Windows special folder + name
_PS_QUOTES = "'\u2018\u2019\u201a\u201b"                  # PowerShell ends a single-quoted string at any of these
_DESKTOP_RESERVED = set(" \t\n\"'\\><~|&;$*?#()`")
_WSL_POWERSHELL = "/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe"
LAUNCHERS = ("celeris.exe", "celeris-web.exe", "exemplar.exe", "celeris-mcp.exe")   # Windows: copied to <prefix>\bin

Run = Callable[[list], int]


# --------------------------------------------------------------------------------------------- quoting
def ps_quote(s: str) -> str:
    """s as a single-quoted PowerShell string (every kind of single quote doubled)."""
    for q in _PS_QUOTES:
        s = s.replace(q, q + q)
    return f"'{s}'"


def powershell_cmd(exe: str, body: str) -> list[str]:
    """The command running body (stops at the first error, exit 1 with the message on stderr)."""
    script = (f"$ErrorActionPreference = 'Stop'\n$ProgressPreference = 'SilentlyContinue'\n"   # no progress XML in logs
              f"try {{\n{body}\n}} catch {{ [Console]::Error.WriteLine($_); exit 1 }}\n")
    return [exe, "-NoProfile", "-NonInteractive", "-EncodedCommand",
            base64.b64encode(script.encode("utf-16-le")).decode("ascii")]


def script_of(cmd: list[str]) -> str | None:
    """The script of a powershell_cmd (for the log), else None."""
    if "-EncodedCommand" not in cmd[:-1]:
        return None
    return base64.b64decode(cmd[cmd.index("-EncodedCommand") + 1]).decode("utf-16-le")


def desktop_arg(s: str) -> str:
    """One argument of a desktop entry's Exec key (Desktop Entry spec: quoting, %%, then the string escapes)."""
    s = s.replace("%", "%%")
    if any(c in _DESKTOP_RESERVED for c in s):
        s = '"' + re.sub(r'(["`$\\])', r"\\\1", s) + '"'
    return s.replace("\\", "\\\\")


def _sh_inner(s: str) -> str:
    """s as it appears inside shlex.quote's single quotes."""
    return s.replace("'", "'\"'\"'")


def _sh_forms(prefix: str) -> set[str]:
    """How prefix appears inside a shortcut file this module writes (plain, shell-quoted, desktop-entry quoted)."""
    return {prefix, _sh_inner(prefix), desktop_arg(prefix).strip('"')}


# --------------------------------------------------------------------------------------------- Windows scripts
def _lnk_script(folder: str, name: str, target: str, args: str, workdir: str | None, icon: str | None = None) -> str:
    """A .lnk in a special folder; target and args are PowerShell expressions (a path through ps_quote); icon: the
    .ico file it shows (a Windows path), else the target's own."""
    lines = [f"$dir = [Environment]::GetFolderPath({ps_quote(folder)})",
             f"if (-not $dir) {{ throw 'Windows has no {folder} folder for this user' }}",
             f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut((Join-Path $dir {ps_quote(name)}))",
             f"$s.TargetPath = {target}",
             f"$s.Arguments = {args}"]
    if workdir:
        lines.append(f"$s.WorkingDirectory = {ps_quote(workdir)}")
    if icon:
        lines.append(f"$s.IconLocation = {ps_quote(icon + ',0')}")
    return "\n".join(lines + ["$s.Save()"])


# the Celeris icon (web/celeris.ico for Windows, web/celeris.png for Linux / macOS, both made from web/icon.svg): a
# copy in the install's folder that the shortcuts point at, removed with the install
def _icon(prefix: str, name: str, made: list, failed: list) -> str | None:
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web", name)
    dst = os.path.join(prefix, name)
    try:
        os.makedirs(prefix, exist_ok=True)
        shutil.copy2(src, dst)
    except OSError as e:
        failed.append((f"the Celeris icon ({name})", str(e)))
        return None
    made.append({"type": "file", "where": dst})
    return dst


def _lnk_remove_script(folder: str, name: str, prefix: str) -> str:
    """Removes the shortcut only while it still starts something in prefix (a Windows path, or a WSL path in the
    arguments of wsl.exe)."""
    return "\n".join([
        f"$p = Join-Path ([Environment]::GetFolderPath({ps_quote(folder)})) {ps_quote(name)}",
        "if (-not (Test-Path -LiteralPath $p)) { exit 0 }",
        "$s = (New-Object -ComObject WScript.Shell).CreateShortcut($p)",
        f"$pre = {ps_quote(prefix)}",
        f"$wsl = {ps_quote(_sh_inner(prefix) + '/')}",
        "if ($s.TargetPath.StartsWith($pre + '\\', [StringComparison]::OrdinalIgnoreCase) -or "
        "$s.Arguments.Contains($wsl)) { Remove-Item -LiteralPath $p -Force }"])


# The user PATH is read and written in the registry as stored (%VARS% kept, REG_EXPAND_SZ kept):
# [Environment]::Get/SetEnvironmentVariable('Path', ..., 'User') would expand every %VAR% of the user's PATH and
# store it as REG_SZ. Setting and clearing a variable through [Environment] afterwards tells Windows (Explorer) that
# the environment changed, so new windows see the entry.
_ENV_KEY = "$k = [Microsoft.Win32.Registry]::CurrentUser.CreateSubKey('Environment')"
_ENV_READ = ("$old = [string]$k.GetValue('Path', '', "
             "[Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)")
_ENV_NOTIFY = ("[Environment]::SetEnvironmentVariable('CELERIS_PATH_CHANGED', '1', 'User')\n"
               "[Environment]::SetEnvironmentVariable('CELERIS_PATH_CHANGED', $null, 'User')")


def _path_add_script(entry: str) -> str:
    return "\n".join([
        f"$e = {ps_quote(entry)}", _ENV_KEY, _ENV_READ,
        "$have = @($old -split ';' | Where-Object { $_.TrimEnd('\\') -ieq $e.TrimEnd('\\') })",
        f"if ($have.Count) {{ exit {ALREADY} }}",
        "$kind = if ($old) { $k.GetValueKind('Path') } else { [Microsoft.Win32.RegistryValueKind]::ExpandString }",
        "$new = if (-not $old) { $e } elseif ($old.EndsWith(';')) { $old + $e } else { $old + ';' + $e }",
        "$k.SetValue('Path', $new, $kind)", _ENV_NOTIFY])


def _path_remove_script(entry: str) -> str:
    return "\n".join([
        f"$e = {ps_quote(entry)}", _ENV_KEY, _ENV_READ,
        "$keep = @($old -split ';' | Where-Object { $_.TrimEnd('\\') -ine $e.TrimEnd('\\') })",
        "if ($keep.Count -eq @($old -split ';').Count) { exit 0 }",
        "$new = $keep -join ';'",
        "if ($new.Replace(';', '')) { $k.SetValue('Path', $new, $k.GetValueKind('Path')) } "
        "else { $k.DeleteValue('Path') }",                       # nothing else left: no empty Path value
        _ENV_NOTIFY])


def _entry_script(prefix: str, version: str, bat: str, icon: str | None = None) -> str:
    lines = [f"$k = {ps_quote(UNINSTALL_KEY)}", "New-Item -Path $k -Force | Out-Null"]
    values = (("DisplayName", "Celeris"), ("DisplayVersion", version), ("Publisher", "Celeris"),
              ("InstallLocation", prefix), ("UninstallString", f'"{bat}"')) + ((("DisplayIcon", icon),) if icon else ())
    for name, value in values:
        lines.append(f"New-ItemProperty -LiteralPath $k -Name '{name}' -Value {ps_quote(value)} -PropertyType String "
                     "-Force | Out-Null")
    for name in ("NoModify", "NoRepair"):
        lines.append(f"New-ItemProperty -LiteralPath $k -Name '{name}' -Value 1 -PropertyType DWord -Force | Out-Null")
    return "\n".join(lines)


def _entry_remove_script(prefix: str) -> str:
    """Removes the Settings > Apps entry only while it is this install's."""
    return "\n".join([f"$k = {ps_quote(UNINSTALL_KEY)}",
                      "if (-not (Test-Path -LiteralPath $k)) { exit 0 }",
                      f"if ((Get-ItemProperty -LiteralPath $k).InstallLocation -ieq {ps_quote(prefix)}) "
                      "{ Remove-Item -LiteralPath $k -Recurse -Force }"])


def uninstall_bat(prefix: str) -> str:
    """<prefix>\\uninstall.bat: the uninstall (python -I: nothing from the current folder or PYTHONPATH), then a
    pause to read its result. UTF-8 (chcp 65001 before the first
    non-ASCII line); one line runs and pauses, so the batch file is never read again after the folder is gone."""
    py = ntpath.join(prefix, "env", "Scripts", "python.exe")
    bat_prefix = prefix.replace("%", "%%")
    return ("@echo off\r\nchcp 65001 >nul\r\ncd /d \"%USERPROFILE%\"\r\n"
            f"\"{py.replace('%', '%%')}\" -I -m celeris.installer --uninstall --prefix \"{bat_prefix}\" "
            "& pause & exit /b\r\n")


def _powershell(system, env) -> str | None:
    if system.os == "windows":
        return ntpath.join(env.get("SystemRoot") or r"C:\Windows", "System32", "WindowsPowerShell", "v1.0",
                           "powershell.exe")
    found = shutil.which("powershell.exe", path=env.get("PATH", os.defpath))   # WSL interop puts Windows on PATH
    return found or (_WSL_POWERSHELL if os.path.exists(_WSL_POWERSHELL) else None)


# --------------------------------------------------------------------------------------------- make
def _launchers(prefix: str, made: list, failed: list) -> bool:
    """Copies of Celeris' programs from env\\Scripts in <prefix>\\bin, the folder on the PATH (env\\Scripts would
    also put the environment's python.exe and pip.exe ahead of the user's own). A launcher finds the environment's
    Python by its full path, so a copy works. True when any copy was made (the PATH entry is then worth adding)."""
    ok = False
    scripts, bin_ = os.path.join(prefix, "env", "Scripts"), os.path.join(prefix, "bin")
    for name in LAUNCHERS:
        dst = os.path.join(bin_, name)
        try:
            os.makedirs(bin_, exist_ok=True)
            shutil.copy2(os.path.join(scripts, name), dst)
            made.append({"type": "file", "where": dst})
            ok = True
        except OSError as e:
            failed.append((f"the program {name} in {bin_}", str(e)))
    return ok


def _windows(prefix: str, home: str, run: Run, ps: str, version: str, made: list, failed: list) -> None:
    web = ntpath.join(prefix, "env", "Scripts", "celeris-web.exe")
    bat = ntpath.join(prefix, "uninstall.bat")
    bin_ = ntpath.join(prefix, "bin")
    bat_file = os.path.join(prefix, "uninstall.bat")
    try:
        with open(bat_file, "w", encoding="utf-8", newline="") as f:
            f.write(uninstall_bat(prefix))
        made.append({"type": "file", "where": bat_file})
    except OSError as e:
        failed.append(("the uninstall program (uninstall.bat)", str(e)))
    ico = _icon(prefix, "celeris.ico", made, failed)
    for folder, name, target, args, what in (
            ("Desktop", "Celeris.lnk", web, "--open", "the desktop shortcut"),
            ("Programs", "Celeris.lnk", web, "--open", "the Start menu shortcut"),
            ("Programs", "Uninstall Celeris.lnk", bat, "", 'the Start menu shortcut "Uninstall Celeris"')):
        code = run(powershell_cmd(ps, _lnk_script(folder, name, ps_quote(target), ps_quote(args), home, ico)))
        if code == 0:
            made.append({"type": "shortcut", "where": f"{{{folder}}}\\{name}"})
        else:
            failed.append((what, f"PowerShell exit {code}"))
    if _launchers(prefix, made, failed):
        code = run(powershell_cmd(ps, _path_add_script(bin_)))
        if code == 0:
            made.append({"type": "path", "where": bin_})
        elif code != ALREADY:
            failed.append(("the PATH entry", f"PowerShell exit {code}"))
    code = run(powershell_cmd(ps, _entry_script(prefix, version, bat, ico)))
    if code == 0:
        made.append({"type": "uninstall_entry", "where": UNINSTALL_KEY})
    else:
        failed.append(("the entry in Settings > Apps", f"PowerShell exit {code}"))


def _write(path: str, text: str, mode: int) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)
    os.chmod(path, mode)


def _file(path: str, text: str, mode: int, what: str, made: list, failed: list) -> None:
    try:
        _write(path, text, mode)
        made.append({"type": "shortcut", "where": path})
    except OSError as e:
        failed.append((what, str(e)))


def _command_text(argv: list[str]) -> str:
    return f"#!/bin/sh\nunset {' '.join(CLEARED)}\nexec {shlex.join(argv)}\n"


def _desktop_text(name: str, comment: str, argv: list[str], icon: str | None = None) -> str:
    return ("[Desktop Entry]\nType=Application\n"
            f"Name={name}\nComment={comment}\nExec={' '.join(desktop_arg(a) for a in argv)}\n"
            + (f"Icon={icon}\n" if icon else "") + "Terminal=true\nCategories=Science;\n")


def _mac_icon(path: str, png: str, run: Run, failed: list) -> None:
    """The Celeris icon on a macOS file (NSWorkspace setIcon through osascript; the paths as JSON strings)."""
    js = ("ObjC.import('AppKit'); $.NSWorkspace.sharedWorkspace.setIconForFileOptions("
          f"$.NSImage.alloc.initWithContentsOfFile({json.dumps(png)}), {json.dumps(path)}, 0)")
    code = run(["osascript", "-l", "JavaScript", "-e", js])
    if code != 0:
        failed.append((f"the icon of {os.path.basename(path)}", f"osascript exit {code}"))


def _wsl(prefix: str, run: Run, ps: str | None, env, made: list, failed: list) -> None:
    what = "the Windows desktop shortcut"
    distro = env.get("WSL_DISTRO_NAME")
    if not ps or not distro:
        failed.append((what, "powershell.exe not found" if not ps else "WSL_DISTRO_NAME is not set"))
        return
    web = os.path.join(prefix, "env", "bin", "celeris-web")
    d = distro if re.fullmatch(r"[\w.-]+", distro) else f'"{distro}"'
    ico = _icon(prefix, "celeris.ico", made, failed)           # (Windows reads it through \\wsl$ while WSL runs)
    unc = "\\\\wsl$\\" + distro + ico.replace("/", "\\") if ico else None
    body = _lnk_script("Desktop", "Celeris (WSL).lnk", "(Join-Path $env:SystemRoot 'System32\\wsl.exe')",
                       ps_quote(f"-d {d} --cd ~ -- {shlex.quote(web)} --open"), None, unc)
    code = run(powershell_cmd(ps, body))
    if code == 0:
        made.append({"type": "shortcut", "where": "{Desktop}\\Celeris (WSL).lnk"})
    else:
        failed.append((what, f"PowerShell exit {code}"))


def _links(prefix: str, home: str, env, made: list, failed: list) -> None:
    """~/.local/bin/celeris and celeris-web, only when no celeris is on the PATH (a file there already is kept)."""
    if shutil.which("celeris", path=env.get("PATH", os.defpath)):
        return
    for name in ("celeris", "celeris-web"):
        link, target = os.path.join(home, ".local", "bin", name), os.path.join(prefix, "env", "bin", name)
        if os.path.islink(link) and os.readlink(link) == target:
            made.append({"type": "link", "where": link})
            continue
        if os.path.lexists(link):
            continue
        try:
            os.makedirs(os.path.dirname(link), exist_ok=True)
            os.symlink(target, link)
            made.append({"type": "link", "where": link})
        except OSError as e:
            failed.append((f"the link {link}", str(e)))


def make(prefix: str, system, home: str, run: Run, env=os.environ, version: str = "",
         failed: list | None = None, cluster: bool = False) -> list[dict]:
    """Make the shortcuts, PATH entries and uninstall entry for the install in prefix; returns what was made.
    run(cmd) -> exit code runs OS commands (PowerShell); failures go to `failed` as (what, detail). cluster: an
    install in cluster mode (a login node: no menu entries, even with DISPLAY from ssh -X); a workstation that
    merely has a scheduler's commands gets them."""
    made: list[dict] = []
    failed = [] if failed is None else failed
    if system.os == "windows":
        _windows(prefix, home, run, _powershell(system, env), version, made, failed)
        return made
    py, web = (os.path.join(prefix, "env", "bin", n) for n in ("python", "celeris-web"))
    stop = [py, "-I", "-m", "celeris.installer", "--uninstall", "--prefix", prefix]   # -I: nothing from cwd / env
    if system.os == "macos":
        apps = os.path.join(home, "Applications")
        png = _icon(prefix, "celeris.png", made, failed)
        for name, argv, what in (("Celeris.command", [web, "--open"], "the Celeris shortcut in Applications"),
                                 ("Uninstall Celeris.command", stop,
                                  'the "Uninstall Celeris" shortcut in Applications')):
            n = len(made)
            _file(os.path.join(apps, name), _command_text(argv), 0o755, what, made, failed)
            if png and len(made) > n:
                _mac_icon(os.path.join(apps, name), png, run, failed)
    elif (env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")) and not cluster:
        apps = os.path.join(env.get("XDG_DATA_HOME") or os.path.join(home, ".local", "share"), "applications")
        clear = ["env"] + [x for v in CLEARED for x in ("-u", v)]
        png = _icon(prefix, "celeris.png", made, failed)
        hold = '"$0" -I -m celeris.installer --uninstall --prefix "$1"; printf "Press Enter to close. "; read x'
        _file(os.path.join(apps, "celeris.desktop"),
              _desktop_text("Celeris", "Cryo-EM processing dashboard", clear + [web, "--open"], png), 0o644,
              "the Celeris entry in the applications menu", made, failed)
        _file(os.path.join(apps, "celeris-uninstall.desktop"),
              _desktop_text("Uninstall Celeris", "Remove Celeris (projects and data are kept)",
                            clear + ["sh", "-c", hold, py, prefix], png), 0o644,
              'the "Uninstall Celeris" entry in the applications menu', made, failed)
    if system.wsl:
        _wsl(prefix, run, _powershell(system, env), env, made, failed)
    _links(prefix, home, env, made, failed)
    return made


# --------------------------------------------------------------------------------------------- remove
def remove_profile_block(profile: str, block: str) -> bool:
    """The installer's block out of a login profile, byte for byte (the profile read and written as bytes: any
    encoding), the rest of the file exactly as it was - a missing final newline stays missing. Written to a temporary
    file beside the real file (a profile may be a link into a dotfiles folder) with its mode, then put in place in one
    rename: a stop never leaves a cut profile. False when the block is not there (edited by hand: left alone)."""
    target = os.path.realpath(profile)
    with open(target, "rb") as f:
        data = f.read()
    b = block.encode("utf-8", "surrogateescape")
    i = data.rfind(b)
    if i < 0:
        return False
    st = os.stat(target)
    fd, tmp = tempfile.mkstemp(prefix=".celeris-profile-", dir=os.path.dirname(target))
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data[:i] + data[i + len(b):])
            f.flush()
            os.fsync(f.fileno())
        os.chmod(tmp, stat.S_IMODE(st.st_mode))
        if hasattr(os, "chown"):
            with contextlib.suppress(OSError):
                os.chown(tmp, st.st_uid, st.st_gid)
        kept = os.stat(tmp)
        if (kept.st_uid, kept.st_gid) != (st.st_uid, st.st_gid) or not _copy_xattrs(target, tmp):
            raise ProfileKept(target, block)
        os.replace(tmp, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.remove(tmp)
        raise
    return True


class ProfileKept(OSError):
    """The profile was left as it was: its owner, ACL or extended attributes could not be carried over to an edited
    copy (an ACL granting one named reader, put on a new file, would be lost - the group could read it instead)."""

    def __init__(self, profile: str, block: str):
        lines = " / ".join(ln for ln in block.strip("\n").split("\n") if ln)
        super().__init__(f"{profile} was left as it was (its owner or access list could not be kept on an edited "
                         f"copy); remove these lines yourself: {lines}")


def _copy_xattrs(src: str, dst: str) -> bool:
    """Every extended attribute of src (Linux: also the ACL, system.posix_acl_access) on dst; True when all were
    copied or src has none / the system has no such call (macOS Python, Windows); False when one could not be."""
    if not hasattr(os, "listxattr"):
        return True
    try:
        names = os.listxattr(src)
    except OSError as e:
        return e.errno in (errno.ENOTSUP, getattr(errno, "EOPNOTSUPP", errno.ENOTSUP))
    for n in names:
        try:
            os.setxattr(dst, n, os.getxattr(src, n))
        except OSError:
            return False
    return True


def describe(item: dict) -> str:
    """An item of `made` in plain words."""
    kind, where = item.get("type"), str(item.get("where") or "")
    m = _FOLDER.match(where)
    if kind == "shortcut" and m:
        name = m.group(2)[:-4] if m.group(2).lower().endswith(".lnk") else m.group(2)
        return f'the shortcut "{name}" ' + ("on the desktop" if m.group(1) == "Desktop" else "in the Start menu")
    if kind == "path":
        return f"the PATH entry {where}"
    if kind == "uninstall_entry":
        return "the entry in Settings > Apps"
    if kind == "profile":
        return f"the PATH line in {where}"
    return where


def _ours(path: str, prefix: str) -> bool:
    """A shortcut file that still starts something in prefix."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return False
    return any(form and form + os.sep in text for form in _sh_forms(prefix))


def remove(made: list[dict], run: Run, system, prefix: str, env=os.environ, failed: list | None = None) -> None:
    """Undo the items make() recorded: a shortcut only while it still starts something in prefix, a PATH entry
    only that entry, the Settings entry only while it is this install's. Types not made here (a lane) are left.
    What could not be removed goes to `failed` as (describe(item), detail)."""
    failed = [] if failed is None else failed
    ps = None
    for item in made:
        kind, where = item.get("type"), str(item.get("where") or "")
        m = _FOLDER.match(where)
        script = None
        if kind == "shortcut" and m:
            script = _lnk_remove_script(m.group(1), m.group(2), prefix)
        elif kind == "path":
            script = _path_remove_script(where)
        elif kind == "uninstall_entry":
            script = _entry_remove_script(prefix)
        if script is not None:
            ps = ps or _powershell(system, env)
            code = run(powershell_cmd(ps, script)) if ps else None
            if code != 0:
                failed.append((describe(item), f"PowerShell exit {code}" if ps else "powershell.exe not found"))
            continue
        try:
            if kind == "shortcut" and os.path.isfile(where) and _ours(where, prefix):
                os.remove(where)
            elif kind == "link" and os.path.islink(where) and \
                    os.readlink(where).startswith(os.path.join(prefix, "")):
                os.remove(where)
            elif kind == "file" and os.path.isfile(where):
                os.remove(where)
            elif kind == "profile" and os.path.isfile(where) and item.get("block"):
                remove_profile_block(where, str(item["block"]))
        except OSError as e:
            failed.append((describe(item), str(e)))
