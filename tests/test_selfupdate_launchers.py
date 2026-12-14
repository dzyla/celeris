# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Windows editable updates with synthetic process listings and no pip runs."""
import sysconfig

from celeris import selfupdate as su


def test_windows_launchers_are_found_in_conda_scripts(monkeypatch):
    python = r"C:\envs\celeris\python.exe"
    scripts = r"C:\envs\celeris\Scripts"
    web = scripts + r"\celeris-web.exe"
    monkeypatch.setattr(su.sys, "executable", python)
    monkeypatch.setattr(sysconfig, "get_path", lambda name: scripts)
    assert su.launchers_running([(10, 1, web, "")]) == [web]
    assert su.running_launcher("win32", web, python) == web


def test_windows_launcher_refusal_prints_commands_for_both_shells():
    python = r"D:\Lab's Programs\Celeris\env\Scripts\python.exe"
    web = r"D:\Lab's Programs\Celeris\env\Scripts\celeris-web.exe"
    text = su.launcher_refusal(web, python)
    assert "In PowerShell\n& 'D:\\Lab''s Programs\\Celeris\\env\\Scripts\\python.exe' -m celeris update" in text
    assert f'In Command Prompt (cmd)\n"{python}" -m celeris update' in text


def test_powershell_update_command_escapes_typographic_apostrophes():
    python = r"D:\O’Brien Lab\‘Tools’\python.exe"
    text = su.launcher_refusal("celeris-web.exe", python)
    assert "& 'D:\\O’’Brien Lab\\‘‘Tools’’\\python.exe' -m celeris update" in text
    assert f'"{python}" -m celeris update' in text


def test_module_dashboard_rechecks_launchers_before_editable_pip(tmp_path, monkeypatch):
    web = r"C:\envs\celeris\Scripts\celeris-web.exe"
    monkeypatch.setattr(su, "boot", lambda: dict(version=dict(commit="old"), watch=None))
    updates = su.Updates(str(tmp_path))
    monkeypatch.setattr(su, "install", lambda: dict(head="new", how="editable", root=str(tmp_path)))
    monkeypatch.setattr(su, "needs_changed", lambda *a: dict(deps=["scipy"]))
    monkeypatch.setattr(su, "_on_windows", lambda: True)
    monkeypatch.setattr(su, "running_launcher", lambda: "")
    monkeypatch.setattr(su, "launchers_running", lambda: [web])
    monkeypatch.setattr(su.siteconfig, "may_apply_updates", lambda: True)
    pip = []

    def run(cmd, **kw):
        pip.append(cmd)
        return 1, "", "launcher is running"

    monkeypatch.setattr(su, "_run", run)
    updates._restart_onto("old", back=False)

    assert pip == []
    assert "celeris-web.exe" in updates.progress["error"]
