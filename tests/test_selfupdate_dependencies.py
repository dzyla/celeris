# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dependency changes during updates with a local Git remote and a fake pip."""
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from celeris import selfupdate as su
from test_selfupdate import PYPROJECT, _finish, _updates, flow, g, repo  # noqa: F401

HANG_S = 300.0     # a hang guard: the waits return as soon as the other update gets there (15 s ran out on a 4-core runner)


@pytest.mark.parametrize("owner, contender", [("cli", "cli"), ("cli", "dashboard"), ("dashboard", "cli")])
def test_checkout_update_refuses_a_concurrent_update(flow, monkeypatch, capsys, owner, contender):
    repo, done, w = flow
    old = repo.head()
    new = repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "newdep"'), "needs")
    pulling, proceed = Event(), Event()
    real_pull, real_run = su.pull, su._run
    monkeypatch.setattr(su, "PIP", ["test-pip"])
    monkeypatch.setattr(su, "_run", lambda cmd, **kw: (0, "", "") if cmd[0] == "test-pip" else real_run(cmd, **kw))

    def pull(inst):
        if not pulling.is_set():
            pulling.set()
            assert proceed.wait(HANG_S)
        return real_pull(inst)

    monkeypatch.setattr(su, "pull", pull)
    dashboard = _updates(w)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(su.cli, ["--yes"]) if owner == "cli" else None
        if owner == "dashboard":
            assert dashboard.begin()[0]
        try:
            assert pulling.wait(HANG_S)
            if contender == "cli":
                refused, message = su.cli(["--yes"]) == 1, capsys.readouterr().out
            else:
                started, message = dashboard.begin()
                refused = not started
            assert refused and "another update of this checkout is running" in message.lower()
            assert repo.head() == old
        finally:
            proceed.set()
            if future:
                assert future.result(timeout=HANG_S) == 0
            _finish(dashboard)
    assert repo.head() == new


def test_dashboard_restores_dependencies_before_verifying_rollback(flow, monkeypatch, tmp_path):
    repo, done, w = flow
    before = repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy==1"'), "pin")
    g(repo.clone, "pull", "--ff-only")
    installed = tmp_path / "installed"
    installed.write_text("scipy==1", encoding="utf-8")
    new = repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy==2"'), "new pin")
    real_run = su._run
    concurrent = []
    monkeypatch.setattr(su, "PIP", ["test-pip"])

    def run(cmd, **kwargs):
        if cmd[0] != "test-pip":
            return real_run(cmd, **kwargs)
        dependency = next(arg for arg in cmd if arg.startswith("scipy=="))
        installed.write_text(dependency, encoding="utf-8")
        concurrent.append(su.cli(["--yes"]))
        return 0, "", ""

    def verify():
        if repo.head() == new:
            assert installed.read_text(encoding="utf-8") == "scipy==2"
            return False, "new code cannot load"
        return installed.read_text(encoding="utf-8") == "scipy==1", "pre-update code needs scipy==1"

    monkeypatch.setattr(su, "_run", run)
    monkeypatch.setattr(su, "verify_code", verify)
    u = _updates(w)
    assert u.begin()[0]
    _finish(u)
    assert repo.head() == before and not done
    assert installed.read_text(encoding="utf-8") == "scipy==1"
    assert concurrent == [1, 1]
    assert not u.paused and u.released == [1]


@pytest.mark.parametrize("entry", ["dashboard", "cli"])
def test_windows_launcher_allows_dependency_only_update(flow, monkeypatch, entry):
    repo, done, w = flow
    monkeypatch.setattr(su, "_dist", lambda: ("", {}))
    monkeypatch.setattr(su, "_on_windows", lambda: True)
    monkeypatch.setattr(su, "launchers_running", lambda: ["C:\\x\\env\\Scripts\\celeris-web.exe"])
    monkeypatch.setattr(su, "PIP", ["test-pip"])
    calls = []
    real_run = su._run

    def run(cmd, **kwargs):
        if cmd[0] != "test-pip":
            return real_run(cmd, **kwargs)
        calls.append(cmd)
        return 0, "", ""

    monkeypatch.setattr(su, "_run", run)
    new = repo.push("pyproject.toml", PYPROJECT.replace('"scipy"', '"scipy", "newdep"'), "needs")
    if entry == "dashboard":
        u = _updates(w)
        ok, why = u.begin()
        assert ok, why
        _finish(u)
        assert len(done) == 1
    else:
        assert su.cli(["--yes"]) == 0
    assert repo.head() == new
    assert calls == [["test-pip", "install", "--no-input", "--disable-pip-version-check", "newdep"]]
