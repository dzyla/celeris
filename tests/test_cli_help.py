# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""`celeris --help` / a bare `celeris` list the commands, not only the 2D classifier's options.

    CELERIS_DEVICE=cpu pytest -q tests/test_cli_help.py
"""
import inspect
import re

import pytest

from celeris import cli


def _help(capsys, argv):
    with pytest.raises(SystemExit) as e:
        cli.main(argv)
    assert e.value.code == 0
    return capsys.readouterr().out


@pytest.mark.parametrize("argv", [[], ["--help"]])
def test_help_lists_commands(capsys, argv):
    out = _help(capsys, argv)
    assert "tutorial" in out and "dashboard" in out and "doctor" in out
    assert "--K" in out                          # the 2D classifier's options are still there


def test_auto_gpu_help_describes_working_box_scaling(capsys):
    out = " ".join(_help(capsys, ["--help"]).split())
    assert "100,000 particles at a 64-pixel working box" in out
    assert "square of the working box size" in out


def test_every_command_is_listed():
    src = inspect.getsource(cli.main)
    names = set(re.findall(r'args\[0\] == "([a-z-]+)"', src))
    for group in re.findall(r"args\[0\] in \(([^)]*)\)", src):
        names |= set(re.findall(r'"([a-z][a-z-]*)"', group))
    missing = sorted(n for n in names if not re.search(rf"(?<![\w-]){re.escape(n)}(?![\w-])|{re.escape(n[:-1])}\(s\)|\({re.escape(n)}\)", cli.COMMANDS))
    assert not missing, f"commands missing from cli.COMMANDS: {missing}"


def test_version_prints_and_exits(capsys):
    """celeris --version (and -V, version) prints the version line and exits 0, before any other parsing (it used to
    fail with "--i/-i, --o/-o are required")."""
    import pytest
    from celeris import cli
    for flag in ("--version", "-V", "version"):
        with pytest.raises(SystemExit) as e:
            cli.main([flag])
        assert e.value.code == 0
        assert capsys.readouterr().out.startswith("Celeris ")


def test_mcp_help_does_not_start_the_server(capsys, monkeypatch):
    """celeris-mcp --help prints its usage and returns without starting the stdio server."""
    from celeris import mcp_server
    monkeypatch.setattr(mcp_server.server, "run", lambda *a, **k: (_ for _ in ()).throw(AssertionError("server started")))
    assert mcp_server.main(["--help"]) == 0
    assert "usage: celeris-mcp" in capsys.readouterr().out
    assert mcp_server.main(["--version"]) == 0
    assert capsys.readouterr().out.startswith("Celeris ")
