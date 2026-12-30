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
    assert out.index("tutorial") < out.index("--K")   # the commands come first, not after 70 options of the classifier


def test_auto_gpu_help_describes_working_box_scaling(capsys):
    out = " ".join(_help(capsys, ["--help"]).split())
    assert "100,000 particles at a 64-pixel working box" in out
    assert "square of the working box size" in out


def test_tau2_fudge_help_says_it_needs_no_frc_reg(capsys):
    """--tau2-fudge had no help and is read only with --no-frc-reg (engine.iterate: the FRC filter uses T = 1)."""
    out = "".join(_help(capsys, ["--help"]).split())              # (argparse may wrap at a hyphen)
    i = out.index("--tau2-fudge")
    assert "onlywith--no-frc-reg" in out[i:i + 300]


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
    import celeris
    assert mcp_server.server.version == celeris.__version__ != ""   # the version a client's initialize reply names


def test_a_missing_particle_file_is_one_sentence(capsys, tmp_path):
    """celeris -i with a file that is not there: the usage and one sentence (exit 2), not a reader's traceback."""
    with pytest.raises(SystemExit) as e:
        cli.main(["-i", str(tmp_path / "particles.star"), "-o", str(tmp_path / "out")])
    assert e.value.code == 2
    err = capsys.readouterr().err
    assert "particles.star is not there" in err and "Traceback" not in err
    assert not (tmp_path / "out").exists()


def _no_terminal(*a, **k):
    raise EOFError                               # input() of `ssh host celeris ...` without -t, nohup, a batch script


def test_download_questions_without_a_terminal_are_a_no(monkeypatch, capsys, tmp_path):
    """celeris tutorial / celeris empiar ask before a download; with no terminal to answer, the answer is no and the
    output says to add --yes (before: an EOFError traceback). Nothing is fetched."""
    from celeris import empiar, tutorial
    monkeypatch.setattr("builtins.input", _no_terminal)
    monkeypatch.setattr(tutorial, "space", lambda name, root, data_dir: dict(download_bytes=1, already_bytes=0,
                                                                             need_bytes=1, free_bytes=9, checked=root))
    monkeypatch.setattr(tutorial, "create", lambda *a, **k: (_ for _ in ()).throw(AssertionError("created")))
    assert tutorial.cli(["betagal", "-o", str(tmp_path / "t")]) == 1
    assert "add --yes" in capsys.readouterr().out
    item = empiar.Item("data/a.tif", False, 10, False)
    monkeypatch.setattr(empiar, "select", lambda *a, **k: dict(files=[item], movies=1, bytes=10, approx=False))
    monkeypatch.setattr(empiar, "download", lambda *a, **k: (_ for _ in ()).throw(AssertionError("downloaded")))
    assert empiar.cli(["10204", "-o", str(tmp_path / "e")]) == 1
    out = capsys.readouterr().out
    assert "add --yes" in out and "Traceback" not in out
