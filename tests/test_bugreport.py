# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris bug-report (bugreport.py): the zip's files, the failed jobs it picks, and that no file in it holds what the
issue report's scrubbing removes (the fixture of test_issue_report.py: a project with private names, paths, an IP, an
e-mail address and a token in a failed job's log and settings). CPU only, no GPU test."""
import os
import re
import socket
import zipfile

from test_issue_report import EMAIL, IP, LABEL, SAMPLE, STEM, TOKEN, _user, failed  # noqa: F401 - the fixture

from celeris import bugreport as br


def _files(path):
    with zipfile.ZipFile(path) as z:
        return {n.split("/", 1)[1]: z.read(n).decode("utf-8") for n in z.namelist()}


def test_machine_only(tmp_path):
    out = br.bundle(out=str(tmp_path / "r.zip"), gpu=False)
    f = _files(out)
    assert {"report.md", "packages.txt"} <= set(f)
    assert "### Celeris" in f["report.md"] and "### Environment" in f["report.md"]
    assert "### GPU test" not in f["report.md"]                  # gpu=False
    assert "### Project" not in f["report.md"]
    assert any(line.lower().startswith("numpy ") for line in f["packages.txt"].splitlines())
    assert not any(n.startswith("jobs/") for n in f)


def test_project_failed_jobs_scrubbed(failed, tmp_path, monkeypatch):
    prj, j = failed[0], failed[1]
    monkeypatch.setenv("CELERIS_SECRET_TOKEN", TOKEN)
    monkeypatch.setenv("CELERIS_SCRATCH", os.path.join(os.path.expanduser("~"), "scratch_area"))
    out = br.bundle(prj.root, out=str(tmp_path / "r.zip"), gpu=False)
    f = _files(out)
    folder = f"jobs/{j.id:03d}_Refine3D"
    assert {f"{folder}/report.md", f"{folder}/run.log", f"{folder}/settings.json", f"{folder}/summary.json"} <= set(f)
    assert "iteration 199" in f[f"{folder}/run.log"]                # the whole log, not the report's 150 lines
    assert f"{j.id:03d} Refine3D, failed" in f["report.md"]
    assert "Extract" not in "".join(n for n in f if n.startswith("jobs/"))   # a finished job is not taken
    secrets = [TOKEN, IP, EMAIL, LABEL, STEM, SAMPLE.split()[0], prj.root, os.path.expanduser("~") + "/", "hunter22",
               "ZorbProjAlpha", "ZorbData", "Q9ZZZ1"]
    words = [w for w in (socket.gethostname(), socket.gethostname().split(".")[0], _user()) if w and len(w) >= 2]
    for name, text in f.items():
        if name == "packages.txt":
            continue
        for s in secrets:
            assert s.lower() not in text.lower(), (name, s)
        for w in words:
            assert not re.search(r"(?<![A-Za-z0-9])" + re.escape(w) + r"(?![A-Za-z0-9])", text, re.I), (name, w)
    assert "CELERIS_SECRET_TOKEN" in f["report.md"] and "<hidden>" in f["report.md"]


def test_named_jobs_and_missing(failed, tmp_path):
    prj, j = failed[0], failed[1]
    f = br.build(prj.root, jobs=[str(j.id), "999"], gpu=False)
    assert f"jobs/{j.id:03d}_Refine3D/run.log" in f
    assert "Job 999: not found" in f["report.md"]


def test_cli_print(failed, capsys):
    prj = failed[0]
    assert br.cli([prj.root, "--no-gpu-test", "--print"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("# Celeris bug report") and prj.root not in out


def test_install_log_of_an_installer_install(tmp_path, monkeypatch):
    from celeris import installer, selfupdate
    prefix = tmp_path / "Celeris"
    (prefix / "app").mkdir(parents=True)
    (prefix / installer.RECORD).write_text("{}", encoding="utf-8")
    home = os.path.expanduser("~")
    (prefix / installer.LOG).write_text("".join(f"step {i} in {home}/Downloads/celeris-0.4.0\n" for i in range(50)), encoding="utf-8")
    monkeypatch.setattr(selfupdate, "package_root", lambda: str(prefix / "app"))
    f = br.build(gpu=False)
    assert "step 49" in f["install.log"] and home + "/" not in f["install.log"]
    assert "install.log of the installer" in f["report.md"] and "- install.log" in f["report.md"]
    (prefix / installer.RECORD).unlink()                          # not an installer install: no log
    assert "install.log" not in br.build(gpu=False)
