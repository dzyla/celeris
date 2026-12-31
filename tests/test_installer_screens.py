# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The guided install (celeris/install_flow.py): summary, questions, plain messages, main() with a fake or dry-run
Runner (CPU, no network: survey and reachability are replaced)."""
import json
import os
import sys

import pytest

from celeris import install_build as ib
from celeris import install_flow as F
from celeris import installer
from celeris.install_build import choose_build
from celeris.install_survey import URLS, GPU, System, parse_nvidia_smi

D = os.path.join(os.path.dirname(__file__), "data", "install")
LOG_LINE = "If you need help, send this file: "


def _read(name):
    with open(os.path.join(D, name), encoding="utf-8") as f:
        return f.read()


def _win5080():
    return System("windows", "Windows 11", "AMD64", False, None, "AMD Ryzen 9 7950X", 16, 64.0, None,
                  parse_nvidia_smi(_read("nvidia_smi_5080_win.csv")))


@pytest.fixture(autouse=True)
def _no_inherited_cuda_mask(monkeypatch):
    """The GPU row follows CUDA_VISIBLE_DEVICES: a batch scheduler's (LSF sets one per job) changed the screens."""
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)


def _linux(gpus=(), memory=64.0, wsl=False, cluster=None):
    return System("linux", "Ubuntu 24.04", "x86_64", wsl, cluster, "Intel Xeon", 8, memory,
                  memory if wsl else None, list(gpus))


WIN_SCREEN = [
    " This computer",
    "   System      Windows 11 (64-bit)",
    "   Processor   AMD Ryzen 9 7950X, 16 cores",
    "   Memory      64 GB                            ✓ enough (16 GB minimum)",
    "   GPU         NVIDIA GeForce RTX 5080, 16 GB   ✓ will be used",
    "               driver 581.15                    ✓ supported",
    "   Disk        C:  412 GB free                  ✓ needs about 12 GB",
]


def test_summary_windows_5080():
    s = _win5080()
    assert F.summary_lines(s, choose_build(s), r"C:\Users\anna\AppData\Local\Celeris", 12, 412) == WIN_SCREEN


def test_summary_low_memory_warns(tmp_path):
    s = _linux(memory=8.0)
    mem = [ln for ln in F.summary_lines(s, choose_build(s), str(tmp_path), 6, 100) if "Memory" in ln][0]
    assert "!" in mem and "16 GB minimum" in mem and "✓" not in mem


def test_summary_wsl_memory_line(tmp_path):
    s = _linux(memory=32.0, wsl=True)
    lines = F.summary_lines(s, choose_build(s), str(tmp_path), 6, 100)
    i = next(i for i, ln in enumerate(lines) if "Memory" in ln)
    wsl = lines[i + 1:next(k for k, ln in enumerate(lines) if "GPU" in ln)]
    assert len(wsl) > 1 and "wsl-config" in wsl[-1]
    text = " ".join(ln.strip() for ln in wsl)
    assert text == ("WSL may use 32 GB (set in Windows' WSL settings); to give it more, see "
                    "https://learn.microsoft.com/windows/wsl/wsl-config")
    assert "default" not in text
    assert all(ln.startswith(" " * 15) and ln[15] != " " and len(ln) <= 78 for ln in wsl)


def test_summary_cluster_login_node(tmp_path):
    s = _linux(cluster="slurm")
    row = "Slurm (login node: no GPU here; the compute nodes' GPUs are checked by a test job)"
    lines = F.summary_lines(s, None, str(tmp_path), 12, 100, cluster=row)
    assert lines[2] == "   Cluster     " + row
    assert not any("GPU  " in ln or "Scheduler" in ln for ln in lines)


def test_summary_unused_gpu_and_low_disk(tmp_path):
    gpus = [GPU("intel", "Intel UHD / integrated graphics (0x9a49)", 0.0, "", "0x9a49")]
    s = _linux(gpus)
    lines = F.summary_lines(s, choose_build(s), str(tmp_path), 6, 2)
    gpu = [ln for ln in lines if "Intel UHD" in ln][0]
    assert "! not used" in gpu
    assert [ln for ln in lines if "Disk" in ln][0].endswith("! needs about 6 GB")


def test_summary_names_a_missing_c_compiler(tmp_path):
    """Linux with an NVIDIA build: the compiler Triton needs is a row of the first screen, and its absence a note before
    anything is downloaded; not looked for (other systems, older surveys): no row."""
    import dataclasses
    from celeris.install_survey import NO_COMPILER
    base = _linux(parse_nvidia_smi(_read("nvidia_smi_5080_win.csv")))
    for cc, mark in (("", "! GPU kernels slower (below)"), ("/usr/bin/gcc", "✓ for the GPU kernels")):
        s = dataclasses.replace(base, c_compiler=cc)
        b = choose_build(s)
        assert b.kind == "cuda" and b.ok
        row = [ln for ln in F.summary_lines(s, b, str(tmp_path), 18, 100) if "Compiler" in ln]
        assert len(row) == 1 and row[0].endswith(mark) and len(row[0]) <= 78, row
        assert F.compiler_note(s, b) == (NO_COMPILER if not cc else "")
    assert not any("Compiler" in ln for ln in F.summary_lines(base, choose_build(base), str(tmp_path), 18, 100))
    cpu = dataclasses.replace(_linux(), c_compiler="")
    assert F.compiler_note(cpu, choose_build(cpu)) == ""


def test_disk_need_per_build():
    """On a cluster's BeeGFS (no hard links: uv's cache a second copy) a CUDA install peaks at 20.4 GB."""
    assert F.DISK_GB["cuda"] >= 21 and F.DISK_GB["cpu"] >= 5 and F.GPU_DISK_GB == F.DISK_GB["cuda"]


def test_empty_cache_runs_uv_and_never_fails_the_install(tmp_path):
    from celeris.installer import InstallError, NO_CONFIG
    calls = []

    class R:
        def __init__(self, fail=False):
            self.fail = fail

        def run(self, cmd, label, **k):
            calls.append((cmd, label))
            if self.fail:
                raise InstallError("uv cache clean stopped")

        def log(self, *a, **k):
            pass
    F.empty_cache(R(), str(tmp_path), "uv")
    assert calls == []                                  # (no cache folder: nothing to do)
    (tmp_path / "cache").mkdir()
    F.empty_cache(R(), str(tmp_path), "/x/uv")
    assert calls[-1][0] == ["/x/uv", "cache", "clean", NO_CONFIG]
    F.empty_cache(R(fail=True), str(tmp_path), "uv")   # (logged, not raised)
    n = len(calls)
    if hasattr(os, "symlink"):
        other = tmp_path.parent / (tmp_path.name + "_shared")
        other.mkdir()
        (tmp_path / "cache").rmdir()
        try:
            os.symlink(other, tmp_path / "cache", target_is_directory=True)
        except OSError:
            return
        F.empty_cache(R(), str(tmp_path), "uv")         # (a link to a cache elsewhere: never cleaned)
        assert len(calls) == n


def test_ask_without_terminal_stops():
    with pytest.raises(installer.InstallError) as e:
        F.Console(interactive=False, yes=False).ask("Continue? [Y/n]", "y")
    assert e.value.message == "This installer needs an answer; run it again with --yes to accept the defaults."


def test_ask_with_yes_takes_default(capsys):
    assert F.Console(interactive=False, yes=True).ask("Continue? [Y/n]", "y") == "y"
    assert "Continue? [Y/n]" in capsys.readouterr().out


def test_ask_reads_the_terminal(monkeypatch):
    answers = iter(["\n", "  /data/celeris \n"])
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    c = F.Console(interactive=True, yes=False)
    assert c.ask("Q", "default") == "default"
    assert c.ask("Q", "default") == "/data/celeris"


def test_every_message_ends_with_log_line():
    assert {"no_internet", "proxy_certificate", "disk", "driver_old", "driver_missing", "gpu_too_old", "intel_mac",
            "amd_windows", "folder_other", "dashboard_running", "failed_step"} <= set(F.MESSAGES)
    kw = dict(host="pypi.org", need=12, free=5, where="/x", reason="R.", fix="F", prefix="/p", step="S", url="u",
              default="/d")
    for key in F.MESSAGES:
        text = F.format_failure(key, log="/p/install.log", **kw)
        assert text.endswith(LOG_LINE + "/p/install.log"), key
        assert "{" not in text and "Traceback" not in text
        assert LOG_LINE not in F.format_failure(key, **kw)


def test_licence_lines():
    lines = F.licence_lines()
    assert all(len(ln) <= 76 for ln in lines)
    assert "noncommercial" in " ".join(lines)


def test_progress_text_never_sits_still():
    assert F._progress_text(42.7, True, 1) == "42 %"
    assert F._progress_text(96.0, True, 1).startswith("installing")
    assert F._progress_text(30.0, False, 1).startswith("installing")       # cache stopped growing
    assert len({F._progress_text(99.0, True, t) for t in range(4)}) == 4    # the mark moves every tick
    assert F.POLL_S == 3


# ---- main() ----

def _source(tmp_path):
    src = tmp_path / "src"
    (src / "celeris").mkdir(parents=True)
    (src / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n', encoding="utf-8")
    (src / "celeris" / "a.py").write_text("x = 1\n", encoding="utf-8")
    return str(src)


class FakeRunner:
    """The install's commands, recorded. The GPU test answers FakeRunner.doctor; a dict without "kind" is completed
    as a working GPU would answer: the device of the build in install.json (the CPU when CELERIS_DEVICE=cpu)."""
    made = []
    doctor = {"ok": True}
    python = "3.12"                             # the answer of an existing environment's Python (its version)

    def __init__(self, prefix, env, log_path):
        self.prefix, self.env, self.log_path, self.calls = prefix, env, log_path, []
        FakeRunner.made.append(self)

    def run(self, cmd, step, on_line=None):
        self.calls.append(list(cmd))
        return 0

    def output(self, cmd, step, check=True, timeout=None):
        self.calls.append(list(cmd))
        if "doctor" in cmd:
            self.doctor_timeout = timeout
            if self.doctor == "timeout":
                raise installer.StepTimeout("GPU test did not finish.")
            answer = dict(self.doctor)
            if "kind" not in answer:
                kind = installer.read_record(self.prefix)["build"]["kind"]
                answer["kind"] = "cpu" if self.env.get("CELERIS_DEVICE") == "cpu" else F.DEVICE_OF[kind]
            return json.dumps(answer) + "\n"
        if installer._VERSION_CMD in cmd:
            return self.python + "\n"
        return "2.9.1+cpu\n"


def _own_home(monkeypatch, home):
    """A home folder of the test's own on every system. On Windows ~ is USERPROFILE and the default install folder in
    LOCALAPPDATA: with HOME alone these tests wrote into the install of whoever ran them."""
    for k in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(k, str(home))
    monkeypatch.setenv("LOCALAPPDATA", os.path.join(str(home), "AppData", "Local"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)


@pytest.fixture
def world(monkeypatch, tmp_path):
    """main() on a fixed computer: no probes, every host reachable, fake Runners recorded."""
    FakeRunner.made, FakeRunner.doctor, FakeRunner.python = [], {"ok": True}, "3.12"
    state = {"system": _linux(), "net": {u: "ok" for u in URLS}, "free": 500.0}
    monkeypatch.setattr(F, "survey", lambda *a, **k: state["system"])
    monkeypatch.setattr(F, "reachable", lambda urls=None, **k: {u: state["net"].get(u, "ok") for u in urls or URLS})
    monkeypatch.setattr(F, "free_disk_gb", lambda p: state["free"])
    monkeypatch.setattr(F, "Runner", FakeRunner)
    monkeypatch.setattr(F, "_terminal_ok", lambda: False)
    monkeypatch.setattr(F, "_command_runner", lambda log: (lambda cmd: 1))   # no OS command (PowerShell) runs
    monkeypatch.setattr(F, "_git_program", lambda: None)    # no "Updates: releases / git" question (test_install_git.py)
    # no "Add ~/.local/bin to the PATH?" question: whether it comes depended on a celeris on the runner's PATH (the
    # links are made only without one); path_step has tests of its own
    monkeypatch.setattr(F, "login_profile", lambda *a, **k: None)
    monkeypatch.setattr(installer, "_darwin_mounts", lambda: [])   # (macOS: /sbin/mount would reach a faked subprocess.run)
    _own_home(monkeypatch, tmp_path / "home")
    state["prefix"] = str(tmp_path / "Celeris dir")
    state["log"] = os.path.join(state["prefix"], "install.log")
    state["source"] = _source(tmp_path)
    return state


def _main(world, *extra):
    return F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--no-open", "--uv", "uv",
                   *extra])


def _ends_with_log(out, log):
    return out.rstrip().endswith(LOG_LINE + log)


def test_installer_main_delegates(world):
    assert installer.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--no-open",
                           "--gpu", "cpu", "--dry-run"]) == 0


def test_main_dry_run_cpu(world, capsys):
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    rec = installer.read_record(world["prefix"])
    assert rec["dry_run"] is True and rec.get("complete") is False
    assert rec["build"]["kind"] == "cpu" and rec["version"] == "1.2.3"
    assert FakeRunner.made == []                     # the dry-run Runner, not the real one
    # no file of the install: no copy of the release (app), no environment files - the record and the log only
    assert sorted(os.listdir(world["prefix"])) == ["install.json", "install.log"], sorted(os.listdir(world["prefix"]))
    log = open(world["log"], encoding="utf-8").read()
    assert "torch" in log and "--index-url" in log and "survey: " in log and "build: " in log
    out = capsys.readouterr().out
    assert "Traceback" not in out and "Dry run done" in out
    assert os.path.join(world["prefix"], "env") in out and "--uninstall" in out
    # review 045 I2-9: the launcher's own uv / Python may have been downloaded; the line says what was not
    assert "nothing was downloaded into" in out and "nothing was downloaded." not in out
    # review 045 I2-2: download and disk said apart, per build (CPU here), the cache emptied at the end
    assert f"up to about {F._gb(F.DISK_GB['cpu'])} GB of disk" in out and "download cache is emptied" in out


def test_a_dry_run_leaves_an_app_backup_it_did_not_make(world, capsys):
    """A folder holding a dry run's record and an app.old (an install stopped in its swap): a dry run again writes its
    record and changes nothing else - the app.old is not its own backup (it replaced no app), so it is not dropped."""
    old = os.path.join(world["prefix"], "app.old")
    os.makedirs(old)
    with open(os.path.join(old, "kept"), "w", encoding="utf-8") as f:
        f.write("kept")
    installer.write_record(world["prefix"], {"version": "1.2.3", "dry_run": True, "complete": False})
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0, capsys.readouterr().out
    assert open(os.path.join(old, "kept"), encoding="utf-8").read() == "kept"
    assert not os.path.exists(os.path.join(world["prefix"], "app"))
    assert installer.read_record(world["prefix"])["dry_run"] is True


def test_main_with_fake_runner_runs_doctor_and_completes(world, capsys):
    assert _main(world, "--gpu", "cpu") == 0
    r = FakeRunner.made[0]
    assert r.calls[-1] == [installer.env_python(world["prefix"]), "-I", "-m", "celeris.cli", "doctor", "--json"]
    assert r.doctor_timeout == F.DOCTOR_TIMEOUT_S == 300
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] is True and "dry_run" not in rec
    assert "PYTHONPATH" not in r.env
    assert "Checking the internet connection ..." in capsys.readouterr().out


def test_shortcuts_recorded_and_merged(world, monkeypatch, capsys):
    seen = []
    a, b, c = ({"type": "link", "where": f"/x/{n}"} for n in "abc")
    runs = iter([[a, b], [b, c]])                        # the repair makes b again and c new; a is only in the record

    def make(prefix, system, home, run, env=None, version="", failed=None, cluster=False):
        seen.append((prefix, version))
        return next(runs)
    monkeypatch.setattr(F.install_shortcuts, "make", make)
    assert _main(world, "--gpu", "cpu") == 0
    assert _main(world, "--gpu", "cpu") == 0
    assert installer.read_record(world["prefix"])["made"] == [a, b, c]
    assert seen == [(world["prefix"], "1.2.3")] * 2
    assert " 5/5  Shortcuts" in capsys.readouterr().out


def test_shortcut_failure_is_not_fatal(world, monkeypatch, capsys):
    def make(prefix, system, home, run, env=None, version="", failed=None, cluster=False):
        failed.append(("the desktop shortcut", "PowerShell exit 1"))
        return []
    monkeypatch.setattr(F.install_shortcuts, "make", make)
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    web = F.dashboard_program(world["prefix"])
    assert "These could not be made: the desktop shortcut. Start Celeris with the command below." in out
    assert f'   this computer only:         "{web}" --open' in out
    assert f'   other computers too:        "{web}" --host 0.0.0.0' in out
    assert "not made: the desktop shortcut: PowerShell exit 1" in open(world["log"], encoding="utf-8").read()
    assert installer.read_record(world["prefix"])["complete"] is True


def test_shortcut_failure_with_another_start_shortcut(world, monkeypatch, capsys):
    def make(prefix, system, home, run, env=None, version="", failed=None, cluster=False):
        failed.append(("the desktop shortcut", "PowerShell exit 1"))
        return [{"type": "shortcut", "where": "{Programs}\\Celeris.lnk"}]
    monkeypatch.setattr(F.install_shortcuts, "make", make)
    assert _main(world, "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    assert " These could not be made: the desktop shortcut.\n" in out and "command below" not in out
    assert ' Start the dashboard later\n   Choose "Celeris" in the Start menu, or run:\n' in out


def test_dry_run_makes_no_shortcuts(world, monkeypatch, capsys):
    monkeypatch.setattr(F.install_shortcuts, "make", lambda *a, **k: pytest.fail("shortcuts in a dry run"))
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0


def test_doctor_failure_keeps_record_incomplete(world, capsys):
    FakeRunner.doctor = {"ok": False, "problem": "The GPU ran out of memory.",
                         "fix": "Close other programs that use the GPU, then try again."}
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert "The GPU ran out of memory." in out and "Close other programs" in out
    assert _ends_with_log(out, world["log"])
    assert installer.read_record(world["prefix"])["complete"] is False


def test_doctor_timeout_is_a_failed_test(world, capsys):
    FakeRunner.doctor = "timeout"
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert "The CPU test did not finish" in out and "GPU test" not in out
    assert _ends_with_log(out, world["log"])
    assert installer.read_record(world["prefix"])["complete"] is False


def test_low_disk_stops_before_download(world, capsys):
    world["system"] = _win5080()
    world["free"] = 5.0
    assert _main(world) == 1
    out = capsys.readouterr().out
    assert F.MESSAGES["disk"].split("{")[0] in out and f"{F.DISK_GB['cuda']} GB" in out
    assert _ends_with_log(out, world["log"])
    assert FakeRunner.made == []
    assert not os.path.exists(os.path.join(world["prefix"], "app"))


def test_no_internet_and_proxy_messages(world, capsys):
    world["net"] = {"https://download.pytorch.org/whl/cpu/": "offline"}
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert F.MESSAGES["no_internet"].split("{")[0] in out and "download.pytorch.org" in out
    assert _ends_with_log(out, world["log"])
    world["net"] = {"https://pypi.org/simple/": "certificate"}
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert F.MESSAGES["proxy_certificate"].split("{")[0] in out and "pypi.org" in out
    assert _ends_with_log(out, world["log"])
    assert FakeRunner.made == []


def test_certificate_on_a_host_not_needed_does_not_stop(world):
    world["net"] = {"https://astral.sh/uv/install.sh": "certificate"}
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0


@pytest.mark.parametrize("case", ["driver_old", "driver_missing", "gpu_too_old", "intel_mac"])
def test_build_not_ok_stops_before_download(world, capsys, monkeypatch, case):
    world["system"] = {
        "driver_old": _linux([GPU("nvidia", "NVIDIA GeForce RTX 5080", 16.0, "560.35.03", "12.0")]),
        "driver_missing": _linux([GPU("nvidia", "NVIDIA GeForce RTX 3060", 12.0, "31.0.15.3623", "")]),
        "gpu_too_old": _linux([GPU("nvidia", "NVIDIA GeForce GTX 1080", 8.0, "580.65.06", "6.1")]),
        "intel_mac": System("macos", "macOS 14.5", "x86_64", False, None, "Intel Core i7", 8, 16.0, None, []),
    }[case]
    options = [] if case == "intel_mac" else ["--gpu", "nvidia"]
    if case == "gpu_too_old":
        monkeypatch.setattr(ib, "PUBLISHED", {"cu128", "cpu"})
    assert _main(world, *options) == 1
    out = capsys.readouterr().out
    assert {"driver_old": "; the newest driver is on https://www.nvidia.com/drivers.",
            "driver_missing": "Install the graphics driver from https://www.nvidia.com/drivers",
            "gpu_too_old": "too old for the PyTorch versions Celeris uses",
            "intel_mac": "needs a Mac with Apple silicon"}[case] in out
    assert _ends_with_log(out, world["log"])
    assert FakeRunner.made == [] and not os.path.exists(os.path.join(world["prefix"], "app"))
    if case == "driver_old":
        assert "560.35.03" in out and "570" in out and "nvidia.com" in out


def test_amd_windows_explained_before_cpu(world, capsys):
    world["system"] = System("windows", "Windows 11", "AMD64", False, None, "AMD Ryzen 7", 8, 32.0, None,
                             [GPU("amd", "AMD Radeon RX 7900 XTX", 24.0, "", "")])
    assert _main(world, "--dry-run") == 0
    out = capsys.readouterr().out
    assert F.MESSAGES["amd_windows"] in out and "Continue with the CPU? [Y/n] y" in out


def test_windows_860m_checks_only_the_cpu(world, monkeypatch, capsys):
    """Use the Windows controller survey and real doctor workload with a broken accelerator probe."""
    from celeris import doctor, gpu, install_survey

    def windows(cmd, timeout):
        if "Win32_VideoController" in cmd[-1]:
            return 0, json.dumps({"Name": "AMD Radeon 860M", "PNPDeviceID": r"PCI\VEN_1002&DEV_1114",
                                  "AdapterRAM": 512 * 2**20, "DriverVersion": "32.0.1.0"})
        if "Win32_Processor" in cmd[-1]:
            return 0, "AMD Ryzen AI 7"
        if "TotalPhysicalMemory" in cmd[-1]:
            return 0, str(32 * 2**30)
        return 1, ""  # no nvidia-smi

    with monkeypatch.context() as m:
        m.setattr(install_survey.platform, "platform", lambda: "Windows-11-10.0.26100-SP0")
        m.setattr(install_survey.platform, "machine", lambda: "AMD64")
        world["system"] = install_survey._survey_windows(windows)
    output = FakeRunner.output
    checks = []

    def broken_probe():
        raise RuntimeError("GPU initialization failed")

    def run_doctor(self, cmd, step, **kwargs):
        if "doctor" not in cmd:
            return output(self, cmd, step, **kwargs)
        with monkeypatch.context() as m:
            m.setattr(gpu, "_find_backend", broken_probe)
            m.setattr(doctor, "_driver", lambda: "")
            m.setattr(os, "environ", self.env)
            gpu._backend.cache_clear()
            try:
                result = doctor.check()
            finally:
                gpu._backend.cache_clear()
        checks.append((step, result["kind"]))
        return json.dumps(result)

    monkeypatch.setattr(FakeRunner, "output", run_doctor)
    assert _main(world) == 0
    assert checks == [("CPU test", "cpu")]
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["code"] == "amd_windows"
    assert rec["build"]["index"] == "cpu"
    assert [c[c.index("--index-url") + 1] for c in FakeRunner.made[0].calls if "--index-url" in c] == [
        "https://download.pytorch.org/whl/cpu"]
    out = capsys.readouterr().out
    assert "AMD Radeon 860M" in out and "GPU test" not in out
    assert "runs on the CPU" in out and "slow" in out and "recommend" in out


@pytest.mark.parametrize("gpus", [
    [], [GPU("intel", "Intel UHD", 1, "", "0x9a49")],
    [GPU("nvidia", "RTX 5080", 16, "560.35.03", "12.0")], [GPU("nvidia", "RTX 3060", 12, "", "")],
])
def test_no_usable_gpu_checks_cpu_and_allows_a_later_gpu(world, gpus):
    world["system"] = _linux(gpus)
    assert _main(world) == 0
    assert FakeRunner.made[-1].env.get("CELERIS_DEVICE") == "cpu"
    assert installer.read_record(world["prefix"])["build"]["kind"] == "cpu"
    world["system"] = _win5080()
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == "cuda"


@pytest.mark.parametrize("driver,fix", [
    ("560.35.03", "Update the NVIDIA driver to 570.26 or newer, then run install again"),
    ("", "Install the NVIDIA driver (or update it), then run install again"),
])
def test_cpu_offer_keeps_nvidia_driver_instructions(world, capsys, driver, fix):
    world["system"] = _linux([GPU("nvidia", "RTX 5080", 16, driver, "12.0")])
    assert _main(world) == 0
    before, prompt, _ = capsys.readouterr().out.partition("Continue with the CPU?")
    assert prompt and fix in before


@pytest.fixture
def build_env_path(world, monkeypatch):
    """Let the real installer write the .pth file even though FakeRunner creates no environment."""
    site = os.path.join(world["prefix"], "env", "lib", "python3.12", "site-packages")
    real = installer.write_build_env

    def with_site(prefix, env):
        os.makedirs(site, exist_ok=True)
        return real(prefix, env)

    monkeypatch.setattr(installer, "write_build_env", with_site)
    return os.path.join(site, installer.BUILD_ENV_PTH)


def test_nvidia_driver_repair_does_not_leave_a_cpu_override(world, build_env_path):
    world["system"] = _linux([GPU("nvidia", "RTX 5080", 16, "560.35.03", "12.0")])
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["kind"] == "cpu" and rec["build"]["env"] == {}
    assert FakeRunner.made[-1].env["CELERIS_DEVICE"] == "cpu"
    assert not os.path.exists(build_env_path)
    world["system"] = _linux([GPU("nvidia", "RTX 5080", 16, "581.15", "12.0")])
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == "cuda"


def test_broken_nvidia_driver_does_not_hide_a_working_intel_gpu(world):
    world["system"] = _linux([GPU("nvidia", "RTX 3060", 12, "", ""),
                              GPU("intel", "Intel Arc A770", 16, "", "0x56a0")])
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == "xpu"


def test_nvidia_driver_can_run_one_of_two_cards(world, monkeypatch):
    world["system"] = _mixed_driver()
    output = FakeRunner.output

    def probe(self, cmd, step, **kwargs):
        if step == "Finding CUDA GPUs for the test":
            return json.dumps(_MIXED_PROBE)
        return output(self, cmd, step, **kwargs)

    monkeypatch.setattr(FakeRunner, "output", probe)
    assert _main(world) == 0
    build = installer.read_record(world["prefix"])["build"]
    assert build["index"] == "cu126" and [g["name"] for g in build["uses"]] == ["RTX 3060"]


@pytest.mark.parametrize("failure", ["timeout", "empty", "launch"])
def test_gpu_probe_failure_retries_once_and_requires_a_real_cpu_pass(world, monkeypatch, failure):
    world["system"] = _win5080()
    output = FakeRunner.output
    checks = []

    def probe(self, cmd, step, **kwargs):
        if "doctor" not in cmd:
            return output(self, cmd, step, **kwargs)
        checks.append(step)
        if self.env.get("CELERIS_DEVICE") == "cpu":
            return '{"ok": true, "kind": "mps"}'
        if failure == "timeout":
            raise installer.StepTimeout("Timed out")
        if failure == "launch":
            raise installer.InstallError("Could not start doctor")
        return ""

    monkeypatch.setattr(FakeRunner, "output", probe)
    assert _main(world) == 1
    assert checks == ["GPU test", "CPU test"]
    assert not installer.read_record(world["prefix"])["complete"]


def test_cpu_build_asks_and_no_stops(world, monkeypatch, capsys):
    world["system"] = _linux([GPU("intel", "Intel UHD / integrated graphics (0x9a49)", 0.0, "", "0x9a49")])
    answers = iter(["n"])                                # "Continue with the CPU?" comes before the licence
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--prefix", world["prefix"], "--source", world["source"], "--no-open"]) == 1
    out = capsys.readouterr().out
    assert "Continue with the CPU? [Y/n]" in out and "Intel UHD" in out
    assert FakeRunner.made == []


def test_question_without_terminal_names_the_log(world, capsys):
    assert F.main(["--prefix", world["prefix"], "--source", world["source"], "--gpu", "cpu"]) == 1
    out = capsys.readouterr().out
    assert "run it again with --yes" in out and _ends_with_log(out, world["log"])


def test_folder_question_moves_the_early_log(world, monkeypatch, tmp_path, capsys):
    other = str(tmp_path / "chosen")
    answers = iter(["", other, ""])                      # licence, folder, Continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--source", world["source"], "--no-open", "--gpu", "cpu", "--dry-run"]) == 0
    default = os.path.join(str(tmp_path / "home"), ".local", "share", "celeris")
    assert not os.path.exists(default)                   # made only for the early log, removed again
    log = open(os.path.join(other, "install.log"), encoding="utf-8").read()
    assert "=== Celeris installer" in log and "survey: " in log and "dry run" in log


def test_another_folder_leaves_the_log_of_the_install_already_there(world, monkeypatch, tmp_path):
    """An install in the default folder and another folder typed: its whole install.log was moved into the new one."""
    default = installer.default_prefix(F.System(F._host_os(), "", "", False, None, "", 1, 0.0, None))
    assert default.startswith(str(tmp_path))
    installer.write_record(default, {"version": "0.3.0", "complete": True})
    with open(os.path.join(default, "install.log"), "wb") as f:
        f.write("=== the first install ===\nJos\u00e9\r\n".encode())
    other = str(tmp_path / "chosen")
    answers = iter(["", other, ""])                      # licence, folder, Continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--source", world["source"], "--no-open", "--gpu", "cpu", "--dry-run"]) == 0
    assert open(os.path.join(default, "install.log"), "rb").read() == "=== the first install ===\nJos\u00e9\r\n".encode()
    log = open(os.path.join(other, "install.log"), encoding="utf-8").read()
    assert "=== Celeris installer" in log and "survey: " in log and "the first install" not in log


def test_typed_folder_keeps_its_recorded_cpu_build(world, monkeypatch, tmp_path, capsys):
    """The build is chosen again from the record of the folder typed at the question: a folder installed with --gpu cpu
    keeps the CPU build, though the default folder (no install) would get CUDA."""
    world["system"] = _linux([GPU("nvidia", "NVIDIA GeForce RTX 4090", 24.0, "580.65.06", "8.9")])
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: False)
    other = str(tmp_path / "chosen")
    assert F.main(["--yes", "--prefix", other, "--source", world["source"], "--no-open", "--uv", "uv",
                   "--gpu", "cpu"]) == 0
    assert installer.read_record(other)["build"]["env"] == {"CELERIS_DEVICE": "cpu"}
    FakeRunner.made = []
    answers = iter(["", other] + [""] * 8)               # licence, folder, then Enter at every question
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--source", world["source"], "--no-open", "--uv", "uv"]) == 0
    assert "The build follows the install in" in capsys.readouterr().out
    rec = installer.read_record(other)
    assert rec["build"]["kind"] == "cpu" and rec["build"]["env"] == {"CELERIS_DEVICE": "cpu"}
    assert FakeRunner.made[0].env["CELERIS_DEVICE"] == "cpu"


def test_unwritable_folder_stops_with_yes(world, monkeypatch, capsys):
    monkeypatch.setattr(F, "_writable", lambda p: False)
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert f"Celeris cannot write to {world['prefix']}. Choose another folder, for example" in out
    assert FakeRunner.made == []


def test_unwritable_folder_asks_again(world, monkeypatch, tmp_path, capsys):
    bad, good = str(tmp_path / "bad"), str(tmp_path / "good")
    answers = iter(["", bad, good, ""])                  # licence, unwritable folder, another folder, Continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    monkeypatch.setattr(F, "_writable", lambda p: p != bad)
    assert F.main(["--source", world["source"], "--no-open", "--gpu", "cpu"]) == 0
    assert f"Celeris cannot write to {bad}." in capsys.readouterr().out
    assert installer.read_record(good)["complete"] is True


def test_writable_probe(tmp_path):
    assert F._writable(str(tmp_path / "new" / "folder"))
    if os.name == "posix" and os.geteuid() != 0:
        ro = tmp_path / "ro"
        ro.mkdir()
        ro.chmod(0o555)
        try:
            assert not F._writable(str(ro / "x"))
        finally:
            ro.chmod(0o755)


def test_unexpected_error_goes_to_log_not_screen(world, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(F, "install_into", boom)
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert "Traceback" not in out and "boom" not in out
    assert _ends_with_log(out, world["log"])
    assert "RuntimeError: boom" in open(world["log"], encoding="utf-8").read()


def test_crash_before_any_step_promises_nothing(world, monkeypatch, capsys):
    def boom(*a, **k):
        raise RuntimeError("survey broke")
    monkeypatch.setattr(F, "survey", boom)
    assert _main(world) == 1
    out = capsys.readouterr().out
    assert "The installer stopped because of an unexpected problem." in out and "continues" not in out
    assert _ends_with_log(out, world["log"]) and "Traceback" not in out
    assert "RuntimeError: survey broke" in open(world["log"], encoding="utf-8").read()


def test_dashboard_opened_detached(world, monkeypatch, capsys):
    """No shortcut to start it through (a desktop without gio / gtk-launch): celeris-web --open, detached."""
    seen = {}

    class Popen:
        def __init__(self, cmd, **kw):
            seen["cmd"], seen["kw"] = cmd, kw
    monkeypatch.setattr(F.subprocess, "Popen", Popen)
    monkeypatch.setattr(F.subprocess, "run", lambda *a, **k: pytest.fail("no shortcut to start"))
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("PATH", str(world["source"]))             # no gio, gtk-launch (or celeris) on the PATH
    assert F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--gpu", "cpu"]) == 0
    assert seen["cmd"] == [F.dashboard_program(world["prefix"]), "--open"]
    if os.name == "posix":
        assert seen["kw"]["start_new_session"] is True
    assert "PYTHONPATH" not in seen["kw"]["env"]
    assert " The dashboard is opening in your browser." in capsys.readouterr().out


def _tool(folder, name):
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, name)
    with open(p, "w", encoding="utf-8") as f:
        f.write("#!/bin/sh\n")
    os.chmod(p, 0o755)
    return p


def test_shortcut_start_command_per_os(tmp_path):
    """The dashboard at the end of the install starts as its shortcut does (a window that shows it and stops it)."""
    win = System("windows", "Windows 11", "AMD64", False, None, "", 8, 32.0, None)
    mac = System("macos", "macOS 14", "arm64", False, None, "", 8, 32.0, None)
    lnx = _linux()
    start_menu = tmp_path / "Start Menu José" / "Programs"
    start_menu.mkdir(parents=True)
    (start_menu / "Celeris.lnk").write_text("", encoding="utf-8")
    made = [{"type": "shortcut", "where": "{Desktop}\\Celeris.lnk"},
            {"type": "shortcut", "where": "{Programs}\\Celeris.lnk"}]
    folders = {"Programs": str(start_menu), "Desktop": str(tmp_path / "no desktop")}
    assert F.shortcut_start(made, win, env={"ComSpec": r"C:\Windows\system32\cmd.exe"}, folder=folders.get) == [
        r"C:\Windows\system32\cmd.exe", "/d", "/c", "start", "", str(start_menu / "Celeris.lnk")]
    assert F.shortcut_start(made[:1], win, env={}, folder=folders.get) is None          # no such file there
    assert F.shortcut_start([], win, env={}, folder=folders.get) is None
    cmd_file = str(tmp_path / "Applications" / "Celeris.command")
    mac_made = [{"type": "shortcut", "where": str(tmp_path / "Applications" / "Uninstall Celeris.command")},
                {"type": "shortcut", "where": cmd_file}]
    assert F.shortcut_start(mac_made, mac, env={}) == ["/usr/bin/open", cmd_file]
    desktop = str(tmp_path / "applications" / "celeris.desktop")
    lnx_made = [{"type": "shortcut", "where": desktop}, {"type": "link", "where": "/x/celeris"}]
    both = {"gio": "/usr/bin/gio", "gtk-launch": "/usr/bin/gtk-launch"}
    assert F.shortcut_start(lnx_made, lnx, env={"DISPLAY": ":0"}, which=both.get) == ["gio", "launch", desktop]
    assert F.shortcut_start(lnx_made, lnx, env={"WAYLAND_DISPLAY": "w"}, which={"gtk-launch": "/g"}.get) == [
        "gtk-launch", "celeris"]
    assert F.shortcut_start(lnx_made, lnx, env={"DISPLAY": ":0"}, which={}.get) is None
    assert F.shortcut_start(lnx_made, lnx, env={}, which=both.get) is None              # no screen


def _started(monkeypatch, code=0):
    seen = {"run": [], "popen": []}

    class Done:
        returncode = code

    def run(cmd, **kw):
        seen["run"].append((cmd, kw))
        return Done()

    class Popen:
        def __init__(self, cmd, **kw):
            seen["popen"].append((cmd, kw))
    monkeypatch.setattr(F.subprocess, "run", run)
    monkeypatch.setattr(F.subprocess, "Popen", Popen)
    return seen


@pytest.mark.skipif(os.name == "nt", reason="the Linux desktop entry")
def test_dashboard_started_through_the_desktop_entry(world, monkeypatch, tmp_path, capsys):
    world["system"] = _linux([GPU("nvidia", "NVIDIA RTX A6000", 48.0, "550.127.05", "8.6")], cluster="slurm")
    tools = str(tmp_path / "tools")
    _tool(tools, "gio")
    monkeypatch.setenv("PATH", tools)
    monkeypatch.setenv("DISPLAY", ":0")
    seen = _started(monkeypatch)
    assert F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"]]) == 0
    desktop = os.path.join(str(tmp_path / "home"), ".local", "share", "applications", "celeris.desktop")
    assert os.path.isfile(desktop)               # a GPU workstation with a scheduler's commands: menu entries made
    assert [c for c, _ in seen["run"]] == [["gio", "launch", desktop]] and seen["popen"] == []
    assert "PYTHONPATH" not in seen["run"][0][1]["env"]
    out = capsys.readouterr().out
    assert " The dashboard is opening in your browser." in out


@pytest.mark.skipif(os.name == "nt", reason="the Linux desktop entry")
def test_shortcut_start_failure_falls_back_to_detached(world, monkeypatch, tmp_path, capsys):
    _tool(str(tmp_path / "tools"), "gio")
    monkeypatch.setenv("PATH", str(tmp_path / "tools"))
    monkeypatch.setenv("DISPLAY", ":0")
    seen = _started(monkeypatch, code=2)        # gio found no terminal to run it in
    assert F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--gpu", "cpu"]) == 0
    assert len(seen["run"]) == 1 and [c for c, _ in seen["popen"]] == [[F.dashboard_program(world["prefix"]),
                                                                         "--open"]]
    assert " The dashboard is opening in your browser." in capsys.readouterr().out


def test_no_screen_prints_the_start_command(world, monkeypatch, capsys):
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    seen = _started(monkeypatch)
    assert F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--gpu", "cpu"]) == 0
    assert seen == {"run": [], "popen": []}
    out = capsys.readouterr().out
    web = F.dashboard_program(world["prefix"])
    assert " There is no screen here, so the dashboard was not started: start it with a command below." in out
    assert f'   this computer only:         "{web}" --open' in out
    assert "is opening in your browser" not in out


def test_wsl_without_screen_names_the_windows_shortcut(world, monkeypatch, capsys):
    world["system"] = _linux(wsl=True, memory=32.0)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.setattr(F.install_shortcuts, "make",
                        lambda *a, **k: [{"type": "shortcut", "where": "{Desktop}\\Celeris (WSL).lnk"}])
    seen = _started(monkeypatch)
    assert F.main(["--yes", "--prefix", world["prefix"], "--source", world["source"], "--gpu", "cpu"]) == 0
    assert seen == {"run": [], "popen": []}
    out = capsys.readouterr().out
    web = F.dashboard_program(world["prefix"])
    assert f' Start Celeris with the "Celeris (WSL)" shortcut on the Windows desktop, or run: "{web}" --open' in out
    assert "There is no screen here" not in out


@pytest.mark.parametrize("cpu_mac, python", [("arm64", "cpython-3.12-macos-aarch64-none"), ("x86_64", "3.12")])
def test_mac_python_follows_the_survey(world, cpu_mac, python):
    """--gpu cpu on Apple silicon (the survey says arm64 even under Rosetta): the arm64 Python; an Intel Mac: 3.12."""
    gpus = [GPU("apple", "Apple M2", 16.0, "", "")] if cpu_mac == "arm64" else []
    world["system"] = System("macos", "macOS 14.5", cpu_mac, False, None, "Apple M2", 8, 16.0, None, gpus)
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    venv = [ln for ln in open(world["log"], encoding="utf-8").read().splitlines() if " venv " in ln and ln.startswith("$")]
    assert len(venv) == 1 and f" --python {python} " in venv[0]


def test_dashboard_running_message_says_restart():
    assert F.MESSAGES["dashboard_running"].endswith(
        "If you cannot find it, restart the computer, then run install again.")


# ---- the GPU test must run on the GPU ----

@pytest.mark.parametrize("case, fix", [
    ("nvidia", "Update or reinstall the NVIDIA driver, then run install again."),
    ("wsl", "Install (or update) the NVIDIA driver for Windows; WSL uses it, then run install again."),
    ("amd", "Add your account to the render and video groups (ask your administrator) and log in again, then run "
            "install again."),
    ("intel", "Install the Intel graphics driver, then run install again."),
])
def test_explicit_gpu_test_on_the_cpu_is_a_failure(world, monkeypatch, capsys, case, fix):
    """PyTorch that cannot reach the GPU runs the test on the CPU and passes it: the installer calls that a failure."""
    nvidia = [GPU("nvidia", "NVIDIA GeForce RTX 4090", 24.0, "580.65.06", "8.9")]
    world["system"] = {"nvidia": _linux(nvidia), "wsl": _linux(nvidia, wsl=True),
                       "amd": _linux([GPU("amd", "AMD Instinct MI100", 32.0, "", "gfx908")]),
                       "intel": _linux([GPU("intel", "Intel Arc A770", 16.0, "", "0x56a0")])}[case]
    monkeypatch.setenv("CELERIS_DEVICE", "cpu")      # the user's own setting never reaches the GPU test
    FakeRunner.doctor = {"ok": True, "kind": "cpu", "name": "CPU"}
    assert _main(world, "--gpu", "nvidia" if case == "wsl" else case) == 1
    r = FakeRunner.made[0]
    assert "CELERIS_DEVICE" not in r.env
    out = capsys.readouterr().out
    assert f" PyTorch cannot use the GPU (it fell back to the CPU). {fix} {LOG_LINE}{world['log']}" in out
    assert installer.read_record(world["prefix"])["complete"] is False
    assert '"kind": "cpu"' in open(world["log"], encoding="utf-8").read()


def test_gpu_test_on_the_gpu_passes(world, capsys):
    world["system"] = _linux([GPU("amd", "AMD Instinct MI100", 32.0, "", "gfx908")])
    FakeRunner.doctor = {"ok": True, "kind": "cuda"}             # ROCm's PyTorch answers to "cuda"
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["complete"] is True


def test_device_check():
    ok = {"ok": True, "kind": "cuda"}
    assert F.device_check(ok, "cuda", "cuda") is ok
    assert F.device_check({"ok": False, "kind": "cpu", "problem": "P"}, "cuda", "cuda")["problem"] == "P"
    bad = F.device_check({"ok": True, "kind": "cpu"}, "mps", "mps")
    assert bad["ok"] is False and bad["fix"] == "Update macOS, then run install again."
    assert F.device_check({"ok": True, "kind": "cpu"}, "cpu", "cpu")["ok"] is True
    assert F.device_check({"ok": True, "kind": "mps"}, "cpu", "cpu")["ok"] is True   # --gpu cpu on Apple silicon
    assert F.device_check({"ok": True}, "cuda", "cuda")["ok"] is False          # no device named: not a pass


# ---- folders given as relative paths, the release folder ----

def test_user_path(monkeypatch, tmp_path):
    start = tmp_path / "started here"
    monkeypatch.setenv("CELERIS_INSTALL_CWD", str(start))
    _own_home(monkeypatch, tmp_path / "home")
    assert F.user_path("Celeris") == str(start / "Celeris")
    assert F.user_path("../x") == str(tmp_path / "x")
    assert F.user_path(str(tmp_path / "abs")) == str(tmp_path / "abs")
    assert F.user_path("~/c") == os.path.join(str(tmp_path / "home"), "c")
    monkeypatch.delenv("CELERIS_INSTALL_CWD")
    assert F.user_path("Celeris") == os.path.join(os.path.expanduser("~"), "Celeris")
    release = tmp_path / "celeris-1.0"                  # started in the unpacked folder (a double-click, a terminal there)
    for cwd in (release, release / "sub"):
        monkeypatch.setenv("CELERIS_INSTALL_CWD", str(cwd))
        assert F.user_path("Celeris", str(release)) == str(tmp_path / "home" / "Celeris")
    monkeypatch.setenv("CELERIS_INSTALL_CWD", str(start))
    assert F.user_path("Celeris", str(release)) == str(start / "Celeris")


def test_relative_prefix_from_the_start_folder(world, monkeypatch, tmp_path):
    start = tmp_path / "start é"
    start.mkdir()
    monkeypatch.setenv("CELERIS_INSTALL_CWD", str(start))
    monkeypatch.chdir(world["source"])                              # the bootstrap works in the release folder
    assert F.main(["--yes", "--prefix", "my celeris", "--source", world["source"], "--no-open", "--gpu", "cpu",
                   "--dry-run"]) == 0
    assert installer.read_record(str(start / "my celeris"))["dry_run"] is True
    assert not os.path.exists(os.path.join(world["source"], "my celeris"))


def test_typed_name_when_started_in_the_release_goes_to_home(world, monkeypatch, tmp_path):
    """Double-clicked (started in the release folder): typing "Celeris" means ~/Celeris, not a folder in the release."""
    monkeypatch.setenv("CELERIS_INSTALL_CWD", world["source"])
    monkeypatch.chdir(world["source"])
    answers = iter(["", "Celeris", ""])                             # licence, folder, Continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--source", world["source"], "--no-open", "--gpu", "cpu", "--dry-run"]) == 0
    assert installer.read_record(str(tmp_path / "home" / "Celeris"))["dry_run"] is True


def test_typed_relative_folder_from_the_start_folder(world, monkeypatch, tmp_path):
    start = tmp_path / "start"
    start.mkdir()
    monkeypatch.setenv("CELERIS_INSTALL_CWD", str(start))
    monkeypatch.chdir(world["source"])
    answers = iter(["", "typed", ""])                               # licence, folder, Continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--source", world["source"], "--no-open", "--gpu", "cpu", "--dry-run"]) == 0
    assert installer.read_record(str(start / "typed"))["dry_run"] is True


@pytest.mark.parametrize("where", ["inside", "holds"])
def test_prefix_and_release_must_not_nest(world, capsys, tmp_path, where):
    prefix = os.path.join(world["source"], "Installed") if where == "inside" else str(tmp_path)
    assert F.main(["--yes", "--prefix", prefix, "--source", world["source"], "--no-open", "--gpu", "cpu"]) == 1
    out = capsys.readouterr().out
    assert (" Choose a folder outside the unpacked release: this folder can be deleted after the installation. "
            + LOG_LINE) in out
    assert FakeRunner.made == [] and not os.path.exists(os.path.join(world["source"], "Installed"))
    assert not os.path.exists(os.path.join(prefix, "install.log"))


def test_typed_folder_in_the_release_is_asked_again(world, monkeypatch, tmp_path, capsys):
    good = str(tmp_path / "good")
    answers = iter(["", os.path.join(world["source"], "sub"), good, ""])   # licence, nested, another, Continue
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--source", world["source"], "--no-open", "--gpu", "cpu", "--dry-run"]) == 0
    assert "Choose a folder outside the unpacked release" in capsys.readouterr().out
    assert installer.read_record(good)["dry_run"] is True


def test_probe_uses_the_chosen_builds_index(world, monkeypatch):
    """An XPU install checks download.pytorch.org/whl/xpu/, not the CPU index."""
    asked = []
    monkeypatch.setattr(F, "reachable", lambda urls=None, **k: asked.append(list(urls)) or {u: "ok" for u in urls})
    world["system"] = _linux([GPU("intel", "Intel(R) Graphics", 4.0, "32.0.101.9028", "0xb090")])
    _main(world, "--gpu", "intel", "--torch-index", "xpu", "--dry-run")
    assert "https://download.pytorch.org/whl/xpu/" in asked[0]
    assert not any("whl/cpu" in u for u in asked[0])


def test_explicit_xpu_screen_says_used(tmp_path):
    g = GPU("intel", "Intel(R) Graphics", 4.0, "32.0.101.9028", "0xb090")
    s = _linux([g])
    lines = F.summary_lines(s, choose_build(s, "xpu"), str(tmp_path), 6, 100)
    gpu = [ln for ln in lines if "Intel(R) Graphics" in ln][0]
    assert "will be used" in gpu and "not used" not in gpu
    odd = GPU("intel", "Intel(R) Arc(TM) Graphics", 4.0, "32.0.101.9028", "0xfffe")
    s = _linux([odd])
    gpu = [ln for ln in F.summary_lines(s, choose_build(s), str(tmp_path), 6, 100) if "Arc(TM)" in ln][0]
    assert "not validated by Celeris" in gpu and "not used" not in gpu


def test_tls_timeout_and_proxy_messages_carry_the_detail(world, capsys):
    world["net"] = {"https://pypi.org/simple/": "tls"}
    assert _main(world, "--gpu", "cpu") == 1
    out = capsys.readouterr().out
    assert "cut off" in out and "pypi.org" in out and "cannot reach" not in out
    world["net"] = {"https://github.com/": "timeout"}
    assert _main(world, "--gpu", "cpu") == 1
    assert "did not answer in time" in capsys.readouterr().out
    world["net"] = {"https://github.com/": "blocked"}
    assert _main(world, "--gpu", "cpu") == 1
    assert "proxy asks for a login" in capsys.readouterr().out


def test_unvalidated_intel_gpu_test_failure_installs_cpu_and_completes(world, capsys):
    world["system"] = _linux([GPU("intel", "Intel(R) Arc(TM) Graphics", 4.0, "32.0.101.9028", "0xfffe")])
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}          # PyTorch fell back to the CPU on the XPU build
    assert _main(world) == 0                                  # --yes: finishes, not a failure
    out = capsys.readouterr().out
    assert "CPU build" in out and "--gpu intel --torch-index xpu" in out
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] is True and rec["build"]["kind"] == "cpu" and rec["build"]["index"] == "cpu"
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    assert any("whl/xpu" in c for c in cmds) and any("whl/cpu" in c and "torch" in c for c in cmds)


@pytest.mark.parametrize("system, kind, key", [
    (_win5080(), "cuda", "gpu_fallback"),
    (_linux([GPU("amd", "AMD Instinct MI100", 32, "", "gfx908")]), "rocm", "gpu_fallback"),
    (_linux([GPU("amd", "AMD Radeon 860M", 1, "", "gfx1152")]), "rocm", "gpu_fallback"),
    (_linux([GPU("intel", "Intel(R) Graphics", 4, "32.0.101.9028", "0xb090")]), "xpu", "xpu_fallback"),
    (System("macos", "macOS 15", "arm64", False, None, "Apple M2", 8, 16, None,
            [GPU("apple", "Apple M2", 16, "", "")]), "mps", "gpu_fallback"),
])
def test_failed_auto_gpu_checks_cpu_and_remembers_the_build(world, monkeypatch, capsys, system, kind, key):
    world["system"] = system
    output = FakeRunner.output
    checks = []

    def probe(self, cmd, step, **kwargs):
        if "doctor" not in cmd:
            return output(self, cmd, step, **kwargs)
        checks.append((installer.read_record(self.prefix)["build"]["kind"], self.env.get("CELERIS_DEVICE")))
        if self.env.get("CELERIS_DEVICE") == "cpu":
            return '{"ok": true, "kind": "cpu"}'
        return '{"ok": false, "problem": "GPU failed"}'

    monkeypatch.setattr(FakeRunner, "output", probe)
    assert _main(world) == 0
    assert checks == [(kind, None), ("cpu", "cpu")]
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["index"] == "cpu" and rec[key]["cpu_installed"]
    assert "runs on the CPU" in capsys.readouterr().out
    checks.clear()
    assert _main(world) == 0
    assert checks == [("cpu", "cpu")]
    assert installer.read_record(world["prefix"])[key] == rec[key]
    monkeypatch.setattr(FakeRunner, "output", output)
    assert _main(world, "--gpu", system.gpus[0].vendor) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["kind"] == kind and key not in rec


@pytest.mark.parametrize("flags", [("--gpu", "intel"), ("--torch-index", "xpu")])
def test_explicit_unvalidated_gpu_failure_stops(world, flags):
    world["system"] = _linux([_arc()])
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}
    assert _main(world, *flags) == 1
    rec = installer.read_record(world["prefix"])
    assert not rec["complete"] and rec["build"]["kind"] == "xpu" and "xpu_fallback" not in rec


def test_system_store_success_turns_uv_system_certs_on(world, monkeypatch, capsys):
    def probe(urls=None, details=None, via_system=None, **k):
        for u in urls:
            if "pypi.org" in u:
                details[u] = "SSLError: handshake failed (_ssl.c:1006)"
                via_system.add(u)
        return {u: "ok" for u in urls}
    monkeypatch.setattr(F, "reachable", probe)
    monkeypatch.delenv("UV_SYSTEM_CERTS", raising=False)
    monkeypatch.delenv("UV_NATIVE_TLS", raising=False)
    assert _main(world, "--gpu", "cpu") == 0
    assert all(r.env.get("UV_SYSTEM_CERTS") == "1" and r.env.get("UV_NATIVE_TLS") == "1" for r in FakeRunner.made)
    out = capsys.readouterr().out
    assert "UV_SYSTEM_CERTS=1" in out and "(_ssl.c:1006)" in out        # the exception text is not cut
    assert "UV_SYSTEM_CERTS=1" in open(world["log"], encoding="utf-8").read()


def test_no_system_store_leaves_uv_settings_alone(world, monkeypatch):
    monkeypatch.delenv("UV_SYSTEM_CERTS", raising=False)
    assert _main(world, "--gpu", "cpu") == 0
    assert "UV_SYSTEM_CERTS" not in FakeRunner.made[-1].env


def _arc():
    return GPU("intel", "Intel(R) Arc(TM) Graphics", 4.0, "32.0.101.9028", "0xfffe")


@pytest.fixture
def incompatible_gpu(monkeypatch):
    output = FakeRunner.output

    def check(self, cmd, step, **kwargs):
        if "doctor" in cmd and self.env.get("CELERIS_DEVICE") != "cpu":
            return '{"ok": false, "problem": "This PyTorch build cannot run on the GPU."}'
        return output(self, cmd, step, **kwargs)

    monkeypatch.setattr(FakeRunner, "output", check)


def test_xpu_fallback_is_recorded_and_remembered(world, capsys, incompatible_gpu):
    world["system"] = _linux([_arc()])
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["xpu_fallback"] == {"arch": "0xfffe", "driver": "32.0.101.9028", "cpu_installed": True}
    assert rec["build"]["kind"] == "cpu"
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    n = len(cmds)
    capsys.readouterr()
    # the next install, no flags: CPU at once, XPU never downloaded again; the record keeps the fallback
    FakeRunner.made = []
    FakeRunner.doctor = {"ok": True}
    assert _main(world) == 0
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    assert not any("whl/xpu" in c for c in cmds) and any("whl/cpu" in c for c in cmds)
    assert installer.read_record(world["prefix"])["xpu_fallback"]["driver"] == "32.0.101.9028"
    assert "earlier" in capsys.readouterr().out


def test_xpu_fallback_ignored_with_flag_or_new_driver(world):
    world["system"] = _linux([_arc()])
    rec = {"xpu_fallback": {"arch": "0xfffe", "driver": "32.0.101.9028"}}
    class A:  # the flags of _choose
        torch_index = None
        gpu = None
    assert F._choose(A, world["system"], rec).kind == "cpu"
    assert F._choose(A, world["system"], None).kind == "xpu"
    newer = _linux([GPU("intel", "Intel(R) Arc(TM) Graphics", 4.0, "32.0.101.9999", "0xfffe")])
    assert F._choose(A, newer, rec).kind == "xpu"
    A.gpu = "intel"
    assert F._choose(A, world["system"], rec).kind == "xpu"
    A.gpu, A.torch_index = None, "xpu"
    assert F._choose(A, world["system"], rec).kind == "xpu"


def test_cpu_reinstall_failure_keeps_environment_without_pinning_untested_build(world, monkeypatch):
    world["system"] = _linux([_arc()])
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}
    removed, real_rmtree = [], installer._rmtree
    monkeypatch.setattr(installer, "_rmtree", lambda p: (removed.append(p), real_rmtree(p))[1] if "env" not in os.path.basename(p) else removed.append(p))
    run = FakeRunner.run

    def failing(self, cmd, step, on_line=None):
        if "whl/cpu" in " ".join(cmd):
            raise installer.InstallError("download failed")
        py = installer.env_python(self.prefix)                  # a working environment: its python exists
        os.makedirs(os.path.dirname(py), exist_ok=True)
        open(py, "a", encoding="utf-8").close()
        return run(self, cmd, step, on_line)

    monkeypatch.setattr(FakeRunner, "run", failing)
    assert _main(world) == 1
    assert os.path.join(world["prefix"], "env") not in removed          # the environment is never deleted
    assert os.path.exists(installer.env_python(world["prefix"]))
    rec = installer.read_record(world["prefix"])
    assert "xpu_fallback" not in rec
    assert rec["complete"] is False
    monkeypatch.setattr(FakeRunner, "run", run)
    # The CPU never passed, so the next install tests the GPU again.
    FakeRunner.made, FakeRunner.doctor = [], {"ok": True}
    assert _main(world) == 0
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    assert installer.read_record(world["prefix"])["build"]["kind"] == "xpu"
    assert any("doctor" in c for c in cmds)


def test_after_a_dry_run_an_unreachable_cpu_index_still_says_the_install_is_incomplete(world, capsys):
    """A dry run left no app to put back: the next real install whose GPU test fails while the CPU build's index cannot
    be reached says the environment is left as it is and the install incomplete, as without the dry run."""
    world["system"] = _linux([_arc()])
    assert _main(world, "--dry-run") == 0
    assert installer.read_record(world["prefix"])["dry_run"] is True
    capsys.readouterr()
    FakeRunner.made, FakeRunner.doctor = [], {"ok": True, "kind": "cpu"}
    world["net"] = {"https://download.pytorch.org/whl/cpu/": "tls"}
    assert _main(world) == 1
    out = capsys.readouterr().out
    assert "CPU build of PyTorch" in out and "left as it is" in out, out


def test_a_stale_dry_run_record_over_an_app_still_puts_the_app_back(world, capsys):
    """A dry run's record over an installed app (a record that is not the folder's truth): the app is there, so a real
    install whose GPU test fails while the CPU build's index cannot be reached puts it back, as under any record."""
    world["system"] = _linux([_arc()])
    app = os.path.join(world["prefix"], "app")
    os.makedirs(app)
    with open(os.path.join(app, "kept"), "w", encoding="utf-8") as f:
        f.write("kept")
    installer.write_record(world["prefix"], {"version": "1.2.3", "dry_run": True, "complete": False})
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}
    world["net"] = {"https://download.pytorch.org/whl/cpu/": "tls"}
    assert _main(world) == 1
    out = capsys.readouterr().out
    assert "were put back" in out and "left as it is" not in out, out
    assert open(os.path.join(app, "kept"), encoding="utf-8").read() == "kept", out


def test_cpu_index_unreachable_leaves_the_environment_and_says_so(world, capsys):
    world["system"] = _linux([_arc()])
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}
    world["net"] = {"https://download.pytorch.org/whl/cpu/": "tls"}
    assert _main(world) == 1
    out = capsys.readouterr().out
    assert "CPU build of PyTorch" in out and "left as it is" in out
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    assert not any("whl/cpu" in c for c in cmds)
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] is False and "xpu_fallback" not in rec


def test_older_cpu_install_on_unvalidated_intel_stays_cpu_on_upgrade(world, capsys):
    world["system"] = _linux([_arc()])
    class A:
        torch_index = None
        gpu = None
    old = {"complete": True, "build": {"kind": "cpu", "index": "cpu"}}        # an older installer, no xpu_fallback
    b = F._choose(A, world["system"], old)
    assert b.kind == "cpu" and "--gpu intel" in b.reason
    assert F._choose(A, world["system"], None).kind == "xpu"                  # a fresh install tries XPU
    assert F._choose(A, world["system"], {"complete": True, "build": {"kind": "xpu"}}).kind == "xpu"
    A.gpu = "intel"
    assert F._choose(A, world["system"], old).kind == "xpu"
    listed = _linux([GPU("intel", "Intel(R) Graphics", 4.0, "32.0.101.9028", "0xb090")])
    A.gpu = None
    assert F._choose(A, listed, old).kind == "xpu"                            # a listed GPU: as before


def _igpu():
    return GPU("amd", "AMD Radeon 780M", 0.5, "", "gfx1103")


def _jetson_system():
    s = System("linux", "Ubuntu 22.04", "aarch64", False, None, "ARMv8", 6, 7.4, None,
               [GPU("nvidia", "NVIDIA Jetson Orin Nano", 7.4, "", "8.7")])
    s.jetson = "R36.4.3"
    return s


@pytest.mark.parametrize("which", ["amd", "jetson"])
def test_amd_override_and_jetson_gpu_test_failure_installs_cpu_and_is_remembered(world, capsys, which, incompatible_gpu):
    """Not the Intel message: each its own text, recorded as gpu_fallback; the next run takes the CPU build at once
    (no GPU build downloaded again)."""
    world["system"] = _linux([_igpu()]) if which == "amd" else _jetson_system()
    assert _main(world) == 0
    out = capsys.readouterr().out
    assert "Intel GPU" not in out and "XPU" not in out and "CPU build" in out
    assert ("HSA_OVERRIDE_GFX_VERSION" in out and "--gpu amd" in out) if which == "amd" else \
        ("CUDA 12.9" in out and "--gpu nvidia" in out)
    rec = installer.read_record(world["prefix"])
    fb = rec["gpu_fallback"]
    assert "xpu_fallback" not in rec and fb["cpu_installed"] is True and rec["build"]["kind"] == "cpu"
    assert (fb["vendor"], fb["index"]) == (("amd", "rocm7.1") if which == "amd" else ("nvidia", "jp6-cu129"))
    FakeRunner.made = []
    FakeRunner.doctor = {"ok": True}
    assert _main(world) == 0
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    gpu_index = "whl/rocm7.1" if which == "amd" else "jetson-ai-lab"
    assert not any(gpu_index in c for c in cmds) and any("whl/cpu" in c for c in cmds)
    assert "earlier" in capsys.readouterr().out


def test_existing_jetson_fallback_keeps_cpu(world):
    world["system"] = _jetson_system()
    rec = {"gpu_fallback": {"vendor": "nvidia", "index": "jp6-cu129", "arch": "8.7",
                             "driver": "", "cpu_installed": True}}
    assert F._choose(F._parse([]), world["system"], rec).kind == "cpu"


def test_gpu_fallback_ignored_with_flag_or_another_index(world):
    rec = {"gpu_fallback": {"vendor": "amd", "index": "rocm7.1", "arch": "gfx1103", "driver": ""}}
    class A:
        torch_index = None
        gpu = None
    s = _linux([_igpu()])
    assert F._choose(A, s, rec).kind == "cpu"
    assert F._choose(A, s, {"gpu_fallback": {**rec["gpu_fallback"], "index": "rocm6.4"}}).kind == "rocm"
    assert F._choose(A, s, {"xpu_fallback": {"arch": "gfx1103", "driver": ""}}).kind == "rocm"   # Intel's record
    A.gpu = "amd"
    b = F._choose(A, s, rec)
    assert b.kind == "rocm" and b.env == {"HSA_OVERRIDE_GFX_VERSION": "11.0.0"}


def test_macos_13_installs_the_cpu_build_with_a_note(world, monkeypatch, capsys):
    """Apple silicon on macOS 13: PyTorch's Metal needs macOS 14, so the default install takes the CPU build (torch 2.11.0,
    the newest wheel for macOS 13, from the cpu index), says why, and the GPU test expects the CPU."""
    world["system"] = System("macos", "macOS 13.6", "arm64", False, None, "Apple M1", 8, 16.0, None,
                             [GPU("apple", "Apple M1", 16.0, "", "")])
    monkeypatch.setattr(installer, "macos_version", lambda: "13.6")
    assert _main(world) == 0
    out = capsys.readouterr().out
    assert "Metal) from macOS 14 on; this Mac has macOS 13.6, so Celeris will run on the CPU" in out
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] is True and rec["build"]["kind"] == "cpu" and rec["build"]["index"] == "cpu"
    cmds = [c for r in FakeRunner.made for c in r.calls]
    torch = next(c for c in cmds if "torch==2.11.0" in c)
    assert torch[-2:] == ["--index-url", "https://download.pytorch.org/whl/cpu"]
    assert any("doctor" in c for c in cmds)                # (the GPU test ran and passed on the CPU: complete)


@pytest.mark.parametrize("automatic", [False, True])
def test_gpu_cpu_on_apple_silicon_stays_on_the_processor(world, build_env_path, automatic):
    """--gpu cpu on an M-series Mac: the CPU build is the Metal wheel, so the choice is kept as CELERIS_DEVICE=cpu in
    every process of the install (the environment's .pth) and the GPU test must run on the processor."""
    world["system"] = System("macos", "macOS 15.1", "arm64", False, None, "Apple M2 Pro", 12, 32.0, None,
                             [GPU("apple", "Apple M2 Pro", 32.0, "", "")])
    if automatic:
        FakeRunner.doctor = {"ok": True, "kind": "cpu"}    # Metal unavailable
        assert _main(world) == 0
    else:
        assert _main(world, "--gpu", "cpu") == 0
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["kind"] == "cpu"
    assert rec["build"]["env"] == ({} if automatic else {"CELERIS_DEVICE": "cpu"})
    pth = open(build_env_path, encoding="utf-8").read()
    assert "os.environ.setdefault('CELERIS_DEVICE', 'cpu')" in pth
    assert FakeRunner.made[0].env["CELERIS_DEVICE"] == "cpu"
    # A macOS upgrade allows Metal again unless the user explicitly chose the CPU.
    world["system"].os_label = "macOS 15.2"
    FakeRunner.made, FakeRunner.doctor = [], {"ok": True}
    assert _main(world, *([] if automatic else ["--gpu", "apple"])) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == "mps"
    assert not os.path.exists(build_env_path)


def test_device_check_strict_cpu():
    assert F.device_check({"ok": True, "kind": "mps"}, "cpu", "cpu", strict=True)["ok"] is False
    assert F.device_check({"ok": True, "kind": "cpu"}, "cpu", "cpu", strict=True)["ok"] is True


@pytest.mark.parametrize("mask, selected", [(None, "1"), ("GPU-old,GPU-new", "GPU-new")])
def test_mixed_cuda_install_tests_a_supported_gpu(world, monkeypatch, capsys, mask, selected):
    if mask is None:
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    else:
        monkeypatch.setenv("CUDA_VISIBLE_DEVICES", mask)
    world["system"] = _linux([GPU("nvidia", "NVIDIA GeForce GTX 1080", 8.0, "581.15", "6.1"),
                              GPU("nvidia", "NVIDIA GeForce RTX 5090", 32.0, "581.15", "12.0")])
    output = FakeRunner.output

    def cuda_output(self, cmd, step, **kw):
        if step == "Finding CUDA GPUs for the test":
            assert self.env.get("CUDA_VISIBLE_DEVICES") == mask
            return json.dumps({"devices": [["NVIDIA GeForce GTX 1080", [6, 1]], ["NVIDIA GeForce RTX 5090", [12, 0]]],
                               "uuids": ["GPU-old", "GPU-new"]})
        if "doctor" in cmd:
            if self.env.get("CUDA_VISIBLE_DEVICES") == selected:
                return '{"ok": true, "kind": "cuda", "name": "NVIDIA GeForce RTX 5090"}'
            return '{"ok": false, "kind": "cuda", "problem": "The GTX 1080 cannot run this build."}'
        return output(self, cmd, step, **kw)

    monkeypatch.setattr(FakeRunner, "output", cuda_output)
    assert _main(world) == 0
    out = capsys.readouterr().out
    assert "Testing NVIDIA GeForce RTX 5090" in out
    assert "NVIDIA GeForce GTX 1080 cannot run this build, but Celeris still sees it" in out
    assert "Left out" in out and "CUDA_VISIBLE_DEVICES" in out
    assert FakeRunner.made[0].env.get("CUDA_VISIBLE_DEVICES") == mask
    assert installer.read_record(world["prefix"])["build"]["env"] == {}
    rec = installer.read_record(world["prefix"])
    assert rec["supported_cuda_uuids"] == ["GPU-new"]
    assert rec["unsupported_cuda_uuids"] == ["GPU-old"]


def test_explicit_build_below_the_driver_floor_warns_and_installs(world, capsys):
    world["system"] = _linux([GPU("nvidia", "NVIDIA A100-SXM4-80GB", 80.0, "535.183.06", "8.0")])
    assert _main(world, "--torch-index", "cu130") == 0
    out = capsys.readouterr().out
    assert "Warning: the CUDA 13.0 build (cu130) needs NVIDIA driver 580 or newer" in out
    assert installer.read_record(world["prefix"])["build"]["index"] == "cu130"


def test_a_dry_run_with_gpu_cpu_does_not_choose_the_next_installs_build(world, monkeypatch):
    """--gpu cpu --dry-run on a computer with a CUDA card writes its record (dry_run, the CPU build) for inspection;
    the next real install without flags chooses as if no install were there (CUDA), not the dry run's CPU."""
    world["system"] = _linux([GPU("nvidia", "NVIDIA GeForce RTX 4090", 24.0, "580.65.06", "8.9")])
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: False)
    assert _main(world, "--gpu", "cpu", "--dry-run") == 0
    rec = installer.read_record(world["prefix"])
    assert rec["dry_run"] is True and rec["build"]["env"] == {"CELERIS_DEVICE": "cpu"}
    FakeRunner.made = []
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] is True and "dry_run" not in rec
    assert rec["build"]["kind"] == "cuda" and "CELERIS_DEVICE" not in (rec["build"].get("env") or {}), rec["build"]


def test_gpu_cpu_is_kept_by_a_later_install_without_flags(world, monkeypatch, capsys):
    """--gpu cpu on Apple silicon, then a plain upgrade or repair: the processor stays chosen (no switch to Metal)."""
    world["system"] = System("macos", "macOS 15.1", "arm64", False, None, "Apple M2 Pro", 12, 32.0, None,
                             [GPU("apple", "Apple M2 Pro", 32.0, "", "")])
    monkeypatch.setattr(F, "dashboard_running", lambda prefix: False)
    assert _main(world, "--gpu", "cpu") == 0
    FakeRunner.made = []
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["build"]["kind"] == "cpu" and rec["build"]["env"] == {"CELERIS_DEVICE": "cpu"}
    assert FakeRunner.made[0].env["CELERIS_DEVICE"] == "cpu"
    assert _main(world, "--gpu", "apple") == 0                    # a flag changes it
    assert installer.read_record(world["prefix"])["build"]["kind"] == "mps"


@pytest.mark.parametrize("accept", [False, True])
def test_unsupported_gpu_offers_cpu(world, monkeypatch, capsys, accept):
    world["system"] = _linux([GPU("nvidia", "NVIDIA Tesla K20", 5.0, "470.256.02", "3.5")])
    answers = iter(["" if accept else "n", "", ""])
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    result = F.main(["--prefix", world["prefix"], "--source", world["source"], "--no-open", "--uv", "uv"])
    out = capsys.readouterr().out
    assert "Tesla K20" in out and "Continue with the CPU? [Y/n]" in out
    assert result == (0 if accept else 1)
    if accept:
        assert installer.read_record(world["prefix"])["build"]["kind"] == "cpu"
    else:
        assert FakeRunner.made == []


def test_dry_run_only_prints_the_requested_update_policy(world, monkeypatch, capsys, tmp_path):
    from celeris import siteconfig
    policy = tmp_path / "updates"
    policy.write_text("allowed", encoding="utf-8")
    monkeypatch.setattr(siteconfig, "can_write_system", lambda: True)
    monkeypatch.setattr(siteconfig, "update_policy",
                        lambda: {"level": policy.read_text(encoding="utf-8"), "text": "Updates are disabled."})

    def write_updates(level):
        policy.write_text(level, encoding="utf-8")
        return policy

    monkeypatch.setattr(siteconfig, "write_updates", write_updates)
    assert _main(world, "--dry-run", "--updates", "off") == 0
    assert policy.read_text(encoding="utf-8") == "allowed"
    assert "would set the update policy for every account on this computer to off" in capsys.readouterr().out


def test_masked_cuda_install_leaves_unprobed_gpu_eligible(world, monkeypatch, tmp_path):
    import sys

    from celeris import gpulock, scheduler
    from celeris.project import Project

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-a")
    world["system"] = _linux([GPU("nvidia", "GTX 1080", 8.0, "581.15", "6.1"),
                              GPU("nvidia", "RTX 5090 A", 32.0, "581.15", "12.0"),
                              GPU("nvidia", "RTX 5090 B", 32.0, "581.15", "12.0")])
    output = FakeRunner.output

    def cuda_output(self, cmd, step, **kw):
        if step == "Finding CUDA GPUs for the test":
            assert self.env["CUDA_VISIBLE_DEVICES"] == "GPU-a"
            return json.dumps({"devices": [["RTX 5090 A", [12, 0]]], "uuids": ["GPU-a"]})
        if "doctor" in cmd:
            return '{"ok": true, "kind": "cuda", "name": "RTX 5090 A"}'
        return output(self, cmd, step, **kw)

    monkeypatch.setattr(FakeRunner, "output", cuda_output)
    assert _main(world) == 0

    monkeypatch.setattr(sys, "prefix", os.path.join(world["prefix"], "env"))
    monkeypatch.setenv("CELERIS_DEVICE", "cuda")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-b")
    monkeypatch.setattr(gpulock, "gpu_table", lambda: [{"index": 1, "uuid": "GPU-b", "name": "RTX 5090 B"}])
    project = Project(str(tmp_path / "project"))
    job = project.new_job("Refine3D", {"gpus": "auto"})
    assert scheduler.place(job, {1: 0}) == [1]


def test_gpu_row_follows_cuda_visible_devices(monkeypatch, tmp_path):
    """Four cards and CUDA_VISIBLE_DEVICES=0,2: the row said "all will be used"; it says how many will."""
    cards = [GPU("nvidia", "NVIDIA RTX A5000", 24.0, "570.86", "8.6") for _ in range(4)]
    s = _linux(cards)
    b = choose_build(s)

    def row():
        return [ln for ln in F.summary_lines(s, b, str(tmp_path), 6, 100) if "RTX A5000" in ln][0]
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert "all will be used" in row()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,2")
    assert "2 of 4 will be used (CUDA_VISIBLE_DEVICES)" in row()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa")
    assert "1 of 4 will be used" in row()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert "CUDA_VISIBLE_DEVICES hides them" in row()
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1,2,3")
    assert "all will be used" in row()


def test_disk_row_names_the_mount_a_link_points_into(tmp_path, monkeypatch):
    """/scratch a link to a folder on another mount: the disk row named the link's own mount ("/")."""
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target)
    mounts = {str(target)}
    monkeypatch.setattr(F.os.path, "ismount", lambda p: str(p) in mounts or str(p) == os.path.dirname(str(p)))
    assert F._disk_place(_linux(), str(link / "Celeris")) == str(target)


@pytest.mark.parametrize("shell, existing, profile", [
    ("/bin/zsh", {}, ".zprofile"),
    ("/bin/bash", {".bash_profile": "# mine\n"}, ".bash_profile"),
    ("/bin/bash", {}, ".profile"),
])
def test_path_step_adds_the_link_folder_to_the_login_profile(tmp_path, monkeypatch, shell, existing, profile):
    """macOS's zsh never searches ~/.local/bin: "after the next login" was false there. With --yes (or the user's yes)
    the folder goes into the shell's login profile; the uninstall takes exactly that line out again."""
    from celeris import install_shortcuts as sc
    home = tmp_path / "home"
    home.mkdir()
    for name, text in existing.items():
        (home / name).write_text(text, encoding="utf-8")
    d = str(home / ".local" / "bin")
    made = [{"type": "link", "where": os.path.join(d, "celeris")}]
    console = F.Console(interactive=False, yes=True)
    args = type("A", (), {"yes": True})()
    s = System("macos", "macOS 15", "arm64", False, None, "Apple M4", 10, 32.0, None, [])
    monkeypatch.delenv("ZDOTDIR", raising=False)
    note, added = F.path_step(console, args, s, made, home=str(home), path="/usr/bin:/bin", shell=shell)
    p = home / profile
    line = 'export PATH="$HOME/.local/bin:$PATH"'
    assert added["type"] == "profile" and added["where"] == str(p) and line in added["block"]
    assert line in p.read_text(encoding="utf-8") and "new terminal windows" in note and line in note
    sc.remove([added], lambda cmd: 0, s, str(tmp_path / "prefix"))
    assert p.read_text(encoding="utf-8") == existing.get(profile, "")


def test_path_step_leaves_a_profile_that_adds_the_folder_and_asks_otherwise(tmp_path):
    """Debian's ~/.profile already adds ~/.local/bin at login: only the note. Without --yes and no terminal, or for a
    shell whose profile it cannot write (fish): nothing changed, the full path and the line to add are said."""
    home = tmp_path / "home"
    home.mkdir()
    (home / ".profile").write_text('if [ -d "$HOME/.local/bin" ] ; then\n    PATH="$HOME/.local/bin:$PATH"\nfi\n',
                                   encoding="utf-8")
    d = str(home / ".local" / "bin")
    made = [{"type": "link", "where": os.path.join(d, "celeris")}]
    s = _linux()
    yes, no = type("A", (), {"yes": True})(), type("A", (), {"yes": False})()
    note, added = F.path_step(F.Console(False, True), yes, s, made, home=str(home), path="/usr/bin", shell="/bin/bash")
    assert added is None and "next login" in note
    (home / ".profile").unlink()
    note, added = F.path_step(F.Console(False, False), no, s, made, home=str(home), path="/usr/bin", shell="/bin/bash")
    assert added is None and not (home / ".profile").exists() and 'export PATH="$HOME/.local/bin:$PATH"' in note
    note, added = F.path_step(F.Console(False, True), yes, s, made, home=str(home), path="/usr/bin",
                              shell="/usr/bin/fish")
    assert added is None and os.path.join(d, "celeris") in note and f"fish_add_path {d}" in note
    assert "export" not in note
    assert F.path_step(F.Console(False, True), yes, s, made, home=str(home), path=d, shell="/bin/zsh") == (None, None)


def test_licence_prompt_names_no_window_and_uninstall_names_what_it_keeps(tmp_path, monkeypatch):
    import inspect
    assert "close this window" not in inspect.getsource(F)
    cfg, src = tmp_path / "cfg", tmp_path / "unpacked"
    (src / ".celeris-bootstrap").mkdir(parents=True)
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(cfg))
    args = type("A", (), {"source": str(src)})()
    assert len(F.kept_after_uninstall(args)) == 1 and not cfg.exists()     # (the folder is never made here)
    cfg.mkdir()
    lines = F.kept_after_uninstall(args)
    assert str(cfg) in lines[0] and str(src / ".celeris-bootstrap") in lines[1]


def test_profile_block_round_trip_is_byte_exact(tmp_path, monkeypatch):
    """Uninstall takes out exactly the installer's block: a profile in another encoding (Latin-1 bytes), without a final
    newline, through a link into a dotfiles folder, keeps every other byte and its mode; a linked profile stays a link.
    Linux says "after you log in again"; a commented PATH line does not count as present; ZDOTDIR is zsh's folder."""
    from celeris import install_shortcuts as sc
    home = tmp_path / "home"
    (home / "dots").mkdir(parents=True)
    real = home / "dots" / "profile"
    original = b"# caf\xe9 settings\n# export PATH=\"$HOME/.local/bin:$PATH\"\nalias ll='ls -l'"      # (no final newline)
    real.write_bytes(original)
    posix = sys.platform != "win32"                 # (Windows: no symlink privilege, no POSIX modes - bytes only)
    if posix:
        os.chmod(real, 0o600)
        (home / ".profile").symlink_to(real)
    else:
        real = home / ".profile"
        real.write_bytes(original)
    d = str(home / ".local" / "bin")
    made = [{"type": "link", "where": os.path.join(d, "celeris")}]
    yes = type("A", (), {"yes": True})()
    note, added = F.path_step(F.Console(False, True), yes, _linux(), made, home=str(home), path="/usr/bin",
                              shell="/bin/sh")
    assert added is not None and "after you log in again" in note       # (the commented line was not taken as one)
    assert real.read_bytes().startswith(original + b"\n\n# Added by the Celeris installer")
    sc.remove([added], lambda cmd: 0, _linux(), str(tmp_path / "prefix"))
    assert real.read_bytes() == original
    if posix:
        assert (home / ".profile").is_symlink() and (real.stat().st_mode & 0o777) == 0o600
    real.write_bytes(original + b"\nmine\n")                         # (block gone by hand: nothing touched)
    assert sc.remove_profile_block(str(real), added["block"]) is False
    assert real.read_bytes() == original + b"\nmine\n"
    zd = tmp_path / "zdot"
    zd.mkdir()
    monkeypatch.setenv("ZDOTDIR", str(zd))
    assert F.login_profile(str(home), "/bin/zsh") == str(zd / ".zprofile")


def test_profile_block_is_taken_out_when_the_record_cannot_be_written(world, monkeypatch, capsys):
    """The PATH block is recorded with the install, or taken out again: an install record that cannot be written
    would leave a block no uninstall finds."""
    home = os.environ["HOME"]
    d = os.path.join(home, ".local", "bin")
    monkeypatch.setattr(F, "login_profile", lambda *a, **k: os.path.join(home, ".profile"))
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    real = F.write_record
    calls = []

    def flaky(prefix, rec, **k):
        calls.append(rec)
        if any(m.get("type") == "profile" for m in rec.get("made") or []):
            raise OSError(28, "No space left on device")
        return real(prefix, rec, **k)
    monkeypatch.setattr(F, "write_record", flaky)
    monkeypatch.setattr(F, "_shortcuts_step",
                        lambda prefix, system, rec, cluster=False: ([{"type": "link", "where": os.path.join(d, "celeris")}], []))
    assert _main(world, "--yes", "--gpu", "cpu") == 0
    out = capsys.readouterr().out
    prof = os.path.join(home, ".profile")
    assert not os.path.exists(prof) or "Celeris installer" not in open(prof, encoding="utf-8").read()
    assert "could not be written" in out


def test_windows_disk_row_resolves_junctions(monkeypatch):
    """C:\\Users\\me\\Celeris a junction into D:\\data: the row names D:, the drive the files go to."""
    s = System("windows", "Windows 11", "AMD64", False, None, "x", 8, 32.0, None, [])
    monkeypatch.setattr(F, "_final_path", lambda p: "D:\\data\\Celeris")
    assert F._disk_place(s, "C:\\Users\\me\\Celeris") == "D:"


@pytest.mark.parametrize("copies", [True, False], ids=["acl-kept", "acl-not-kept"])
def test_profile_edit_keeps_its_acl_or_leaves_the_file(tmp_path, monkeypatch, copies):
    """A profile with an ACL (a named reader; the group denied): the edited copy gets every extended attribute -
    system.posix_acl_access too - before it replaces the file; where one cannot be copied the file is left as it was
    and the lines to remove by hand are said (a new file without the ACL would let the group read it)."""
    from celeris import install_shortcuts as sc
    prof = tmp_path / ".profile"
    block = "\n# Added by the Celeris installer: the celeris commands\nexport PATH=\"$HOME/.local/bin:$PATH\"\n"
    prof.write_bytes(b"umask 027\n" + block.encode())
    acl = b"\x02\x00\x00\x00named-reader"
    got = {}
    monkeypatch.setattr(sc.os, "listxattr", lambda p: ["system.posix_acl_access"] if str(p) == str(prof) else [],
                        raising=False)
    monkeypatch.setattr(sc.os, "getxattr", lambda p, n: acl, raising=False)

    def setx(p, n, v):
        if not copies:
            raise PermissionError(1, "Operation not permitted")
        got[n] = v
    monkeypatch.setattr(sc.os, "setxattr", setx, raising=False)
    if copies:
        assert sc.remove_profile_block(str(prof), block)
        assert prof.read_bytes() == b"umask 027\n" and got == {"system.posix_acl_access": acl}
    else:
        with pytest.raises(sc.ProfileKept, match="remove these lines yourself") as e:
            sc.remove_profile_block(str(prof), block)
        assert prof.read_bytes() == b"umask 027\n" + block.encode() and 'export PATH="$HOME/.local/bin:$PATH"' in str(e.value)
        assert not [n for n in os.listdir(tmp_path) if n.startswith(".celeris-profile-")]


def _mixed_driver():
    return _linux([GPU("nvidia", "RTX 5080", 16, "560.35.03", "12.0"),
                   GPU("nvidia", "RTX 3060", 12, "560.35.03", "8.6")])


_MIXED_PROBE = {"devices": [["RTX 5080", [12, 0]], ["RTX 3060", [8, 6]]], "uuids": ["GPU-new", "GPU-old"]}


@pytest.mark.parametrize("text,exit_code", [
    ("", 1), (json.dumps(_MIXED_PROBE), 1), ("no result", 0), ("{}", 0),
    ('{"devices": [], "uuids": []}', 0),
    ('{"devices": [["GPU", [12, 0]]], "uuids": ["GPU-new"]}', 0),  # no compatible card
    ('{"devices": [["GPU", ["8", 6]]], "uuids": ["GPU-old"]}', 0),
    ('{"devices": [null], "uuids": ["GPU-old"]}', 0),
    (json.dumps(dict(_MIXED_PROBE, uuids=["GPU-new"])), 0),
    (json.dumps(dict(_MIXED_PROBE, uuids=["", "GPU-old"])), 0),
    (json.dumps(dict(_MIXED_PROBE, uuids=["GPU-old", "GPU-old"])), 0),
])
def test_bad_mixed_cuda_probe_cannot_install_unfiltered_cuda(world, monkeypatch, text, exit_code):
    world["system"] = _mixed_driver()
    output = FakeRunner.output
    checks = []

    def probe(self, cmd, step, **kwargs):
        if step == "Finding CUDA GPUs for the test":
            runner = installer.Runner(self.prefix, self.env, self.log_path)
            code = f"print({text!r}); raise SystemExit({exit_code})"
            return runner.output([sys.executable, "-I", "-c", code], step, **kwargs)
        if "doctor" in cmd:
            checks.append(self.env.get("CELERIS_DEVICE"))
        return output(self, cmd, step, **kwargs)

    monkeypatch.setattr(FakeRunner, "output", probe)
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert checks == ["cpu"] and rec["complete"] and rec["build"]["kind"] == "cpu"
    assert "unsupported_cuda_uuids" not in rec
    assert F._choose(F._parse([]), world["system"], rec).kind == "cuda"


@pytest.mark.parametrize("failure", [installer.InstallError, installer.StepTimeout])
def test_mixed_cuda_probe_failure_uses_checked_cpu_fallback(world, monkeypatch, failure):
    world["system"] = _mixed_driver()
    output = FakeRunner.output
    checks = []

    def probe(self, cmd, step, **kwargs):
        if step == "Finding CUDA GPUs for the test":
            raise failure("Could not probe CUDA GPUs")
        if "doctor" in cmd:
            checks.append(self.env.get("CELERIS_DEVICE"))
        return output(self, cmd, step, **kwargs)

    monkeypatch.setattr(FakeRunner, "output", probe)
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert checks == ["cpu"] and rec["complete"] and rec["build"]["kind"] == "cpu"


def test_mixed_cuda_retry_advice_selects_the_working_card():
    import re
    system = _mixed_driver()
    gpu = F._automatic_build(system)
    for message in (F.fallback_text(gpu), F._cpu_after_gpu_test(system, gpu, "failed").reason):
        flags = re.search(r"(--gpu|--torch-index) ([a-z0-9]+)", message).groups()
        retry = F._choose(F._parse(list(flags)), system)
        assert retry.ok and retry.index == "cu126" and [g.name for g in retry.uses] == ["RTX 3060"]


@pytest.mark.parametrize("failure", ["timeout", "busy or unavailable", "The GPU ran out of memory.", "launch", "empty",
                                     "invisible", "malformed"])
@pytest.mark.parametrize("system,kind", [(_win5080(), "cuda"), (_linux([_arc()]), "xpu")])
def test_temporary_gpu_failure_retries_gpu_on_next_install(world, monkeypatch, failure, system, kind):
    world["system"] = system
    output = FakeRunner.output

    def transient(self, cmd, step, **kwargs):
        if "doctor" in cmd and self.env.get("CELERIS_DEVICE") != "cpu":
            if failure == "timeout":
                raise installer.StepTimeout("Timeout")
            if failure == "launch":
                raise installer.InstallError("Could not start doctor")
            if failure == "empty":
                return ""
            if failure == "invisible":
                return '{"ok": true, "kind": "cpu"}'
            if failure == "malformed":
                return '{"kind": "cpu"}'
            return json.dumps(dict(ok=False, problem=failure))
        return output(self, cmd, step, **kwargs)

    monkeypatch.setattr(FakeRunner, "output", transient)
    assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["kind"] == "cpu"
    assert "gpu_fallback" not in rec and "xpu_fallback" not in rec
    monkeypatch.setattr(FakeRunner, "output", output)
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == kind


@pytest.mark.parametrize("error,next_build", [
    (ImportError("DLL load failed while importing _C"), "cpu"),
    (ImportError("DLL load failed while importing _C: The paging file is too small for this operation to complete."), "xpu"),
    (ImportError("DLL load failed: [WinError 1455]"), "xpu"),
    (ImportError("library not loaded: Cannot allocate memory"), "xpu"),
    (ImportError("interrupted during startup"), "xpu"),
    (OSError("dlopen: library not loaded: Too many open files"), "xpu"),
    (ImportError("dlopen: Library not loaded: @rpath/libtorch.dylib"), "cpu"),
    (OSError("libsycl.so: cannot open shared object file: No such file or directory"), "cpu"),
    (OSError("Unable to launch the test"), "xpu"),
    (TimeoutError("GPU initialization stalled"), "xpu"),
    (RuntimeError("CUDA error: unspecified launch failure"), "xpu"),
    (MemoryError(), "xpu"),
    (RuntimeError("CUDA error: system not yet initialized"), "xpu"),
    (RuntimeError("device unavailable during startup"), "xpu"),
])
def test_unvalidated_gpu_remembers_loader_failures_only(world, monkeypatch, error, next_build):
    from celeris import doctor, gpu

    world["system"] = _linux([_arc()])
    output = FakeRunner.output

    def broken_runtime():
        raise error

    def probe(self, cmd, step, **kwargs):
        if "doctor" in cmd and self.env.get("CELERIS_DEVICE") != "cpu":
            return json.dumps(doctor.check())
        return output(self, cmd, step, **kwargs)

    with monkeypatch.context() as m:
        m.setattr(gpu, "default", broken_runtime)
        m.setattr(FakeRunner, "output", probe)
        assert _main(world) == 0
    rec = installer.read_record(world["prefix"])
    assert rec["complete"] and rec["build"]["kind"] == "cpu"
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == next_build


def test_failed_cpu_check_does_not_remember_a_gpu_failure(world):
    world["system"] = _win5080()
    FakeRunner.doctor = {"ok": False, "problem": "Missing runtime"}
    assert _main(world) == 1
    rec = installer.read_record(world["prefix"])
    assert not rec["complete"] and "gpu_fallback" not in rec
    FakeRunner.doctor = {"ok": True}
    assert _main(world) == 0
    assert installer.read_record(world["prefix"])["build"]["kind"] == "cuda"


def test_interactive_install_can_decline_switching_a_supported_gpu_to_cpu(world, monkeypatch):
    world["system"] = _win5080()
    FakeRunner.doctor = {"ok": True, "kind": "cpu"}
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_git_program", lambda: None)

    def answer(self, question, default, **kwargs):
        return "n" if "CPU" in question else default

    monkeypatch.setattr(F.Console, "ask", answer)
    assert F.main(["--text", "--prefix", world["prefix"], "--source", world["source"], "--no-open"]) == 1
    rec = installer.read_record(world["prefix"])
    assert rec["build"]["kind"] == "cuda" and "gpu_fallback" not in rec and not rec["complete"]


@pytest.mark.parametrize("complete,installed", [(False, True), (True, False)])
def test_ignore_incomplete_supported_gpu_fallback(complete, installed):
    system = _win5080()
    build = F._automatic_build(system)
    key, identity = F._fallback_id(build, system)
    rec = {"complete": complete, key: dict(identity, cpu_installed=installed)}
    assert F._choose(F._parse([]), system, rec).kind == "cuda"


def _m2_max():
    return System("macos", "macOS 27.3", "arm64", False, None, "Apple M2 Max", 12, 96.0, None,
                  [GPU("apple", "Apple M2 Max", 96.0, "", "")])


@pytest.mark.parametrize("repaired", [True, False])
def test_a_missing_module_in_the_gpu_test_is_repaired_never_the_cpu_build(world, monkeypatch, capsys, repaired):
    """Issue 5: the GPU test stopped on `import matplotlib` (metadata without files from a stopped install); the
    installer answered "the GPU test gave no result" with the CPU build. Now the environment is checked, its packages
    installed again and the GPU tested again; an environment that stays incomplete stops with a plain message."""
    world["system"] = _m2_max()
    output, state = FakeRunner.output, {"doctors": 0, "reinstalled": []}
    missing = installer.EnvCheck(
        ["matplotlib", "torch"], [{"name": "matplotlib", "why": "2 of its 3 files are missing", "unreadable": False,
                                   "tops": ["matplotlib"], "modules": ["matplotlib"], "listed": 3,
                                   "dist_info": "/x"}], ["celeris", "matplotlib", "torch"],
        ["torch"], cli={"error": "ModuleNotFoundError: No module named 'matplotlib'", "missing": "matplotlib"})

    def doctor(self, cmd, step, **kwargs):
        if "doctor" in cmd:
            state["doctors"] += 1
            if not (repaired and state["reinstalled"]):
                self.calls.append(list(cmd))
                return ""                     # the traceback went to stderr: no JSON
        return output(self, cmd, step, **kwargs)

    def run(self, cmd, step, on_line=None):
        self.calls.append(list(cmd))
        state["reinstalled"] += [cmd[i + 1] for i, x in enumerate(cmd) if x == "--reinstall-package"]
        return 0

    def check(prefix, runner, imports=True):  # install_into's own checks pass; the test's import fails
        return missing if state["doctors"] and not (repaired and state["reinstalled"]) else None

    monkeypatch.setattr(FakeRunner, "output", doctor)
    monkeypatch.setattr(FakeRunner, "run", run)
    monkeypatch.setattr(installer, "check_environment", check)
    code = _main(world)
    out = capsys.readouterr().out
    cmds = [" ".join(c) for r in FakeRunner.made for c in r.calls]
    assert not any("whl/cpu" in c for c in cmds) and "CPU build" not in out
    assert state["reinstalled"] == ["matplotlib"] and state["doctors"] == 2
    assert "The Python environment is incomplete: matplotlib is missing. The GPU was not tested." in out
    rec = installer.read_record(world["prefix"])
    assert rec["build"]["kind"] == "mps"
    if repaired:
        assert code == 0 and rec["complete"] is True
    else:
        assert code == 1 and rec["complete"] is False and "gpu_fallback" not in rec
        assert f"Delete the folder {os.path.join(world['prefix'], 'env')}" in out
        assert _ends_with_log(out, world["log"])


def test_an_install_folder_on_a_fat_drive_copies_packages(world, monkeypatch):
    monkeypatch.setattr(installer, "filesystem", lambda p, mounts=None, case_insensitive=None: "exfat")
    assert _main(world, "--gpu", "cpu") == 0
    assert FakeRunner.made[0].env["UV_LINK_MODE"] == "copy"
    assert "uv copies packages (UV_LINK_MODE=copy)" in open(world["log"], encoding="utf-8").read()
    monkeypatch.setattr(installer, "filesystem", lambda p, mounts=None, case_insensitive=None: "apfs")
    assert _main(world, "--gpu", "cpu") == 0
    assert "UV_LINK_MODE" not in FakeRunner.made[-1].env
