# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Cluster mode of the installer (celeris/install_cluster.py, install_flow's cluster step): the probe job's script,
submit / wait / cancel with a fake scheduler, parsing its output, the build for the compute nodes, the lane draft, the
uninstall message (CPU, no scheduler, no network)."""
import json
import os
import shlex
import stat
import subprocess
import sys

import pytest

from celeris import install_cluster as IC
from celeris import install_flow as F
from celeris import install_survey as S
from celeris import installer
from celeris.install_survey import GPU
from test_installer_screens import FakeRunner, _linux, _main, world  # noqa: F401  (the world fixture)

D = os.path.join(os.path.dirname(__file__), "data", "install")
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
A6000 = open(os.path.join(D, "nvidia_smi_a6000x4_550.csv"), encoding="utf-8").read()


# ---- the probe script ----

def test_probe_script_slurm_lsf_pbs():
    out = "/home/u/.local/share/celeris/.celeris-probe.out"
    s = IC.probe_script("slurm", "gpu", "lab1", out)
    assert s.startswith("#!/bin/sh\n")
    for line in ("#SBATCH --gres=gpu:1", "#SBATCH --partition=gpu", "#SBATCH --account=lab1",
                 "#SBATCH --cpus-per-task=1", "#SBATCH --mem=1G", "#SBATCH --time=00:05:00"):
        assert line + "\n" in s
    assert "nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits" in s
    assert "/class/kfd/kfd/topology/nodes/" in s and "uname -m" in s
    assert IC.MARK_START in s and IC.MARK_END in s and out in s
    s = IC.probe_script("slurm", "", "", out)
    assert "--partition" not in s and "--account" not in s
    s = IC.probe_script("lsf", "gpu", "lab1", out)
    assert '#BSUB -gpu "num=1"\n' in s and "#BSUB -q gpu\n" in s and "#BSUB -P lab1\n" in s
    assert "#BSUB -n 1\n" in s and "#BSUB -W 0:05\n" in s and "#BSUB -o " in s
    s = IC.probe_script("lsf", "", "", out)
    assert "#BSUB -q" not in s and "#BSUB -P" not in s
    s = IC.probe_script("pbs", "gpuq", "lab1", out)
    assert "#PBS -l select=1:ngpus=1" in s and "#PBS -q gpuq\n" in s and "#PBS -A lab1\n" in s
    assert "#PBS -l walltime=00:05:00\n" in s
    s = IC.probe_script("pbs", "", "", out)
    assert "#PBS -q" not in s and "#PBS -A" not in s
    s = IC.probe_script("pbs", "gpuq", "", out, torque=True)               # Torque: nodes=, not select=
    assert "#PBS -l nodes=1:gpus=1" in s and "#PBS -l mem=1gb\n" in s and "select=" not in s
    with pytest.raises(ValueError):
        IC.probe_script("slurm", "gpu; rm -rf ~", "", out)
    with pytest.raises(ValueError):
        IC.probe_script("sge", "", "", out)


def test_probe_script_paths_with_spaces_are_quoted():
    out = "/home/José Müller/cel eris/.celeris-probe.out"
    s = IC.probe_script("slurm", "", "", out)
    assert '#SBATCH --output="/home/José Müller/cel eris/.celeris-probe.sched"' in s
    assert "out=" + shlex.quote(out) in s
    s = IC.probe_script("lsf", "", "", out)
    assert '#BSUB -o "/home/José Müller/cel eris/.celeris-probe.sched"' in s
    s = IC.probe_script("slurm", "", "", "/home/u/100%/.celeris-probe.out")       # % is a pattern for sbatch / qsub
    assert "#SBATCH --output=/home/u/100%%/.celeris-probe.sched\n" in s
    s = IC.probe_script("pbs", "", "", "/home/u/100%/.celeris-probe.out")
    assert "#PBS -o /home/u/100%%/.celeris-probe.sched\n" in s
    assert "out=/home/u/100%/.celeris-probe.out" in s                           # the shell's own path stays as is


def test_probe_script_doctor_command():
    s = IC.probe_script("slurm", "", "", "/p/.celeris-node-test.out", command=["/p/env/bin/python", "-m", "celeris.cli",
                                                                                "doctor", "--json"],
                        mem_gb=4, minutes=10)
    assert "/p/env/bin/python -m celeris.cli doctor --json" in s
    assert "unset PYTHONPATH PYTHONHOME CELERIS_DEVICE" in s
    assert "#SBATCH --mem=4G\n" in s and "#SBATCH --time=00:10:00\n" in s


@pytest.mark.skipif(os.name == "nt", reason="the probe is a POSIX shell script (cluster nodes are Linux)")
def test_probe_script_runs_in_sh(tmp_path):
    """The script's body on this computer: a fake nvidia-smi on the PATH, the AMD sysfs copy as /sys."""
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    smi = bin_ / "nvidia-smi"
    smi.write_text("#!/bin/sh\ncat <<'EOF'\n" + A6000 + "EOF\n", encoding="utf-8")
    smi.chmod(smi.stat().st_mode | stat.S_IEXEC)
    out = str(tmp_path / "res ult" / ".celeris-probe.out")
    os.makedirs(os.path.dirname(out))
    script = tmp_path / "probe.sh"
    script.write_text(IC.probe_script("slurm", "", "", out, sysroot=os.path.join(D, "amdgpu_sysfs_mi100")), encoding="utf-8")
    env = dict(os.environ, PATH=f"{bin_}{os.pathsep}{os.environ.get('PATH', '')}")
    subprocess.run(["sh", str(script)], env=env, check=True, timeout=60)
    text = open(out, encoding="utf-8").read()
    gpus = IC.parse_probe(text)
    assert [g.vendor for g in gpus] == ["nvidia"] * 4 + ["amd"]
    assert gpus[0].name == "NVIDIA RTX A6000" and gpus[0].driver == "550.127.05" and gpus[0].arch == "8.6"
    assert gpus[4].arch == "gfx908" and gpus[4].name == "AMD arcturus" and gpus[4].memory_gb == 32.0
    assert IC.probe_value(text, "machine") and IC.probe_value(text, "host")


# ---- parsing ----

def _probe_text(*lines, host="node7", machine="x86_64"):
    return "\n".join([IC.MARK_START, f"host {host}", f"machine {machine}", *lines, IC.MARK_END]) + "\n"


def test_parse_probe_nvidia():
    text = _probe_text(*("nvidia " + ln for ln in A6000.splitlines()))
    gpus = IC.parse_probe(text)
    assert len(gpus) == 4 and all(g == GPU("nvidia", "NVIDIA RTX A6000", 48.0, "550.127.05", "8.6") for g in gpus)
    assert IC.probe_value(text, "host") == "node7" and IC.probe_value(text, "machine") == "x86_64"
    assert IC.parse_probe("junk\nnvidia NVIDIA X, 1, 2, 3\n") == []          # nothing outside the markers


def test_parse_probe_amd():
    gpus = IC.parse_probe(_probe_text("amd 90008 34342961152 arcturus", "amd 90010 68702699520 aldebaran"))
    assert [(g.vendor, g.arch, g.name, g.memory_gb) for g in gpus] == [
        ("amd", "gfx908", "AMD arcturus", 32.0), ("amd", "gfx90a", "AMD aldebaran", 64.0)]
    assert IC.parse_probe(_probe_text()) == []                              # a node without GPUs


# ---- submit / wait / cancel with a fake scheduler ----

class FakeScheduler:
    """run(cmd, timeout) -> (code, stdout, stderr) of Slurm / LSF / PBS commands. A submitted script's output file is
    written when its job runs (the second status query); states go pending -> running -> gone."""

    def __init__(self, kind="slurm", gpus=A6000, doctor=None, submit_error="", write=True, states=None,
                 end="COMPLETED", partial=None):
        self.kind, self.gpus, self.doctor, self.submit_error, self.write = kind, gpus, doctor, submit_error, write
        self.end, self.partial = end, partial      # sacct's state of a job gone; a doctor job's output cut short
        self.calls, self.scripts, self.cancelled = [], [], []
        self.states = list(states or ["pending", "running", "gone"])
        self.polls = 0

    def _out(self, script):
        for ln in script.splitlines():
            if ln.startswith("out="):
                return shlex.split(ln[4:])[0]
        raise AssertionError("no out= line")

    def _finish(self):
        script = self.scripts[-1]
        if not self.write:
            return
        lines = ["nvidia " + ln for ln in (self.gpus or "").splitlines()]
        if "celeris.cli doctor" in script and self.partial is not None:
            with open(self._out(script), "w", encoding="utf-8") as f:
                f.write("\n".join([IC.MARK_START, "host node7", IC.MARK_DOCTOR, *self.partial]) + "\n")
            return
        if "celeris.cli doctor" in script:
            lines += [IC.MARK_DOCTOR, "some import warning", json.dumps(self.doctor)]
        with open(self._out(script), "w", encoding="utf-8") as f:
            f.write(_probe_text(*lines))

    def __call__(self, cmd, timeout=60):
        self.calls.append(list(cmd))
        prog = cmd[0] if cmd[0] != "sh" else cmd[2].split()[1]
        if prog in ("sbatch", "bsub", "qsub"):
            if self.submit_error:
                return 1, "", self.submit_error
            with open(cmd[-1], encoding="utf-8") as f:
                self.scripts.append(f.read())
            self.polls = 0
            return 0, {"sbatch": "Submitted batch job 4711\n", "bsub": "Job <4711> is submitted to queue <gpu>.\n",
                       "qsub": "4711.pbs01\n"}[prog], ""
        if prog in ("scancel", "bkill", "qdel"):
            self.cancelled.append(cmd[-1])
            return 0, "", ""
        if prog == "sacct":
            return 0, f"{self.end}\n", ""
        if prog == "qstat" and "-x" in cmd:
            return 0, "Job Id: 4711.pbs01\n    job_state = F\n    Exit_status = 0\n", ""
        if prog == "qstat" and "--version" in cmd:
            return 0, "pbs_version = 2022.1.1\n", ""
        state = self.states[min(self.polls, len(self.states) - 1)]
        self.polls += 1
        if state == "running" and self.polls == self.states.index("running") + 1:
            self._finish()
        if state == "interrupt":
            raise KeyboardInterrupt
        if prog == "squeue":
            return {"pending": (0, "PENDING|\n", ""), "running": (0, "RUNNING|node7\n", ""),
                    "gone": (1, "", "slurm_load_jobs error: Invalid job id specified\n")}[state]
        if prog == "bjobs":
            return {"pending": (0, "PEND|-\n", ""), "running": (0, "RUN|8*node7\n", ""),
                    "gone": (0, "DONE|8*node7\n", "")}[state]
        if prog == "qstat":
            return {"pending": (0, "Job Id: 4711.pbs01\n    job_state = Q\n", ""),
                    "running": (0, "Job Id: 4711.pbs01\n    job_state = R\n    exec_host = node7/0*1\n", ""),
                    "gone": (153, "", "qstat: 4711.pbs01 Job has finished, use -x or -H\n")}[state]
        raise AssertionError(cmd)


@pytest.mark.parametrize("kind", ["slurm", "lsf", "pbs"])
def test_submit_and_wait_pending_running_done(tmp_path, kind):
    out = str(tmp_path / ".celeris-probe.out")
    script = str(tmp_path / ".celeris-probe.sh")
    with open(script, "w", encoding="utf-8") as f:
        f.write(IC.probe_script(kind, "", "", out))
    sched, seen = FakeScheduler(kind), []
    text = IC.submit_and_wait(kind, script, sched, poll_s=0, on_status=seen.append)
    assert seen[:2] == ["pending", "running on node7"]
    assert len(IC.parse_probe(text)) == 4 and IC.probe_value(text, "host") == "node7"
    assert sched.cancelled == []
    if kind == "lsf":
        assert sched.calls[0] == ["sh", "-c", 'exec bsub < "$1"', "sh", script]
    else:
        assert sched.calls[0] == [{"slurm": "sbatch", "pbs": "qsub"}[kind], script]


def test_ctrl_c_during_wait_cancels_the_job(tmp_path):
    script = str(tmp_path / ".celeris-probe.sh")
    with open(script, "w", encoding="utf-8") as f:
        f.write(IC.probe_script("slurm", "", "", str(tmp_path / ".celeris-probe.out")))
    sched = FakeScheduler(states=["pending", "interrupt"])
    with pytest.raises(KeyboardInterrupt):
        IC.submit_and_wait("slurm", script, sched, poll_s=0)
    assert sched.cancelled == ["4711"]


def test_wait_timeout_cancels(tmp_path):
    script = str(tmp_path / ".celeris-probe.sh")
    with open(script, "w", encoding="utf-8") as f:
        f.write(IC.probe_script("slurm", "", "", str(tmp_path / ".celeris-probe.out")))
    sched = FakeScheduler(states=["pending"])
    with pytest.raises(IC.ClusterError) as e:
        IC.submit_and_wait("slurm", script, sched, timeout_s=0.05, poll_s=0.01)
    assert "cancelled" in e.value.message and sched.cancelled == ["4711"]


def test_submit_error_and_missing_result(tmp_path):
    script = str(tmp_path / ".celeris-probe.sh")
    with open(script, "w", encoding="utf-8") as f:
        f.write(IC.probe_script("slurm", "", "", str(tmp_path / ".celeris-probe.out")))
    with pytest.raises(IC.ClusterError) as e:
        IC.submit_and_wait("slurm", script, FakeScheduler(submit_error="sbatch: error: invalid partition specified: gx"),
                           poll_s=0)
    assert "sbatch: error: invalid partition specified: gx" in e.value.message
    with pytest.raises(IC.ClusterError) as e:                    # the job ended well, the file never appeared
        IC.submit_and_wait("slurm", script, FakeScheduler(write=False), poll_s=0)
    assert "may not see this folder" in e.value.message and str(tmp_path) in e.value.message
    assert ".celeris-probe.out" not in e.value.message           # the file is gone by then: install.log has it
    with pytest.raises(IC.ClusterError) as e:                    # ... but not for the GPU test after the probe
        IC.submit_and_wait("slurm", script, FakeScheduler(write=False), poll_s=0, folder_hint=False)
    assert "may not see" not in e.value.message and "ended without a result" in e.value.message
    with pytest.raises(IC.ClusterError) as e:                    # sacct: how it ended
        IC.submit_and_wait("slurm", script, FakeScheduler(write=False, end="OUT_OF_MEMORY"), poll_s=0)
    assert "ended: OUT_OF_MEMORY" in e.value.message and "may not see" not in e.value.message


def test_job_state_keeps_how_it_ended():
    def run(out, err="", code=0):
        return lambda cmd, timeout: (code, out, err)
    assert IC.job_state("slurm", "1", run("TIMEOUT|node7\n")) == ("gone", "node7", "TIMEOUT")
    assert IC.job_state("slurm", "1", run("RUNNING|node7\n")) == ("running", "node7", "")
    assert IC.job_state("lsf", "1", run("EXIT|4*node7|137\n")) == ("gone", "node7", "EXIT (exit code 137)")
    assert IC.job_state("lsf", "1", run("DONE|4*node7|-\n")) == ("gone", "node7", "DONE")
    assert IC.job_state("pbs", "1", run("Job Id: 1\n job_state = C\n exec_host = n7/0\n exit_status = 271\n")) == (
        "gone", "n7", "exit status 271")
    assert IC.job_state("pbs", "1", run("", "qstat: 1.s Job has finished, use -x", 35)) == ("gone", "", "")


def test_pbs_flavour():
    def run(qstat="", pbsnodes=""):
        return lambda cmd, timeout: (0, {"qstat": qstat, "pbsnodes": pbsnodes}[cmd[0]], "")
    assert IC.pbs_is_torque(run("pbs_version = 2022.1.1\n")) is False
    assert IC.pbs_is_torque(run("Version: 6.1.3\nCommit: abc\n")) is True
    assert IC.pbs_is_torque(run("", "torque 4.2.10\n")) is True
    assert IC.pbs_is_torque(run("", "")) is False


def test_probe_files_do_not_make_the_folder_other(tmp_path):
    for n in ("install.log", ".celeris-probe.out", ".celeris-probe.sched"):
        (tmp_path / n).write_text("x", encoding="utf-8")
    assert installer.target_state(str(tmp_path)) == "empty"
    (tmp_path / "notes.txt").write_text("x", encoding="utf-8")
    assert installer.target_state(str(tmp_path)) == "other"


# ---- lane ----

def test_lane_values():
    v = IC.lane_values("/home/u/.local/share/celeris", "slurm")
    assert v == {"kind": "slurm", "setup": "unset PYTHONPATH PYTHONHOME",
                 "python": "/home/u/.local/share/celeris/env/bin/python", "scratch": "$TMPDIR"}
    assert IC.lane_values("/home/u/my apps/celeris", "lsf")["python"] == "'/home/u/my apps/celeris/env/bin/python'"


def _fake_env_python(tmp_path):
    """An "environment Python" that runs this Python with this checkout importable (-I ignores PYTHONPATH)."""
    p = tmp_path / "python"
    p.write_text(f"#!/bin/sh\n# called as: python -I -c CODE\nexec {shlex.quote(sys.executable)} -I -c "
                 f"\"import sys; sys.path.insert(0, {REPO!r}); exec(sys.argv[1])\" \"$3\"\n", encoding="utf-8")
    p.chmod(p.stat().st_mode | stat.S_IEXEC)
    return str(p)


@pytest.mark.skipif(os.name == "nt", reason="the fake environment Python is a shell script")
def test_write_lane_never_overwrites(tmp_path, monkeypatch):
    from celeris import lanes
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_LANES", raising=False)
    lanes.save(None, {"name": "cluster", "kind": "lsf", "queue": "old"}, scope="user")
    values = dict(IC.lane_values("/p/celeris", "slurm"), queue="gpu")
    py = _fake_env_python(tmp_path)
    assert IC.write_lane("/p/celeris", values, py) == "cluster-2"
    assert IC.write_lane("/p/celeris", values, py) == "cluster-2"             # a repair: this install's lane is kept
    assert IC.write_lane("/q/celeris", IC.lane_values("/q/celeris", "slurm"), py) == "cluster-3"
    got = lanes.load()
    assert got["cluster"]["kind"] == "lsf" and got["cluster"]["queue"] == "old"        # untouched
    new = got["cluster-2"]
    assert (new["kind"], new["queue"], new["python"], new["setup"], new["scratch"]) == (
        "slurm", "gpu", "/p/celeris/env/bin/python", "unset PYTHONPATH PYTHONHOME", "$TMPDIR")


def test_write_lane_code_in_process(tmp_path, monkeypatch):
    """LANE_CODE itself (every OS): the first lane is named "cluster"."""
    import io
    from celeris import lanes
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_LANES", raising=False)
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(IC.lane_values("/p/celeris", "pbs"))))
    printed = []
    exec(compile(IC.LANE_CODE, "<lane>", "exec"), {"__name__": "__main__", "print": printed.append})
    assert printed == ["cluster"] and lanes.load()["cluster"]["kind"] == "pbs"


def test_write_lane_failure_is_a_cluster_error(tmp_path):
    with pytest.raises(IC.ClusterError):
        IC.write_lane("/p", IC.lane_values("/p", "slurm"), str(tmp_path / "no-python"))


def test_remote_paste_text_has_ssh():
    values = dict(IC.lane_values("/home/u/.local/share/celeris", "lsf"), queue="gpu", account="lab1")
    text = IC.paste_text(values, "login1")
    assert "ssh login1" in text and "ssh -T login1 bash --norc --noprofile -s" in text
    for kind, cmd in (("slurm", "sbatch"), ("lsf", "bsub <"), ("pbs", "qsub")):
        assert f'ssh login1 "{cmd} {{script_node}}"' in IC.paste_text(IC.lane_values("/p", kind), "login1")
    assert "/home/u/.local/share/celeris/env/bin/python" in text and "unset PYTHONPATH PYTHONHOME" in text
    assert "$TMPDIR" in text and "LSF" in text and "gpu" in text and "lab1" in text
    assert "Compute & storage" in text


# ---- scheduler detection ----

def test_survey_tells_sge_from_pbs():
    def run(have):
        return lambda cmd, timeout: (0, "") if cmd[0] in have else (127, "")
    assert S._cluster(run({"qsub", "qconf"})) == "sge"
    assert S._cluster(run({"qsub"})) == "pbs"
    assert S._cluster(run({"sbatch", "qsub"})) == "slurm"


# ---- the flow ----

@pytest.fixture
def cluster(world, monkeypatch, tmp_path):
    """world on a Slurm login node without GPU; scheduler commands answered by a FakeScheduler, the lane written by a
    recorder."""
    world["system"] = _linux(cluster="slurm")
    world["sched"] = FakeScheduler()
    world["lanes"] = []
    monkeypatch.setattr(IC, "run_command", lambda cmd, timeout=60: world["sched"](cmd, timeout))
    monkeypatch.setattr(F, "PROBE_POLL_S", 0)

    def write_lane(prefix, values, env_python):
        world["lanes"].append((prefix, values, env_python))
        return "cluster" if len(world["lanes"]) == 1 else f"cluster-{len(world['lanes'])}"
    monkeypatch.setattr(IC, "write_lane", write_lane)
    return world


def test_no_probe_no_flag_stops(cluster, monkeypatch, capsys):
    answers = iter(["n"])                                 # the test job question comes first
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(answers))
    assert F.main(["--cluster", "--prefix", cluster["prefix"], "--source", cluster["source"]]) == 1
    out = capsys.readouterr().out
    assert "Send it? [Y/n]" in out and "--gpu nvidia" in out and "--gpu cpu" in out
    assert out.rstrip().endswith("If you need help, send this file: " + cluster["log"])
    assert cluster["sched"].calls == [] and FakeRunner.made == []


def test_cluster_with_gpu_flag_sends_no_job(cluster, capsys):
    cluster["system"] = _linux(cluster="slurm", memory=8.0)
    assert _main(cluster, "--cluster", "--gpu", "nvidia") == 0
    out = capsys.readouterr().out
    assert "   Memory      8 GB\n" in out and "Continue anyway" not in out     # the login node's memory is not judged
    assert "   Cluster     Slurm (login node: no GPU here" in out
    assert cluster["sched"].calls == []                  # no probe, no node test
    rec = installer.read_record(cluster["prefix"])
    assert rec["complete"] is True and rec["build"]["index"] == "cu128" and "node_doctor" not in rec
    r = FakeRunner.made[0]
    assert r.env["CELERIS_DEVICE"] == "cpu"              # the test on the login node runs on its processor
    assert {"type": "lane", "where": "cluster"} in rec["made"]
    prefix, values, py = cluster["lanes"][0]
    assert values == dict(IC.lane_values(cluster["prefix"], "slurm")) and py == installer.env_python(prefix)
    assert "Compute & storage" in out and "Test" in out
    assert "The dashboard is opening" not in out


def test_cluster_probe_path(cluster, capsys):
    cluster["sched"].doctor = {"ok": True, "kind": "cuda", "name": "NVIDIA RTX A6000"}
    assert _main(cluster, "--cluster", "--queue", "gpu", "--account", "lab1", "--lane", "here") == 0
    out = capsys.readouterr().out
    assert "Send it? [Y/n] y" in out and "Partition or queue with GPUs [gpu]: gpu" in out
    assert "Account to charge" not in out                # --account given
    assert "(pending)" in out and "(running on node7)" in out
    assert "   Compute nodes  4x NVIDIA RTX A6000 48 GB, driver 550.127.05  ✓ CUDA 12.6 build" in out
    assert "GPU test on a compute node: passed" in out
    sched = cluster["sched"]
    assert len(sched.scripts) == 2                       # the probe and the GPU test on a node
    assert "#SBATCH --partition=gpu" in sched.scripts[0] and "#SBATCH --account=lab1" in sched.scripts[0]
    assert shlex.quote(installer.env_python(cluster["prefix"])) + " -I -m celeris.cli doctor --json" in sched.scripts[1]
    assert "#SBATCH --mem=4G" in sched.scripts[1]
    rec = installer.read_record(cluster["prefix"])
    assert rec["complete"] is True and rec["build"]["index"] == "cu126"
    assert rec["node_doctor"]["ok"] is True
    assert cluster["lanes"][0][1]["queue"] == "gpu" and cluster["lanes"][0][1]["account"] == "lab1"
    left = [n for n in os.listdir(cluster["prefix"]) if n.startswith(".celeris-")]
    assert left == []                                    # the probe's files went into install.log
    log = open(cluster["log"], encoding="utf-8").read()
    assert IC.MARK_START in log and "sbatch" in log


def test_cluster_node_test_failure_does_not_undo(cluster, capsys):
    cluster["sched"].doctor = {"ok": False, "problem": "The GPU driver and the installed PyTorch build do not work "
                                                      "together.", "fix": "Run install again."}
    assert _main(cluster, "--cluster", "--lane", "remote") == 0
    out = capsys.readouterr().out
    assert "GPU test on a compute node: failed: The GPU driver and the installed PyTorch build" in out
    rec = installer.read_record(cluster["prefix"])
    assert rec["complete"] is True and rec["node_doctor"]["ok"] is False
    assert cluster["lanes"] == [] and "ssh " in out       # remote: the values to paste, nothing written
    assert not any(m["type"] == "lane" for m in rec["made"])


def test_node_test_on_the_cpu_is_a_failure(cluster, capsys):
    """The GPU test on a compute node passed on the node's CPU (PyTorch could not reach its GPU): a failure."""
    cluster["sched"].doctor = {"ok": True, "kind": "cpu", "name": "CPU"}
    assert _main(cluster, "--cluster", "--lane", "remote") == 0
    out = capsys.readouterr().out
    assert ("GPU test on a compute node: failed: PyTorch cannot use the GPU (it fell back to the CPU). Update or "
            "reinstall the NVIDIA driver, then run install again. Celeris is installed") in out
    rec = installer.read_record(cluster["prefix"])
    assert rec["complete"] is True and rec["node_doctor"]["ok"] is False and rec["node_doctor"]["kind"] == "cpu"
    r = FakeRunner.made[0]
    assert r.env["CELERIS_DEVICE"] == "cpu"              # the login node's own test stays on its processor


def test_cluster_probe_failure_names_gpu_flag(cluster, capsys):
    cluster["sched"].submit_error = "sbatch: error: invalid partition specified: gx"
    assert _main(cluster, "--cluster", "--queue", "gx") == 1
    out = capsys.readouterr().out
    assert "invalid partition specified: gx" in out and "--gpu nvidia" in out
    assert out.rstrip().endswith("If you need help, send this file: " + cluster["log"])
    assert FakeRunner.made == []


def test_cluster_ctrl_c_cancels_probe(cluster, capsys):
    cluster["sched"].states = ["pending", "interrupt"]
    assert _main(cluster, "--cluster") == 1
    out = capsys.readouterr().out
    assert "The test job was cancelled." in out
    assert cluster["sched"].cancelled == ["4711"] and FakeRunner.made == []


def test_cluster_without_scheduler_stops(world, capsys):
    assert _main(world, "--cluster", "--gpu", "nvidia") == 1
    assert "sbatch" in capsys.readouterr().out and FakeRunner.made == []


def test_sge_probe_not_supported(cluster, capsys):
    cluster["system"] = _linux(cluster="sge")
    assert _main(cluster, "--cluster") == 1
    out = capsys.readouterr().out
    assert "--gpu nvidia" in out and cluster["sched"].calls == []


def test_cluster_no_internet_hint(cluster, capsys):
    cluster["net"] = {"https://pypi.org/simple/": "offline"}
    assert _main(cluster, "--cluster", "--gpu", "nvidia") == 1
    out = capsys.readouterr().out
    assert F.MESSAGES["no_internet"].split("{")[0] in out
    assert "On many clusters only some nodes reach the internet: run install on a node that does" in out


def test_uninstall_names_the_lane(cluster, capsys):
    assert _main(cluster, "--cluster", "--gpu", "nvidia") == 0
    capsys.readouterr()
    assert F.main(["--uninstall", "--yes", "--prefix", cluster["prefix"]]) == 0
    out = capsys.readouterr().out
    assert ("The cluster setting 'cluster' (Compute & storage) still points to this install: remove it there."
            in out)
    assert not os.path.exists(cluster["prefix"])


def test_live_line_on_a_terminal_and_in_a_log():
    import io

    class Tty(io.StringIO):
        def isatty(self):
            return True
    t = Tty()
    c = F.Console(interactive=False, yes=True, out=t)
    c.live(" Waiting for the test job ... (pending)")
    c.live(" Waiting for the test job ... (running on n1)")
    c.end_live()
    c.say(" next")
    assert t.getvalue() == ("\r Waiting for the test job ... (pending)"
                            "\r Waiting for the test job ... (running on n1)\n next\n")
    f = io.StringIO()
    c = F.Console(interactive=False, yes=True, out=f)
    for s in ("(pending)", "(pending)", "(running on n1)"):
        c.live(" Waiting ... " + s)
    c.end_live()
    c.say(" next")
    assert f.getvalue() == " Waiting ... (pending)\n Waiting ... (running on n1)\n next\n"


def test_node_test_partial_output(cluster, capsys):
    """The doctor job died (sacct FAILED) after printing an error: that line is shown, no folder hint."""
    cluster["sched"].partial = ["Traceback (most recent call last):", "ModuleNotFoundError: No module named 'torch'"]
    cluster["sched"].end = "FAILED"
    assert _main(cluster, "--cluster", "--lane", "remote") == 0
    out = capsys.readouterr().out
    assert "GPU test on a compute node: failed: The test job (job 4711) ended: FAILED, without a result." in out
    assert "The test's last line: ModuleNotFoundError: No module named 'torch'" in out
    assert "may not see" not in out and "Traceback" not in out
    rec = installer.read_record(cluster["prefix"])
    assert rec["complete"] is True and rec["node_doctor"]["ok"] is False


def _answers(monkeypatch, first):
    it = iter(first)
    monkeypatch.setattr(F, "_terminal_ok", lambda: True)
    monkeypatch.setattr(F, "_terminal_line", lambda: next(it, ""))


def test_scheduler_and_no_gpu_asks_no_is_the_normal_path(cluster, monkeypatch, capsys):
    _answers(monkeypatch, ["n"])
    assert F.main(["--prefix", cluster["prefix"], "--source", cluster["source"], "--no-open"]) == 0
    out = capsys.readouterr().out
    assert ("A Slurm scheduler was found and this computer has no GPU: install for the cluster's compute nodes? "
            "[Y/n]") in out
    assert "Continue with the CPU? [Y/n]" in out and "Send it?" not in out
    assert cluster["sched"].calls == [] and cluster["lanes"] == []
    assert installer.read_record(cluster["prefix"])["build"]["kind"] == "cpu"


def test_scheduler_and_no_gpu_asks_yes_is_cluster_mode(cluster, monkeypatch, capsys):
    cluster["sched"].doctor = {"ok": True, "kind": "cuda"}
    _answers(monkeypatch, ["y"])                          # then Enter: the defaults (test job, lane here)
    assert F.main(["--prefix", cluster["prefix"], "--source", cluster["source"], "--no-open"]) == 0
    out = capsys.readouterr().out
    assert "Send it? [Y/n]" in out and "Compute nodes" in out
    assert len(cluster["sched"].scripts) == 2 and len(cluster["lanes"]) == 1
    assert installer.read_record(cluster["prefix"])["build"]["index"] == "cu126"


def test_scheduler_and_gpu_is_not_cluster_mode(cluster, capsys):
    cluster["system"] = _linux([GPU("nvidia", "NVIDIA RTX A6000", 48.0, "550.127.05", "8.6")], cluster="slurm")
    assert _main(cluster) == 0
    out = capsys.readouterr().out
    assert "scheduler was found" not in out and "   Scheduler   Slurm\n" in out
    assert cluster["sched"].calls == [] and cluster["lanes"] == []


def test_yes_without_cluster_flag_is_not_cluster_mode(cluster, capsys):
    assert _main(cluster) == 0
    out = capsys.readouterr().out
    assert "scheduler was found" not in out and "add --cluster to install for the compute nodes" in out
    assert cluster["sched"].calls == [] and cluster["lanes"] == []
    rec = installer.read_record(cluster["prefix"])
    assert rec["build"]["kind"] == "cpu" and not any(m["type"] == "lane" for m in rec["made"])


def test_gpu_cpu_without_cluster_flag_never_asks(cluster, monkeypatch, capsys):
    _answers(monkeypatch, [])
    assert F.main(["--prefix", cluster["prefix"], "--source", cluster["source"], "--no-open", "--gpu", "cpu"]) == 0
    assert "scheduler was found" not in capsys.readouterr().out and cluster["lanes"] == []
