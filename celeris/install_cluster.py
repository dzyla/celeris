# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Cluster mode of the installer (`install --cluster` on a login node): a small test job (the probe) that reports the
compute nodes' GPUs, submitted / watched / cancelled through the scheduler's commands; the same job running
`celeris doctor` on a node after the install; the lane (Compute & storage) values for this install.

Runs before any environment exists: standard library only. Scheduler commands go through an injected
`run(cmd, timeout) -> (exit code, stdout, stderr)` (run_command; a missing program is (127, "", why)), so tests need
no scheduler. SGE has no probe (the installer asks for --gpu)."""
from __future__ import annotations

import os
import posixpath
import re
import shlex
import subprocess
import time
from collections.abc import Callable

from .install_survey import GPU, _gfx, parse_nvidia_smi

MARK_START = "=== celeris probe start ==="
MARK_END = "=== celeris probe end ==="
MARK_DOCTOR = "=== celeris doctor ==="
PROBE_KINDS = ("slurm", "lsf", "pbs")
NAME_RE = re.compile(r"[A-Za-z0-9_.:@,-]*")          # a partition / queue / account (as lanes.NAME_RE)
SETUP = "unset PYTHONPATH PYTHONHOME"
TITLE = {"slurm": "Slurm", "lsf": "LSF", "pbs": "PBS Pro / Torque", "sge": "SGE / Grid Engine"}
_JOB_ID = {"slurm": r"Submitted batch job (\d+)", "lsf": r"Job <(\d+)>", "pbs": r"^\s*(\S+)"}
_CANCEL = {"slurm": "scancel", "lsf": "bkill", "pbs": "qdel"}
_SUBMIT_EXAMPLE = {"slurm": '"sbatch {script_node}"', "lsf": '"bsub < {script_node}"', "pbs": '"qsub {script_node}"',
                   "sge": '"qsub {script_node}"'}     # {script_node}: the script's path as the login node sees it
_GONE_POLLS = 3          # polls after the job left the queue in which its result file may still appear (NFS caches)


class ClusterError(Exception):
    """A plain message for the user (`message`); `detail` (scheduler output) goes to install.log."""

    def __init__(self, message: str, detail: str = "", partial: str = ""):
        super().__init__(message)
        self.message, self.detail, self.partial = message, detail, partial   # partial: the job's output file so far


def run_command(cmd: list[str], timeout: float = 60.0) -> tuple[int, str, str]:
    """(exit code, stdout, stderr); a program that cannot start is (127, "", why), one that hangs (124, out, err)."""
    try:
        p = subprocess.run(cmd, stdin=subprocess.DEVNULL, capture_output=True, text=True, errors="replace",
                           timeout=timeout)
        return p.returncode, p.stdout or "", p.stderr or ""
    except subprocess.TimeoutExpired as e:
        def text(b):
            return b.decode("utf-8", "replace") if isinstance(b, bytes) else (b or "")
        return 124, text(e.stdout), text(e.stderr) + f"\n(stopped after {timeout} s)"
    except OSError as e:
        return 127, "", str(e)


# ---- the probe script ----

def _directive_path(kind: str, path: str) -> str:
    """A path in a scheduler directive: as is when plain, else in double quotes (sbatch takes \\ escapes there; the
    others none: a path with a double quote gets /dev/null)."""
    if re.fullmatch(r"[\w@%+=:,./-]+", path):
        return path
    if kind == "slurm":
        return '"' + re.sub(r'(["\\#])', r"\\\1", path) + '"'
    return '"' + path + '"' if '"' not in path else "/dev/null"


def _header(kind: str, queue: str, account: str, sched: str, mem_gb: int, minutes: int, torque: bool) -> list[str]:
    # Slurm (%j ...) and PBS read % in an output path as a pattern: %% is a plain %
    log = _directive_path(kind, sched if kind == "lsf" else sched.replace("%", "%%"))
    if kind == "slurm":
        return (["#SBATCH --job-name=celeris-test"] + ([f"#SBATCH --partition={queue}"] if queue else [])
                + ([f"#SBATCH --account={account}"] if account else [])
                + ["#SBATCH --gres=gpu:1", "#SBATCH --nodes=1", "#SBATCH --ntasks=1", "#SBATCH --cpus-per-task=1",
                   f"#SBATCH --mem={mem_gb}G", f"#SBATCH --time={minutes // 60:02d}:{minutes % 60:02d}:00",
                   f"#SBATCH --output={log}"])
    if kind == "lsf":
        return (["#BSUB -J celeris-test"] + ([f"#BSUB -q {queue}"] if queue else [])
                + ([f"#BSUB -P {account}"] if account else [])
                + ['#BSUB -gpu "num=1"', "#BSUB -n 1", '#BSUB -R "span[hosts=1]"', f"#BSUB -M {mem_gb}G",
                   f'#BSUB -R "rusage[mem={mem_gb}G]"', f"#BSUB -W {minutes // 60}:{minutes % 60:02d}",
                   f"#BSUB -o {log}", f"#BSUB -e {log}"])
    size = (["#PBS -l nodes=1:gpus=1:ppn=1", f"#PBS -l mem={mem_gb}gb"] if torque          # Torque
            else [f"#PBS -l select=1:ngpus=1:ncpus=1:mem={mem_gb}gb"])                     # PBS Pro
    return (["#PBS -N celeris-test"] + ([f"#PBS -q {queue}"] if queue else [])
            + ([f"#PBS -A {account}"] if account else []) + size
            + [f"#PBS -l walltime={minutes // 60:02d}:{minutes % 60:02d}:00", "#PBS -j oe", f"#PBS -o {log}"])


def pbs_is_torque(run) -> bool:
    """qsub is Torque's, not PBS Pro's: `qstat --version` (Torque: "Version: 6.1.2", PBS Pro: "pbs_version = ...")
    or `pbsnodes --version` names Torque."""
    code, out, err = run(["qstat", "--version"], 30)
    text = out + "\n" + err
    if "torque" in text.lower():
        return True
    if "pbs_version" in text.lower():
        return False
    if re.search(r"^\s*Version:\s*\d", text, re.M):
        return True
    code, out, err = run(["pbsnodes", "--version"], 30)
    return "torque" in (out + err).lower()


_BODY = r"""exec >"$out" 2>&1
echo "{start}"
echo "host $(hostname)"
echo "machine $(uname -m)"
if command -v nvidia-smi >/dev/null 2>&1; then
  q=$(nvidia-smi --query-gpu=name,memory.total,driver_version,compute_cap --format=csv,noheader,nounits 2>/dev/null) ||
    q=$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits 2>/dev/null)
  printf '%s\n' "$q" | sed -e '/^[[:space:]]*$/d' -e 's/^/nvidia /'
fi
for d in "$sys"/class/kfd/kfd/topology/nodes/*; do
  p="$d/properties"
  [ -r "$p" ] || continue
  simd=$(sed -n 's/^simd_count //p' "$p")
  [ "${{simd:-0}}" -gt 0 ] 2>/dev/null || continue
  gfx=$(sed -n 's/^gfx_target_version //p' "$p")
  minor=$(sed -n 's/^drm_render_minor //p' "$p")
  vram=$(cat "$sys/class/drm/renderD$minor/device/mem_info_vram_total" 2>/dev/null) || vram=0
  echo "amd ${{gfx:-0}} ${{vram:-0}} $(cat "$d/name" 2>/dev/null)"
done
"""


def probe_script(kind: str, queue: str, account: str, out: str, command: list[str] | None = None,
                 mem_gb: int = 1, minutes: int = 5, sysroot: str = "/sys", torque: bool = False) -> str:
    """The test job (POSIX sh) for Slurm / LSF / PBS: 1 GPU, 1 CPU, mem_gb, minutes. It writes, between MARK_START
    and MARK_END, the node's name, `uname -m`, nvidia-smi's GPU lines and the AMD GPUs of the KFD topology to `out`
    (the scheduler's own output goes next to it, .sched). command: run after MARK_DOCTOR (the GPU test on a node).
    queue / account: only when given. torque: PBS's Torque resource lines (else PBS Pro's select). sysroot: /sys
    (tests point it at a copy)."""
    if kind not in PROBE_KINDS:
        raise ValueError(f"no test job for {kind}")
    for v in (queue, account):
        if not NAME_RE.fullmatch(v or ""):
            raise ValueError(f"{v!r}: letters, digits and - _ . : @ only")
    sched = os.path.splitext(out)[0] + ".sched"
    lines = ["#!/bin/sh", *_header(kind, queue, account, sched, mem_gb, minutes, torque),
             f"out={shlex.quote(out)}", f"sys={shlex.quote(sysroot)}", _BODY.format(start=MARK_START).rstrip("\n")]
    if command:
        lines += [f'echo "{MARK_DOCTOR}"', "unset PYTHONPATH PYTHONHOME CELERIS_DEVICE", "export PYTHONSAFEPATH=1",
                  shlex.join(command)]
    lines.append(f'echo "{MARK_END}"')
    return "\n".join(lines) + "\n"


# ---- submit, wait, cancel ----

def _submit(kind: str, script_path: str, run) -> str:
    cmd = (["sh", "-c", 'exec bsub < "$1"', "sh", script_path] if kind == "lsf"
           else [{"slurm": "sbatch", "pbs": "qsub"}[kind], script_path])
    code, out, err = run(cmd, 60)
    if code != 0:
        why = next((ln.strip() for ln in (err + "\n" + out).splitlines() if ln.strip()), f"exit {code}")
        raise ClusterError(f"The test job could not be submitted ({why}).", f"$ {shlex.join(cmd)}\n{out}{err}")
    m = re.search(_JOB_ID[kind], out, re.M)
    if not m:
        raise ClusterError("The test job could not be submitted: the scheduler gave no job number.",
                           f"$ {shlex.join(cmd)}\n{out}{err}")
    return m.group(1)


def _status_cmd(kind: str, job: str) -> list[str]:
    return {"slurm": ["squeue", "-h", "-j", job, "-o", "%T|%N"],
            "lsf": ["bjobs", "-noheader", "-o", "stat exec_host exit_code delimiter='|'", job],
            "pbs": ["qstat", "-f", job]}[kind]


def _pbs_end(out: str) -> str:
    m = re.search(r"exit_status\s*=\s*(-?\d+)", out, re.I)
    return f"exit status {m.group(1)}" if m else "finished"


def job_state(kind: str, job: str, run) -> tuple[str, str, str]:
    """("pending" | "running" | "gone" | "unknown", node, end) of one job. end: for a job that ended, how, as the
    scheduler says it when it still does (COMPLETED, FAILED, TIMEOUT, OUT_OF_MEMORY, DONE, EXIT (exit code 1), exit
    status 0, ...; "" when it no longer knows). "unknown": the scheduler did not answer."""
    code, out, err = run(_status_cmd(kind, job), 60)
    text = (out + "\n" + err).lower()
    if kind == "slurm":
        if "invalid job id" in text:
            return "gone", "", ""
        if code != 0:
            return "unknown", "", ""
        row = next((ln for ln in out.splitlines() if ln.strip()), "")
        if not row:
            return "gone", "", ""
        state, _, node = row.strip().partition("|")
        if state in ("PENDING", "CONFIGURING", "REQUEUED", "SUSPENDED"):
            return "pending", "", ""
        if state in ("RUNNING", "COMPLETING"):
            return "running", node.strip(), ""
        return "gone", node.strip(), state
    if kind == "lsf":
        if "not found" in text:
            return "gone", "", ""
        row = next((ln for ln in out.splitlines() if "|" in ln), "")
        if not row:
            return "unknown", "", ""
        state, where, exit_code = (row.strip().split("|") + ["", ""])[:3]
        node = where.split(":")[0].split("*")[-1].strip() if where.strip() not in ("", "-") else ""
        if state in ("PEND", "PSUSP", "WAIT"):
            return "pending", "", ""
        if state in ("RUN", "USUSP", "SSUSP", "PROV"):
            return "running", node, ""
        code_ = exit_code.strip()
        return "gone", node, state + (f" (exit code {code_})" if state == "EXIT" and code_ not in ("", "-") else "")
    if "unknown job id" in text or "job has finished" in text:
        return "gone", "", ""
    m = re.search(r"job_state\s*=\s*(\w)", out)
    if not m:
        return "unknown", "", ""
    h = re.search(r"exec_host\s*=\s*([^/\s+]+)", out)
    node = h.group(1) if h else ""
    s = m.group(1).upper()
    if s in ("Q", "H", "W", "T", "S"):
        return "pending", "", ""
    if s in ("R", "E", "B"):
        return "running", node, ""
    return "gone", node, _pbs_end(out)


def _ended(kind: str, job: str, run) -> str:
    """How a job that left the queue ended, from the scheduler's history (sacct, qstat -x); "" when unknown."""
    if kind == "slurm":
        code, out, _ = run(["sacct", "-n", "-X", "-P", "-o", "State", "-j", job], 60)
        row = next((ln.strip() for ln in out.splitlines() if ln.strip()), "") if code == 0 else ""
        return row.split()[0] if row else ""
    if kind == "pbs":
        code, out, _ = run(["qstat", "-x", "-f", job], 60)
        return _pbs_end(out) if code == 0 and re.search(r"job_state", out) else ""
    return ""


def _ended_well(end: str) -> bool:
    return end in ("COMPLETED", "DONE", "exit status 0")


def cancel(kind: str, job: str, run) -> None:
    try:
        run([_CANCEL[kind], job], 60)
    except Exception:                       # noqa: BLE001 - cancelling is best effort (the job ends in minutes anyway)
        pass


def _result(out: str) -> str | None:
    """The text between the markers once the job wrote MARK_END; None before."""
    try:
        with open(out, encoding="utf-8", errors="replace") as f:
            text = f.read()
    except OSError:
        return None
    if MARK_START not in text or MARK_END not in text:
        return None
    return text.split(MARK_START, 1)[1].split(MARK_END, 1)[0].strip("\n") + "\n"


def _read(path: str) -> str:
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def _sched_text(out: str) -> str:
    return _read(os.path.splitext(out)[0] + ".sched")


def submit_and_wait(kind: str, script_path: str, run, timeout_s: float = 900, *, out: str | None = None,
                    poll_s: float = 10, on_status: Callable[[str], None] | None = None,
                    sleep: Callable[[float], None] = time.sleep, folder_hint: bool = True) -> str:
    """Submit the script, wait for its result file (`out`, default <script>.out) and return the text between its
    markers. on_status gets "pending" / "running on <node>" when it changes. Ctrl-C or the timeout cancel the job.
    Raises ClusterError (submission refused, timeout, job gone without a result: the message says how it ended;
    "the compute nodes may not see this folder" only for a job that ended well and folder_hint - the GPU test after
    the probe knows the folder is seen). ClusterError.partial: the output file so far."""
    out = out or os.path.splitext(script_path)[0] + ".out"
    job = _submit(kind, script_path, run)
    shown, gone, end, start = None, 0, "", time.monotonic()
    try:
        while True:
            text = _result(out)
            if text is not None:
                return text
            state, node, how = job_state(kind, job, run)
            end = how or end
            if state in ("pending", "running"):
                label = "pending" if state == "pending" else f"running on {node}" if node else "running"
                if label != shown and on_status is not None:
                    on_status(label)
                shown = label
            text = _result(out)                       # written while the status was asked
            if text is not None:
                return text
            if state == "gone":
                gone += 1
                if gone > _GONE_POLLS:
                    end = end or _ended(kind, job, run)
                    if _ended_well(end) and folder_hint:
                        msg = (f"The test job (job {job}) finished, but its result did not appear in "
                               f"{os.path.dirname(out)}: the compute nodes may not see this folder.")
                    elif _ended_well(end) or not end:
                        msg = f"The test job (job {job}) ended without a result."
                    else:
                        msg = f"The test job (job {job}) ended: {end}, without a result."
                    raise ClusterError(msg, _sched_text(out), _read(out))
            if time.monotonic() - start > timeout_s:
                cancel(kind, job, run)
                raise ClusterError(f"The test job (job {job}) did not finish within {round(timeout_s / 60)} minutes "
                                   "(the queue may be busy); it was cancelled.", _sched_text(out), _read(out))
            sleep(poll_s)
    except KeyboardInterrupt:
        cancel(kind, job, run)
        raise


# ---- the probe's result ----

def _inner(text: str) -> str:
    if MARK_START in text:
        text = text.split(MARK_START, 1)[1]
        return text.split(MARK_END, 1)[0] if MARK_END in text else ""
    return "" if MARK_END in text else text if text.startswith(("host ", "machine ")) else ""


def parse_probe(text: str) -> list[GPU]:
    """The GPUs the probe found (text: the job's output, with or without the markers)."""
    gpus: list[GPU] = []
    for ln in _inner(text).splitlines():
        if ln.startswith("nvidia "):
            gpus += parse_nvidia_smi(ln[len("nvidia "):])
        elif ln.startswith("amd "):
            parts = ln.split(None, 3)
            try:
                version, vram = int(parts[1]), int(parts[2])
            except (IndexError, ValueError):
                continue
            gfx = _gfx(version) or ""
            name = parts[3].strip() if len(parts) > 3 and parts[3].strip() else gfx
            gpus.append(GPU("amd", f"AMD {name}", round(vram / 2**30, 1), "", gfx))
    return gpus


def probe_value(text: str, key: str) -> str:
    """"host" / "machine" of the probe's node ("" when missing)."""
    for ln in _inner(text).splitlines():
        if ln.startswith(key + " "):
            return ln[len(key) + 1:].strip()
    return ""


def doctor_text(text: str) -> str:
    """What the GPU test printed on the node (after MARK_DOCTOR; also from a job's partial output)."""
    return text.split(MARK_DOCTOR, 1)[1].split(MARK_END, 1)[0] if MARK_DOCTOR in text else ""


# ---- the lane ----

def lane_values(prefix: str, kind: str) -> dict:
    """The lane's values for this install (the dashboard's Compute & storage finishes partition, account, resources)."""
    return {"kind": kind, "setup": SETUP, "python": shlex.quote(posixpath.join(prefix, "env", "bin", "python")),
            "scratch": "$TMPDIR"}


# Run by the environment's Python (-I): the lane saved for all this user's projects (lanes.yaml) under the first free
# name of cluster, cluster-2, ...; an existing lane is never changed, and one of this user's lanes that already runs
# this install's Python with this scheduler (a repair, an upgrade) is kept instead of adding another. The values come
# on stdin (JSON); prints the lane's name.
LANE_CODE = """import json, sys
from celeris import lanes
values = json.loads(sys.stdin.read())
have = lanes.load()
same = [k for k, ln in have.items() if ln.get("scope") == "user" and ln.get("python") == values["python"]
        and ln.get("kind") == values["kind"]]
if same:
    name = same[0]
else:
    name, n = "cluster", 1
    while name in have:
        n += 1
        name = f"cluster-{n}"
    lanes.save(None, dict(values, name=name), scope="user")
print(name)
"""


def write_lane(prefix: str, values: dict, env_python: str) -> str:
    """Save the lane with the environment's Celeris (lanes.save, user scope; LANE_CODE); returns its name (a lane of
    this install already there: that one). Raises ClusterError with the output when it could not be saved."""
    import json
    cmd = [env_python, "-I", "-c", LANE_CODE]
    try:
        p = subprocess.run(cmd, input=json.dumps(values), capture_output=True, text=True, errors="replace",
                           timeout=120)
    except (OSError, subprocess.TimeoutExpired) as e:
        raise ClusterError("The cluster setting could not be saved.", str(e)) from None
    name = (p.stdout.strip().splitlines() or [""])[-1].strip()
    if p.returncode != 0 or not name:
        raise ClusterError("The cluster setting could not be saved.", p.stdout + p.stderr)
    return name


def paste_text(values: dict, login: str) -> str:
    """For a dashboard on another computer: what to enter under Compute & storage > Add a cluster, with `ssh <login>`
    in front of the scheduler's commands (that computer reaches the scheduler through this login node)."""
    kind = values.get("kind", "slurm")
    rows = [("Queueing system", TITLE.get(kind, kind))]
    if values.get("queue"):
        rows.append(("Partition / queue", values["queue"]))
    if values.get("account"):
        rows.append(("Account", values["account"]))
    rows += [("Setup lines", values.get("setup", "")), ("Python", values.get("python", "")),
             ("Scratch folder", values.get("scratch", ""))]
    lines = ["On the computer that runs the dashboard, open Project > Compute & storage > Add a cluster and enter:"]
    lines += [f"  {k:<19}{v}" for k, v in rows]
    lines += ["  Script and commands: that computer reaches the scheduler through this login node, so set Shell to",
              f"    ssh -T {login} bash --norc --noprofile -s",
              f'  or put "ssh {login}" in front of each command (submit: ssh {login} {_SUBMIT_EXAMPLE.get(kind, "")}).',
              "  It needs an SSH key that logs in to this login node without a password.",
              "Then fill in the resources and press Test."]
    return "\n".join(lines)
