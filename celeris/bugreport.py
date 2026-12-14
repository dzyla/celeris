# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris bug-report: one zip to attach to a bug report, also when no job is involved (an install, `celeris doctor`, the
dashboard) - the machine, the install and, with a project, its failed jobs with their whole logs.

    celeris bug-report [ROOT [JOB ...]] [-o FILE.zip] [--jobs N] [--no-gpu-test] [--print]

The zip holds
- report.md: what to fill in, this Celeris (version, commit, install kind), the machine (Python, PyTorch and its GPU
  build, driver, GPUs, OS, CPUs, memory), the GPU test of `celeris doctor` (doctor.check: 0.5 - 2 s; --no-gpu-test
  leaves it out), the CELERIS_* / CUDA / ROCm / XPU environment variables, the project's size and its jobs that failed;
- packages.txt: every installed Python distribution and its version;
- install.log: the end of the installer's log, for an install made by install.sh / install.bat / install.command;
- jobs/NNN_Type/: for each failed job (JOB ..., or the newest --jobs failed / stopped ones of ROOT): report.md (the
  job's issue report, issuereport.markdown), run.log and process.log (the last LOG_BYTES of each), settings.json and
  summary.json.

Every text goes through issuereport.Scrubber, the rules of the job page's Report issue: folders, the user and host
names, job labels, the project's name, movie names, the sample record, e-mail and IP addresses and secrets are replaced.
Settings and summary values go through Scrubber.value (a value naming a file keeps only its extension). Nothing is
sent anywhere: the user reads the files and attaches the zip themselves (READ_NOTE).

Python: `celeris.bugreport.bundle(root=None, jobs=None, out=None)` returns the zip's path.
"""
from __future__ import annotations

import json
import os
import sys
import time
import zipfile
from . import pathmap

LOG_BYTES = 4 << 20                 # at most this much of the end of each log goes into the zip
INSTALL_LOG_BYTES = 2 << 20
DEFAULT_JOBS = 5                    # failed / stopped jobs of a project, newest first, when none are named
ENV_PREFIXES = ("CELERIS", "CUDA_", "HIP_", "ROCR_", "HSA_", "ZE_", "SYCL_", "PYTORCH_", "OMP_NUM_THREADS")
READ_NOTE = ("Read the files before sending them. Paths, user and host names, job labels, movie names, the sample "
             "record, e-mail and IP addresses and secrets were replaced, but the logs are about your data: remove "
             "anything you do not want to share.")


def _tail(path: str | None, nbytes: int) -> tuple[str, bool]:
    """The end of a text file (whole lines) and whether it was cut; ("", False) when there is none."""
    if not path or not os.path.isfile(path):
        return "", False
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        if size > nbytes:
            f.seek(size - nbytes)
            data = f.read()
            data = data[data.find(b"\n") + 1:]
        else:
            data = f.read()
    return data.decode("utf-8", errors="replace"), size > nbytes


def _scrub_text(scrub, text: str) -> str:
    return "\n".join(scrub.text(x) for x in text.splitlines())


def install_log() -> str | None:
    """install.log of an install made by the installer (<prefix>/install.log beside install.json), else None."""
    try:
        from . import installer, selfupdate
        prefix = os.path.dirname(selfupdate.package_root())
        if os.path.isfile(os.path.join(prefix, installer.RECORD)):
            p = os.path.join(prefix, installer.LOG)
            return p if os.path.isfile(p) else None
    except Exception:                                   # noqa: BLE001 - not an installer install
        pass
    return None


def packages() -> list[str]:
    """'name version' of every installed distribution, sorted by name."""
    from importlib import metadata
    seen = {}
    for d in metadata.distributions():
        try:
            name = d.metadata["Name"]
        except Exception:                               # noqa: BLE001 - a broken distribution's metadata
            continue
        if name:
            seen.setdefault(name.lower(), f"{name} {d.version}")
    return [seen[k] for k in sorted(seen)]


def env_vars(scrub) -> list[str]:
    out = []
    for k in sorted(os.environ):
        if k.startswith(ENV_PREFIXES):
            out.append(f"- `{k}` = `{scrub.value(k, os.environ[k])}`")
    return out


def gpu_test() -> list[str]:
    """doctor.check() as report lines; never raises (a broken PyTorch install is what it reports)."""
    try:
        from . import doctor
        r = doctor.check()
    except Exception as e:                              # noqa: BLE001
        return [f"- The GPU test could not run: {type(e).__name__}: {e}"]
    lines = [f"- Device: {r.get('name') or '?'} ({r.get('vendor') or r.get('kind') or '?'}), {r.get('memory_gb')} GB",
             f"- PyTorch {r.get('torch') or 'not importable'}" + (f", driver {r['driver']}" if r.get("driver") else "")]
    if r.get("ok"):
        lines.append(f"- Passed in {r.get('seconds')} s")
    else:
        lines.append(f"- Failed: {r.get('problem')} {r.get('fix')}".rstrip())
    if r.get("python_warning"):
        lines.append(f"- {r['python_warning']}")
    return lines


def failed_jobs(project, n: int = DEFAULT_JOBS) -> list[int]:
    """The newest n failed or stopped jobs of a project, newest first."""
    try:
        t = project.jobs()
    except Exception:                                   # noqa: BLE001 - no catalog
        return []
    t = t[t["status"].isin(["failed", "cancelled"])]
    return [int(x) for x in t.sort_values("id", ascending=False)["id"].head(n)]


def _job_files(project, ref, scrub) -> dict[str, str]:
    """The files of one job for the zip, keyed by their name inside jobs/<NNN_Type>/."""
    from . import issuereport as ir
    from .scheduler import process_log
    j = project.job(ref)
    files = {}
    try:
        files["report.md"] = ir.markdown(project, j.id)
    except Exception as e:                              # noqa: BLE001 - a report that cannot be built still leaves the logs
        files["report.md"] = f"The job's report could not be made: {type(e).__name__}: {scrub.text(e)}\n"
    for name, path in (("run.log", j.log_path), ("process.log", process_log(j))):
        text, cut = _tail(path, LOG_BYTES)
        if text:
            files[name] = ((f"[the last {LOG_BYTES >> 20} MB of the log]\n" if cut else "") + _scrub_text(scrub, text))
    settings = {k: scrub.value(k, v) for k, v in (j.params or {}).items()}
    files["settings.json"] = json.dumps({"type": j.type, "status": j.status, "inputs": list(j.inputs or []),
                                         "settings": settings}, indent=1, default=str)
    summ = project.summary_of(j) or {}
    files["summary.json"] = json.dumps({k: scrub.value(k, v) for k, v in summ.items()}, indent=1, default=str)
    return files


def build(root: str | None = None, jobs=None, n_jobs: int = DEFAULT_JOBS, gpu: bool = True) -> dict[str, str]:
    """The zip's files {name: text}."""
    from . import issuereport as ir
    project = None
    if root:
        from .project import Project
        project = Project(root, sync_maps=False)
    hosts = []
    scrub = ir.Scrubber(project, hosts=hosts, words=ir.sample_words(project) if project is not None else ())
    md = ["# Celeris bug report", "", "### What happened", "",
          "<!-- What you did, what you expected, what happened instead, and anything unusual about the data or the "
          "machine. A command that failed: paste it and its output here. -->", ""]
    lines, _ = ir.code_lines(scrub)
    md += ["### Celeris", ""] + lines + [""]
    md += ["### Environment", ""] + ir.environment_lines(scrub) + [""]
    if gpu:
        md += ["### GPU test (celeris doctor)", ""] + gpu_test() + [""]
    ev = env_vars(scrub)
    md += ["### Environment variables", ""] + (ev or ["- none set"]) + [""]
    files: dict[str, str] = {}
    ilog = install_log()
    if ilog:
        text, cut = _tail(ilog, INSTALL_LOG_BYTES)
        files["install.log"] = (f"[the last {INSTALL_LOG_BYTES >> 20} MB of install.log]\n" if cut else "") + \
            _scrub_text(scrub, text)
        md += ["### Install", "", "- install.log of the installer: in the zip", ""]
    if project is not None:
        size = ir.project_size(project)
        md += ["### Project", ""]
        if size:
            md.append(f"- {size['jobs']} jobs, {size['movies']} movies, {size['micrographs']} micrographs"
                      + (f", largest particle set {size['particles']}" if size["particles"] else ""))
        refs = [int(x) if str(x).isdigit() else x for x in (jobs or [])] or failed_jobs(project, n_jobs)
        if not refs:
            md.append("- No failed or stopped job")
        for ref in refs:
            try:
                j = project.job(ref)
            except Exception as e:                      # noqa: BLE001 - a job the user named that does not exist
                md.append(f"- Job {scrub.text(ref)}: not found ({type(e).__name__})")
                continue
            folder = f"jobs/{j.id:03d}_{j.type}"
            for name, text in _job_files(project, j.id, scrub).items():
                files[f"{folder}/{name}"] = text
            summ = project.summary_of(j) or {}
            err = str(summ.get("error") or "").splitlines()
            md.append(f"- {j.id:03d} {j.type}, {j.status}" + (f": `{scrub.text(err[0][:300])}`" if err else "")
                      + f" (files in {folder}/)")
        md.append("")
    md += ["### Files in this zip", ""] + [f"- {k}" for k in ["report.md", "packages.txt", *sorted(files)]] + [""]
    files["report.md"] = "\n".join(md).rstrip() + "\n"
    files["packages.txt"] = "\n".join(packages()) + "\n"
    return files


def bundle(root: str | None = None, jobs=None, out: str | None = None, n_jobs: int = DEFAULT_JOBS,
           gpu: bool = True) -> str:
    """Write the zip (default: ./celeris-bug-report-YYYYmmdd-HHMMSS.zip) and return its path."""
    files = build(root, jobs, n_jobs, gpu)
    out = out or f"celeris-bug-report-{time.strftime('%Y%m%d-%H%M%S')}.zip"
    out = os.path.abspath(os.path.expanduser(out))
    tmp = out + f".tmp{os.getpid()}"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(f"celeris-bug-report/{name}", text)
    pathmap.replace(tmp, out)
    return out


def cli(argv) -> int:
    import argparse
    ap = argparse.ArgumentParser(prog="celeris bug-report",
                                 description="a zip for a bug report: this Celeris, the machine, a GPU test, the "
                                             "installer's log and, with a project, its failed jobs with their logs; "
                                             "scrubbed of paths, names and ids. Nothing is sent.")
    ap.add_argument("root", nargs="?", default="", help="a project folder (optional)")
    ap.add_argument("job", nargs="*", help="jobs by number or name (default: the newest failed or stopped ones)")
    ap.add_argument("-o", "--out", default="", help="the zip to write")
    ap.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="failed / stopped jobs taken when none are named")
    ap.add_argument("--no-gpu-test", action="store_true", help="leave out the GPU test")
    ap.add_argument("--print", action="store_true", help="print report.md instead of writing the zip")
    a = ap.parse_args(argv)
    if a.root and not os.path.isdir(a.root):
        ap.error(f"{a.root}: no such folder")
    if a.print:
        sys.stdout.write(build(a.root or None, a.job, a.jobs, not a.no_gpu_test)["report.md"])
        return 0
    path = bundle(a.root or None, a.job, a.out or None, a.jobs, not a.no_gpu_test)
    from . import issuereport as ir
    print(f"Wrote {path}")
    print(READ_NOTE)
    print(f"Attach it to an issue at {ir.new_issue_base()}, with what you did and what happened.")
    if ir.UPSTREAM_PRIVATE:
        print(ir.PRIVATE_NOTE)
    return 0
