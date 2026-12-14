# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Small-device benchmark: one fixed beta-galactosidase set through Class2D -> InitialModel -> Refine3D (and, with
movies, a short MotionCtf), each job in a process of its own, with its time, peak memory and the final map scored
against the deposited model. Meant to be run as-is on a Raspberry Pi, a Jetson or a small AMD board, and on a
workstation under emulated limits (--emulate).

    # once, on a machine that has the sources: one folder with everything the benchmark reads (~0.7 GB)
    python scripts/edge_bench.py pack --star particles.star --project-dir DIR --model 6cvm.cif \
        --movies 'movies/*.tiff' --gain gain.mrc --n-movies 4 --dest edge_data
    # on the device (or here): the fixed benchmark, a new project under --root, a public record in --out
    python scripts/edge_bench.py run --data edge_data --root WORK/edge --out edge.json [--case edge_pi5_8g] \
        [--stages class2d,initialmodel,refine3d,motion,score] [--gpus 0] [--threads N]
    # the same under a device's limits on a Linux workstation (systemd-run --user scope, taskset, CELERIS_VRAM_GB):
    python scripts/edge_bench.py run --emulate pi5-8g ... ; profiles: pi5-8g pi5-16g orin-nano orin-nx
    # Markdown table of records (--json: all of them in one file, checked for paths)
    python scripts/edge_bench.py report edge_*.json [--json edge-all.json]

The set: 4,452 particles of the RELION tutorial's beta-galactosidase movies (EMPIAR-10204 subset; 24 movies,
0.885 A/px), extracted at box 256, 1.2445 A/px; symmetry D2 (stated, never detected); model PDB 6CVM. Settings are each
job's defaults except Class2D K = 25 and the symmetry.

Each stage runs in a child process (`_stage`); the parent reads that child's peak resident memory (os.wait4) and the
child reports its peak GPU memory (allocated and reserved by PyTorch, the CUDA context not included). A child killed by
the kernel (out of memory under a cgroup limit) is recorded as failed with its signal and the cgroup's oom_kill count.
Stages after a failed one are skipped. Scoring (map-model FSC of the half maps' average against the model docked into
it, both hands; scripts/e2e_bench.py score) runs in its own child too and is not one of the device's job times.

The record (public_record conventions: no paths, no host names): the device (machine, CPU model, cores usable, memory
and cgroup limit, GPU name and memory, CELERIS_VRAM_GB, PyTorch), the profile, per stage status / seconds / peak RSS /
peak GPU memory / the job's key numbers, and the scores.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(1, REPO)                   # the checkout's celeris when it is not installed
from public_record import public_arguments  # noqa: E402

STAGES = ("class2d", "initialmodel", "refine3d", "motion", "score")
DEFAULT_STAGES = "class2d,initialmodel,refine3d,score"
BENCH = dict(sym="D2", k2d=25, diameter_a=150.0, model="6CVM",
             acquisition=dict(apix=0.885, kv=200.0, cs_mm=1.4, amp_contrast=0.1, dose_total=30.6),
             bands=[[8, 5], [5, 4], [4, 3.5], [3.5, 3.0]])
# Device limits emulated on a Linux workstation: (CELERIS_DEVICE=cpu?, VRAM GB, host memory GB, cores).
# Jetson memory is unified: the GPU's share and the host's come from one pool (8 / 16 GB); the emulation caps each
# separately, so it is a lower bound on the memory a Jetson needs (the record keeps peak RSS + peak GPU memory).
# The *-shared profiles split one pool as a Jetson does: an 8 GB Orin Nano leaves ~7 GB to programs (4 host + 3 GPU),
# a 16 GB Orin NX ~15 GB (8 + 7).
PROFILES = {"pi5-8g": (True, 0, 8, 4), "pi5-16g": (True, 0, 16, 4),
            "orin-nano": (False, 6, 8, 6), "orin-nx": (False, 12, 16, 8),
            "orin-nano-shared": (False, 3, 4, 6), "orin-nx-shared": (False, 7, 8, 8)}


def log(*a):
    print(*a, flush=True)


# ------------------------------------------------------------------------------------------------ the device
def _cgroup_dir() -> str | None:
    try:
        with open("/proc/self/cgroup", encoding="utf-8") as f:
            for ln in f:
                if ln.startswith("0::"):
                    return "/sys/fs/cgroup" + ln.strip()[3:]
    except OSError:
        pass
    return None


def _cgroup_value(name: str):
    d = _cgroup_dir()
    if not d:
        return None
    try:
        with open(os.path.join(d, name), encoding="utf-8") as f:
            return f.read().strip()
    except OSError:
        return None


def _oom_kills() -> int:
    for ln in (_cgroup_value("memory.events") or "").splitlines():
        k, _, v = ln.partition(" ")
        if k == "oom_kill":
            return int(v)
    return 0


def _cpu_model(cpuinfo: str = "/proc/cpuinfo", lscpu=None) -> str:
    """The processor's name: /proc/cpuinfo's model name (x86), Model or Hardware (ARM boards), else lscpu's "Model name"
    lines (64-bit ARM without either, a GB10: "Cortex-X925 + Cortex-A725"; install_survey.parse_lscpu_models)."""
    try:
        with open(cpuinfo, encoding="utf-8") as f:
            for ln in f:
                if ln.split(":")[0].strip() in ("model name", "Model", "Hardware"):
                    return ln.partition(":")[2].strip()
    except OSError:
        pass
    from celeris.install_survey import parse_lscpu_models, subprocess_run
    name = parse_lscpu_models((lscpu or subprocess_run)(["lscpu"], 10)[1])
    return name or platform.processor() or platform.machine()


def _cores() -> int:
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    quota = (_cgroup_value("cpu.max") or "max").split()
    if quota and quota[0] != "max":
        n = min(n, max(1, round(int(quota[0]) / int(quota[1]))))
    return n


def device_facts() -> dict:
    import torch
    from celeris import gpu
    avail, total = gpu._ram()
    out = dict(machine=platform.machine(), system=platform.system(), cpu=_cpu_model(), cores_usable=_cores(),
               cores_machine=os.cpu_count(), memory_gb=round(total / 2**30, 1),
               cgroup_memory_max=_cgroup_value("memory.max"), cgroup_swap_max=_cgroup_value("memory.swap.max"),
               jetson=os.path.exists("/etc/nv_tegra_release"), torch=torch.__version__,
               torch_threads=torch.get_num_threads(), celeris_device=os.environ.get("CELERIS_DEVICE", ""),
               vram_cap_gb=os.environ.get("CELERIS_VRAM_GB", ""), python=platform.python_version())
    dev = gpu.default()
    out["gpu_kind"] = gpu.kind()
    if gpu.is_gpu(dev):
        out["gpu"] = gpu.name(torch.device(dev).index or 0)
        out["gpu_memory_gb"] = round(gpu.total_memory(dev) / 2**30, 1)
        # a Jetson's GPU shares system memory: what the backend calls free next to the system's MemAvailable tells
        # whether GPU work sized from the former (engine.gpu_free) leaves the page cache's memory unused
        props = gpu._mod(dev).get_device_properties(torch.device(dev).index or 0)
        out["gpu_integrated"] = bool(getattr(props, "is_integrated", False))
        out["gpu_free_gb"] = round(gpu.mem_get_info(dev)[0] / 2**30, 2)
        out["memory_available_gb"] = round(avail / 2**30, 2)
    return out


def _facts_child(root: str) -> dict:
    """device_facts in a child process: this parent then holds no PyTorch / CUDA (~1 GB RSS with a CUDA context) for the
    whole run inside the emulated memory limit; the parent's own RSS is recorded (parent_rss_mb)."""
    out = os.path.join(root, "edge_device.json")
    if os.path.exists(out):
        os.remove(out)
    subprocess.call([sys.executable, os.path.abspath(__file__), "_facts", "--out", out])
    try:
        facts = json.load(open(out, encoding="utf-8"))
    except (OSError, ValueError):
        facts = {"error": "device facts not read"}
    try:
        import resource
        facts["parent_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                       / (2**20 if sys.platform == "darwin" else 1024), 1)
    except ImportError:
        pass
    return facts


def commit() -> str:
    if os.environ.get("CELERIS_COMMIT"):
        return os.environ["CELERIS_COMMIT"]
    try:
        return subprocess.run(["git", "-C", REPO, "rev-parse", "--short=8", "HEAD"], capture_output=True, text=True,
                              timeout=20).stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


# ------------------------------------------------------------------------------------------------ pack
def cmd_pack(a):
    """One folder: particles/ (the .star and its stacks at their relative paths), model.cif, movies/ (+ gain)."""
    from celeris.star import read_star
    dest = os.path.abspath(a.dest)
    os.makedirs(os.path.join(dest, "particles"), exist_ok=True)
    blocks = read_star(a.star)
    parts = blocks.get("particles") if isinstance(blocks, dict) else None
    if parts is None:
        raise SystemExit("the .star has no particles block")
    stacks = sorted({str(n).split("@", 1)[1] for n in parts["rlnImageName"]})
    base = a.project_dir or os.path.dirname(os.path.abspath(a.star))
    for s in stacks:
        if os.path.isabs(s) or ".." in s.split("/"):
            raise SystemExit("stack paths must be relative to --project-dir")
        os.makedirs(os.path.dirname(os.path.join(dest, "particles", s)), exist_ok=True)
        shutil.copy2(os.path.join(base, s), os.path.join(dest, "particles", s))
    shutil.copy2(a.star, os.path.join(dest, "particles", "particles.star"))
    if a.model:
        shutil.copy2(a.model, os.path.join(dest, "model.cif"))
    if a.movies:
        os.makedirs(os.path.join(dest, "movies"), exist_ok=True)
        for m in sorted(glob.glob(a.movies))[:a.n_movies]:
            shutil.copy2(m, os.path.join(dest, "movies", os.path.basename(m)))
        if a.gain:                             # beside movies/ (an MRC gain in it would be imported as a movie)
            shutil.copy2(a.gain, os.path.join(dest, "gain" + os.path.splitext(a.gain)[1]))
    with open(os.path.join(dest, "bench.json"), "w", encoding="utf-8") as f:
        json.dump(dict(BENCH, particles=len(parts), stacks=len(stacks)), f, indent=1)
    log(f"packed {len(parts)} particles in {len(stacks)} stacks into {dest}")


# ------------------------------------------------------------------------------------------------ one stage
def _job_by_label(prj, label):
    """The newest finished job with this label (a project copied from another run keeps that run's jobs)."""
    ids = [int(row["id"]) for _, row in prj.jobs().iterrows()
           if row.get("label") == label and row.get("status") == "finished"]
    return prj.job(max(ids)) if ids else None


def _peak_gpu() -> dict:
    from celeris import gpu
    dev = gpu.default()
    if not gpu.is_gpu(dev):
        return {}
    mod = gpu._mod(dev)
    res = getattr(mod, "max_memory_reserved", None)
    return dict(peak_gpu_alloc_gb=round(gpu.max_memory_allocated(dev) / 2**30, 2),
                peak_gpu_reserved_gb=round(res(dev) / 2**30, 2) if res else None)


def cmd_stage(a):
    """Runs ONE stage inline in this process and writes its row to a.result."""
    import celeris as cel
    cfg = json.load(open(os.path.join(a.data, "bench.json"), encoding="utf-8"))
    prj = cel.open(a.root, create=True)
    gpus = a.gpus or "auto"
    extra = json.loads(a.settings or "{}").get(a.stage, {})      # settings beside the defaults ("preset": a name)
    preset = extra.pop("preset", None)
    row = dict(stage=a.stage)
    t0 = time.time()
    try:
        if a.stage == "class2d":
            imp = _job_by_label(prj, "edge_particles") or prj.run(
                "ImportParticles", path=os.path.join(a.data, "particles", "particles.star"),
                project_dir=os.path.join(a.data, "particles"), label="edge_particles", inline=True, log=False)
            t0 = time.time()
            r = prj.run("Class2D", particles=imp, **{"n_classes": int(cfg["k2d"]), **extra}, gpus=gpus,
                        label="edge_class2d", preset=preset, inline=True, log=a.verbose)
        elif a.stage == "initialmodel":
            r = prj.run("InitialModel", class2d=_job_by_label(prj, "edge_class2d"), sym=cfg["sym"], gpus=gpus,
                        label="edge_initialmodel", preset=preset, inline=True, log=a.verbose, **extra)
        elif a.stage == "refine3d":
            r = prj.run("Refine3D", particles=_job_by_label(prj, "edge_initialmodel"), sym=cfg["sym"], gpus=gpus,
                        label="edge_refine3d", preset=preset, inline=True, log=a.verbose, **extra)
        elif a.stage == "motion":
            movies, pattern = [], ""
            for pattern in ("*.tif*", "*.eer", "*.mrc"):          # one kind of movie: the first present; the one
                movies = sorted(glob.glob(os.path.join(a.data, "movies", pattern)))     # pattern counted and imported
                if movies:
                    break
            gain = (glob.glob(os.path.join(a.data, "gain.*")) + glob.glob(os.path.join(a.data, "movies", "gain.*"))
                    or [""])[0]
            if gain and os.path.dirname(gain).endswith("movies") and gain in movies:
                raise SystemExit("MRC movies: put the gain beside movies/ (data/gain.mrc), not in it")
            imp = _job_by_label(prj, "edge_movies") or prj.run(
                "Import", movies=os.path.join(a.data, "movies", pattern), label="edge_movies", inline=True,
                log=False)
            t0 = time.time()
            acq = dict(cfg["acquisition"])
            r = prj.run("MotionCtf", movies=imp, gain=gain, gpus=gpus, label="edge_motion", inline=True,
                        log=a.verbose, **acq)
            row["movies"] = len(movies)
        elif a.stage == "score":
            import e2e_bench
            jr = _job_by_label(prj, "edge_refine3d")
            model = os.path.join(a.data, "model.cif")
            sc = e2e_bench.score(dict(model=model if os.path.exists(model) else cfg["model"],
                                      model_dir=os.path.join(a.root, "models"), bands=cfg["bands"]),
                                 a.root, [jr.id], [], os.path.join(a.root, "edge_score.json"), hold=True)
            r0 = sc["rows"][0]
            row.update(status="finished", seconds=round(time.time() - t0, 1),
                       scores={k: v for k, v in r0.items() if k not in ("dock_log", "name")})
            row.update(_peak_gpu())
            _write(a.result, row)
            return
        else:
            raise SystemExit(f"unknown stage {a.stage}")
        s = r.summary or {}
        keep = ("resolution_a", "resolution_interp_a", "n_classes", "particles", "n_particles", "box", "apix",
                "memory_fallback", "micrographs", "warnings", "seconds")
        row.update(status=r.status, job=r.id, seconds=round(time.time() - t0, 1),
                   summary={k: s[k] for k in keep if k in s})
    except Exception as e:                                         # noqa: BLE001  (recorded, the stage failed)
        import traceback
        row.update(status="failed", seconds=round(time.time() - t0, 1), error=f"{type(e).__name__}: {e}"[:600],
                   trace=traceback.format_exc()[-2000:])
    row.update(_peak_gpu())
    _write(a.result, row)


def _write(path, row):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(row, f, default=str)


# ------------------------------------------------------------------------------------------------ run
def _child(a, stage: str, result: str) -> dict:
    cmd = [sys.executable, os.path.abspath(__file__), "_stage", "--data", a.data, "--root", a.root, "--stage", stage,
           "--result", result] + (["--gpus", a.gpus] if a.gpus else []) + (["--verbose"] if a.verbose else [])
    cmd += ["--settings", a.settings] if a.settings else []
    if os.path.exists(result):                 # a stale row of an earlier run must never stand for this one
        os.remove(result)
    oom0 = _oom_kills()
    t0 = time.time()
    p = subprocess.Popen(cmd, env=os.environ.copy())
    if hasattr(os, "wait4"):
        _, status, ru = os.wait4(p.pid, 0)
        p.returncode = os.waitstatus_to_exitcode(status)
        rss = ru.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
    else:
        p.wait()
        rss = None
    wall = round(time.time() - t0, 1)
    try:
        row = json.load(open(result, encoding="utf-8"))
    except (OSError, ValueError):
        row = dict(stage=stage, status="failed")
        if p.returncode < 0:
            sig = signal.Signals(-p.returncode).name
            oom = _oom_kills() - oom0
            row["error"] = f"killed by {sig}" + (" (out of memory: cgroup oom_kill)" if oom > 0 else "")
        else:
            row["error"] = f"exit code {p.returncode}"
    row.update(wall_s=wall, peak_rss_gb=round(rss / 2**30, 2) if rss else None, exit_code=p.returncode)
    return row


def _emulated(a) -> list[str] | None:
    """The argv that re-runs this command inside the profile's limits (systemd-run --user scope + taskset)."""
    cpu_only, vram, mem, cores = PROFILES[a.emulate]
    if not shutil.which("systemd-run") or not shutil.which("taskset"):
        raise SystemExit("--emulate needs systemd-run and taskset (Linux)")
    cpus = a.cpus or ",".join(str(c) for c in sorted(os.sched_getaffinity(0))[:cores])
    env = [f"CELERIS_EDGE_PROFILE={a.emulate}", f"OMP_NUM_THREADS={cores}", f"MKL_NUM_THREADS={cores}"]
    env += ["CELERIS_DEVICE=cpu"] if cpu_only else [f"CELERIS_VRAM_GB={vram}"]
    argv, skip = [], False
    for x in sys.argv[1:]:                     # this command without --emulate PROFILE / --emulate=PROFILE
        if skip:
            skip = False
        elif x == "--emulate":
            skip = True
        elif not x.startswith("--emulate="):
            argv.append(x)
    return (["systemd-run", "--user", "--scope", "--quiet", "-p", f"MemoryMax={mem}G", "-p", "MemorySwapMax=0",
             "-p", "OOMPolicy=continue",          # an out-of-memory kill ends the stage, not the scope (its record)
             "-p", f"CPUQuota={100 * cores}%", "env"] + env +
            ["taskset", "-c", cpus, sys.executable, os.path.abspath(__file__)] + argv)


def cmd_run(a):
    if a.emulate:
        if os.environ.get("CELERIS_EDGE_PROFILE"):
            raise SystemExit(f"already inside the emulated profile {os.environ['CELERIS_EDGE_PROFILE']}")
        argv = _emulated(a)
        log("emulating", a.emulate, ":", " ".join(argv[:12]), "...")
        sys.exit(subprocess.call(argv))
    if a.threads:
        os.environ["OMP_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = str(a.threads)
    a.data, a.root = os.path.abspath(a.data), os.path.abspath(a.root)
    os.makedirs(a.root, exist_ok=True)
    stages = [s for s in a.stages.split(",") if s]
    for s in stages:
        if s not in STAGES:
            raise SystemExit(f"unknown stage {s}; one of {', '.join(STAGES)}")
    rec = dict(benchmark="edge_bench", case=a.case, profile=os.environ.get("CELERIS_EDGE_PROFILE", a.profile or ""),
               commit=commit(), started=time.strftime("%Y-%m-%d %H:%M"), arguments=public_arguments(a, a.case),
               device=_facts_child(a.root), stages=[])
    failed = None
    for s in stages:
        if failed and s != "motion":
            rec["stages"].append(dict(stage=s, status="skipped", reason=f"{failed} failed"))
            continue
        log(f"[edge] {s} ...")
        row = _child(a, s, os.path.join(a.root, f"edge_{s}.result.json"))
        row.pop("trace", None) if not a.keep_trace else None
        rec["stages"].append(row)
        log(f"[edge] {s}: {row.get('status')} in {row.get('wall_s')} s, peak RSS {row.get('peak_rss_gb')} GB, "
            f"GPU {row.get('peak_gpu_reserved_gb')} GB {row.get('error', '')}")
        if row.get("status") != "finished" and s not in ("motion", "score"):
            failed = s
        _save(a.out, rec)
    rec["cgroup_memory_peak_gb"] = (round(int(_cgroup_value("memory.peak")) / 2**30, 2)
                                    if (_cgroup_value("memory.peak") or "").isdigit() else None)
    rec["finished"] = time.strftime("%Y-%m-%d %H:%M")
    _save(a.out, rec)
    log(json.dumps({k: rec[k] for k in ("case", "profile")}), "->", a.out)


def _save(path, rec):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, default=str)
    os.replace(tmp, path)


# ------------------------------------------------------------------------------------------------ report
def table(recs: list[dict]) -> str:
    lines = ["| case | profile | stage | status | time (s) | peak RSS (GB) | peak GPU (GB) | result |",
             "|---|---|---|---|---|---|---|---|"]
    for r in recs:
        for s in r.get("stages", []):
            res = ""
            sm = s.get("summary") or {}
            if sm.get("resolution_a"):
                res = f"{sm['resolution_a']} A"
            sc = s.get("scores") or {}
            if sc:
                res = (f"map-model FSC 0.5 {sc.get('mm_fsc05_a')} A, 5-4 A {sc.get('mm_5_4')}, "
                       f"4-3.5 A {sc.get('mm_4_3.5')}")
            if s.get("status") not in ("finished", "skipped"):
                res = (s.get("error") or "")[:80]
            lines.append(f"| {r.get('case')} | {r.get('profile')} | {s['stage']} | {s.get('status')} | "
                         f"{s.get('wall_s', '')} | {s.get('peak_rss_gb', '')} | "
                         f"{s.get('peak_gpu_reserved_gb') or ''} | {res} |")
    return "\n".join(lines)


def cmd_report(a):
    recs = [json.load(open(p, encoding="utf-8")) for p in a.records]
    print(table(recs))
    if a.json:                                   # one file of all records (a repository artifact): paths checked
        from public_record import leftovers
        bad = [(r.get("case"), w, v) for r in recs for w, v in leftovers(r)]
        if bad:
            raise SystemExit(f"path-like values in the records, not written: {bad[:5]}")
        _save(a.json, dict(benchmark="edge_bench", records=recs))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pack")
    p.add_argument("--star", required=True)
    p.add_argument("--project-dir", default="")
    p.add_argument("--model", default="")
    p.add_argument("--movies", default="")
    p.add_argument("--gain", default="")
    p.add_argument("--n-movies", type=int, default=4)
    p.add_argument("--dest", required=True)
    p = sub.add_parser("run")
    p.add_argument("--data", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--case", default="edge_01")
    p.add_argument("--stages", default=DEFAULT_STAGES)
    p.add_argument("--gpus", default="")
    p.add_argument("--threads", type=int, default=0)
    p.add_argument("--profile", default="", help="a free label for the device (recorded)")
    p.add_argument("--emulate", default="", choices=[""] + sorted(PROFILES))
    p.add_argument("--cpus", default="", help="with --emulate: the CPU list for taskset (default: the first N)")
    p.add_argument("--settings", default="", help='JSON per stage, e.g. {"class2d": {"max_res_a": 12}, '
                   '"refine3d": {"preset": "Fast look"}}: beside the defaults (recorded)')
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--keep-trace", action="store_true")
    p = sub.add_parser("_stage")
    p.add_argument("--data", required=True)
    p.add_argument("--root", required=True)
    p.add_argument("--stage", required=True)
    p.add_argument("--result", required=True)
    p.add_argument("--gpus", default="")
    p.add_argument("--settings", default="")
    p.add_argument("--verbose", action="store_true")
    p = sub.add_parser("_facts")
    p.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("records", nargs="+")
    p.add_argument("--json", default="", help="also write every record into this one file")
    a = ap.parse_args(argv)
    if a.cmd == "_facts":
        _write(a.out, device_facts())
        return
    {"pack": cmd_pack, "run": cmd_run, "_stage": cmd_stage, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
