# Copyright (c) 2026 Dawid Zyla and Eric Alcaide. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Run alternating pairs of e2e_bench.py on a single idle NVIDIA GPU on Linux.

Both checkouts must use the same Python environment and input configuration.
Both processes disable TF32. Each pair gets a comparison JSON alongside
the raw runs. Particle overlap is computed after timing when both jobs have
sharded IDs. Inspect the scores and handedness before accepting a speedup.
The parent starts each arm in a new session. Sampled host PSS sums all
processes in that session, apportioning shared mappings. Device use is
sampled across the whole GPU. A brief allocation can escape either sample.
"""
from argparse import Namespace
from collections.abc import Iterator
import argparse
from contextlib import contextmanager
import ctypes as ct
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time


def device_energy_mj(index: int) -> int | None:
    """Optional NVML board counter for the same physical index as nvidia-smi."""
    try:
        nv = ct.CDLL("libnvidia-ml.so.1")
        if nv.nvmlInit_v2():
            return None
        try:
            handle, value = ct.c_void_p(), ct.c_ulonglong()
            if nv.nvmlDeviceGetHandleByIndex_v2(ct.c_uint(index), ct.byref(handle)):
                return None
            if nv.nvmlDeviceGetTotalEnergyConsumption(handle, ct.byref(value)):
                return None
            return value.value
        finally:
            nv.nvmlShutdown()
    except (OSError, AttributeError):
        return None


def energy_j(start: int | None, end: int | None) -> float | None:
    """Omit unsupported, reset or stalled counters."""
    if start is not None and end is not None and end > start:
        return (end - start) / 1000
    return None


def gpu_used(index: int) -> int:
    args = ["nvidia-smi", "-i", str(index), "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    return int(subprocess.check_output(args))


@contextmanager
def device_trace(index: int, path: Path, interval_ms: int = 50) -> Iterator[None]:
    """Sample GPU memory independently of the slower process-tree PSS walk."""
    cmd = ["nvidia-smi", "-i", str(index), "--query-gpu=timestamp,memory.used",
           "--format=csv,noheader,nounits", "-lms", str(interval_ms)]
    with path.open("w") as log, subprocess.Popen(cmd, stdout=log) as monitor:
        try:
            yield
            if monitor.poll() is not None:
                raise RuntimeError(f"Device monitor stopped early. Check {path}")
        finally:
            monitor.terminate()


def device_peak(path: Path) -> tuple[int, int]:
    """Keep completed samples only. Termination may interrupt the final line."""
    peak = count = 0
    with path.open() as log:
        for line in log:
            if not line.endswith("\n"):
                break
            _, value = line.split(",", 1)
            peak = max(peak, int(value))
            count += 1
    if not count:
        raise RuntimeError(f"No GPU samples in {path}")
    return peak, count


def host_pss_kib(session: int) -> int:
    total = 0
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            # stat field 6 is the session ID, after the parenthesized name.
            if int(stat.read_text().rsplit(")", 1)[1].split()[3]) != session:
                continue
            lines = stat.with_name("smaps_rollup").read_text().splitlines()
            total += sum(int(line.split()[1]) for line in lines if line.startswith("Pss:"))
        except (OSError, ValueError, IndexError):
            continue  # a worker may exit during a sample
    return total


def revision(tree: str | Path) -> str:
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=tree, text=True).strip()


def allocator_env(env: dict, arm: str, segment_mb: int | None) -> None:
    """Configure the candidate before CUDA starts. Preserve inherited policies on both arms."""
    if arm != "candidate" or segment_mb is None:
        return
    if "PYTORCH_ALLOC_CONF" in env or "PYTORCH_CUDA_ALLOC_CONF" in env:
        raise ValueError("Unset inherited PyTorch allocator settings before comparing segment sizes")
    env["PYTORCH_CUDA_ALLOC_CONF"] = f"expandable_segments:True,large_segment_size_mb:{segment_mb}"


H200_SWITCHES = {
    "CELERIS_CHAIN_STORED": "1",
    "CELERIS_HALF_TURN": "rescore",
    "CELERIS_REUSE_TAIL": "1",
    "CELERIS_MOTION_PAGES": "1",
    "CELERIS_POLISH_READERS": "3",
    "CELERIS_BACKGROUND_REPORTS": "1",
}
RECORDED_SWITCHES = (*H200_SWITCHES, "CELERIS_GB300_SHIFT_PACK", "CELERIS_SOLVE_ROWS", "CELERIS_PARALLEL_STARTS",
                     "CELERIS_SHIFT_CHUNKS", "PYTORCH_ALLOC_CONF", "PYTORCH_CUDA_ALLOC_CONF")


def arm_env(env: dict, arm: str, segment_mb: int | None, h200: bool, gb300: bool = False) -> None:
    """Apply the experimental tutorial settings to the candidate alone."""
    if gb300:
        if "CELERIS_GB300_SHIFT_PACK" in env or segment_mb is not None:
            raise ValueError("Unset CELERIS_GB300_SHIFT_PACK and omit candidate allocator changes for a paired run")
        env["CELERIS_GB300_SHIFT_PACK"] = "1" if arm == "candidate" else "0"
    if h200:
        inherited = sorted(set(RECORDED_SWITCHES).intersection(env))
        if inherited:
            raise ValueError("Unset inherited performance settings first: " + ", ".join(inherited))
        if segment_mb is not None:
            raise ValueError("--h200-profile already sets the candidate segment size to 128 MiB")
        if arm == "candidate":
            env.update(H200_SWITCHES)
        segment_mb = 128
    allocator_env(env, arm, segment_mb)


def advise_cold_movies(config: Path) -> int:
    """Request eviction of clean input TIFF pages before each arm. Linux can ignore this advice."""
    from glob import glob
    pattern = os.path.expandvars(json.loads(config.read_text())["movies"])
    paths = sorted(glob(pattern))
    if not os.path.isabs(pattern) or not paths or not all(p.lower().endswith((".tiff", ".tif")) for p in paths):
        raise ValueError("Cold movie advice requires an absolute movies glob matching TIFF files")
    for path in paths:
        with open(path, "rb") as movie:
            os.posix_fadvise(movie.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return len(paths)


def run(args: Namespace, name: str, arm: str, tree: str | Path) -> None:
    folder = args.out / name
    folder.mkdir()
    output = folder / "run.json"
    env = dict(os.environ, NVIDIA_TF32_OVERRIDE="0", CUDA_VISIBLE_DEVICES=str(args.gpu), CELERIS_DEVICE="cuda",
               CELERIS_CONFIG_DIR=str(folder / "config"), CELERIS_PROJECTS=str(folder / "projects.json"),
               MKL_NUM_THREADS=str(args.threads), OMP_NUM_THREADS=str(args.threads))
    env.pop("CELERIS_PROFILE_3D", None)
    arm_env(env, arm, getattr(args, "candidate_segment_mb", None), getattr(args, "h200_profile", False),
            getattr(args, "gb300_shift_pack", False))
    if gpu_used(args.gpu) > 128:
        raise SystemExit(f"GPU {args.gpu} is busy before {name}")
    cmd = [sys.executable, "-u", "scripts/e2e_bench.py", "run", str(args.config), "--inline",
           "--select", "auto", "--arms", "default", "--root", str(folder / "project"), "--out", str(output)]
    info = dict(revision=revision(tree), gpu=args.gpu, threads=args.threads,
                tf32_override=env["NVIDIA_TF32_OVERRIDE"],
                host_pss_peak_kib=0, device_peak_mib=0, samples=0)
    print(name, info["revision"], flush=True)
    info["switches"] = {key: env[key] for key in RECORDED_SWITCHES if key in env}
    info["cpu_affinity"] = sorted(os.sched_getaffinity(0))
    if getattr(args, "advise_cold_movies", False):
        info["movies_advised_cold"] = advise_cold_movies(args.config)
    trace = folder / "device.csv"
    with device_trace(args.gpu, trace), (folder / "host.csv").open("w", buffering=1) as host:
        host.write("epoch_s,elapsed_s,pss_kib\n")
        before = device_energy_mj(args.gpu)
        start = time.monotonic()
        with (folder / "run.log").open("w") as log, subprocess.Popen(
                cmd, cwd=tree, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True) as child:
            while child.poll() is None:
                pss = host_pss_kib(child.pid)
                host.write(f"{time.time():.3f},{time.monotonic() - start:.3f},{pss}\n")
                info["host_pss_peak_kib"] = max(info["host_pss_peak_kib"], pss)
                info["samples"] += 1
                try:
                    child.wait(timeout=0.5)
                except subprocess.TimeoutExpired:
                    continue
        info.update(wall_s=time.monotonic() - start, exit_code=child.returncode)
        info["board_energy_j"] = energy_j(before, device_energy_mj(args.gpu))
    info["device_peak_mib"], info["device_samples"] = device_peak(trace)
    (folder / "resources.json").write_text(json.dumps(info, indent=2))
    if child.returncode or revision(tree) != info["revision"]:
        raise SystemExit(f"Failed run or changed revision in {name}")
    totals = json.loads(output.read_text())["totals"]
    if totals["failures"] or totals["waits"]:
        raise SystemExit(f"Incomplete workflow in {name}")
    print(name, totals, info, flush=True)


def particle_overlap(baseline: Path, candidate: Path) -> dict | None:
    """Match particles by UID across shards, distinguishing retained rows from those used in the fit."""
    import numpy as np

    def read(folder: Path) -> dict | None:
        index = folder / "index.json"
        if not index.is_file():
            return None
        parts = json.loads(index.read_text())["shards"]
        if not parts:
            return None
        columns = {}
        for part in parts:
            with np.load(folder / part["file"], allow_pickle=False) as data:
                for key in ("uid", "half", "used"):
                    if key in data:
                        columns.setdefault(key, []).append(data[key])
        if "uid" not in columns:
            return None
        if any(len(values) != len(parts) for values in columns.values()):
            raise ValueError(f"Inconsistent particle columns in {folder}")
        return {k: np.concatenate(values) for k, values in columns.items()}

    a, b = read(baseline), read(candidate)
    if a is None or b is None:
        return None
    x, y = a["uid"], b["uid"]
    ux, ax = np.unique(x, return_index=True)
    uy, by = np.unique(y, return_index=True)
    common, i, j = np.intersect1d(ux, uy, assume_unique=True, return_indices=True)
    result = dict(baseline_rows=len(x), candidate_rows=len(y), shared_ids=len(common),
                  identical_order=np.array_equal(x, y),
                  baseline_duplicates=len(x) - len(ux), candidate_duplicates=len(y) - len(uy))
    if result["baseline_duplicates"] or result["candidate_duplicates"]:
        return result  # ambiguous row matches
    i, j = ax[i], by[j]
    if "half" in a and "half" in b:
        result["changed_halves"] = int(np.count_nonzero(a["half"][i] != b["half"][j]))
    if "used" in a and "used" in b:
        result.update(baseline_used=int(np.count_nonzero(a["used"])), candidate_used=int(np.count_nonzero(b["used"])),
                      shared_used=int(np.count_nonzero(a["used"][i] & b["used"][j])))
    return result


def compare(baseline: Path, candidate: Path) -> dict:
    """Check the recorded setup and report cost alongside both sets of scientific scores."""
    def read(folder: Path) -> tuple[dict, dict, list]:
        info = json.loads((folder / "resources.json").read_text())
        run = json.loads((folder / "run.json").read_text())
        if info["exit_code"] or run["totals"]["failures"] or run["totals"]["waits"]:
            raise ValueError(f"Incomplete workflow in {folder}")
        if not info["revision"].startswith(run["env"]["commit"]):
            raise ValueError(f"Revision mismatch in {folder}")
        for key in ("wall_s", "host_pss_peak_kib", "device_peak_mib"):
            if not math.isfinite(info[key]) or info[key] <= 0:
                raise ValueError(f"No positive {key} measurement in {folder}")
        if not run["stages"] or any(s["status"] != "finished" for s in run["stages"]):
            raise ValueError(f"Unfinished stages in {folder}")
        scores = (run.get("scores") or {}).get("rows", [])
        for ref, metric in (("model", "mm_fsc05_a"), ("map", "map_fsc05_a")):
            if run["config"].get(ref):
                if not scores or any(row.get("hand_mirrored") is None or row.get(metric) is None
                                     or not math.isfinite(row[metric]) for row in scores):
                    raise ValueError(f"Missing reference scores in {folder}")
        return info, run, scores

    a, raw_a, scores_a = read(baseline)
    b, raw_b, scores_b = read(candidate)
    for key in ("gpu", "threads", "tf32_override", "cpu_affinity", "movies_advised_cold"):
        if a.get(key) != b.get(key):
            raise ValueError(f"Different {key} settings")
    if raw_a["config"] != raw_b["config"]:
        raise ValueError("Different input configurations")
    if raw_a["env"]["host"] != raw_b["env"]["host"] or raw_a["env"]["gpus_on_host"] != raw_b["env"]["gpus_on_host"]:
        raise ValueError("Different host or GPU inventory")
    times = []
    for x, y in zip(raw_a["stages"], raw_b["stages"], strict=True):
        if any(x[k] != y[k] for k in ("stage", "type", "settings_given")):
            raise ValueError(f"Different stage or settings at {x['stage']}")
        row = dict(stage=x["stage"], baseline_s=x["seconds"], candidate_s=y["seconds"])
        if x.get("name") and y.get("name"):
            overlap = particle_overlap(baseline / "project/jobs" / x["name"] / "particles",
                                       candidate / "project/jobs" / y["name"] / "particles")
            if overlap is not None:
                row["particles"] = overlap
        times.append(row)
    if [s["job"] for s in scores_a] != [s["job"] for s in scores_b]:
        raise ValueError("Different scored jobs")
    return dict(baseline=a, candidate=b, speedup=a["wall_s"] / b["wall_s"],
                host_peak_ratio=b["host_pss_peak_kib"] / a["host_pss_peak_kib"],
                device_peak_ratio=b["device_peak_mib"] / a["device_peak_mib"],
                stages=times, baseline_scores=scores_a, candidate_scores=scores_b)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("baseline", "candidate", "config", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=32)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--candidate-segment-mb", type=int, choices=(20, 64, 128),
                        help="Use this expandable segment size on the candidate (requires PyTorch support for "
                             "large_segment_size_mb). Leave allocator variables unset when using this option.")
    profile = parser.add_mutually_exclusive_group()
    profile.add_argument("--gb300-shift-pack", action="store_true",
                         help="Compare scalar and paired shift packing on GB300 with the same workflow settings.")
    profile.add_argument("--h200-profile", action="store_true",
                        help="Enable the experimental H200 candidate settings including FP32 shortlist rescoring, "
                             "asynchronous reports and 128 MiB segments. Use only on a dedicated H200.")
    parser.add_argument("--advise-cold-movies", action="store_true",
                        help="Request eviction of input TIFF pages before each arm on an exclusive benchmark host")
    args = parser.parse_args()
    try:
        arm_env(dict(os.environ), "candidate", args.candidate_segment_mb, args.h200_profile, args.gb300_shift_pack)
    except ValueError as exc:
        parser.error(str(exc))
    if min(args.pairs, args.threads) < 1:
        parser.error("Pairs and threads must be positive")
    if args.h200_profile or args.gb300_shift_pack:
        device = subprocess.check_output(["nvidia-smi", "-i", str(args.gpu), "--query-gpu=name",
                                          "--format=csv,noheader"], text=True).strip()
        required = "H200" if args.h200_profile else "GB300"
        if required not in device.split():
            parser.error(f"This comparison requires {required}, found {device}")
    args.config = args.config.resolve(strict=True)
    args.out = args.out.resolve()
    args.out.mkdir(parents=True)
    for i in range(args.pairs):
        order = ("baseline", "candidate")
        for arm in order[::-1] if i % 2 else order:
            run(args, f"{i + 1}-{arm}", arm, getattr(args, arm))
        result = compare(args.out / f"{i + 1}-baseline", args.out / f"{i + 1}-candidate")
        (args.out / f"{i + 1}-comparison.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
