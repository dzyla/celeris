# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Peak GPU memory and time per micrograph of TemplateMatch (tm2d.Search.run) with a job's settings.

    python scripts/tm2d_vram.py <project> <TemplateMatch job> [--movies 4] [--mode fast|exhaustive]
                                [--orientations N] [--out result.npz] [--set key=value ...]

For each micrograph: wall time, torch.cuda.max_memory_allocated / max_memory_reserved, and the process's memory as
nvidia-smi reports it (sampled every 0.1 s; the CUDA context included). --orientations N searches only the first N
orientations (exhaustive mode's memory does not depend on their number; its time scales with it). --out saves every
micrograph's candidates (xy, z, cc, poses, dz) for a before / after comparison (scripts/tm2d_vram.py --compare a b).
Prints one JSON line per micrograph and a summary line.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import threading
import time

import numpy as np


def smi_used(pid: int) -> int:
    """MiB nvidia-smi gives this process (0 when it cannot tell, e.g. WSL)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5).stdout
    except (OSError, subprocess.SubprocessError):
        return 0
    for ln in out.splitlines():
        p = [x.strip() for x in ln.split(",")]
        if len(p) == 2 and p[0].isdigit() and int(p[0]) == pid:
            return int(p[1]) if p[1].isdigit() else 0
    return 0


def smi_total_used() -> int:
    vis = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    args = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    if vis:
        args[1:1] = ["-i", vis.split(",")[0]]
    try:
        return int(subprocess.run(args, capture_output=True, text=True, timeout=5).stdout.split()[0])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0


def compare(a: str, b: str, radius_a: float = 5.0):
    """Two --out files: candidates matched within radius_a per micrograph; z relative difference, kept picks agree."""
    from scipy.spatial import cKDTree
    A, B = np.load(a, allow_pickle=True), np.load(b, allow_pickle=True)
    out = []
    for k in sorted(set(A.files) & set(B.files)):
        ra, rb = A[k].item(), B[k].item()
        ka, kb = ra["z"] >= ra["threshold"], rb["z"] >= rb["threshold"]
        if not len(rb["xy_a"]) or not len(ra["xy_a"]):
            continue
        d, j = cKDTree(rb["xy_a"]).query(ra["xy_a"])
        m = d < radius_a
        rel = np.abs(ra["z"][m] - rb["z"][j[m]]) / np.abs(ra["z"][m])
        same_kept = int((ka & m & kb[j]).sum())
        out.append(dict(movie=k, n_a=len(ra["z"]), n_b=len(rb["z"]), kept_a=int(ka.sum()), kept_b=int(kb.sum()),
                        kept_both=same_kept, matched=int(m.sum()), z_rel_max=float(rel.max()) if len(rel) else None,
                        z_rel_median=float(np.median(rel)) if len(rel) else None,
                        dz_diff_max=float(np.abs(ra["dz"][m] - rb["dz"][j[m]]).max()) if m.any() else None))
        print(json.dumps(out[-1]))
    ka = sum(r["kept_a"] for r in out)
    kb = sum(r["kept_b"] for r in out)
    kk = sum(r["kept_both"] for r in out)
    print(json.dumps(dict(kept_a=ka, kept_b=kb, kept_both=kk, z_rel_max=max((r["z_rel_max"] or 0) for r in out))))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project", nargs="?")
    ap.add_argument("job", nargs="?")
    ap.add_argument("--movies", type=int, default=4)
    ap.add_argument("--mode", default="")
    ap.add_argument("--orientations", type=int, default=0)
    ap.add_argument("--out", default="")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--compare", nargs=2, default=None)
    a = ap.parse_args(argv)
    if a.compare:
        return compare(*a.compare)
    import torch
    from dataclasses import replace
    from celeris import gpu, tm2d
    from celeris.jobspec import settings_of
    from celeris.pipeline import _load_mic, optics_of
    from celeris.project import Project
    prj = Project(a.project)
    job = prj.job(int(a.job) if str(a.job).isdigit() else a.job)
    s = settings_of(job, tm2d.TemplateMatchSettings)
    if a.mode:
        s = replace(s, mode=a.mode)
    for kv in a.set:
        k, v = kv.split("=", 1)
        s = replace(s, **{k: type(getattr(s, k))(v)})
    mic_job = prj.job(job.params["micrographs"])
    optics = optics_of(prj, mic_job)
    vol, vapix, _ = tm2d.load_template(prj, s)
    mics = prj.micrographs(mic_job).set_index("movie_id")
    movies = [int(m) for m in mics.index][: a.movies]
    row0 = mics.iloc[0]
    dev = gpu.default()
    pid = os.getpid()
    peak = dict(smi=0, total=0)
    stop = threading.Event()

    def poll():
        while not stop.is_set():
            peak["smi"] = max(peak["smi"], smi_used(pid))
            peak["total"] = max(peak["total"], smi_total_used())
            time.sleep(0.1)
    base_total = smi_total_used()
    th = threading.Thread(target=poll, daemon=True)
    th.start()
    t0 = time.time()
    S = tm2d.Search(vol, vapix, s, (int(row0["ny"]), int(row0["nx"])), float(row0["apix"]), optics,
                    s.diameter_a or tm2d.measure_diameter(vol, vapix, s.res_a), dev)
    if a.orientations:
        S.A = S.A[: a.orientations]
    print(json.dumps(dict(setup_s=round(time.time() - t0, 2), box=S.b, orientations=len(S.A), planes=len(S.dz),
                          allocated_gb=round(torch.cuda.memory_allocated(dev) / 1e9, 3),
                          vram_gb_env=os.environ.get("CELERIS_VRAM_GB"))), flush=True)
    saved, rows = {}, []
    for m in movies:
        img, apix, ctf = _load_mic(prj, mic_job, m)
        torch.cuda.synchronize(dev)
        torch.cuda.reset_peak_memory_stats(dev)
        peak["smi"] = peak["total"] = 0
        t1 = time.time()
        r = S.run(img, apix, float(ctf.defocus_u), float(ctf.defocus_v), float(ctf.angle))
        torch.cuda.synchronize(dev)
        dt = time.time() - t1
        time.sleep(0.25)
        row = dict(movie=m, seconds=round(dt, 2), parts={k: round(v, 2) for k, v in r["seconds"].items()},
                   candidates=len(r["z"]), kept=int((r["z"] >= r["threshold"]).sum()),
                   max_allocated_gb=round(torch.cuda.max_memory_allocated(dev) / 1e9, 3),
                   max_reserved_gb=round(torch.cuda.max_memory_reserved(dev) / 1e9, 3),
                   smi_process_gb=round(peak["smi"] / 1024, 3), smi_card_gb=round((peak["total"] - base_total) / 1024, 3))
        rows.append(row)
        print(json.dumps(row), flush=True)
        saved[str(m)] = {k: r[k] for k in ("xy_a", "z", "cc", "rot", "tilt", "psi", "dz", "threshold")}
    stop.set()
    if a.out:
        np.savez(a.out, **{k: np.array(v, dtype=object) for k, v in saved.items()})
    secs = [r["seconds"] for r in rows[1:]] or [r["seconds"] for r in rows]
    print(json.dumps(dict(summary=True, mode=s.mode, seconds_median=round(float(np.median(secs)), 2),
                          max_allocated_gb=max(r["max_allocated_gb"] for r in rows),
                          max_reserved_gb=max(r["max_reserved_gb"] for r in rows),
                          smi_process_gb=max(r["smi_process_gb"] for r in rows),
                          smi_card_gb=max(r["smi_card_gb"] for r in rows))), flush=True)


if __name__ == "__main__":
    main()
