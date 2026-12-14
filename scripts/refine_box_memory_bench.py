# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Peak GPU memory of a Refine3D job on simulated particles in a large box (EMPIAR-10216's case: apoferritin movies at
0.517 A/px gave a 640 px Extract box, and Refine3D ran out of memory on a 24 GB card). Builds a small project (fake
movies, micrograph CTF rows, an Extract job of simulated particles, a poses job, a reference map), runs Refine3D in
this process through the GPU ledger, and prints one JSON line: the working box, max_res_a used, the peak memory
reserved by torch, the job's status and error. Cap the card with CELERIS_VRAM_GB=22 to stand in for a 24 GB card.

    CELERIS_VRAM_GB=22 python scripts/refine_box_memory_bench.py --root WORK/bench640 --box 640 [--no-cap]

--no-cap: the loader's memory cap off (jobs.session_3d's fit_box_* dropped): the behaviour before it.
The particles: a map of 3000 Gaussian atoms in a 200 A sphere projected at box 160 (2.068 A/px) with the micrograph's
CTF, Fourier-padded to the box (0.517 A/px at 640), white noise at SNR ~0.1; poses = the true ones moved ~1.5 deg."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import numpy as np  # noqa: E402
import torch  # noqa: E402

from celeris import abinitio as ab, gpu, jobs  # noqa: E402
from celeris import pipeline as pl, preprocess as pp  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs, ft_resize  # noqa: E402
from celeris.project import Project  # noqa: E402


def truth_map(b, dev, radius_px, seed=3):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = 3000
    r = radius_px * torch.rand(n, generator=g) ** (1 / 3)
    d = torch.randn(n, 3, generator=g)
    p = (d / d.norm(dim=1, keepdim=True) * r[:, None] + b // 2).round().long().clamp(0, b - 1)
    v = torch.zeros(b, b, b, device=dev)
    v[p[:, 0], p[:, 1], p[:, 2]] += 1.0
    from celeris.maputil import kgrid3
    k = kgrid3(b, dev)
    v = torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-2 * (math.pi * 1.2 * k / b) ** 2), s=v.shape)
    return v / v.std()


def build(root, box, apix, n, n_mics, dev):
    bs = 160                                         # simulated at box 160, padded to the box in Fourier space
    sa = apix * box / bs
    prj = Project(root)
    raw = os.path.join(root, "..", os.path.basename(root) + "_raw")
    os.makedirs(raw, exist_ok=True)
    movies = []
    for i in range(n_mics):
        f = os.path.join(raw, f"mov_{i}.tif")
        with open(f, "wb") as fh:
            fh.write(b"x" * 4096)
        movies.append(f)
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=apix, bin=1, dose_total=40, figures="none"))
    mids = [int(m) for m in prj.movies()["id"]]
    dfs = np.linspace(12000.0, 22000.0, n_mics)
    for mid, df in zip(mids, dfs):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), apix, (4096, 4096),
                           pp.CTFFit(df, df, 0.0, 3.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    v = truth_map(bs, dev, 100.0 / sa)
    ref = os.path.join(root, "reference.mrc")
    ab._save_mrc(ref, v.cpu(), sa)
    V = ab.Volume(bs, dev, pad=2, grid_correct=True)
    V.set_real(v)
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=box, out_apix=apix, box_a_used=box * apix, particle_a=200.0,
                                     raw_box=box, dark=False), [mc], f"sim{box}")
    g = torch.Generator(device="cpu").manual_seed(1)
    per = n // n_mics
    rot, tilt, psi, uids, movie = [], [], [], [], []
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(bs, dev)
    rng = np.random.default_rng(0)
    for mid, df in zip(mids, dfs):
        r_, t_, p_ = (torch.rand(per, generator=g) * 360 - 180,
                      torch.rad2deg(torch.acos(1 - 2 * torch.rand(per, generator=g))),
                      torch.rand(per, generator=g) * 360 - 180)
        A = ab.euler_to_matrix(r_, t_, p_).float().to(dev)
        cp = torch.zeros(per, 6, device=dev)
        cp[:, 0] = cp[:, 1] = float(df)
        cp[:, 5] = 1
        imgs = []
        for i in range(0, per, 16):
            s = V.project(A[i:i + 16]) * ctf_2d(cp[i:i + 16], optics, fy, fx, bs * sa)
            x = torch.fft.irfft2(ft_resize(s, box), s=(box, box), norm="forward")
            imgs.append(x.cpu())
        x = torch.cat(imgs).numpy()
        x = x / x.std() + rng.normal(scale=math.sqrt(10.0), size=x.shape).astype(np.float32)
        xy = np.stack([300.0 + 50 * np.arange(per), np.full(per, 500.0)], 1)
        uids.append(prj.add_particles(ex, mid, xy, x.astype(np.float32), apix, dtype="float16",
                                      columns=dict(score=np.ones(per))))
        rot.append(r_.numpy()), tilt.append(t_.numpy()), psi.append(p_.numpy()), movie.append(np.full(per, mid))
    prj.consolidate(ex)
    N = per * n_mics
    prj.set_status(ex, "finished", dict(particles=N, box=box, apix=apix))
    del V
    gpu.empty_cache()
    uid, movie = np.concatenate(uids), np.concatenate(movie)
    j = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    d = np.random.default_rng(2).normal(scale=1.5, size=(3, N))
    prj.table(j, "particles").write(dict(uid=uid, rot=np.concatenate(rot) + d[0], tilt=np.concatenate(tilt) + d[1],
                                         psi=np.concatenate(psi) + d[2], shift_x_a=np.zeros(N), shift_y_a=np.zeros(N),
                                         half=np.arange(N) % 2, fit=np.ones(N, np.float32), used=np.ones(N, bool)),
                                    movie)
    prj.consolidate(j)
    prj.set_status(j, "finished", dict(particles=N))
    return prj, ex, j, ref


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--box", type=int, default=640)
    ap.add_argument("--apix", type=float, default=0.517)
    ap.add_argument("--n", type=int, default=800)
    ap.add_argument("--mics", type=int, default=8)
    ap.add_argument("--iters", type=int, default=2)
    ap.add_argument("--no-cap", action="store_true")
    a = ap.parse_args()
    if a.no_cap:                                     # the loader as before: the full box, whatever the GPU holds
        orig = jobs._session

        def nocap(*args, **kw):
            kw.pop("fit_box_b3", None), kw.pop("fit_box_gb", None)
            return orig(*args, **kw)
        from celeris import jobs_sources, jobs_class2d, jobs_initial  # (split: patched where used)
        jobs._session = jobs_sources._session = jobs_class2d._session = jobs_initial._session = nocap
    from celeris import cli
    cli.pick_devices(os.environ.get("CELERIS_GPUS", "0"), a.n)     # the machine's GPU ledger, for the simulation too
    dev = gpu.default()
    root = os.path.abspath(a.root)
    if os.path.exists(os.path.join(root, "project.db")):
        prj = Project(root)
        ex = next(prj.job(int(r.id)) for r in prj.jobs().itertuples() if r.type == "Extract")
        j0 = next(prj.job(int(r.id)) for r in prj.jobs().itertuples() if r.type == "Refine3D" and r.label == "truth")
        ref = os.path.join(root, "reference.mrc")
    else:
        prj, ex, j0, ref = build(root, a.box, a.apix, a.n, a.mics, dev)
    j = jobs.new_job(prj, "Refine3D", {"particles": ex.id, "poses": j0.id},
                     dict(reference_map=ref, n_iter=a.iters, sym="C1"), "cap" if not a.no_cap else "nocap")
    gpu.reset_peak_memory_stats(dev)
    t0 = time.perf_counter()
    peaks = os.path.join(root, f"peaks_{'nocap' if a.no_cap else 'cap'}.json")

    def sample():                                    # peaks on disk every second: a run killed for memory leaves them
        import resource
        import threading
        while True:
            with open(peaks, "w") as f:
                json.dump(dict(peak_reserved_gb=round(torch.cuda.max_memory_reserved(dev) / 1e9, 2),
                               peak_allocated_gb=round(torch.cuda.max_memory_allocated(dev) / 1e9, 2),
                               host_maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
                               seconds=round(time.perf_counter() - t0, 1)), f)
            if threading.main_thread().is_alive() is False:
                return
            time.sleep(1.0)
    import threading
    threading.Thread(target=sample, daemon=True).start()
    err = None
    lines = []

    def log(m):
        lines.append(str(m))
        print(m, flush=True)
    try:
        jobs.registry()["Refine3D"].run(prj, prj.job(j.id), log=log)
    except Exception as e:                           # noqa: BLE001 - recorded
        err = f"{type(e).__name__}: {str(e)[:300]}"
    s = prj.summary_of(prj.job(j.id))
    row = dict(box=a.box, cap=not a.no_cap, vram_cap=os.environ.get("CELERIS_VRAM_GB"), n=a.n,
               peak_reserved_gb=round(torch.cuda.max_memory_reserved(dev) / 1e9, 2),
               peak_allocated_gb=round(torch.cuda.max_memory_allocated(dev) / 1e9, 2),
               host_maxrss_gb=round(__import__("resource").getrusage(__import__("resource").RUSAGE_SELF).ru_maxrss / 1e6, 2),
               seconds=round(time.perf_counter() - t0, 1), status=prj.job(j.id).status, error=err,
               resolution_a=s.get("resolution_a"), max_res_a=s.get("max_res_a"),
               memory_fallback=s.get("memory_fallback"),
               capped=[x for x in lines if "working box" in x and "instead of" in x][:1])
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
