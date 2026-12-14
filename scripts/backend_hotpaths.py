# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Timing of hot paths that scripts/device_benchmark.py does not cover, on any backend, on synthetic data:

    PYTHONPATH=. python scripts/backend_hotpaths.py --out hot_mi100.json            # all stages
    PYTHONPATH=. python scripts/backend_hotpaths.py --only tm fftsizes --out x.json

Stages (median of --repeats after one warm-up where a stage is a kernel; one timed run after a warm-up run otherwise):
  fftsizes   batched rfft2 + irfft2 of 64 images at every even 2-3-5-7-smooth box 192-512 and at the boxes Celeris
             picks most (engine / picking NICE sizes): the per-size time shows FFT sizes a backend handles slowly
  tm         tm2d.Search fast mode (the cascade) on a simulated 2048 x 2048 micrograph at 1.5 A/px with 169 copies (the test's spacing)
             of tests/test_tm2d.py's pseudo-atomic object; recall of the 169 is reported with the time
  refine     scripts/refine_speed.py synth's refinement: 4,000 particles, box 256, C1, 3 iterations, store gpu
             (time per iteration and the whole run)
  recon      abinitio.Volume(256) insertion of 4,000 spectra + solve (Reconstruct's back-projection)
Prints one JSON object (and writes --out).
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests"))

from celeris import gpu  # noqa: E402

STAGES = ("fftsizes", "tm", "refine", "recon")


def _sync(dev):
    if gpu.is_gpu(dev):
        gpu.synchronize(dev)


def _median(fn, dev, repeats):
    fn()
    _sync(dev)
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


def stage_fftsizes(dev, repeats):
    sizes = []
    for b in range(192, 514, 2):
        r = b
        for p in (2, 3, 5, 7):
            while r % p == 0:
                r //= p
        if r == 1:
            sizes.append(b)
    res = {}
    w = torch.randn(64, 256, 256, device=dev)          # clocks up first (an idle card answered 2.4 ms for anything)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < 3.0:
        torch.fft.rfft2(w)
        _sync(dev)
    del w
    for b in sizes:
        x = torch.randn(64, b, b, device=dev)

        def f():
            torch.fft.irfft2(torch.fft.rfft2(x), s=(b, b))
        res[str(b)] = round(_median(f, dev, max(repeats, 9)) * 1e3, 3)
        del x
    return dict(ms=res)


def stage_tm(dev, repeats):
    from test_tm2d import atoms_map, simulate
    from celeris import tm2d
    from celeris.abinitio import euler_to_matrix
    from celeris.engine import Optics
    from celeris.picking import match
    apix, H, W = 1.5, 2048, 2048
    vol = atoms_map()
    optics = Optics(300.0, 2.7, 0.07)
    rng = np.random.default_rng(3)
    xy = [(x, y) for y in range(90, 1990, 150) for x in range(90, 1990, 150)]
    n = len(xy)
    rot, psi = rng.uniform(-180, 180, n), rng.uniform(-180, 180, n)
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    A = euler_to_matrix(torch.tensor(rot), torch.tensor(tilt), torch.tensor(psi))
    dz = np.where(np.arange(n) % 2 == 0, -400.0, 400.0)
    df = 12000.0
    mic = simulate(vol, apix, A, xy, dz, H, W, optics, df, noise=0.4)
    s = tm2d.TemplateMatchSettings(res_a=5.0, angle_step=8.0, psi_step=8.0, defocus_range_a=400.0,
                                   defocus_step_a=400.0, mode="fast", sieve_res_a=6.0, sieve_step=10.0, sieve_z=3.0,
                                   diameter_a=60.0, template_box_a=80.0, min_dist_frac=1.5, site_radius=3,
                                   false_positives=1.0, prescreen_z=0.0)
    S = tm2d.Search(vol, apix, s, (H, W), apix, optics, 60.0, dev)
    S.run(mic, apix, df, df, 0.0)                    # warm-up: plans, grids (fft_grid), kernels
    ts = []
    for _ in range(max(3, repeats)):
        _sync(dev)
        t0 = time.perf_counter()
        r = S.run(mic, apix, df, df, 0.0)
        _sync(dev)
        ts.append(time.perf_counter() - t0)
    dt = float(np.median(ts))
    kept = r["z"] >= r["threshold"]
    _, mr = match(r["xy_a"][kept], np.array(xy, float) * apix, 5.0)
    return dict(seconds=round(dt, 3), recall=float(mr.mean()), picks=int(kept.sum()))


def stage_refine(dev, repeats):
    import refine_speed as rs
    from celeris import abinitio as ab
    a = argparse.Namespace(n=4000, copies=1, box=256, apix=1.2, diameter=200.0, sym="C1", iters=3, snr=0.05,
                           store="gpu", spill=os.environ.get("TMPDIR", "/tmp"), set="", arm=["base:"], out="")
    t0 = time.perf_counter()
    rs.run_synth(a)
    hist = ab.refine_particles.last_history
    return dict(seconds_with_setup=round(time.perf_counter() - t0, 2),
                iter_seconds=[h.get("seconds") for h in hist], res=float(ab.refine_particles.last_res_reported[0]))


def stage_recon(dev, repeats):
    from celeris.abinitio import Volume
    from celeris.dewedge import random_rotations
    b, n = 256, 4000
    A = torch.as_tensor(random_rotations(n, np.random.default_rng(0)), dtype=torch.float32, device=dev)
    ft = torch.randn(n, b, b // 2 + 1, dtype=torch.complex64, device=dev)
    w = torch.rand(n, b, b // 2 + 1, device=dev)

    def f():
        V = Volume(b, dev, pad=2)
        for i in range(0, n, 500):
            V.insert(ft[i:i + 500], w[i:i + 500], A[i:i + 500], b / 2)
        V.solve(1e-3)
        _ = V.ft
    return dict(seconds=round(_median(f, dev, max(1, repeats // 2)), 3))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--only", nargs="+", choices=STAGES)
    p.add_argument("--repeats", type=int, default=5)
    a = p.parse_args()
    dev = gpu.default()
    if gpu.is_gpu(dev):
        dev = gpu.device(0)
    out = dict(device=dev, name=gpu.name(0), vendor=gpu.vendor(), torch=torch.__version__,
               hip=getattr(torch.version, "hip", None), cuda=torch.version.cuda, host=platform.node(), stages={})
    for st in a.only or STAGES:
        try:
            out["stages"][st] = globals()[f"stage_{st}"](dev, a.repeats)
        except Exception as e:                       # noqa: BLE001 - a backend may lack an operation: recorded
            import traceback
            traceback.print_exc()
            out["stages"][st] = dict(error=f"{type(e).__name__}: {e}")
        print(st, json.dumps(out["stages"][st])[:400], flush=True)
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
