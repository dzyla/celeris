# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Timing of the same synthetic work on any backend (CUDA, MPS, XPU, CPU), each stage with its known answer.

    PYTHONPATH=. python scripts/device_benchmark.py --out bench_cuda.json
    CELERIS_DEVICE=mps PYTHONPATH=. python scripts/device_benchmark.py --out bench_mps.json
    CELERIS_DEVICE=cpu PYTHONPATH=. python scripts/device_benchmark.py --out bench_cpu.json --skip abinitio
    python scripts/device_benchmark.py --table bench_*.json          # one table of several runs

Kernels (median of --repeats after one warm-up; data made on the device first):
  fft2      rfft2 + irfft2 of 2048 images of 128^2 (float32)
  gemm      complex64 matmul (4096 x 1024) @ (1024 x 2048)
  fft3      rfftn + irfftn of a 256^3 volume
  project   abinitio.Volume(128).project at 2000 orientations
  insert    Volume(128).insert of 2000 spectra (trilinear back-projection)
  solve     Volume(128).solve after the insertion
Stages (one run each, after loading; the answer is checked):
  class2d   12,000 synthetic particles (three shapes, scripts/class2d_benchmark.synthetic), K 20, 15 iterations, the
            second of two runs (cold_s: the first):
            purity and in-plane angle consistency
  abinitio  tests/test_abinitio.py's object, 4,000 particles at 64 px: Session classify (K 12) + abinitio, the GPU
            ledger off (a slot held by another program's job was timed as the stage before);
            orientation consistency with the truth (either hand)
  motion    a 40-frame 2048^2 movie of a textured image drifting 24 A along a curve, Poisson noise:
            preprocess.motion_correct with 5 x 5 patches, the second of two runs; rms error of the frame shifts
  ctf       a 2048^2 micrograph with a known 1.8 um defocus, 2000 A astigmatism: preprocess.estimate_ctf; defocus error
Each stage that raises is recorded with its error and the run goes on (a backend may lack an operation).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import platform
import sys
import tempfile
import time
import traceback

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from celeris import gpu  # noqa: E402

STAGES = ("fft2", "gemm", "fft3", "project", "insert", "solve", "class2d", "abinitio", "motion", "ctf")


def _sync(dev):
    if gpu.is_gpu(dev):
        gpu.synchronize(dev)


def _timed(fn, dev, repeats):
    fn()
    _sync(dev)
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        _sync(dev)
        out.append(time.perf_counter() - t0)
    return float(np.median(out))


def k_fft2(dev, r):
    x = torch.randn(2048, 128, 128, device=dev)
    return dict(seconds=_timed(lambda: torch.fft.irfft2(torch.fft.rfft2(x), s=(128, 128)), dev, r))


def k_gemm(dev, r):
    a = torch.randn(4096, 1024, dtype=torch.complex64, device=dev)
    b = torch.randn(1024, 2048, dtype=torch.complex64, device=dev)
    s = _timed(lambda: a @ b, dev, r)
    return dict(seconds=s, gflops=8 * 4096 * 1024 * 2048 / s / 1e9)


def k_fft3(dev, r):
    x = torch.randn(256, 256, 256, device=dev)
    return dict(seconds=_timed(lambda: torch.fft.irfftn(torch.fft.rfftn(x), s=x.shape), dev, r))


def _object(b):
    from tests.test_abinitio import BLOBS, _volume
    return _volume([(x * b / 64, y * b / 64, z * b / 64, s * b / 64, a) for x, y, z, s, a in BLOBS], b)


def _poses(n, seed=4):
    from celeris import abinitio as ab
    g = torch.Generator().manual_seed(seed)
    rot, psi = torch.rand(n, generator=g) * 360 - 180, torch.rand(n, generator=g) * 360 - 180
    tilt = torch.rad2deg(torch.arccos(torch.rand(n, generator=g) * 2 - 1))
    return ab.euler_to_matrix(rot, tilt, psi)


def k_project(dev, r):
    from celeris import abinitio as ab
    V = ab.Volume(128, dev)
    V.set_real(_object(128).to(dev))
    A = _poses(2000).to(dev)
    return dict(seconds=_timed(lambda: V.project(A), dev, r))


def _insert_setup(dev):
    from celeris import abinitio as ab
    V = ab.Volume(128, dev)
    V.set_real(_object(128).to(dev))
    A = _poses(2000).to(dev)
    x = V.project(A)
    return ab, A, x


def k_insert(dev, r):
    ab, A, x = _insert_setup(dev)
    w = torch.ones(x.shape, device=dev)

    def go():
        W = ab.Volume(128, dev)
        W.insert(x, w, A, 64.0)
        W._finish()
    return dict(seconds=_timed(go, dev, r))


def k_solve(dev, r):
    ab, A, x = _insert_setup(dev)
    w = torch.ones(x.shape, device=dev)
    ref = _object(128).to(dev)

    def go():
        W = ab.Volume(128, dev)
        W.insert(x, w, A, 64.0)
        W.solve(0.02)
        return W
    s = _timed(go, dev, max(1, r // 2))
    W = go()
    m = W.real().float().flatten().cpu()
    t = ref.flatten().cpu()
    cc = float(torch.corrcoef(torch.stack([m, t]))[0, 1])
    return dict(seconds=s, note="insert + solve", cc_truth=cc)


def s_class2d(dev, r):
    from scripts.class2d_benchmark import recovery, synthetic
    from celeris.engine import Classifier2D, Params
    src, labels, angles = synthetic(12000)
    prm = Params(n_classes=20, diameter_a=200, max_res_a=12, n_iter=15, n_full_iter=3, hard_pose=True, polarity=1)
    t0 = time.perf_counter()
    clf = Classifier2D(src, prm, devices=(dev,), log=lambda *a: None)
    clf._wait_loaded(clf.N)
    load = time.perf_counter() - t0
    cold = None
    for _ in range(2):                           # the first run pays the FFT / GEMM libraries' start: timed apart
        torch.manual_seed(0)
        _sync(dev)
        t0 = time.perf_counter()
        clf.run(seed=0)
        _sync(dev)
        cold = time.perf_counter() - t0 if cold is None else cold
    out = dict(seconds=time.perf_counter() - t0, cold_s=cold, load_s=load)
    out.update(recovery(clf, labels, angles))
    return out


def s_abinitio(dev, r):
    import mrcfile
    from celeris import abinitio as ab
    from celeris.session import Session
    from tests.test_abinitio import APIX, BOX, N, NOISE, _consistency
    g = torch.Generator().manual_seed(4)
    V = ab.Volume(BOX, dev)
    V.set_real(_object(BOX).to(dev))
    A = _poses(N)
    img = torch.fft.irfft2(V.project(A.to(dev)), s=(BOX, BOX), norm="forward").cpu()
    img = img / img.std() + NOISE * torch.randn(img.shape, generator=g)
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, "particles.mrcs")
        with mrcfile.new(path) as m:
            m.set_data(img.numpy().astype(np.float32))
            m.voxel_size = APIX
        s = Session(os.path.join(tmp, "work"), log=lambda *a: None)
        from celeris import gpulock
        os.environ.setdefault("CELERIS_GPU_LOCKS", "off")   # timed work, not a wait for another program's GPU slot
        gpulock._ledgers.clear() if hasattr(gpulock, "_ledgers") else None
        t0 = time.perf_counter()
        s.load(path, diameter=200, max_res=12, gpus="0")
        s.classify("k12", K=12, n_iter=15)
        t2d = time.perf_counter() - t0
        s.abinitio("k12_3d", "k12", n_starts=4, sgd_iter=12, n_iter=6, check_starts=2, drop_frac=0.0)
        total = time.perf_counter() - t0
        pz = np.load(os.path.join(s.workdir, "k12_3d", "poses.npz"))
    A_est = ab.euler_to_matrix(torch.tensor(pz["rot"]), torch.tensor(pz["tilt"]), torch.tensor(pz["psi"]))
    return dict(seconds=total, class2d_s=t2d, consistency=_consistency(A_est, A[torch.as_tensor(pz["idx"])]))


def _texture(n, rng):
    """A micrograph-like image: blobs of several sizes, smooth."""
    ft = np.fft.rfft2(rng.standard_normal((n, n)))
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.rfftfreq(n)[None]
    k = np.sqrt(ky ** 2 + kx ** 2)
    return np.fft.irfft2(ft * np.exp(-(k / 0.08) ** 2) / (k + 0.01), s=(n, n))


def s_motion(dev, r):
    from celeris import preprocess as pp
    rng = np.random.default_rng(3)
    n, F, apix = 2048, 40, 1.0
    img = _texture(n, rng)
    img = (img - img.min()) / (img.max() - img.min())
    t = np.linspace(0, 1, F)
    drift = np.stack([18 * t + 4 * np.sin(3 * t), 12 * t ** 2 - 6 * t], 1)    # (F, 2) x, y in A
    ft = np.fft.rfft2(img)
    ky = np.fft.fftfreq(n)[:, None]
    kx = np.fft.rfftfreq(n)[None]
    frames = np.empty((F, n, n), np.float32)
    for f in range(F):
        sh = np.exp(-2j * np.pi * (kx * drift[f, 0] / apix + ky * drift[f, 1] / apix))
        mean = np.clip(np.fft.irfft2(ft * sh, s=(n, n)), 0, None) * 2.0 + 0.5
        frames[f] = rng.poisson(mean)
    cold = None
    for _ in range(2):                           # the second run is timed (the first pays the FFT plans' start)
        t0 = time.perf_counter()
        mic = pp.motion_correct(frames, None, apix, 1.0, patches=5, device=dev)
        _sync(dev)
        s = time.perf_counter() - t0
        cold = s if cold is None else cold
    est = np.asarray(mic.shifts, float)
    tru = drift - drift.mean(0)
    est = est - est.mean(0)
    err = min(float(np.sqrt(((est - sg * tru) ** 2).sum(1).mean())) for sg in (1, -1))
    return dict(seconds=s, cold_s=cold, shift_rms_err_a=err, drift_a=float(np.abs(tru).max()))


def s_ctf(dev, r):
    from celeris import preprocess as pp
    from celeris.engine import Optics, ctf_2d, freqs
    rng = np.random.default_rng(5)
    n, apix = 2048, 1.0
    opt = Optics(300, 2.7, 0.1)
    du, dv, ang = 19000.0, 17000.0, 30.0
    ctf = torch.tensor([[du, dv, ang, 0.0, 0.0, 1.0]])
    fy, fx = freqs(n, "cpu")
    c = ctf_2d(ctf, opt, fy, fx, n * apix)[0]
    ft = torch.fft.rfft2(torch.as_tensor(_texture(n, rng), dtype=torch.float32))
    ft = ft / ft.abs().mean() + torch.fft.rfft2(torch.randn(n, n)) / n          # a white part too: rings to Nyquist
    mic = torch.fft.irfft2(ft * c, s=(n, n))
    mic = mic / mic.std() + 2.0 * torch.randn(n, n, generator=torch.Generator().manual_seed(1))
    cold = None
    for _ in range(2):
        t0 = time.perf_counter()
        fit = pp.estimate_ctf(mic.to(dev), apix, opt)
        _sync(dev)
        s = time.perf_counter() - t0
        cold = s if cold is None else cold
    mean = (fit.defocus_u + fit.defocus_v) / 2
    return dict(seconds=s, cold_s=cold, defocus_err_a=float(abs(mean - (du + dv) / 2)),
                astig_err_a=float(abs(abs(fit.defocus_u - fit.defocus_v) - (du - dv))))


FNS = dict(fft2=k_fft2, gemm=k_gemm, fft3=k_fft3, project=k_project, insert=k_insert, solve=k_solve,
           class2d=s_class2d, abinitio=s_abinitio, motion=s_motion, ctf=s_ctf)


def machine():
    out = dict(host=platform.node(), platform=platform.platform(), python=platform.python_version(),
               torch=torch.__version__, backend=gpu.kind(), device_name=gpu.name(0), threads=torch.get_num_threads())
    try:
        if sys.platform == "darwin":
            import subprocess
            out["cpu"] = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
        else:
            out["cpu"] = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
    except Exception:
        pass
    return out


def table(paths):
    runs = [json.load(open(p)) for p in paths]
    head = ["stage"] + [f"{r['machine']['host'][:14]} {r['machine']['backend']}" for r in runs]
    print(" | ".join(f"{h:>22}" for h in head))
    for st in STAGES:
        row = [st]
        for r in runs:
            v = r["stages"].get(st)
            if v is None:
                row.append("-")
            elif "error" in v:
                row.append("error")
            else:
                q = {k: v[k] for k in v if k not in ("seconds", "note", "load_s", "class2d_s", "drift_a", "gflops",
                                                     "cold_s", "wall_s")}
                qs = ",".join(f"{x:.3g}" for x in q.values() if isinstance(x, (int, float)) and x is not None)
                row.append(f"{v['seconds']:.3f}s" + (f" ({qs})" if qs else ""))
        print(" | ".join(f"{c:>22}" for c in row))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out")
    p.add_argument("--only", nargs="+", choices=STAGES)
    p.add_argument("--skip", nargs="+", choices=STAGES, default=[])
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--table", nargs="+", help="print a table of these result files and exit")
    a = p.parse_args()
    if a.table:
        return table(a.table)
    dev = gpu.default()
    if gpu.is_gpu(dev):
        dev = gpu.device(0)
    res = dict(machine=machine(), stages={})
    print(json.dumps(res["machine"]), flush=True)
    for st in a.only or STAGES:
        if st in a.skip:
            continue
        t0 = time.perf_counter()
        try:
            res["stages"][st] = FNS[st](dev, a.repeats)
        except Exception as e:                       # noqa: BLE001 - recorded: a backend may lack an operation
            res["stages"][st] = dict(error=f"{type(e).__name__}: {e}"[:400],
                                     where=traceback.format_exc().strip().splitlines()[-3:])
        res["stages"][st]["wall_s"] = time.perf_counter() - t0
        print(st, json.dumps(res["stages"][st]), flush=True)
        if gpu.is_gpu(dev):
            gpu.empty_cache()
    if a.out:
        with open(a.out, "w") as f:
            json.dump(res, f, indent=2)


if __name__ == "__main__":
    main()
