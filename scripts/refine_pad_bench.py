# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""GPU memory and time of refine_particles per padding of the 3D spectra (abinitio.Volume pad 1 / 1.5 / 2), on
simulated particles at a given box: per iteration the peak GPU memory (CELERIS_PROFILE_3D=mem) and the section times,
and the whole run's wall time and map-to-truth FSC. No data needed; one JSON line per run to --out.

    python scripts/refine_pad_bench.py --box 384 --pads 1.5 --n 4000 --out pad_bench.jsonl   (one pad per process: the
    shell-index and other caches of an earlier run in the same process would count in the next one's peak)
    CELERIS_VRAM_GB=16 python scripts/refine_pad_bench.py --box 448 --pads auto ...   (what the automatic choice takes)

The particles: a map of ~3000 Gaussian atoms (1.2 px) in a sphere of 0.3 x the box, projected at random poses
(pad 2, gridding-corrected), CTF at 1.0 - 2.5 um, coloured noise at SNR ~0.2, apix 1.0 A; the refinement starts from
the true poses moved by ~2 deg and the map low-passed to 8 A, C1, three iterations (rescue off)."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("CELERIS_PROFILE_3D", "mem")
import torch  # noqa: E402

from celeris import abinitio as ab, gpu  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs, ft_resize, soft_circle  # noqa: E402


class Loaded:
    """What refine_particles reads of a loaded Classifier2D (tests/test_noise_start.py's _Loaded, on the GPU)."""

    def __init__(self, X, ctf_p, optics, b, box_a, diam, dev):
        self.dev, self.bmax, self.box_a = dev, b, box_a
        self.ctf_p, self.optics = ctf_p, optics
        self.p = SimpleNamespace(diameter_a=diam, image_mask_a=-1.0)
        self.radius_a = diam / 2
        self.devs = [dev]
        self.X = X

    def _fetch(self, idx, dev, b):
        return ft_resize(self.X[torch.as_tensor(idx, device=self.X.device)].to(dev), b)

    def _fetch_align(self, idx, dev, b):
        x = self._fetch(idx, dev, b)
        m = soft_circle(b, 1.5 * self.radius_a / (self.box_a / b), 0.05 * b, dev)
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * m, norm="forward")


def truth_map(b, dev, seed=3):
    g = torch.Generator(device="cpu").manual_seed(seed)
    n = 3000
    r = 0.3 * b * torch.rand(n, generator=g) ** (1 / 3)
    d = torch.randn(n, 3, generator=g)
    p = (d / d.norm(dim=1, keepdim=True) * r[:, None] + b // 2).round().long().clamp(0, b - 1)
    v = torch.zeros(b, b, b, device=dev)
    v[p[:, 0], p[:, 1], p[:, 2]] += 1.0
    k = ab.kgrid3(b, dev) if hasattr(ab, "kgrid3") else None
    if k is None:
        from celeris.maputil import kgrid3
        k = kgrid3(b, dev)
    s = 1.2                                        # Gaussian atoms of 1.2 px
    v = torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-2 * (math.pi * s * k / b) ** 2), s=v.shape)
    return v / v.std()


def simulate(b, n, dev, apix=1.0, seed=1):
    v = truth_map(b, dev)
    V = ab.Volume(b, dev, pad=2, grid_correct=True)
    V.set_real(v)
    g = torch.Generator(device="cpu").manual_seed(seed)
    A = ab.euler_to_matrix(torch.rand(n, generator=g) * 360, torch.rad2deg(torch.acos(1 - 2 * torch.rand(n, generator=g))),
                           torch.rand(n, generator=g) * 360).float()
    ctf_p = torch.zeros(n, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = 10000.0 + 15000.0 * torch.rand(n, generator=g)
    ctf_p[:, 5] = 1
    optics = Optics(300.0, 2.7, 0.1)
    fy, fx = freqs(b, dev)
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    col = torch.sqrt(1.0 / (1.0 + (k / (0.1 * b)) ** 2) + 0.05)
    X = torch.empty((n, b, b // 2 + 1), dtype=torch.complex64).pin_memory()      # host: the GPU holds the volumes
    for i in range(0, n, 32):
        sl = slice(i, min(n, i + 32))
        c = ctf_2d(ctf_p[sl].to(dev), optics, fy, fx, b * apix)
        s = V.project(A[sl].to(dev)) * c
        X[sl] = s.cpu()
    sd = float(torch.fft.irfft2(X[:64].to(dev), s=(b, b), norm="forward").std())
    gn = torch.Generator(device=dev).manual_seed(seed)
    for i in range(0, n, 32):
        sl = slice(i, min(n, i + 32))
        nz = torch.randn((sl.stop - sl.start, b, b), device=dev, generator=gn)
        nz = torch.fft.rfft2(nz, norm="forward") * col
        nz = nz / float(torch.fft.irfft2(nz, s=(b, b), norm="forward").std())
        X[sl] = (X[sl].to(dev) / sd + math.sqrt(1 / 0.2) * nz).cpu()
    del V
    gpu.empty_cache()
    return X, ctf_p, optics, A, v


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--box", type=int, required=True)
    ap.add_argument("--pads", default="1,1.5,2", help="comma list; 'auto' = refine_particles' own choice")
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = gpu.default()
    b = a.box
    X, ctf_p, optics, A, v = simulate(b, a.n, dev)
    clf = Loaded(X, ctf_p, optics, b, float(b), 0.65 * b, dev)
    g = torch.Generator(device="cpu").manual_seed(5)
    R = ab.euler_to_matrix(torch.randn(a.n, generator=g) * 1.2, torch.randn(a.n, generator=g) * 1.2,
                           torch.randn(a.n, generator=g) * 1.2).float()
    A0 = A @ R
    start = v.clone()
    k = ab.kgrid3(b, dev) if hasattr(ab, "kgrid3") else __import__("celeris.maputil", fromlist=["kgrid3"]).kgrid3(b, dev)
    start = torch.fft.irfftn(torch.fft.rfftn(start) * torch.exp(-0.5 * (k / (b / 8.0)) ** 2 * math.log(2) * 2),
                             s=start.shape)
    for p in a.pads.split(","):
        pad = None if p == "auto" else float(p)
        gpu.empty_cache()
        gpu.reset_peak_memory_stats(dev)
        torch.manual_seed(0)
        t0 = time.perf_counter()
        msgs = []
        maps, A1, t1, *_ = ab.refine_particles(clf, torch.arange(a.n), A0.clone(), torch.zeros(a.n, 2), [start],
                                                n_iter=a.iters, res_start=8.0, step_start=2.0, step_min=0.5, sym="C1",
                                                rescue_frac=0.0, pad=pad, log=msgs.append if not os.environ.get("BENCH_LOG") else print)
        wall = time.perf_counter() - t0
        prof = list(ab.refine_particles.last_profile)
        fb = list(ab.refine_particles.last_memory_fallback or ())
        m = maps[0].to(dev)
        f = ab.fsc_maps(m * ab.sphere_mask(b, 0.4 * b, 4, dev), v * ab.sphere_mask(b, 0.4 * b, 4, dev)).cpu()
        hi = slice(int(0.25 * b), int(0.45 * b))
        row = dict(box=b, pad=p, n=a.n, wall_s=round(wall, 1), vram_cap=os.environ.get("CELERIS_VRAM_GB"),
                   pad_used=[x.get("pad") for x in prof], peak_gb=[x.get("peak_gb") for x in prof],
                   iter_s=[round(sum(vv for kk, vv in x.items() if kk not in ("it", "peak_gb", "pad")
                                     and not str(kk).startswith("mem.") and isinstance(vv, (int, float))), 1)
                           for x in prof],
                   fallback=[(x.get("pad_before"), x.get("step")) for x in fb],
                   fsc_truth_hi=round(float(f[hi].mean()), 4), fsc_truth_mid=round(float(f[int(0.1 * b):int(0.25 * b)].mean()), 4),
                   angle_err_deg=round(float(torch.rad2deg(torch.acos(((torch.einsum("nij,nij->n", A1[:, 0].cpu().float()
                                                                                       if A1.dim() == 4 else A1.cpu().float(), A)
                                                                         - 1) / 2).clamp(-1, 1))).median()), 3))
        print(json.dumps(row), flush=True)
        with open(a.out, "a") as fo:
            fo.write(json.dumps(row) + "\n")
        del maps, A1, t1, m
        gpu.empty_cache()


if __name__ == "__main__":
    main()
