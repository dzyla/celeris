# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Speed and equivalence of TemplateMatch's search kernels (celeris/tm2d_search.py) between two checkouts: run this
script once with each checkout on PYTHONPATH (same GPU), then compare.

    python scripts/tm2d_kernel_bench.py speed   IMG.mrc TEMPLATE.mrc --ctf DU,DV,ANGLE --diameter 290.6 --n 20000 \
        --out speed.json [--prof prof.txt]        # exhaustive trials/s on the first n orientations + cascade stages
    python scripts/tm2d_kernel_bench.py run     IMG.mrc TEMPLATE.mrc --ctf ... --mode exhaustive|fast \
        [--angle-step 7.5 --psi-step 4.5] [--sieve-energy 0] --out run.npz   # one Search.run: maps + picks
    python scripts/tm2d_kernel_bench.py compare a.npz b.npz          # max |dz| of the maps, pick lists

The FFT grid is pinned to the smallest 2-3-5-7-smooth size per side (--pin-grid, default on for run) so both
checkouts correlate on the same grid; speed runs time fft_grid's own choice (printed).
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np


def _setup(a, **over):
    import torch
    from celeris import gpu, tm2d, tm2d_search
    from celeris.engine import Optics, cap_memory
    from celeris.maputil import read_mrc
    if getattr(a, "pin_grid", False):
        tm2d_search.fft_grid = lambda my, mx, dev: (tm2d_search.smooth_sizes(my)[0], tm2d_search.smooth_sizes(mx)[0])
    dev = gpu.default()
    cap_memory(dev)
    img, apix = read_mrc(a.image)
    img = np.asarray(img, np.float32)
    img = img[0] if img.ndim == 3 else img
    vol, vapix = read_mrc(a.template)
    kw = dict(mode=a.mode if hasattr(a, "mode") else "exhaustive", sym="C1", diameter_a=a.diameter)
    kw.update(over)
    s = tm2d.TemplateMatchSettings(**kw)
    opt = Optics(300.0, 2.7, 0.1)
    S = tm2d.Search(np.asarray(vol, np.float32), float(vapix), s, img.shape, float(apix), opt, a.diameter, dev)
    du, dv, ang = (float(v) for v in a.ctf.split(","))
    return torch, gpu, tm2d, tm2d_search, S, torch.as_tensor(img), float(apix), (du, dv, ang), dev


def cmd_speed(a):
    torch, gpu, tm2d, ts, S, img, apix, ctf, dev = _setup(a)
    wh = ts.whiten(img.to(dev), apix, S.wa, True)
    tm = ts.Templates(S.vol, wh.apix, S.s.res_a, S.optics, wh, S.s.bfactor)
    C = ts.ctf_rows(*ctf, S.dz)
    Ny, Nx = ts.fft_grid(*wh.image.shape, dev)
    rec = dict(gpu=torch.cuda.get_device_name(dev), torch=torch.__version__, image=wh.image.shape, grid=(Ny, Nx),
               box=S.b, planes=len(S.dz), orientations_total=len(S.A))
    ts.search_planes(wh, tm, S.A[:256], C, work=S.work)          # warm-up (kernels, plans)
    gpu.synchronize(dev)
    n = min(a.n, len(S.A))
    t0 = time.perf_counter()
    ts.search_planes(wh, tm, S.A[256:256 + n], C, work=S.work)
    gpu.synchronize(dev)
    dt = time.perf_counter() - t0
    rec.update(orientations=n, seconds=round(dt, 2), trials_per_s=round(n * len(S.dz) / dt, 1))
    print(json.dumps(rec), flush=True)
    if a.prof:
        from torch.profiler import ProfilerActivity, profile
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as p:
            ts.search_planes(wh, tm, S.A[:min(len(S.A), a.n // 4)], C, work=S.work)
            gpu.synchronize(dev)
        open(a.prof, "w").write(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=25, max_name_column_width=110))
    del wh, tm
    # the cascade (fast, defaults): one warm-up run, then timed runs
    _, _, _, _, S2, _, _, _, _ = _setup(a, mode="fast")
    S2.run(img, apix, *ctf)
    stages = []
    for _ in range(a.repeats):
        gpu.synchronize(dev)
        r = S2.run(img, apix, *ctf)
        stages.append({k: round(float(v), 2) for k, v in r["seconds"].items()})
    rec["cascade"] = stages
    rec["cascade_picks"] = int(len(r["z"]))
    print(json.dumps(rec), flush=True)
    json.dump(rec, open(a.out, "w"), indent=1, default=str)


def cmd_micro(a):
    """Per-plane time of product + C2R at several FFT sub-batch sizes (the reduction over 13 maps apart)."""
    import torch
    from celeris import cufft, tm2d_search as ts
    dev = torch.device("cuda")
    Ny = Nx = a.grid
    Nh = Nx // 2 + 1
    g = 13
    MRW = torch.randn((g, Ny, Nh), dtype=torch.complex64, device=dev)
    P = torch.randn((Ny, Nh), dtype=torch.complex64, device=dev)
    cc = torch.empty((g, Ny, Nx), device=dev)
    my = mx = a.grid - 8
    mxv = torch.full((my, mx), -1e30, device=dev)
    arg = torch.zeros((my, mx), dtype=torch.int32, device=dev)
    a1, a2 = torch.zeros_like(mxv), torch.zeros_like(mxv)
    inv = torch.ones(g, device=dev)

    def tm(f, n=30):
        f()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(n):
            f()
        torch.cuda.synchronize()
        return (time.perf_counter() - t0) / n * 1e3
    for FB in (1, 2, 3, 4, 7, 13):
        Xb = torch.empty((FB, Ny, Nh), dtype=torch.complex64, device=dev)

        def go():
            for k in range(0, g, FB):
                kb = min(FB, g - k)
                X = torch.mul(MRW[k:k + kb], P, out=Xb[:kb])
                cufft.c2r(X, Ny, Nx, out=cc[k:k + kb])

        def mul_only():
            for k in range(0, g, FB):
                kb = min(FB, g - k)
                torch.mul(MRW[k:k + kb], P, out=Xb[:kb])
        print(json.dumps(dict(grid=Ny, fft_batch=FB, product_c2r_ms=round(tm(go), 3), product_ms=round(tm(mul_only), 3))),
              flush=True)
    print(json.dumps(dict(reduce13_ms=round(tm(lambda: ts._reduce(cc, my, mx, mxv, arg, 0, a1, a2, scale=inv)), 3))))
    # one transform at a time (FB 1), the reduction every R planes; out of place (cc slots) or in place (X slots)
    for inplace in (0, 1):
        for R in (13, 7, 4, 2, 1):
            Xs = torch.empty((R, Ny, Nh), dtype=torch.complex64, device=dev)
            ccs = torch.empty((R, Ny, Nx), device=dev)

            def go2():
                for j in range(0, g, R):
                    nb = min(R, g - j)
                    for k in range(nb):
                        X = torch.mul(MRW[j + k], P, out=Xs[k])
                        if inplace:
                            cufft.c2r_inplace(Xs[k:k + 1], Ny, Nx)
                        else:
                            cufft.c2r(Xs[k:k + 1], Ny, Nx, out=ccs[k:k + 1])
                    c = torch.view_as_real(Xs[:nb]).view(nb, Ny, 2 * Nh)[..., :Nx] if inplace else ccs[:nb]
                    ts._reduce(c, my, mx, mxv, arg, j, a1, a2, scale=inv[:nb])
            print(json.dumps(dict(grid=Ny, inplace=inplace, reduce_every=R, total_ms=round(tm(go2), 3))), flush=True)


def cmd_run(a):
    over = {}
    if a.angle_step:
        over.update(angle_step=a.angle_step, psi_step=a.psi_step)
    if a.sieve_energy is not None:
        over.update(sieve_energy=a.sieve_energy)
    torch, gpu, tm2d, ts, S, img, apix, ctf, dev = _setup(a, **over)
    maps, calls = {}, {}

    def wrap(name):
        fn = getattr(tm2d, name)

        def w(*x, **k):
            st = fn(*x, **k)
            i = calls[name] = calls.get(name, -1) + 1
            for key in ("z", "max", "mean", "std", "arg", "z2", "max2", "arg2"):
                if key in st:
                    maps[f"{name}{i}_{key}"] = st[key].cpu().numpy()
            return st
        setattr(tm2d, name, w)
    for name in ("search_planes", "search_full", "search_svd"):
        wrap(name)
    if a.mode == "fast":                               # warm-up (Triton, plans): the timed run is the second
        S.run(img, apix, *ctf)
        maps.clear()
        calls.clear()
    gpu.synchronize(dev)
    t0 = time.perf_counter()
    r = S.run(img, apix, *ctf)
    dt = time.perf_counter() - t0
    out = {f"pick_{k}": np.asarray(r[k]) for k in ("xy_a", "z", "cc", "mean", "std", "rot", "tilt", "psi", "dz")}
    out.update({f"map_{k}": v for k, v in maps.items()})
    np.savez(a.out, seconds=dt, stage_s=json.dumps({k: float(v) for k, v in r["seconds"].items()}),
             threshold=r["threshold"], **out)
    print(json.dumps(dict(out=a.out, seconds=round(dt, 2), picks=int(len(r["z"])), threshold=float(r["threshold"]),
                          stages={k: round(float(v), 2) for k, v in r["seconds"].items()}, maps=list(maps))))


def cmd_compare(a):
    A, B = np.load(a.a), np.load(a.b)
    rep = {}
    for k in A.files:
        if not k.startswith("map_") or k not in B.files:
            continue
        x, y = A[k], B[k]
        if k.endswith("arg") or k.endswith("arg2"):
            rep[k] = dict(differ=int((x != y).sum()), of=int(x.size))
        else:
            d = np.abs(x.astype(np.float64) - y)
            rep[k] = dict(max_abs=float(d.max()), max_rel=float((d / np.maximum(np.abs(y), 1e-6)).max()))
    za, zb = A["pick_z"], B["pick_z"]
    pk = dict(n=(int(len(za)), int(len(zb))), threshold=(float(A["threshold"]), float(B["threshold"])))
    if len(za) == len(zb):
        pk.update(max_dz=float(np.abs(za - zb).max()) if len(za) else 0.0,
                  max_dxy_a=float(np.abs(A["pick_xy_a"] - B["pick_xy_a"]).max()) if len(za) else 0.0,
                  max_dangle=float(max(np.abs(A[f"pick_{q}"] - B[f"pick_{q}"]).max() for q in ("rot", "tilt", "psi")))
                  if len(za) else 0.0, max_ddefocus=float(np.abs(A["pick_dz"] - B["pick_dz"]).max()) if len(za) else 0.0)
    else:                                              # which picks are only in one list (nearest within 2 A)
        xa, xb = A["pick_xy_a"], B["pick_xy_a"]
        d = np.sqrt(((xa[:, None] - xb[None]) ** 2).sum(-1))
        only_a = np.flatnonzero(d.min(1) > 2.0)
        only_b = np.flatnonzero(d.min(0) > 2.0)
        pk.update(only_a=[(xa[i].round(1).tolist(), float(za[i])) for i in only_a],
                  only_b=[(xb[i].round(1).tolist(), float(zb[i])) for i in only_b])
    rep["picks"] = pk
    rep["seconds"] = (float(A["seconds"]), float(B["seconds"]))
    rep["stages"] = (json.loads(str(A["stage_s"])), json.loads(str(B["stage_s"])))
    print(json.dumps(rep, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("speed", "run"):
        p = sp.add_parser(name)
        p.add_argument("image")
        p.add_argument("template")
        p.add_argument("--ctf", required=True)
        p.add_argument("--diameter", type=float, required=True)
        p.add_argument("--out", required=True)
        if name == "speed":
            p.add_argument("--n", type=int, default=20000)
            p.add_argument("--prof", default="")
            p.add_argument("--repeats", type=int, default=2)
        else:
            p.add_argument("--mode", default="exhaustive")
            p.add_argument("--angle-step", type=float, default=0.0)
            p.add_argument("--psi-step", type=float, default=0.0)
            p.add_argument("--sieve-energy", type=float, default=None)
            p.add_argument("--pin-grid", type=int, default=1)
    p = sp.add_parser("micro")
    p.add_argument("--grid", type=int, default=1764)
    p = sp.add_parser("compare")
    p.add_argument("a")
    p.add_argument("b")
    a = ap.parse_args()
    dict(speed=cmd_speed, run=cmd_run, compare=cmd_compare, micro=cmd_micro)[a.cmd](a)


if __name__ == "__main__":
    main()
