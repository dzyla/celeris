# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Measurements behind the speed ideas for the template-matching sieve (records/benchmarks/tm2d-audit.md, phase 2).

    python scripts/tm2d_speed_ideas.py svd META [--image STEM] [--step DEG]
        The sieve's templates (whitened, CTF at the micrograph's defocus, unit norm; tm2d.Search's A1 at the cascade's
        step): Gram matrix -> eigenvalues. Reports K for 90 / 95 / 98 / 99 / 99.5 % of the mean template energy (a
        template's correlation with white noise keeps sqrt(captured) of its signal, its z the same factor), the
        per-template captured share's 1st percentile at those K, and, for the in-plane family of single views,
        the angular-harmonic content (a steerable basis needs every harmonic up to the one holding the energy).
    python scripts/tm2d_speed_ideas.py fp16 META [--image STEM]
        The sieve's correlation in float16 vs float32 on one image: time per template and the z-map difference.
    python scripts/tm2d_speed_ideas.py svdsieve META [--image STEM] [--energy 0.98,0.95] [--n N]
        The cascade's sieve exact (search_full) and through the low-rank basis (search_svd, one run per energy):
        time, K, z / z2 differences inside the image, and the share of the exact sieve's sites found within 2 px.
Prints JSON lines.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tm2d_audit as au  # noqa: E402


def _search(a, mode="fast"):
    from dataclasses import replace
    from celeris import tm2d
    from celeris.engine import Optics
    meta = au.load_meta(a.meta)
    m = au.select(meta, a.image)[0]
    vol, vapix = au.read_map(meta["template"])
    s = au.settings_from(meta, [], meta["template"])
    s = replace(s, mode=mode, **({"sieve_step": a.step} if a.step else {}))
    img = au.image(m)
    dev = torch.device("cuda")
    S = tm2d.Search(vol, vapix, s, tuple(img.shape), m["apix"], Optics(**meta["optics"]), s.diameter_a, dev)
    return S, s, m, img, dev


def cmd_svd(a):
    from celeris import tm2d
    S, s, m, img, dev = _search(a)
    wh1 = tm2d.whiten(img.to(dev), m["apix"], S.wa1, s.dark)
    tm1 = tm2d.Templates(S.vol1, wh1.apix, s.sieve_res_a, S.optics, wh1, s.bfactor)
    C1 = tm1.ctf(tm2d.ctf_rows(m["du"], m["dv"], m["angle"], S.dz1))
    b = tm1.b
    A = S.A1
    n = len(A)
    G = torch.zeros((b * b, b * b), device=dev, dtype=torch.float64)
    t0 = time.time()
    for i in range(0, n, 2048):
        t = tm1.make(A[i:i + 2048], C1).reshape(-1, b * b)
        G += (t.T.double() @ t.double())
    tg = time.time() - t0
    ev, U = torch.linalg.eigh(G / n)
    ev, U = ev.flip(0), U.flip(1)
    cum = torch.cumsum(ev, 0) / ev.sum()
    out = dict(stem=m["stem"], templates=n, box=b, sieve_res_a=s.sieve_res_a, sieve_step=S.sieve_step,
               gram_s=round(tg, 1), dim=b * b)
    Ks = {}
    for f in (0.9, 0.95, 0.98, 0.99, 0.995):
        Ks[str(f)] = int(torch.searchsorted(cum, torch.tensor(f, device=dev, dtype=cum.dtype)).item()) + 1
    out["K_for_mean_energy"] = Ks
    # per-template captured share at those K (a sample of templates)
    g = torch.Generator().manual_seed(0)
    idx = torch.randperm(n, generator=g)[:4096].to(dev)
    t = tm1.make(A[idx], C1).reshape(-1, b * b).double()
    proj = t @ U
    cap = torch.cumsum(proj ** 2, 1)
    out["captured_p1_at_K"] = {k: round(float(torch.quantile(cap[:, K - 1].float(), 0.01)), 4) for k, K in Ks.items()}
    # in-plane families: angular harmonics of single views (the polar / steerable basis)
    rot, tilt = tm2d.asym_directions(S.sieve_step, s.sym)
    sel = torch.randperm(len(rot), generator=g)[:64]
    shares = []
    for j in sel.tolist():
        n_psi = 360
        psi = torch.arange(n_psi, dtype=torch.float32)
        from celeris.abinitio import euler_to_matrix
        Aj = euler_to_matrix(rot[j].repeat(n_psi), tilt[j].repeat(n_psi), psi).to(dev)
        tj = tm1.make(Aj, C1).reshape(n_psi, -1).double()
        # the family's spectrum over psi = the energy per angular harmonic (circulant: DFT along psi)
        Fp = torch.fft.fft(tj, dim=0)
        e = (Fp.abs() ** 2).sum(1)
        e = e / e.sum()
        hn = torch.minimum(torch.arange(n_psi), n_psi - torch.arange(n_psi)).to(dev)
        tot = torch.zeros(n_psi // 2 + 1, device=dev, dtype=torch.float64).index_add_(0, hn, e)
        shares.append(torch.cumsum(tot, 0).cpu().numpy())
    sh = np.mean(shares, 0)
    out["inplane_harmonics_for_energy"] = {str(f): int(np.searchsorted(sh, f)) for f in (0.9, 0.95, 0.98, 0.99)}
    out["inplane_templates_at_sieve_step"] = int(round(360 / S.sieve_step))
    out["eig_top"] = [round(float(v), 6) for v in ev[:5]]
    print(json.dumps(out))


def cmd_fp16(a):
    from celeris import tm2d
    S, s, m, img, dev = _search(a)
    wh1 = tm2d.whiten(img.to(dev), m["apix"], S.wa1, s.dark)
    tm1 = tm2d.Templates(S.vol1, wh1.apix, s.sieve_res_a, S.optics, wh1, s.bfactor)
    C1 = tm2d.ctf_rows(m["du"], m["dv"], m["angle"], S.dz1)
    A = S.A1[:20000]
    res = {}
    for name in ("fp32", "fp16"):
        torch.cuda.synchronize()
        t0 = time.time()
        if name == "fp32":
            st = tm2d.search_full(wh1, tm1, A, C1, work=S.work, second_deg=s.sieve_second_deg, gemm_fwd=True)
        else:
            st = search_full_half(wh1, tm1, A, C1, S.work)
        torch.cuda.synchronize()
        res[name] = (time.time() - t0, st)
    d = (res["fp16"][1]["max"] - res["fp32"][1]["max"]).abs()
    z32 = res["fp32"][1]["z"]
    z16 = (res["fp16"][1]["max"] - res["fp32"][1]["mean"]) / res["fp32"][1]["std"]
    print(json.dumps(dict(stem=m["stem"], templates=len(A), us_per_template_fp32=round(res["fp32"][0] / len(A) * 1e6, 1),
                          us_per_template_fp16=round(res["fp16"][0] / len(A) * 1e6, 1),
                          max_abs_diff_cc=float(d.max()), z_abs_diff_p99=float(torch.quantile((z16 - z32).abs().flatten()[::97], 0.99)),
                          z_abs_diff_max=float((z16 - z32).abs().max()))))


def cmd_svdsieve(a):
    """The cascade's sieve exact (search_full) and through the low-rank basis (search_svd) on one image: time, K,
    z-map difference inside the image, and the sites both give."""
    from celeris import tm2d
    S, s, m, img, dev = _search(a)
    wh1 = tm2d.whiten(img.to(dev), m["apix"], S.wa1, s.dark)
    tm1 = tm2d.Templates(S.vol1, wh1.apix, s.sieve_res_a, S.optics, wh1, s.bfactor)
    C1 = tm2d.ctf_rows(m["du"], m["dv"], m["angle"], S.dz1)
    A = S.A1[:a.n] if a.n else S.A1
    out = dict(stem=m["stem"], orientations=len(A))
    x0, x1, y0, y1 = wh1.inside
    res = {}
    for name in ["full"] + [f"svd{e}" for e in a.energy.split(",")]:
        torch.cuda.synchronize()
        t0 = time.time()
        info = {}
        if name == "full":
            st = tm2d.search_full(wh1, tm1, A, C1, work=S.work, second_deg=s.sieve_second_deg, gemm_fwd=True)
        else:
            st = tm2d.search_svd(wh1, tm1, A, C1, work=S.work, second_deg=s.sieve_second_deg,
                                 energy=float(name[3:]), info=info)
        torch.cuda.synchronize()
        dt = time.time() - t0
        res[name] = st
        row = dict(name=name, seconds=round(dt, 2), peak_gb=round(torch.cuda.max_memory_allocated() / 1e9, 2), **info)
        torch.cuda.reset_peak_memory_stats()
        if name != "full":
            ref = res["full"]
            for key in ("z", "z2"):
                d = (st[key] - ref[key])[y0:y1, x0:x1]
                row[key + "_diff"] = dict(mean=round(float(d.mean()), 4), sd=round(float(d.std()), 4),
                                          p1=round(float(torch.quantile(d.flatten()[::37], 0.01)), 3),
                                          p99=round(float(torch.quantile(d.flatten()[::37], 0.99)), 3))
            hi = ref["z"][y0:y1, x0:x1] >= 6
            r = (st["z"] / ref["z"])[y0:y1, x0:x1][hi]
            row["z_ratio_at_z6"] = round(float(r.median()), 4) if len(r) else None
            row["arg_same"] = round(float((st["arg"] == ref["arg"])[y0:y1, x0:x1].float().mean()), 4)
            q = (st["std"] / ref["std"])[y0:y1, x0:x1].flatten()[::37]
            row["std_ratio"] = [round(float(torch.quantile(q, v)), 4) for v in (0.01, 0.5, 0.99)]
            q = ((st["mean"] - ref["mean"]) / ref["std"])[y0:y1, x0:x1].flatten()[::37]
            row["mean_diff_sd"] = [round(float(torch.quantile(q, v)), 4) for v in (0.01, 0.5, 0.99)]
        # sites as the cascade takes them
        Q = tm2d.quaternions(S.A1.cpu()).to(dev)
        R = 0.2 * S.diameter_a / wh1.apix
        yx = [tm2d.orient_peaks(st[zk], Q[st[ak].long()], R, s.site_alpha_deg, s.site_z, wh1.inside)
              for zk, ak in (("z", "arg"), ("z2", "arg2"))]
        row["sites"] = [len(v) for v in yx]
        res[name + "_sites"] = np.concatenate(yx)
        if name != "full":
            from scipy.spatial import cKDTree
            ref_s = res["full_sites"]
            d, _ = cKDTree(res[name + "_sites"]).query(ref_s, distance_upper_bound=2.5)
            row["full_sites_within_2px"] = round(float(np.isfinite(d).mean()), 4)
        print(json.dumps(row), flush=True)
        if name != "full":
            del res[name]
    print(json.dumps(out))


def search_full_half(wh, tm, A, ctf_p, work):
    """The sieve's maximum with half-precision transforms on a power-of-two grid (cuFFT's half transforms need one)."""
    from celeris import tm2d
    m = wh.image
    dev = m.device
    my, mx = m.shape
    b = tm.b
    c = b // 2
    Ny, Nx = 1 << (my - 1).bit_length(), 1 << (mx - 1).bit_length()
    mp = torch.zeros((Ny, Nx), device=dev)
    mp[:my, :mx] = m
    M = torch.fft.rfft2(mp)
    ky = torch.fft.fftfreq(Ny, device=dev)[:, None]
    kx = torch.fft.rfftfreq(Nx, device=dev)[None, :]
    MR = (M * (torch.exp(-2j * math.pi * (ky * c + kx * c)) / (Ny * Nx))).to(torch.complex32)
    C = tm.ctf(ctf_p)
    mxv = torch.full((my, mx), -1e30, device=dev)
    B = 32
    for i in range(0, len(A), 512):
        t = tm.make(A[i:i + 512], C).reshape(-1, b, b)
        for j in range(0, len(t), B):
            tp = torch.zeros((len(t[j:j + B]), Ny, Nx), device=dev, dtype=torch.float16)
            tp[:, :b, :b] = t[j:j + B].half()
            T = torch.fft.rfft2(tp).conj_physical_().mul_(MR)
            cc = torch.fft.irfft2(T, s=(Ny, Nx), norm="forward")
            torch.maximum(mxv, cc[:, :my, :mx].amax(0).float(), out=mxv)
            del T, cc, tp
    return dict(max=mxv)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    for name in ("svd", "fp16", "svdsieve"):
        p = sp.add_parser(name)
        p.add_argument("meta")
        p.add_argument("--image", default="105")
        p.add_argument("--step", type=float, default=0.0)
        p.add_argument("--energy", default="0.98")
        p.add_argument("--n", type=int, default=0)
    a = ap.parse_args(argv)
    return {"svd": cmd_svd, "fp16": cmd_fp16, "svdsieve": cmd_svdsieve}[a.cmd](a) or 0


if __name__ == "__main__":
    sys.exit(main())
