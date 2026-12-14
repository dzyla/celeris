# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Preferred orientation on synthetic sets with a known truth: what reweighting, thinning, an orientation prior,
POCS and anisotropic sharpening do to the map against the truth (docs/preferred-orientation.md has the numbers).

Sets (box 64 at 3 A, 4 defocus groups, the particle of tests/test_rebalance.py, true poses known):
    pref  - 80 % of the particles within 12 deg of the z view, the rest uniform (RebalanceViews' test set)
    cone  - views only within 60 deg of +-z: a real missing cone of half-angle 30 deg about z in Fourier space
    unif  - uniform views

    python scripts/preferred_orientation_eval.py recon ROOT pref [--noise 2] [--n 6000]
        Reconstruct at the true poses: all particles, RebalanceViews (60th / 85th percentile cap) and random subsets of
        the same size; the experimental settings: Reconstruct reweight 0.5 / 1, POCS (cone found from the halves, 50 /
        200 iterations; and a 35 deg cone, the Sharpen default) and Sharpen anisotropic (plain vs anisotropic at B -100
        / -300)
    python scripts/preferred_orientation_eval.py refine ROOT pref base: at1:anti_trap=1 rb:rebalance=0.5 ...
        Refine3D from the truth map alone (low-passed to 30 A, global search): pose error vs the truth (share > 10 deg,
        median; dominant views vs the rest) and FSC to the truth per arm (experimental Refine3D anti_trap / rebalance)

Every number is against the truth: FSC (0.5 crossing, mean in 20-8 A), real-space cc and least-squares NMSE in a
sphere, directional FSC to the truth (cones within 30 deg of z vs the rest); and what the job would report from its
half maps (corrected masked FSC 0.143, cFAR). One JSON line per arm. ROOT is replaced.
"""
import argparse
import json
import os
import shutil
import time

import numpy as np
import torch

from celeris import gpu, jobs
from celeris import abinitio as ab
from celeris.engine import TWO_PI, Optics, ctf_2d, freqs
from celeris.maputil import read_mrc, write_mrc

BOX, APIX = 64, 3.0
DEFOCUS = (10000.0, 15000.0, 20000.0, 25000.0)
Q = lambda *a, **k: None  # noqa: E731


def obj(b, n=40, seed=3):
    rng = np.random.default_rng(seed)
    c = torch.arange(b, dtype=torch.float32) - b // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    v = torch.zeros(b, b, b)
    k = 0
    while k < n:
        p = rng.uniform(-17, 17, 3)
        if np.linalg.norm(p) > 17:
            continue
        s, a = rng.uniform(1.2, 2.2), rng.uniform(0.6, 1.2)
        v += a * torch.exp(-((x - p[0]) ** 2 + (y - p[1]) ** 2 + (z - p[2]) ** 2) / (2 * s * s))
        k += 1
    return v


def views(kind, N, g, top=0.8, cone_deg=60.0):
    if kind == "pref":
        t_ = torch.rand(N, generator=g) < top
        ct = torch.where(t_, 1 - torch.rand(N, generator=g) * (1 - np.cos(np.radians(12))),
                         torch.rand(N, generator=g) * 2 - 1)
    elif kind == "cone":
        c0 = np.cos(np.radians(cone_deg))
        ct = 1 - torch.rand(N, generator=g) * (1 - c0)
        ct = ct * torch.where(torch.rand(N, generator=g) < 0.5, 1.0, -1.0)
        t_ = torch.ones(N, dtype=torch.bool)
    else:
        ct = torch.rand(N, generator=g) * 2 - 1
        t_ = torch.zeros(N, dtype=torch.bool)
    return torch.rad2deg(torch.arccos(ct.clamp(-1, 1))), t_


def build(root, kind="pref", N=6000, noise=2.0, seed=7, top=0.8, cone_deg=60.0):
    """A project at root with an Extract job (images) and a Refine3D job 'truth' (true poses, the truth map)."""
    from celeris import pipeline as pl
    from celeris import preprocess as pp
    from celeris.project import Project
    dev = gpu.default()
    g = torch.Generator().manual_seed(seed)
    truth = obj(BOX)
    V = ab.Volume(BOX, dev)
    V.set_real(truth.to(dev))
    tilt, top_ = views(kind, N, g, top, cone_deg)
    rot, psi = torch.rand(N, generator=g) * 360 - 180, torch.rand(N, generator=g) * 360 - 180
    A = ab.euler_to_matrix(rot, tilt, psi)
    t = (torch.rand(N, 2, generator=g) - 0.5) * 6.0
    mic = torch.arange(N) % len(DEFOCUS)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = ctf_p[:, 1] = torch.tensor(DEFOCUS)[mic]
    ctf_p[:, 4], ctf_p[:, 5] = 150.0, 1
    fy, fx = freqs(BOX, dev)
    ph = TWO_PI / (BOX * APIX)
    xs = []
    for i in range(0, N, 1000):
        sl = slice(i, i + 1000)
        c = ctf_2d(ctf_p[sl].to(dev), Optics(300.0, 2.7, 0.1), fy, fx, BOX * APIX)
        e = torch.exp(-1j * ph * (fx[None, None, :] * t[sl, 0, None, None].to(dev) + fy[None, :, None] * t[sl, 1, None, None].to(dev)))
        xs.append(torch.fft.irfft2(V.project(A[sl].to(dev)) * c * e, s=(BOX, BOX), norm="forward").cpu())
    x = torch.cat(xs)
    x = x / float(x.std())
    x = (x + noise * torch.randn(x.shape, generator=g)).numpy()
    tmp = root
    prj = Project(os.path.join(tmp, "prj"))
    movies = []
    for i in range(len(DEFOCUS)):
        f = os.path.join(tmp, "raw", f"mov_{i:03d}.tif")
        os.makedirs(os.path.dirname(f), exist_ok=True)
        with open(f, "wb") as fh:
            fh.write(np.random.default_rng(i).bytes(4096))
        movies.append(f)
    imp = prj.import_movies(movies)
    mc = pl.motion_job(prj, imp, pl.MotionSettings(apix=APIX / 2, bin=2, dose_total=40, figures="none"))
    mids = list(prj.movies()["id"])
    for i, mid in enumerate(mids):
        prj.add_micrograph(mc, mid, mc.per_movie("Micrographs", prj.movie(mid), ".mrc"), APIX, (8192, 8192),
                           pp.CTFFit(DEFOCUS[i], DEFOCUS[i], 0.0, 6.0, 1.0, {}))
    prj.set_status(mc, "finished", {})
    ex = prj.new_job("Extract", dict(micrographs=mc.id, box=BOX, out_apix=APIX, box_a_used=BOX * APIX, particle_a=140.0,
                                     dark=True), [mc], "sim")
    uid = np.zeros(N, np.int64)
    for i, mid in enumerate(mids):
        sel = np.flatnonzero(mic.numpy() == i)
        k = np.arange(len(sel))
        xy = np.stack([300.0 + 200.0 * (k % 40), 300.0 + 200.0 * (k // 40)], 1)
        uid[sel] = prj.add_particles(ex, mid, xy, x[sel], APIX, columns=dict(score=np.ones(len(sel))))
    prj.consolidate(ex)
    prj.set_status(ex, "finished", dict(particles=N, box=BOX))
    half = (torch.randperm(N, generator=g) % 2).numpy()
    rr, tt, pp_ = (v.numpy() for v in ab.matrix_to_euler(A))
    tj = prj.new_job("Refine3D", dict(particles=ex.id, sym="C1"), [ex], "truth")
    prj.table(tj, "particles").write(dict(uid=uid, rot=rr, tilt=tt, psi=pp_, shift_x_a=t[:, 0].numpy(),
                                          shift_y_a=t[:, 1].numpy(), half=half.astype(np.uint8),
                                          fit=np.ones(N, np.float32), used=np.ones(N, bool)), mic.numpy() + mids[0])
    ab._save_mrc(tj.out("map_nomask.mrc"), truth, APIX)
    ab._save_mrc(tj.out("map.mrc"), truth, APIX)
    prj.set_status(tj, "finished", dict(resolution_a=8.0, sym="C1"))
    np.savez(os.path.join(tmp, "truth.npz"), uid=uid, A=A.numpy(), t=t.numpy(), half=half, top=top_.numpy(),
             truth=truth.numpy())
    return dict(prj=prj, ex=ex, truth=tj, uid=uid, half=half, top=top_.numpy(), A=A.numpy(), vol=truth.numpy())


def sphere(b=BOX, r=26.0, edge=4.0):
    c = np.arange(b) - b // 2
    z, y, x = np.meshgrid(c, c, c, indexing="ij")
    d = np.sqrt(x * x + y * y + z * z)
    return np.clip(0.5 * (1 + np.cos(np.pi * np.clip((d - r) / edge, 0, 1))), 0, 1).astype(np.float32)


def fsc(a, b, mask=None):
    a = np.asarray(a, np.float64) * (1 if mask is None else mask)
    b = np.asarray(b, np.float64) * (1 if mask is None else mask)
    A, B = np.fft.rfftn(a), np.fft.rfftn(b)
    n = a.shape[0]
    kz = np.fft.fftfreq(n) * n
    kx = np.arange(n // 2 + 1)
    r = np.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx[None, None, :] ** 2)
    s = np.round(r).astype(int).ravel()
    nsh = n // 2 + 1
    ok = s < nsh
    c = np.bincount(s[ok], (A * B.conj()).real.ravel()[ok], nsh)
    p1 = np.bincount(s[ok], (np.abs(A) ** 2).ravel()[ok], nsh)
    p2 = np.bincount(s[ok], (np.abs(B) ** 2).ravel()[ok], nsh)
    return c / np.sqrt(p1 * p2 + 1e-30)


def cc(a, b, mask):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    w = mask > 0.5
    x, y = a[w] - a[w].mean(), b[w] - b[w].mean()
    return float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))


def nmse(a, b, mask):
    """least-squares scaled residual / truth power in the mask (a = map, b = truth)."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    w = mask > 0.5
    x, y = a[w] - a[w].mean(), b[w] - b[w].mean()
    s = (x * y).sum() / (x * x).sum()
    return float(((s * x - y) ** 2).sum() / (y * y).sum())


def cfar_number(d):
    """The directional FSC's cFAR to 3 digits, None when it was not measured (the FSC of most cones is too noisy: the
    job reports no cFAR then either)."""
    c = (d or {}).get("cfar")
    return None if c is None else round(float(c), 3)


def dfsc_truth(m, truth, mask, axis=(0, 0, 1), cone=30.0):
    """Directional FSC of a map against the truth (no mask correction: the truth has no noise). Returns the per-cone
    numbers at 0.5, and the mean FSC to 2/3 Nyquist in cones within `cone` deg of axis vs the rest."""
    from celeris.diagnostics import directional_fsc_3d
    d = directional_fsc_3d(m, truth, APIX, mask=mask, thresholds=(0.5, 0.143), correct=False, device=None)
    u = d["directions"]
    ax = np.asarray(axis, float) / np.linalg.norm(axis)
    near = np.abs(u @ ax) >= np.cos(np.radians(cone))
    kmax = int(d["shells"] * 2 / 3)
    area = d["fsc"][:, 1:kmax].mean(1)
    r5 = d["res_a"][0.5]
    return dict(cone_mean=float(area[near].mean()), other_mean=float(area[~near].mean()),
                worst05=float(r5.max()), best05=float(r5.min()), median05=float(np.median(r5)),
                cone_res05=float(np.median(r5[near])), cfar_truth=cfar_number(d))


def mean_band(f, lo_a, hi_a, box_a=BOX * APIX):
    k = np.arange(len(f))
    s = k / box_a
    sel = (s >= 1 / lo_a) & (s <= 1 / hi_a)
    return float(np.mean(f[sel]))


def res_at(f, thr, box_a=BOX * APIX):
    from celeris.maputil import fsc_crossing
    return float(box_a / max(fsc_crossing(np.asarray(f, float), thr), 1e-3))


def jdump(x):
    def cv(o):
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)
    return json.dumps(x, default=cv)


def _halves_numbers(tag, h1, h2, mask, truth, s=None, **extra):
    from celeris.abinitio import corrected_masked_fsc
    from celeris.diagnostics import directional_fsc_3d
    dev = gpu.default()
    sph = sphere()
    avg = 0.5 * (h1 + h2)
    f = fsc(avg, truth, sph)
    d = dfsc_truth(avg, truth, sph)
    fc = corrected_masked_fsc(*(torch.as_tensor(x, device=dev) for x in (h1, h2, mask))).cpu().numpy()
    dh = directional_fsc_3d(h1, h2, APIX, mask=mask)
    out = dict(arm=tag, truth_fsc05_a=round(res_at(f, 0.5), 2), truth_mean_20_8=round(mean_band(f, 20, 8), 4),
               cc_truth=round(cc(avg, truth, sph), 4), nmse=round(nmse(avg, truth, sph), 4),
               dtruth_cone_mean=round(d["cone_mean"], 4), dtruth_other_mean=round(d["other_mean"], 4),
               halves_res0143=round(res_at(fc, 0.143), 2), halves_cfar=cfar_number(dh), **extra)
    if s is not None:
        out.update(job_res=s.get("resolution_a"), job_cfar=(s.get("directional_fsc") or {}).get("cfar"))
    print(jdump(out), flush=True)


def recon(args):
    from celeris import rebalance as rb
    from celeris.reconstruct import ReconstructSettings, run_reconstruct
    from celeris.sharpen import SharpenSettings, postprocess
    S = build(args.root, args.kind, N=args.n, noise=args.noise)
    prj, tj, truth = S["prj"], S["truth"], S["vol"]

    def rec(particles, **st):
        j = jobs.new_job(prj, "Reconstruct", {"particles": particles, "compare": tj.id}, dict(sharpen=False, seed=1, **st))
        run_reconstruct(prj, j, log=Q)
        h1, h2, _ = jobs.refinement_halves(j)
        return prj.summary_of(j), h1, h2, read_mrc(j.find("mask.mrc"))[0]

    s0, h1, h2, m0 = rec(tj.id)
    _halves_numbers("all", h1, h2, m0, truth, s0)
    if hasattr(ReconstructSettings, "reweight"):
        for gam in (0.5, 1.0):
            s_, a1, a2, mm = rec(tj.id, reweight=True, reweight_gamma=gam)
            _halves_numbers(f"reweight_{gam}", a1, a2, mm, truth, s_)
    for pct in (60.0, 85.0):
        jr = jobs.new_job(prj, "RebalanceViews", {"particles": tj.id}, dict(cap="percentile", cap_percentile=pct))
        rb.run_rebalance(prj, jr, log=Q)
        sel = prj.job(prj.summary_of(jr)["select_id"])
        kept = np.asarray(prj.selected_uids(sel))
        s_, a1, a2, mm = rec(sel.id)
        _halves_numbers(f"rebalance_p{pct:g} ({len(kept)})", a1, a2, mm, truth, s_)
        rs = prj.select(tj, np.random.default_rng(5).choice(S["uid"], len(kept), replace=False), label=f"random_{len(kept)}")
        s_, a1, a2, mm = rec(rs.id)
        _halves_numbers(f"random ({len(kept)})", a1, a2, mm, truth, s_)
    if hasattr(rb, "pocs_inpaint_halves"):
        r_plain = postprocess(h1, h2, np.clip(m0, 0, 1), APIX, SharpenSettings())
        for iters, cone in ((50, 0.0), (200, 0.0), (50, 35.0)):
            try:
                r1, r2, info = rb.pocs_inpaint_halves(h1, h2, np.clip(m0, 0, 1), APIX, sym="C1", iters=iters,
                                                      cone_angle_deg=cone)
            except ValueError as e:
                print(jdump(dict(arm=f"pocs it{iters} cone {cone:g}", refused=str(e))), flush=True)
                continue
            rp = postprocess(r1, r2, np.clip(m0, 0, 1), APIX, SharpenSettings())
            _halves_numbers(f"pocs it{iters} cone {cone:g}", r1, r2, m0, truth, cone_found=info["cone"],
                            replaced=info["replaced"], reported_res=f'{r_plain["resolution_a"]:.2f} -> {rp["resolution_a"]:.2f}')
    if hasattr(SharpenSettings, "anisotropic"):
        sph = sphere()
        for b in (-100.0, -300.0):
            for aniso in (False, True):
                shp = np.asarray(postprocess(h1, h2, np.clip(m0, 0, 1), APIX,
                                             SharpenSettings(b_factor=b, anisotropic=aniso))["sharp"])
                print(jdump(dict(arm=f"sharpen B {b:g} anisotropic={aniso}", cc_truth=round(cc(shp, truth, sph), 4),
                                 nmse=round(nmse(shp, truth, sph), 4))), flush=True)


def refine(args):
    S = build(args.root, args.kind, N=args.n, noise=args.noise)
    prj, ex, truth = S["prj"], S["ex"], S["vol"]
    path = os.path.join(args.root, "truth.mrc")
    write_mrc(path, truth, APIX)
    order = np.argsort(S["uid"])
    sph = sphere()
    for arm in args.arms:
        name, _, kv = arm.partition(":")
        st = dict(sym="C1", diameter_a=140.0, reference_map=path, sharpen=False)
        for item in filter(None, kv.split(",")):
            k, v = item.split("=")
            t_ = type(getattr(jobs.Refine3DSettings(), k))
            st[k] = v if t_ is str else t_(float(v))          # (a string setting, e.g. regulariser=sampling, as given)
        t0 = time.perf_counter()
        r = jobs.refine3d_job(prj, ex, None, None, jobs.Refine3DSettings(**st), label=name)
        sm = jobs.run_refine3d(prj, r, log=Q)
        t = prj.table(prj.job(r.id), "particles").read()
        row = order[np.searchsorted(S["uid"][order], t["uid"])]
        A_est = ab.euler_to_matrix(*(torch.as_tensor(np.asarray(t[k], np.float32)) for k in ("rot", "tilt", "psi"))).numpy()
        R = np.einsum("nij,nkj->nik", A_est, S["A"][row])
        e = np.degrees(np.arccos(np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        top = S["top"][row]
        h1, h2, _ = jobs.refinement_halves(prj.job(r.id))
        avg = 0.5 * (h1 + h2)
        f = fsc(avg, truth, sph)
        print(jdump(dict(arm=name, settings=kv, seconds=round(time.perf_counter() - t0), particles=len(e),
                         err_gt10=round(float((e > 10).mean()), 4), err_gt10_top=round(float((e[top] > 10).mean()), 4),
                         err_gt10_rest=round(float((e[~top] > 10).mean()), 4) if (~top).any() else None,
                         err_median=round(float(np.median(e)), 2), truth_mean_20_8=round(mean_band(f, 20, 8), 4),
                         cc_truth=round(cc(avg, truth, sph), 4), res_a=sm.get("resolution_a"),
                         cfar=(sm.get("directional_fsc") or {}).get("cfar"))), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("recon", "refine"))
    ap.add_argument("root")
    ap.add_argument("kind", choices=("pref", "cone", "unif"))
    ap.add_argument("arms", nargs="*", default=["base:"])
    ap.add_argument("--noise", type=float, default=2.0)
    ap.add_argument("--n", type=int, default=6000)
    a = ap.parse_args()
    shutil.rmtree(a.root, ignore_errors=True)
    os.makedirs(a.root)
    (recon if a.mode == "recon" else refine)(a)
