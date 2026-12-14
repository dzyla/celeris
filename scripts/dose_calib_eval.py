# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dose-split calibration study, stage 1 and 2 drivers (the functions are celeris/dosecalib.py's, an experimental module nothing imports).

Data: a synthetic set from scripts/dose_calib_sim.py (particlesA / particlesB = odd / even frame sums, truth known), or a
real set cut by scripts/dose_calib_cut.py (spectraA / spectraB .npy and particles.npz with CTF, micrograph, half and the
refinement's poses).

    refine       RefineX (Refine3D ref_denmod as scripts/uncert_align_eval.Loop) on exposure A only from a perturbed
                 start (synthetic); saves the state (poses, half maps, FSC, resolution) as state.pt
    refine_real  the same on a real set from dose_calib_cut.py, from its refinement's poses moved by --start-err deg
    stage1       at that state: candidate poses around each particle, every score term (dosecalib.score_candidates),
                 the arms fitted on one micrograph set of each half and evaluated on the other (two folds), the held-out
                 prediction of exposure B (log sum_theta q^A p(y^B | theta, M^A)), pose errors (synthetic); --misspec
                 fake puts a false blob into the density-modified references only; --frozen adds one frozen iteration
                 (each arm's argmax poses, or its posterior for soft, maps from ALL frames A + B, FSC with the truth or
                 saved half maps for mapmodel); writes --out (default stage1.json) and its _poses.pt
    audit        A / B independence: per-shell coherence of the two exposures' residuals (model subtracted at the
                 state's poses) inside and outside a disc around the particle, a control with another particle's B;
                 writes audit.json
    stage2       oracle check of the posterior-averaged operator (synthetic): writes stage2.json
    mapmodel     map-model FSC / CC_mask of the saved frozen-iteration half maps (real) against a docked model

    python scripts/dose_calib_eval.py refine --sim SIM --work WORK [--iters 8 --start-err 3]
    python scripts/dose_calib_eval.py stage1 --sim SIM --work WORK --step 1 --n-out 4 --n-in 4 --shift 0.5 --n-shift 2 \
        --frozen --out s1fo.json
    python scripts/dose_calib_eval.py refine_real --real REAL --work WORK --iters 8 --steps 1,1,0.75,0.75,0.5,0.5,0.5,0.5 \
        --start-err 1.5 --sym D2 --res-start 3.5
    python scripts/dose_calib_eval.py stage1 --real REAL --work WORK --sym D2 --step 0.25 --n-out 4 --n-in 4 --shift 0.25 \
        --n-shift 2 --batch 4 --frozen --out s1fo.json
    python scripts/dose_calib_eval.py mapmodel --real REAL --work WORK --model MODEL.cif --flip
    python scripts/dose_calib_eval.py audit --real REAL --work WORK --radius-a 100
    python scripts/dose_calib_eval.py stage2 --sim SIM --work WORK --n 3000 --step 1 --n-out 7 --n-in 7 --top-m 256 --batch 8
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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from celeris import abinitio as ab, gpu  # noqa: E402
from celeris import dosecalib as dc  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs  # noqa: E402
from celeris.validation import align_shell  # noqa: E402


def log(*a):
    print(*a, flush=True)


# --------------------------------------------------------------------------- data
def load_sim(sim: str, dev):
    import mrcfile
    from celeris.star import read_star
    info = json.load(open(os.path.join(sim, "info.json")))
    tr = dict(np.load(os.path.join(sim, "truth.npz")))
    mp = dict(np.load(os.path.join(sim, "maps.npz")))
    X = {}
    for k in "AB":
        with mrcfile.mmap(os.path.join(sim, f"particles{k}.mrcs"), permissive=True) as m:
            d = m.data
            n = d.shape[0]
            out = None
            for i in range(0, n, 2000):
                s = torch.fft.rfft2(torch.as_tensor(np.array(d[i:i + 2000]), device=dev).float(), norm="forward")
                if out is None:
                    out = torch.empty((n,) + s.shape[1:], dtype=torch.complex64, device=dev)
                out[i:i + len(s)] = s
        X[k] = out
    st = read_star(os.path.join(sim, "particles.star"))
    df = st["particles"] if isinstance(st, dict) else st
    N = len(df)
    ctf_p = torch.zeros(N, 6)
    ctf_p[:, 0] = torch.as_tensor(df["rlnDefocusU"].to_numpy(float))
    ctf_p[:, 1] = torch.as_tensor(df["rlnDefocusV"].to_numpy(float))
    ctf_p[:, 2] = torch.as_tensor(df["rlnDefocusAngle"].to_numpy(float))
    ctf_p[:, 5] = 1.0
    box_a = info["box"] * info["apix"]
    ex = dc.Exposures(X, ctf_p, Optics(300.0, 2.7, 0.07), box_a)
    return ex, tr, mp, info


def load_real(path: str, dev):
    """A set cut by dose_calib_cut.py: spectraA.npy / spectraB.npy (complex64 (N, b, b//2+1)), particles.npz (ctf_p,
    mic, half, A, t, kv, cs, q0, box_a, apix, ...), maps.npz (half1, half2, mask, model map: map_model, ...)."""
    meta = dict(np.load(os.path.join(path, "particles.npz"), allow_pickle=True))
    X = {k: torch.as_tensor(np.load(os.path.join(path, f"spectra{k}.npy"), mmap_mode="r")[:]).to(dev) for k in "AB"}
    ex = dc.Exposures(X, torch.as_tensor(meta["ctf_p"]).float(), Optics(float(meta["kv"]), float(meta["cs"]),
                                                                          float(meta["q0"])), float(meta["box_a"]),
                      align_radius_px=float(meta.get("align_radius_px", 0.0)))
    mp = dict(np.load(os.path.join(path, "maps.npz")))
    return ex, meta, mp


def scale_to(view, idx, A, t, vol_map, box_a, lo_a=15.0, n=2000):
    """Global scale of view's signal against the map vol_map at poses (A, t): the mean shell gain below lo_a."""
    b = view.bmax
    V = ab.Volume(b, view.dev, pad=2, grid_correct=True)
    V.set_real(vol_map)
    sel = idx[:n]
    _, g = dc.shell_gain(view, sel, A[:n], t[:n], V, box_a / lo_a)
    k0 = int(box_a / lo_a)
    return float(g[2:k0 + 1].mean())


def mic_folds(mic: np.ndarray, seed: int = 5):
    """Micrograph set (0 / 1) of every particle: the micrographs split at random into two halves."""
    u = np.unique(mic)
    perm = np.random.default_rng(seed).permutation(len(u))
    lab = dict(zip(u.tolist(), (perm % 2).tolist()))
    return np.array([lab[m] for m in mic.tolist()])


def make_loop(ex, idx, half, A, t, start, mask, n_iter, sym="C1", res_start=15.0):
    from uncert_align_eval import Loop
    return Loop(ex.view("A"), idx, half, A, t, start, mask, dict(denmod=1, sym=sym), n_iter, res_start=res_start)


def halves_from_state(st, dev, b):
    out = []
    for h in (0, 1):
        v = ab.Volume(b, dev, pad=2, grid_correct=True)
        v.set_real(torch.as_tensor(st["maps"][h], device=dev))
        out.append(v)
    return out


# --------------------------------------------------------------------------- refine
def cmd_refine(a):
    from celeris.cli import _hold_gpus
    from uncert_align_eval import envelope_mask, start_poses
    _hold_gpus([0], 1)
    dev = gpu.default()
    os.makedirs(a.work, exist_ok=True)
    ex, tr, mp, info = load_sim(a.sim, dev)
    N, b, box_a = ex.N, ex.b, ex.box_a
    idx = torch.arange(N)
    half = torch.as_tensor(np.random.default_rng(a.seed).permutation(N) % 2)
    A0, t0 = start_poses(tr, np.arange(N), a.start_err, a.shift_err, a.seed)
    mask = envelope_mask(mp, dev)
    truth = torch.as_tensor(mp["truth"], device=dev)
    At = torch.as_tensor(tr["A"]).float()
    tt = torch.as_tensor(tr["t"]).float()
    sc = scale_to(ex.view("A"), idx, At, tt, truth, box_a)
    from uncert_align_eval import lowpass_real
    start = lowpass_real(truth * sc, box_a / b, a.start_res)
    log(f"[refine] {a.sim}: {N} particles, box {b}, exposure A scale vs truth {sc:.3f}")
    L = make_loop(ex, idx, half, A0, t0, start, mask, a.iters)
    L.run(At)
    e = dc.angle_deg(L.A.cpu(), At)
    st = dict(A=L.A.cpu(), t=L.t.cpu(), half=half, fsc=L.fsc.cpu(), res=L.res, sigma2=L.sigma2.cpu(),
              maps=[m.cpu() for m in L.maps], scale_A=sc, history=L.history, seconds=L.seconds)
    torch.save(st, os.path.join(a.work, "state.pt"))
    log(json.dumps(dict(res=round(L.res, 3), err_med=round(float(e.median()), 3), err_mean=round(float(e.mean()), 3),
                        seconds=round(L.seconds, 1))))


def cmd_refine_real(a):
    """A-only RefineX iterations from the refinement's poses (so the state's poses and references hold no B exposure
    beyond the start), at fine steps."""
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    dev = gpu.default()
    os.makedirs(a.work, exist_ok=True)
    ex, meta, mp = load_real(a.real, dev)
    N = ex.N
    idx = torch.arange(N)
    half = torch.as_tensor(np.asarray(meta["half"]).astype(np.int64))
    mask = torch.as_tensor(mp["mask"], device=dev)
    if set(np.unique(half.numpy()).tolist()) == {1, 2}:
        half = half - 1
    A0 = torch.as_tensor(meta["A"]).float()
    t0 = torch.as_tensor(meta["t"]).float()
    A_s, t_s = A0, t0
    if a.start_err > 0:
        # the job's poses (fitted to all frames) moved by |N(0, start_err)| deg about random axes and N(0, shift_err) A,
        # so that the poses the A-only loop ends at are found again by exposure A
        g = torch.Generator().manual_seed(2000 + a.seed)
        ax = torch.randn(N, 3, generator=g)
        ax = ax / ax.norm(dim=1, keepdim=True)
        ang = torch.deg2rad(torch.randn(N, generator=g).abs() * a.start_err)
        K_ = torch.zeros(N, 3, 3)
        K_[:, 0, 1], K_[:, 0, 2], K_[:, 1, 2] = -ax[:, 2], ax[:, 1], -ax[:, 0]
        K_ = K_ - K_.transpose(1, 2)
        Rp = torch.eye(3)[None] + torch.sin(ang)[:, None, None] * K_ + (1 - torch.cos(ang))[:, None, None] * K_ @ K_
        A_s = Rp @ A0
        t_s = t0 + torch.randn(N, 2, generator=g) * a.shift_err
    L = make_loop(ex, idx, half, A_s, t_s, None, mask, a.iters, sym=a.sym, res_start=a.res_start)
    L.steps = [float(x) for x in a.steps.split(",")]
    L.run()
    moved = dc.angle_deg(L.A.cpu(), A0)
    st = dict(A=L.A.cpu(), t=L.t.cpu(), half=half, fsc=L.fsc.cpu(), res=L.res, sigma2=L.sigma2.cpu(),
              maps=[m.cpu() for m in L.maps], history=L.history, seconds=L.seconds, sym=a.sym)
    torch.save(st, os.path.join(a.work, "state.pt"))
    log(json.dumps(dict(res=round(L.res, 3), moved_from_start_med=round(float(moved.median()), 3),
                        seconds=round(L.seconds, 1))))


def cmd_audit(a):
    """Per-shell coherence of the A and B residuals (each exposure minus its gain-scaled model at the state's poses,
    the model = the state's merged half maps) inside a disc of the particle radius and outside it (to the box's
    inscribed circle), against a control pairing each A with the B of another particle of the same micrograph."""
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    dev = gpu.default()
    if a.real:
        ex, meta, mp = load_real(a.real, dev)
        mic = np.asarray(meta["mic"])
        r_in_a = float(a.radius_a)
    else:
        ex, tr, mp, info = load_sim(a.sim, dev)
        mic = tr["mic"]
        r_in_a = float(a.radius_a)
    st = torch.load(os.path.join(a.work, "state.pt"))
    b, box_a = ex.b, ex.box_a
    apix = box_a / b
    V = ab.Volume(b, dev, pad=2, grid_correct=True)
    V.set_real(0.5 * (torch.as_tensor(st["maps"][0], device=dev) + torch.as_tensor(st["maps"][1], device=dev)))
    V.projection_layout()
    N = ex.N
    sel = torch.arange(N)
    rng = np.random.default_rng(3)
    # control partner: another particle of the same micrograph
    partner = np.arange(N)
    for m in np.unique(mic):
        ii = np.nonzero(mic == m)[0]
        partner[ii] = np.roll(rng.permutation(ii), 1) if len(ii) > 1 else ii
    kmax = b / 2 - 1
    vA, vB = ex.view("A"), ex.view("B")
    gA, gA_s = dc.shell_gain(vA, sel, st["A"], st["t"], V, kmax)
    gB, gB_s = dc.shell_gain(vB, sel, st["A"], st["t"], V, kmax)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    shell = torch.round(kr).long()
    hw = torch.where(fx == 0, 1.0, 2.0)[None, :].expand(b, -1)
    yy = (torch.arange(b, device=dev) - b // 2).float()
    rr = torch.sqrt(yy[:, None] ** 2 + yy[None, :] ** 2) * apix
    soft = 3 * apix
    inside = torch.clamp((r_in_a + soft - rr) / (2 * soft), 0, 1)
    edge = torch.clamp((0.5 * b * apix - 2 * soft - rr) / (2 * soft), 0, 1)
    outside = (1 - inside) * edge
    ph = 2 * math.pi / box_a
    nS = int(kr.max()) + 2
    acc = {k: torch.zeros(nS, device=dev, dtype=torch.float64) for k in
           ("in_AB", "in_AA", "in_BB", "out_AB", "out_AA", "out_BB", "ctl_AB", "ctl_BB", "sig_AB", "sig_AA", "sig_BB")}

    def resid(view, g, j):
        x = view._fetch(j, dev, b)
        c = ctf_2d(view.ctf_p[j].to(dev), view.optics, fy, fx, box_a)
        tt = st["t"][j].to(dev)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        m = g * c * e * V.project(st["A"][j].to(dev))
        return x, x - m

    def add(key, X, Y):
        acc[key].index_add_(0, shell.reshape(-1), (hw * (X * Y.conj()).real).sum(0).reshape(-1).double())

    def region(x, w):
        return torch.fft.rfft2(torch.fft.irfft2(x, s=(b, b), norm="forward") * w, norm="forward")
    for p0 in range(0, N, 128):
        j = sel[p0:p0 + 128]
        jp = torch.as_tensor(partner[j.numpy()])
        xA, rA = resid(vA, gA, j)
        xB, rB = resid(vB, gB, j)
        _, rBp = resid(vB, gB, jp)
        for nm, w in (("in", inside), ("out", outside)):
            RA, RB = region(rA, w), region(rB, w)
            add(f"{nm}_AB", RA, RB)
            add(f"{nm}_AA", RA, RA)
            add(f"{nm}_BB", RB, RB)
            if nm == "out":
                RBp = region(rBp, w)
                add("ctl_AB", RA, RBp)
                add("ctl_BB", RBp, RBp)
        SA, SB = region(xA, inside), region(xB, inside)
        add("sig_AB", SA, SB)
        add("sig_AA", SA, SA)
        add("sig_BB", SB, SB)
    coh = {}
    for nm, (ab_, aa, bb) in dict(inside=("in_AB", "in_AA", "in_BB"), outside=("out_AB", "out_AA", "out_BB"),
                                  control=("ctl_AB", "out_AA", "ctl_BB"),
                                  signal_inside=("sig_AB", "sig_AA", "sig_BB")).items():
        coh[nm] = (acc[ab_] / torch.sqrt(acc[aa] * acc[bb]).clamp_min(1e-30)).cpu().numpy()
    bands = [(40, 20), (20, 8), (8, 5), (5, 4), (4, 3.4), (3.4, 2 * apix * 1.02)]
    out = dict(n=N, radius_a=r_in_a, box_a=box_a, apix=apix, bands={})
    for lo, hi in bands:
        k0, k1 = int(math.ceil(box_a / lo)), min(int(math.floor(box_a / hi)), b // 2 - 1)
        if k1 < k0:
            continue
        out["bands"][f"{lo:g}-{hi:.2f}"] = {nm: round(float(np.mean(v[k0:k1 + 1])), 5) for nm, v in coh.items()}
    # the estimator's noise floor: the control's sd over shells in the band, per band
    out["curves"] = {nm: [round(float(x), 5) for x in v[:b // 2]] for nm, v in coh.items()}
    rat = (gB_s / gA_s).cpu().numpy()
    out["gain_B_over_A"] = {}
    for lo, hi in bands:
        k0, k1 = int(math.ceil(box_a / lo)), min(int(math.floor(box_a / hi)), b // 2 - 1)
        if k1 >= k0:
            out["gain_B_over_A"][f"{lo:g}-{hi:.2f}"] = round(float(np.mean(rat[k0:k1 + 1])), 4)
    json.dump(out, open(os.path.join(a.work, a.out or "audit.json"), "w"), indent=1)
    log(json.dumps(out["bands"]))


# --------------------------------------------------------------------------- references at a state
def region_masks(mask, b, apix, dev, edge_px=2.0):
    """Three soft regions that sum to 1: inner (radius below the mask's median radius), outer x < 0, outer x >= 0."""
    r = (torch.arange(b, device=dev, dtype=torch.float32) - b // 2)
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    rr = torch.sqrt(x * x + y * y + z * z)
    w = mask / mask.sum()
    rs = rr.flatten()[torch.argsort(rr.flatten())]
    cw = torch.cumsum(w.flatten()[torch.argsort(rr.flatten())], 0)
    r0 = float(rs[torch.searchsorted(cw, torch.tensor(0.5, device=dev))])
    inner = torch.clamp((r0 + edge_px - rr) / (2 * edge_px), 0, 1)
    inner = 0.5 - 0.5 * torch.cos(math.pi * inner)
    ux = 0.5 - 0.5 * torch.cos(math.pi * torch.clamp((x + edge_px) / (2 * edge_px), 0, 1))
    return [inner, (1 - inner) * (1 - ux), (1 - inner) * ux], r0 * apix


def build_refs(ex, st, mask, misspec=None, mp=None, sym="C1"):
    """raw (FSC-weighted, masked) and density-modified half references at the state, per half; region deltas."""
    dev, b, box_a = ex.dev, ex.b, ex.box_a
    idx = torch.arange(ex.N)
    L = make_loop(ex, idx, st["half"], st["A"], st["t"], None, mask, 1, sym=sym)
    L.fsc = st["fsc"].to(dev)
    L.res = float(st["res"])
    k_al = align_shell(box_a, L.res, b)
    halves = halves_from_state(st, dev, b)
    dm, w_dm = L._refs_from(halves, k_al, 8)
    raw = [L._ref(halves[h], L.fsc, k_al) for h in (0, 1)]
    if misspec == "fake":
        # a false blob in the density-modified references only (what a prior could invent): at the fake site, with
        # the core's mean density in the references' units
        fake = torch.as_tensor(mp["fake"], device=dev)
        core = torch.as_tensor(mp["core"], device=dev)
        for h in (0, 1):
            m_ = dm[h].real()
            s_ = float((m_ * core).sum() / (core * core).sum())
            v = ab.Volume(b, dev, pad=2, grid_correct=True)
            v.set_real(m_ + 1.0 * s_ * fake)
            dm[h] = v.projection_layout()
    regs, r0 = region_masks(mask, b, box_a / b, dev)
    regions = [dc.region_deltas(raw[h], dm[h], regs) for h in (0, 1)]
    return dict(raw=raw, dm=dm, regions=regions, k_al=k_al, loop=L, r0_a=r0)


def fold_refs(ex, st, mask, folds, k_al, sym="C1"):
    """Judge maps without the judged particles' own images: per micrograph fold f, both halves reconstructed from the
    A exposures of fold f's particles only (FSC-weighted, masked as the raw references). out[f][h]."""
    out = []
    for f in (0, 1):
        sub = np.nonzero(folds == f)[0]
        st_h = st["half"][torch.as_tensor(sub)]
        L = make_loop(ex, torch.as_tensor(sub), st_h, st["A"][sub], st["t"][sub], None, mask, 1, sym=sym)
        L.res = float(st["res"])
        hv, _ = L.backproject(final=True)
        L.solve(hv)
        L.measure(hv)
        out.append([L._ref(hv[h], L.fsc, k_al) for h in (0, 1)])
        del hv, L
    return out


def park(vols, where):
    """Move Volumes' spectra to the host (where = "cpu") or back to the GPU: the references of the half not being scored
    wait on the host (14 volumes of box 288 at pad 2 are 21 GB)."""
    for v in vols:
        if v is not None and v.ft is not None:
            v.ft = v.ft.to("cpu" if where == "cpu" else v.dev)
    if where == "cpu":
        gpu.empty_cache()


def band_set(box_a, k_al, b, dev):
    if k_al > box_a / 6 + 3:
        edges = [1.0, box_a / 12, box_a / 6, k_al]
    else:
        edges = [1.0, k_al / 3, 2 * k_al / 3, k_al]
    ms, _ = dc.band_masks(b, k_al, edges, dev)
    return ms, edges


# --------------------------------------------------------------------------- frozen iteration
def backproject_soft(view, idx, half, A_k, t_k, w_k, sym="C1", kmax=None):
    """Both half reconstructions (solved, real) of view's particles idx, each inserted at its candidates A_k (n, M, 3, 3),
    t_k (n, M, 2) with weights w_k (n, M) (one-hot: hard poses); the regulariser as uncert_align_eval.Loop's solve."""
    b, dev, box_a = view.bmax, view.dev, view.box_a
    fy, fx = freqs(b, dev)
    ph = 2 * math.pi / box_a
    kmax = kmax or (b / 2 - 1)
    ops = None if sym.upper() == "C1" else ab.symmetry_ops(sym.upper())
    vols = [ab.Volume(b, dev, pad=2, grid_correct=True, spectrum=False) for _ in (0, 1)]
    for v in vols:
        v.clear()
    M = A_k.shape[1]
    for p0 in range(0, len(idx), 128):
        s_ = torch.arange(p0, min(len(idx), p0 + 128))
        j = idx[s_]
        x = view._fetch(j, dev, b)
        c = ctf_2d(view.ctf_p[j].to(dev), view.optics, fy, fx, box_a)
        hh = torch.as_tensor(half[s_.numpy()], device=dev)
        for m in range(M):
            w = w_k[s_, m].to(dev)
            keep = w > 0
            if not bool(keep.any()):
                continue
            tt = t_k[s_, m].to(dev)
            xs = x * torch.exp(1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
            for h in (0, 1):
                md = keep & (hh == h)
                if bool(md.any()):
                    ww = w[md][:, None, None]
                    vols[h].insert((xs * c)[md] * ww, (c * c)[md] * ww, A_k[s_, m].to(dev)[md], kmax=kmax)
    if ops is not None:
        for v in vols:
            v.symmetrize(ops)
    for v in vols:
        ab._regularise_solve(v, 0.02)
    return [v.real() for v in vols]


def map_metrics(maps, mask, box_a, truth=None, mp=None, dev=None):
    from uncert_align_eval import fsc_bands, site_z
    from celeris.maputil import resolution_from_fsc
    b = maps[0].shape[0]
    f = ab.corrected_masked_fsc(maps[0], maps[1], mask)
    out = dict(res=round(resolution_from_fsc(torch.as_tensor(f), box_a, rule="first_below"), 3))
    if truth is not None:
        merged = 0.5 * (maps[0] + maps[1])
        bands = [(20, 8), (8, 5), (5, 4), (4, 3.4)]
        out["fsc_truth"], _ = fsc_bands(merged, truth, mask, box_a, bands)
        solvent = (1 - (mask > 0.01).float()) * ab.sphere_mask(b, 0.47 * b, 2.0, dev)
        out["fake_z"] = site_z(merged, torch.as_tensor(mp["m_fake"], device=dev), solvent, box_a)
        out["weak_z"] = site_z(merged, torch.as_tensor(mp["m_weak"], device=dev), solvent, box_a)
    return out


# --------------------------------------------------------------------------- stage 1
ARMS = ("refx_T1", "refx_T2", "temp", "chan_T1", "chan", "bandtemp", "bandchan", "raw_T1", "raw_temp")
FROZEN_ARMS = ("refx_T1", "refx_T2", "temp", "chan", "bandtemp", "bandchan")


def save_maps(work, name, maps):
    d = os.path.join(work, "maps")
    os.makedirs(d, exist_ok=True)
    f = os.path.join(d, name + ".pt")
    torch.save([m.cpu().half() for m in maps], f)
    return f


def summarise(arm_pll, base, mic, sel_all):
    """Mean per-particle difference to the base arm, its standard error over micrographs (clustered)."""
    d = (arm_pll - base).numpy().astype(np.float64)
    m = mic[sel_all]
    u, inv = np.unique(m, return_inverse=True)
    S = np.bincount(inv, weights=d)
    n = len(d)
    se = math.sqrt(len(u) * S.var(ddof=1)) / n if len(u) > 1 else float("nan")
    return round(float(d.mean()), 5), round(se, 5)


def cmd_stage1(a):
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    dev = gpu.default()
    t_start = time.perf_counter()
    synthetic = a.real is None
    if synthetic:
        ex, tr, mp, info = load_sim(a.sim, dev)
        from uncert_align_eval import envelope_mask
        mask = envelope_mask(mp, dev)
        mic = tr["mic"]
        st = torch.load(os.path.join(a.work, "state.pt"))
        A_true = torch.as_tensor(tr["A"]).float()
        t_true = torch.as_tensor(tr["t"]).float()
    else:
        ex, meta, mp = load_real(a.real, dev)
        mask = torch.as_tensor(mp["mask"], device=dev)
        mic = meta["mic"]
        st = torch.load(os.path.join(a.work, "state.pt"))
        A_true = t_true = None
    b, box_a = ex.b, ex.box_a
    R = build_refs(ex, st, mask, a.misspec, mp, sym=a.sym)
    k_al = R["k_al"]
    R.pop("loop", None)

    def half_vols(h):
        return [R["dm"][h], R["raw"][h]] + list(R["regions"][h])
    for h in (0, 1):
        park(half_vols(h), "cpu")
    band_ms, edges = band_set(box_a, k_al, b, dev)
    Rc, sg = dc.candidate_grid(a.step, a.n_out, a.n_in, a.shift, a.n_shift, dev)
    folds = mic_folds(mic, a.fold_seed)
    vA, vB = ex.view("A"), ex.view("B")
    A_c, t_c = st["A"], st["t"]
    half = st["half"].numpy()
    log(f"[stage1] k_al {k_al:.1f} (res {float(st['res']):.2f} A), bands {[round(e, 1) for e in edges]}, "
        f"candidates {len(Rc)} x {len(sg)}, regions split at {R['r0_a']:.1f} A")
    truthV = None
    if synthetic:
        truthV = ab.Volume(b, dev, pad=2, grid_correct=True)
        truthV.set_real(torch.as_tensor(mp["truth"], device=dev))
        truthV.projection_layout()
    FO = fold_refs(ex, st, mask, folds, k_al, sym=a.sym)
    for f in (0, 1):
        park(FO[f], "cpu")
    results = dict(settings=vars(a), k_al=k_al, edges=edges, K=len(Rc) * len(sg), halves=[])
    pll = {j: {arm: torch.zeros(ex.N) for arm in ARMS} for j in ("fo", "raw", "dm", "truth")}
    pose = {arm: dict(amax_ang=torch.zeros(ex.N), e_ang=torch.zeros(ex.N), e_terr=torch.zeros(ex.N),
                      pmax=torch.zeros(ex.N), amax=torch.zeros(ex.N, dtype=torch.long), lq_true=torch.zeros(ex.N))
            for arm in ARMS}
    thetas = {}
    t_score = t_fit = 0.0
    keep = {}
    frozen = {arm: dict(k=torch.zeros(ex.N, a.top_m, dtype=torch.long), w=torch.zeros(ex.N, a.top_m))
              for arm in FROZEN_ARMS} if a.frozen else None
    for h in (0, 1):
        idx_h = torch.as_tensor(np.nonzero(half == h)[0])
        park(half_vols(h) + [FO[0][h], FO[1][h]], "gpu")
        refs = dict(dm=R["dm"][h], raw=R["raw"][h], regions=R["regions"][h])
        # noise of the scored exposure against the modified reference at the state's poses (refine_particles' sigma2)
        nz_s = dc.shell_noise(vA, idx_h, A_c[idx_h], t_c[idx_h], refs["dm"], k_al)
        judges = {}
        fit_h = idx_h[torch.as_tensor(folds[idx_h.numpy()] == 0)]
        for name, ref in (("raw", "raw"), ("dm", "dm")):
            V = refs[ref]
            rat, _ = dc.shell_gain(vB, idx_h, A_c[idx_h], t_c[idx_h], V, k_al)
            nz = dc.shell_noise(vB, idx_h, A_c[idx_h], t_c[idx_h], V, k_al, ratio=rat)
            judges[name] = (vB, ref, rat, nz)
        if synthetic:
            rat, _ = dc.shell_gain(vB, idx_h, A_true[idx_h], t_true[idx_h], truthV, k_al)
            nz = dc.shell_noise(vB, idx_h, A_true[idx_h], t_true[idx_h], truthV, k_al, ratio=rat)
            judges["truth"] = (vB, truthV, rat, nz)
        t0 = time.perf_counter()
        # particles in fold order; each fold judged also by the map of the other fold ("fo": no own image in it)
        idx_h = torch.cat([idx_h[torch.as_tensor(folds[idx_h.numpy()] == e)] for e in (0, 1)])
        Ts = []
        for e in (0, 1):
            ii = idx_h[torch.as_tensor(folds[idx_h.numpy()] == e)]
            Jv = FO[1 - e][h]
            rat, _ = dc.shell_gain(vB, ii, A_c[ii], t_c[ii], Jv, k_al)
            nz = dc.shell_noise(vB, ii, A_c[ii], t_c[ii], Jv, k_al, ratio=rat)
            Ts.append(dc.score_candidates(vA, ii, A_c[ii], t_c[ii], refs, band_ms, Rc, sg, nz_s,
                                          dict(judges, fo=(vB, Jv, rat, nz)), A_true=A_true, t_true=t_true,
                                          batch=a.batch))
        T = {k: torch.cat([Ts[0][k], Ts[1][k]]) for k in Ts[0]}
        del Ts
        gpu.synchronize()
        t_score += time.perf_counter() - t0
        log(f"[stage1] half {h + 1}: {len(idx_h)} particles scored in {time.perf_counter() - t0:.1f} s")
        fl = folds[idx_h.numpy()]
        for f in (0, 1):
            fit = torch.as_tensor(np.nonzero(fl == f)[0])
            ev = torch.as_tensor(np.nonzero(fl != f)[0])
            for arm in ARMS:
                t0 = time.perf_counter()
                th, loss = dc.fit_arm(arm, T, fit, lam=a.lam, bound=a.bound, judge=a.fit_judge, dev=dev)
                t_fit += time.perf_counter() - t0
                thetas[f"h{h + 1}_f{f}_{arm}"] = th
                tht = dc.theta_tensors(th, dev)
                if a.frozen and arm in FROZEN_ARMS:
                    topw, topk = dc.top_candidates(arm, T, ev, tht, a.top_m, dev=dev)
                    g = idx_h[ev]
                    frozen[arm]["k"][g] = topk
                    frozen[arm]["w"][g] = topw
                for jn in pll:
                    if jn not in T:
                        continue
                    P_ = dc.predictive(arm, T, ev, tht, judge=jn, dev=dev)
                    pll[jn][arm][idx_h[ev]] = P_["pll"]
                    if jn == a.fit_judge:
                        g = idx_h[ev]
                        pose[arm]["pmax"][g] = P_["pmax"]
                        pose[arm]["amax"][g] = P_["amax"]
                        if "e_ang" in P_:
                            S = len(sg)
                            pose[arm]["e_ang"][g] = P_["e_ang"]
                            pose[arm]["e_terr"][g] = P_["e_terr"]
                            pose[arm]["lq_true"][g] = P_["lq_true"]
                            pose[arm]["amax_ang"][g] = T["ang"][ev, P_["amax"] // S]
        if synthetic:
            S = len(sg)
            floor = T["ang"].min(1).values
            results.setdefault("grid_floor_ang_med", []).append(round(float(floor.median()), 3))
            results.setdefault("centre_ang_med", []).append(round(float(T["ang"][:, len(Rc) // 2].median()), 3))
        if a.keep:
            keep[h] = {k: v for k, v in T.items()}
        del T, refs, judges
        park(half_vols(h) + [FO[0][h], FO[1][h]], "cpu")
    sel_all = np.arange(ex.N)
    table = {}
    for jn in pll:
        if jn == "truth" and not synthetic:
            continue
        base = pll[jn]["refx_T1"]
        table[jn] = {arm: summarise(pll[jn][arm], base, mic, sel_all) for arm in ARMS}
        table[jn]["refx_T1_abs"] = round(float(base.mean()), 4)
        # paired differences that decide the question: channels over temperature, over per-band temperatures
        table[jn]["chan_minus_temp"] = summarise(pll[jn]["chan"], pll[jn]["temp"], mic, sel_all)
        table[jn]["bandchan_minus_bandtemp"] = summarise(pll[jn]["bandchan"], pll[jn]["bandtemp"], mic, sel_all)
        table[jn]["bandtemp_minus_temp"] = summarise(pll[jn]["bandtemp"], pll[jn]["temp"], mic, sel_all)
    results["pll_vs_refx_T1"] = table
    if synthetic:
        results["pose"] = {arm: dict(argmax_ang_med=round(float(pose[arm]["amax_ang"].median()), 3),
                                     argmax_ang_mean=round(float(pose[arm]["amax_ang"].mean()), 3),
                                     expected_ang_mean=round(float(pose[arm]["e_ang"].mean()), 3),
                                     expected_shift_mean=round(float(pose[arm]["e_terr"].mean()), 3),
                                     pmax_mean=round(float(pose[arm]["pmax"].mean()), 4),
                                     logq_true_mean=round(float(pose[arm]["lq_true"].mean()), 4),
                                     logq_true_vs_refx_T1=summarise(pose[arm]["lq_true"], pose["refx_T1"]["lq_true"],
                                                                    mic, sel_all)) for arm in ARMS}
        results["pose"]["chan_minus_temp_logq_true"] = summarise(pose["chan"]["lq_true"], pose["temp"]["lq_true"],
                                                                 mic, sel_all)
        results["pose"]["argmax_ang_chan_minus_temp"] = summarise(pose["chan"]["amax_ang"], pose["temp"]["amax_ang"],
                                                                  mic, sel_all)
        results["pose"]["argmax_ang_bandchan_minus_temp"] = summarise(pose["bandchan"]["amax_ang"],
                                                                      pose["temp"]["amax_ang"], mic, sel_all)
    else:
        results["pose"] = {arm: dict(pmax_mean=round(float(pose[arm]["pmax"].mean()), 4)) for arm in ARMS}
    results["theta"] = thetas
    results["seconds"] = dict(score=round(t_score, 1), fit=round(t_fit, 1), total=round(time.perf_counter() - t_start, 1))
    out = os.path.join(a.work, a.out or "stage1.json")
    json.dump(results, open(out, "w"), indent=1)
    torch.save(dict(amax={arm: pose[arm]["amax"] for arm in ARMS}, thetas=thetas, folds=folds,
                    grid=dict(step=a.step, n_out=a.n_out, n_in=a.n_in, shift=a.shift, n_shift=a.n_shift)),
               os.path.join(a.work, (a.out or "stage1.json").replace(".json", "_poses.pt")))
    if a.keep:
        torch.save(keep, os.path.join(a.work, "terms.pt"))
    if a.frozen:
        # one frozen iteration at matched total dose: every map from ALL frames (A + B) at the arm's poses
        del keep
        gpu.empty_cache()
        vF = ex.view("full")
        truth = torch.as_tensor(mp["truth"], device=dev) if synthetic else None
        S = len(sg)
        idx = torch.arange(ex.N)
        fz = {}
        t0 = time.perf_counter()
        for arm in FROZEN_ARMS:
            K_ = frozen[arm]["k"]
            Ak = (Rc.cpu()[K_ // S] @ A_c[:, None])
            tk = t_c[:, None] + sg.cpu()[K_ % S]
            for mode in ("hard", "soft"):
                if mode == "hard":
                    w = torch.zeros_like(frozen[arm]["w"])
                    w[:, 0] = 1.0                                   # (top_candidates: the argmax first)
                else:
                    w = frozen[arm]["w"]
                maps = backproject_soft(vF, idx, half, Ak, tk, w, sym=a.sym)
                fz[f"{arm}_{mode}"] = map_metrics(maps, mask, box_a, truth, mp, dev)
                if not synthetic:
                    fz[f"{arm}_{mode}"]["maps_saved"] = save_maps(a.work, f"frozen_{arm}_{mode}", maps)
                log(f"[frozen] {arm} {mode}: {json.dumps(fz[f'{arm}_{mode}'])}")
                del maps
                gpu.empty_cache()
        # the state's own poses from all frames (the reference point of the frozen iteration)
        maps = backproject_soft(vF, idx, half, A_c[:, None], t_c[:, None], torch.ones(ex.N, 1), sym=a.sym)
        fz["state_poses"] = map_metrics(maps, mask, box_a, truth, mp, dev)
        if not synthetic:
            fz["state_poses"]["maps_saved"] = save_maps(a.work, "frozen_state_poses", maps)
        if synthetic:
            maps = backproject_soft(vF, idx, half, A_true[:, None], t_true[:, None], torch.ones(ex.N, 1), sym=a.sym)
            fz["true_poses"] = map_metrics(maps, mask, box_a, truth, mp, dev)
        results["frozen"] = fz
        results["seconds"]["frozen"] = round(time.perf_counter() - t0, 1)
        json.dump(results, open(out, "w"), indent=1)
    log(json.dumps(dict(pll=table, pose=results["pose"], seconds=results["seconds"]), indent=None))


# --------------------------------------------------------------------------- stage 2 (oracle check)
def _rotation_weights(LL, J, S, M, beta=1.0):
    """From log-likelihoods LL (n, J S): posterior q = softmax(beta LL); the top-M rotations by marginal mass (indices
    (n, M)), their shift weights (n, M, S) renormalised over the kept rotations, the kept mass (n,)."""
    q = torch.softmax(beta * LL, 1).reshape(len(LL), J, S)
    qj = q.sum(2)
    v, k = torch.topk(qj, M, dim=1)
    mass = v.sum(1)
    qs = torch.gather(q, 1, k[..., None].expand(-1, -1, S)) / mass[:, None, None]
    return k, qs, mass


def cmd_stage2(a):
    from celeris.cli import _hold_gpus
    from uncert_align_eval import envelope_mask, fsc_bands, site_z
    _hold_gpus([0], 1)
    dev = gpu.default()
    t_start = time.perf_counter()
    ex, tr, mp, info = load_sim(a.sim, dev)
    b, box_a = ex.b, ex.box_a
    mask = envelope_mask(mp, dev)
    truth = torch.as_tensor(mp["truth"], device=dev)
    rng = np.random.default_rng(a.seed)
    idx = torch.as_tensor(np.sort(rng.choice(ex.N, a.n, replace=False)))
    A_true = torch.as_tensor(tr["A"]).float()
    t_true = torch.as_tensor(tr["t"]).float()
    At, tt = A_true[idx], t_true[idx]
    truthV = ab.Volume(b, dev, pad=2, grid_correct=True)
    truthV.set_real(truth)
    truthV.projection_layout()
    kmax = b / 2 - 1
    vA, vB, vF = ex.view("A"), ex.view("B"), ex.view("full")
    gain, noise = {}, {}
    for nm, v in (("A", vA), ("B", vB), ("F", vF)):
        gain[nm], _ = dc.shell_gain(v, idx, At, tt, truthV, kmax)
        noise[nm] = dc.shell_noise(v, idx, At, tt, truthV, kmax, ratio=gain[nm])
    # oracle posteriors on a grid centred on the true poses
    Rc, sg = dc.candidate_grid(a.step, a.n_out, a.n_in, a.shift, a.n_shift, dev)
    J, S = len(Rc), len(sg)
    band1, _ = dc.band_masks(b, kmax, [1.0, kmax], dev)
    refs = dict(dm=truthV, raw=truthV, regions=[])
    t0 = time.perf_counter()
    T = dc.score_candidates(vA, idx, At, tt, refs, band1, Rc, sg, noise["A"],
                            dict(A=(vA, truthV, gain["A"], noise["A"]), B=(vB, truthV, gain["B"], noise["B"])),
                            A_true=A_true, t_true=t_true, batch=8)
    t_post = time.perf_counter() - t0
    ang = T["ang"]
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    keep = (kr >= 0.5) & (kr <= kmax)
    fl = torch.nonzero(keep.reshape(-1)).squeeze(1)
    fyb = fy[:, None].expand(b, b // 2 + 1).reshape(-1)[fl]
    fxb = fx[None, :].expand(b, b // 2 + 1).reshape(-1)[fl]
    ph = 2 * math.pi / box_a
    e_s = torch.exp(-1j * ph * (sg[:, 0, None] * fxb[None] + sg[:, 1, None] * fyb[None])).cpu()     # (S, F)
    # prior: the truth's power per shell (the same for every arm)
    X = torch.fft.rfftn(truth, norm="forward")
    kz = torch.fft.fftfreq(b, d=1.0 / b, device=dev)
    kx3 = torch.fft.rfftfreq(b, d=1.0 / b, device=dev)
    s3 = torch.round(torch.sqrt(kz[:, None, None] ** 2 + kz[None, :, None] ** 2 + kx3[None, None, :] ** 2)).long()
    tau2 = torch.zeros(int(s3.max()) + 1, device=dev).index_add_(0, s3.reshape(-1), (X.abs() ** 2).reshape(-1))
    cnt = torch.zeros_like(tau2).index_add_(0, s3.reshape(-1), torch.ones_like(X.real).reshape(-1))
    tau2 = a.prior_scale * tau2 / cnt.clamp_min(1)
    LSQ = dc.LSQReconstruction(b, box_a, dev, tau2, batch=a.batch)
    Rc_c = Rc.cpu()

    def term(view, nm, LL, mode, beta=1.0, hard=None):
        """A DataTerm of exposure nm with candidates from the posterior softmax(beta LL) (hard: 'map' = its argmax,
        'true' = the true pose)."""
        n = len(idx)
        if hard == "true":
            return dc.DataTerm(view, idx, At[:, None], torch.ones(n, 1, 1), torch.ones(1, len(fl), dtype=torch.complex64),
                               gain[nm], noise[nm], keep, "pa", t0=tt), None
        if hard == "map":
            kk = LL.argmax(1)
            A_k = (Rc_c[kk // S] @ At)[:, None]
            Q = torch.zeros(n, 1, S)
            Q[torch.arange(n), 0, kk % S] = 1.0
            return dc.DataTerm(view, idx, A_k, Q, e_s, gain[nm], noise[nm], keep, "pa", t0=tt), \
                dict(map_ang_med=round(float(ang[torch.arange(n), kk // S].median()), 3))
        k, qs, mass = _rotation_weights(LL, J, S, a.top_m, beta)
        qa = torch.softmax(beta * LL, 1).reshape(len(LL), J, S).sum(2)
        a_sd = float((qa * ang ** 2).sum(1).sqrt().median())
        A_k = Rc_c[k] @ At[:, None]
        return dc.DataTerm(view, idx, A_k, qs, e_s, gain[nm], noise[nm], keep, mode, t0=tt), \
            dict(kept_mass_mean=round(float(mass.mean()), 4), kept_mass_q10=round(float(mass.quantile(0.1)), 4),
                 rms_angle_to_truth_med=round(a_sd, 3), beta=beta)
    LA, LB = T["A"], T["B"]
    arms = {
        "full_true": [("F", vF, LA + LB, "pa", 1.0, "true")],
        "full_map": [("F", vF, LA + LB, "pa", 1.0, "map")],
        "full_soft": [("F", vF, LA + LB, "soft", 1.0, None)],
        "full_pa": [("F", vF, LA + LB, "pa", 1.0, None)],
        "cross_soft": [("B", vB, LA, "soft", 1.0, None), ("A", vA, LB, "soft", 1.0, None)],
        "cross_pa": [("B", vB, LA, "pa", 1.0, None), ("A", vA, LB, "pa", 1.0, None)],
        "cross_pa_beta2": [("B", vB, LA, "pa", 2.0, None), ("A", vA, LB, "pa", 2.0, None)],
        "cross_pa_beta05": [("B", vB, LA, "pa", 0.5, None), ("A", vA, LB, "pa", 0.5, None)],
        "cross_map": [("B", vB, LA, "pa", 1.0, "map"), ("A", vA, LB, "pa", 1.0, "map")],
    }
    sel = [x for x in a.arms.split(",")] if a.arms else list(arms)
    bands = [(20, 8), (8, 5), (5, 4), (4, 3.4), (3.4, 3.1)]
    solvent = (1 - (mask > 0.01).float()) * ab.sphere_mask(b, 0.47 * b, 2.0, dev)
    out = dict(settings=vars(a), n=len(idx), K=J * S, seconds_posterior=round(t_post, 1), arms={})
    for name in sel:
        t0 = time.perf_counter()
        terms, notes = [], []
        for nm, view, LL, mode, beta, hard in arms[name]:
            tm, note = term(view, nm, LL, mode, beta, hard)
            terms.append(tm)
            notes.append(note)
        log(f"[stage2] {name}: {notes}")
        x, hist = LSQ.solve(terms, iters=a.iters, log=log)
        f_t, _ = fsc_bands(x, truth, mask, box_a, bands)
        x0, t0_ = x - x.mean(), truth - truth.mean()          # the data hold no k = 0: compare without the box mean
        err = float(((x0 - t0_) * mask).pow(2).sum() / (t0_ * mask).pow(2).sum())
        sc = float((x0 * t0_ * mask).sum() / (t0_ * t0_ * mask).sum())
        sol = float((x * solvent).pow(2).sum() / solvent.sum()) / float((truth * mask).pow(2).sum() / mask.sum())
        out["arms"][name] = dict(fsc_truth=f_t, rel_err_mask=round(err, 4), scale_vs_truth=round(sc, 4),
                                 solvent_power_rel=round(sol, 5),
                                 fake_z=site_z(x, torch.as_tensor(mp["m_fake"], device=dev), solvent, box_a),
                                 weak_z=site_z(x, torch.as_tensor(mp["m_weak"], device=dev), solvent, box_a),
                                 cg_residual=round(hist[-1], 6), cg_iters=len(hist), notes=notes,
                                 seconds=round(time.perf_counter() - t0, 1))
        log(f"[stage2] {name}: {json.dumps(out['arms'][name])}")
        if a.save:
            save_maps(a.work, f"stage2_{name}", [x])
        del terms
        gpu.empty_cache()
    out["seconds"] = round(time.perf_counter() - t_start, 1)
    os.makedirs(a.work, exist_ok=True)
    json.dump(out, open(os.path.join(a.work, a.out or "stage2.json"), "w"), indent=1)


def cmd_mapmodel(a):
    """Map-model FSC of saved half-map pairs (frozen-iteration arms on real data) against a docked model: the merged map
    mirrored first when the model was docked into the mirrored map (--flip), modelval.validate's masked curve averaged
    over the bands, CC_mask."""
    import glob
    from celeris import modelval
    from celeris.maputil import fsc_crossing
    from celeris.voltools import flip_hand
    meta = dict(np.load(os.path.join(a.real, "particles.npz"), allow_pickle=True))
    box_a = float(meta["box_a"])
    model = modelval.read_model(a.model)
    rows = {}
    for f in sorted(glob.glob(os.path.join(a.work, "maps", a.pattern))):
        h1, h2 = (m.float().numpy() for m in torch.load(f))
        if a.flip:
            h1, h2 = flip_hand(h1), flip_hand(h2)
        b = h1.shape[0]
        apix = box_a / b
        r = modelval.validate(0.5 * (h1 + h2), model, apix, h1, h2, q=False, log=lambda *x: None)
        c = np.asarray(r["curves"]["map_model_masked"])

        def band(lo, hi):
            return round(float(np.nanmean(c[int(np.ceil(box_a / lo)):int(box_a / hi) + 1])), 4)
        rows[os.path.basename(f)[:-3]] = dict(mm_8_4=band(8, 4), mm_4_3p2=band(4.0, 3.2),
                                              mm_fsc05_a=round(box_a / max(float(fsc_crossing(c, 0.5)), 1e-6), 3),
                                              cc_mask=r["summary"].get("cc_model_mask"))
        log(os.path.basename(f), json.dumps(rows[os.path.basename(f)[:-3]]))
    json.dump(rows, open(os.path.join(a.work, a.out or "mapmodel.json"), "w"), indent=1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refine")
    r.add_argument("--sim", required=True)
    r.add_argument("--work", required=True)
    r.add_argument("--iters", type=int, default=8)
    r.add_argument("--start-err", type=float, default=3.0)
    r.add_argument("--shift-err", type=float, default=1.0)
    r.add_argument("--start-res", type=float, default=15.0)
    r.add_argument("--seed", type=int, default=1)
    s1 = sub.add_parser("stage1")
    s1.add_argument("--sim")
    s1.add_argument("--real")
    s1.add_argument("--work", required=True)
    s1.add_argument("--step", type=float, default=1.0)
    s1.add_argument("--n-out", type=int, default=3)
    s1.add_argument("--n-in", type=int, default=3)
    s1.add_argument("--shift", type=float, default=0.5)
    s1.add_argument("--n-shift", type=int, default=2)
    s1.add_argument("--lam", type=float, default=0.01)
    s1.add_argument("--bound", type=float, default=3.0)
    s1.add_argument("--misspec", default=None, choices=[None, "fake"])
    s1.add_argument("--sym", default="C1")
    s1.add_argument("--fold-seed", type=int, default=5)
    s1.add_argument("--batch", type=int, default=8)
    s1.add_argument("--keep", action="store_true")
    s1.add_argument("--fit-judge", default="fo", choices=["fo", "raw", "dm", "truth"])
    s1.add_argument("--frozen", action="store_true")
    s1.add_argument("--top-m", type=int, default=32)
    s1.add_argument("--out", default=None)
    rr = sub.add_parser("refine_real")
    rr.add_argument("--real", required=True)
    rr.add_argument("--start-err", type=float, default=1.5)
    rr.add_argument("--shift-err", type=float, default=0.3)
    rr.add_argument("--seed", type=int, default=0)
    rr.add_argument("--work", required=True)
    rr.add_argument("--iters", type=int, default=4)
    rr.add_argument("--steps", default="1.0,0.75,0.5,0.5")
    rr.add_argument("--sym", default="D2")
    rr.add_argument("--res-start", type=float, default=3.5)
    au = sub.add_parser("audit")
    au.add_argument("--sim")
    au.add_argument("--real")
    au.add_argument("--work", required=True)
    au.add_argument("--radius-a", type=float, default=60.0)
    au.add_argument("--out", default=None)
    s2 = sub.add_parser("stage2")
    s2.add_argument("--sim", required=True)
    s2.add_argument("--work", required=True)
    s2.add_argument("--n", type=int, default=3000)
    s2.add_argument("--seed", type=int, default=4)
    s2.add_argument("--step", type=float, default=1.0)
    s2.add_argument("--n-out", type=int, default=4)
    s2.add_argument("--n-in", type=int, default=4)
    s2.add_argument("--shift", type=float, default=0.5)
    s2.add_argument("--n-shift", type=int, default=1)
    s2.add_argument("--top-m", type=int, default=48)
    s2.add_argument("--iters", type=int, default=80)
    s2.add_argument("--batch", type=int, default=32)
    s2.add_argument("--prior-scale", type=float, default=1.0)
    s2.add_argument("--arms", default="")
    s2.add_argument("--save", action="store_true")
    s2.add_argument("--out", default=None)
    mm = sub.add_parser("mapmodel")
    mm.add_argument("--real", required=True)
    mm.add_argument("--work", required=True)
    mm.add_argument("--model", required=True)
    mm.add_argument("--pattern", default="frozen_*.pt")
    mm.add_argument("--flip", action="store_true")
    mm.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    {"refine": cmd_refine, "stage1": cmd_stage1, "refine_real": cmd_refine_real, "audit": cmd_audit,
     "stage2": cmd_stage2, "mapmodel": cmd_mapmodel}[a.cmd](a)


if __name__ == "__main__":
    main()
