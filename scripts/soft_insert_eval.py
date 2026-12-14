# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Soft (posterior-weighted) pose insertion and finer / wider local grids in 3D refinement (docs/research-uncertainty-
alignment-2026-11.md, Part 4): refine_particles' EXPERIMENTAL pose_fine / pose_window / soft_mass / soft_max /
pose_temperature, run through ordinary Refine3D jobs (inline, in this process) of a project.

    # a refinement arm (a finished job with the label is reused); --frozen BASE: one iteration from BASE's final half
    # maps, poses, mask, noise spectrum, contrast scales and step (abinitio.RESUME), i.e. one E-step + reconstruction
    python scripts/soft_insert_eval.py refine ROOT --label L --particles 34 --poses 8 --sym D2 \
        --common max_res_a=2.77,pad=2,sharpen=0,local_res=0 --set soft_mass=0.99,subpixel=0 [--frozen JOB] \
        [--jitter 1.0,0.5,SEED] --work WORK --out rows.jsonl
    # map-model scores of jobs (by label or id) against one fixed docked model (mirrored maps with --flip)
    python scripts/soft_insert_eval.py score ROOT --jobs L1 L2 ... --model fitted.cif [--flip] --mask-job BASE \
        --bands 4.0,3.2 3.5,2.8 --out scores.jsonl
    # the local posterior on nested windows at BASE's state (one E-step with a wide fine grid; TRACE statistics)
    python scripts/soft_insert_eval.py support ROOT --base JOB --particles 34 --sym D2 --common ... --fine 2 \
        --window 3 --nested 1,1.5,2,2.5,3 --temps 2,3 --work WORK --out support.json
    # synthetic (scripts/uncert_align_sim.py output): refine_particles directly from the moved truth, scored against
    # the truth (FSC bands, core / weak / fake features, density outside, half-map inflation, pose errors and their
    # common rotation, the map turned back by it); --frozen "BASE:settings": arms run one iteration from BASE's state
    python scripts/soft_insert_eval.py syn SIM --work WORK --out rows.jsonl --seeds 0,1 --start-err 1.5 \
        --start-res 15 --arm "prod:" --arm "B:subpixel=0,soft_mass=0.99,soft_max=4096" [--frozen "base:"]

A refinement arm's row: job, seconds, resolution (corrected masked FSC 0.143, RELION's rule, and interpolated), peak
GPU memory of the process, per-iteration step / resolution / moved share / soft-insertion and window-edge statistics.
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
import celeris as cel  # noqa: E402
from celeris import abinitio as ab, gpu  # noqa: E402


def log(*a):
    print(*a, flush=True)


def parse_kv(text: str) -> dict:
    out = {}
    for kv in [x for x in (text or "").split(",") if x.strip()]:
        k, v = kv.split("=", 1)
        k, v = k.strip(), v.strip()
        if v.lower() in ("true", "false"):
            out[k] = v.lower() == "true"
        else:
            try:
                out[k] = int(v)
            except ValueError:
                try:
                    out[k] = float(v)
                except ValueError:
                    out[k] = v
    return out


BOOL = ("subpixel", "particle_scale", "sharpen", "local_res", "ref_denmod", "grid_correct")


def job_by_label(prj, label):
    if str(label).isdigit():
        return prj.job(int(label))
    have = prj.store.jobs()                                   # any type: Refine3D, Reconstruct, LocalRefine ...
    have = have[(have["label"] == label) & (have["status"] == "finished")]
    return prj.job(int(have["id"].iloc[-1])) if len(have) else None


def state_path(work, job_id):
    return os.path.join(work, f"state_{int(job_id):03d}.npz")


def save_state(work, j):
    r = ab.refine_particles
    hist = j.summary.get("history") or []
    df = j.particles()
    sc = df["scale"].to_numpy(np.float32) if "scale" in df else r.last_scale.numpy()
    np.savez(state_path(work, j.id), sigma2=r.last_sigma2.numpy(), uid=df["uid"].to_numpy(np.int64), pscale=sc,
             half=df["half"].to_numpy(np.int64), step=float(hist[-1]["step"]) if hist else 0.5)


def resume_from(prj, work, base_label):
    b = job_by_label(prj, base_label)
    st = dict(np.load(state_path(work, b.id)))
    m, _ = b.mask()
    return b, dict(step=float(st["step"]), sigma2=torch.as_tensor(st["sigma2"]), pscale=(st["uid"], st["pscale"]),
                   mask=[torch.as_tensor(np.asarray(m, np.float32))]), st


def cmd_refine(a):
    prj = cel.open(a.project)
    os.makedirs(a.work, exist_ok=True)
    st = {**parse_kv(a.common), **parse_kv(a.set)}
    for k in BOOL:
        if k in st:
            st[k] = bool(st[k])
    j = job_by_label(prj, a.label)
    peak = None
    if j is None:
        kw = dict(particles=int(a.particles), sym=a.sym, label=a.label, log=False, inline=True)
        base_st = None
        if a.frozen:
            b, res_, base_st = resume_from(prj, a.work, a.frozen)
            kw.update(poses=b.id, reference=b.id)
            st.setdefault("n_iter", 1)
            ab.RESUME = res_
        else:
            if a.poses:
                kw["poses"] = int(a.poses)
            if a.reference:
                kw["reference"] = int(a.reference)
        if a.jitter:
            d_, s_, seed_ = a.jitter.split(",")
            ab.START_JITTER = (float(d_), float(s_), int(seed_))
        gpu.reset_peak_memory_stats(gpu.default())
        t0 = time.time()
        j = prj.refine3d(**kw, **st)
        peak = round(gpu.max_memory_allocated(gpu.default()) / 1e9, 2)
        ab.RESUME = ab.START_JITTER = None
        if j.status != "finished":
            raise SystemExit(f"{j.name}: {j.status}")
        save_state(a.work, j)
        if base_st is not None:     # the frozen run kept the base's half split (by uid)
            dfj = j.particles()
            hb = dict(zip(base_st["uid"].tolist(), base_st["half"].tolist()))
            same = [hb.get(u) == h for u, h in zip(dfj["uid"].tolist(), dfj["half"].astype(int).tolist()) if u in hb]
            assert all(same), f"half sets differ from the base for {len(same) - sum(same)} particles"

        log(f"[soft] {a.label}: {j.name} in {time.time() - t0:.0f} s")
    s = j.summary
    hist = s.get("history") or []
    row = dict(arm=a.label, job=j.id, name=j.name, settings=st, frozen=a.frozen or None, jitter=a.jitter or None,
               seconds=s.get("seconds"), resolution_a=s.get("resolution_a"),
               resolution_interp_a=s.get("resolution_interp_a"), particles=s.get("particles_used"), peak_gb=peak,
               iterations=len(hist),
               history=[{k: h.get(k) for k in ("it", "step", "res", "moved", "change_deg", "shift_change_a",
                                               "posterior_sd_steps", "edge_mass", "soft", "marginalization",
                                               "seconds")} for h in hist])
    with open(a.out, "a") as f:
        f.write(json.dumps(row, default=float) + "\n")
    log(json.dumps({k: row[k] for k in ("arm", "job", "seconds", "resolution_a", "resolution_interp_a", "peak_gb",
                                        "iterations")}))


def band_mean(c, box_a, lo, hi):
    c = np.asarray(c, float)
    return round(float(np.nanmean(c[int(math.ceil(box_a / lo)):int(box_a / hi) + 1])), 4)


def crossing_a(c, box_a, thr):
    from celeris.maputil import fsc_crossing
    return round(box_a / max(float(fsc_crossing(np.asarray(c, float), thr)), 1e-6), 3)


def cmd_score(a):
    from celeris import modelval
    from celeris.abinitio import corrected_masked_fsc, fsc_maps
    from celeris.voltools import flip_hand
    prj = cel.open(a.project)
    model = modelval.read_model(a.model)
    bands = [tuple(float(x) for x in b.split(",")) for b in a.bands]
    mb = job_by_label(prj, a.mask_job)
    m0, _ = mb.mask()
    m0 = np.asarray(m0, np.float32)
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["job"]) for l in open(a.out) if l.strip()}
    dev = gpu.default()
    for lab in a.jobs:
        j = job_by_label(prj, lab)
        if j is None or j.id in done:
            continue
        h1, h2, apix = j.half_maps()
        h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
        mk = m0 if m0.shape == h1.shape else None
        if a.flip:
            h1, h2 = flip_hand(h1), flip_hand(h2)
            mk = None if mk is None else flip_hand(mk)
        n = h1.shape[0]
        box_a = n * apix
        avg = 0.5 * (h1 + h2)
        r = modelval.validate(avg, model, apix, h1, h2, q=False, log=lambda *x: None)
        c = r["curves"]["map_model_masked"]
        row = dict(job=j.id, label=j.label, apix=round(apix, 4), box=n, cc_mask=r["summary"].get("cc_model_mask"),
                   mm_fsc05_a=crossing_a(c, box_a, 0.5))
        for lo, hi in bands:
            row[f"mm_{lo:g}_{hi:g}"] = band_mean(c, box_a, lo, hi)
        if mk is not None:
            # the one common mask (the base refinement's): map-model and half-map FSC in it
            mt = torch.as_tensor(mk, device=dev)
            av = torch.as_tensor(avg, device=dev)
            mm = modelval.model_map(model, n, apix, dev=dev)
            f = fsc_maps(av * mt, mm * mt).cpu().numpy()
            fh = corrected_masked_fsc(torch.as_tensor(h1, device=dev), torch.as_tensor(h2, device=dev), mt).cpu().numpy()
            row["cm_fsc05_a"] = crossing_a(f, box_a, 0.5)
            row["half_cm_143_a"] = crossing_a(fh, box_a, 0.143)
            for lo, hi in bands:
                row[f"cm_{lo:g}_{hi:g}"] = band_mean(f, box_a, lo, hi)
                row[f"half_cm_{lo:g}_{hi:g}"] = band_mean(fh, box_a, lo, hi)
            del mt, av, mm
        with open(a.out, "a") as fo:
            fo.write(json.dumps(row, default=float) + "\n")
        log(json.dumps(row))
        del r
        gpu.empty_cache()


def haar_cell_weights(Cg, step_deg, fine):
    """Relative Haar volume of each local-grid cell (rotation Rz(psi) Rx(a) Ry(b) at the grid's (a, b, psi)): the
    body-frame Jacobian's determinant, by central differences."""
    d = math.radians(step_deg / fine)
    p = Cg.double().cpu() * d                        # (J, 3): tilt about x, about y, psi

    def R(q):
        a, b, c = q[:, 0], q[:, 1], q[:, 2]
        o, z = torch.ones_like(a), torch.zeros_like(a)
        Rx = torch.stack([torch.stack([o, z, z], -1), torch.stack([z, a.cos(), -a.sin()], -1),
                          torch.stack([z, a.sin(), a.cos()], -1)], -2)
        Ry = torch.stack([torch.stack([b.cos(), z, b.sin()], -1), torch.stack([z, o, z], -1),
                          torch.stack([-b.sin(), z, b.cos()], -1)], -2)
        Rz = torch.stack([torch.stack([c.cos(), -c.sin(), z], -1), torch.stack([c.sin(), c.cos(), z], -1),
                          torch.stack([z, z, o], -1)], -2)
        return Rz @ Rx @ Ry
    h = 1e-6
    R0 = R(p)
    cols = []
    for i in range(3):
        e = torch.zeros(3, dtype=torch.float64)
        e[i] = h
        Om = R0.transpose(1, 2) @ (R(p + e) - R(p - e)) / (2 * h)
        cols.append(torch.stack([Om[:, 2, 1], Om[:, 0, 2], Om[:, 1, 0]], -1))
    det = torch.linalg.det(torch.stack(cols, -1)).abs()
    return (det / det[len(det) // 2]).float()


def cmd_support(a):
    """Nested-window statistics of the local posterior at a converged state: one frozen E-step on a wide fine grid,
    the TRACE callback restricting the posterior to every narrower window of the same spacing."""
    prj = cel.open(a.project)
    os.makedirs(a.work, exist_ok=True)
    b, res_, base_st = resume_from(prj, a.work, a.base)
    temps = [float(x) for x in a.temps.split(",")]
    nested = [float(x) for x in a.nested.split(",")]
    acc = {}           # (T, w) -> list of per-particle tensors (n, k)
    meta = {}

    def on(ev, d):
        if ev != "local" or d.get("grid") is None:
            return
        g = d["grid"]
        ll, Cg, sg, f = g["ll"], g["Cg"], g["sg"], g["fine"]
        nb, J, Sh = ll.shape
        ns1 = 2 * g["ns"] + 1
        gs = torch.arange(Sh, device=ll.device)
        sxy = torch.stack([gs % ns1 - g["ns"], gs // ns1 - g["ns"]], 1)          # (Sh, 2): x, y in fine steps
        rmax = Cg.abs().amax(1)                                                    # (J,)
        smax = sxy.abs().amax(1)                                                   # (Sh,)
        dr = g["step"] / f                                                         # deg per fine step
        ds = float(sg[:, 0].unique().diff().min()) if Sh > 1 else 0.0              # A per fine step
        if not meta:
            meta.update(step=g["step"], fine=f, nr=g["nr"], ns=g["ns"], deg_per_point=dr, a_per_point=ds,
                        rotations=J, shifts=Sh)
            cw = haar_cell_weights(Cg, g["step"], f)
            meta["haar_cell_weight_range"] = [float(cw.min()), float(cw.max())]
        for T in temps:
            lw = ll.float() * (2.0 / T)
            lw = lw - lw.amax((1, 2), keepdim=True)
            wfull = torch.exp(lw)
            for w in nested:
                r_ = int(round(w * f))                    # n_local 1 (Refine3D's default)
                s_ = int(round(w * f))
                inr, ins = rmax <= r_, smax <= s_
                W = wfull * inr[None, :, None] * ins[None, None, :]
                Z = W.sum((1, 2))
                P = W / Z[:, None, None]
                pr, ps = P.sum(2), P.sum(1)                                        # (nb, J), (nb, Sh)
                edge_r = (pr * (rmax == r_)).sum(1)
                edge_s = (ps * (smax == s_)).sum(1)
                mu = pr @ Cg.float()
                var_r = (pr @ (Cg.float() ** 2) - mu ** 2).clamp_min(0).mean(1)
                mus = ps @ sxy.float()
                var_s = (ps @ (sxy.float() ** 2) - mus ** 2).clamp_min(0).mean(1)
                top = P.flatten(1).max(1).values
                ess = 1.0 / (P.flatten(1) ** 2).sum(1)
                frac = Z / wfull.sum((1, 2))               # this window's share of the widest window's posterior
                bj = pr.argmax(1)
                acc.setdefault((T, w), []).append(torch.stack([
                    edge_r, edge_s, var_r.sqrt() * dr, var_s.sqrt() * ds, (mu.norm(dim=1) * dr),
                    (mus.norm(dim=1) * ds), top, ess, frac, rmax[bj].float() * dr], 1).cpu())
    old = ab.TRACE
    ab.TRACE = on
    st = {**parse_kv(a.common), "pose_fine": a.fine, "pose_window": a.window, "n_iter": 1, "label": a.label}
    for k in BOOL:
        if k in st:
            st[k] = bool(st[k])
    ab.RESUME = res_
    gpu.reset_peak_memory_stats(gpu.default())
    t0 = time.time()
    try:
        j = job_by_label(prj, a.label)
        if j is None:
            j = prj.refine3d(particles=int(a.particles), poses=b.id, reference=b.id, sym=a.sym, log=False, inline=True,
                             **{k: v for k, v in st.items() if k != "label"}, label=a.label)
        else:
            raise SystemExit(f"{a.label} exists: the statistics come from the E-step itself (delete it to redo)")
    finally:
        ab.TRACE = old
        ab.RESUME = None
    names = ["edge_rot", "edge_shift", "sd_rot_deg", "sd_shift_a", "mean_rot_deg", "mean_shift_a", "top_weight", "ess",
             "share_of_widest", "best_rot_offset_deg"]
    out = dict(meta=meta, job=j.id, seconds=round(time.time() - t0, 1),
               peak_gb=round(gpu.max_memory_allocated(gpu.default()) / 1e9, 2), stats={})
    arrays = {}
    for (T, w), v in sorted(acc.items()):
        x = torch.cat(v).numpy()
        arrays[f"T{T:g}_w{w:g}"] = x
        q = np.quantile(x, [0.1, 0.5, 0.9], axis=0)
        out["stats"][f"T{T:g}_w{w:g}"] = {nm: dict(mean=round(float(x[:, i].mean()), 5),
                                                    q10=round(float(q[0, i]), 5), median=round(float(q[1, i]), 5),
                                                    q90=round(float(q[2, i]), 5)) for i, nm in enumerate(names)}
    np.savez_compressed(os.path.join(a.work, f"support_{a.label}.npz"), **arrays)
    json.dump(out, open(a.out, "w"), indent=1)
    for k, v in out["stats"].items():
        log(k, " ".join(f"{nm} {v[nm]['median']:.4g}" for nm in names))


def cmd_syn(a):
    """Refinements of a simulated set (scripts/uncert_align_sim.py) through abinitio.refine_particles with Refine3D's
    defaults (dynamic auto mask, particle scales, step down to 0.5 deg, convergence rule; no rescue: the start poses
    are the truth moved by |N(0, start_err)| deg and N(0, 1 A) shifts), scored against the truth: FSC to the true map in
    the envelope mask, pose errors, weak-feature and fake-feature (in the start map only) densities.
    --frozen BASE: per seed the arm BASE is refined (or its saved end state reused), then every --arm runs ONE
    iteration from BASE's end state (its poses, half maps, noise spectrum, scales, mask and step)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import uncert_align_eval as ue
    from celeris import uncertalign as ua
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    s_, clf, tr, mp = ue.load(a.sim, 0, os.path.join(a.work, "session"))
    dev = clf.dev
    train = np.nonzero(~tr["heldout"])[0]
    if a.n_train and a.n_train < len(train):
        train = np.sort(np.random.default_rng(0).choice(train, a.n_train, replace=False))
    idx = torch.as_tensor(train)
    box_a, b = clf.box_a, clf.bmax
    mask = ue.envelope_mask(mp, dev)
    truth = torch.as_tensor(mp["truth"], device=dev)
    fake = torch.as_tensor(mp["fake"], device=dev)
    solvent = (1 - (mask > 0.01).float()) * ab.sphere_mask(b, 0.47 * b, 2.0, dev)
    _, scale_t = ue.truth_sigma(clf, np.nonzero(tr["heldout"])[0], tr, truth, mask, box_a, b / 2 - 1)
    bands = [(20, 8), (8, 5), (5, 4), (4, 3.4)]
    A_t = torch.as_tensor(tr["A"][train]).float()
    t_t = torch.as_tensor(tr["t"][train]).float()
    m_flex, m_weak, m_fake = (torch.as_tensor(mp[k], device=dev) for k in ("m_flex", "m_weak", "m_fake"))
    done = set()
    if os.path.exists(a.out):
        done = {(json.loads(l)["arm"], json.loads(l)["seed"]) for l in open(a.out) if l.strip()}

    def opts(kw, seed):
        half = torch.as_tensor(np.random.default_rng(seed).permutation(len(train)) % 2)
        o = dict(sym="C1", n_iter=10, res_start=a.start_res, step_min=0.5, solvent_mask="auto",
                 particle_scale=True, subpixel=True, rescue_frac=0.0, pad=2, half=half, log=log)
        o.update({k: (bool(v) if k == "subpixel" else v) for k, v in kw.items()})
        return o

    def run(label, kw, seed, A0, t0, inits, resume=None):
        o = opts(kw, seed)
        soft_noise = o.pop("soft_noise", None)   # research: "best" = noise / scales from the best pose's residual
        if resume is not None:
            o["n_iter"] = 1
            ab.RESUME = resume
        gpu.reset_peak_memory_stats(dev)
        t1 = time.time()
        ab.SOFT_NOISE = soft_noise
        maps, A, t, z, fscs, res, vols = ab.refine_particles(clf, idx, A0.clone(), t0.clone(), inits, **o)
        ab.RESUME = None
        sec = time.time() - t1
        peak = gpu.max_memory_allocated(dev) / 1e9
        h1, h2 = vols[0][0].real(), vols[0][1].real()
        merged = 0.5 * (h1 + h2)
        f_t, ct = ue.fsc_bands(merged, truth, mask, box_a, bands)
        f_h, ch = ue.fsc_bands(h1, h2, mask, box_a, bands)
        # half-map FSC vs agreement with the truth: sqrt(2 FSC_half / (1 + FSC_half)) is the FSC of the merged map
        # with a noise-free truth the halves predict; predicted - measured > 0 = the halves claim more than is there
        chp = np.sqrt(2 * np.clip(ch, 0, 1) / (1 + np.clip(ch, 0, 1)))
        infl = {}
        for lo, hi in bands:
            k0, k1 = int(math.ceil(box_a / lo)), int(math.floor(box_a / hi))
            infl[f"{lo:g}-{hi:g}"] = round(float(np.mean(chp[k0:k1 + 1] - ct[k0:k1 + 1])), 4)
        # density outside the truth's support (the truth is 0 there): the merged map scaled to the truth by least
        # squares in the envelope; squared error outside / inside, relative to the truth's power inside; full band
        # and low-passed to 8 A (false features rather than noise)
        def lp8(v):
            n_ = v.shape[0]
            k_ = torch.fft.fftfreq(n_, d=box_a / n_, device=v.device)
            kx_ = torch.fft.rfftfreq(n_, d=box_a / n_, device=v.device)
            s2_ = k_[:, None, None] ** 2 + k_[None, :, None] ** 2 + kx_[None, None, :] ** 2
            return torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-s2_ * 64.0 / 2), s=v.shape)
        dens = {}
        for nm_, (mv, tv) in dict(full=(merged, truth), lp8=(lp8(merged), lp8(truth))).items():
            sc_ = float((mv * tv * mask).sum() / (mv * mv * mask).sum())
            p_in = float((tv * tv * mask).sum())
            dens[f"err_in_{nm_}"] = round(float(((sc_ * mv - tv) ** 2 * mask).sum()) / p_in, 5)
            dens[f"err_out_{nm_}"] = round(float(((sc_ * mv - tv) ** 2 * solvent).sum()) / p_in, 5)
            dens[f"pos_out_{nm_}"] = round(float((torch.clamp(sc_ * mv - tv, min=0) ** 2 * solvent).sum()) / p_in, 5)
        e = ua.angle_deg(A.cpu(), A_t)
        te = (t.cpu() - t_t).norm(dim=1)
        s2_, s2b = ab.refine_particles.last_sigma2, {}     # the last search's noise spectrum, band means
        if s2_ is not None:
            for lo, hi in bands:
                k0, k1 = int(math.ceil(box_a / lo)), min(int(math.floor(box_a / hi)), len(s2_) - 1)
                s2b[f"{lo:g}-{hi:g}"] = float(s2_[k0:k1 + 1].float().mean())
        # the gauge: a refinement is free to turn the whole reconstruction (C1); the mean rotation between the found
        # and the true poses (A = A_t G or G A_t, whichever leaves less), the pose error without it, and the map
        # aligned onto the truth (local search) before its FSC
        from scipy.spatial.transform import Rotation as Rot_
        from celeris import voltools as vt_
        Ae_, At_ = A.cpu().double().numpy(), A_t.double().numpy()
        gauge = None
        for side_, D_ in (("right", np.einsum("nji,njk->nik", At_, Ae_)), ("left", np.einsum("nij,nkj->nik", Ae_, At_))):
            G_ = Rot_.from_matrix(D_).mean().as_matrix()
            Ac_ = np.einsum("nij,jk->nik", At_, G_) if side_ == "right" else np.einsum("ij,njk->nik", G_, At_)
            e_g = ua.angle_deg(torch.as_tensor(Ae_).float(), torch.as_tensor(Ac_).float())
            if gauge is None or float(e_g.median()) < gauge["err_med"]:
                gauge = dict(side=side_, angle_deg=round(float(np.degrees(Rot_.from_matrix(G_).magnitude())), 4),
                             rotvec_deg=[round(float(v), 4) for v in np.degrees(Rot_.from_matrix(G_).as_rotvec())],
                             err_med=round(float(e_g.median()), 3), err_p90=round(float(e_g.quantile(0.9)), 3))
                G_best = G_
        # the map turned back by the poses' mean rotation (both senses tried: the better one is the gauge), and the
        # same transform with no rotation for the interpolation's own loss
        f_id, ct_id = ue.fsc_bands(vt_.transform_map(merged, torch.eye(3)).to(dev).float(), truth, mask,
                                   box_a, bands)
        best_g = None
        for Rg_ in (G_best, G_best.T):
            mg_ = vt_.transform_map(merged, torch.as_tensor(Rg_).float()).to(dev).float()
            f_g, ct_g = ue.fsc_bands(mg_, truth, mask, box_a, bands)
            if best_g is None or f_g["4-3.4"] > best_g[0]["4-3.4"]:
                best_g = (f_g, ct_g, ue.region_corr(mg_, truth, mask * (1 - m_flex), box_a, 8, 4))
            del mg_
        gauge.update(fsc_truth_interp=f_id, fsc_truth_turned=best_g[0], core_corr_turned=best_g[2],
                     inflation_turned={f"{lo:g}-{hi:g}": round(float(np.mean(
                         chp[int(math.ceil(box_a / lo)):int(math.floor(box_a / hi)) + 1]
                         - best_g[1][int(math.ceil(box_a / lo)):int(math.floor(box_a / hi)) + 1])), 4) for lo, hi in bands})
        gauge["shift_mean_a"] = [round(float(v), 3) for v in (t.cpu() - t_t).mean(0)]
        al_ = vt_.align_maps(merged, truth, box_a / b, check_hand=False, mask=mask, local=True, max_angle_deg=3.0,
                             max_shift_a=3.0, log=lambda *x_: None)
        f_ta, ct_a = ue.fsc_bands(al_["aligned"].to(dev).float(), truth, mask, box_a, bands)
        gauge.update(map_angle_deg=al_["angle_deg"], map_shift_a=[round(float(v), 3) for v in al_["t_a"]],
                     fsc_truth_aligned=f_ta,
                     inflation_aligned={f"{lo:g}-{hi:g}": round(float(np.mean(
                         chp[int(math.ceil(box_a / lo)):int(math.floor(box_a / hi)) + 1]
                         - ct_a[int(math.ceil(box_a / lo)):int(math.floor(box_a / hi)) + 1])), 4) for lo, hi in bands})
        del al_
        hist = ab.refine_particles.last_history
        row = dict(sim=a.sim, arm=label, sigma2_bands=s2b, gauge=gauge, seed=seed, settings=kw, frozen=a.frozen or None, n=len(train),
                   iters=len(hist), res=round(float(res[0]), 3), seconds=round(sec, 1), peak_gb=round(peak, 2),
                   err_med=round(float(e.median()), 3), err_p90=round(float(e.quantile(0.9)), 3),
                   shift_err_med=round(float(te.median()), 3), fsc_truth=f_t, fsc_halves=f_h, inflation=infl,
                   density=dens, core_corr_8_4=ue.region_corr(merged, truth, mask * (1 - m_flex), box_a, 8, 4),
                   weak_corr_10_5=ue.region_corr(merged, truth, m_weak, box_a, 10, 5),
                   weak_z=ue.site_z(merged, m_weak, solvent, box_a), fake_z=ue.site_z(merged, m_fake, solvent, box_a),
                   history=[{k: h.get(k) for k in ("it", "step", "res", "moved", "edge_mass", "soft")} for h in hist])
        r = ab.refine_particles
        state = dict(A=A.cpu(), t=t.cpu(), h1=h1.cpu(), h2=h2.cpu(), step=float(hist[-1]["step"]),
                     sigma2=r.last_sigma2, pscale=r.last_scale,
                     mask=None if r.last_mask is None else r.last_mask.cpu())
        del maps, vols, h1, h2, merged
        gpu.empty_cache()
        return row, state

    def write(row):
        with open(a.out, "a") as f:
            f.write(json.dumps(row, default=float) + "\n")
        log(json.dumps({k: v for k, v in row.items() if k != "history"}))

    for seed in [int(x) for x in a.seeds.split(",")]:
        A0, t0 = ue.start_poses(tr, train, a.start_err, 1.0, seed)
        start = ue.lowpass_real(truth * scale_t + a.fake * fake * scale_t, box_a / b, a.start_res)
        base = None
        if a.frozen:        # the converged base state, kept on disk per seed
            sp = os.path.join(a.work, f"syn_state_{a.frozen}_s{seed}.pt")
            if os.path.exists(sp):
                base = torch.load(sp)
            else:
                lab, kv = a.frozen.split(":", 1) if ":" in a.frozen else (a.frozen, "")
                row, base = run(lab, parse_kv(kv), seed, A0, t0, [start])
                row["frozen"] = None
                write(row)
                torch.save(base, sp)
        for spec in a.arm:
            label, kv = spec.split(":", 1) if ":" in spec else (spec, "")
            if (label, seed) in done:
                continue
            kw = parse_kv(kv)
            if base is None:
                row, _ = run(label, kw, seed, A0, t0, [start])
            else:
                res_ = dict(step=base["step"], sigma2=base["sigma2"], pscale=base["pscale"],
                            mask=[None if base["mask"] is None else base["mask"].to(dev)])
                row, _ = run(label, kw, seed, base["A"], base["t"], [(base["h1"].to(dev), base["h2"].to(dev))],
                             resume=res_)
            write(row)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("refine")
    r.add_argument("project")
    r.add_argument("--label", required=True)
    r.add_argument("--particles", required=True)
    r.add_argument("--poses", default="")
    r.add_argument("--reference", default="")
    r.add_argument("--sym", default="C1")
    r.add_argument("--common", default="")
    r.add_argument("--set", default="")
    r.add_argument("--frozen", default="")
    r.add_argument("--jitter", default="")
    r.add_argument("--work", required=True)
    r.add_argument("--out", required=True)
    s = sub.add_parser("score")
    s.add_argument("project")
    s.add_argument("--jobs", nargs="+", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--flip", action="store_true")
    s.add_argument("--mask-job", required=True)
    s.add_argument("--bands", nargs="+", default=["4.0,3.2", "3.5,2.8"])
    s.add_argument("--out", required=True)
    u = sub.add_parser("support")
    u.add_argument("project")
    u.add_argument("--base", required=True)
    u.add_argument("--label", required=True)
    u.add_argument("--particles", required=True)
    u.add_argument("--sym", default="C1")
    u.add_argument("--common", default="")
    u.add_argument("--fine", type=int, default=2)
    u.add_argument("--window", type=float, default=3.0)
    u.add_argument("--nested", default="1,1.5,2,2.5,3")
    u.add_argument("--temps", default="2,3")
    u.add_argument("--work", required=True)
    u.add_argument("--out", required=True)
    y = sub.add_parser("syn")
    y.add_argument("sim")
    y.add_argument("--arm", action="append", default=[])
    y.add_argument("--seeds", default="0")
    y.add_argument("--n-train", type=int, default=0)
    y.add_argument("--start-err", type=float, default=1.5)
    y.add_argument("--start-res", type=float, default=15.0)
    y.add_argument("--fake", type=float, default=1.0)
    y.add_argument("--frozen", default="")
    y.add_argument("--work", required=True)
    y.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    {"refine": cmd_refine, "score": cmd_score, "support": cmd_support, "syn": cmd_syn}[a.cmd](a)


if __name__ == "__main__":
    main()
