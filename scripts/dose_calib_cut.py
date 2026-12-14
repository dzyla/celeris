# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dose-split exposures of real particles for the dose-calibration study:
every particle of a Polish job cut again from its movie's frames at the Polish centres, with the MotionCtf job's
motion and the Polish job's per-particle tracks and per-frame weights, and summed over the odd frames (exposure A:
frames 1, 3, 5, ...) and the even frames (B: 2, 4, ...) apart - each frame weighted by the Polish job's fitted weight for
its own accumulated dose, so A + B is the Polish job's particle image (before its float16 rounding). Both are
normalised by the full image's background sd (as Polish normalises), Fourier-cropped to --box (same box in A) and stored
as spectra (rfft2, norm forward, complex64).

Shared preprocessing (motion, tracks and frame weights fitted on all frames, gain and defect pixels) is the same for
both exposures: the audit in scripts/dose_calib_eval.py measures what A and B share beyond the particle.

    python scripts/dose_calib_cut.py --project WORK/dose_calib/bgal --polish 34 \
        --out WORK/dose_calib/real/bgal --box 288

Writes spectraA.npy, spectraB.npy (N, box, box//2+1), particles.npz (uid, movie as mic, half, A (refinement poses),
t = 0 (the cuts are centred on the refined centres), ctf_p, kv, cs, q0, box_a, apix, align_radius_px), maps.npz
(the refinement's mask resampled to the box), info.json.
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
from celeris import gpu, picking as pk, polish as pol, preprocess as pp  # noqa: E402
from celeris.engine import freqs  # noqa: E402
from celeris.project import Project  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--project", required=True)
    ap.add_argument("--polish", type=int, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", type=int, default=288)
    ap.add_argument("--batch", type=int, default=24)
    ap.add_argument("--split", default="odd_even", choices=["odd_even", "pairs"])
    ap.add_argument("--no-stacks", action="store_true", help="the extraction's particle stacks are not on disk")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    dev = gpu.default()
    t0 = time.perf_counter()
    prj = Project(a.project)
    job = prj.job(a.polish)
    p = job.params
    mc = prj.job(p["micrographs"])
    rj = prj.job(p["refine"])
    if a.no_stacks:
        # only the movies were copied: the extraction's stacks (opened by polish._particles' job_source for the CTF
        # columns, which come from the star file, and the header's box / pixel size) are not read - the header values
        # are the extraction's own settings
        from celeris import sources
        ej = prj.job(p["particles"])
        bx = int(ej.params.get("box_px") or p["box"])
        sources.RelionSource._probe = lambda self: (bx, float(p["out_apix"]))
    P = pol._particles(prj, job, log=print)
    if P["optics_fit"] is not None:
        raise SystemExit("particles with fitted optics: not handled by this prototype")
    mic_apix = mc.params["apix"] * mc.params["bin"]
    box, out_apix = p["box"], p["out_apix"]
    bi = pk.source_box(box, mic_apix, out_apix)
    box_a = bi * mic_apix
    sgn = -1.0 if p.get("dark", True) else 1.0
    fw = np.load(job.find("frame_weights.npz"))
    W = torch.as_tensor(fw["weights"], device=dev).float()                 # (n_fr, NS) at bi
    assert int(fw["box"]) == bi, (int(fw["box"]), bi)
    n_fr = W.shape[0]
    fr_idx = np.arange(n_fr)
    inA = (fr_idx % 2 == 0) if a.split == "odd_even" else ((fr_idx % 4 == 0) | (fr_idx % 4 == 3))
    # the Polish job's per-particle tracks (by uid)
    tt = prj.table(job, "particles").read(["uid"] + [f"track_c{k}{x}" for k in range(3) for x in "xy"])
    o = np.argsort(tt["uid"])
    pos = np.searchsorted(tt["uid"][o], P["uid"]).clip(0, len(o) - 1)
    ok = tt["uid"][o[pos]] == P["uid"]
    print(f"[cut] {len(P['uid'])} particles of {rj.name}, {int(ok.sum())} with Polish tracks; {n_fr} frames, "
          f"A = {np.nonzero(inA)[0][:6].tolist()}..., box {bi} -> {a.box} ({box_a:.1f} A)", flush=True)
    keep = np.nonzero(ok)[0]
    cf = np.zeros((len(P["uid"]), 3, 2), np.float32)
    for k in range(3):
        for i, x in enumerate("xy"):
            cf[keep, k, i] = tt[f"track_c{k}{x}"][o[pos[keep]]]
    basis = pol._basis(n_fr, dev)
    fy, fx = freqs(bi, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)
    # (weights per shell up to the Polish job's working grid: its spectra were cropped after the cut - beyond it the
    # last shell's weight, past what any polished particle holds)
    shell = torch.round(kr).long().clamp(max=min(bi // 2, W.shape[1] - 1))
    wsum = W[:, shell]                                                      # (n, bi, bh)
    ky_1, kx_1 = fy / box_a, fx / box_a
    yy = (torch.arange(bi, device=dev) - bi // 2).float()
    rr = torch.sqrt(yy[:, None] ** 2 + yy[None, :] ** 2)
    bg = rr > min(0.55 * p["particle_a"] / mic_apix, 0.9 * bi / 2)
    b = a.box
    h = b // 2
    N = len(keep)
    XA = np.lib.format.open_memmap(os.path.join(a.out, "spectraA.npy"), mode="w+", dtype=np.complex64,
                                   shape=(N, b, h + 1))
    XB = np.lib.format.open_memmap(os.path.join(a.out, "spectraB.npy"), mode="w+", dtype=np.complex64,
                                   shape=(N, b, h + 1))
    row = {int(g): r for r, g in enumerate(keep)}
    mA = torch.as_tensor(inA, device=dev)
    movies = np.unique(P["movie"][keep])
    for mi, m in enumerate(movies):
        sel = keep[P["movie"][keep] == m]
        mic = pol._movie_frames(prj, mc, int(m), None, job=job, log=print)
        R = mic.frames()
        assert R.shape[0] == n_fr, (R.shape, n_fr)
        for i in range(0, len(sel), a.batch):
            j = sel[i:i + a.batch]
            pos_px = pol._frame_positions(mic, P["centre"][j], dev)
            X = pol._cut(R, pos_px, bi, sgn)                                    # (B, n, bi, bh)
            d = torch.einsum("nk,bkx->bnx", basis, torch.as_tensor(cf[j], device=dev))
            Y = X * wsum[None]
            Y *= torch.exp((2j * math.pi) * (d[..., 0, None] * kx_1))[..., None, :]
            Y *= torch.exp((2j * math.pi) * (d[..., 1, None] * ky_1))[..., None]
            SA, SB = Y[:, mA].sum(1), Y[:, ~mA].sum(1)
            del X, Y
            full = torch.fft.irfft2(SA + SB, s=(bi, bi), norm="forward")
            sd = full[:, bg].std(1).clamp_min(1e-6)
            SA, SB = SA / sd[:, None, None], SB / sd[:, None, None]
            SA[:, 0, 0] = 0
            SB[:, 0, 0] = 0
            if b != bi:
                SA, SB = pp.crop_half(SA, b, b), pp.crop_half(SB, b, b)
            rows = [row[int(g)] for g in j]
            XA[rows] = SA.cpu().numpy()
            XB[rows] = SB.cpu().numpy()
        del R, mic
        gpu.empty_cache()
        print(f"[cut] {mi + 1}/{len(movies)} micrographs, {time.perf_counter() - t0:.0f} s", flush=True)
    XA.flush()
    XB.flush()
    from celeris.jobs import map_to_box
    from celeris.maputil import read_mrc
    mask_f = rj.find("mask.mrc")
    mk, mk_apix = read_mrc(mask_f)
    mask = map_to_box(mk, mk_apix, b, box_a / b).clamp(0, 1).cpu().numpy()
    o_ = P["optics"]
    radius_px = min(1.5 * 0.5 * 1.25 * p["particle_a"] / (box_a / b), 0.5 * b - 2)
    np.savez(os.path.join(a.out, "particles.npz"), uid=P["uid"][keep], mic=P["movie"][keep], half=P["half"][keep],
             A=P["A"][keep].numpy(), t=np.zeros((N, 2), np.float32), ctf_p=P["ctf"][keep].numpy(),
             kv=o_.voltage_kv, cs=o_.cs_mm, q0=o_.q0, box_a=box_a, apix=box_a / b, align_radius_px=radius_px,
             centre=P["centre"][keep], frames_A=np.nonzero(inA)[0], frames_B=np.nonzero(~inA)[0])
    np.savez(os.path.join(a.out, "maps.npz"), mask=mask.astype(np.float32))
    info = dict(project=a.project, polish=job.name, refine=rj.name, n=N, box=b, box_src=bi, box_a=box_a,
                apix=box_a / b, frames=n_fr, split=a.split, kv=o_.voltage_kv, cs=o_.cs_mm, q0=o_.q0,
                optics_flags=dict(even_u4=list(o_.even_u4), phase_flip=o_.phase_flip, no_ctf=o_.no_ctf),
                seconds=round(time.perf_counter() - t0, 1))
    json.dump(info, open(os.path.join(a.out, "info.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
