# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Synthetic dose-split particle pairs for the dose-calibration study:
every particle is observed twice, as the dose-weighted sum of its odd frames (exposure A) and of its even
frames (exposure B), with independent noise (optionally a shared component of correlation rho, to test the A/B audit).

The phantom, its rendering and the views are scripts/uncert_align_sim.py's (rigid core of four lobes, a flexible lobe on
a hinge in 9 conformations, a weak feature; 40 % of the views within ~15 deg of one direction, --top-share). The frames
follow the Grant & Grigorieff (2015) exposure model: n_frames frames of dose_per_frame e/A^2, frame f's signal
attenuated by a_f(k) = exp(-D_f / (2 Ne(k))) at its mid-frame accumulated dose D_f, Ne(k) = 0.245 k^-1.665 + 2.81 e/A^2
(300 kV, k in 1/A), every frame the same white noise. Each subset S (A: frames 1, 3, 5, ...; B: 2, 4, 6, ...) is summed with
the matched-filter weights w_f(k) = a_f(k) / sqrt(mean over all frames of a_f(k)^2) (the normalisation MotionCor2 /
Polish use: the dose-weighted sum of all frames has the noise power of a plain sum), so

    y_S = T_S(k) c(k) e(t) P(R) + n_S,   T_S(k) = sum_{f in S} w_f a_f,   E|n_S|^2 = sigma1^2 sum_{f in S} w_f(k)^2

and y_A + y_B is the dose-weighted image of all frames (white noise). The frames themselves are not simulated (the
model is linear and Gaussian: the subset sums are exact). --noise is the noise sd over the signal sd of the full-dose
image (as uncert_align_sim's --noise); --bfactor an extra envelope of every image, not in the star file.

Written to OUT: particlesA.mrcs, particlesB.mrcs (float32), particles.star (CTF as given: the defocus with a per-micrograph
error, as uncert_align_sim), truth.npz (A, t, conformation, micrograph, top views, defocus, the dose parameters), maps.npz
(truth map, core / flexible-lobe / weak-feature masks: uncert_align_sim's), info.json.

    python scripts/dose_calib_sim.py --out WORK/dose_calib/sim/mid --n 12000 --noise 8 \
        --bfactor 40 [--rho 0.05] [--top-share 0.85]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import mrcfile
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from celeris import abinitio as ab, gpu  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs  # noqa: E402
from celeris.star import write_star  # noqa: E402
from uncert_align_sim import _rot_axis, fourier_crop3, lowpass3, phantom, render, sphere  # noqa: E402


def critical_exposure(k_inv_a: torch.Tensor, kv: float = 300.0) -> torch.Tensor:
    """Grant & Grigorieff 2015 critical exposure (e/A^2) at spatial frequency k (1/A); scaled for voltages other than 300
    kV as preprocess.exposure_voltage_factor does (beta^2 ratio)."""
    from celeris.preprocess import exposure_voltage_factor
    k = k_inv_a.clamp_min(1e-4)
    return (0.245 * k ** -1.665 + 2.81) * float(exposure_voltage_factor(kv))


def dose_curves(k_inv_a: torch.Tensor, n_frames: int, dose: float, kv: float = 300.0, split: str = "odd_even"):
    """Transfer T and noise factor V (E|n|^2 per unit frame noise) of the subsets at frequencies k (1/A):
    dict with T_A, T_B, V_A, V_B, T_full, V_full (V_full = n_frames: white)."""
    Ne = critical_exposure(k_inv_a, kv)
    D = (torch.arange(n_frames, dtype=torch.float32, device=k_inv_a.device) + 0.5) * dose          # mid-frame dose
    a = torch.exp(-D.reshape((-1,) + (1,) * k_inv_a.dim()) / (2 * Ne[None]))                       # (F, ...)
    w = a / torch.sqrt((a * a).mean(0, keepdim=True)).clamp_min(1e-12)
    idx = torch.arange(n_frames, device=k_inv_a.device)
    if split == "odd_even":
        inA = idx % 2 == 0                                   # frames 1, 3, 5, ... (0-based even indices)
    elif split == "pairs":                                   # 1, 4, 5, 8, 9, ...: balanced in accumulated dose
        inA = (idx % 4 == 0) | (idx % 4 == 3)
    else:
        raise ValueError(split)
    out = {}
    for name, m in (("A", inA), ("B", ~inA)):
        out[f"T_{name}"] = (w[m] * a[m]).sum(0)
        out[f"V_{name}"] = (w[m] * w[m]).sum(0)
    out["T_full"] = out["T_A"] + out["T_B"]
    out["V_full"] = out["V_A"] + out["V_B"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=12000)
    ap.add_argument("--box", type=int, default=96)
    ap.add_argument("--apix", type=float, default=1.5)
    ap.add_argument("--sim-box", type=int, default=128)
    ap.add_argument("--noise", type=float, default=8.0, help="noise sd / signal sd of the full-dose image")
    ap.add_argument("--flex-deg", type=float, default=8.0)
    ap.add_argument("--top-share", type=float, default=0.4)
    ap.add_argument("--defocus-err", type=float, default=250.0)
    ap.add_argument("--per-mic", type=int, default=100)
    ap.add_argument("--bfactor", type=float, default=0.0)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--dose", type=float, default=1.0, help="e/A^2 per frame")
    ap.add_argument("--split", default="odd_even", choices=["odd_even", "pairs"])
    ap.add_argument("--rho", type=float, default=0.0, help="correlation of the A and B noise (a shared component)")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--phantom-seed", type=int, default=11)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)
    dev = gpu.default()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ph_ = phantom(a.phantom_seed)
    b, bs = a.box, a.sim_box
    box_a = b * a.apix
    apix_s = box_a / bs
    angles = np.linspace(-2 * a.flex_deg, 2 * a.flex_deg, 9)
    w_conf = np.exp(-0.5 * (angles / max(a.flex_deg, 1e-6)) ** 2)
    w_conf /= w_conf.sum()
    flex_sets = [(ph_["flex"] - ph_["hinge"]) @ _rot_axis(ph_["axis"], d).T + ph_["hinge"] for d in angles]
    core_s = render(ph_["core"], 30.0, 1.0, bs, apix_s, dev) + render(ph_["weak"], 40.0, 0.5, bs, apix_s, dev)
    flex_s = [render(f, 60.0, 1.0, bs, apix_s, dev) for f in flex_sets]
    vols = []
    for f in [core_s] + flex_s:
        V = ab.Volume(bs, dev, pad=2, grid_correct=True)
        V.set_real(f)
        vols.append(V)
    N = a.n
    conf = rng.choice(len(angles), size=N, p=w_conf)
    top = rng.random(N) < a.top_share
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, N)))
    tilt[top] = np.abs(rng.normal(0, 15.0, top.sum()))
    rot = rng.uniform(-180, 180, N)
    psi = rng.uniform(-180, 180, N)
    A = ab.euler_to_matrix(torch.tensor(rot, dtype=torch.float32), torch.tensor(tilt, dtype=torch.float32),
                           torch.tensor(psi, dtype=torch.float32))
    t = rng.uniform(-3, 3, (N, 2)).astype(np.float32)
    n_mic = int(math.ceil(N / a.per_mic))
    mic = np.repeat(np.arange(n_mic), a.per_mic)[:N]
    rng.shuffle(mic)
    df_mic = rng.uniform(8000, 25000, n_mic)
    ast_mic = rng.uniform(0, 300, n_mic)
    ang_mic = rng.uniform(0, 180, n_mic)
    err_mic = rng.normal(0, a.defocus_err, n_mic)
    dU = df_mic[mic] + ast_mic[mic] / 2
    dV = df_mic[mic] - ast_mic[mic] / 2
    ang = ang_mic[mic]
    optics = Optics(300.0, 2.7, 0.07)
    p_true = torch.tensor(np.stack([dU, dV, ang, np.zeros(N), np.full(N, a.bfactor), np.ones(N)], 1),
                          dtype=torch.float32)
    fy, fx = freqs(b, dev)
    kr = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / box_a                      # 1/A
    dc = dose_curves(kr, a.frames, a.dose, 300.0, a.split)
    ph = 2 * math.pi / box_a
    chunk = 500
    # pass 1: the full-dose signal's sd (sets the noise level); pass 2: the images
    sig_var = []
    gen = torch.Generator(device=dev).manual_seed(a.seed + 7)

    def signal(sl):
        Ai = A[sl].to(dev)
        P = vols[0].project(Ai)
        cf = torch.as_tensor(conf[sl], device=dev)
        for c in range(len(angles)):
            m = cf == c
            if m.any():
                P[m] = P[m] + vols[1 + c].project(Ai[m])
        P = torch.cat([P[:, :b // 2, :b // 2 + 1], P[:, bs - b // 2:, :b // 2 + 1]], 1)
        ctf = ctf_2d(p_true[sl].to(dev), optics, fy, fx, box_a)
        tt = torch.as_tensor(t[sl], device=dev)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        return P * ctf * e
    for i in range(0, N, chunk):
        s = signal(slice(i, min(N, i + chunk)))
        sig_var.append(float(torch.fft.irfft2(s * dc["T_full"], s=(b, b), norm="forward").var()))
    s_sd = math.sqrt(float(np.mean(sig_var)))
    # per-coefficient noise power of the full image: (noise x signal sd)^2 / b^2 (rfft2 norm forward of white noise);
    # frame noise sigma1^2 = that / n_frames (V_full = n_frames)
    nz2_frame = (a.noise ** 2) / (b * b) / a.frames
    sA = torch.sqrt(nz2_frame * dc["V_A"]) * b                     # x rfft2(white unit, forward) (var 1 / b^2)
    sB = torch.sqrt(nz2_frame * dc["V_B"]) * b
    paths = {k: os.path.join(a.out, f"particles{k}.mrcs") for k in "AB"}
    mm = {k: mrcfile.new_mmap(paths[k], shape=(N, b, b), mrc_mode=2, overwrite=True) for k in "AB"}
    r = math.sqrt(max(a.rho, 0.0))
    q = math.sqrt(max(1.0 - a.rho, 0.0))
    for i in range(0, N, chunk):
        sl = slice(i, min(N, i + chunk))
        s = signal(sl) / s_sd
        n = s.shape[0]

        def white():
            return torch.fft.rfft2(torch.randn((n, b, b), device=dev, generator=gen), norm="forward")
        eA, eB = white(), white()
        if a.rho > 0:
            eC = white()
            eA, eB = q * eA + r * eC, q * eB + r * eC
        yA = s * dc["T_A"] + sA * eA
        yB = s * dc["T_B"] + sB * eB
        mm["A"].data[sl] = torch.fft.irfft2(yA, s=(b, b), norm="forward").cpu().numpy()
        mm["B"].data[sl] = torch.fft.irfft2(yB, s=(b, b), norm="forward").cpu().numpy()
    for k in "AB":
        mm[k].voxel_size = a.apix
        mm[k].close()
    given = df_mic[mic] + err_mic[mic]
    df = pd.DataFrame(dict(
        rlnImageName=[f"{i + 1:06d}@particlesA.mrcs" for i in range(N)],
        rlnMicrographName=[f"mic{m_:04d}.mrc" for m_ in mic],
        rlnDefocusU=given + ast_mic[mic] / 2, rlnDefocusV=given - ast_mic[mic] / 2, rlnDefocusAngle=ang,
        rlnVoltage=300.0, rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.07, rlnImagePixelSize=a.apix,
        rlnPhaseShift=0.0))
    write_star(os.path.join(a.out, "particles.star"), {"particles": df})
    np.savez(os.path.join(a.out, "truth.npz"), A=A.numpy(), t=t, conf=conf, conf_deg=angles, w_conf=w_conf,
             defocus_true=np.stack([dU, dV, ang], 1), defocus_given=df[["rlnDefocusU", "rlnDefocusV"]].to_numpy(),
             mic=mic, top=top, hinge=ph_["hinge"], axis=ph_["axis"], signal_sd=s_sd, bfactor=a.bfactor,
             frames=a.frames, dose=a.dose, split=a.split, rho=a.rho, noise=a.noise)
    pc = torch.as_tensor(np.bincount(conf, minlength=len(angles)) / N, dtype=torch.float32)
    flex_mean = sum(float(pc[c]) * flex_s[c] for c in range(len(angles)))
    truth = fourier_crop3(core_s + flex_mean, b) / s_sd
    core = fourier_crop3(core_s, b) / s_sd
    flexm = fourier_crop3(flex_mean, b) / s_sd
    m_flex = sphere(b, a.apix, ph_["flex_c"], 18.0, 4.0, dev)
    m_weak = sphere(b, a.apix, ph_["weak_c"], 5.0, 2.0, dev)
    m_fake = sphere(b, a.apix, ph_["fake_c"], 5.0, 2.0, dev)
    fake_map = fourier_crop3(render(ph_["fake"], 40.0, 0.5, bs, apix_s, dev), b) / s_sd
    np.savez(os.path.join(a.out, "maps.npz"), truth=truth.cpu().numpy(), core=core.cpu().numpy(),
             flex=flexm.cpu().numpy(), m_flex=m_flex.cpu().numpy(), m_weak=m_weak.cpu().numpy(),
             m_fake=m_fake.cpu().numpy(), fake=fake_map.cpu().numpy(), apix=a.apix)
    with mrcfile.new(os.path.join(a.out, "truth.mrc"), overwrite=True) as m:
        m.set_data(truth.cpu().numpy().astype(np.float32))
        m.voxel_size = a.apix
    k3 = torch.tensor([1 / 20, 1 / 8, 1 / 5, 1 / 4, 1 / 3.4], device=dev)
    dk = dose_curves(k3, a.frames, a.dose, 300.0, a.split)
    info = dict(vars(a), n_mic=n_mic, signal_sd=s_sd, top_particles=int(top.sum()),
                T_B_over_T_A={f"{1 / float(k):.1f}": round(float(dk['T_B'][i] / dk['T_A'][i]), 4) for i, k in enumerate(k3)},
                T_full_rel={f"{1 / float(k):.1f}": round(float(dk['T_full'][i] / a.frames), 4) for i, k in enumerate(k3)})
    with open(os.path.join(a.out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
