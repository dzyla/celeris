# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Synthetic particles for the uncertainty-aware alignment study.

A pseudo-atomic phantom with a known answer: a rigid core of four lobes (random atoms, B 30 A^2), a flexible lobe on a
hinge (B 60 A^2; every particle has its own hinge angle, drawn from N(0, flex_deg) and rendered at one of 9 discrete
angles), and a weak ligand-like feature (20 atoms at occupancy 0.5, B 40 A^2) on the core's surface. Projections are
made at an oversampled box (sim_box at the same physical size) by abinitio.Volume (pad 2, gridding-corrected), Fourier
cropped to the output box, shifted, multiplied by the CTF (engine.ctf_2d, 300 kV, Cs 2.7 mm, amplitude contrast 0.07,
defocus 0.8-2.5 um per micrograph) and white Gaussian noise is added. The view distribution is uneven: a share
`top_share` of the particles views within ~15 deg (sd) of one direction, the rest uniform. The star file carries each
micrograph's defocus with an error (N(0, defocus_err) A per micrograph, the same for U and V) - the refinement sees the
wrong defocus; the true one is in truth.npz.

Written to OUT: particles.mrcs, particles.star, truth.npz (A, t, conformation, defocus true / given, micrograph,
held-out flags, the hinge), maps.npz (ensemble-mean truth map at the output box, core only, flexible-lobe ensemble,
masks of the core / flexible lobe / weak feature / a fake-feature site, a fake feature map), truth.mrc.

    python scripts/uncert_align_sim.py --out WORK/uncert_align/sim/s20k --n 22000 \
        --heldout 2000 --noise 1.0 --seed 1 [--lowpass-truth 6.0]

--lowpass-truth A: the particles carry no signal finer than A (noise-substitution test: the truth map is low-passed
there before projection; the evaluation then looks for map content beyond A that only bias can make).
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
from celeris import abinitio as ab, gpu  # noqa: E402
from celeris.engine import Optics, ctf_2d, freqs  # noqa: E402
from celeris.star import write_star  # noqa: E402

DENSITY = 0.06          # atoms per A^3 (protein: ~0.06 heavy atoms per A^3)


def _ellipsoid_atoms(rng, centre, radii, n_per_a3=DENSITY):
    radii = np.asarray(radii, float)
    vol = 4.0 / 3.0 * math.pi * radii.prod()
    n = int(vol * n_per_a3)
    out = []
    while len(out) < n:
        p = rng.uniform(-1, 1, (2 * n, 3))
        p = p[(p ** 2).sum(1) <= 1.0]
        out.extend(list(p * radii + centre))
    return np.asarray(out[:n])


def _rot_axis(axis, deg):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    a = math.radians(deg)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(a) * K + (1 - math.cos(a)) * K @ K


def render(xyz, b_fac, occ, box, apix, dev):
    """Atoms (x, y, z in A from the box centre) as Gaussians of B b_fac (plus a 0.5 A^2 point-spread floor) on a box^3
    grid of apix: trilinear splat of the points, then the Gaussian in Fourier space with the splat's sinc^2 divided out.
    Map (z, y, x), centre at box // 2."""
    p = torch.as_tensor(xyz, dtype=torch.float32, device=dev) / apix + box // 2        # (n, 3) x, y, z voxels
    w = torch.as_tensor(np.broadcast_to(occ, (len(xyz),)).copy(), dtype=torch.float32, device=dev)
    g = torch.zeros(box * box * box, device=dev)
    p0 = torch.floor(p)
    f = p - p0
    p0 = p0.long()
    for dz in (0, 1):
        for dy in (0, 1):
            for dx in (0, 1):
                ix, iy, iz = p0[:, 0] + dx, p0[:, 1] + dy, p0[:, 2] + dz
                ok = (ix >= 0) & (ix < box) & (iy >= 0) & (iy < box) & (iz >= 0) & (iz < box)
                ww = w * (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                g.index_add_(0, torch.where(ok, (iz * box + iy) * box + ix, 0), torch.where(ok, ww, 0.0))
    g = g.reshape(box, box, box)
    F = torch.fft.rfftn(g)
    k = torch.fft.fftfreq(box, d=apix, device=dev)
    kx = torch.fft.rfftfreq(box, d=apix, device=dev)
    s2 = k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2
    sinc2 = (torch.special.sinc(k * apix)[:, None, None] * torch.special.sinc(k * apix)[None, :, None]
             * torch.special.sinc(kx * apix)[None, None, :]) ** 2
    F = F * torch.exp(-(b_fac + 0.5) * s2 / 4) / sinc2.clamp_min(0.05)
    return torch.fft.irfftn(F, s=(box, box, box))


def fourier_crop3(v, b):
    """Real map v (n^3) Fourier-cropped to b^3 (same physical box), values kept (mean preserved)."""
    n = v.shape[0]
    F = torch.fft.fftshift(torch.fft.fftn(v))
    c, h = n // 2, b // 2
    Fc = F[c - h:c - h + b, c - h:c - h + b, c - h:c - h + b]
    return torch.fft.ifftn(torch.fft.ifftshift(Fc)).real * (b / n) ** 3


def lowpass3(v, apix, res):
    n = v.shape[0]
    k = torch.fft.fftfreq(n, d=apix, device=v.device)
    kx = torch.fft.rfftfreq(n, d=apix, device=v.device)
    s = torch.sqrt(k[:, None, None] ** 2 + k[None, :, None] ** 2 + kx[None, None, :] ** 2)
    w = 0.5 * (1 + torch.cos(math.pi * ((s * res - 0.95) / 0.1).clamp(0, 1)))      # raised-cosine edge at 1 / res
    return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)


def phantom(seed=11):
    """Atom groups of the phantom (A from the centre): core, flexible lobe (+ hinge point and axis), weak feature,
    fake-feature site (not in the truth)."""
    rng = np.random.default_rng(seed)
    lobes = [((-8, 5, 2), (26, 21, 18)), ((18, -10, -5), (19, 16, 21)), ((-5, -19, 13), (16, 15, 14)),
             ((3, 13, -19), (17, 14, 12))]
    core = np.concatenate([_ellipsoid_atoms(rng, np.array(c, float), r) for c, r in lobes])
    flex_c = np.array([38.0, 22.0, 8.0])
    flex = _ellipsoid_atoms(rng, flex_c, (14, 12, 13))
    hinge = np.array([27.0, 13.0, 5.0])
    axis = np.array([0.3, -0.5, 0.8])
    weak_c = np.array([-14.0, 25.0, 19.0])
    weak = weak_c + rng.normal(0, 1.6, (20, 3))
    fake_c = np.array([-30.0, -10.0, -16.0])
    fake = fake_c + rng.normal(0, 1.6, (20, 3))
    return dict(core=core, flex=flex, hinge=hinge, axis=axis, weak=weak, weak_c=weak_c, fake=fake, fake_c=fake_c,
                flex_c=flex_c)


def sphere(box, apix, centre_a, radius_a, edge_a, dev):
    r = (torch.arange(box, device=dev, dtype=torch.float32) - box // 2) * apix
    z, y, x = torch.meshgrid(r, r, r, indexing="ij")
    d = torch.sqrt((x - centre_a[0]) ** 2 + (y - centre_a[1]) ** 2 + (z - centre_a[2]) ** 2)
    return (0.5 * (1 + torch.cos(math.pi * ((d - radius_a) / edge_a).clamp(0, 1)))).float()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=22000)
    ap.add_argument("--heldout", type=int, default=2000)
    ap.add_argument("--box", type=int, default=96)
    ap.add_argument("--apix", type=float, default=1.5)
    ap.add_argument("--sim-box", type=int, default=128)
    ap.add_argument("--noise", type=float, default=1.0, help="noise sd relative to the CTF-modulated projections' sd")
    ap.add_argument("--flex-deg", type=float, default=8.0)
    ap.add_argument("--top-share", type=float, default=0.4)
    ap.add_argument("--defocus-err", type=float, default=250.0)
    ap.add_argument("--per-mic", type=int, default=100)
    ap.add_argument("--lowpass-truth", type=float, default=0.0)
    ap.add_argument("--bfactor", type=float, default=0.0, help="envelope B-factor (A^2) of every image, not in the star")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--phantom-seed", type=int, default=11)
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1)                     # the machine's GPU ledger (shared GPUs): waits for a slot
    dev = gpu.default()
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    ph_ = phantom(a.phantom_seed)
    b, bs = a.box, a.sim_box
    box_a = b * a.apix
    apix_s = box_a / bs
    # flexible conformations: 9 hinge angles, particles drawn from N(0, flex_deg) and put at the nearest one
    angles = np.linspace(-2 * a.flex_deg, 2 * a.flex_deg, 9)
    w_conf = np.exp(-0.5 * (angles / max(a.flex_deg, 1e-6)) ** 2)
    w_conf /= w_conf.sum()
    flex_sets = [(ph_["flex"] - ph_["hinge"]) @ _rot_axis(ph_["axis"], d).T + ph_["hinge"] for d in angles]
    core_s = render(ph_["core"], 30.0, 1.0, bs, apix_s, dev) + render(ph_["weak"], 40.0, 0.5, bs, apix_s, dev)
    flex_s = [render(f, 60.0, 1.0, bs, apix_s, dev) for f in flex_sets]
    if a.lowpass_truth > 0:
        core_s = lowpass3(core_s, apix_s, a.lowpass_truth)
        flex_s = [lowpass3(f, apix_s, a.lowpass_truth) for f in flex_s]
    vols = []
    for f in [core_s] + flex_s:
        V = ab.Volume(bs, dev, pad=2, grid_correct=True)
        V.set_real(f)
        vols.append(V)
    N = a.n
    conf = rng.choice(len(angles), size=N, p=w_conf)
    # views: top_share within ~15 deg of +z (tilt small), the rest uniform; rot, psi uniform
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
    ph = 2 * math.pi / box_a
    imgs = np.empty((N, b, b), np.float32)
    sig_var = []
    chunk = 500
    for i in range(0, N, chunk):
        sl = slice(i, min(N, i + chunk))
        Ai = A[sl].to(dev)
        P = vols[0].project(Ai)
        cf = torch.as_tensor(conf[sl], device=dev)
        for c in range(len(angles)):
            m = cf == c
            if m.any():
                P[m] = P[m] + vols[1 + c].project(Ai[m])
        # Fourier crop sim box -> output box (forward-normalised spectra: same values at the same frequencies)
        P = torch.cat([P[:, :b // 2, :b // 2 + 1], P[:, bs - b // 2:, :b // 2 + 1]], 1)
        ctf = ctf_2d(p_true[sl].to(dev), optics, fy, fx, box_a)
        tt = torch.as_tensor(t[sl], device=dev)
        e = torch.exp(-1j * ph * (fx[None, None, :] * tt[:, 0, None, None] + fy[None, :, None] * tt[:, 1, None, None]))
        img = torch.fft.irfft2(P * ctf * e, s=(b, b), norm="forward")
        sig_var.append(float(img.var()))
        imgs[sl] = img.cpu().numpy()
    s_sd = math.sqrt(float(np.mean(sig_var)))
    noise_sd = a.noise * s_sd
    imgs = imgs / s_sd
    imgs += (rng.standard_normal(imgs.shape) * a.noise).astype(np.float32)
    with mrcfile.new(os.path.join(a.out, "particles.mrcs"), overwrite=True) as m:
        m.set_data(imgs)
        m.voxel_size = a.apix
    del imgs
    given = df_mic[mic] + err_mic[mic]
    df = pd.DataFrame(dict(
        rlnImageName=[f"{i + 1:06d}@particles.mrcs" for i in range(N)],
        rlnMicrographName=[f"mic{m_:04d}.mrc" for m_ in mic],
        rlnDefocusU=given + ast_mic[mic] / 2, rlnDefocusV=given - ast_mic[mic] / 2, rlnDefocusAngle=ang,
        rlnVoltage=300.0, rlnSphericalAberration=2.7, rlnAmplitudeContrast=0.07, rlnImagePixelSize=a.apix,
        rlnPhaseShift=0.0))
    write_star(os.path.join(a.out, "particles.star"), {"particles": df})
    held = np.zeros(N, bool)
    held[N - a.heldout:] = True
    np.savez(os.path.join(a.out, "truth.npz"), A=A.numpy(), t=t, conf=conf, conf_deg=angles, w_conf=w_conf,
             defocus_true=np.stack([dU, dV, ang], 1), defocus_given=df[["rlnDefocusU", "rlnDefocusV"]].to_numpy(),
             mic=mic, heldout=held, top=top, hinge=ph_["hinge"], axis=ph_["axis"], noise_sd=noise_sd, signal_sd=s_sd)
    # truth maps at the output box: the ensemble mean (what a perfect reconstruction converges to), core only, flex
    pc = torch.as_tensor(np.bincount(conf, minlength=len(angles)) / N, dtype=torch.float32)
    flex_mean = sum(float(pc[c]) * flex_s[c] for c in range(len(angles)))
    truth_s = core_s + flex_mean
    truth = fourier_crop3(truth_s, b)
    core = fourier_crop3(core_s, b)
    flexm = fourier_crop3(flex_mean, b)
    # the images were divided by s_sd: the maps likewise (their projections at box b differ from the images by one
    # global factor from the boxes; the evaluation fits it)
    truth, core, flexm = truth / s_sd, core / s_sd, flexm / s_sd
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
    info = dict(vars(a), n_mic=n_mic, signal_sd=s_sd, noise_sd_rel=a.noise, atoms_core=len(ph_["core"]),
                atoms_flex=len(ph_["flex"]), top_particles=int(top.sum()))
    with open(os.path.join(a.out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
