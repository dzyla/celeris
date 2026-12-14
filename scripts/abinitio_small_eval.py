# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Synthetic tier-0 suite for ab initio of small particles (30-100 kDa): stacks simulated from public PDB models, the
difficulty of each stack measured at the true poses, and InitialModel's random-start SGD (and the route after it) scored
against the true map.

usage:
  abinitio_small_eval.py simulate MODEL OUTDIR [--chains A,B] [--het ATP,MN] [--n 20000] [--box 128] [--apix 1.117]
                         [--snr 0.01] [--bfac 60] [--lowband 0] [--lowres 20] [--seed 0] [--sim-box 256]
  abinitio_small_eval.py truth SIMDIR [--n 0]
  abinitio_small_eval.py run SIMDIR OUTDIR [--arm default|hr|band-standard|band-high] [--truth-start] [--seeds 0,1,2]
                         [--stage sgd|full] [--rounds N] [--res R0,R1] [--max-res R] [--batch B0,B1]
                         [--sgd JSON] [--prm JSON] [--trace] [--store-bits 0|8] [--no-window] [--tag x]
                         [--place N] [--from-map MRC] [--align-circle F]
  abinitio_small_eval.py suite ROOT [--models pka,hb] [--stacks s01,s06,s03,s02] [--arms default,hr]
                         [--truth-start] [--seeds 0,1,2]

MODEL: a PDB id (downloaded from RCSB into OUTDIR/../dl) or an mmCIF / PDB file. The two models of the suite: "pka" =
1ATP (PKA catalytic subunit + PKI peptide + ATP / Mn, ~41 kDa, protein + ATP + MN atoms, as the iPKAc of Kim, Li and
Clarke 2025) and "hb" = 1A3N chains A + B with their hemes (haemoglobin alpha-beta dimer, ~32 kDa).

simulate: the model's map (modelval.model_map, 5-Gaussian scattering factors) at apix in a box of box pixels ->
truth.mrc; n particles at uniformly random views, in-plane angles and 2 A rms shifts, CTF at 200 kV (defocus 0.8 - 2.0
um, astigmatism 200 A rms), envelope exp(-B k^2 / 4) with B = --bfac, white Gaussian noise at a box-wide variance SNR
(--snr), and with --lowband F also Gaussian low-pass noise of F x the white variance (half amplitude at about --lowres A)
- a stand-in for the low-resolution background (ice thickness, neighbours, micelle) that makes a small particle's low
band unreliable. Writes particles.mrcs, particles.star (RELION 3.1), truth.npz (rot / tilt / psi / shift_a) and
info.json (atoms, mass, extent, the settings).

truth: half maps of the particles at their true poses (odd / even), unmasked FSC: how much signal the stack holds per
shell (the limit any ab initio can reach). Writes truth_fsc.json. --sim-box B: every image made in a box of B pixels
(projection, CTF, shift) and its centre cut out, so the CTF-delocalised signal leaves the box as in a micrograph
instead of wrapping round it (the default: the images made in the box itself, periodic).

run: the particles loaded as the 3D jobs load them (image_mask_a -1, nyquist_margin 1; --store-bits 8 = the packed int8
spectra of jobs.session_3d), then for every seed one SGD (sgd3d.sgd_from_random through _best_of_starts with one start)
or, --stage full, the whole InitialModel route from particles (sgd3d.run_particles: SGD, placement, refinement). Arms:
"default" = InitialModel's SGD (80 rounds, d / 8 -> 10 A, data to 6 A); "hr" = 80 rounds, 5 -> 3.5 A, data to 3.3 A,
nothing else changed (the high-resolution band of section 3 of the plan); "band-standard" / "band-high" = the
InitialModel `band` setting through sgd3d.band_settings (the job's own mapping). --truth-start: the SGD starts from the
true map low-passed to the first round's resolution (RandomStart.init_map): a right start must stay right. --sgd: a JSON
object of RandomStart fields (e.g. '{"center": false}'); --prm: one of AbinitioParams fields (--stage full). --trace:
the SGD map's cc with the truth every 20 rounds. --align-circle F: the alignment circle's radius / the particle mask
radius (Classifier2D.align_circle; 0 none; default the arm's: InitialModel's rule for band-standard / band-high, else
the engine's 1.5). --no-window: the images loaded without the 3D jobs' box-edge window and
aligned without the alignment circle (engine.WINDOW_MIN_BOX, Classifier2D._fetch_align) - a diagnostic: in these
periodic simulations the CTF-delocalised signal wraps round the box, which a real micrograph's box does not hold. Each
map is scored by compare_maps.py (rotation, translation and hand searched): "cc" = the fold search's best correlation
(>= 0.7: right fold; wrong maps read 0.25-0.47 on these stacks), "fsc05" / "fsc0143" = FSC with the truth after
alignment, "hand" = which hand fitted. --place N (--stage sgd): N particles placed in the SGD's map (sgd3d._place,
the run's RandomStart) and their poses scored against the true ones after the one rotation that fits most of them,
either hand (pose_errors: median error, shares within 2 / 5 / 10 deg); --from-map MRC: no SGD, that map (a sgd.mrc of
an earlier run) placed in. --stage full scores the route's poses.npz the same way. A JSON line per run in
OUTDIR/results.jsonl.

suite: the stacks of the plan's section 3 for each model under ROOT/<model>_<stack> (simulated when missing), their
true-pose FSC, and the arms (random starts; with --truth-start also from the truth), with a summary table at the end.
Stacks: s01 SNR 0.01 white; s06 SNR 0.01 + low-band noise 2 x; s03 SNR 0.007 + low-band; s02 SNR 0.004 + low-band;
s07 / s08 SNR 0.02 / 0.04 + low-band (stacks whose particles the true map can orient in the 12-5 A band); s11 / s09 /
s10 SNR 0.01 + low-band noise 0.25 / 0.5 / 1 x (where a standard ab initio stops finding the fold).

Synthetic caveat: real low-band nuisance (ice gradients, neighbours, carbon, micelles) is not Gaussian noise; these
stacks test the mechanism, not real data. Times include loading only in the suite's totals.

Measured (RTX 5090, 20,000 particles, box 128 at 1.117 A, seeds 0 / 1 / 2, one start each unless said; cc / FSC with the
truth as above). True-pose half maps, FSC 0.143: PKA s01 3.67, s06 3.67 (shell 14 A 0.47 vs 0.96 on s01), s08 3.25 A; Hb
s01 3.76 A. SGD only, random starts: s01 default cc 0.81-0.87, FSC 0.5 / 0.143 8.9 / 7.9-8.4 A, 12-14 s; hr 0.76-0.84,
5.3-5.5 / 4.0-4.2 A, 19-22 s; s06 default 0.38-0.41, hr 0.34-0.36 (wrong); s08 default 0.53-0.55, hr 0.53 (wrong, FSC
0.143 14-18 A). From the true map (--truth-start), hr: s06 0.35-0.48 (FSC 0.143 7.9-17.9 A), s08 0.63-0.69 (6.8 A); with
'{"sums": 0.9}' s06 0.49-0.62 (6.2 A), s08 0.77 x 3 (4.6-4.8 A). Hb s01 SGD: band-standard 0.79-0.84, 8.4-15.9 /
7.9-10.2 A, 4-6 s; band-high 0.73-0.84, 4.6-11.0 / 3.8-4.5 A, 12-14 s. Whole route (--stage full, '{"n_starts": 3}'),
PKA s01: band-standard 0.71 / 0.84 / 0.77, 5.7 / 5.5 A, 12-13 s (main before the band setting: the same numbers);
band-high 0.84-0.86, 3.9-4.1 / 3.2-3.4 A, 68-70 s. Without the 3D jobs' box-edge window and alignment circle
(--no-window) s08 from the true map with the sums reached 0.84-0.85, 4.0 / 3.6 A: in a box of 1.9 x the particle the
window and circle cut CTF-delocalised 5 A signal (true-pose half maps on s06 0.378 vs 0.513 at 5 A from the loaded
spectra with / without the window; int8 and fp16 stores equal), part of which a real micrograph's box would not hold
(the simulation's CTF wraps round the box).

Without the wrap (--sim-box 256, cut to 128: s01w / s08w): true-pose FSC 0.143 4.21 / 3.76 A (periodic 3.67 / 3.25 A);
true-pose half maps of the loaded spectra at 5 A with / without the box-edge window s01w 0.281 / 0.351, s08w 0.594 /
0.673 (periodic s01 0.392 / 0.520, s08 0.710 / 0.808). Poses of 1,000 particles found in the true map (coarse to fine,
shifts about the box centre as the SGD's) within 10 deg of the truth, window + alignment circle / window alone /
neither: s08w at 5 A 48 / 56 / 65 %, s08 51 / 60 / 80 %, s01w at 3.5 A 89 / 90 / 90 % - about half of the periodic
stacks' loss was the wrapped CTF; a circle of 2 or 2.5 x the radius = no circle (the window lies inside it). The
likelihood's own floor on s01 at 3.5 A: the poses found in the true map have a median error of 2.8-3.0 deg and the
true pose never scores above them. --place 2000 in a fixed map, the grid vs coarse to fine ('{"coarse": 1,
"screen_keep": 8, "final_step": 1.7}'): an s01 SGD map, within 10 / 5 / 2 deg 77.1 / 35 / 3.6 -> 82.3 / 46 / 7 %; an s08
SGD map grown from the true start, 25.9 -> 30.5 % (median of those 4.06 -> 2.61 deg), 4.0 vs 2.5 s. Random starts on
s06 / s08 stay wrong with every search tried (SGD only, FSC 0.143 14-18 A): the true map orients 1 % of s08's
particles within 10 deg at a 12 A band, 9 % at 8 A, and an s08 start from the true map low-passed to 8 / 12 A ends at
6.0-6.8 / 8.9-9.5 A. The whole route with band high's defaults: sgd3d.HIGH_C2F.

Alignment without the circle (sgd3d.HIGH_ALIGN_CIRCLE), 40 rounds more at the last resolution (sgd3d.HIGH_EXTRA,
'{"extra_rounds": 40}') and gold-standard halves from the random start (sgd3d.HIGH_GOLD, '{"split_a": 15,
"extra_rounds": 40, "patience": 10, "choose": "halves"}', not the default): numbers at those constants. Each RESULT
row carries the SGD halves' FSC 0.143 ("sgd_halves", every start's in "starts_halves") and the job's reported
resolution ("resolution"). Low-band stacks
s11 / s09 / s10 (SNR 0.01, low-band noise 0.25 / 0.5 / 1 x): random starts wrong with and without the halves (FSC 0.143
with the truth 11-20 A); the job reported 4.9-6.5 A for those maps with one map, 8.9-10.2 A with the halves.

cryoSPARC v5.0.6 on the same stacks (imported with sign -1; FSC with the truth by compare_maps.py): ab initio with its
defaults right on s01 (cc 0.74, FSC 0.5 / 0.143 10.2 / 7.9 A, 124 s) and wrong on s11 / s09 / s10 / s06 / s08 (cc
0.50-0.61, FSC 0.143 14-24 A); its gold-standard high-resolution ab initio (5 -> 3 A, its defaults) wrong on s08 and
s11 where it was stopped (iterations 800-1000 of ~3,900: cc 0.55-0.57, 18-24 A, its two halves in opposite hands on
s11) and right on s01 (all 4,312 iterations: each final half map 3.0 A; 4,437 s on an RTX PRO 4000 Blackwell, where
band high took 183-193 s on an RTX 5090 for 3.1-3.4 A from the whole set).

White noise only, made in a box of 256 (--sim-box 256): s12w / s13w at SNR 0.005 / 0.003. cryoSPARC's ab initio right
on both (cc 0.76 / 0.70, FSC 0.143 7.9 / 11.9 A; s01w 11.0 A). On s12w band high from random starts is wrong (3 starts,
seeds 0-1: cc 0.64-0.68, poses within 10 deg 1-3 %, with or without the halves), the standard band right (seeds 0-2: cc
0.70-0.77, 6.2-6.8 A, 10-12 s), and band high continued from the standard band's map of the same seed ('{"init_map":
...}', 40 extra rounds) right on 3 of 3, 4.3-4.5 A, poses 47 %, 71 s: at this SNR the fold is found only at low
resolution, and band high's 5 A start skips that stage.

Band high in two stages since (RandomStart.fold: the standard band's SGD to 10 A, then 5 -> 3.5 A from its map), 3
starts, the whole route: s12w right on 3 of 3 seeds, 4.3 / 4.3 / 4.5 A, poses within 10 deg 49-50 % (within 5 deg
23-24 %), 191-193 s on the RTX 5090; s01 3.1 / 3.1 / 3.1 / 3.1 / 3.2 A, poses 94 %, 184-186 s; s13w 0 of 3 (the fold
stage's map reaches cc 0.83-0.85 with the truth at 10 A, 0.90 on s12w; the standard band 0 of 3, cryoSPARC's ab initio
1.3 % of poses within 10 deg: no fold at this SNR). cryoSPARC's gold-standard high-resolution ab initio on s12w: each
final half map 3.8 / 3.9 A, poses 53 % within 10 deg and 26 % within 5 deg, 4,925 s; on s01 95 % / 78 % (ours 94 % /
80 %), 4,437 s - its alignments3D pose taken as the transpose of this script's A (the other way: 1.5 % within 10 deg).
At about the same poses its half maps are 0.4-0.6 A finer than our full map on s12w; 120 extra rounds instead of 40
(4.3 A, 389 s) and pose marginalisation over 4 local poses in the refinement (4.3 / 4.3 / 4.5 A; flat weights, 0.25
each) changed nothing. On the RTX PRO 4000 Blackwell cryoSPARC ran on (one seed each): band high s01 536 s (3.1 A),
s12w 550 s (4.5 A), the standard band s12w 23 s (6.8 A); cryoSPARC's ab initio 101-129 s, its high-resolution ab
initio 4,437 / 4,925 s.
"""
import argparse
import dataclasses
import json
import math
import os
import re
import subprocess
import sys
import time

import mrcfile
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

from celeris import abinitio as ab  # noqa: E402
from celeris import sgd3d  # noqa: E402

MODELS = {"pka": dict(pdb="1ATP", chains="", het="ATP,MN"),
          "hb": dict(pdb="1A3N", chains="A,B", het="HEM")}
STACKS = {"s01": dict(snr=0.01, lowband=0.0), "s06": dict(snr=0.01, lowband=2.0), "s09": dict(snr=0.01, lowband=0.5),
          "s10": dict(snr=0.01, lowband=1.0), "s11": dict(snr=0.01, lowband=0.25),
          "s12": dict(snr=0.005, lowband=0.0), "s13": dict(snr=0.003, lowband=0.0),
          "s03": dict(snr=0.007, lowband=2.0), "s02": dict(snr=0.004, lowband=2.0),
          "s07": dict(snr=0.02, lowband=2.0), "s08": dict(snr=0.04, lowband=2.0)}
ARMS = {"default": dict(max_res=6.0, res=(0.0, 10.0), rounds=80),
        "hr": dict(max_res=3.3, res=(5.0, 3.5), rounds=80)}
MASS = {"C": 12.011, "N": 14.007, "O": 15.999, "S": 32.06, "P": 30.974, "FE": 55.845, "MN": 54.938, "MG": 24.305}
RIGHT_CC = 0.7


# --------------------------------------------------------------------------- simulate
def model_path(spec: str, dl: str) -> str:
    if os.path.exists(spec):
        return spec
    from celeris import modelval
    p = os.path.join(dl, f"{spec.lower()}.cif")
    return p if os.path.exists(p) else modelval.fetch_model(spec, dl)


def simulate(a):
    from celeris import modelval
    from celeris.abinitio import Volume, euler_to_matrix
    from celeris.engine import TWO_PI, Optics, ctf_2d, freqs
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    os.makedirs(a.outdir, exist_ok=True)
    path = model_path(a.model, os.path.join(os.path.dirname(os.path.abspath(a.outdir)), "dl"))
    m = modelval.read_model(path)
    het = [h for h in a.het.split(",") if h]
    keep = (~m.het | np.isin(m.resname, het)) & ~np.isin(m.resname, ("HOH", "DOD"))
    if a.chains:
        keep &= np.isin(m.chain, a.chains.split(","))
    keep &= ~np.isin(m.element, ("H", "D"))
    xyz = m.xyz[keep]
    sub = modelval.Model(xyz=xyz, element=m.element[keep], b=np.zeros(keep.sum()), occ=m.occ[keep], name=m.name[keep],
                         resname=m.resname[keep], chain=m.chain[keep], resseq=m.resseq[keep], het=m.het[keep])
    c = xyz.mean(0)
    ext = float(np.linalg.norm(xyz - c, axis=1).max() * 2)
    mass = float(sum(MASS.get(e, 12.0) for e in sub.element)) / 1000 * 1.08     # + ~8 % for the hydrogens (kDa)
    b, apix, n = a.box, a.apix, a.n
    v = modelval.model_map(sub, b, apix, origin_a=c - (b // 2) * apix, dev=dev).float()
    sd = v.std()
    v = v / sd
    with mrcfile.new(os.path.join(a.outdir, "truth.mrc"), overwrite=True) as f:
        f.set_data(v.cpu().numpy())
        f.voxel_size = apix
    bp = max(b, a.sim_box or b)                     # the images made in a box of bp, then their centre b x b cut out
    if bp > b:
        v = modelval.model_map(sub, bp, apix, origin_a=c - (bp // 2) * apix, dev=dev).float() / sd
    c0 = bp // 2 - b // 2
    print(f"{int(keep.sum())} atoms, ~{mass:.1f} kDa, max extent {ext:.1f} A, box {b} x {apix} = {b * apix:.0f} A")
    rng = np.random.default_rng(a.seed)
    du = rng.uniform(8000, 20000, n).astype(np.float32)
    dv = (du + rng.normal(0, 200, n)).astype(np.float32)
    da = rng.uniform(0, 180, n).astype(np.float32)
    kv, cs, q0 = 200.0, 2.7, 0.1
    rot, psi = rng.uniform(-180, 180, n), rng.uniform(-180, 180, n)
    tilt = np.degrees(np.arccos(rng.uniform(-1, 1, n)))
    sh = rng.normal(0, 2.0, (n, 2)).astype(np.float32)          # model shift t (A)
    V = Volume(bp, dev)
    V.set_real(v)
    fy, fx = freqs(bp, dev)
    ph = TWO_PI / (bp * apix)
    k2p = (fy[:, None] ** 2 + fx[None, :] ** 2) / (bp * apix) ** 2   # 1/A^2
    env = torch.exp(-a.bfac * k2p / 4)
    fyb, fxb = freqs(b, dev)
    k2 = (fyb[:, None] ** 2 + fxb[None, :] ** 2) / (b * apix) ** 2
    opt = Optics(kv, cs, q0)
    imgs = np.zeros((n, b, b), np.float32)
    sig = None
    for i in range(0, n, 1000):
        j = np.arange(i, min(n, i + 1000))
        A = euler_to_matrix(torch.tensor(rot[j]), torch.tensor(tilt[j]), torch.tensor(psi[j])).to(dev)
        P = V.project(A)
        p6 = torch.tensor(np.stack([du[j], dv[j], da[j], np.zeros(len(j)), np.zeros(len(j)), np.ones(len(j))], 1),
                          device=dev)
        ctf = ctf_2d(p6, opt, fy, fx, bp * apix)
        t = torch.tensor(sh[j], device=dev)
        P = P * ctf * env * torch.exp(-1j * ph * (fx[None, None, :] * t[:, 0, None, None]
                                                  + fy[None, :, None] * t[:, 1, None, None]))
        img = torch.fft.irfft2(P, s=(bp, bp), norm="forward")[:, c0:c0 + b, c0:c0 + b].contiguous()
        if sig is None:
            sig = float(img.std())                  # one noise level for the whole stack
        img = img + torch.randn_like(img) * sig / math.sqrt(a.snr)
        if a.lowband > 0:
            g = torch.fft.rfft2(torch.randn_like(img), norm="forward") * torch.exp(-k2 * a.lowres ** 2 / 2)
            ln = torch.fft.irfft2(g, s=(b, b), norm="forward")
            img = img + ln / ln.std() * sig / math.sqrt(a.snr) * math.sqrt(a.lowband)
        imgs[j] = img.cpu().numpy()
    with mrcfile.new(os.path.join(a.outdir, "particles.mrcs"), overwrite=True) as f:
        f.set_data(imgs)
        f.voxel_size = apix
    with open(os.path.join(a.outdir, "particles.star"), "w") as fh:
        fh.write("\ndata_optics\n\nloop_\n_rlnOpticsGroup #1\n_rlnOpticsGroupName #2\n_rlnVoltage #3\n"
                 "_rlnSphericalAberration #4\n_rlnAmplitudeContrast #5\n_rlnImagePixelSize #6\n_rlnImageSize #7\n"
                 f"_rlnImageDimensionality #8\n1 opticsGroup1 {kv} {cs} {q0} {apix:.5f} {b} 2\n\n")
        fh.write("data_particles\n\nloop_\n_rlnImageName #1\n_rlnDefocusU #2\n_rlnDefocusV #3\n_rlnDefocusAngle #4\n"
                 "_rlnOpticsGroup #5\n_rlnMicrographName #6\n")
        for i in range(n):
            fh.write(f"{i + 1:06d}@particles.mrcs {du[i]:.1f} {dv[i]:.1f} {da[i]:.2f} 1 mic{i // 200:04d}.mrc\n")
    np.savez(os.path.join(a.outdir, "truth.npz"), rot=rot, tilt=tilt, psi=psi, shift_a=sh)
    info = dict(model=os.path.basename(path), chains=a.chains, het=a.het, atoms=int(keep.sum()), mass_kda=round(mass, 1),
                extent_a=round(ext, 1), n=n, box=b, apix=apix, snr=a.snr, bfac=a.bfac, lowband=a.lowband,
                lowres=a.lowres, seed=a.seed, sim_box=bp)
    with open(os.path.join(a.outdir, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"wrote {n} particles, SNR {a.snr}, B {a.bfac}, low-pass noise {a.lowband} x at {a.lowres} A"
          + (f", made in a box of {bp} and cut to {b}" if bp > b else ""))


# --------------------------------------------------------------------------- truth
def truth(a):
    """Half maps at the true poses (odd / even rows), unmasked FSC."""
    from celeris.engine import TWO_PI, Optics, ctf_2d, freqs
    from celeris.star import read_star
    d = a.simdir
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    imgs = mrcfile.mmap(os.path.join(d, "particles.mrcs"), permissive=True).data
    n, b = imgs.shape[0], imgs.shape[1]
    n = min(n, a.n) if a.n else n
    st = read_star(os.path.join(d, "particles.star"))
    p, o = st["particles"], st["optics"]
    apix = float(o["rlnImagePixelSize"].iloc[0])
    opt = Optics(float(o["rlnVoltage"].iloc[0]), float(o["rlnSphericalAberration"].iloc[0]),
                 float(o["rlnAmplitudeContrast"].iloc[0]))
    tr = np.load(os.path.join(d, "truth.npz"))
    fy, fx = freqs(b, dev)
    ph = TWO_PI / (b * apix)
    Vs = [ab.Volume(b, dev), ab.Volume(b, dev)]
    for i in range(0, n, 1000):
        j = np.arange(i, min(n, i + 1000))
        x = torch.fft.rfft2(torch.tensor(np.asarray(imgs[j]), device=dev), norm="forward")
        A = ab.euler_to_matrix(torch.tensor(tr["rot"][j]), torch.tensor(tr["tilt"][j]),
                               torch.tensor(tr["psi"][j])).to(dev).float()
        p6 = torch.tensor(np.stack([p["rlnDefocusU"].to_numpy()[j], p["rlnDefocusV"].to_numpy()[j],
                                    p["rlnDefocusAngle"].to_numpy()[j], np.zeros(len(j)), np.zeros(len(j)),
                                    np.ones(len(j))], 1).astype(np.float32), device=dev)
        ctf = ctf_2d(p6, opt, fy, fx, b * apix)
        t = torch.tensor(tr["shift_a"][j], device=dev)
        x = x * torch.exp(1j * ph * (fx[None, None, :] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
        for h in (0, 1):
            s = torch.tensor(j % 2 == h, device=dev)
            Vs[h].insert((x * ctf)[s], (ctf * ctf)[s], A[s], kmax=b / 2 - 1)
    for V in Vs:
        ab._regularise_solve(V, 0.05)
    f = ab.fsc(Vs[0], Vs[1]).cpu().numpy()

    def cross(th):
        below = np.nonzero(f[1:] < th)[0]
        return b * apix / (below[0] + 1) if len(below) else 2 * apix
    rec = dict(n=int(n), fsc05_a=round(cross(0.5), 2), fsc0143_a=round(cross(0.143), 2),
               shells={f"{b * apix / k:.2f}": round(float(f[k]), 3) for k in (5, 10, 15, 20, 30, 40, 50, 60) if k < len(f)})
    print(f"{n} particles at the true poses: unmasked half-map FSC 0.5 at {rec['fsc05_a']:.2f} A, 0.143 at "
          f"{rec['fsc0143_a']:.2f} A")
    for k, v in rec["shells"].items():
        print(f"  {float(k):6.2f} A  FSC {v:.3f}")
    with open(os.path.join(d, "truth_fsc.json"), "w") as fh:
        json.dump(dict(rec, curve=[round(float(x), 4) for x in f]), fh)
    return rec


# --------------------------------------------------------------------------- run
def compare(path, ref, png, label):
    """compare_maps.py: rotation (both hands) and translation search, FSC with the reference."""
    env = dict(os.environ, PYTHONPATH=os.path.dirname(HERE))
    r = subprocess.run([sys.executable, os.path.join(HERE, "compare_maps.py"), path, ref, png, label],
                       capture_output=True, text=True, env=env)
    cc = re.search(r"coarse best cc ([\d.]+), (mirrored hand|same hand)", r.stdout)
    fs = re.search(r"FSC: 0.5 at ([\d.]+) A, 0.143 at ([\d.]+) A", r.stdout)
    if not (cc and fs):
        raise RuntimeError(r.stdout + r.stderr)
    return dict(cc=float(cc.group(1)), hand="mirrored" if cc.group(2).startswith("mirrored") else "same",
                fsc05=float(fs.group(1)), fsc0143=float(fs.group(2)))


def pose_errors(A: torch.Tensor, A_true: torch.Tensor) -> dict:
    """Angular errors (deg) of poses A (n, 3, 3) against the true ones after the one rotation G (A_true ~ A G; either
    hand: A -> M A M, M = diag(1, 1, -1)) that puts most of them within 10 deg, refined as the chordal mean of those."""
    M = torch.diag(torch.tensor([1.0, 1.0, -1.0]))
    A, A_true = A.float().cpu(), A_true.float().cpu()

    def ang(G, Q):
        tr = (G[None] * Q).sum((-1, -2))
        return torch.rad2deg(torch.arccos(((tr - 1) / 2).clamp(-1, 1)))
    best = None
    for hand, Ae in (("same", A), ("mirrored", M @ A @ M)):
        Q = Ae.transpose(1, 2) @ A_true
        cand = Q[torch.randperm(len(Q), generator=torch.Generator().manual_seed(0))[:300]]
        G = cand[int(max(range(len(cand)), key=lambda c: float((ang(cand[c], Q) < 10).float().mean())))]
        for _ in range(3):
            inl = ang(G, Q) < 10
            if not inl.any():
                break
            U, _, Vh = torch.linalg.svd(Q[inl].sum(0))
            G = U @ torch.diag(torch.tensor([1.0, 1.0, float(torch.det(U @ Vh))])) @ Vh
        e = ang(G, Q)
        if best is None or (e < 10).float().mean() > best[1]:
            best = (e, float((e < 10).float().mean()), hand)
    e, _, hand = best
    return dict(pose_median=round(float(e.median()), 2), pose_in2=round(float((e < 2).float().mean()), 3),
                pose_in5=round(float((e < 5).float().mean()), 3), pose_in10=round(float((e < 10).float().mean()), 3),
                pose_median_in10=round(float(e[e < 10].median()), 2) if (e < 10).any() else None, pose_hand=hand)


def arm_settings(a, info) -> tuple:
    """(RandomStart, AbinitioParams fields, max_res) of the arm, with the command line's overrides."""
    over = {}
    if a.arm in ARMS:
        arm = ARMS[a.arm]
        rs = sgd3d.RandomStart(rounds=arm["rounds"], res_start=arm["res"][0], res_end=arm["res"][1], n_starts=1)
        max_res, prm_kw = arm["max_res"], {}
    elif a.arm in ("band-standard", "band-high"):
        band = a.arm.split("-")[1]
        rs, prm_kw, max_res = sgd3d.band_settings(band, sgd3d.RandomStart(rounds=80, res_start=0.0, res_end=10.0,
                                                                            n_starts=1), apix=info["apix"])
        max_res = max_res or max(6.0, 2 * info["apix"])         # the job's load rule of the standard band
    else:
        raise SystemExit(f"--arm {a.arm}: one of {sorted(ARMS)} or band-standard / band-high")
    if a.rounds:
        over["rounds"] = a.rounds
    if a.res:
        r0, r1 = (float(x) for x in a.res.split(","))
        over.update(res_start=r0, res_end=r1)
    if a.batch:
        b0, b1 = (int(x) for x in a.batch.split(","))
        over.update(batch_start=b0, batch_end=b1)
    if a.sgd:
        over.update(json.loads(a.sgd))
    rs = dataclasses.replace(rs, **over)
    if getattr(a, "prm", ""):
        prm_kw = dict(prm_kw, **json.loads(a.prm))
    if a.max_res:
        max_res = a.max_res
    return rs, prm_kw, max_res


def run(a):
    from celeris.session import Session
    from celeris.sources import open_source
    sim = os.path.abspath(a.simdir)
    out = os.path.abspath(a.outdir)
    os.makedirs(out, exist_ok=True)
    info = json.load(open(os.path.join(sim, "info.json"))) if os.path.exists(os.path.join(sim, "info.json")) else \
        dict(apix=1.117, extent_a=74.5)
    ref = os.path.join(sim, "truth.mrc")
    diameter = a.diameter or math.ceil((info["extent_a"] + 5) / 5) * 5
    rs, prm_kw, max_res = arm_settings(a, info)
    if a.truth_start:
        rs = dataclasses.replace(rs, init_map=ref)
    if a.trace:
        rs = dataclasses.replace(rs, trace=ref)
    cwd = os.getcwd()
    os.chdir(sim)
    src = open_source(os.path.join(sim, "particles.star"))
    os.chdir(cwd)
    ses = Session(os.path.join(out, "session"), log=lambda *x: None)
    t0 = time.time()
    # (polarity +1: the simulated stacks are written with the protein white; the contrast rule for files read directly
    # is ImportParticles' and is not what is measured here)
    kw = dict(image_mask_a=-1.0, nyquist_margin=1.0, max_c64_gb=1.5, polarity=1)
    if a.store_bits:
        kw["store_bits"] = a.store_bits
    if a.no_window:                                 # (restored below: the loader reads it when the images load)
        import celeris.engine as eng
        eng.WINDOW_MIN_BOX, keep_min = 1e6, eng.WINDOW_MIN_BOX
    ses.load(src, diameter=diameter, max_res=max_res, gpus="0", **kw)
    clf = ses.clf
    if a.no_window:
        clf._wait_loaded(clf.N)
        eng.WINDOW_MIN_BOX = keep_min
        clf._fetch_align = lambda i, d, b, kmax=None: clf._fetch(i, d, b, kmax)
    circ = sgd3d.band_align_circle(a.arm.split("-")[1]) if a.arm.startswith("band-") else None
    if getattr(a, "align_circle", -1.0) >= 0:
        circ = a.align_circle
    if circ is not None:                            # the job's rule (band high: no alignment circle), or --align-circle
        clf.align_circle = circ
    clf._wait_loaded(clf.N)
    clf.ensure_polarity()
    t_load = time.time() - t0
    print(f"[load] {clf.N} particles, box {clf.bmax} ({clf.box_a / clf.bmax:.2f} A/px), diameter {diameter:.0f} A, "
          f"{t_load:.0f} s", flush=True)
    tag = a.tag or (a.arm + ("truth" if a.truth_start else ""))
    rows = []
    for seed in (int(x) for x in a.seeds.split(",")):
        d = os.path.join(out, f"{tag}_s{seed}")
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        V = None
        if a.stage == "sgd" and a.from_map:            # no SGD: that map (an SGD map written here) for the placement
            path = os.path.abspath(a.from_map)
            m_ = mrcfile.read(path)
            V = ab.Volume(m_.shape[0], clf.dev)
            V.set_real(torch.tensor(np.asarray(m_, np.float32), device=clf.dev))
            summ = {}
        elif a.stage == "sgd":
            V = sgd3d._best_of_starts(clf, torch.arange(clf.N), "C1", rs, seed, log=print)
            path = os.path.join(d, "sgd.mrc")
            with mrcfile.new(path, overwrite=True) as f:
                f.set_data(V.real().cpu().numpy().astype(np.float32))
                f.voxel_size = clf.box_a / V.b
            summ = {}
        else:
            prm = ab.AbinitioParams(sym="C1", seed=seed, **prm_kw)
            summ = sgd3d.run_particles(clf, d, prm, rs, log=print)
            path = os.path.join(d, "map_nomask.mrc")
        sec = time.time() - t0
        poses = {}
        tr = np.load(os.path.join(sim, "truth.npz"))
        A_true = ab.euler_to_matrix(torch.tensor(tr["rot"]), torch.tensor(tr["tilt"]), torch.tensor(tr["psi"])).float()
        if a.stage == "sgd" and a.place:                # the SGD map's poses: a sample placed in it (sgd3d._place)
            jp = torch.randperm(clf.N, generator=torch.Generator().manual_seed(7))[:a.place]
            tp = time.time()
            Ap, _, _ = sgd3d._place(clf, jp, V, rs, log=print)
            poses = dict(pose_n=len(jp), place_s=round(time.time() - tp, 1), **pose_errors(Ap, A_true[jp]))
            np.savez(os.path.join(d, "placed.npz"), idx=jp.numpy(), A=Ap.numpy())
        elif os.path.exists(os.path.join(d, "poses.npz")):
            p_ = np.load(os.path.join(d, "poses.npz"))
            if "rot" in p_:
                Ap = ab.euler_to_matrix(torch.tensor(p_["rot"]), torch.tensor(p_["tilt"]), torch.tensor(p_["psi"])).float()
                ip = torch.tensor(p_["idx"]).long() if "idx" in p_ else torch.arange(len(Ap))
                poses = dict(pose_n=len(ip), **pose_errors(Ap, A_true[ip]))
        row = dict(sim=os.path.basename(sim), arm=a.arm, tag=tag, truth_start=bool(a.truth_start), seed=seed,
                   stage=a.stage, seconds=round(sec, 1), n=clf.N, box=clf.bmax, max_res=max_res,
                   res=[rs.res_start, rs.res_end], rounds=rs.rounds, sgd=a.sgd or "",
                   resolution=summ.get("resolution_a"), resolution_mask=summ.get("resolution_solvent_mask_a"),
                   sgd_halves=(summ.get("sgd_halves") or getattr(V, "halves_record", None) or {}).get("fsc0143_a"),
                   sgd_rounds=(summ.get("sgd_halves") or getattr(V, "halves_record", None) or {}).get("rounds"),
                   starts_halves=((summ.get("starts") or getattr(sgd3d._best_of_starts, "last", None) or {})
                                  .get("halves_fsc0143_a")), **poses,
                   **compare(path, ref, os.path.join(d, "cmp.png"), f"{tag} seed {seed}"))
        rows.append(row)
        print("RESULT", json.dumps(row), flush=True)
        with open(os.path.join(out, "results.jsonl"), "a") as f:
            f.write(json.dumps(row) + "\n")
    ok = sum(r["cc"] >= RIGHT_CC for r in rows)
    print(f"SUMMARY {os.path.basename(sim)} {tag}: right fold (cc >= {RIGHT_CC}) {ok} / {len(rows)}; cc "
          f"{' '.join('%.2f' % r['cc'] for r in rows)}; FSC 0.5 {' '.join(str(r['fsc05']) for r in rows)} A; 0.143 "
          f"{' '.join(str(r['fsc0143']) for r in rows)} A; hand {' '.join(r['hand'][0] for r in rows)}; time "
          f"{' '.join(str(round(r['seconds'])) for r in rows)} s"
          + (f"; poses within 10 deg {' '.join(str(r.get('pose_in10')) for r in rows)}, median error (all / within 10) "
             f"{' '.join('%s/%s' % (r.get('pose_median'), r.get('pose_median_in10')) for r in rows)} deg"
             if any('pose_in10' in r for r in rows) else ""), flush=True)
    ses.unload()
    return rows


# --------------------------------------------------------------------------- suite
def suite(a):
    root = os.path.abspath(a.root)
    os.makedirs(os.path.join(root, "dl"), exist_ok=True)
    table = []
    for mname in a.models.split(","):
        mdl = MODELS[mname]
        for sname in a.stacks.split(","):
            st = STACKS[sname]
            sim = os.path.join(root, f"{mname}_{sname}")
            if not os.path.exists(os.path.join(sim, "info.json")):
                simulate(argparse.Namespace(model=mdl["pdb"], outdir=sim, chains=mdl["chains"], het=mdl["het"],
                                            n=a.n, box=a.box, apix=a.apix, snr=st["snr"], bfac=60.0,
                                            lowband=st["lowband"], lowres=20.0, seed=0, sim_box=a.sim_box))
            tf = os.path.join(sim, "truth_fsc.json")
            tr = json.load(open(tf)) if os.path.exists(tf) else truth(argparse.Namespace(simdir=sim, n=0))
            for arm in a.arms.split(","):
                for ts in ([False, True] if a.truth_start else [False]):
                    rows = run(argparse.Namespace(simdir=sim, outdir=os.path.join(root, "out", f"{mname}_{sname}"),
                                                  arm=arm, truth_start=ts, seeds=a.seeds, stage=a.stage, rounds=0,
                                                  res="", max_res=0.0, batch="", sgd=a.sgd, trace=False, store_bits=0,
                                                  no_window=False, tag="", diameter=0.0, place=0, from_map="",
                                                  align_circle=-1.0))
                    table.append((mname, sname, tr, arm + (" truth" if ts else ""), rows))
    print("\n| model | stack | true-pose FSC 0.143 (A) | arm | right (cc >= 0.7) | cc | FSC 0.5 / 0.143 vs truth (A) | s |")
    print("|---|---|---|---|---|---|---|---|")
    for mname, sname, tr, arm, rows in table:
        print(f"| {mname} | {sname} | {tr['fsc0143_a']:.2f} | {arm} | {sum(r['cc'] >= RIGHT_CC for r in rows)} / "
              f"{len(rows)} | {' / '.join('%.2f' % r['cc'] for r in rows)} | "
              f"{' / '.join('%s-%s' % (r['fsc05'], r['fsc0143']) for r in rows)} | "
              f"{' / '.join(str(round(r['seconds'])) for r in rows)} |")


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sp = p.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("simulate")
    s.add_argument("model")
    s.add_argument("outdir")
    s.add_argument("--chains", default="")
    s.add_argument("--het", default="ATP,MN")
    s.add_argument("--n", type=int, default=20000)
    s.add_argument("--box", type=int, default=128)
    s.add_argument("--apix", type=float, default=1.117)
    s.add_argument("--snr", type=float, default=0.01)
    s.add_argument("--bfac", type=float, default=60.0)
    s.add_argument("--lowband", type=float, default=0.0)
    s.add_argument("--lowres", type=float, default=20.0)
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--sim-box", type=int, default=0)
    t = sp.add_parser("truth")
    t.add_argument("simdir")
    t.add_argument("--n", type=int, default=0)
    r = sp.add_parser("run")
    r.add_argument("simdir")
    r.add_argument("outdir")
    r.add_argument("--arm", default="default")
    r.add_argument("--truth-start", action="store_true")
    r.add_argument("--seeds", default="0,1,2")
    r.add_argument("--stage", default="sgd", choices=("sgd", "full"))
    r.add_argument("--rounds", type=int, default=0)
    r.add_argument("--res", default="")
    r.add_argument("--max-res", type=float, default=0.0)
    r.add_argument("--batch", default="")
    r.add_argument("--sgd", default="")
    r.add_argument("--trace", action="store_true")
    r.add_argument("--store-bits", type=int, default=0)
    r.add_argument("--no-window", action="store_true")
    r.add_argument("--prm", default="")
    r.add_argument("--diameter", type=float, default=0.0)
    r.add_argument("--tag", default="")
    r.add_argument("--place", type=int, default=0)
    r.add_argument("--from-map", default="")
    r.add_argument("--align-circle", type=float, default=-1.0)
    u = sp.add_parser("suite")
    u.add_argument("root")
    u.add_argument("--models", default="pka,hb")
    u.add_argument("--stacks", default="s01,s06,s03,s02")
    u.add_argument("--arms", default="default,hr")
    u.add_argument("--truth-start", action="store_true")
    u.add_argument("--seeds", default="0,1,2")
    u.add_argument("--stage", default="sgd", choices=("sgd", "full"))
    u.add_argument("--sgd", default="")
    u.add_argument("--n", type=int, default=20000)
    u.add_argument("--box", type=int, default=128)
    u.add_argument("--apix", type=float, default=1.117)
    u.add_argument("--sim-box", type=int, default=0)
    a = p.parse_args()
    dict(simulate=simulate, truth=truth, run=run, suite=suite)[a.cmd](a)


if __name__ == "__main__":
    main()
