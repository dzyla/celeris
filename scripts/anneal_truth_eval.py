# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Annealed multi-basin marginalisation against a known truth (wiki refine3d.md "Annealed multi-basin
marginalisation"): does inserting every particle at several weighted poses make the half-map FSC say more than the
map holds?

Synthetic particles of a map that is two-fold symmetric about z but for a weak part (so every particle has a second
basin at its two-fold mate), CTF and coloured noise (tests/test_noise_start.py's simulator), refined from poses of
which a share sits at the mate, with and without anneal_basins (one search, the candidates kept at T). For each arm:
the corrected masked half-map FSC and its 0.143 crossing, the FSC of the merged map with the truth and its 0.5
crossing, and per shell the FSC with the truth a gold-standard half-map FSC f predicts, sqrt(2 f / (1 + f)), against
the one measured (their difference over the shells where f is 0.9 - 0.1: > 0 = the half-map FSC is optimistic).

    python scripts/anneal_truth_eval.py --n 6000 --noise 10 --device cuda:0 --out truth.jsonl
"""
import argparse
import json
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, os.path.join(HERE, "..", "tests"))

from celeris import abinitio as ab            # noqa: E402
from celeris.maputil import fsc_crossing     # noqa: E402
import test_noise_start as sim               # noqa: E402


def two_fold(asym: float):
    v0 = sim._blobs(seed=4)
    mate = torch.roll(torch.flip(v0, (1, 2)), (1, 1), (1, 2))          # turned by 180 deg about z (even box)
    return v0 + mate + asym * sim._blobs(seed=9, n=12)


def angle(Aa, Ab):
    c = ((Aa.transpose(1, 2) @ Ab).diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    return torch.rad2deg(torch.arccos(c.clamp(-1, 1)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=4000)
    ap.add_argument("--noise", type=float, default=6.0)
    ap.add_argument("--asym", type=float, default=0.35)
    ap.add_argument("--wrong", type=float, default=0.3, help="share of the start poses at the two-fold mate")
    ap.add_argument("--jitter", type=float, default=3.0, help="sd (deg) of the start poses about the true ones")
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--temps", default="2,4,6")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-decided", type=float, default=0.165)
    ap.add_argument("--out", default="")
    ap.add_argument("--ann", default="", help="JSON dict of annealmarg settings laid over each T arm as a further arm "
                                              "(named T<t>x), e.g. '{\"alt_cache\": false}'")
    ap.add_argument("--device", default="cpu", help="cpu or a GPU such as cuda:0 (the simulator's loader is on the CPU)")
    a = ap.parse_args()
    truth = two_fold(a.asym)
    sim._blobs = lambda *x, **k: truth
    x, ctf_p, optics, A_true, v, _ = sim._simulate(n=a.n, signal=1.0, noise=a.noise, seed=a.seed)
    clf = sim._Loaded(x, ctf_p, optics)
    clf.dev = torch.device(a.device)
    clf.devs = [clf.dev]
    g = torch.Generator().manual_seed(a.seed + 100)
    C2 = ab.symmetry_ops("C2").float()[1]
    wrong = torch.rand(a.n, generator=g) < a.wrong
    R = ab.euler_to_matrix(*(torch.randn(a.n, 3, generator=g) * a.jitter).T)
    A0 = R @ torch.where(wrong[:, None, None], A_true @ C2, A_true)
    half = torch.arange(a.n) % 2
    start = ab.lowpass_map(v, sim.BOX_A, 20.0) if hasattr(ab, "lowpass_map") else v
    mask = ab.fsc_sphere(sim.B, sim.DIAM, sim.APIX, "cpu")
    k = torch.arange(sim.B // 2 + 1).float()
    arms = [("off", None)] + [(f"T{t}", dict(iters=1, temps=[float(t)], t_end=float(t), hold=True, from_res_a=30.0,
                                             shift_radius_a=0.0, min_decided=a.min_decided, k=8, hold_prune=0.0)) for t in a.temps.split(",") if t]
    if a.ann:
        arms += [(nm + "x", dict(an, **json.loads(a.ann))) for nm, an in arms if an is not None]
    for name, ann in arms:
        t0 = time.time()
        maps, A, t, z, fscs, res, vols = ab.refine_particles(
            clf, torch.arange(a.n), A0.clone(), torch.zeros(a.n, 2), [start], n_iter=a.iters, res_start=20.0,
            half=half, rescue_frac=0.0, anneal_basins=ann, log=lambda *q: None)
        h = [vv.real().float().cpu() for vv in vols[0]]
        f = ab.corrected_masked_fsc(h[0], h[1], mask).float()
        merged = (h[0] + h[1]) / 2
        ft = ab.fsc_maps(merged * mask, truth * mask).float()
        pred = torch.sqrt((2 * f / (1 + f)).clamp(0, 1))
        band = (f < 0.9) & (f > 0.1) & (k > 2)
        A = A.float().cpu()
        d_true, d_mate = angle(A, A_true), angle(A, A_true @ C2)
        row = dict(arm=name, n=a.n, noise=a.noise, asym=a.asym, seed=a.seed,
                   half_143_a=round(sim.BOX_A / fsc_crossing(f, 0.143), 2),
                   truth_05_a=round(sim.BOX_A / fsc_crossing(ft, 0.5), 2),
                   pred_05_a=round(sim.BOX_A / fsc_crossing(pred, 0.5), 2),
                   optimism=round(float((pred - ft)[band].mean()), 4), shells=int(band.sum()),
                   truth_fsc_band=round(float(ft[band].mean()), 4), half_fsc_band=round(float(f[band].mean()), 4),
                   truth_fsc_12_7=round(float(ft[(k >= sim.BOX_A / 12) & (k <= sim.BOX_A / 7)].mean()), 4),
                   half_fsc_12_7=round(float(f[(k >= sim.BOX_A / 12) & (k <= sim.BOX_A / 7)].mean()), 4),
                   at_true=round(float((d_true < 10).float().mean()), 3), at_mate=round(float((d_mate < 10).float().mean()), 3),
                   start_at_mate=round(float(wrong.float().mean()), 3), seconds=round(time.time() - t0, 1),
                   decided=None if not ab.refine_particles.last_anneal else ab.refine_particles.last_anneal[0].get("decided"),
                   skipped=bool(ab.refine_particles.last_anneal and ab.refine_particles.last_anneal[0].get("skipped")))
        print(json.dumps(row), flush=True)
        if a.out:
            with open(a.out, "a") as fo:
                fo.write(json.dumps(row) + "\n")


if __name__ == "__main__":
    main()
