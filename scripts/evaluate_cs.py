# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Classifier-independent 2D quality check on cryoSPARC-format results (cryoSPARC's own or celeris's).

For every class: sample up to --per-class particles, split odd/even, rebuild both half-set averages
from the file's alignments2D (pose/shift, cryoSPARC convention: psi = -pose, t = -shift*psize),
CTF-Wiener weighted, and report the FRC=0.143 resolution. Prints a per-class table and a summary.

usage: python evaluate_cs.py particles.csg|.cs [--per-class 3000] [--diameter 220] [--equal 200]

--equal N: every class with at least N particles is scored from exactly N of them (classes with fewer are left out
and their share reported), so that the per-class FRC does not depend on how many particles a program put in a class
(the FRC 0.143 of a half-set average improves with its particle count; two programs that split one view into
different numbers of classes are otherwise not compared at the same count).
"""
import argparse

import numpy as np
import torch
import torch.nn.functional as F

from celeris.engine import TWO_PI, ctf_2d, freqs, rot_grid, soft_circle, upsample2
from celeris.sources import CryosparcSource


def evaluate(cs_path, per_class=1000, diameter=220.0, seed=0, project_dir=None, equal=0, dev="cuda", beyond=0.0,
             averages=False):
    """Per-class half-set FRC of a .cs/.csg's 2D alignments. Returns dict(rows=[(class, particles, used, FRC_A,
    band)], summary numbers). equal > 0: exactly `equal` particles per class, classes with fewer left out.
    averages: also `averages` {class (0-based, as alignments2D/class): the rebuilt average of both halves, real space,
    the input box} for comparisons with the class images (scripts/interop_roundtrip.py; CPU with dev="cpu")."""
    src = CryosparcSource(cs_path, project_dir)
    cs = src.cs
    cls = cs["alignments2D/class"].astype(int)
    rng = np.random.default_rng(seed)
    take = equal if equal > 0 else per_class
    keep = [k for k in np.unique(cls) if equal <= 0 or (cls == k).sum() >= equal]
    sel = np.sort(np.concatenate([rng.choice(np.nonzero(cls == k)[0], min(take, (cls == k).sum()), replace=False)
                                  for k in keep]))
    psi_all = -np.degrees(cs["alignments2D/pose"][sel]).astype(np.float32)
    t_all = (-cs["alignments2D/shift"][sel] * src.apix).astype(np.float32)
    c_sel = cls[sel]
    src.subset(sel)
    imgs = src.read_all()
    B = src.box
    box = B * src.apix
    fy, fx = freqs(B, dev)
    r = torch.arange(B, device=dev, dtype=torch.float32) - B // 2
    rr = torch.sqrt(r[:, None] ** 2 + r[None, :] ** 2)
    rad = diameter / 2 / src.apix
    mask = soft_circle(B, rad, 0.05 * B, dev)
    bg = rr > rad
    shell = torch.round(torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2)).long().clamp_(max=B // 2)
    rows, avg = [], {}
    for k in np.unique(c_sel):
        idx = np.nonzero(c_sel == k)[0]
        if len(idx) < 4:                                    # a (nearly) empty class: no two half-set averages
            continue
        halves, nums, dens = [], [], []
        for h in (idx[0::2], idx[1::2]):
            x = torch.tensor(imgs[h], device=dev)
            xb = x[:, bg]
            x = (x - xb.mean(1)[:, None, None]) / xb.std(1).clamp_min(1e-6)[:, None, None]
            X = torch.fft.rfft2(x * mask, norm="forward")
            ctfp = torch.tensor(src.ctf[h], dtype=torch.float32, device=dev)
            ps = torch.tensor(psi_all[h], device=dev)
            t = torch.tensor(t_all[h], device=dev)
            y = ctf_2d(ctfp, src.optics, fy, fx, box) * X * torch.exp(
                1j * TWO_PI / box * (fx[None, None] * t[:, 0, None, None] + fy[None, :, None] * t[:, 1, None, None]))
            al = F.grid_sample(upsample2(y, B)[:, None], rot_grid(-ps, B, 2 * B), align_corners=False)[:, 0].sum(0)
            den = (ctf_2d(ctfp, src.optics, fy, fx, box, ang_offset_deg=ps) ** 2).sum(0)
            halves.append(torch.fft.rfft2(al, norm="forward") / (den + 0.1 * den.mean()))
            nums.append(al)
            dens.append(den)
        if averages:
            den = dens[0] + dens[1]
            avg[int(k)] = torch.fft.irfft2(torch.fft.rfft2(nums[0] + nums[1], norm="forward") / (den + 0.1 * den.mean()),
                                           s=(B, B), norm="forward").cpu().numpy()
        p, q = halves
        sh = shell.flatten()
        cross = torch.zeros(B // 2 + 1, device=dev).index_add_(0, sh, (p * q.conj()).real.flatten())
        pp = torch.zeros(B // 2 + 1, device=dev).index_add_(0, sh, (p.abs() ** 2).flatten())
        qq = torch.zeros(B // 2 + 1, device=dev).index_add_(0, sh, (q.abs() ** 2).flatten())
        frc = (cross / (torch.sqrt(pp) * torch.sqrt(qq)).clamp_min(1e-30)).cpu().numpy()
        below = np.nonzero(frc[2:] < 0.143)[0]
        kk = below[0] + 2 if len(below) else B // 2
        f = np.arange(B // 2 + 1) / box
        band = (f >= 1 / 20) & (f <= 1 / (2 * src.apix))
        far = (f >= 1 / beyond) & (f <= 1 / max(6.0, 2 * src.apix)) if beyond > 0 else band   # beyond..6 A
        rows.append((int(k), int((cls == k).sum()), len(idx), float(box / kk), float(frc[band].mean()),
                     float(frc[far].mean())))
    rows.sort(key=lambda r: -r[1])
    res = np.array([r[3] for r in rows])
    bandv = np.array([r[4] for r in rows])
    farv = np.array([r[5] for r in rows])
    n = np.array([r[1] for r in rows])
    allpop = np.bincount(cls)
    allpop = allpop[allpop > 0]
    pr = allpop / allpop.sum()
    return dict(rows=rows, classes=int(len(allpop)), scored_classes=len(rows), particles=int(len(cls)),
                scored_share=float(n.sum() / len(cls)), effective_classes=float(np.exp(-(pr * np.log(pr + 1e-12)).sum())),
                frc_weighted_a=float(np.average(res, weights=n)), frc_median_a=float(np.median(res)),
                frc_best_a=float(res.min()), band_weighted=float(np.average(bandv, weights=n)),
                band_median=float(np.median(bandv)), beyond_a=beyond,
                beyond_weighted=float(np.average(farv, weights=n)),
                share_better={thr: float(n[res <= thr].sum() / len(cls)) for thr in (8, 10, 12, 15, 20)},
                **(dict(averages=avg) if averages else {}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cs")
    ap.add_argument("--per-class", type=int, default=1000)
    ap.add_argument("--project-dir", default=None)
    ap.add_argument("--diameter", type=float, default=220)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--equal", type=int, default=0, help="score exactly this many particles per class (0: off)")
    a = ap.parse_args()
    e = evaluate(a.cs, a.per_class, a.diameter, a.seed, a.project_dir, a.equal)
    rows, n = e["rows"], np.array([r[1] for r in e["rows"]])
    res = np.array([r[3] for r in rows])
    cap = f"exactly {a.equal}/class, {e['scored_classes']} classes holding {e['scored_share'] * 100:.1f}% of the " \
          f"particles" if a.equal > 0 else f"<= {a.per_class}/class"
    print(f"{a.cs}: {e['classes']} classes, {e['particles']} particles, effective number of classes "
          f"{e['effective_classes']:.1f}")
    print(f"  FRC0.143 (half-sets, {cap}): population-weighted mean {e['frc_weighted_a']:.1f} A, "
          f"median {e['frc_median_a']:.1f} A, best {e['frc_best_a']:.1f} A")
    print(f"  mean FRC 20 A..Nyquist (higher = better aligned/more signal): population-weighted "
          f"{e['band_weighted']:.3f}, median {e['band_median']:.3f}")
    for thr in (12, 15, 20):
        print(f"  particles in classes better than {thr} A: {n[res <= thr].sum() / n.sum() * 100:5.1f}%  "
              f"({(res <= thr).sum()} classes)")
    print("  class  particles  FRC_A  bandFRC")
    for k, nk, ns, rk, bk, _ in rows:
        print(f"  {k:5d} {nk:10d}  {rk:5.1f}  {bk:6.3f}")


if __name__ == "__main__":
    main()
