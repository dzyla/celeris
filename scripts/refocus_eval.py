# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fixed-pose test: CTF-delocalised signal in a compact box.

A particle image of box B is x = F^-1[c s + n]: the CTF spreads the signal at frequency k by r(k) = lambda dF k -
Cs lambda^3 k^3 (A) around the particle, so a box cut close to the particle loses it. Arms, all at the same poses,
particles and half sets (read-only source project, soft_assignment_real_bench.load_real_subset):

  big       the images as extracted (box B), standard insertion
  small     real-space crop to box b (x a soft circular window W), standard insertion
  env       the same images, CTF model c E(r(k)): E = share of the particle's signal left in the window
  refocus   multiplied by the CTF on box B FIRST, then cropped: y = W F^-1[c x]. Signal c^2 s = s / 2 - cos(2 chi) s / 2:
            the first half stays on the particle, the second is spread by 2 r. Model per Fourier pixel
                E[y] = m s,  var[y] = v sigma^2,  m = c^2 Em + (1 - Em) / 2,  v = c^2 Ev + (1 - Ev) / 2,
            Em = g(2 r) (window x particle support cross-correlation), Ev = gW(2 r) (window autocorrelation);
            inserted as the whitened image y / sqrt(v) with CTF m / sqrt(v) (low k: the phase-flipped image with |c|).

Scores: each arm's own half-map FSC and, model-free and with independent noise, the FSC of each arm's half map
against the OTHER half of the big-box reconstruction (cropped to box b), in the source refinement's mask.

    CELERIS_DEVICE=cuda python scripts/refocus_eval.py --project P --particles 4 --poses 79 --small 160 192 --out DIR
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from celeris import abinitio as ab
from celeris.engine import TWO_PI, ctf_2d, freqs, has_bfactor, soft_circle
from celeris.maputil import write_mrc, resolution_from_fsc
from soft_assignment_real_bench import load_real_subset


def radial_tables(bs: int, rp_px: float, dev, win: tuple = (0.85, 0.15)):
    """W (bs x bs) and the tables g (window x particle disc cross-correlation / disc area) and gW (window
    autocorrelation / its value at 0) at integer displacements 0 .. 2 bs px."""
    W = soft_circle(bs, win[0] * bs / 2, win[1] * bs / 2, dev)
    n = 4 * bs
    pad = torch.zeros(n, n, device=dev)
    pad[:bs, :bs] = W
    disc = torch.zeros(n, n, device=dev)
    disc[:bs, :bs] = soft_circle(bs, rp_px, 1.0, dev)
    fw, fd = torch.fft.rfft2(pad), torch.fft.rfft2(disc)
    g = torch.fft.irfft2(fw * fd.conj(), s=(n, n))[0, :2 * bs] / disc.sum()
    gw = torch.fft.irfft2(fw * fw.conj(), s=(n, n))[0, :2 * bs]
    return W, g.clamp(0, 1), (gw / gw[0]).clamp(0, 1)


def lookup(table: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    r = r.clamp(0, len(table) - 1.001)
    i = r.floor().long()
    f = r - i
    return table[i] * (1 - f) + table[i + 1] * f


def crop3(v: torch.Tensor, bs: int) -> torch.Tensor:
    lo = v.shape[0] // 2 - bs // 2
    return v[lo:lo + bs, lo:lo + bs, lo:lo + bs]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--project', type=Path, required=True)
    ap.add_argument('--particles', type=int, required=True)
    ap.add_argument('--poses', type=int, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--subset', type=int, default=10 ** 9)
    ap.add_argument('--seed', type=int, default=17)
    ap.add_argument('--start-res', type=float, default=4.0)
    ap.add_argument('--small', type=int, nargs='+', required=True, help='compact boxes (px, even)')
    ap.add_argument('--particle-a', type=float, default=0.0, help='particle diameter (A); 0: mask diameter / 1.25')
    ap.add_argument('--save-maps', action='store_true')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    inp = load_real_subset(a)
    clf, dev, B, apix = inp.clf, inp.clf.dev, inp.box, inp.apix
    n = len(inp.A)
    ops = ab.symmetry_ops(inp.sym).to(dev)
    lam, cs = clf.optics.wavelength, clf.optics.cs_mm * 1e7
    part_a = a.particle_a or inp.diameter / 1.25
    half = torch.as_tensor(inp.half)
    cp = clf.ctf_p
    bfac = has_bfactor(cp)
    fyB, fxB = freqs(B, dev)
    arms = {'big': (B, [ab.Volume(B, dev, pad=2, spectrum=False) for _ in (0, 1)])}
    small = {}
    for bs in a.small:
        W, g, gw = radial_tables(bs, part_a / apix / 2, dev)
        fy, fx = freqs(bs, dev)
        s = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (bs * apix)              # 1 / A
        small[bs] = dict(W=W, g=g, gw=gw, fy=fy, fx=fx, s=s)
        for name in ('small', 'env', 'refocus'):
            arms[f'{name}{bs}'] = (bs, [ab.Volume(bs, dev, pad=2, spectrum=False) for _ in (0, 1)])
    for _, vols in arms.values():
        for v in vols:
            v.clear()
    t0 = time.perf_counter()
    ph = TWO_PI / clf.box_a
    for i in range(0, n, 256):
        idx = torch.arange(i, min(i + 256, n))
        x = clf._fetch(idx, dev, B)
        tt = inp.t[idx].to(dev)
        xs = x * torch.exp(1j * ph * (fxB[None, None, :] * tt[:, 0, None, None] + fyB[None, :, None] * tt[:, 1, None, None]))
        rows = cp[idx].to(dev)
        cB = ctf_2d(rows, clf.optics, fyB, fxB, clf.box_a, bfactor=bfac)
        AA = inp.A[idx].to(dev)
        hh = half[idx]
        real = torch.fft.irfft2(xs, s=(B, B), norm='forward')
        refo = torch.fft.irfft2(xs * cB, s=(B, B), norm='forward')
        df = 0.5 * (rows[:, 0] + rows[:, 1])[:, None, None]

        def put(name, data, wgt):
            for h in (0, 1):
                sel = torch.nonzero(hh == h).squeeze(1).to(dev)
                if len(sel):
                    arms[name][1][h].insert(data[sel], wgt[sel], AA[sel], arms[name][0] / 2 - 1, ops=ops)
        put('big', xs * cB, cB * cB)
        for bs, d in small.items():
            lo = B // 2 - bs // 2
            c = ctf_2d(rows, clf.optics, d['fy'], d['fx'], bs * apix, bfactor=bfac)
            r = (lam * df * d['s'] - cs * lam ** 3 * d['s'] ** 3).abs() / apix             # px
            xc = torch.fft.rfft2(real[:, lo:lo + bs, lo:lo + bs] * d['W'], norm='forward')
            put(f'small{bs}', xc * c, c * c)
            ce = c * lookup(d['g'], r)
            put(f'env{bs}', xc * ce, ce * ce)
            y = torch.fft.rfft2(refo[:, lo:lo + bs, lo:lo + bs] * d['W'], norm='forward')
            em, ev = lookup(d['g'], 2 * r), lookup(d['gw'], 2 * r)
            m = c * c * em + 0.5 * (1 - em)
            v = (c * c * ev + 0.5 * (1 - ev)).clamp_min(1e-4)
            put(f'refocus{bs}', y * m / v, m * m / v)
        del x, xs, real, refo
    print(f'[refocus] {n} particles inserted in {time.perf_counter() - t0:.0f} s', flush=True)
    halves = {}
    for name, (b, vols) in arms.items():
        out = []
        for v in vols:
            ab._regularise_solve(v, 0.02)
            out.append(v.real().float())
            v.free_acc()
        halves[name] = out
    maskB = inp.mask.to(dev)
    report = dict(project=str(a.project), particles=n, box=B, apix=apix, sym=inp.sym, particle_a=part_a, arms={})
    for name, (b, _) in arms.items():
        mask = crop3(maskB, b) if b != B else maskB
        ref = [crop3(v, b) if b != B else v for v in halves['big']]
        h1, h2 = halves[name]
        own = ab.corrected_masked_fsc(h1, h2, mask).float().cpu()
        cross = 0.5 * (ab.corrected_masked_fsc(h1, ref[1], mask) + ab.corrected_masked_fsc(h2, ref[0], mask)).float().cpu()
        box_a = b * apix
        sh = np.arange(len(own))
        res = np.where(sh > 0, box_a / np.maximum(sh, 1), np.inf)
        bands = {}
        for hi, lo_ in ((8, 6), (6, 4.5), (4.5, 4.0), (4.0, 3.6), (3.6, 3.2), (3.2, 2.9)):
            sel = (res <= hi) & (res > lo_) & (sh < b // 2 - 1)
            if sel.any():
                bands[f'{hi}-{lo_}'] = [round(float(own[sel].mean()), 4), round(float(cross[sel].mean()), 4)]
        report['arms'][name] = dict(box=b, resolution_a=float(resolution_from_fsc(own, box_a)), bands_own_cross=bands,
                                    own=own.tolist(), cross=cross.tolist())
        print(f'{name:12s} box {b:4d} res {report["arms"][name]["resolution_a"]:.2f} A  own / cross-to-big by band: '
              + '  '.join(f'{k}: {v[0]:.3f} / {v[1]:.3f}' for k, v in bands.items()), flush=True)
        if a.save_maps:
            write_mrc(str(a.out / f'{name}.mrc'), 0.5 * (h1 + h2), apix)
    (a.out / 'refocus.json').write_text(json.dumps(report, indent=1) + '\n')


if __name__ == '__main__':
    main()
