# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Which corrected masked FSC tracks the truth: RELION's correction alone (abinitio.corrected_masked_fsc leakage=0,
reported as the phase-randomisation-only curve, fscset.relion_curve) or with the second, leakage correction (leakage=2, the
headline)? Phantoms with a known truth map, two noisy halves, masks from loose to too tight (cutting density).

The truth curve: C(k) = FSC(m x (h1 + h2) / 2, T), the masked full map against the UNMASKED truth (the mask on one
side only: noise and mask edges do not correlate with T, density the mask cuts away lowers C), turned into the
half-map FSC it implies by C = sqrt(2 F / (1 + F)), i.e. F = C^2 / (2 - C^2) (Rosenthal & Henderson 2003). Per
condition and seed: the interpolated 0.143 crossing (shells) of the truth F, of RELION's corrected curve and of the
leakage-corrected one, and each curve's mean signed difference from F over the shells from F's 0.5 crossing to two
shells past its 0.143 crossing (the band that sets the resolution).

Phantoms (box 96, 2 A/px): a lumpy particle (Gaussian blobs, ~50 A across); spectra
  fall     the particle under a B-factor, white noise: a smooth fall through 0.143;
  band     the particle low-passed at shell 24 (8 A), little noise: nothing to find past shell 24;
  shared   the particle low-passed at 15 A under strong noise (unmasked FSC below 0.8 everywhere: RELION randomises
           from the first shells, the case the second correction was made for).
Masks: loose (a soft sphere 1.4 x the particle radius), auto (the truth low-passed to 8 A, thresholded, 3 px of ones, a
6 px cosine edge), tight (the same at a higher threshold, 1 px + 3 px edge), cut (tight, eroded by 3 px: cuts density).

    python scripts/fsc_leakage_truth_eval.py --seeds 8 --out leak_truth.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import abinitio as ab  # noqa: E402
from celeris.maputil import fsc_crossing, kgrid3  # noqa: E402

N, APIX = 96, 2.0


def particle(seed: int = 0) -> torch.Tensor:
    rng = np.random.default_rng(seed)
    g = np.arange(N) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((N, N, N))
    for _ in range(400):
        c = rng.normal(0, 6.5, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 1.2 ** 2))
    return torch.as_tensor(vol / vol.std(), dtype=torch.float32)


def lowpass(v: torch.Tensor, shell: float, soft: float = 0.0) -> torch.Tensor:
    k = kgrid3(N, "cpu")
    w = (k <= shell).float() if soft <= 0 else torch.clamp((shell + soft - k) / (2 * soft), 0, 1)
    return torch.fft.irfftn(torch.fft.rfftn(v) * w, s=v.shape)


def bfactor(v: torch.Tensor, b: float) -> torch.Tensor:
    s = kgrid3(N, "cpu") / (N * APIX)
    return torch.fft.irfftn(torch.fft.rfftn(v) * torch.exp(-b * s ** 2 / 4), s=v.shape)


def soft_mask(binary: np.ndarray, ones: int, edge: int) -> torch.Tensor:
    from scipy import ndimage
    d = ndimage.distance_transform_edt(~binary)
    m = np.where(d <= ones, 1.0, np.where(d <= ones + edge, 0.5 * (1 + np.cos(np.pi * (d - ones) / edge)), 0.0))
    return torch.as_tensor(m, dtype=torch.float32)


def masks(truth: torch.Tensor) -> dict:
    from scipy import ndimage
    g = np.arange(N) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    r = np.sqrt(x ** 2 + y ** 2 + z ** 2)
    low = lowpass(truth, N * APIX / 8.0).numpy()
    thr_auto = np.quantile(low, 0.97)
    thr_tight = np.quantile(low, 0.985)
    a = low > thr_auto
    t = low > thr_tight
    rad = float(np.sqrt(((r * (low > thr_auto)) ** 2).sum() / max((low > thr_auto).sum(), 1)) * 1.6)
    loose = torch.as_tensor(np.clip((1.4 * rad + 4 - r) / 8, 0, 1), dtype=torch.float32)
    return dict(loose=loose, auto=soft_mask(a, 3, 6), tight=soft_mask(t, 1, 3),
                cut=soft_mask(ndimage.binary_erosion(t, iterations=3), 1, 3))


def halves(kind: str, truth_p: torch.Tensor, seed: int):
    g = torch.Generator().manual_seed(1000 + seed)
    if kind == "fall":
        t = bfactor(truth_p, 300.0)
        sd = 2.5 * float(t.std())
    elif kind == "band":
        t = lowpass(truth_p, 24)
        sd = 0.6 * float(t.std())
    elif kind == "shared":
        t = lowpass(truth_p, N * APIX / 15.0)
        sd = 2.0 * float(t.std())
    else:
        raise ValueError(kind)
    n1 = sd * torch.randn(t.shape, generator=g)
    n2 = sd * torch.randn(t.shape, generator=g)
    return t, t + n1, t + n2


def band_diff(curve: np.ndarray, truth: np.ndarray) -> float:
    k05 = int(np.floor(fsc_crossing(truth, 0.5)))
    k143 = int(np.ceil(fsc_crossing(truth, 0.143)))
    sl = slice(max(k05, 1), min(k143 + 3, len(truth)))
    return float(np.nanmean(curve[sl] - truth[sl]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, default=8)
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    p = particle(0)
    res = {}
    for kind in ("fall", "band", "shared"):
        for mname in ("loose", "auto", "tight", "cut"):
            rows = []
            for seed in range(a.seeds):
                t, h1, h2 = halves(kind, p, seed)
                m = masks(t if kind != "shared" else p)[mname]
                avg = 0.5 * (h1 + h2)
                c = ab.fsc_maps(avg * m, t).numpy().astype(np.float64)
                c = np.clip(c, -0.999, 0.999)
                f_true = c ** 2 / (2 - c ** 2) * np.sign(c)
                f_true[0] = 1.0
                r0 = ab.corrected_masked_fsc(h1, h2, m, leakage=0, note=False)
                info = {}
                r2 = ab.corrected_masked_fsc(h1, h2, m, leakage=2, note=False, info=info)
                un = ab.fsc_maps(h1, h2).numpy()
                r0, r2 = (x.numpy().astype(np.float64) for x in (r0, r2))
                rows.append(dict(seed=seed, mask_share=round(float(m.mean()), 4),
                                 truth_k=round(fsc_crossing(f_true), 2), relion_k=round(fsc_crossing(r0), 2),
                                 leak_k=round(fsc_crossing(r2), 2), unmasked_k=round(fsc_crossing(un), 2),
                                 relion_diff=round(band_diff(r0, f_true), 4), leak_diff=round(band_diff(r2, f_true), 4),
                                 k_r=info.get("k_r"), leak_from=info.get("leak_k"), leak_shells=info.get("leak_shells", 0),
                                 source=info.get("source")))
            agg = {k: round(float(np.mean([r[k] for r in rows])), 3)
                   for k in ("mask_share", "truth_k", "relion_k", "leak_k", "unmasked_k", "relion_diff", "leak_diff")}
            agg["relion_abs_err_k"] = round(float(np.mean([abs(r["relion_k"] - r["truth_k"]) for r in rows])), 3)
            agg["leak_abs_err_k"] = round(float(np.mean([abs(r["leak_k"] - r["truth_k"]) for r in rows])), 3)
            agg["leak_lowered"] = int(sum(r["leak_shells"] > 0 for r in rows))
            agg["to_a"] = {k: round(N * APIX / max(agg[k], 1e-6), 2) for k in ("truth_k", "relion_k", "leak_k")}
            res[f"{kind}/{mname}"] = dict(mean=agg, rows=rows)
            print(kind, mname, json.dumps(agg), flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
