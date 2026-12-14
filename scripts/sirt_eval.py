# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""SIRT-like weighting (TomoReconstruct weighting sirt_like, tomo_reconstruct.sirt_like_filter) against SIRT itself
in 3D: a phantom slab (tests/tomo_sim.phantom) projected over a limited tilt range (tomo_reconstruct.project_volume,
RELION 5 geometry), reconstructed by k SIRT iterations from zero with ASTRA's normalisation,

    x <- x + C^-1 A^T R^-1 (b - A x),   R = A 1 (each ray's length), C = A^T 1 (each voxel's tilt count),

and by one back-projection of the tilts filtered with the window for k iterations (sirt_like, alpha from sirt_alpha:
cos(tilt) / (range x thickness)), the ramp (weighted back-projection) and no filter. Reported for each one-pass map
against SIRT's at the same k: the gain in each of six frequency bands (1 / 400 - 1 / 25 Å, log-spaced; the
least-squares scale of the map's band against SIRT's, Re<V, X> / <X, X>), its spread over the bands (largest / smallest
gain: 1 = the same transfer as SIRT up to one factor), and the correlation over every frequency (mean removed). The
central region is used (a margin of 12 voxels in x and y left out).

usage: python scripts/sirt_eval.py [--iters 2 5 10 20] [--tilt-max 60] [--step 3] [--noise 0] [--out result.json]
       (CPU or the default GPU; about a minute on a CPU for the defaults)
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
from celeris import gpu                                                       # noqa: E402
from celeris import tomo_reconstruct as tr                                    # noqa: E402
from tomo_sim import phantom, tilt_series                                     # noqa: E402

APIX = 10.0
SHAPE = (40, 128, 128)
MARGIN = 12


EDGES_A = np.geomspace(400.0, 25.0, 7)                  # band edges (Å): six log-spaced bands


def central(v):
    c = np.asarray(v, np.float64)[:, MARGIN:-MARGIN, MARGIN:-MARGIN]
    return c - c.mean()


def band_gains(v, x, apix):
    """Re<V, X> / <X, X> in each band of EDGES_A (the map v's transfer relative to x's)."""
    V, X = np.fft.rfftn(central(v)), np.fft.rfftn(central(x))
    sh = V.shape[:2] + (2 * (V.shape[2] - 1),)
    k = np.sqrt(sum(g ** 2 for g in np.meshgrid(np.fft.fftfreq(sh[0], apix), np.fft.fftfreq(sh[1], apix),
                                                np.fft.rfftfreq(sh[2], apix), indexing="ij")))
    out = []
    for lo, hi in zip(1 / EDGES_A[:-1], 1 / EDGES_A[1:]):
        m = (k >= lo) & (k < hi)
        out.append(float(np.real(np.sum(V[m] * np.conj(X[m]))) / max(np.sum(np.abs(X[m]) ** 2), 1e-30)))
    return np.array(out)


def cc(a, b):
    a, b = central(a).ravel(), central(b).ravel()
    return float(a @ b / math.sqrt((a @ a) * (b @ b) + 1e-30))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--iters", type=int, nargs="+", default=[2, 5, 10, 20])
    ap.add_argument("--tilt-max", type=float, default=60.0)
    ap.add_argument("--step", type=float, default=3.0)
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian noise, x the projections' standard deviation")
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    dev = gpu.default()
    vol, _ = phantom(SHAPE, seed=3)
    tilts = np.arange(-a.tilt_max, a.tilt_max + 1e-6, a.step)
    shape_img = (SHAPE[1], SHAPE[2])
    ims, A = tilt_series(vol, APIX, tilts, 0.0, np.zeros((len(tilts), 2)), shape_img, noise=a.noise)
    b = -ims                                                                    # line integrals (dense = positive)
    sh = np.zeros((len(tilts), 2))
    T = len(tilts)

    def P(x):
        return tr.project_volume(x, APIX, A, sh, shape_img, device=dev)

    def BP(r):
        return tr.backproject([torch.as_tensor(np.ascontiguousarray(im)) for im in r], [(APIX, APIX)] * T, A, sh,
                              SHAPE, APIX, dev)

    R = np.maximum(P(np.ones(SHAPE, np.float32)), APIX)                        # ray lengths (Å)
    C = np.maximum(BP(np.ones((T,) + shape_img, np.float32)), 1e-3)            # share of the tilts seeing each voxel
    thick = SHAPE[0] * APIX
    one_pass = {}
    for name, filt in (("ramp", tr.TiltFilter(thickness_a=thick)), ("none", tr.TiltFilter(thickness_a=thick,
                                                                                         weighting="none"))):
        one_pass[name] = tr.reconstruct(list(b), APIX, A, sh, SHAPE, APIX, filt=filt, device=dev)
    cos, rng = tr.tilt_range(A)
    res = dict(bands_a=[f"{a:.0f}-{b:.0f}" for a, b in zip(EDGES_A[:-1], EDGES_A[1:])], tilts=f"{-a.tilt_max:g}..{a.tilt_max:g} step {a.step:g} ({T})", shape=list(SHAPE), apix=APIX,
               thickness_a=thick, range_rad=round(rng, 4), alpha_0=tr.sirt_alpha(thick, 1.0, rng), noise=a.noise,
               rows=[])
    x = np.zeros(SHAPE, np.float32)
    done = 0
    for k in sorted(a.iters):
        for _ in range(k - done):
            x = x + BP((b - P(x)) / R) / C
        done = k
        sl = tr.reconstruct(list(b), APIX, A, sh, SHAPE, APIX, device=dev,
                            filt=tr.TiltFilter(thickness_a=thick, weighting="sirt_like", sirt_iterations=k))
        row = dict(k=k)
        for name, v in (("sirt_like", sl), ("ramp", one_pass["ramp"]), ("none", one_pass["none"])):
            g = band_gains(v, x, APIX)
            row[name] = dict(cc=round(cc(v, x), 4), spread=round(float(g.max() / max(g.min(), 1e-30)), 3),
                             gains=[round(float(a / np.median(g)), 3) for a in g])
        res["rows"].append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}), flush=True)


if __name__ == "__main__":
    main()
