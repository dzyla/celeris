# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Calibration of validation.py's verified rule past a shared band: synthetic half maps,
box 64, 1 A/px, in memory, CPU.

    leak     common signal only to shell `--band` (12), independent white noise (sd 0.3 and 1.5) in both halves at every
             shell: the halves share nothing past the band; a crossing past it is leakage of the band through the mask
    genuine  common signal at every shell (a Gaussian fall-off exp(-(k / k0)^2), k0 8 / 12 / 16, noise sd 1: crossings
             near shell 19 / 24 / 31), the same declared shared band (a start map to shell 12): a crossing past it is real

Masks: soft spheres (radius 10 - 24 px, cosine edge 2 - 8 px). Per case and curve - the corrected masked FSC
(abinitio.corrected_masked_fsc: what Celeris reports) and the plain masked FSC (abinitio.fsc_maps of the masked halves: a
crossing carried by the mask's spread of the shared band) - its crossing (maputil.resolution_from_fsc) and the
band-edge check (fscset.band_edge_curve, the same mask) about it;
validation.decide with the shared band at shell `--band`, before (SHARED_MARGIN_SHELLS only) and after (band-edge
required within EDGE_AGREE_SHELLS). Reports the false-verification rate (leak verified) and the false-unknown rate
(genuine not verified).

    python scripts/validation_band_edge_calibration.py --out RECORD.json
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def kk(b):
    from celeris.maputil import kgrid3
    return kgrid3(b, torch.device("cpu"))


def soft_sphere(b, r, w):
    x = torch.arange(b, dtype=torch.float32) - b // 2
    d = torch.sqrt(x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2)
    m = torch.clamp((r + w - d) / max(w, 1e-6), 0, 1)
    return 0.5 - 0.5 * torch.cos(np.pi * m)


def blob(b, g, radius):
    """A particle-like density: noise inside a soft sphere."""
    return torch.randn((b, b, b), generator=g) * soft_sphere(b, radius, 3.0)


def halves(kind, b, g, band, sigma, k0):
    s = blob(b, g, 0.3 * b)
    F = torch.fft.rfftn(s)
    k = kk(b)
    if kind == "leak":
        F = F * (k <= band + 0.5)
    else:
        F = F * torch.exp(-(k / k0) ** 2)
    s = torch.fft.irfftn(F, s=(b, b, b))
    s = s / s.std()
    return [s + sigma * torch.randn((b, b, b), generator=g) for _ in range(2)]


def one(kind, b, seed, r, w, band, sigma, k0):
    """One case: the crossing of the corrected masked FSC (what Celeris reports) and of the plain masked FSC (a curve
    that keeps the mask's spread of the shared band: what a crossing carried by leakage looks like), each judged by
    validation.decide before (the shell margin alone) and after (the band-edge check required)."""
    from celeris import abinitio as ab
    from celeris import fscset
    from celeris import validation as vl
    from celeris.maputil import resolution_from_fsc
    g = torch.Generator().manual_seed(seed)
    h1, h2 = halves(kind, b, g, band, sigma, k0)
    m = soft_sphere(b, r, w)
    box_a = float(b)
    out = []
    for curve, f in (("corrected", ab.corrected_masked_fsc(h1, h2, m)), ("masked", ab.fsc_maps(h1 * m, h2 * m))):
        res = float(resolution_from_fsc(f, box_a))
        kc = int(round(box_a / res))
        be = fscset.band_edge_curve(h1, h2, m, 1.0, kc)
        ev = dict(job="c", fresh=True, resolution_a=res, box_a=box_a, shared=[(box_a / band, "start")])
        old = vl.decide(dict(ev, band_edge=dict(crossing_shell=kc, reported_shell=kc)))   # (agreeing: the old rule)
        new = vl.decide(dict(ev, band_edge=be))
        out.append(dict(kind=kind, curve=curve, seed=seed, radius=r, edge=w, k0=k0, reported_shell=kc,
                        band_edge_shell=be["crossing_shell"], band_edge_censored=be["censored"], before=old["status"],
                        after=new["status"], after_codes=[x["code"] for x in new["reasons"]]))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", type=int, default=64)
    ap.add_argument("--band", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--sigma", type=float, nargs="+", default=[0.3, 1.5],
                    help="leak: noise sd (signal sd 1); at 1.5 the unmasked FSC stays below 0.8 in the band, the "
                         "phase randomisation starts early and the corrected curve keeps the mask's spread")
    ap.add_argument("--sigma-genuine", type=float, default=1.0,
                    help="genuine: noise sd; with signal fall-off k0 8 / 12 / 16 the corrected FSC crosses near shell "
                         "19 / 24 / 31 (radius 14, edge 4)")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    rows = []
    for kind, k0s, sgs in (("leak", (None,), a.sigma), ("genuine", (8.0, 12.0, 16.0), [a.sigma_genuine])):
        for k0, sg in [(k, x) for k in k0s for x in sgs]:
            for r in (10, 14, 18, 24):
                for w in (2, 4, 8):
                    for seed in range(a.seeds):
                        for x in one(kind, a.box, seed, r, w, a.band, sg, k0):
                            x["sigma"] = sg
                            rows.append(x)
                            print(json.dumps(x), flush=True)
    summ = {}
    groups = [("leak", sg) for sg in a.sigma] + [("genuine", a.sigma_genuine)]
    for kind, sg in groups:
        for curve in ("corrected", "masked"):
            R = [x for x in rows if x["kind"] == kind and x["curve"] == curve and x["sigma"] == sg]
            past = [x for x in R if x["reported_shell"] - a.band >= 6]
            summ[f"{kind}_sd{sg:g}_{curve}"] = dict(
                n=len(R), crossing_6_or_more_past=len(past),
                verified_before=sum(x["before"] == "verified" for x in R),
                verified_after=sum(x["after"] == "verified" for x in R),
                reported_shells=sorted({x["reported_shell"] for x in R}),
                band_edge_minus_reported=sorted(int(x["band_edge_shell"] - x["reported_shell"])
                                                for x in R if x["band_edge_shell"] is not None))
    print(json.dumps(summ, indent=1))
    from public_record import public_arguments
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(dict(experiment="validation band-edge requirement, synthetic calibration", arguments=public_arguments(a),
                       summary=summ,
                       rows=rows), f, indent=1)


if __name__ == "__main__":
    main()
