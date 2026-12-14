# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The half-set record's band-edge comparison under shell noise (validation.EDGE_AGREE_SHELLS, fscset.robust_crossing):
synthetic half maps in memory, CPU.

    se       the standard error fscset.shell_error gives a masked shell's FSC against its spread over seeds
    plateau  signal real at every shell to `--top`: FSC 0.95 to the shared band (shell `--band`), then a plateau at p
             (0.143, 0.16, 0.2) to shell `--top`, nothing past it; "slope": falling from 0.20 at the band to 0.10 at
             `--top` (through the threshold over many shells). The reported crossing and the band-edge crossing both
             sit on a curve lying along the threshold: how often the record reads "verified" with the strict crossing
             (the first shell below 0.143) and with noise dips passed over
    leak     common signal only to the shared band, independent noise in every shell past it (the calibration's leak:
             scripts/validation_band_edge_calibration.py), and "weak": a plateau at 0.10 - below the threshold - past
             the band. Neither may be verified more often than with the strict crossing. Run with
             CELERIS_FSC_LEAKAGE=0 too (the corrected curve as RELION's correction alone reads it: crossings carried
             past the band)

    python scripts/band_edge_noise_eval.py --out band_edge_noise.json [--box 128] [--seeds 200]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def plateau_halves(b, g, band, top, p, sigma=1.0):
    """Halves whose true FSC is 0.95 to shell band, p to shell top and 0 past it: one white signal spectrum scaled per
    shell (amplitude^2 = f / (1 - f) of the noise power) plus independent white noise."""
    from validation_band_edge_calibration import kk
    k = kk(b)
    if p == "slope":        # falling slowly through the threshold: 0.20 at the band's edge to 0.10 at shell top
        mid = (0.20 - 0.10 * (k - band) / max(top - band, 1)).clamp(0.0, 0.95)
    else:
        mid = torch.full_like(k, float(p))
    f = torch.where(k <= band + 0.5, torch.tensor(0.95), torch.where(k <= top + 0.5, mid, torch.tensor(0.0)))
    a = torch.sqrt(f / (1 - f)) * sigma
    s = torch.fft.irfftn(torch.fft.rfftn(torch.randn((b, b, b), generator=g)) * a, s=(b, b, b))
    return [s + sigma * torch.randn((b, b, b), generator=g) for _ in range(2)]


def judge(h1, h2, m, b, band):
    """(reported shell, band-edge record, status with the strict crossing, status with the robust one)."""
    from celeris import abinitio as ab
    from celeris import fscset
    from celeris import validation as vl
    from celeris.maputil import resolution_from_fsc
    res = float(resolution_from_fsc(ab.corrected_masked_fsc(h1, h2, m), float(b)))
    kc = int(round(b / res))
    be = fscset.band_edge_curve(h1, h2, m, 1.0, kc)
    ev = dict(job="c", fresh=True, resolution_a=res, box_a=float(b), shared=[(b / band, "start")])
    strict = vl.decide(dict(ev, band_edge=dict(be, crossing_robust_shell=be["crossing_shell"])))
    robust = vl.decide(dict(ev, band_edge=be))
    return kc, be, strict["status"], robust["status"]


def main(argv=None):
    from validation_band_edge_calibration import halves, soft_sphere
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--box", type=int, default=128)
    ap.add_argument("--band", type=int, default=20)
    ap.add_argument("--top", type=int, default=44)
    ap.add_argument("--seeds", type=int, default=200)
    ap.add_argument("--only", default="")
    ap.add_argument("--masks", default="", help="soft spheres 'radius,edge;radius,edge' (px); default six from the box")
    a = ap.parse_args(argv)
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    b = a.box
    out = dict(box=b, band=a.band, top=a.top, seeds=a.seeds, leakage_env=os.environ.get("CELERIS_FSC_LEAKAGE", ""))
    only = [x for x in a.only.split(",") if x]
    masks = [(r, w) for r in (round(0.16 * b), round(0.22 * b), round(0.31 * b)) for w in (4, 8)]
    if a.masks:
        masks = [tuple(int(x) for x in m.split(",")) for m in a.masks.split(";")]

    def tally(rows):
        d = dict(n=len(rows), verified_strict=sum(r[2] == "verified" for r in rows),
                 verified_robust=sum(r[3] == "verified" for r in rows),
                 bridged_runs=sum(bool(r[1].get("bridged")) for r in rows),
                 reported_shell_median=float(np.median([r[0] for r in rows])),
                 strict_minus_reported=np.percentile([r[1]["crossing_shell"] - r[0] for r in rows if r[1]["crossing_shell"] is not None] or [0], [5, 50, 95]).tolist(),
                 robust_minus_reported=np.percentile([r[1]["crossing_robust_shell"] - r[0] for r in rows if r[1]["crossing_robust_shell"] is not None] or [0], [5, 50, 95]).tolist())
        return d
    if not only or "se" in only:
        from celeris import fscset
        r, w = masks[-1]
        m = soft_sphere(b, r, w)
        vals = []
        for seed in range(min(a.seeds, 100)):
            h1, h2 = plateau_halves(b, torch.Generator().manual_seed(1000 + seed), a.band, a.top, 0.2)
            be = fscset.band_edge_curve(h1, h2, m, 1.0, a.top - 8)
            vals.append((be["shells"], be["fsc"], be["se"]))
        ks = [k for k in vals[0][0] if a.band + 3 <= k <= a.top - 1 and all(k in v[0] for v in vals)]
        f = np.array([[v[1][v[0].index(k)] for k in ks] for v in vals], float)
        s = np.array([[v[2][v[0].index(k)] for k in ks] for v in vals], float)
        out["se"] = dict(mask=[r, w], shells=ks, mean_fsc=np.round(f.mean(0), 4).tolist(), sd_over_seeds=np.round(f.std(0), 4).tolist(),
                         formula=np.round(s.mean(0), 4).tolist(), ratio_median=round(float(np.median(f.std(0) / s.mean(0))), 3))
        print(json.dumps(out["se"]), flush=True)
    for name, make in ([(f"plateau_{p:g}", (lambda g, p=p: plateau_halves(b, g, a.band, a.top, p))) for p in (0.143, 0.16, 0.2)]
                       + [("slope", lambda g: plateau_halves(b, g, a.band, a.top, "slope")), ("weak_0.10", lambda g: plateau_halves(b, g, a.band, a.top, 0.10)),
                          ("leak_sd0.3", lambda g: halves("leak", b, g, a.band, 0.3, None)),
                          ("leak_sd1.5", lambda g: halves("leak", b, g, a.band, 1.5, None))]):
        if only and not any(name.startswith(o) for o in only):
            continue
        for r, w in masks:
            m = soft_sphere(b, r, w)
            rows = [judge(*make(torch.Generator().manual_seed(seed)), m, b, a.band) for seed in range(a.seeds)]
            d = tally(rows)
            near = [int(np.argmin(np.abs(np.asarray(r_[1]["shells"]) - r_[0]))) for r_ in rows]
            d["se_at_reported"] = float(np.median([r_[1]["se"][i] or 0 for r_, i in zip(rows, near)]))
            out[f"{name}_r{r}_w{w}"] = d
            print(name, r, w, json.dumps(d), flush=True)
    with open(a.out, "w", encoding="utf-8") as f_:
        json.dump(out, f_, indent=1)


if __name__ == "__main__":
    main()
