# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The corrected FSC's first randomised shells (abinitio.fill_recovering): curves, crossings and the dips raised, on
phantoms with a known truth and on real half maps - the numbers behind the comment above abinitio.DIP_FR.

    python scripts/fsc_dip_eval.py OUT.json [--seeds 4] [--pair NAME=half1.mrc,half2.mrc,mask.mrc ...] [--edges 2,4,8]

Run it once with the code before a change and once after (PYTHONPATH) and compare the two files: per condition the
headline curve (leakage-corrected, bridge rule 2), its 0.143 crossing (shells, interpolated), the phase-randomisation-only curve
(fscset.relion_curve) and every dip raised (shells, value before and after; empty before fill_recovering existed).

Phantoms (box 96 at 2 A/px, scripts/fsc_leakage_truth_eval.py's particle, masks loose / auto / tight / cut):
  fall, band, shared   as fsc_leakage_truth_eval;
  gap                  the smooth fall with the signal's shells k_r + 1 .. k_r + 3 removed (a real dip past k_r);
  cliff                the smooth fall with nothing past k_r (a real fall at the randomisation shell);
  focusN               a rigid core (blobs at x < 0, B 300) joined to a domain (blobs at x >= 0, low-passed to 12 A),
                       the mask on the core alone (8 A low-pass, thresholded, 1 px of ones + an N px cosine edge): a
                       focus mask cut through connected density.
Truths per shell (F = C^2 / (2 - C^2) of the masked average's correlation C): "one" against the unmasked map (as
fsc_leakage_truth_eval: density the mask cuts away lowers it), "both" against the masked map (the signal inside the
mask). --edges: each real pair's mask also binarised at 0.5 with an outward cosine edge of that many pixels.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fsc_leakage_truth_eval as te  # noqa: E402
from celeris import abinitio as ab, fscset  # noqa: E402
from celeris.maputil import bridge_rule_scope, fsc_crossing, kgrid3, read_mrc, resolution_from_fsc  # noqa: E402

N = te.N
CALLS: list = []
if hasattr(ab, "fill_recovering"):
    _orig = ab.fill_recovering

    def _recorded(f, cap, start, end, stop=None):
        o, filled = _orig(f, cap, start, end, stop)
        if filled:
            CALLS.append(dict(start=int(start), filled=filled, before=[float(f[i]) for i in filled],
                              after=[float(o[i]) for i in filled]))
        return o, filled
    ab.fill_recovering = _recorded


def curves(h1, h2, m, box_a: float) -> dict:
    CALLS.clear()
    info: dict = {}
    with bridge_rule_scope(2, leak=2, relion=1):
        head = ab.corrected_masked_fsc(h1, h2, m, info=info, note=False)
        rel = fscset.relion_curve(h1, h2, m, info)
    head = head.cpu().numpy().astype(float)
    r = dict(headline=head.tolist(), info={k: v for k, v in info.items() if k != "computed_curve"},
             res=resolution_from_fsc(head, box_a), crossing=fsc_crossing(head), dips=[dict(c) for c in CALLS])
    if rel is not None:
        rel = rel.cpu().numpy().astype(float)
        r.update(relion=rel.tolist(), res_relion=resolution_from_fsc(rel, box_a), crossing_relion=fsc_crossing(rel))
    return r


def implied(c: torch.Tensor) -> np.ndarray:
    c = np.clip(c.numpy().astype(np.float64), -0.999, 0.999)
    f = c ** 2 / (2 - c ** 2) * np.sign(c)
    f[0] = 1.0
    return f


def gap(v, k0, k1):
    k = torch.round(kgrid3(N, "cpu"))
    return torch.fft.irfftn(torch.fft.rfftn(v) * ~((k >= k0) & (k <= k1)), s=v.shape)


def focus_phantom(seed: int, edge: int):
    from scipy import ndimage
    rng = np.random.default_rng(0)
    g = np.arange(N) - N // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    core, dom = np.zeros((N,) * 3), np.zeros((N,) * 3)
    for _ in range(400):
        c = rng.normal(0, 6.5, 3) * np.array([1, 1, 1.6])
        b = np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * 1.2 ** 2))
        (core if c[2] < 0 else dom)[...] += b
    s = (core + dom).std()
    core = te.bfactor(torch.as_tensor(core / s, dtype=torch.float32), 300.0)
    dom = te.lowpass(torch.as_tensor(dom / s, dtype=torch.float32), N * te.APIX / 12.0)
    t = core + dom
    gg = torch.Generator().manual_seed(7000 + seed)
    sd = 2.5 * float(t.std())
    h1 = t + sd * torch.randn(t.shape, generator=gg)
    h2 = t + sd * torch.randn(t.shape, generator=gg)
    low = te.lowpass(core, N * te.APIX / 8.0).numpy()
    binary = low > np.quantile(low, 0.985)
    lab, nl = ndimage.label(binary)
    if nl > 1:
        binary = lab == 1 + int(np.argmax(ndimage.sum(binary, lab, range(1, nl + 1))))
    return t, h1, h2, te.soft_mask(binary, 1, edge)


def phantom(kind: str, mname: str, seed: int, p):
    if kind.startswith("focus"):
        return focus_phantom(seed, int(kind[5:]))
    if kind in ("gap", "cliff"):
        t0, a1, a2 = te.halves("fall", p, seed)
        k_r0 = ab.randomise_from(ab.fsc_maps(a1, a2))
        g = torch.Generator().manual_seed(5000 + seed)
        sd = 2.5 * float(t0.std())
        t = gap(t0, k_r0 + 1, k_r0 + 3) if kind == "gap" else gap(t0, k_r0 + 1, N)
        h1 = t + sd * torch.randn(t.shape, generator=g)
        h2 = t + sd * torch.randn(t.shape, generator=g)
    else:
        t, h1, h2 = te.halves(kind, p, seed)
    return t, h1, h2, te.masks(t if kind != "shared" else p)[mname]


def outward_edge(m0: torch.Tensor, w: float) -> torch.Tensor:
    from scipy import ndimage
    b = m0.numpy() > 0.5
    d = ndimage.distance_transform_edt(~b)
    return torch.as_tensor(np.where(b, 1.0, np.where(d <= w, 0.5 * (1 + np.cos(np.pi * d / w)), 0.0)),
                           dtype=torch.float32)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--pair", action="append", default=[], help="NAME=half1.mrc,half2.mrc,mask.mrc")
    ap.add_argument("--edges", default="", help="outward cosine edges (px) for the real pairs' masks, e.g. 2,4,8")
    ap.add_argument("--no-phantoms", action="store_true")
    a = ap.parse_args(argv)
    res = {}
    p = te.particle(0)
    box_a = N * te.APIX
    kinds = [] if a.no_phantoms else ["fall", "band", "shared", "gap", "cliff", "focus1", "focus3", "focus6", "focus10"]
    for kind in kinds:
        for mname in (("core",) if kind.startswith("focus") else ("loose", "auto", "tight", "cut")):
            rows = []
            for seed in range(a.seeds):
                t, h1, h2, m = phantom(kind, mname, seed, p)
                avg = 0.5 * (h1 + h2) * m
                r = curves(h1, h2, m, box_a)
                r.update(seed=seed, truth=implied(ab.fsc_maps(avg, t)).tolist(),
                         truth_masked=implied(ab.fsc_maps(avg, m * t)).tolist(), mask_share=float(m.mean()))
                r["truth_crossing"] = fsc_crossing(np.array(r["truth"]))
                rows.append(r)
            res[f"{kind}/{mname}"] = rows
            print(kind, mname, "truth %.2f headline %.2f shells; dips raised %d" % (
                np.mean([r["truth_crossing"] for r in rows]), np.mean([r["crossing"] for r in rows]),
                sum(len(r["dips"]) for r in rows)), flush=True)
            json.dump(res, open(a.out, "w"))
    edges = [float(x) for x in a.edges.split(",") if x.strip()]
    for spec in a.pair:
        name, files = spec.split("=", 1)
        f1, f2, fm = files.split(",")
        (h1, apix), (h2, _), (m, _) = (read_mrc(f) for f in (f1, f2, fm))
        h1, h2, m = (torch.as_tensor(np.asarray(x, np.float32)) for x in (h1, h2, m))
        bx = h1.shape[0] * apix
        for vn, mk in [("own", m)] + [(f"edge{w:g}", outward_edge(m, w)) for w in edges]:
            r = curves(h1, h2, mk, bx)
            r.update(apix=apix, mask_share=float(mk.mean()))
            res[f"real/{name}/{vn}"] = r
            print(name, vn, "resolution %.3f A, phase randomisation only %s, dips raised %s" % (
                r["res"], r.get("res_relion"), [(d["filled"], round(max(x - y for x, y in zip(d["after"], d["before"])), 3))
                                                for d in r["dips"]]), flush=True)
            json.dump(res, open(a.out, "w"))


if __name__ == "__main__":
    main()
