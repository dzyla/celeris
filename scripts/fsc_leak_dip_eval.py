# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The two-shell dip of abinitio.LEAK_TH's correction on synthetic half maps (CPU, box 64): how often each rule reads
null halves (a low-pass shared under noise, nothing past it) more than a shell finer than the curve with no dip left
out, and how often halves sharing signal to Nyquist in a 0.7 % mask read as RELION's correction alone does.

Rules: version 1, version 2 (the null-spread test, abinitio.LEAK_DIP_Z, on a curve of LEAK_DIP_DRAWS draws), the
pattern alone (version 2 with every two-shell dip accepted), each as corrected_masked_fsc runs it. Also prints, per
two-shell dip version 2 judged, its recovery in null spreads (z).

    CELERIS_DEVICE=cpu python scripts/fsc_leak_dip_eval.py [--seeds 100] [--first 0] [--pos 30] [--pos-first 0]
"""
import argparse
import os
import sys
import warnings

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from celeris import abinitio as ab, maputil  # noqa: E402
from celeris.maputil import fsc_crossing, kgrid3  # noqa: E402

NULLS = ((15.0, 0.005, 1.5), (15.0, 0.007, 2.0), (12.0, 0.005, 2.0), (15.0, 0.01, 1.5), (15.0, 0.03, 1.5),
         (15.0, 0.003, 1.5), (12.0, 0.007, 1.0), (15.0, 0.005, 1.0))     # (low-pass A, mask share, noise / signal sd)


def particle(n, seed=0, n_blobs=200, spread=5.5, width=1.5):
    rng = np.random.default_rng(seed)
    g = np.arange(n) - n // 2
    z, y, x = np.meshgrid(g, g, g, indexing="ij")
    vol = np.zeros((n, n, n))
    for _ in range(n_blobs):
        c = rng.normal(0, spread, 3)
        vol += np.exp(-((x - c[2]) ** 2 + (y - c[1]) ** 2 + (z - c[0]) ** 2) / (2 * width ** 2))
    return torch.as_tensor(vol / vol.std(), dtype=torch.float32), torch.sqrt(torch.as_tensor(x ** 2 + y ** 2 + z ** 2,
                                                                                            dtype=torch.float32))


def curves(h1, h2, mask):
    """The crossings (shells) of one pair of halves in a mask under each rule, or None (no second correction):
    corrected_masked_fsc with versions 0 / 1 / 2 as they run (version 2 with its LEAK_DIP_DRAWS draws when the
    two-shell pattern appears), 'none' = the second correction with no dip left out, 'pattern' = version 2 accepting
    every two-shell dip (LEAK_DIP_Z -inf); plus version 2's leak_dip_two."""
    out, two = {}, None
    orig_dip, orig_z = ab.leak_dip, ab.LEAK_DIP_Z
    try:
        for name, v in (("v0", 0), ("v1", 1), ("v2", 2), ("none", 1), ("pattern", 2)):
            if name == "none":
                ab.leak_dip = lambda f2, k_l, version=None, **kw: torch.zeros(len(f2), dtype=torch.bool)
            if name == "pattern":
                ab.leak_dip, ab.LEAK_DIP_Z = orig_dip, -float("inf")
            info = {}
            with maputil.bridge_rule_scope(2, leak=v):
                f = ab.corrected_masked_fsc(h1, h2, mask, info=info)
            if name == "v1" and info.get("leak_k") is None:
                return None
            if name == "v2":
                two = info.get("leak_dip_two")
            out[name] = fsc_crossing(f)
    finally:
        ab.leak_dip, ab.LEAK_DIP_Z = orig_dip, orig_z
    return out, two


def crossings(c):
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--first", type=int, default=0)
    ap.add_argument("--pos", type=int, default=30)
    ap.add_argument("--pos-first", type=int, default=0)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    n, apix = 64, 2.5
    s, r = particle(n)
    K = kgrid3(n, torch.device("cpu"))
    zs = {"null": [], "signal": []}
    for cut_a, frac, noise in NULLS:
        low = torch.fft.irfftn(torch.fft.rfftn(s) * (K <= n * apix / cut_a), s=s.shape)
        mask = 1 / (1 + torch.exp(r - n * (frac * 3 / (4 * np.pi)) ** (1 / 3)))
        cnt, cases = dict(v1=0, v2=0, pattern=0), 0
        for seed in range(a.first, a.first + a.seeds):
            g = torch.Generator().manual_seed(5000 + seed)
            h1, h2 = (low + noise * float(low.std()) * torch.randn(s.shape, generator=g) for _ in range(2))
            c = curves(h1, h2, mask)
            if c is None:
                continue
            cases += 1
            x, two = crossings(c)
            for k in cnt:
                cnt[k] += x[k] > x["none"] + 1.0
            if two and two["z"] is not None:
                zs["null"].append(two["z"])
        print(f"null {cut_a:g} A, mask {100 * frac:g} %, noise {noise:g}: {cases} cases; read > 1 shell finer than no "
              f"dip rule: version 1 {cnt['v1']}, version 2 {cnt['v2']}, pattern alone {cnt['pattern']}", flush=True)
    g0 = torch.arange(n) - n // 2
    z, y, x = torch.meshgrid(g0, g0, g0, indexing="ij")
    rr = torch.sqrt((x ** 2 + y ** 2 + z ** 2).float())
    m = 1 / (1 + torch.exp((rr - 7.3) / 0.75))
    ok = dict(v1=0, v2=0, pattern=0)
    for seed in range(a.pos_first, a.pos_first + a.pos):
        gen = torch.Generator().manual_seed(seed)
        w = torch.randn((n, n, n), generator=gen)
        sp = torch.fft.irfftn(torch.fft.rfftn(w) * torch.exp(-0.2 * K ** 2 / 4), s=w.shape) * (rr <= 7.3)
        sp = sp / sp.std()
        n1, n2 = (4.0 * torch.randn(sp.shape, generator=gen) for _ in range(2))
        c = curves(sp + n1, sp + n2, m)
        if c is None:
            continue
        xx, two = crossings(c)
        for k in ok:
            ok[k] += xx[k] >= xx["v0"] - 1.0
        if two and two["z"] is not None:
            zs["signal"].append(two["z"])
    print(f"signal to Nyquist, 0.7 % mask, {a.pos} seeds: as RELION's correction alone (within a shell): version 1 "
          f"{ok['v1']}, version 2 {ok['v2']}, pattern alone {ok['pattern']}")
    for k, v in zs.items():
        if v:
            print(f"two-shell dips of {k} halves: {len(v)}, recovery z {min(v):.2f} - {max(v):.2f} (LEAK_DIP_Z "
                  f"{ab.LEAK_DIP_Z})")


if __name__ == "__main__":
    main()
