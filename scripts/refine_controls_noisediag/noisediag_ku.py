# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Second pass of noisediag.py: the half-map FSC in the sphere and the fixed mask against a null randomised past k_u,
the last shell where the halves' UNMASKED FSC is >= 0.143 (the band they share), instead of past k_s. Shells past k_u
that stay above the null are shared content beyond the unmasked band; the rest is the mask spreading shells <= k_u.
Usage: python noisediag_ku.py SET IN.json OUT.json"""
import json
import os
import sys

import numpy as np
import torch

import noisediag as nd
from celeris import abinitio as ab
from celeris.maputil import read_mrc


def main():
    sname, fin, out = sys.argv[1:4]
    r = json.load(open(fin))
    cs = nd.SETS[sname]
    wd = os.path.join(nd.W, sname)
    M, _ = read_mrc(os.path.join(wd, "fixed_mask_file.mrc"))
    n = M.shape[0]
    M = nd.t(M)
    apix, box_a = r["apix"], r["box_a"]
    SPH = ab.sphere_mask(n, 1.1 * cs["diameter"] / 2 / apix, 3.0, torch.device("cpu"))
    masks = dict(sphere=SPH, fixed=M)
    res = dict(set=sname, maps={})
    for lab, m in r["maps"].items():
        f1, f2 = m["files"]
        a1, a2 = nd.t(read_mrc(f1)[0]), nd.t(read_mrc(f2)[0])
        ku = m["halves"]["none"]["raw_143"]["shell"]
        raw = nd.masked_set(a1, a2, masks)
        nul = {k: [] for k in masks}
        for d in range(nd.NDRAW):
            b1, b2 = nd.randomise_past(a1, ku, 10 * d + 5), nd.randomise_past(a2, ku, 10 * d + 6)
            for k, v in nd.masked_set(b1, b2, masks).items():
                nul[k].append(v)
        o = dict(k_u=ku)
        for k in masks:
            nm = np.mean(nul[k], 0)
            cc = nd.corr(raw[k], nm, ku)
            o[k] = dict(null_mean=nd.r4(nm[:40]), corrected=nd.r4(cc[:40]), corr_143=nd.crossing(cc, box_a, 0.143),
                        corr_05=nd.crossing(cc, box_a, 0.5),
                        past_ku_mean=round(float(np.mean(cc[ku + 1:ku + 11])), 4),
                        past_ku_max=round(float(np.max(cc[ku + 1:ku + 11])), 4))
        res["maps"][lab] = o
        nd.log(lab, "k_u", ku, "sphere corr 0.143", o["sphere"]["corr_143"]["res_a"], "fixed corr 0.143",
               o["fixed"]["corr_143"]["res_a"], "past k_u mean/max sphere", o["sphere"]["past_ku_mean"],
               o["sphere"]["past_ku_max"], "fixed", o["fixed"]["past_ku_mean"], o["fixed"]["past_ku_max"])
        with open(out, "w") as fh:
            json.dump(res, fh)
    nd.log("done")


if __name__ == "__main__":
    main()
