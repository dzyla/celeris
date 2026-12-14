# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Third pass of noisediag.py: is the content the pure-noise halves share past the start's shell k_s the imprint of a
real-space mask on their common low-resolution map? For each Celeris pure-noise run: L_h = half h low-passed to
shell k_s (hard cut), times the run's own mask (j*_mask.mrc) or the sphere, times abinitio.lowpass's Gaussian at the
alignment shell (1.15 x 12 + 3; as the references are made); FSC of the OTHER half (and of the average) with it past
k_s, unmasked. Usage: python noisediag_imprint.py SET IN.json OUT.json"""
import glob
import json
import os
import sys

import numpy as np
import torch

import noisediag as nd
from celeris import abinitio as ab
from celeris.maputil import read_mrc


def hard_lowpass(v, k):
    F = torch.fft.rfftn(v)
    F[nd.shells(v.shape[0]) > k] = 0
    return torch.fft.irfftn(F, s=v.shape)


def main():
    sname, fin, out = sys.argv[1:4]
    r = json.load(open(fin))
    cs = nd.SETS[sname]
    wd = os.path.join(nd.W, sname)
    ks = r["k_s"]
    apix = r["apix"]
    res = dict(set=sname, k_s=ks, maps={})
    for lab, m in r["maps"].items():
        if not lab.startswith("rf_") or "unrandomised" in lab:
            continue
        f1, f2 = m["files"]
        a1, a2 = nd.t(read_mrc(f1)[0]), nd.t(read_mrc(f2)[0])
        n = a1.shape[0]
        mj = nd.t(read_mrc(glob.glob(os.path.join(os.path.dirname(f1), "j*_mask.mrc"))[0])[0])
        sph = ab.sphere_mask(n, 1.1 * cs["diameter"] / 2 / apix, 3.0, torch.device("cpu"))
        av = 0.5 * (a1 + a2)
        o = {}
        for mname, mk in (("job_mask", mj), ("sphere", sph), ("none", None)):
            l1, l2 = hard_lowpass(a1, ks), hard_lowpass(a2, ks)
            if mk is not None:
                l1, l2 = l1 * mk, l2 * mk
            l1, l2 = nd.gauss_lowpass(l1, 1.15 * 12 + 3), nd.gauss_lowpass(l2, 1.15 * 12 + 3)
            x12 = nd.fsc(a1, l2)         # half 1 against half 2's masked low-pass
            x21 = nd.fsc(a2, l1)
            xav = nd.fsc(av, 0.5 * (l1 + l2))
            p = nd.shell_power(0.5 * (l1 + l2))
            o[mname] = dict(h1_vs_L2=nd.r4(x12[:30]), h2_vs_L1=nd.r4(x21[:30]), av_vs_L=nd.r4(xav[:30]),
                            L_rel_power=[float(f"{x / p[1:].max():.3e}") for x in p[:30]])
            nd.log(lab, mname, "h1 vs L(h2) shells ks..ks+5", o[mname]["h1_vs_L2"][ks:ks + 6],
                   "av vs L", o[mname]["av_vs_L"][ks:ks + 6])
        o["halves_unmasked"] = m["halves"]["none"]["raw"][:30]
        res["maps"][lab] = o
        with open(out, "w") as fh:
            json.dump(res, fh)
    nd.log("done")


if __name__ == "__main__":
    main()
