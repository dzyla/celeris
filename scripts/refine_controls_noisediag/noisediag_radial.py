# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Fourth pass of noisediag.py: is the content the pure-noise halves share past k_s spherically symmetric? Each half
split into its spherical average about the box centre (radial profile, 0.5 px bins) and the rest; unmasked FSC of the
two halves' radial parts, of the rests, and the radial part's share of each shell's power.
Usage: python noisediag_radial.py SET IN.json OUT.json"""
import json
import sys

import numpy as np
import torch

import noisediag as nd
from celeris.maputil import read_mrc


def radial_part(v):
    n = v.shape[0]
    c = torch.arange(n, dtype=torch.float32) - n // 2
    r = torch.sqrt(c[:, None, None] ** 2 + c[None, :, None] ** 2 + c[None, None, :] ** 2)
    b = torch.round(r * 2).long()
    nb = int(b.max()) + 1
    s = torch.zeros(nb, dtype=torch.float64).scatter_add_(0, b.flatten(), v.flatten().double())
    w = torch.zeros(nb, dtype=torch.float64).scatter_add_(0, b.flatten(), torch.ones(b.numel(), dtype=torch.float64))
    prof = (s / w.clamp_min(1)).float()
    return prof[b]


def main():
    sname, fin, out = sys.argv[1:4]
    r = json.load(open(fin))
    ks = r["k_s"]
    res = dict(set=sname, k_s=ks, maps={})
    for lab, m in r["maps"].items():
        if not lab.startswith("rf_on_noise_s1") and not lab.startswith("rf_rd") and "unrandomised" not in lab \
                and not lab.startswith("cs_nu") and not lab.startswith("relion_plain"):
            continue
        f1, f2 = m["files"]
        a1, a2 = nd.t(read_mrc(f1)[0]), nd.t(read_mrc(f2)[0])
        q1, q2 = radial_part(a1), radial_part(a2)
        p_all, p_rad = nd.shell_power(0.5 * (a1 + a2)), nd.shell_power(0.5 * (q1 + q2))
        o = dict(full=nd.r4(nd.fsc(a1, a2)[:30]), radial=nd.r4(nd.fsc(q1, q2)[:30]),
                 rest=nd.r4(nd.fsc(a1 - q1, a2 - q2)[:30]),
                 radial_power_share=[round(float(x / max(y, 1e-30)), 4) for x, y in zip(p_rad[:30], p_all[:30])])
        res["maps"][lab] = o
        nd.log(lab, "shells ks..ks+5 full", o["full"][ks:ks + 6], "radial", o["radial"][ks:ks + 6], "rest",
               o["rest"][ks:ks + 6], "radial share", o["radial_power_share"][ks:ks + 6])
        with open(out, "w") as fh:
            json.dump(res, fh)
    nd.log("done")


if __name__ == "__main__":
    main()
