# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Template-bias check of a map made at template-matching poses: does a region left out of the template come back?

    python scripts/omit_eval.py <project> <map job> <reference job> <template job> --omit X Y Z R [--sym D2] [--res 4]

<map job>: a Reconstruct / Refine3D job made from the poses of a TemplateMatch job run with omit_sphere (X Y Z R, A
from the map centre, x = column; every symmetry copy left out); <reference job>: a map of the particle made without
that template (e.g. the refinement of other picks); <template job>: the TemplateMatch job (its map.mrc: the template
with the region left out). All maps on the map job's grid, low-passed to --res. Reported, inside the sphere less 2.5 A
(and its symmetry copies) and in the rest of the reference's mask: the scale of each map against the reference
(least squares; recovery = inside / outside: 1 the density came back in full, 0 absent), and the correlation with the
reference inside the sphere. The template's own numbers are the control (~0 recovery). Prints one JSON line.
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("map")
    ap.add_argument("reference")
    ap.add_argument("template")
    ap.add_argument("--omit", type=float, nargs=4, required=True)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--res", type=float, default=4.0)
    a = ap.parse_args(argv)
    from celeris.jobs import _reference_map, map_to_box
    from celeris.masking import auto_mask
    from celeris.project import Project
    from celeris.tm2d import lowpass3d, omit_weight_sym
    pr = Project(a.project)
    jm, jr, jt = (pr.job(int(x) if str(x).isdigit() else x) for x in (a.map, a.reference, a.template))
    rec, apix, _ = _reference_map(jm)
    b = rec.shape[0]
    ref = map_to_box(*_reference_map(jr)[:2], b, apix)
    tpl = map_to_box(*_reference_map(jt)[:2], b, apix)
    rec = torch.as_tensor(rec).float()
    lp = [lowpass3d(v, apix, a.res) for v in (rec, ref, tpl)]
    msk = auto_mask(lp[1], apix, res_a=max(a.res, 4.0))
    x, y, z, r = a.omit
    w_out = omit_weight_sym(b, apix, (x, y, z, r), a.sym, msk.device)
    w_in = (1 - omit_weight_sym(b, apix, (x, y, z, max(r - 2.5, 1.0)), a.sym, msk.device)) * msk
    w_rest = w_out * msk
    full = lp[1]

    def scale(m, wt):
        return float((m * full * wt).sum() / (full * full * wt).sum().clamp_min(1e-20))

    def corr(m, wt):
        a_, c_ = m[wt > 0.5], full[wt > 0.5]
        a_, c_ = a_ - a_.mean(), c_ - c_.mean()
        return float((a_ * c_).sum() / torch.sqrt((a_ * a_).sum() * (c_ * c_).sum()).clamp_min(1e-20))
    out = dict(map=jm.name, reference=jr.name, template=jt.name, omit=list(a.omit), sym=a.sym, res_a=a.res,
               voxels_inside=int((w_in > 0.5).sum()))
    for name, m in (("map", lp[0]), ("template", lp[2])):
        out[f"{name}_recovery"] = round(scale(m, w_in) / max(scale(m, w_rest), 1e-20), 3)
        out[f"{name}_corr_inside"] = round(corr(m, w_in), 3)
        out[f"{name}_corr_outside"] = round(corr(m, w_rest), 3)
    print(json.dumps(out))
    return out


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
