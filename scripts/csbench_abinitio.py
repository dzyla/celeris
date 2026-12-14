# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Ab initio maps of the same particles scored the same way (docs/benchmark-vs-cryosparc.md): each map aligned to a
reference map (the final refinement, voltools.align_maps with a global search and both hands) and resampled to its
grid, then FSC 0.5 / 0.143 against it (unmasked and in the reference's auto mask); with a model, map-model FSC 0.5
of the deposited model docked into each map (modelfit.fit_model, both hands).

usage: python scripts/csbench_abinitio.py REF.mrc OUT.json NAME=map.mrc [NAME=map.mrc ...] [--model x.cif --sym D2]
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("ref")
    ap.add_argument("out")
    ap.add_argument("maps", nargs="+")
    ap.add_argument("--model", default="")
    ap.add_argument("--sym", default="C1")
    a = ap.parse_args()
    from celeris import voltools as vt, modelval as mv, modelfit as mf
    from celeris.maputil import read_mrc
    from celeris.masks import auto_mask
    q = lambda *x: None                                                     # noqa: E731
    ref, apix = read_mrc(a.ref)
    ref = np.asarray(ref, np.float32)
    n = ref.shape[0]
    m, _ = auto_mask(ref, ref, apix)
    out = {}
    for item in a.maps:
        name, path = item.split("=", 1)
        v, av = read_mrc(path)
        v = np.asarray(v, np.float32)
        al = vt.align_maps(v, ref, apix, check_hand=True, apix_mov=av, mask=np.asarray(m), log=q)
        r = dict(box=v.shape[0], apix=round(float(av), 3), flipped=bool(al["flipped"]), score=al["score"],
                 fsc_05_a=al.get("fsc_0.5_a"), fsc_0143_a=al.get("fsc_0.143_a"),
                 masked_fsc_05_a=al.get("fsc_masked_0.5_a"), masked_fsc_0143_a=al.get("fsc_masked_0.143_a"))
        if a.model:
            fit = mf.fit_model(mv.read_model(a.model), v, av, 8.0, sym=a.sym, check_hand=True, log=q)
            vv = np.asarray(vt.flip_hand(v)) if fit["hand_flipped"] else v
            s = mv.validate(vv, fit["model"], av, q=False, log=q)["summary"]
            r.update(model_cc=round(float(fit["cc"]), 4), model_hand_flipped=bool(fit["hand_flipped"]),
                     map_model_05_a=s.get("map_model_0.5_a"), map_model_masked_05_a=s.get("map_model_masked_0.5_a"))
        out[name] = {k: (float(x) if isinstance(x, (np.floating,)) else x) for k, x in r.items()}
        print(name, out[name], flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
