# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Part B's relion_postprocess numbers for the refine-controls record (records/benchmarks/refine-controls.md).

The protocol's "Scoring" asks for the half-map corrected masked FSC 0.143 in the set's common mask (Celeris's rule)
"with relion_postprocess in the same mask"; `refine_controls.py score` / `scoreext` write the Celeris crossing only.
This adds the missing measurement and changes nothing else: the maps are the ones `score` / `scoreext` read (Celeris
jobs by label; other programs' half maps put in the reference frame by `refine_controls.align_to_reference`, exactly
as `scoreext`), the mask is the set's fixed-mask file (= the C6 common mask, amendment 7), relion_postprocess is
`refine_controls.relion_postprocess` (the part A call). Beside it, Celeris's corrected masked FSC 0.143 in that mask on
the same two maps. One row per map in <work>/<set>/pp_partb_<prefix>.jsonl; RELION's star / FSC files in
<work>/<set>/pp_partb/<tag>/ (its two maps removed).

    python scripts/refine_controls_pp.py CONFIG SET --labels rf_on_s0 ...   (Celeris jobs)
    python scripts/refine_controls_pp.py CONFIG SET --ext                   (NU, Blush, SIDESPLITTER seeds 1 - 3)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import refine_controls as rc        # noqa: E402


def measure(cfg, case, tag, h1, h2, apix, extra, out):
    import numpy as np
    import torch
    from celeris import abinitio as ab, gpu
    from celeris.maputil import write_mrc
    mk = rc.fixed_mask(case)
    mfile = os.path.join(case["_work"], "fixed_mask.mrc")
    if not os.path.exists(mfile):
        write_mrc(mfile, mk, apix)
    if mk.shape != h1.shape:
        rc.log("[pp] skipped", tag, "mask", mk.shape, "map", h1.shape)
        return
    dev = gpu.default()
    t1, t2, tm = (torch.as_tensor(np.asarray(x, np.float32), device=dev) for x in (h1, h2, mk))
    cm = ab.corrected_masked_fscs(t1, t2, [tm])[0].cpu().numpy()
    n = h1.shape[0]
    hd = os.path.join(case["_work"], "pp_partb", tag)
    os.makedirs(hd, exist_ok=True)
    f1, f2 = os.path.join(hd, "h1.mrc"), os.path.join(hd, "h2.mrc")
    write_mrc(f1, np.asarray(h1, np.float32), apix)
    write_mrc(f2, np.asarray(h2, np.float32), apix)
    pp = rc.relion_postprocess(f1, f2, mfile, round(float(apix), 5), hd, cfg["relion_env"])
    for f in (f1, f2, os.path.join(hd, "postprocess.mrc"), os.path.join(hd, "postprocess_masked.mrc")):
        if os.path.exists(f):
            os.remove(f)
    box_a = n * float(apix)
    row = dict(tag=tag, box=n, apix=round(float(apix), 5), celeris_corrected_143_a=rc.crossing(cm, box_a),
               relion_postprocess_a=pp.get("res_a"), relion_randomise=pp.get("randomise_line"),
               relion_error=pp.get("error"), fixed_corrected=[round(float(x), 4) for x in cm], **extra)
    if row["relion_postprocess_a"]:
        row["shells"] = round(box_a / row["celeris_corrected_143_a"] - box_a / row["relion_postprocess_a"], 1)
        row["within_one_shell"] = abs(row["shells"]) <= 1.0 + 1e-6
    rc.append(out, row)
    rc.log("[pp]", tag, row["celeris_corrected_143_a"], row["relion_postprocess_a"], row.get("shells"))
    del t1, t2, tm
    gpu.empty_cache()


def main(argv=None):
    import numpy as np
    import celeris as cel
    import soft_insert_eval as sie
    from celeris.maputil import read_mrc
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("case")
    ap.add_argument("--labels", nargs="*", default=[])
    ap.add_argument("--ext", action="store_true")
    a = ap.parse_args(argv)
    cfg, case = rc.load(a.config, a.case)
    out = rc.wf(case, "pp_partb.jsonl")
    done = {r["tag"] for r in rc.rows(out)}
    for lab in a.labels:
        if lab in done:
            continue
        j = sie.job_by_label(cel.open(case["project"]), lab)
        if j is None:
            rc.log("no finished job", lab)
            continue
        h1, h2, apix = j.half_maps()
        measure(cfg, case, lab, np.asarray(h1, np.float32), np.asarray(h2, np.float32), float(apix),
                dict(program="Celeris", label=lab, job=int(j.id)), out)
    if a.ext:
        root = os.path.dirname(cfg["work"].rstrip("/"))
        for s in (1, 2, 3):
            for prog in ("NU", "Blush", "SIDESPLITTER"):
                tag = f"{prog}_s{s}"
                if tag in done:
                    continue
                if prog == "NU":
                    f1 = os.path.join(root, "cs", case["name"], f"nu_s{s}_half_A.mrc")
                    f2 = f1.replace("_half_A", "_half_B")
                    if not os.path.exists(f1):
                        rc.log("missing", f1)
                        continue
                    own = None
                else:
                    got = rc.relion_maps(os.path.join(case["_work"], "relion", f"{'blush' if prog == 'Blush' else 'ss'}_s{s}"))
                    if got is None:
                        rc.log("not finished", tag)
                        continue
                    f1, f2, own = got
                h1, ap1 = read_mrc(f1)
                h2, _ = read_mrc(f2)
                h1, h2, apix, rec = rc.align_to_reference(case, np.asarray(h1, np.float32), np.asarray(h2, np.float32),
                                                          float(ap1))
                measure(cfg, case, tag, h1, h2, apix, dict(program=prog, seed=s, alignment=rec,
                                                           resolution_own_a=own), out)


if __name__ == "__main__":
    main()
