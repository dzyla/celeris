# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One scoring for every arm of a subtomogram-averaging ablation: half-map FSC in a fixed mask and FSC against a model.

    python scripts/tomo_gap_score.py --frame REF_HALF1.mrc --mask MASK.mrc --dock DOCK_HALF1.mrc --model DOCKED.cif \
        --arm LABEL=HALF1.mrc [--arm ...] [--case case_01] [--out record.json] [--write-aligned DIR] \
        [--model-bands 8-6,6-4.5,4.5-3.5]

Each arm is a pair of unfiltered half maps (HALF1 and the file with "half1" replaced by "half2"), same box and pixel as
the frame map. Per arm:
- in place: corrected masked FSC (RELION PostProcess correction, bridge OFF: the computed curve) in MASK, as the files
  lie (a map that drifted along a symmetry axis is scored where it is);
- framed: the halves' average aligned (local rigid, <= 5 deg / 15 A, scored in MASK) onto REF (the frame map, e.g. the
  map MASK was made for), then the same FSC: 0.143 interpolated (fsc_crossing) and by RELION's shell rule
  (maputil.resolution_from_fsc), mean FSC 4.5-3.5 A; `bridge_would_fire` says whether maputil.bridge_dip would have
  changed that curve (it is never applied here);
- model: the average aligned onto DOCK's half-map average (the map the model was docked into once), FSC against the
  model map in the model's mask (3 A): 0.5 crossing, mean FSC 4.5-3.5 and 6-4 A (and the --model-bands, "lo-hi" in A).
--write-aligned DIR: each arm's halves as aligned onto the frame (DIR/LABEL_half1.mrc, _half2.mrc; the frame's pixel
size), for relion_postprocess / local resolution in the same mask.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from public_record import public_arguments  # noqa: E402
from celeris import gpu, modelval, voltools  # noqa: E402
from celeris.abinitio import corrected_masked_fsc, fsc_maps  # noqa: E402
from celeris.maputil import bridge_dip, fsc_crossing, read_mrc, resolution_from_fsc  # noqa: E402


def band_mean(f, box_a, d_lo, d_hi):
    f = np.asarray(f, np.float64)
    return float(np.nanmean(f[int(np.ceil(box_a / d_lo)):int(box_a / d_hi) + 1]))


def pair(path, dev):
    h1 = torch.as_tensor(read_mrc(path)[0], device=dev).float()
    h2 = torch.as_tensor(read_mrc(path.replace("half1", "half2"))[0], device=dev).float()
    return h1, h2, float(read_mrc(path)[1])


def half_scores(h1, h2, mask, box_a):
    f, f_m, f_r, f_u, k_r = corrected_masked_fsc(h1, h2, mask, parts=True, bridge=False)
    f = f.cpu().numpy() if torch.is_tensor(f) else np.asarray(f)
    fr = f_r.cpu().numpy() if torch.is_tensor(f_r) else np.asarray(f_r)
    _, span = bridge_dip(f, fr, int(k_r) if k_r is not None else None)
    return dict(i143=round(box_a / max(fsc_crossing(f, 0.143), 1e-6), 3),
                shell143=round(resolution_from_fsc(f, box_a, 0.143, rule="relion"), 3),
                fsc_45_35=round(band_mean(f, box_a, 4.5, 3.5), 4), bridge_would_fire=span is not None), f


def placed(h1, h2, ref, mask, ap):
    """Global placement first (rotation search + translation, this hand only, NCC in the mask): for maps whose frame
    differs by more than the local search covers (a deposited map's origin, a lattice step). Returns the halves moved
    and the rotation angle / shift of that placement."""
    r = voltools.align_maps(0.5 * (h1 + h2), ref, ap, check_hand=False, mask=mask, local=False, log=lambda *x: None)
    R, t_px = r["R"], torch.as_tensor(r["t_a"]) / ap
    return [voltools.transform_map(x, R, t_px) for x in (h1, h2)], [round(float(x), 2) for x in r["t_a"]], \
        round(float(voltools.rotation_angle(R)), 3)


def axis_sweep(h1, h2, ref, mask, ap, step_deg=3.0, max_dz_a=48.0, period_deg=60.0, coarse_a=4.0):
    """Placement for a map with a symmetry axis along z (a lattice): rotation about z (0..period) x shift along z,
    this hand only, scored by NCC in the mask at coarse_a voxels. Returns the halves moved, angle, shift (A)."""
    import math
    n = ref.shape[0]
    m = max(32, int(round(n * ap / coarse_a / 2)) * 2)
    lo = lambda v: voltools.resample(v, ap, n * ap / m, m)[0].float()
    rs, ms, vs = lo(ref), lo(mask).clamp(0, 1), lo(0.5 * (h1 + h2))
    w = rs * ms
    w = (w - w.mean()) / w.norm()
    best = (-2.0, 0.0, 0.0)
    for ang in np.arange(0.0, period_deg, step_deg):
        c, s_ = math.cos(math.radians(ang)), math.sin(math.radians(ang))
        R = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
        r = voltools.transform_map(vs, R, None, upsample=1)
        for dz in np.arange(-max_dz_a, max_dz_a + 1e-6, n * ap / m):
            u = torch.roll(r, int(round(dz / (n * ap / m))), dims=0) * ms
            u = u - u.mean()
            sc = float((u * w).sum() / u.norm())
            if sc > best[0]:
                best = (sc, float(ang), float(dz))
    c, s_ = math.cos(math.radians(best[1])), math.sin(math.radians(best[1]))
    R = torch.tensor([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    t = torch.tensor([0.0, 0.0, best[2] / ap])                  # x, y, z voxels
    return [voltools.transform_map(x, R, t) for x in (h1, h2)], best[1], best[2]


def moved(h1, h2, ref, mask, ap):
    r = voltools.align_maps(0.5 * (h1 + h2), ref, ap, check_hand=False, mask=mask, local=True, max_angle_deg=5.0,
                            max_shift_a=15.0, log=lambda *x: None)
    R, t_px = r["R"], torch.as_tensor(r["t_a"]) / ap
    return [voltools.transform_map(x, R, t_px) for x in (h1, h2)], [round(float(x), 2) for x in r["t_a"]], \
        round(float(voltools.rotation_angle(R)), 3)


def main(argv=None):
    ap_ = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap_.add_argument("--frame", required=True, help="half1 of the frame map (the mask's map)")
    ap_.add_argument("--mask", required=True)
    ap_.add_argument("--dock", required=True, help="half1 of the map the model was docked into")
    ap_.add_argument("--model", required=True)
    ap_.add_argument("--arm", action="append", default=[], help="LABEL=half1.mrc")
    ap_.add_argument("--case", default="case_01")
    ap_.add_argument("--out", default="")
    ap_.add_argument("--write-aligned", default="", help="folder for each arm's halves aligned onto the frame")
    ap_.add_argument("--model-bands", default="", help="extra mean map-model FSC bands, e.g. 8-6,6-4.5")
    ap_.add_argument("--axis-sweep", action="store_true", help="with --global-first: also a sweep of rotation about z "
                     "(0-60 deg) x shift along z (+-48 A), for maps with a six-fold axis along z")
    ap_.add_argument("--global-first", action="store_true", help="each arm placed onto the frame by the better (masked "
                     "NCC after the local alignment) of no placement and a global search (this hand)")
    a = ap_.parse_args(argv)
    dev = gpu.default()
    f1, f2, apx = pair(a.frame, dev)
    frame = 0.5 * (f1 + f2)
    d1, d2, _ = pair(a.dock, dev)
    dock = 0.5 * (d1 + d2)
    mask = torch.as_tensor(read_mrc(a.mask)[0], device=dev).float()
    n = frame.shape[0]
    box_a = n * apx
    mdl = modelval.read_model(a.model)
    mm = modelval.model_map(mdl, n, apx, dev=dev)
    mmask = modelval.model_mask(mdl, n, apx, (0.0, 0.0, 0.0), 3.0, dev=dev)
    rows = []
    for spec in a.arm:
        label, path = spec.split("=", 1)
        h1, h2, ap = pair(path, dev)
        if h1.shape[0] != n or abs(ap - apx) > 1e-3:
            h1, h2 = (voltools.resample(x, ap, apx, n, dev=dev)[0].float() for x in (h1, h2))
        inplace, _ = half_scores(h1, h2, mask, box_a)
        glob_ = None
        if a.global_first:          # the better of: local from the file's own frame, or global placement then local
            def ncc_after_local(x1, x2):
                (y1, y2), _, _ = moved(x1, x2, frame, mask, apx)
                u, w = 0.5 * (y1 + y2) * mask, frame * mask
                u, w = u - u.mean(), w - w.mean()
                return float((u * w).sum() / (u.norm() * w.norm()))
            (p1, p2), t_g, a_g = placed(h1, h2, frame, mask, apx)
            cands = {"local": (h1, h2), "global": (p1, p2)}
            if a.axis_sweep:
                (q1, q2), a_s, dz_s = axis_sweep(h1, h2, frame, mask, apx)
                cands["axis_sweep"] = (q1, q2)
            nccs = {k: ncc_after_local(*v) for k, v in cands.items()}
            use = max(nccs, key=nccs.get)
            glob_ = dict(shift_a=t_g, angle_deg=a_g, **{f"ncc_{k}": round(v, 4) for k, v in nccs.items()}, used=use)
            if a.axis_sweep:
                glob_.update(axis_sweep_angle_deg=a_s, axis_sweep_dz_a=round(dz_s, 2))
            h1, h2 = cands[use]
        (g1, g2), t_f, a_f = moved(h1, h2, frame, mask, apx)
        framed, curve = half_scores(g1, g2, mask, box_a)
        if a.write_aligned:
            from celeris.maputil import write_mrc
            os.makedirs(a.write_aligned, exist_ok=True)
            for k, g in ((1, g1), (2, g2)):
                write_mrc(os.path.join(a.write_aligned, f"{label}_half{k}.mrc"), g.cpu().numpy().astype(np.float32),
                          apx)
        (m1, m2), t_d, a_d = moved(h1, h2, dock, mask, apx)
        fmm = fsc_maps(0.5 * (m1 + m2) * mmask, mm * mmask).cpu().numpy()
        row = dict(arm=label, in_place=inplace, global_placement=glob_, framed=framed, moved_to_frame_a=t_f, moved_to_frame_deg=a_f,
                   model=dict(fsc05=round(box_a / max(fsc_crossing(fmm, 0.5), 1e-6), 3),
                              fsc_45_35=round(band_mean(fmm, box_a, 4.5, 3.5), 4),
                              fsc_6_4=round(band_mean(fmm, box_a, 6.0, 4.0), 4),
                              **{f"fsc_{b}": round(band_mean(fmm, box_a, *map(float, b.split("-"))), 4)
                                 for b in a.model_bands.split(",") if b}),
                   moved_to_dock_a=t_d, moved_to_dock_deg=a_d)
        rows.append(row)
        print(json.dumps(row), flush=True)
    if a.out:
        with open(a.out, "w") as fh:
            json.dump(dict(arguments=public_arguments(a, case=a.case), apix=apx, box=n, arms=rows), fh, indent=1)


if __name__ == "__main__":
    main()
