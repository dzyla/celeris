# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Score a helical map of an amyloid filament against its deposited map and model, both hands.

usage: amyloid_eval.py OUR_MAP.mrc DEPOSITED_MAP.map DEPOSITED_MODEL.cif OUT.json [--res 4.0] [--case ID]

The deposited map is the reference grid. Our map is resampled onto it and aligned (global rotation and shift search,
voltools.align_maps; a helical map has a free rotation about its axis and a free shift along it) once as it is and once
mirrored; for each hand the map-map FSC (masked by the model's map) and the map-model FSC (the deposited model's map
at the deposited grid, low-passed at --res) are reported, and the better hand is named. The hand is therefore never
chosen for the user: both are listed. Also reports the helical symmetry the deposited header states. The output
holds numbers only (no paths).
"""
import argparse
import json

import mrcfile
import numpy as np
import torch

from celeris import voltools as vt
from celeris.maputil import resolution_from_fsc


def read_map(path):
    with mrcfile.open(path, permissive=True) as m:
        a = np.asarray(m.data, np.float32).copy()
        apix = float(m.voxel_size.x)
        org = np.array([m.header.origin.x, m.header.origin.y, m.header.origin.z], float)
        nst = np.array([m.header.nxstart, m.header.nystart, m.header.nzstart], float)
    return a, apix, org, nst


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ours")
    ap.add_argument("deposited")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--res", type=float, default=4.0)
    ap.add_argument("--case", default="")
    ap.add_argument("--rise", type=float, default=0.0, help="deposited helical rise (A): the model is repeated along it")
    ap.add_argument("--twist", type=float, default=0.0, help="deposited helical twist (deg); its sign is tried both ways")
    ap.add_argument("--model-only", action="store_true", help="only the deposited model's map against the deposited map")
    a = ap.parse_args()
    from celeris.modelval import read_model, subset
    from celeris.molmap import model_to_map
    ref, apix, org, nst = read_map(a.deposited)
    mov, apix_m, _, _ = read_map(a.ours)
    n = ref.shape[0]
    sd = ref.reshape(n, -1).std(1)
    zs = np.where(sd > 0.2 * sd.max())[0]                  # the slices the deposited map holds density in (some are masked
    z_lo, z_hi = int(zs.min()), int(zs.max())              # to a few layers): the comparison is made there only
    cmask = np.zeros(ref.shape, bool)
    cmask[z_lo:z_hi + 1] = True
    model = read_model(a.model)
    origin = org if np.any(org) else nst * apix
    # the deposited model's map on the deposited grid (x y z order of origin)
    cen = np.array([0.5 * n * apix, 0.5 * n * apix])        # the helical axis: the middle of the deposited map's box

    def extended(tw):
        """The deposited model repeated by the deposited screw (about the map's axis) over the map's whole length."""
        if a.rise <= 0:
            return model
        k = np.arange(-int(0.5 * n * apix / a.rise) - 1, int(0.5 * n * apix / a.rise) + 2)
        # the unit: per distinct chain length the chain nearest the middle of the map along the axis (the deposited
        # chains are successive layers); the screw makes the rest
        ch = np.asarray(model.chain)
        z_mid = origin[2] + 0.5 * n * apix
        units = {}
        for c in sorted(set(ch)):
            m = ch == c
            key = int(m.sum())
            zc = float(np.asarray(model.xyz)[m][:, 2].mean())
            if key not in units or abs(zc - z_mid) < abs(units[key][1] - z_mid):
                units[key] = (c, zc)
        sel = np.isin(ch, [u[0] for u in units.values()])
        model_u = subset(model, sel)
        xyz, parts = np.asarray(model_u.xyz, np.float64), []
        zref = float(np.mean([u[1] for u in units.values()]))
        for i in k:
            t = np.radians(i * tw)
            R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            q = xyz.copy()
            q[:, :2] = (xyz[:, :2] - cen) @ R.T + cen
            q[:, 2] = xyz[:, 2] + (i * a.rise)
            parts.append(q)
        big = np.concatenate(parts)
        keep = (big[:, 2] > origin[2] + z_lo * apix) & (big[:, 2] < origin[2] + (z_hi + 1) * apix)
        rep = lambda x: np.tile(np.asarray(x), len(k))[keep]
        from dataclasses import replace
        return replace(model_u, xyz=big[keep].astype(np.float32), element=rep(model_u.element), b=rep(model_u.b),
                       occ=rep(model_u.occ), name=rep(model_u.name), resname=rep(model_u.resname),
                       chain=rep(model_u.chain), resseq=rep(model_u.resseq), het=rep(model_u.het),
                       altloc=rep(model_u.altloc), ss=None, links=None)
    best = None
    for tw in ([a.twist, -a.twist] if a.rise > 0 and a.twist else [0.0]):
        m_ = extended(tw)
        mm_, _, _ = model_to_map(m_, a.res, apix=apix, box=n, origin_a=origin)
        x, y = mm_[cmask] - mm_[cmask].mean(), ref[cmask] - ref[cmask].mean()
        c = float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
        if best is None or c > best[0]:
            best = (c, tw, mm_)
    cc_model, tw_used, mm = best
    if a.model_only:
        print(json.dumps(dict(deposited_model_map_cc=round(cc_model, 3), twist_used=tw_used)))
        return
    if mm.shape != ref.shape:
        raise SystemExit(f"model map {mm.shape} vs deposited map {ref.shape}: a non-cubic deposited map is not handled")
    mask = (torch.from_numpy(mm) > 0.05 * float(mm.max())).float()
    k = torch.nn.functional.max_pool3d(mask[None, None], 11, 1, 5)[0, 0]       # grown by 5 voxels
    k[:z_lo] = 0
    k[z_hi + 1:] = 0
    res = dict(case=a.case, apix_ref=apix, apix_ours=apix_m, hands={}, deposited_model_map_cc=round(cc_model, 3),
               model_twist_sign_used=tw_used)
    for hand, v in (("as_is", mov), ("mirrored", vt.flip_hand(mov).cpu().numpy() if hasattr(vt.flip_hand(mov), "cpu")
                                     else vt.flip_hand(mov))):
        r = vt.align_maps(v, ref, apix, check_hand=False, mask=k.numpy(), apix_mov=apix_m, res_a=a.res, log=lambda *x: None)
        al = np.asarray(r["aligned"])
        mf = vt.map_fsc(al, ref, apix, mask=k.numpy())
        mmf = vt.map_fsc(al, mm, apix, mask=k.numpy())
        res["hands"][hand] = dict(ncc=round(float(r["score"]), 4), map_map_fsc_0143_a=mf["fsc_masked_0.143_a"],
                                  map_map_fsc_05_a=mf["fsc_masked_0.5_a"],
                                  map_model_fsc_05_a=mmf["fsc_masked_0.5_a"], map_model_fsc_0143_a=mmf["fsc_masked_0.143_a"])
    best = max(res["hands"], key=lambda h: res["hands"][h]["ncc"])
    res["better_hand"] = best
    res["better"] = res["hands"][best]
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
