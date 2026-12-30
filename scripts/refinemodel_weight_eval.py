# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""One refine_model with the RefineModel job's defaults against MAP (the work map), scored against FREE when given: the
development-panel comparison of the weight trials (records/benchmarks/refinemodel-weight-continuous.md).

    RMW_MODE=old|ladder [RMW_PERTURB=0.001 RMW_SEED=1] python scripts/refinemodel_weight_eval.py MODEL MAP RES OUT.json [FREE]

RMW_MODE old: modelrefine.WEIGHT_CONTINUOUS False (the best trial on the NEAR grid); ladder (or anything else): the
default. RMW_PERTURB: Gaussian noise (A) on the input coordinates. OUT holds no paths."""
import sys, json, time, numpy as np, torch, mrcfile
from celeris import modelrefine as mr, modelval as mv
import os
mode = os.environ.get("RMW_MODE", "ladder")
if mode == "old":
    mr.WEIGHT_CONTINUOUS = False
pert = float(os.environ.get("RMW_PERTURB", "0"))
model, mapf, res, out = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
free = sys.argv[5] if len(sys.argv) > 5 else None
def read(p):
    with mrcfile.open(p, permissive=True) as m:
        vol = np.asarray(m.data, np.float32); apix = float(m.voxel_size.x)
        origin = (float(m.header.origin.x), float(m.header.origin.y), float(m.header.origin.z))
        if origin == (0.0, 0.0, 0.0):
            origin = (float(m.header.nxstart) * apix, float(m.header.nystart) * apix, float(m.header.nzstart) * apix)
    return vol, apix, origin
vol, apix, origin = read(mapf)
s = mr.RefineModelSettings()
t0 = time.perf_counter()
mdl = mv.read_model(model)
if pert > 0:
    rng = np.random.default_rng(int(os.environ.get("RMW_SEED", "0")))
    mdl.xyz = mdl.xyz + rng.normal(0, pert, mdl.xyz.shape)
r = mr.refine_model(mdl, vol, apix, res, origin, rotamers=s.rotamers, adp=True, targets=dict(bond=s.target_bonds_a, angle=s.target_angles_deg),
        morph=s.morph, log=lambda t: None, cdl=s.cdl, flips=s.peptide_flips, b_max=s.b_max, final_blur=s.final_blur, adp_atom=s.adp_atom,
        adp_opts=mr.adp_opts_of(s), weights=dict(rama=s.rama_weight))
sec = time.perf_counter() - t0
m = r["model"]
def fsc_mean(v):
    """Mean FSC to the resolution between the model's map and v inside a soft mask 3 A around the atoms."""
    from scipy import ndimage as ndi
    n = v.shape
    mm = mv.model_map(m, n[0], apix, origin)
    mm = mm.cpu().numpy() if hasattr(mm, "cpu") else np.asarray(mm)
    if mm.shape != n:
        return None, None
    ij = np.round((m.xyz - np.asarray(origin)) / apix).astype(int)
    ok = ((ij >= 0) & (ij < np.array(n)[::-1])).all(1)
    occ = np.ones(n, bool); occ[ij[ok, 2], ij[ok, 1], ij[ok, 0]] = False
    d = ndi.distance_transform_edt(occ) * apix
    mask = np.clip((6.0 - d) / 3.0, 0, 1); mask = (0.5 - 0.5 * np.cos(np.pi * mask)).astype(np.float32)
    a, b = np.fft.rfftn(mm * mask), np.fft.rfftn(v * mask)
    fz, fy, fx = np.meshgrid(np.fft.fftfreq(n[0]), np.fft.fftfreq(n[1]), np.fft.rfftfreq(n[2]), indexing="ij")
    sh = np.round(np.sqrt(fz ** 2 + fy ** 2 + fx ** 2) * n[0]).astype(int)
    kmax = int(n[0] * apix / res)
    sel = sh <= kmax
    num = np.bincount(sh[sel], (a[sel] * np.conj(b[sel])).real, kmax + 1)
    pa, pb = np.bincount(sh[sel], np.abs(a[sel]) ** 2, kmax + 1), np.bincount(sh[sel], np.abs(b[sel]) ** 2, kmax + 1)
    f = num / (np.sqrt(pa) * np.sqrt(pb) + 1e-30)
    cc = float((a[sel] * np.conj(b[sel])).real.sum() / (np.sqrt((np.abs(a[sel]) ** 2).sum()) * np.sqrt((np.abs(b[sel]) ** 2).sum())))
    return float(f[2:].mean()), cc
levels = [dict(res=h.get("res"), weight=h.get("weight"), choice=h.get("weight_choice"), backoff=bool(h.get("geometry_backoff")), seconds=h.get("seconds"),
               trials=h.get("trials")) for h in r["history"]]
rec = dict(mode=mode, perturb=pert, levels=levels, seconds=round(sec, 1), map_weight=r["summary"]["map_weight"], final={k: (float(v) if isinstance(v, (int, float, np.floating)) else v) for k, v in r["summary"]["final"].items() if isinstance(v, (int, float, np.floating))})
rec["fsc_work"], rec["cc_work"] = fsc_mean(vol)
if free:
    rec["fsc_free"], rec["cc_free"] = fsc_mean(read(free)[0])
import zlib
rec["crc"] = "%08x" % zlib.crc32(np.ascontiguousarray(np.concatenate([m.xyz, np.asarray(m.b, np.float64)[:, None]], 1)).tobytes())
json.dump(rec, open(out, "w"))
print(out, json.dumps(rec)[:400], flush=True)
