# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Density modification checked against references independent of the half maps: an atomic model (map-model FSC in
the model mask, modelval.validate) and / or a map of the same protein from other data (FSC in the mask).

    python scripts/denmod_eval.py --half1 h1.mrc --half2 h2.mrc [--mask mask.mrc] --model 6cvm.cif \
        [--ref other_map.mrc] [--out dir] [--components 3] [--save]

The model is docked into the input map first (its model map aligned to the average of the input halves with
voltools.align_maps, hand checked; then the atom coordinates moved and their scale about the box centre refined
against the input map - the pixel sizes of two datasets differ by up to ~2 %). Everything is fitted to the input map,
never to the modified one, so the comparison cannot favour the modification. Map-model FSC does not change when a
map is filtered shell by shell (sharpening, FSC weighting): what it measures is the phases / the distribution within
each shell, i.e. what density modification claims to improve.

Prints: half-map FSC 0.143 (input, cross-validated after, plain after), map-model FSC 0.5 / 0.143 and the mean
map-model FSC over 1/res .. 1/(res-0.6 A) for the input average and the modified average, for each half vs the model,
and for the reference map. --save writes the modified maps and the docked model (.pdb) into --out.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from celeris import denmod, gpu, modelval, voltools  # noqa: E402
from celeris.abinitio import fsc_maps  # noqa: E402
from celeris.maputil import resolution_from_fsc  # noqa: E402


def _read(p):
    import mrcfile
    with mrcfile.open(p, permissive=True) as f:
        h = f.header
        order = (int(h.maps), int(h.mapr), int(h.mapc))             # the array's axes (file order) as x=1, y=2, z=3
        v = np.array(f.data, np.float32)
        if sorted(order) == [1, 2, 3] and order != (3, 2, 1):        # e.g. Phenix's ccp4 maps: to z, y, x
            v = np.ascontiguousarray(np.transpose(v, [order.index(t) for t in (3, 2, 1)]))
        return v, float(f.voxel_size.x)


def _read_into(p, n):
    """A map file put into the n^3 box as (z, y, x): a sub-box written by another program (e.g. Phenix's boxed
    resolve_cryo_em output: n[xyz]start in the file's axis order) is placed back where it was cut out."""
    import mrcfile
    with mrcfile.open(p, permissive=True) as f:
        h = f.header
        order = (int(h.maps), int(h.mapr), int(h.mapc))
        v = np.array(f.data, np.float32)
        start = {int(h.mapc): int(h.nxstart), int(h.mapr): int(h.nystart), int(h.maps): int(h.nzstart)}
    if sorted(order) != [1, 2, 3]:
        order, start = (3, 2, 1), {1: 0, 2: 0, 3: 0}
    if order != (3, 2, 1):
        v = np.ascontiguousarray(np.transpose(v, [order.index(t) for t in (3, 2, 1)]))
    if v.shape == (n, n, n):
        return v
    out = np.zeros((n, n, n), np.float32)
    z0, y0, x0 = start[3], start[2], start[1]
    out[z0:z0 + v.shape[0], y0:y0 + v.shape[1], x0:x0 + v.shape[2]] = v
    return out


def _write(p, v, apix):
    import mrcfile
    with mrcfile.new(p, overwrite=True) as f:
        f.set_data(np.ascontiguousarray(v, np.float32))
        f.voxel_size = apix


def dock(model: modelval.Model, target: np.ndarray, apix: float, mask=None, log=print) -> modelval.Model:
    """The model moved (and scaled about the box centre) into target's frame (origin 0)."""
    from dataclasses import replace
    from celeris.abinitio import _fsc_plan, _fsc_spectra
    n = target.shape[0]
    c = model.xyz.mean(0)
    origin = c - (n // 2) * apix
    density = modelval.prepare_model_map(model, n, apix)
    mm = density(model.xyz, origin)
    al = voltools.align_maps(mm, target, apix, check_hand=True, res_a=6.0, log=log)
    del mm
    R = al["R"].double().numpy()
    t = al["t_a"].double().numpy() / apix
    y = (model.xyz - origin) / apix - n // 2                       # voxels about the centre, x y z
    if al["flipped"]:
        y = y * np.array([1.0, 1.0, -1.0])
    x = y @ R + t                                                  # out(x) = mov(R (x - t)): x = R^T y + t
    flipped, angle = al["flipped"], al["angle_deg"]
    del al
    tv = torch.as_tensor(target, device=gpu.default())
    msk = None if mask is None else torch.as_tensor(mask, device=gpu.default())
    box_a = n * apix

    # Every scale uses the same target and shell grid.
    target_ft = torch.fft.rfftn(tv if msk is None else tv * msk)
    sh, selected = _fsc_plan(tv, tv)[:2]
    del tv

    def score(xyz):
        mv = density(xyz)
        trial_ft = torch.fft.rfftn(mv if msk is None else mv * msk)
        f = _fsc_spectra(target_ft, trial_ft, sh, selected)
        lo, hi = int(box_a / 8), int(box_a / 3.5)
        return float(f[lo:hi].mean())

    best = None
    for sc in np.arange(0.97, 1.0301, 0.005):
        xyz = (x * sc + n // 2) * apix
        v = score(xyz)
        if best is None or v > best[0]:
            best = (v, sc, xyz)
    lo_ = best[1]
    for sc in np.arange(lo_ - 0.004, lo_ + 0.0041, 0.001):
        xyz = (x * sc + n // 2) * apix
        v = score(xyz)
        if v > best[0]:
            best = (v, sc, xyz)
    log(f"[dock] flipped {flipped}, rotation {angle} deg, scale {best[1]:.3f}, mean FSC 8-3.5 A "
        f"{best[0]:.3f}")
    return replace(model, xyz=best[2])


def band_mean(f, box_a, d_lo, d_hi):
    return float(np.nanmean(f[int(np.ceil(box_a / d_lo)):int(box_a / d_hi) + 1]))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--half1", required=True)
    ap.add_argument("--half2", required=True)
    ap.add_argument("--mask", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--ref", default="", help="a map of the same protein from other data (same grid after alignment)")
    ap.add_argument("--out", default="denmod_eval")
    ap.add_argument("--components", type=int, default=3)
    ap.add_argument("--b-factor", type=float, default=0.0)
    ap.add_argument("--save", action="store_true")
    ap.add_argument("--extra-mask", default="", help="another mask (e.g. another program's): the input and modified "
                                                      "maps multiplied by it are scored too")
    ap.add_argument("--sweep", action="append", default=[],
                    help="k=v,k=v: DensityModifySettings to compare (after the main run; against the model only)")
    ap.add_argument("--compare", action="append", default=[],
                    help="label=map.mrc[,half1.mrc,half2.mrc]: another program's result on the same half maps (same "
                         "grid; a boxed sub-map is put back by its header's start), scored the same way; with its half "
                         "maps also their FSC and the cross-validated FSC")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    h1, apix = _read(a.half1)
    h2, _ = _read(a.half2)
    if a.mask:
        mask, _ = _read(a.mask)
    else:
        from celeris.masks import auto_mask
        mask, _ = auto_mask(h1, h2, apix)
    n = h1.shape[0]
    box_a = n * apix
    t0 = time.perf_counter()
    s = denmod.DensityModifySettings(components=a.components, b_factor=a.b_factor)
    r = denmod.density_modify(h1, h2, mask, apix, s)
    out = dict(seconds=r["seconds"], resolution_input_a=r["resolution_input_a"], resolution_cv_a=r["resolution_a"],
               resolution_dm_a=r["resolution_dm_a"], b_factor=r["b_factor"], warnings=r["warnings"])
    print(f"half-map FSC 0.143: input {r['resolution_input_a']:.3f} A, cross-validated {r['resolution_a']:.3f} A, "
          f"modified halves {r['resolution_dm_a']:.3f} A, B {r['b_factor']:.0f} ({r['seconds']} s)")
    res = r["resolution_input_a"]
    before = 0.5 * (h1 + h2)
    after = r["full"]
    maps = dict(input=before, input_x_mask=before * mask, denmod=after,
                input_half1=h1, denmod_half1=r["half1"], input_half2=h2, denmod_half2=r["half2"])
    if a.extra_mask:
        em = np.clip(_read(a.extra_mask)[0], 0, 1)
        maps.update(input_x_extra_mask=before * em, denmod_x_extra_mask=after * em)
        print(f"extra mask: {em.mean() * 100:.2f}% of the box (solvent mask {mask.mean() * 100:.2f}%)")
    dev = gpu.default()
    tm = torch.as_tensor(mask, device=dev)
    th1, th2 = (torch.as_tensor(x, device=dev) for x in (h1, h2))
    f12 = denmod._fsc(th1, th2, tm)
    for c in a.compare:
        lab, files = c.split("=", 1)
        files = files.split(",")
        maps[lab] = _read_into(files[0], n)
        if len(files) == 3:
            p1, p2 = (torch.as_tensor(_read_into(x, n), device=dev) for x in files[1:])
            fp = denmod._fsc(p1, p2, tm).cpu().numpy()
            cv = (denmod._fsc(p1, th2, tm) * denmod._fsc(p2, th1, tm) / f12.clamp_min(1e-3)).cpu().numpy()
            cv = np.where(f12.cpu().numpy() > 0.02, cv, f12.cpu().numpy())
            out.setdefault("compare", {})[lab] = dict(fsc_own_a=resolution_from_fsc(fp, box_a), fsc_cv_a=resolution_from_fsc(cv, box_a))
            print(f"{lab}: its half maps' FSC 0.143 {resolution_from_fsc(fp, box_a):.3f} A, cross-validated "
                  f"{resolution_from_fsc(cv, box_a):.3f} A")
            maps[lab + "_half1"] = _read_into(files[1], n)
    if a.model:
        m = modelval.read_model(a.model)
        keep = ~np.isin(m.resname.astype(str), ("HOH", "WAT", "DOD"))
        m = modelval.subset(m, keep)                 # every per-atom field, alternate-conformer ids too
        md = dock(m, before, apix, mask)
        if a.save:
            modelval.write_pdb(os.path.join(a.out, "model_docked.pdb"), md)
        out["model"] = {}
        for k, v in maps.items():
            vr = modelval.validate(v, md, apix, q=k in ("input", "denmod"), log=lambda *x: None)
            f = vr["curves"]["map_model_masked"]
            sm = vr["summary"]
            out["model"][k] = dict(fsc05_a=sm["map_model_masked_0.5_a"], fsc0143_a=sm["map_model_masked_0.143_a"],
                                   cc_model_mask=sm["cc_model_mask"], band_res_to_res06=round(band_mean(f, box_a, res, res - 0.6), 4),
                                   band_6_to_res=round(band_mean(f, box_a, 6.0, res), 4), q_mean=sm.get("q_mean"),
                                   curve=[round(float(x), 4) for x in f])
            print(f"model vs {k:13s}: FSC 0.5 {sm['map_model_masked_0.5_a']:.2f} A, 0.143 "
                  f"{sm['map_model_masked_0.143_a']:.2f} A, CC (model mask) {sm['cc_model_mask']:.4f}, mean FSC 6 A-{res:.2f} "
                  f"{out['model'][k]['band_6_to_res']:.4f}, {res:.2f}-{res - 0.6:.2f} A "
                  f"{out['model'][k]['band_res_to_res06']:.4f}" + (f", Q {sm['q_mean']:.3f}" if sm.get("q_mean") else ""))
        for sw in a.sweep:
            kw = {}
            for kv in sw.split(","):
                k, v = kv.split("=")
                d = getattr(denmod.DensityModifySettings(), k)
                if isinstance(d, tuple):
                    kw[k] = tuple(float(t) for t in v.split(";") if t)
                elif isinstance(d, bool):
                    kw[k] = v.lower() in ("1", "true", "yes", "on")
                else:
                    kw[k] = type(d)(v)
            rs = denmod.density_modify(h1, h2, mask, apix, denmod.DensityModifySettings(**kw), log=lambda *x: None)
            vr = modelval.validate(rs["full"], md, apix, q=False, log=lambda *x: None)
            f = vr["curves"]["map_model_masked"]
            print(f"sweep {sw:40s}: cv {rs['resolution_a']:.3f} A, own {rs['resolution_dm_a']:.3f} A, model FSC 0.5 "
                  f"{vr['summary']['map_model_masked_0.5_a']:.2f} A, mean {res:.2f}-{res - 0.6:.2f} A "
                  f"{band_mean(f, box_a, res, res - 0.6):.4f}, 6 A-{res:.2f} {band_mean(f, box_a, 6.0, res):.4f} "
                  f"({rs['seconds']} s)")
    if a.ref:
        ref, rap = _read(a.ref)
        al = voltools.align_maps(ref, before, apix, check_hand=True, mask=mask, apix_mov=rap, log=lambda *x: None)
        rv = al["aligned"]
        mt = torch.as_tensor(mask, device=rv.device)
        out["ref"] = {}
        for k, v in maps.items():
            f = fsc_maps(torch.as_tensor(v, device=rv.device) * mt, rv * mt).cpu().numpy()
            out["ref"][k] = dict(fsc05_a=round(resolution_from_fsc(f, box_a, 0.5), 2),
                                 fsc0143_a=round(resolution_from_fsc(f, box_a, 0.143), 2),
                                 band_res_to_res06=round(band_mean(f, box_a, res, res - 0.6), 4),
                                 curve=[round(float(x), 4) for x in f])
            print(f"reference vs {k:13s}: FSC 0.5 {out['ref'][k]['fsc05_a']:.2f} A, 0.143 "
                  f"{out['ref'][k]['fsc0143_a']:.2f} A, mean FSC {res:.2f}-{res - 0.6:.2f} A "
                  f"{out['ref'][k]['band_res_to_res06']:.4f}")
    out["fsc"] = {k: [None if not np.isfinite(x) else round(float(x), 4) for x in v] for k, v in r["fsc"].items()}
    with open(os.path.join(a.out, "denmod_eval.json"), "w") as f:
        json.dump(out, f, indent=1)
    if a.save:
        for k in ("half1", "half2", "map", "map_input"):
            _write(os.path.join(a.out, f"denmod_{k}.mrc"), r[k], apix)
    print(f"total {time.perf_counter() - t0:.1f} s")


if __name__ == "__main__":
    main()
