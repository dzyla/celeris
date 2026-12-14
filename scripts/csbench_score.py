# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Score Celeris and cryoSPARC maps of the same particles the same way (docs/benchmark-vs-cryosparc.md).

usage:
  python scripts/csbench_score.py CONFIG.json OUT.json [--no-model] [--no-refine]

CONFIG:
  {"name": "hcn1", "sym": "C4", "model": "/path/5u6o.cif" (optional), "band": [4.5, 3.6] (map-model mean band, A),
   "band2": [7.2, 4.5] (optional: a second band scored from the same placement, keys map_model_band2_mean*),
   "reference": "cryoSPARC NU JNN",          # frame of the common mask (default: the first map)
   "maps": {"cryoSPARC NU JNN": {"h1": ".../JNN_..._half_A.mrc", "h2": "..._half_B.mrc",
                                 "final": ".../JNN_..._map_sharp.mrc" (the program's own sharpened map, optional)},
            "Celeris Refine3D 006": {"h1": ".../j006_half1_unfil.mrc", "h2": ".../j006_half2_unfil.mrc",
                                     "final": ".../j006_sharpened.mrc"}}}

For every map, the same measurement:
  - every map is put in the reference's frame (voltools.align_maps, local search, hand checked); a map on another grid
    is resampled to the reference's first;
  - a rotation within ROT_MIN of a grid rotation (a symmetry operator or an axis permutation between independent
    maps) is applied as an exact voxel permutation and Fourier shift when the grid rotation correlates with the
    reference within SNAP_TOL of the refined rotation; any other rotation by cubic-spline resampling;
  - ONE common mask: masks.auto_mask (the Sharpen job's automatic mask) of the summed, std-normalised half maps of all
    maps - the same mask for every map;
  - corrected masked FSC (sharpen.postprocess: phase-randomisation corrected, maputil.resolution_from_fsc's rule for
    every number) 0.143 and 0.5, the interpolated 0.143 crossing, unmasked 0.143, the mean corrected FSC in `band`;
  - cFAR and sphericity (diagnostics.directional_fsc_3d, same mask);
  - our Sharpen of each pair in the common mask with its own automatic B, and again with one matched B (the mean of
    the automatic ones), so that filtering is the same for both programs;
  - with a model: the deposited model docked into each map (modelfit.fit_model, global search, both hands), map-model
    FSC 0.5 (masked) and its mean in `band`; then the docked model refined into each map (modelrefine.refine_model at
    the map's own resolution, same settings) and scored by modelval.report (CC_mask / volume / peaks / box, Q-score,
    geometry): for our Sharpen at the matched B x the common mask, and for the program's own sharpened map x the
    common mask (masked vs masked only - a map with exact zeros outside its own mask is reported, not compared).
  - also, with a model: the map-model FSC of the same placement in the common solvent mask
    (map_model_band_mean_common_mask, map_model_common_mask_05_a);
  - --dock-once: in addition, ONE placement for every map: the model docked once into the mean of all maps' matched-B
    sharpened maps (all in the reference frame), then scored against each map in the model mask and in the common
    solvent mask ("dock_once" per map). Per-map docking can move the model by a fraction of a degree / Angstrom between
    maps; one placement removes that from the comparison.
Needs a GPU (CUDA_VISIBLE_DEVICES; held in the machine's GPU ledger when it is on); ~2-6 min per map with a model.
"""
import argparse
import json
import time

import numpy as np

LOCAL_MIN_SCORE = 0.6   # local alignment NCC below this: retry globally (maps of one start read 0.75-0.999)
ROT_MIN = 2.0     # deg: maps started from one map share its frame; align_maps' own scatter is ~0.5 deg, so smaller
                  # rotations are not applied (interpolating one program's halves would damp its FSC)


def grid_rotations():
    """The 24 proper rotations that map the voxel grid onto itself about the box centre (signed axis permutations,
    det +1), as 3x3 float64 arrays acting on (x, y, z)."""
    import itertools
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            P = np.zeros((3, 3))
            for i, (j, sg) in enumerate(zip(perm, signs)):
                P[i, j] = sg
            if round(np.linalg.det(P)) == 1:
                out.append(P)
    return out


def nearest_grid_rotation(R):
    """(P, residual_deg): the grid rotation closest to R and the angle of P^T R. Independent maps of a symmetric
    particle often differ by a symmetry operator or an axis permutation (180 deg, 120 deg about a body diagonal), which
    are grid rotations: applied exactly they need no interpolation."""
    R = np.asarray(R, np.float64).reshape(3, 3)
    best = None
    for P in grid_rotations():
        c = (np.trace(P.T @ R) - 1) / 2
        ang = float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))
        if best is None or ang < best[1]:
            best = (P, ang)
    return best


SNAP_TOL = 0.002  # a grid rotation replaces the refined one only when its correlation with the reference is at most
                  # this much lower (a real misalignment of 1-2 deg costs far more and is not snapped)


def sphere_ncc(a, b):
    """Normalised cross-correlation of two maps inside the sphere of radius 0.45 box about the centre."""
    import torch
    n = a.shape[0]
    c = torch.arange(n, device=a.device, dtype=torch.float32) - n // 2
    z, y, x = torch.meshgrid(c, c, c, indexing="ij")
    m = (x * x + y * y + z * z) <= (0.45 * n) ** 2
    u, w = a[m].double(), b[m].double()
    u, w = u - u.mean(), w - w.mean()
    return float((u * w).sum() / (u.norm() * w.norm()).clamp_min(1e-30))


def spline_transform(v, R, t_px):
    """out(x) = v(R (x - t)) as voltools.transform_map, by cubic B-spline interpolation (scipy affine_transform,
    periodic), on the CPU: the fallback for rotations that are not grid rotations. No coordinate grids are made."""
    import torch
    from scipy import ndimage
    a = v.detach().cpu().double().numpy()
    n = a.shape[0]
    Rz = np.asarray(R, np.float64).reshape(3, 3)[::-1, ::-1]           # (x, y, z) -> the array's (z, y, x) order
    tz = np.asarray(t_px, np.float64)[::-1]
    c = np.full(3, float(n // 2))
    out = ndimage.affine_transform(a, Rz, offset=c - Rz @ (c + tz), order=3, mode="grid-wrap")
    return torch.as_tensor(out, dtype=torch.float32, device=v.device)


def choose_move(mov, ref, R, t_px, rot_min=None, tol=SNAP_TOL):
    """How to move mov (already hand-flipped) onto ref for a rotation R (> ROT_MIN) and shift t: "grid" (the nearest
    grid rotation, exact) when R lies within rot_min of it AND the grid rotation correlates with ref within tol of R
    itself, else "spline" (R by cubic spline). Returns (kind, P, info)."""
    import torch
    from celeris import voltools as vt
    rot_min = ROT_MIN if rot_min is None else rot_min
    R = np.asarray(R, np.float64).reshape(3, 3)
    P, resid = nearest_grid_rotation(R)
    info = dict(grid_residual_deg=round(resid, 3))
    if resid > rot_min:
        return "spline", None, info
    g = vt.fourier_shift(grid_rotate(mov, P), t_px)
    r = spline_transform(mov, R, t_px)
    sg, sr = sphere_ncc(g, ref), sphere_ncc(r, ref)
    info.update(score_grid=round(sg, 5), score_refined=round(sr, 5))
    return ("grid" if sg >= sr - tol else "spline"), P, info


def grid_rotate(v, P):
    """out(x) = v(P x), x in voxels about the centre n // 2 (voltools.transform_map's convention), exactly: a
    permutation of the voxels, periodic at the box edge (as the Fourier shift that follows). Each source coordinate
    depends on one output coordinate, so three broadcast 1-D indices do it without an n^3 coordinate array."""
    import torch
    n = v.shape[0]
    P = np.rint(np.asarray(P, np.float64)).astype(int)
    c = torch.arange(n, device=v.device) - n // 2
    shape = {0: (1, 1, n), 1: (1, n, 1), 2: (n, 1, 1)}                 # output axis of x, y, z in a (z, y, x) array
    idx = []
    for k in range(3):                                                 # source coordinate k = sign * x_j
        j = int(np.flatnonzero(P[k])[0])
        idx.append(((int(P[k, j]) * c + n // 2) % n).reshape(shape[j]))
    return v[idx[2], idx[1], idx[0]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config")
    ap.add_argument("out")
    ap.add_argument("--no-model", action="store_true")
    ap.add_argument("--no-refine", action="store_true")
    ap.add_argument("--dock-once", action="store_true", help="also score one placement (docked into the mean map)")
    a = ap.parse_args()
    import torch
    from celeris import api, modelval as mv, voltools as vt, modelfit as mf, modelrefine as mr, diagnostics as dg
    from celeris.maputil import read_mrc, fsc_crossing
    from celeris.masks import auto_mask
    cfg = json.load(open(a.config))
    q = lambda *x: None                                             # noqa: E731
    from celeris import gpu
    from celeris.cli import _hold_gpus
    _hold_gpus([0], 1, every=True)                                  # the machine's GPU ledger (no-op when off)
    dev = gpu.default()
    from celeris.abinitio import fsc_maps
    cmask_t = None

    def common_mask_scores(placed, h1, h2):
        """Map-model FSC of a placed model against the half-map average in the common solvent mask."""
        mm = mv.model_map(mv.one_conformer(placed), n, apix, dev=dev)
        v = torch.as_tensor(0.5 * (h1 + h2), device=dev)
        v = v - v[cmask_t <= 0].mean()                              # solvent at 0, as the model map's
        f = fsc_maps(v * cmask_t, mm * cmask_t).cpu().numpy().astype(np.float64)
        from celeris.maputil import resolution_from_fsc
        r = dict(map_model_common_mask_05_a=round(float(resolution_from_fsc(f, box_a, 0.5)), 2))
        k = np.arange(len(f))
        for tag, b in (("", band), ("2", band2)):
            if b:
                r[f"map_model_band{tag}_mean_common_mask"] = round(float(f[(k >= box_a / b[0]) & (k <= box_a / b[1])].mean()), 4)
        return r

    def model_mask_scores(placed, h1, h2):
        v = mv.validate(0.5 * (h1 + h2), placed, apix, h1, h2, q=False, log=q)
        s = v["summary"]
        r = dict(map_model_masked_05_a=s.get("map_model_masked_0.5_a"), map_model_05_a=s.get("map_model_0.5_a"))
        f = np.asarray(v["curves"]["map_model_masked"], np.float64)
        k = np.arange(len(f))
        for tag, b in (("", band), ("2", band2)):
            if b:
                r[f"map_model_band{tag}_mean"] = round(float(f[(k >= box_a / b[0]) & (k <= box_a / b[1])].mean()), 4)
        return r
    names = list(cfg["maps"])
    ref_name = cfg.get("reference", names[0])
    names = [ref_name] + [n for n in names if n != ref_name]
    band = cfg.get("band")
    band2 = cfg.get("band2")                    # optional second band, same placement (map_model_band2_mean*)
    out = dict(config=cfg, maps={}, started=time.strftime("%Y-%m-%d %H:%M:%S"))

    def rd(p):
        v, ap_ = read_mrc(p)
        return np.asarray(v, np.float32), float(ap_)

    halves, finals = {}, {}
    r1, apix = rd(cfg["maps"][ref_name]["h1"])
    n = r1.shape[0]
    for nm in names:
        c = cfg["maps"][nm]
        h1, a1 = rd(c["h1"])
        h2, _ = rd(c["h2"])
        info = dict(box=h1.shape[0], apix=a1)
        fin = rd(c["final"])[0] if c.get("final") else None
        if h1.shape[0] != n or abs(a1 - apix) > 1e-3:
            h1, h2 = (vt.resample(x, a1, apix, n)[0].cpu().numpy() for x in (h1, h2))
            fin = None if fin is None else vt.resample(fin, a1, apix, n)[0].cpu().numpy()
            info["resampled"] = True
        if nm != ref_name:
            al = vt.align_maps(h1 + h2, halves[ref_name][0] + halves[ref_name][1], apix, check_hand=True,
                               local=not c.get("global_align"), log=q)
            if not c.get("global_align") and al["score"] < LOCAL_MIN_SCORE:
                # a frame the local search cannot reach (e.g. another program's Dn axis convention: D3 = 30 deg about
                # z): search globally, keep the better
                alg = vt.align_maps(h1 + h2, halves[ref_name][0] + halves[ref_name][1], apix, check_hand=True,
                                    local=False, log=q)
                info["align_local_score"] = round(float(al["score"]), 4)
                if alg["score"] > al["score"]:
                    al = alg
                    info["align_global_retry"] = True
            t_px = np.asarray(al["t_a"], np.float64) / apix
            info.update(align_angle_deg=round(float(al["angle_deg"]), 3), align_shift_a=[round(float(x), 2) for x in
                        np.asarray(al["t_a"])], flipped=bool(al["flipped"]), align_score=round(float(al["score"]), 4))

            # a rotation within ROT_MIN of a grid rotation (a symmetry operator or an axis permutation between two
            # independent maps) is applied exactly when the grid rotation fits the reference as well as the refined one
            # (within SNAP_TOL), so the moved halves are not resampled; other rotations by cubic spline. Trilinear
            # resampling changed the map-model FSC of the same halves by -0.010 .. +0.041 (record benchmark-tag, section D)
            kind, P = None, None
            if al["angle_deg"] > ROT_MIN:
                fl = (lambda x: np.asarray(vt.flip_hand(x))) if al["flipped"] else (lambda x: x)
                kind, P, minfo = choose_move(torch.as_tensor(fl(h1 + h2), device=dev),
                                             torch.as_tensor(halves[ref_name][0] + halves[ref_name][1], device=dev),
                                             al["R"].cpu().numpy(), t_px)
                info.update(minfo)
                if P is not None:                                # the nearest grid rotation, applied or not
                    info["nearest_grid_rotation"] = [[int(round(x)) for x in row] for row in P]

            def move(x):
                v = torch.as_tensor(np.asarray(vt.flip_hand(x)) if al["flipped"] else x, device=dev)
                if kind == "grid":                               # grid rotation, then shift: both exact
                    return vt.fourier_shift(grid_rotate(v, P), t_px).cpu().numpy()
                if kind == "spline":                             # other rotations: cubic spline (both halves alike)
                    return spline_transform(v, al["R"].cpu().numpy(), t_px).cpu().numpy()
                return vt.fourier_shift(v, t_px).cpu().numpy()   # flip and shift only: exact
            if al["angle_deg"] > ROT_MIN or np.abs(t_px).max() > 0.3 or al["flipped"]:
                h1, h2 = move(h1), move(h2)
                fin = None if fin is None else move(fin)
                info["moved"] = {"grid": "grid rotation (exact)", "spline": "rotated (cubic spline)"}.get(
                    kind, "shifted (exact)")
                if kind is not None:                     # the measured move, to bring a mask back to the map's own
                    info["align_R"] = [[round(float(x), 7) for x in row] for row in np.asarray(al["R"].cpu())]
                    info["align_t_px"] = [round(float(x), 4) for x in t_px]     # frame (heldout_refine score)
        if fin is not None:
            info["final_exact_zero_frac"] = round(float((fin == 0).mean()), 4)
        halves[nm], finals[nm] = (h1, h2), fin
        out["maps"][nm] = info
        print(nm, info, flush=True)

    if cfg.get("model") and not a.no_model:
        # the hand: dock the model into the reference once, both hands; a mirrored winner flips every map
        h1, h2 = halves[ref_name]
        fit0 = mf.fit_model(mv.read_model(cfg["model"]), 0.5 * (h1 + h2), apix, 6.0, sym=cfg.get("sym", "C1"),
                            check_hand=True, log=q)
        out["hand_check"] = dict(cc=round(float(fit0["cc"]), 4), cc_other_hand=fit0.get("cc_other_hand"),
                                 flipped=bool(fit0["hand_flipped"]))
        print("hand check", out["hand_check"], flush=True)
        if fit0["hand_flipped"]:
            for nm in names:
                halves[nm] = tuple(np.ascontiguousarray(vt.flip_hand(x)) for x in halves[nm])
                if finals[nm] is not None:
                    finals[nm] = np.ascontiguousarray(vt.flip_hand(finals[nm]))

    # one common mask from all maps (or from cfg "mask_from": those maps only - later arms scored in an earlier mask)
    basis = cfg.get("mask_from") or names
    out["mask_from"] = basis
    s1 = sum(halves[nm][0] / halves[nm][0].std() for nm in basis)
    s2 = sum(halves[nm][1] / halves[nm][1].std() for nm in basis)
    mask, minfo = auto_mask(s1, s2, apix)
    mask = np.clip(np.asarray(mask, np.float32), 0, 1)
    out["mask"] = dict(volume_nm3=round(float(mask.sum()) * apix ** 3 / 1e3, 1), fraction=round(float(mask.mean()), 4))
    from celeris.maputil import write_mrc
    write_mrc(a.out.replace(".json", "_mask.mrc"), mask, apix)
    cmask_t = torch.as_tensor(mask, device=dev)

    box_a = n * apix
    for nm in names:
        h1, h2 = halves[nm]
        sh = api.sharpen_maps(h1, h2, apix, mask)
        r = out["maps"][nm]
        r.update(res_0143_a=round(sh["resolution_a"], 3), res_05_a=None, res_unmasked_a=round(
            sh["resolution_unmasked_a"], 3), b_auto=round(sh["b_auto"], 1))
        from celeris.sharpen import postprocess, SharpenSettings
        pp = postprocess(h1, h2, mask, apix, SharpenSettings(local_res=False))
        f_c = np.asarray(pp["fsc"]["corrected"], np.float64)
        r["res_05_a"] = round(pp["resolution_05_a"], 3)
        try:
            r["res_0143_interp_a"] = round(box_a / fsc_crossing(f_c, 0.143), 3)
        except Exception:                                       # noqa: BLE001
            pass
        if band:
            k = np.arange(len(f_c))
            sel = (k >= box_a / band[0]) & (k <= box_a / band[1])
            r["fsc_band_mean"] = round(float(f_c[sel].mean()), 4)
        d = dg.directional_fsc_3d(h1, h2, apix, mask)
        rnd = lambda x: None if x is None else round(float(x), 3)          # noqa: E731 - None: not measured
        r.update(cfar=rnd(d["cfar"]), sphericity=rnd(list(d["sphericity"].values())[0]))
        r["_sharp_auto"] = sh
        print(nm, {k: v for k, v in r.items() if not k.startswith("_")}, flush=True)

    b_match = float(np.mean([out["maps"][nm]["b_auto"] for nm in basis]))
    out["b_matched"] = round(b_match, 1)
    for nm in names:
        h1, h2 = halves[nm]
        out["maps"][nm]["_sharp_matched"] = api.sharpen_maps(h1, h2, apix, mask, b_factor=b_match)

    if cfg.get("model") and not a.no_model:
        model = mv.read_model(cfg["model"])
        for nm in names:
            r = out["maps"][nm]
            shm = r["_sharp_matched"]
            res = r["res_0143_a"]
            t0 = time.time()
            fit = mf.fit_model(model, shm["map"], apix, res, sym=cfg.get("sym", "C1"), check_hand=False, log=q)
            placed = fit["model"]
            r["dock"] = dict(cc=round(float(fit["cc"]), 4), seconds=round(time.time() - t0, 1))
            h1, h2 = halves[nm]
            r.update(model_mask_scores(placed, h1, h2))
            r.update(common_mask_scores(placed, h1, h2))
            if a.no_refine:
                continue
            arms = [("our Sharpen, matched B, common mask", shm["map"] * mask)]
            if finals[nm] is not None:
                arms.append(("own sharpened map x common mask", finals[nm] * mask))
            r["model_refined"] = {}
            for arm, vol in arms:
                t0 = time.time()
                rr = mr.refine_model(placed, vol, apix, res, log=q)
                rep = mv.report(vol, rr["model"], apix, res_a=res, q=True, geometry=True, log=q)["summary"]
                keep = {k: v for k, v in rep.items() if isinstance(v, (int, float, str)) and k != "warnings"}
                sm = rr.get("summary") or {}
                keep["refine"] = {k: v for k, v in sm.items() if isinstance(v, (int, float))}
                # the restraint library's own geometry of the refined model (restraints.validate): rotamers, bonds in A
                keep["refine"].update({f"final_{k}": v for k, v in (sm.get("final") or {}).items()
                                       if isinstance(v, (int, float))})
                keep["seconds"] = round(time.time() - t0, 1)
                r["model_refined"][arm] = keep
                print(nm, arm, {k: keep.get(k) for k in ("cc_mask", "cc_volume", "cc_peaks", "cc_box", "q_mean",
                                                         "rama_favoured_pct", "rama_outliers_pct",
                                                         "rotamer_outliers_pct", "clash_score", "bond_rmsd",
                                                         "angle_rmsd", "bond_rmsz", "angle_rmsz")},
                      {k: v for k, v in keep["refine"].items() if "rot" in k or "rama" in k}, flush=True)
            torch.cuda.empty_cache() if torch.cuda.is_available() else None
        if a.dock_once:
            mean_map = np.mean([out["maps"][nm]["_sharp_matched"]["map"] for nm in basis], axis=0)
            res_mean = float(np.mean([out["maps"][nm]["res_0143_a"] for nm in basis]))
            fit = mf.fit_model(model, mean_map, apix, res_mean, sym=cfg.get("sym", "C1"), check_hand=False, log=q)
            out["dock_once"] = dict(into="mean of the matched-B sharpened maps", cc=round(float(fit["cc"]), 4),
                                    res_a=round(res_mean, 2))
            for nm in names:
                h1, h2 = halves[nm]
                out["maps"][nm]["dock_once"] = dict(**model_mask_scores(fit["model"], h1, h2),
                                                    **common_mask_scores(fit["model"], h1, h2))
                print(nm, "dock once", out["maps"][nm]["dock_once"], flush=True)
    for nm in names:
        for k in [k for k in out["maps"][nm] if k.startswith("_")]:
            del out["maps"][nm][k]
    out["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print("WROTE", a.out)


if __name__ == "__main__":
    main()
