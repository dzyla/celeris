# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""3D template matching in tomograms: Celeris (legacy tomo_pick.match, the exhaustive engine and the cascade of
tomo_tm.py) against pytom-match-pick on the same tomogram, template, mask and wedge, scored against annotations.

usage:
  python scripts/tomo_tm_eval.py prep <out> --rec TS_027.rec --truth TS_027_cyto_ribosomes.csv --tlt TS_027.rawtlt
         --template emd_14408.map [--apix 20] [--rec-apix 13.48] [--diameter 300] [--no-invert]
      writes <out>/tomo.mrc (Fourier-binned to --apix, outliers clipped), null.mrc (the same amplitudes, random phases),
      template.mrc (the map at that voxel size, low-passed to 2.5 voxels, dark), mask.mrc (soft sphere of the diameter),
      tilts.tlt (signed as the tomogram's wedge), truth.npy (Å, tomo_pick frame), meta.json
  python scripts/tomo_tm_eval.py ours <out> <tag> --mode exhaustive|cascade|legacy [--step 15] [--sieve-step 20]
         [--sieve-apix 0] [--local-deg 0] [--null] [--gpu-name]
      runs the search, writes <out>/<tag>.json (time, peak GPU memory, statistics, threshold, precision / recall / F1
      within 70 / 135 Å at the erfc threshold (1 false pick) and the best over thresholds) and <tag>_picks.npz
  python scripts/tomo_tm_eval.py pytom <out> <tag> <pytom output folder> [--null] [--seconds S]
      reads pytom-match-pick's <tomo>_scores.mrc / _angles.mrc / job json: the same candidate extraction and erfc rule
      (its own sigma and search size), and its own pytom_extract_candidates star if present
  python scripts/tomo_tm_eval.py compare <out> <tagA> <tagB> [--within 20]
      search completeness: of A's picks above its threshold, the share B also has within --within Å, and vice versa
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celeris import gpu                                                       # noqa: E402
from celeris import tomo_pick as tk                                           # noqa: E402
from celeris import tomo_tm as tt                                             # noqa: E402


def log(*a):
    print(*a, flush=True)


def read_mrc(path):
    import mrcfile
    with mrcfile.open(path, permissive=True) as m:
        return np.asarray(m.data, np.float32).copy(), float(m.voxel_size.x)


def write_mrc(path, v, apix):
    import mrcfile
    with mrcfile.new(path, overwrite=True) as m:
        m.set_data(np.asarray(v, np.float32))
        m.voxel_size = apix


def precision_recall(truth, got, within):
    from celeris.tomonet import precision_recall as pr
    return pr(truth, got, within)


# ------------------------------------------------------------------------------------------------ prep
def wedge_sign(v: torch.Tensor, apix: float, tilts: np.ndarray) -> float:
    """The tilt-angle sign whose missing wedge leaves less of the tomogram's power outside it."""
    p = torch.fft.rfftn(v - v.mean()).abs() ** 2
    best = None
    for sg in (1.0, -1.0):
        th = np.radians(tilts) * sg
        w = tk.TiltTransfer(np.c_[np.sin(th), np.zeros_like(th), np.cos(th)], step_deg=2.0)
        kz, ky, kx = tk.freq3(v.shape, apix, v.device)
        k = torch.sqrt(kz ** 2 + ky ** 2 + kx ** 2)
        sig = torch.clamp(k * math.sin(math.radians(w.step_deg) / 2), min=1.0 / (v.shape[0] * apix))
        cover = torch.zeros_like(k)
        for n in w.normals:
            cover = torch.maximum(cover, torch.exp(-0.5 * (((kx * n[0] + ky * n[1] + kz * n[2]).abs()) / sig) ** 2))
        inside = float((p * cover).sum() / p.sum())
        if best is None or inside > best[1]:
            best = (sg, inside)
    return best[0]


def prep(a):
    os.makedirs(a.out, exist_ok=True)
    v, hdr = read_mrc(a.rec)
    ra = a.rec_apix or hdr
    samp = v[:, ::8, ::8]
    samp = samp[np.isfinite(samp)]
    lo, hi = np.percentile(samp, [0.01, 99.99])
    v = np.clip(np.nan_to_num(v, nan=float(np.median(samp)), posinf=hi, neginf=lo), lo, hi)
    t = tk.Tomogram(torch.as_tensor(v), (ra, ra, ra))
    xyz = np.loadtxt(a.truth, delimiter=",", ndmin=2)[:, :3]
    truth = t.to_angstrom(xyz[:, ::-1])                                       # csv x, y, z voxels -> Å
    if a.apix > ra:
        t = tk.rebin(t, a.apix)
    ap = float(np.mean(t.apix))
    vol = t.data.numpy()
    write_mrc(os.path.join(a.out, "tomo.mrc"), vol, ap)
    write_mrc(os.path.join(a.out, "null.mrc"), tk.phase_random(vol, 7), ap)
    tilts = np.loadtxt(a.tlt).ravel()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    sg = wedge_sign(t.data[::2, ::2, ::2].to(dev), 2 * ap, tilts)
    np.savetxt(os.path.join(a.out, "tilts.tlt"), tilts * sg, fmt="%.2f")
    lp = 2.5 * ap
    ref = tk.prepare_reference(a.template, ap, lp, not a.no_invert)
    write_mrc(os.path.join(a.out, "template.mrc"), ref, ap)
    b = ref.shape[0]
    mask = tk.soft_ball(b, min(0.5 * a.diameter / ap, b / 2 - 2), 2.0).numpy()
    write_mrc(os.path.join(a.out, "mask.mrc"), mask, ap)
    np.save(os.path.join(a.out, "truth.npy"), truth)
    meta = dict(apix=ap, shape=list(vol.shape), box=b, diameter=a.diameter, lowpass=lp, highpass=2 * a.diameter,
                wedge_sign=sg, truth=len(truth), rec=a.rec, template=a.template)
    json.dump(meta, open(os.path.join(a.out, "meta.json"), "w"), indent=1)
    log(json.dumps(meta))


# ------------------------------------------------------------------------------------------------ scoring
def score_picks(out, X, sc, cutoff, extra=None):
    truth = np.load(os.path.join(out, "truth.npy"))
    res = dict(cutoff=cutoff, candidates=len(sc))
    for w in (70.0, 135.0):
        k = sc >= cutoff if cutoff is not None else np.ones(len(sc), bool)
        res[f"erfc_{w:g}A"] = precision_recall(truth, X[k], w)
        o = np.argsort(-sc)
        best = dict(f1=0.0)
        for n in np.unique(np.linspace(20, len(o), 120).astype(int)):
            r = precision_recall(truth, X[o[:n]], w)
            if r["f1"] > best["f1"]:
                best = dict(r, threshold=round(float(sc[o[n - 1]]), 4))
        res[f"best_{w:g}A"] = best
    if extra:
        res.update(extra)
    return res


def load_inputs(out, null=False, dev="cuda"):
    meta = json.load(open(os.path.join(out, "meta.json")))
    v, ap = read_mrc(os.path.join(out, "null.mrc" if null else "tomo.mrc"))
    ref, _ = read_mrc(os.path.join(out, "template.mrc"))
    mask, _ = read_mrc(os.path.join(out, "mask.mrc"))
    tilts = np.loadtxt(os.path.join(out, "tilts.tlt")).ravel()
    th = np.radians(tilts)
    step = float(np.median(np.diff(np.sort(tilts))))
    tr = tk.TiltTransfer(np.c_[np.sin(th), np.zeros_like(th), np.cos(th)], step_deg=max(step, 0.5))
    return meta, tk.Tomogram(torch.as_tensor(v, device=dev), (ap,) * 3), ref, torch.as_tensor(mask, device=dev), tr


def ours(a):
    dev = gpu.default()
    meta, tomo, ref, mask, tr = load_inputs(a.out, a.null, dev)
    ap = meta["apix"]
    D = meta["diameter"]
    band = (meta["highpass"], meta["lowpass"])
    b = ref.shape[0]
    W = tr.weight(b, ap, dev)
    md = a.min_dist or 0.5 * D
    torch.cuda.reset_peak_memory_stats() if torch.cuda.is_available() else None
    gpu.synchronize(dev)
    t0 = time.perf_counter()
    info = {}
    sieve_z = None
    if a.mode == "legacy":
        st = {}
        idx, sc, ang, score = tk.template_mode(tomo, tr, ref, D, a.step, a.symmetry, band, md, a.max_n, log, stats=st)
        cutoff = tk.erfc_cutoff(st["sigma"], st["voxels"] * st["orientations"], 1.0, st["mean"])
        info.update(stats=st)
    else:
        vb = torch.fft.irfftn(tk.bandpass(torch.fft.rfftn(tomo.data), tomo.shape, ap, *band), s=tomo.shape)
        tb = torch.fft.irfftn(tk.bandpass(torch.fft.rfftn(torch.as_tensor(ref, device=dev)), (b,) * 3, ap, *band),
                              s=(b,) * 3)
        if a.mode == "exhaustive":
            rots = tk.rotation_grid(a.step, a.symmetry)
            if a.grid_seed:                                               # the same grid turned as a whole
                g = np.random.default_rng(a.grid_seed)
                R0 = tt.rotvec_matrix(torch.as_tensor(g.normal(size=(1, 3)))).numpy()[0]
                rots = rots @ R0
            r = tt.exhaustive(vb, tb, mask, rots, W, log=log, per_voxel=a.per_voxel)
            score = r.best
            info.update(mean=r.mean, sigma=r.sigma, voxels=r.voxels, rotations=r.rotations)
            n_search = float(r.voxels) * r.rotations
            cutoff = tk.erfc_cutoff(r.sigma, n_search, 1.0, r.mean)
            if a.per_voxel:
                z = (r.best - r.vox_mean) / r.vox_sd.clamp_min(1e-6)
                score = torch.where(r.best > -1, z, torch.full_like(z, -1e3))
                cutoff = None
            idx = tk.peaks(score, md / ap, a.max_n, floor=-1.0 if not a.per_voxel else -1e3)
            sc = score[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy()
            idx = tk.subvoxel(score, idx)
        else:
            rad = min(0.5 * D / ap, b / 2 - 2)
            holder = [vb]
            del vb
            tomo.data = tomo.data.cpu()
            res = tt.cascade(holder, tb, rad, lambda bx, ax: tr.weight(bx, ax, dev), ap, a.step, a.symmetry, md / ap,
                             sieve_step=a.sieve_step, sieve_apix=a.sieve_apix, local_deg=a.local_deg,
                             site_z=a.site_z, max_sites=a.max_sites, shift=a.shift, res_a=meta["lowpass"], log=log)
            idx, sc, cutoff = res["pos"], res["score"], res["cutoff"]
            sieve_z = (np.asarray(res["sieve_score"]) - res["sieve_mean"]) / max(res["sieve_sigma"], 1e-12)
            info.update({k: v for k, v in res.items() if k not in ("pos", "score", "M", "sieve_score")})
    gpu.synchronize(dev)
    sec = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    X = tomo.to_angstrom(idx)
    res = score_picks(a.out, X, np.asarray(sc), cutoff, dict(mode=a.mode, step=a.step, seconds=round(sec, 2),
                                                             peak_gb=round(peak, 2), null=a.null, info=info,
                                                             device=torch.cuda.get_device_name(0)
                                                             if torch.cuda.is_available() else "cpu"))
    np.savez(os.path.join(a.out, f"{a.tag}_picks.npz"), X=X, score=np.asarray(sc), cutoff=cutoff if cutoff else np.nan,
             **({"sieve_z": sieve_z} if a.mode == "cascade" else {}))
    if a.mode == "cascade" and cutoff is not None:
        k = np.asarray(sc) >= cutoff
        if k.any():
            info["sieve_z_of_picks"] = dict(min=float(sieve_z[k].min()), p1=float(np.percentile(sieve_z[k], 1)),
                                            p5=float(np.percentile(sieve_z[k], 5)), median=float(np.median(sieve_z[k])))
    json.dump(res, open(os.path.join(a.out, f"{a.tag}.json"), "w"), indent=1, default=float)
    log(json.dumps({k: v for k, v in res.items() if k != "info"}, default=float))
    log(json.dumps(info, default=float)[:2000])


def pytom(a):
    import glob
    meta = json.load(open(os.path.join(a.out, "meta.json")))
    ap = meta["apix"]
    f = sorted(glob.glob(os.path.join(a.folder, "*_scores.mrc")))[0]
    score, _ = read_mrc(f)
    js = sorted(glob.glob(os.path.join(a.folder, "*_job.json")))
    st = json.load(open(js[0])) if js else {}
    sigma = st.get("job_stats", {}).get("std")
    n_search = st.get("job_stats", {}).get("search_space")
    t = tk.Tomogram(torch.as_tensor(score, device=gpu.default()), (ap,) * 3)
    md = a.min_dist or 0.5 * meta["diameter"]
    idx = tk.peaks(t.data, md / ap, 20000, floor=-1.0)
    sc = t.data[idx[:, 0], idx[:, 1], idx[:, 2]].cpu().numpy()
    cutoff = tk.erfc_cutoff(sigma, n_search, 1.0, 0.0) if sigma and n_search else None
    X = t.to_angstrom(tk.subvoxel(t.data, idx))
    res = score_picks(a.out, X, sc, cutoff, dict(mode="pytom", seconds=a.seconds, null=a.null, job_stats=st.get("job_stats")))
    # its own extraction (pytom_extract_candidates), if run: <folder>/*_particles.star
    stars = sorted(glob.glob(os.path.join(a.folder, "*_particles.star")))
    if stars:
        from celeris.star import read_star
        d = read_star(stars[0])
        p = next(iter(d.values()))
        vox = p[["rlnCoordinateZ", "rlnCoordinateY", "rlnCoordinateX"]].to_numpy(float) if "rlnCoordinateZ" in p else None
        if vox is not None:
            Xp = t.to_angstrom(vox)
            truth = np.load(os.path.join(a.out, "truth.npy"))
            res["pytom_extract"] = {f"{w:g}A": precision_recall(truth, Xp, w) for w in (70.0, 135.0)}
    np.savez(os.path.join(a.out, f"{a.tag}_picks.npz"), X=X, score=sc, cutoff=cutoff if cutoff else np.nan)
    json.dump(res, open(os.path.join(a.out, f"{a.tag}.json"), "w"), indent=1, default=float)
    log(json.dumps(res, default=float))


def compare(a):
    from scipy.spatial import cKDTree
    A = np.load(os.path.join(a.out, f"{a.a}_picks.npz"))
    B = np.load(os.path.join(a.out, f"{a.b}_picks.npz"))
    ka = A["score"] >= A["cutoff"] if np.isfinite(A["cutoff"]) else np.ones(len(A["score"]), bool)
    kb = B["score"] >= B["cutoff"] if np.isfinite(B["cutoff"]) else np.ones(len(B["score"]), bool)
    Xa, Xb = A["X"][ka], B["X"][kb]
    out = dict(a=a.a, b=a.b, picks_a=int(ka.sum()), picks_b=int(kb.sum()))
    if len(Xa) and len(B["X"]):
        out["a_found_by_b_any"] = float((cKDTree(B["X"]).query(Xa)[0] <= a.within).mean())
    if len(Xa) and len(Xb):
        out["a_in_b"] = float((cKDTree(Xb).query(Xa)[0] <= a.within).mean())
        out["b_in_a"] = float((cKDTree(Xa).query(Xb)[0] <= a.within).mean())
        d, j = cKDTree(B["X"]).query(Xa)
        near = d <= a.within
        if near.any():
            sa = A["score"][ka][near]
            sb = B["score"][j[near]]
            out["score_b_minus_a"] = dict(median=float(np.median(sb - sa)), p5=float(np.percentile(sb - sa, 5)),
                                          p95=float(np.percentile(sb - sa, 95)))
    log(json.dumps(out))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prep")
    p.add_argument("out")
    p.add_argument("--rec", required=True)
    p.add_argument("--truth", required=True)
    p.add_argument("--tlt", required=True)
    p.add_argument("--template", required=True)
    p.add_argument("--apix", type=float, default=20.0)
    p.add_argument("--rec-apix", type=float, default=0.0)
    p.add_argument("--diameter", type=float, default=300.0)
    p.add_argument("--no-invert", action="store_true")
    o = sub.add_parser("ours")
    o.add_argument("out")
    o.add_argument("tag")
    o.add_argument("--mode", default="exhaustive")
    o.add_argument("--step", type=float, default=15.0)
    o.add_argument("--symmetry", default="C1")
    o.add_argument("--sieve-step", type=float, default=0.0)
    o.add_argument("--sieve-apix", type=float, default=0.0)
    o.add_argument("--local-deg", type=float, default=0.0)
    o.add_argument("--site-z", type=float, default=0.0)
    o.add_argument("--max-sites", type=int, default=0)
    o.add_argument("--shift", type=int, default=0)
    o.add_argument("--min-dist", type=float, default=0.0)
    o.add_argument("--max-n", type=int, default=20000)
    o.add_argument("--null", action="store_true")
    o.add_argument("--per-voxel", action="store_true")
    o.add_argument("--grid-seed", type=int, default=0)
    q = sub.add_parser("pytom")
    q.add_argument("out")
    q.add_argument("tag")
    q.add_argument("folder")
    q.add_argument("--null", action="store_true")
    q.add_argument("--seconds", type=float, default=0.0)
    q.add_argument("--min-dist", type=float, default=0.0)
    c = sub.add_parser("compare")
    c.add_argument("out")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--within", type=float, default=20.0)
    a = ap.parse_args()
    dict(prep=prep, ours=ours, pytom=pytom, compare=compare)[a.cmd](a)


if __name__ == "__main__":
    main()
