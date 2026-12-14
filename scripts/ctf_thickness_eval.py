# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Sample thickness and tilt from the CTF (ctfthick.measure) on tilt images of lamellae with a known geometry: each
image's CTF fit (preprocess.estimate_ctf), its defocus plane (tilt) and thickness; against the tilt of the specimen
from the series' alignment (IMOD align.log: the view's tilt), the thickness from the series' tomogram (measured
here: the z extent of the specimen in the tomogram, at several places) and, when given, CTFFIND5 on the same image.

    python scripts/ctf_thickness_eval.py --series META.json [...] --tomograms ID=TOMO.mrc [...] [--ctffind BIN]
        [--kv 300] [--cs 2.7] [--ac 0.07] [--res-lo 30] [--res-hi 5] [--thick-lo 20] [--thick-hi 4] [--record OUT.json]
    python scripts/ctf_thickness_eval.py --micrographs DIR [--ctffind BIN] ... (energy-filtered micrographs of one
        lamella with their beam masks NAME_mask.mrc: the thickness against ln(1 / mean intensity in the beam), the
        Beer-Lambert relation t = mfp ln(I0 / I); its slope (the mean free path) and correlation per method)

META.json (one per series): name, apix, aligned {view: [rotation, tilt]}, sections {view: {file (a .npy beside the
json), raw_tilt, aligned_tilt}}, and optionally "id" (the public accession of the series / its tomogram). The path
thickness at view tilt a is t / cos(a) for a slab of thickness t normal to the beam at a = 0, so each image gives
t = path x cos(aligned tilt); the comparison is that against the tomogram's thickness. The record holds the series'
names, IDs and numbers, never paths (public_record.public_arguments).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))


def tomogram_thickness(path: str, n_places: int = 3, smooth_px: int = 9, frac: float = 0.5) -> dict:
    """The specimen's extent across its slab in a tomogram (A): the slab's axis is the volume's shortest (IMOD writes
    tomograms with y as the beam axis unless rotated); at n_places x n_places places of the other two, the profile
    along that axis of the standard deviation (smoothed over smooth_px), the longest run above frac of the way from
    its 10th to its 90th percentile; median and spread over the places."""
    import mrcfile
    with mrcfile.mmap(path, permissive=True, mode="r") as m:
        v = np.moveaxis(m.data, int(np.argmin(m.data.shape)), 0)
        apix = float(m.voxel_size.x)
        nt, na, nb = v.shape
        out = []
        for ga in range(n_places):
            for gb in range(n_places):
                a0, a1 = (ga * na) // n_places, ((ga + 1) * na) // n_places
                b0, b1 = (gb * nb) // n_places, ((gb + 1) * nb) // n_places
                blk = np.asarray(v[:, a0:a1:2, b0:b1:2], np.float32)
                prof = np.convolve(blk.reshape(nt, -1).std(1), np.ones(smooth_px) / smooth_px, mode="same")
                lo, hi = np.percentile(prof[smooth_px:-smooth_px], [10, 90])
                above = prof > lo + frac * (hi - lo)
                best, run = 0, 0
                for x in above:
                    run = run + 1 if x else 0
                    best = max(best, run)
                if best >= 3:
                    out.append(best * apix)
    out = np.array(out)
    return dict(thickness_a=float(np.median(out)), spread_a=float(np.percentile(out, 75) - np.percentile(out, 25)),
                places=len(out), apix=apix, n_axis=int(nt), each_a=[round(float(x), 1) for x in out])


def run_ctffind(binary: str, img: np.ndarray, apix: float, kv: float, cs: float, ac: float, res_lo: float,
                res_hi: float, df_min: float, df_max: float, thick_lo: float, thick_hi: float) -> dict:
    """CTFFIND5 on one image (tilt and thickness on): defocus 1 / 2, tilt axis, tilt angle, thickness (A)."""
    import mrcfile
    with tempfile.TemporaryDirectory() as d:
        mp = os.path.join(d, "img.mrc")
        mrcfile.new(mp, img.astype(np.float32), overwrite=True).close()
        diag = os.path.join(d, "diag.mrc")
        answers = [mp, diag, apix, kv, cs, ac, 512, res_lo, res_hi, df_min, df_max, 100, "no", "no", "no", "no",
                   "yes", "yes", "yes", "yes", thick_lo, thick_hi, "no", "no", "no"]
        t0 = time.perf_counter()
        p = subprocess.run([binary], input="\n".join(str(a) for a in answers) + "\n", text=True, capture_output=True,
                           cwd=d, timeout=3600)
        sec = time.perf_counter() - t0
        txt = os.path.join(d, "diag.txt")
        if not os.path.exists(txt):
            return dict(error=(p.stdout + p.stderr)[-500:])
        rows = [ln for ln in open(txt) if not ln.startswith("#") and ln.strip()]
        v = [float(x) for x in rows[-1].split()]
    return dict(defocus_1_a=v[1], defocus_2_a=v[2], fit_res_a=v[6], tilt_axis_deg=v[7], tilt_deg=v[8],
                thickness_a=v[9], seconds=round(sec, 1))


def main():
    from celeris import gpu, preprocess as pp, ctfthick
    from celeris.engine import Optics
    from public_record import public_arguments
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--series", nargs="*", default=[])
    ap.add_argument("--micrographs", default="")
    ap.add_argument("--tomograms", nargs="*", default=[], help="NAME=TOMOGRAM.mrc (the series' tomogram)")
    ap.add_argument("--ctffind", default="")
    ap.add_argument("--kv", type=float, default=300.0)
    ap.add_argument("--cs", type=float, default=2.7)
    ap.add_argument("--ac", type=float, default=0.07)
    ap.add_argument("--res-lo", type=float, default=30.0)
    ap.add_argument("--res-hi", type=float, default=5.0)
    ap.add_argument("--df-min", type=float, default=5000.0)
    ap.add_argument("--df-max", type=float, default=80000.0)
    ap.add_argument("--thick-lo", type=float, default=20.0)
    ap.add_argument("--thick-hi", type=float, default=4.0)
    ap.add_argument("--record", default="")
    a = ap.parse_args()
    dev = gpu.default() if gpu.available() else "cpu"
    optics = Optics(a.kv, a.cs, a.ac)
    tomo = dict(t.split("=", 1) for t in a.tomograms)
    rows, series = [], []
    for sp in a.series:
        meta = json.load(open(sp))
        name, apix = meta["name"], float(meta["apix"])
        ref = tomogram_thickness(tomo[name]) if name in tomo else None
        if ref:
            print(f"{name}: tomogram thickness {ref['thickness_a'] / 10:.1f} nm (IQR {ref['spread_a'] / 10:.1f} nm, "
                  f"{ref['places']} places)", flush=True)
        series.append(dict(name=name, id=meta.get("id"), tomogram=ref))
        for v, sec in sorted(meta["sections"].items(), key=lambda kv: abs(kv[1]["aligned_tilt"])):
            img = np.load(os.path.join(os.path.dirname(sp), sec["file"])).astype(np.float32)
            mic = torch.from_numpy(img).to(dev)
            t0 = time.perf_counter()
            fit = pp.estimate_ctf(mic, apix, optics, res_lo=a.res_lo, res_hi=a.res_hi, df_range=(a.df_min, a.df_max))
            m = ctfthick.measure(mic, apix, optics, fit, res_lo=a.thick_lo, res_hi=a.thick_hi)
            sec_t = time.perf_counter() - t0
            al = float(sec["aligned_tilt"])
            row = dict(series=name, view=int(v), raw_tilt=sec["raw_tilt"], aligned_tilt=al,
                       defocus_a=round(0.5 * (fit.defocus_u + fit.defocus_v), 1), fit_res_a=round(fit.fit_res_a, 2),
                       tilt_deg=None if m["tilt_deg"] is None else round(m["tilt_deg"], 2),
                       axis_deg=None if m["axis_deg"] is None else round(m["axis_deg"], 2),
                       tilt_significant=m["tilt_significant"],
                       thickness_path_a=round(m["thickness_a"], 1), measured=m["measured"], gain=round(m["gain"], 4),
                       node_seen=m["node_seen"], beyond_node_gain=round(m["beyond_node_gain"], 4),
                       first_node_a=round(m["first_node_a"], 2),
                       thickness_at_0_a=round(m["thickness_a"] * math.cos(math.radians(al)), 1),
                       tomogram_a=None if not ref else round(ref["thickness_a"], 1), seconds=round(sec_t, 2))
            if a.ctffind:
                c = run_ctffind(a.ctffind, img, apix, a.kv, a.cs, a.ac, a.res_lo, a.res_hi, a.df_min, a.df_max,
                                10.0, 3.0)
                row["ctffind5"] = c
                if "thickness_a" in c:
                    row["ctffind5_thickness_at_0_a"] = round(c["thickness_a"] * math.cos(math.radians(al)), 1)
            rows.append(row)
            print(json.dumps(row), flush=True)
    fits = {}
    if a.micrographs:
        import glob
        import mrcfile
        for p in sorted(glob.glob(os.path.join(a.micrographs, "*.mrc"))):
            if p.endswith("_mask.mrc"):
                continue
            with mrcfile.open(p, permissive=True) as m:
                img = np.asarray(m.data, np.float32).squeeze()
                apix = float(m.voxel_size.x)
            mp = p[:-4] + "_mask.mrc"
            mask = None
            if os.path.exists(mp):
                with mrcfile.open(mp, permissive=True) as m:
                    mask = np.asarray(m.data, np.float32).squeeze() > 0.5
            inten = float(img[mask].mean()) if mask is not None and mask.any() else float(img.mean())
            s = int(0.7 * min(img.shape))                       # the central square inside the beam
            y0, x0 = (img.shape[0] - s) // 2, (img.shape[1] - s) // 2
            crop = np.ascontiguousarray(img[y0:y0 + s, x0:x0 + s])
            mic = torch.from_numpy(crop).to(dev)
            t0 = time.perf_counter()
            fit = pp.estimate_ctf(mic, apix, optics, res_lo=a.res_lo, res_hi=a.res_hi, df_range=(a.df_min, a.df_max))
            m_ = ctfthick.measure(mic, apix, optics, fit, res_lo=a.thick_lo, res_hi=a.thick_hi)
            row = dict(micrograph=os.path.basename(p)[:40], intensity=round(inten, 4),
                       defocus_a=round(0.5 * (fit.defocus_u + fit.defocus_v), 1), fit_res_a=round(fit.fit_res_a, 2),
                       tilt_deg=None if m_["tilt_deg"] is None else round(m_["tilt_deg"], 2),
                       thickness_a=round(m_["thickness_a"], 1), measured=m_["measured"], node_seen=m_["node_seen"],
                       first_node_a=round(m_["first_node_a"], 2), seconds=round(time.perf_counter() - t0, 2))
            if a.ctffind:
                row["ctffind5"] = run_ctffind(a.ctffind, crop, apix, a.kv, a.cs, a.ac, a.res_lo, a.res_hi, a.df_min,
                                              a.df_max, 10.0, 3.0)
            rows.append(row)
            print(json.dumps(row), flush=True)
        li = np.array([-math.log(r["intensity"]) for r in rows])
        for name, get in (("celeris", lambda r: r["thickness_a"] if r["measured"] else None),
                          ("ctffind5", lambda r: (r.get("ctffind5") or {}).get("thickness_a"))):
            v = np.array([get(r) if get(r) is not None else np.nan for r in rows], np.float64)
            ok = np.isfinite(v)
            if ok.sum() >= 3:
                k, c = np.polyfit(li[ok], v[ok], 1)
                fits[name] = dict(n=int(ok.sum()), mean_free_path_nm=round(k / 10, 1), intercept_nm=round(c / 10, 1),
                                  r=round(float(np.corrcoef(li[ok], v[ok])[0, 1]), 3))
                print(name, fits[name], flush=True)
    if a.record:
        with open(a.record, "w", encoding="utf-8") as f:
            json.dump(dict(script="scripts/ctf_thickness_eval.py", arguments=public_arguments(a), device=str(dev),
                           series=series, rows=rows, beer_lambert=fits), f, indent=1)


if __name__ == "__main__":
    main()
