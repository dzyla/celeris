# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoExtract against RELION 5's relion_tomo_subtomo --stack2d on the same picks and tilt series.

usage: python scripts/tomo_extract_eval.py <RELION project> <workdir> [--job Extract/job010] [--picks Picks/job009]
           [--tomograms Denoise/job008/tomograms.star] [--bin 6 --box 192 --crop 96 --max-dose 50]
           [--series TS_01,TS_03] [--sample 60] [--layout relion]

Runs TomoImport (the RELION tomograms star: its tilt images, CTF and alignment), TomoPick (mode star: the RELION
picks) and TomoExtract with the RELION job's settings in a project at <workdir>, then compares with the RELION job:
which particles are kept (RELION names them <series>/<index of the pick>), their visible frames (RELION's frames are
the rows of its tilt-series star, ours are in acquisition order: matched by nominal tilt angle), and for --sample
particles per series every tilt image: correlation, relative RMS difference, ratio of standard deviations (the grey
scale) and the sub-pixel shift between ours and RELION's (cross-correlation peak). A defocus scan on a few particles
re-cuts their tilts with the defocus moved by -1500..1500 Å and reports the offset that correlates best with RELION's
image (0: the same defocus at the particle's depth). Prints a summary; writes <workdir>/extract_eval.json.
"""
import argparse
import json
import os
import time

import mrcfile
import numpy as np
import torch

from celeris import tomo_extract as te
from celeris import tomojobs
from celeris.engine import Optics
from celeris.project import Project
from celeris.star import read_star


def frames_of(s):
    return np.array([int(c) for c in str(s).strip("[]").split(",")], bool)


def subpixel_shift(a, b):
    """Shift (dy, dx) that moves b onto a: cross-correlation peak, parabola through its neighbours."""
    c = np.fft.irfft2(np.fft.rfft2(a - a.mean()) * np.conj(np.fft.rfft2(b - b.mean())), a.shape)
    i = np.unravel_index(np.argmax(c), c.shape)
    out = []
    for d in range(2):
        n = c.shape[d]
        lo, hi = list(i), list(i)
        lo[d], hi[d] = (i[d] - 1) % n, (i[d] + 1) % n
        y0, y1, y2 = c[tuple(lo)], c[i], c[tuple(hi)]
        den = y0 - 2 * y1 + y2
        off = 0.5 * (y0 - y2) / den if den != 0 else 0.0
        p = i[d] + off
        out.append(p - n if p > n / 2 else p)
    return out


def relion_stack(path, crop):
    """RELION's stack (n, crop, crop), or None when the file is shorter than its header says (Extract/job010 of the
    tutorial has such files: a run stopped mid-write and resumed with --only_do_unfinished keeps them)."""
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with mrcfile.open(path, permissive=True) as m:
            d = np.asarray(m.data, np.float32)
            n = int(m.header.nz)
    return d.reshape(n, crop, crop) if d.size == n * crop * crop else None


def cc(a, b):
    a, b = a - a.mean(), b - b.mean()
    return float((a * b).sum() / np.sqrt((a * a).sum() * (b * b).sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("relion")
    ap.add_argument("workdir")
    ap.add_argument("--job", default="Extract/job010")
    ap.add_argument("--picks", default="Picks/job009/optimisation_set.star")
    ap.add_argument("--tomograms", default="Denoise/job008/tomograms.star")
    ap.add_argument("--bin", type=float, default=6.0)
    ap.add_argument("--box", type=int, default=192)
    ap.add_argument("--crop", type=int, default=96)
    ap.add_argument("--max-dose", type=float, default=50.0)
    ap.add_argument("--series", default="")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--scan", type=int, default=4, help="particles per series in the defocus scan")
    ap.add_argument("--layout", default="relion")
    a = ap.parse_args()
    R = a.relion
    names = tuple(n for n in a.series.split(",") if n)
    P = Project(a.workdir)
    reg = tomojobs.tomo_registry()
    j1 = tomojobs.new_job(P, "TomoImport", {}, dict(star=os.path.join(R, a.tomograms), names=names))
    j2 = tomojobs.new_job(P, "TomoPick", dict(tomograms=j1.id), dict(mode="star", star=os.path.join(R, a.picks)))
    reg["TomoPick"].run(P, j2)
    j3 = tomojobs.new_job(P, "TomoExtract", dict(picks=j2.id),
                          dict(bin=a.bin, box=a.box, crop=a.crop, max_dose=a.max_dose, min_frames=1, layout=a.layout))
    t0 = time.time()
    s3 = reg["TomoExtract"].run(P, j3)
    t_extract = time.time() - t0
    tp = te.TomoParticles.load(P, j3)
    ts_set = tp.ts_set
    rel = read_star(os.path.join(R, a.job, "particles.star"))["particles"]
    if names:
        rel = rel[rel["rlnTomoName"].astype(str).isin(names)]
    rel = rel.set_index("rlnTomoParticleName")
    ours = {f"{ts_set.series[int(t)]['name']}/{int(n)}": i
            for i, (t, n) in enumerate(zip(tp.particles["ts"], tp.particles["number"]))}
    common = sorted(set(ours) & set(rel.index))
    out = dict(relion_particles=len(rel), ours=len(ours), common=len(common), only_relion=len(set(rel.index) - set(ours)),
               only_ours=len(set(ours) - set(rel.index)), extract_seconds=round(t_extract, 1), summary=s3)
    # RELION frame f of a series -> our row index (enabled tilts in acquisition order), by nominal tilt angle
    frame_map = {}
    for ts, ser in enumerate(ts_set.series):
        rows = ts_set.geometry(ts)[0]
        ours_t = np.asarray(ts_set.tilts["tilt_deg"])[rows]
        st = read_star(os.path.join(R, "Denoise/job008/tilt_series", f"{ser['name']}.star"))[ser["name"]]
        rt = st["rlnTomoNominalStageTiltAngle"].to_numpy()
        frame_map[ser["name"]] = np.array([int(np.argmin(np.abs(ours_t - t))) for t in rt])
    same_vis = 0
    for nm in common:
        v = frames_of(rel.at[nm, "rlnTomoVisibleFrames"])
        series = nm.split("/")[0]
        want = np.zeros(len(v), bool)
        want[frame_map[series][v]] = True
        i = ours[nm]
        got = np.zeros(len(v), bool)
        got[tp.tilts["row"][tp.frames(i)].astype(int)] = True
        same_vis += bool((want == got).all())
    out["visible_frames_identical"] = same_vis
    short = 0                                        # RELION files shorter than their frames (float16)
    for nm in common:
        f = os.path.join(R, rel.at[nm, "rlnImageName"])
        if os.path.getsize(f) < 1024 + int(frames_of(rel.at[nm, "rlnTomoVisibleFrames"]).sum()) * a.crop * a.crop * 2:
            short += 1
    out["relion_truncated_files"] = short
    # images
    rng = np.random.default_rng(0)
    stats = dict(cc=[], rel_rms=[], std_ratio=[], shift_px=[])
    per_tilt = {}
    truncated = 0
    by_series = {}
    for nm in common:
        by_series.setdefault(nm.split("/")[0], []).append(nm)
    for series, lst in by_series.items():
        for nm in rng.choice(lst, min(a.sample, len(lst)), replace=False):
            i = ours[nm]
            mine = tp.images(i)
            theirs = relion_stack(os.path.join(R, rel.at[nm, "rlnImageName"]), a.crop)
            if theirs is None:
                truncated += 1
                continue
            v = frames_of(rel.at[nm, "rlnTomoVisibleFrames"])
            our_rows = list(tp.tilts["row"][tp.frames(i)].astype(int))
            tilt = np.asarray(ts_set.tilts["tilt_deg"])[ts_set.geometry(int(tp.particles["ts"][i]))[0]]
            for j, f in enumerate(np.flatnonzero(v)):
                k = our_rows.index(int(frame_map[series][f]))
                x, y = mine[k], theirs[j]
                c = cc(x, y)
                stats["cc"].append(c)
                stats["rel_rms"].append(float(np.sqrt(((x - y) ** 2).mean() / (y ** 2).mean())))
                stats["std_ratio"].append(float(x.std() / y.std()))
                stats["shift_px"].append(float(np.hypot(*subpixel_shift(x, y))))
                per_tilt.setdefault(round(float(tilt[frame_map[series][f]])), []).append(c)
    q = lambda v: dict(min=round(float(np.min(v)), 4), median=round(float(np.median(v)), 4),
                       max=round(float(np.max(v)), 4), mean=round(float(np.mean(v)), 4))
    out["images"] = {k: q(v) for k, v in stats.items()}
    out["images"]["n"] = len(stats["cc"])
    out["images"]["relion_truncated_files_skipped"] = truncated
    out["cc_by_tilt"] = {str(k): round(float(np.mean(v)), 4) for k, v in sorted(per_tilt.items())}
    # defocus scan: re-cut with the defocus moved, the offset that matches RELION's image best
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    offsets = np.arange(-1500, 1501, 100.0)
    best = []
    g = te.ExtractGeometry(a.bin, a.box, a.crop)
    for series, lst in by_series.items():
        ts = next(k for k, s in enumerate(ts_set.series) if s["name"] == series)
        ser = ts_set.series[ts]
        optics = Optics(ser["kv"], ser["cs_mm"], ser["amp_contrast"])
        rows = ts_set.geometry(ts)[0]
        for nm in rng.choice(lst, min(a.scan, len(lst)), replace=False):
            i = ours[nm]
            fr = tp.frames(i)
            v = frames_of(rel.at[nm, "rlnTomoVisibleFrames"])
            theirs = relion_stack(os.path.join(R, rel.at[nm, "rlnImageName"]), a.crop)
            if theirs is None:
                continue
            rel_rows = [int(frame_map[series][f]) for f in np.flatnonzero(v)]
            for f in (fr[0], fr[len(fr) // 2], fr[-1]):
                r = int(tp.tilts["row"][f])
                with mrcfile.open(ts_set.file(P, ts, "micrograph", rows[r]), permissive=True) as m:
                    img = torch.as_tensor(np.array(m.data, np.float32), device=dev)
                xy = np.array([[tp.tilts["x_px"][f], tp.tilts["y_px"][f]]])
                base = np.array([tp.tilts["defocus_u"][f], tp.tilts["defocus_v"][f], tp.tilts["defocus_angle"][f],
                                 tp.tilts["ctf_scale"][f]])
                apix = float(ser.get("mic_apix") or 0) or 1.35
                ccs = []
                for d in offsets:
                    c4 = (base + [d, d, 0, 0])[None]
                    x = te.extract_tilt(img, xy, apix, g, c4, optics, float(tp.tilts["pre_exposure"][f]))[0].cpu().numpy()
                    ccs.append(cc(x, theirs[rel_rows.index(r)]))
                best.append(float(offsets[int(np.argmax(ccs))]))
    out["defocus_scan"] = dict(n=len(best), best_offset_a=q(best) if best else None,
                               at_zero=int(np.sum(np.asarray(best) == 0)))
    print(json.dumps(out, indent=1, default=str))
    with open(os.path.join(a.workdir, "extract_eval.json"), "w") as f:
        json.dump(out, f, indent=1, default=str)


if __name__ == "__main__":
    main()
