# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""2D classification of subtomogram particles (tomo_class2d.py: each particle's tilt image nearest 0 deg) measured.

usage:
  python scripts/tomo_class2d_eval.py phantom WORKDIR [--noise 1.0 --size 640 --k 12 --seed 7]
      Simulated tilt series (tests/test_tomo_refine.simulate: 6 Å pixels, -60..60 deg in 4 deg steps, CTF at each
      particle's depth, dose damage, noise) of an asymmetric particle at random orientations (75 %) and two kinds of
      junk (12.5 % each: a featureless blob, a rod) -> TomoExtract -> Class2D (tilt_images 1 and 3) -> Select (the
      automatic choice, autoselect.auto_classes; and the classes most of whose particles are the particle, the best
      a choice of whole classes can do) -> TomoReconstructParticle at the true poses of all / selected / only the true
      particles. Precision and recall of each selection against the truth; maps against the particle (correlation
      after a 13 Å low-pass, and in the 30-13 Å band). Writes WORKDIR/phantom.json.
  python scripts/tomo_class2d_eval.py hiv WORKDIR --relion RELION_DIR [--junk 0.2 --k 50 --bin 2 --box 256 --crop 128
         --particles Select/job016/particles.star --mask mask_fsc.mrc --sym C6 --refine]
      The RELION 5 tutorial (HIV-1 dGag VLPs, 5 tilt series): its refined particles (Select/job016, Refine3D/job015's
      poses, duplicates removed) plus `junk` x as many picks at random positions in the same tomograms (random
      orientation, >= 150 Å from every particle) -> TomoPick (star) -> TomoExtract -> Class2D (tilt_images 1 and 3) ->
      Select (automatic, autoselect) -> how many of the random picks each selection removes and how many particles it
      keeps; TomoReconstructParticle at the RELION poses of all picks / the selection / the particles alone / a random
      subset of the selection's size, FSC in RELION's mask_fsc.mrc (resampled onto the maps' grid; corrected masked
      FSC). --refine: also TomoRefine3D of all and of the selection from those poses. Writes WORKDIR/hiv.json; jobs
      already made with the same label are reused. --tilt-images 1 3 5 7 [--tag _r2: a repeat under other labels].

  Test B, the per-tilt vote (both commands; experimental, not in the package):
  --vote-ranges R ...   every tilt image within |tilt| <= R (inf: all the extraction kept) as its own 2D image (its own
                        CTF and dose weight, premultiplied), ONE Class2D of them all (--vote-scale 1: particle_scale on,
                        and a tilt_images 1 run with it as the control: without it the classes sorted the images by
                        dose, i.e. by tilt), classes chosen as above, per particle the fraction of its images in good
                        classes (plain, or weighted by cos(tilt) x dose weight^2), kept at >= 0.5.
  --bytilt R ...        the images of each tilt angle classified on their own (one dose per Class2D), good classes
                        chosen per tilt, the vote over the tilts within each R.
  --vote-subsample N    (hiv) the per-tilt arms on N random particles (memory).

Run with PYTHONPATH = the checkout (phantom also needs tests/ on sys.path: added here).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "tests"))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from celeris import jobs, tomojobs                                          # noqa: E402
from celeris.project import Project                                         # noqa: E402


def _truth_rows(P, job):
    """Row in the picks star (0-based) of each particle of a TomoExtract, by uid -> {uid: row}."""
    from celeris.tomo_extract import TomoParticles
    tp = TomoParticles.load(P, job)
    return {int(u): int(n) - 1 for u, n in zip(tp.particles["uid"], tp.particles["number"])}


def _classify(P, extract_id, k, tilt_images, label, n_iter=0, source=None, **settings):
    """A Class2D job of a TomoExtract (tilt_images per particle), or of `source` (a per-tilt source: jobs.particle_source
    replaced while it runs); settings: other Class2D settings (particle_scale)."""
    c = jobs.new_job(P, "Class2D", dict(particles=extract_id), dict(n_classes=k, tilt_images=tilt_images, n_iter=n_iter,
                                                                     min_per_class=0, **settings), label=label)
    t0 = time.time()
    keep = jobs.particle_source
    if source is not None:
        from celeris import jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero  # (split: patched where used)
        jobs.particle_source = jobs_class2d.particle_source = \
            jobs_initial.particle_source = jobs_refine3d.particle_source = jobs_hetero.particle_source = \
            lambda *a_, **k_: source
    try:
        s = jobs.registry()["Class2D"].run(P, c)
    finally:
        from celeris import jobs_class2d, jobs_initial, jobs_refine3d, jobs_hetero  # (split: patched where used)
        jobs.particle_source = jobs_class2d.particle_source = \
            jobs_initial.particle_source = jobs_refine3d.particle_source = jobs_hetero.particle_source = keep
    return P.job(c.id), round(time.time() - t0, 1), s


# --------------------------------------------------------------------------------------- per-tilt vote (test B)
def per_tilt_source(P, job, max_abs_tilt: float, max_res_a: float = 0.0, subsample: int = 0, seed: int = 0, log=print,
                    at_tilt=None):
    """Every tilt image of each particle with |tilt| <= max_abs_tilt (inf: all the extraction kept) as its own 2D
    image, each with its own CTF (defocus at the particle's depth, scale) and dose weight (premultiplied as TomoSource
    does). The source's celUid is the image number (1..M, so the Class2D table is one row per image); `img` holds per
    image the particle uid, |tilt|, pre-exposure and the vote weight cos(tilt) x mean dose weight^2 over 1/40 Å -
    1/max_res_a. subsample > 0: that many random particles only (memory). at_tilt: only the images within 0.5 deg of this
    tilt (one group of equal tilt - equal dose - for the by-tilt vote; particles without one are left out)."""
    import pandas as pd
    import torch
    from celeris.tomo_class2d import TomoSource, dose_bfactor
    from celeris.tomo_extract import dose_weight
    src = TomoSource(P, job, tilt_images=1, log=log)
    max_res_a = max_res_a or max(6.0, 2 * src.apix)          # (Class2D's max_res_a 0)
    if subsample and subsample < src.N:
        src.subset(np.sort(np.random.default_rng(seed).choice(src.N, subsample, replace=False)))
    tp = src.tp
    Pt, T = tp.particles, tp.tilts
    ts_set = tp.ts_set
    has_y = "y_tilt" in ts_set.tilts
    tilt_all = np.asarray(ts_set.tilts["y_tilt" if has_y else "tilt_deg"], np.float64)
    geo = {int(t): ts_set.geometry(int(t))[0] for t in np.unique(np.asarray(Pt["ts"])[src.index])}
    rows, part, tilt = [], [], []
    for j, i in enumerate(src.index):
        fr = tp.frames(int(i))
        g = geo[int(Pt["ts"][i])][np.asarray(T["row"])[fr].astype(int)]
        t = tilt_all[g]
        ok = np.abs(t) <= max_abs_tilt + 1e-6
        if at_tilt is not None:
            ok = np.abs(t - at_tilt) <= 0.5
        elif not ok.any():                                # (none in range: its nearest tilt, as TomoSource)
            ok = np.abs(t) == np.abs(t).min()
        rows.append(fr[ok])
        part.append(np.full(int(ok.sum()), j))
        tilt.append(t[ok])
    rows, part, tilt = np.concatenate(rows), np.concatenate(part), np.concatenate(tilt)
    M = len(rows)
    ser = ts_set.series[int(Pt["ts"][src.index[0]])]
    pw = 2 if src.premultiplied else 1
    col = lambda c, d=0.0: (np.nan_to_num(np.asarray(T[c], np.float64)[rows], nan=d) if c in T  # noqa: E731
                            else np.full(M, d))
    k = np.linspace(0, 0.5 / src.apix, 33)[1:]
    pre = col("pre_exposure")
    w = dose_weight(torch.as_tensor(k, dtype=torch.float64), torch.as_tensor(pre), float(ser["kv"])).numpy()
    w = (w * np.exp(-col("ctf_bfactor")[:, None] * k[None] ** 2 / 4)) ** pw
    B = dose_bfactor(k, w)
    band = (k >= 1 / 40.0) & (k <= 1 / max_res_a)
    vote_w = np.cos(np.radians(tilt)) * w[:, band].mean(1)
    puid = np.asarray(src.parts["celUid"], np.int64)[part]
    src.ctf = np.stack([col("defocus_u"), col("defocus_v"), col("defocus_angle"), np.zeros(M), B,
                        col("ctf_scale", 1.0) ** pw], 1).astype(np.float64)
    src._rows = [rows[a:a + 1] for a in range(M)]
    src.index = src.index[part]
    src.n_images = np.ones(M, np.int32)
    src.tilt_deg = np.abs(tilt)
    parts = src.parts.iloc[part].reset_index(drop=True)
    parts["celParticleUid"] = puid
    parts["celUid"] = np.arange(1, M + 1, dtype=np.int64)
    src._parts = parts
    src.N = M
    src.path += (f"#pertilt{max_abs_tilt:g}" if at_tilt is None else f"#attilt{at_tilt:+g}") + \
        (f"#sub{subsample}" if subsample else "")
    src.img = pd.DataFrame(dict(image=np.arange(1, M + 1), uid=puid, tilt=tilt, pre_exposure=pre, weight=vote_w))
    log(f"[per-tilt] " + (f"|tilt| <= {max_abs_tilt:g}" if at_tilt is None else f"tilt {at_tilt:+g}") + f": {M:,} images of {len(np.unique(puid)):,} particles "
        f"({M / max(len(np.unique(puid)), 1):.2f} per particle; |tilt| max {np.abs(tilt).max():.1f} deg)")
    return src


def vote(img, cls_of_image: dict, good_classes, weighted: bool) -> tuple[np.ndarray, np.ndarray]:
    """Per particle the (weighted) fraction of its tilt images in the good classes: (uids, fractions)."""
    import pandas as pd
    cls = np.array([cls_of_image.get(int(i), -1) for i in img["image"]])
    inn = np.isin(cls, np.asarray(good_classes, int) - 1).astype(float)
    w = np.asarray(img["weight"], float) if weighted else np.ones(len(img))
    d = pd.DataFrame(dict(uid=img["uid"], a=w * inn, w=w)).groupby("uid").sum()
    return d.index.to_numpy(np.int64), (d["a"] / d["w"]).to_numpy()


def _vote_selections(P, c, src, good_of_uid: dict, extract_id, log, thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """Per-tilt Class2D c: classes chosen as for one image per particle (auto, and majority-good images per class),
    then per particle the vote (unweighted / weighted) kept at >= 0.5; scores for the thresholds; Select jobs at 0.5."""
    from celeris.autoselect import auto_classes
    t = P.table(c, "particles").read(["uid", "cls"])
    cls_of = dict(zip(np.asarray(t["uid"], np.int64).tolist(), np.asarray(t["cls"], int).tolist()))
    img = src.img
    g_img = np.array([good_of_uid[int(u)] for u in img["uid"]], bool)
    cls_img = np.array([cls_of.get(int(i), -1) for i in img["image"]])
    K = int(t["cls"].max()) + 1
    share = np.array([g_img[cls_img == k].mean() if (cls_img == k).any() else 0.0 for k in range(K)])
    a = auto_classes(P, c)
    ch = dict(auto=list(a["classes"]), majority=[int(k) + 1 for k in np.flatnonzero(share > 0.5)])
    n_good_all = int(sum(good_of_uid[int(u)] for u in np.unique(img["uid"])))
    n_all = len(np.unique(img["uid"]))
    out = dict(images=len(img), particles=n_all, class_good_share=[round(float(x), 3) for x in share])
    for name, ks in ch.items():
        kept_img = np.isin(cls_img, np.asarray(ks, int) - 1)
        out[name] = dict(classes=ks, images_kept=int(kept_img.sum()),
                         image_scores=_scores(int((kept_img & g_img).sum()), int(kept_img.sum()), int(g_img.sum()),
                                              len(g_img)))
        for wt in (False, True):
            u, f = vote(img, cls_of, ks, wt)
            g = np.array([good_of_uid[int(x)] for x in u], bool)
            sweep = {f"{th:g}": _scores(int(((f >= th) & g).sum()), int((f >= th).sum()), n_good_all, n_all)
                     for th in thresholds}
            key = "weighted" if wt else "plain"
            keep = u[f >= 0.5]
            r = dict(sweep=sweep, **sweep["0.5"])
            if len(keep):
                lab = f"vote_{name}_{key}_of{c.id:03d}"
                old = [int(x.id) for x in P.jobs().itertuples() if x.label == lab and x.type == "Select"]
                r["job"] = old[-1] if old else P.select(extract_id, keep, label=lab).id
            out[name][key] = r
            log(f"  {c.name} {name} vote {key}: {len(ks)} classes, {r['kept']} kept, P {r['precision']} R {r['recall']}")
    return out


def _scores(kept_good, kept, n_good, n_total):
    return dict(kept=int(kept), precision=round(kept_good / max(kept, 1), 4), recall=round(kept_good / max(n_good, 1), 4),
                junk_removed=round(1 - (kept - kept_good) / max(n_total - n_good, 1), 4))


def _selections(P, c, good_of_uid: dict, log):
    """The automatic choice and the majority-good classes of a Class2D; their Select jobs and scores."""
    from celeris.autoselect import auto_classes
    t = P.table(c, "particles").read(["uid", "cls"])
    g = np.array([good_of_uid[int(u)] for u in t["uid"]], bool)
    K = int(t["cls"].max()) + 1
    share = np.array([g[t["cls"] == k].mean() if (t["cls"] == k).any() else 0.0 for k in range(K)])
    out = {}
    a = auto_classes(P, c)
    ch = dict(auto=list(a["classes"]), majority=[int(k) + 1 for k in np.flatnonzero(share > 0.5)])
    for name, ks in ch.items():
        if not ks:
            out[name] = dict(classes=[], kept=0)
            continue
        keep = np.isin(t["cls"], np.asarray(ks) - 1)
        lab = f"{name}_of{c.id:03d}"
        r = P.jobs()
        old = [int(x.id) for x in r.itertuples() if x.label == lab and x.type == "Select"] if len(r) else []
        sel = P.job(old[-1]) if old else jobs.select_classes(P, c.id, ks, label=lab)     # (a rerun reuses it)
        out[name] = dict(job=sel.id, classes=ks, **_scores(int((keep & g).sum()), int(keep.sum()), int(g.sum()), len(g)))
        log(f"  {c.name} {name}: {len(ks)} classes, {out[name]}")
    out["class_good_share"] = [round(float(x), 3) for x in share]
    return out


def bytilt_votes(P, extract_id, ranges, k, good_of_uid: dict, classify, log=print, subsample=0, seed=0,
                 thresholds=(0.3, 0.4, 0.5, 0.6, 0.7)):
    """By-tilt vote: the images of each tilt angle (all particles' +3 deg images, ...: one dose, so classes cannot sort
    by dose) classified on their own (classify(label, source) -> Class2D job), good classes chosen per tilt (auto;
    majority-good images), then per particle the (weighted) fraction of its tilts within each range in good classes.
    Returns ({range: {auto|majority: {plain|weighted: scores + uids kept at >= 0.5}}}, per-tilt runs)."""
    import pandas as pd
    from celeris.autoselect import auto_classes
    fin = [r for r in ranges if np.isfinite(r)]
    top = np.inf if len(fin) < len(ranges) else max(fin)
    probe = per_tilt_source(P, extract_id, top, subsample=subsample, seed=seed, log=lambda *a_: None)
    t_all = np.round(np.asarray(probe.img["tilt"], float))
    n_p = len(np.unique(probe.img["uid"]))
    groups = [float(t) for t, n in zip(*np.unique(t_all, return_counts=True)) if n >= 0.5 * n_p]
    rows, runs = [], {}
    for t in groups:
        src = per_tilt_source(P, extract_id, np.inf, subsample=subsample, seed=seed, at_tilt=t, log=log)
        c, sec = classify(f"at{t:+.0f}" + (f"_sub{subsample}" if subsample else ""), src)
        tab = P.table(c, "particles").read(["uid", "cls"])
        cls_of = dict(zip(np.asarray(tab["uid"], np.int64).tolist(), np.asarray(tab["cls"], int).tolist()))
        img = src.img.copy()
        img["cls"] = [cls_of.get(int(i), -1) for i in img["image"]]
        g = np.array([good_of_uid[int(u)] for u in img["uid"]], bool)
        K = int(tab["cls"].max()) + 1
        share = np.array([g[img["cls"] == q].mean() if (img["cls"] == q).any() else 0.0 for q in range(K)])
        auto = np.asarray(auto_classes(P, c)["classes"], int) - 1
        img["in_auto"] = np.isin(img["cls"], auto)
        img["in_majority"] = np.isin(img["cls"], np.flatnonzero(share > 0.5))
        img["good"] = g
        rows.append(img)
        runs[f"{t:+.0f}"] = dict(job=c.id, seconds=sec, images=len(img), **{
            f"image_{nm}": _scores(int((img[f"in_{nm}"] & g).sum()), int(img[f"in_{nm}"].sum()), int(g.sum()), len(g))
            for nm in ("auto", "majority")})
        log(f"  tilt {t:+.0f}: {runs[f'{t:+.0f}']}")
    allimg = pd.concat(rows, ignore_index=True)
    out = {}
    for R in ranges:
        sub = allimg[np.abs(allimg["tilt"]) <= R + 1e-6]
        uids = np.unique(sub["uid"])
        gl = np.array([good_of_uid[int(u)] for u in uids], bool)
        o = dict(tilts=sorted({float(x) for x in np.round(sub["tilt"])}), images=len(sub))
        for nm in ("auto", "majority"):
            o[nm] = {}
            for wt in (False, True):
                w = np.asarray(sub["weight"], float) if wt else np.ones(len(sub))
                d = pd.DataFrame(dict(uid=sub["uid"], a=w * sub[f"in_{nm}"], w=w)).groupby("uid").sum()
                f = (d["a"] / d["w"]).reindex(uids).to_numpy()
                sweep = {f"{th:g}": _scores(int(((f >= th) & gl).sum()), int((f >= th).sum()), int(gl.sum()), len(gl))
                         for th in thresholds}
                o[nm]["weighted" if wt else "plain"] = dict(sweep=sweep, keep=uids[f >= 0.5], **sweep["0.5"])
                log(f"  by-tilt |tilt| <= {R:g} {nm} {'weighted' if wt else 'plain'}: {sweep['0.5']}")
        out[f"{R:g}"] = o
    return out, runs


# ------------------------------------------------------------------------------------------------------ phantom
def cmd_phantom(a):
    import mrcfile
    import test_tomo_refine as tr
    work = os.path.abspath(a.workdir)
    os.makedirs(work, exist_ok=True)
    from pathlib import Path
    vm = tr.particle()
    z, y, x = np.mgrid[:tr.BOX, :tr.BOX, :tr.BOX].astype(np.float32) - tr.BOX // 2
    blob = np.exp(-0.5 * (x ** 2 + y ** 2 + z ** 2) / 4.5 ** 2).astype(np.float32)
    rod = np.exp(-0.5 * ((x ** 2 + y ** 2) / 2.0 ** 2 + z ** 2 / 8.0 ** 2)).astype(np.float32)
    blob *= vm.sum() / blob.sum()
    rod *= vm.sum() / rod.sum()
    maps = [vm] * 6 + [blob, rod]
    t0 = time.time()
    star, X, sub, part, _ = tr.simulate(Path(work), seed=a.seed, noise=a.noise, spacing=20, size=a.size, maps=maps)
    which = tr.simulate.which
    n = len(X)
    P, reg, j3 = tr.project_with_stacks(Path(work), X, sub, part, (np.arange(n) % 2 + 1))
    print(f"[phantom] {n} picks ({int((which < 6).sum())} particles, {int((which == 6).sum())} blobs, "
          f"{int((which == 7).sum())} rods), simulated + extracted in {time.time() - t0:.0f} s", flush=True)
    rows = _truth_rows(P, j3)
    good = {u: bool(which[r] < 6) for u, r in rows.items()}
    res = dict(n=n, particles=int((which < 6).sum()), junk=int((which >= 6).sum()), noise=a.noise, k=a.k, runs={})

    def rec(stacks, label):
        j = tomojobs.new_job(P, "TomoReconstructParticle", dict(stacks=stacks), dict(sym="C1", diameter_a=150.0),
                             label=label)
        s = reg["TomoReconstructParticle"].run(P, j)
        with mrcfile.open(P.job(j.id).find("map_nomask.mrc")) as m:
            v = np.array(m.data)
        return dict(job=j.id, particles=s["particles"], cc13=round(tr.map_cc(v, vm, 13.0), 4),
                    band_30_13=round(tr.map_cc(v, vm, 13.0, 30.0), 4),
                    resolution_sphere_a=s.get("resolution_sphere_a"))
    res["all"] = rec(j3.id, "all")
    truth = P.select(j3.id, [u for u, g in good.items() if g], label="truth_particles")
    res["truth"] = rec(truth.id, "truth")
    for ti in a.tilt_images:
        c, sec, s = _classify(P, j3.id, a.k, ti, f"tilt{ti}")
        r = dict(job=c.id, seconds=sec, tomo=s.get("tomo"))
        r.update(_selections(P, c, good, print))
        for name in ("auto", "majority"):
            if r[name].get("job"):
                r[name]["map"] = rec(r[name]["job"], f"{name}_tilt{ti}")
        res["runs"][f"tilt_images_{ti}"] = r
        print(json.dumps(r, indent=1), flush=True)
        json.dump(res, open(os.path.join(work, "phantom.json"), "w"), indent=1)
    ps = dict(particle_scale=True) if a.vote_scale else {}
    if a.vote_scale and a.vote_ranges:          # control: one image per particle with the same particle_scale
        c, sec, s = _classify(P, j3.id, a.k, 1, "tilt1_ps", **ps)
        r = dict(job=c.id, seconds=sec, tomo=s.get("tomo"))
        r.update(_selections(P, c, good, print))
        for name in ("auto", "majority"):
            if r[name].get("job"):
                r[name]["map"] = rec(r[name]["job"], f"{name}_tilt1_ps")
        res["runs"]["tilt_images_1_ps"] = r
    for rng_deg in a.vote_ranges:
        src = per_tilt_source(P, j3.id, rng_deg)
        c, sec, s = _classify(P, j3.id, a.k, 1, f"pertilt{rng_deg:g}" + ("_ps" if ps else ""), source=src, **ps)
        r = dict(job=c.id, seconds=sec)
        r.update(_vote_selections(P, c, src, good, j3.id, print))
        for name in ("auto", "majority"):
            for key in ("plain", "weighted"):
                if r[name][key].get("job"):
                    r[name][key]["map"] = rec(r[name][key]["job"], f"vote_{name}_{key}_{rng_deg:g}")
        res["runs"][f"per_tilt_{rng_deg:g}" + ("_ps" if ps else "")] = r
        print(json.dumps({k: v for k, v in r.items() if k != "class_good_share"}, indent=1), flush=True)
        json.dump(res, open(os.path.join(work, "phantom.json"), "w"), indent=1)
    if a.bytilt:
        def classify(label, src):
            c, sec, _ = _classify(P, j3.id, a.k, 1, label, source=src)
            return c, sec
        votes, runs = bytilt_votes(P, j3.id, a.bytilt, a.k, good, classify)
        for R, o in votes.items():
            for nm in ("auto", "majority"):
                for key in ("plain", "weighted"):
                    v = o[nm][key]
                    keep = v.pop("keep")
                    if len(keep):
                        sel = P.select(j3.id, keep, label=f"bytilt{R}_{nm}_{key}")
                        v["map"] = rec(sel.id, f"bytilt{R}_{nm}_{key}")
        res["bytilt"] = dict(votes=votes, runs=runs)
        json.dump(res, open(os.path.join(work, "phantom.json"), "w"), indent=1)
    json.dump(res, open(os.path.join(work, "phantom.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))


# ------------------------------------------------------------------------------------------------------ HIV
def _spiked_star(relion, particles, frac, seed, out):
    """RELION particles + frac x as many random picks (random orientation, >= 150 Å from every particle) in the same
    tomograms; returns (star path, junk positions {tomo name: (n, 3) Å})."""
    import pandas as pd
    from scipy.spatial import cKDTree
    from celeris.star import read_star, write_star
    d = read_star(os.path.join(relion, particles))
    df = d["particles"].copy()
    tom = read_star(os.path.join(relion, "Denoise/job008/tomograms.star"))["global"]
    size = {r["rlnTomoName"]: np.array([r["rlnTomoSizeX"], r["rlnTomoSizeY"], r["rlnTomoSizeZ"]], float)
            * float(r["rlnTomoTiltSeriesPixelSize"]) for _, r in tom.iterrows()}
    rng = np.random.default_rng(seed)
    cols = ["rlnCenteredCoordinateXAngst", "rlnCenteredCoordinateYAngst", "rlnCenteredCoordinateZAngst"]
    junk, rows = {}, []
    for name, g in df.groupby("rlnTomoName"):
        Xr = g[cols].to_numpy(float)
        tree = cKDTree(Xr)
        want = int(round(frac * len(g)))
        lo = np.array([-size[name][0] / 2 + 300, -size[name][1] / 2 + 300, Xr[:, 2].min()])
        hi = np.array([size[name][0] / 2 - 300, size[name][1] / 2 - 300, Xr[:, 2].max()])
        pts = []
        while len(pts) < want:
            p = rng.uniform(lo, hi, (want * 2, 3))
            p = p[tree.query(p)[0] >= 150.0]
            pts += list(p[: want - len(pts)])
        pts = np.asarray(pts)
        junk[name] = pts
        t = g.iloc[rng.integers(0, len(g), len(pts))].copy()
        t[cols] = pts
        for c in ("rlnOriginXAngst", "rlnOriginYAngst", "rlnOriginZAngst"):
            t[c] = 0.0
        t["rlnTomoSubtomogramRot"], t["rlnTomoSubtomogramTilt"], t["rlnTomoSubtomogramPsi"] = 0.0, 0.0, 0.0
        t["rlnAngleRot"] = rng.uniform(-180, 180, len(pts))
        t["rlnAngleTilt"] = np.degrees(np.arccos(rng.uniform(-1, 1, len(pts))))
        t["rlnAnglePsi"] = rng.uniform(-180, 180, len(pts))
        t["rlnRandomSubset"] = rng.integers(1, 3, len(pts))
        rows.append(t)
    both = pd.concat([df] + rows, ignore_index=True)
    blocks = {k: v for k, v in d.items() if k != "particles"}
    blocks["particles"] = both
    write_star(out, blocks)
    return out, junk


def cmd_hiv(a):
    from scipy.spatial import cKDTree
    from tomo_sta_bench import fsc_in_mask
    work = os.path.abspath(a.workdir)
    os.makedirs(work, exist_ok=True)
    outp = os.path.join(work, "hiv.json")
    res = json.load(open(outp)) if os.path.isfile(outp) else {}
    P = Project(os.path.join(work, "proj"))
    reg = tomojobs.tomo_registry()

    def made(label, kind):
        r = P.jobs()
        hit = [int(x.id) for x in r.itertuples() if x.label == label and x.type == kind and x.status == "finished"] \
            if len(r) else []
        return P.job(hit[-1]) if hit else None

    def step(kind, inputs, settings, label):
        j = made(label, kind)
        if j is not None:
            return j
        t0 = time.time()
        j = (jobs.new_job if kind in ("Class2D",) else tomojobs.new_job)(P, kind, inputs, settings, label=label)
        (jobs.registry() if kind == "Class2D" else reg)[kind].run(P, j)
        print(f"{P.job(j.id).name}: {time.time() - t0:.0f} s", flush=True)
        return P.job(j.id)

    j1 = step("TomoImport", {}, dict(star=os.path.join(a.relion, "Denoise/job008/tomograms.star")), "relion")
    star = os.path.join(work, "spiked_particles.star")
    if not os.path.isfile(star) or not os.path.isfile(star + ".junk.npz"):
        star, junk = _spiked_star(a.relion, a.particles, a.junk, a.seed, star)
        np.savez(star + ".junk.npz", **junk)
    junk = dict(np.load(star + ".junk.npz"))
    j2 = step("TomoPick", dict(tomograms=j1.id), dict(mode="star", star=star), "spiked")
    j3 = step("TomoExtract", dict(picks=j2.id), dict(bin=a.bin, box=a.box, crop=a.crop, max_dose=50.0,
                                                     layout="series"), f"bin{a.bin:g}")
    # which particle is a random pick: by position (their origins are 0, so the pick is the star's coordinate)
    from celeris.tomo_extract import TomoParticles
    tp = TomoParticles.load(P, j3)
    names = [tp.ts_set.series[int(t)]["name"] for t in tp.particles["ts"]]
    Xp = np.c_[tp.particles["x_a"], tp.particles["y_a"], tp.particles["z_a"]]
    is_junk = np.zeros(tp.n, bool)
    for nm in set(names):
        k = np.array([x == nm for x in names])
        if nm in junk and len(junk[nm]):
            dist = cKDTree(junk[nm]).query(Xp[k])[0]
            is_junk[k] = dist < 1.0
    good = {int(u): not j for u, j in zip(tp.particles["uid"], is_junk)}
    res.update(particles=int((~is_junk).sum()), junk=int(is_junk.sum()), extract=j3.id)
    print(f"[hiv] {tp.n:,} extracted: {int((~is_junk).sum()):,} particles, {int(is_junk.sum()):,} random picks",
          flush=True)
    mask = os.path.join(a.relion, a.mask)

    def rec(stacks, label):
        j = step("TomoReconstructParticle", dict(stacks=stacks), dict(sym=a.sym, diameter_a=a.diameter), label)
        s = P.summary_of(j)
        r = dict(job=j.id, particles=s.get("particles"), resolution_solvent_mask_a=s.get("resolution_solvent_mask_a"))
        if os.path.isfile(mask):
            r["relion_mask"] = fsc_in_mask(j, mask)
        print(f"  {label}: {r}", flush=True)
        return r
    res.setdefault("maps", {})
    res["maps"]["all"] = rec(j3.id, "rec_all")
    truth = made("truth_particles", "Select") or P.select(j3.id, [u for u, g in good.items() if g],
                                                         label="truth_particles")
    res["maps"]["particles_only"] = rec(truth.id, "rec_particles_only")
    res.setdefault("runs", {})
    for ti in a.tilt_images:
        key = f"tilt_images_{ti}{a.tag}"
        c = made(f"tilt{ti}{a.tag}", "Class2D")
        if c is None:
            c, sec, _ = _classify(P, j3.id, a.k, ti, f"tilt{ti}{a.tag}")
        else:
            sec = P.summary_of(c).get("seconds")
        r = dict(job=c.id, seconds=sec, tomo=P.summary_of(c).get("tomo"))
        r.update(_selections(P, c, good, print))
        if r["auto"].get("job"):
            r["auto"]["map"] = rec(r["auto"]["job"], f"rec_auto_tilt{ti}{a.tag}")
            nk = r["auto"]["kept"]
            rng = np.random.default_rng(1)
            u_all = np.asarray(list(good), np.int64)
            rand = made(f"random_{nk}", "Select") or P.select(j3.id, rng.choice(u_all, nk, replace=False),
                                                               label=f"random_{nk}")
            r["auto"]["random_same_size"] = rec(rand.id, f"rec_random_{nk}")
        res["runs"][key] = r
        res.setdefault("rec_jobs", {})[f"tilt{ti}{a.tag}_auto"] = r["auto"].get("map", {}).get("job")
        json.dump(res, open(outp, "w"), indent=1)

    def random_same(nk):
        rng = np.random.default_rng(1)
        u_all = np.asarray(list(good), np.int64)
        rand = made(f"random_{nk}", "Select") or P.select(j3.id, rng.choice(u_all, nk, replace=False),
                                                           label=f"random_{nk}")
        return rec(rand.id, f"rec_random_{nk}")
    ps = dict(particle_scale=True) if a.vote_scale else {}
    if a.vote_scale and a.vote_ranges:          # control: one image per particle with the same particle_scale
        c = made("tilt1_ps", "Class2D")
        if c is None:
            c, sec, _ = _classify(P, j3.id, a.k, 1, "tilt1_ps", **ps)
        else:
            sec = P.summary_of(c).get("seconds")
        r = dict(job=c.id, seconds=sec)
        r.update(_selections(P, c, good, print))
        if r["auto"].get("job"):
            r["auto"]["map"] = rec(r["auto"]["job"], "rec_auto_tilt1_ps")
            r["auto"]["random_same_size"] = random_same(r["auto"]["kept"])
            res.setdefault("rec_jobs", {})["tilt1_ps_auto"] = r["auto"]["map"]["job"]
        res["runs"]["tilt_images_1_ps"] = r
        json.dump(res, open(outp, "w"), indent=1)
    for rng_deg in a.vote_ranges:
        tag = f"pertilt{rng_deg:g}" + ("_ps" if ps else "") + (f"_sub{a.vote_subsample}" if a.vote_subsample else "")
        src = per_tilt_source(P, j3.id, rng_deg, subsample=a.vote_subsample, seed=a.seed)
        c = made(tag, "Class2D")
        if c is None:
            c, sec, _ = _classify(P, j3.id, a.k, 1, tag, source=src, **ps)
        else:
            sec = P.summary_of(c).get("seconds")
        r = dict(job=c.id, seconds=sec)
        r.update(_vote_selections(P, c, src, good, j3.id, print))
        for key in ("plain", "weighted"):
            v = r["auto"][key]
            if v.get("job"):
                v["map"] = rec(v["job"], f"rec_vote_auto_{key}_{tag}")
                v["random_same_size"] = random_same(v["kept"])
                res["rec_jobs"][f"{tag}_auto_{key}"] = v["map"]["job"]
        res["runs"][tag] = r
        json.dump(res, open(outp, "w"), indent=1)
    if a.bytilt:
        def classify(label, src):
            c = made(label, "Class2D")
            if c is None:
                c, sec, _ = _classify(P, j3.id, a.k, 1, label, source=src)
            else:
                sec = P.summary_of(c).get("seconds")
            return c, sec
        votes, runs = bytilt_votes(P, j3.id, a.bytilt, a.k, good, classify, subsample=a.vote_subsample, seed=a.seed)
        for R, o in votes.items():
            for nm in ("auto",):
                for key in ("plain", "weighted"):
                    v = o[nm][key]
                    keep = v.pop("keep")
                    if len(keep):
                        lab = f"bytilt{R}_{nm}_{key}" + (f"_sub{a.vote_subsample}" if a.vote_subsample else "")
                        sel = made(lab, "Select") or P.select(j3.id, keep, label=lab)
                        v["map"] = rec(sel.id, f"rec_{lab}")
                        v["random_same_size"] = random_same(v["kept"])
                        res.setdefault("rec_jobs", {})[lab] = v["map"]["job"]
            for key in ("plain", "weighted"):
                o["majority"][key].pop("keep", None)
        res["bytilt"] = dict(votes=votes, runs=runs)
        json.dump(res, open(outp, "w"), indent=1)
    for key in a.refine_labels:
        j = step("TomoRefine3D", dict(stacks=res["rec_jobs"][key]), dict(sym=a.sym, diameter_a=a.diameter,
                                                                          n_iter=a.n_iter, res_start_a=a.res_start,
                                                                          sigma_tilt_deg=10.0), f"ref_{key}")
        r = dict(job=j.id, particles=P.summary_of(j).get("particles"),
                 resolution_solvent_mask_a=P.summary_of(j).get("resolution_solvent_mask_a"))
        if os.path.isfile(mask):
            r["relion_mask"] = fsc_in_mask(j, mask)
        res.setdefault("refine", {})[f"ref_{key}"] = r
        print(f"  ref_{key}: {r}", flush=True)
        json.dump(res, open(outp, "w"), indent=1)
    if a.refine:
        best = res["runs"][f"tilt_images_{a.tilt_images[0]}"]["auto"]
        for label, stacks in (("ref_all", res["maps"]["all"]["job"]), ("ref_auto", best["map"]["job"])):
            j = step("TomoRefine3D", dict(stacks=stacks), dict(sym=a.sym, diameter_a=a.diameter, n_iter=a.n_iter,
                                                               res_start_a=a.res_start, sigma_tilt_deg=10.0), label)
            r = dict(job=j.id, particles=P.summary_of(j).get("particles"),
                     resolution_solvent_mask_a=P.summary_of(j).get("resolution_solvent_mask_a"))
            if os.path.isfile(mask):
                r["relion_mask"] = fsc_in_mask(j, mask)
            res.setdefault("refine", {})[label] = r
            print(f"  {label}: {r}", flush=True)
            json.dump(res, open(outp, "w"), indent=1)
    json.dump(res, open(outp, "w"), indent=1)
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("phantom")
    p.add_argument("workdir")
    p.add_argument("--noise", type=float, default=1.0)
    p.add_argument("--size", type=int, default=640)
    p.add_argument("--k", type=int, default=12)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--tilt-images", type=int, nargs="+", default=[1, 3])
    p.add_argument("--vote-ranges", type=float, nargs="*", default=[],
                   help="test B: per-tilt classification of every tilt within these |tilt| (deg; inf = all)")
    p.add_argument("--bytilt", type=float, nargs="*", default=[],
                   help="by-tilt vote: each tilt angle classified alone, the vote over the tilts within these ranges")
    p.add_argument("--vote-scale", type=int, default=1, help="per-tilt arms with Class2D particle_scale (each image's "
                   "amplitude fitted: tilts differ in dose); 1 also runs tilt_images 1 with it as the control")
    h = sp.add_parser("hiv")
    h.add_argument("workdir")
    h.add_argument("--relion", required=True)
    h.add_argument("--particles", default="Select/job016/particles.star")
    h.add_argument("--mask", default="mask_fsc.mrc")
    h.add_argument("--junk", type=float, default=0.2)
    h.add_argument("--seed", type=int, default=3)
    h.add_argument("--k", type=int, default=50)
    h.add_argument("--bin", type=float, default=2.0)
    h.add_argument("--box", type=int, default=256)
    h.add_argument("--crop", type=int, default=128)
    h.add_argument("--sym", default="C6")
    h.add_argument("--diameter", type=float, default=230.0)
    h.add_argument("--tilt-images", type=int, nargs="+", default=[1, 3])
    h.add_argument("--vote-ranges", type=float, nargs="*", default=[])
    h.add_argument("--bytilt", type=float, nargs="*", default=[])
    h.add_argument("--tag", default="", help="label suffix of the tilt_images arms (a repeat: _r2)")
    h.add_argument("--vote-scale", type=int, default=1)
    h.add_argument("--vote-subsample", type=int, default=0, help="per-tilt arms on this many random particles (0: all)")
    h.add_argument("--refine", action="store_true")
    h.add_argument("--refine-labels", nargs="*", default=[],
                   help="also TomoRefine3D of these selections (keys of hiv.json 'rec_jobs': TomoRefine3D from that reconstruction's poses)")
    h.add_argument("--n-iter", type=int, default=4)
    h.add_argument("--res-start", type=float, default=10.0)
    a = ap.parse_args()
    (cmd_phantom if a.cmd == "phantom" else cmd_hiv)(a)


if __name__ == "__main__":
    main()
