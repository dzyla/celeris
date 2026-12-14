# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""TomoAlign's engines on real tilt series, refereed and checked downstream: in one project, a TomoAlign job per engine
(engine forced, and auto), per reference alignment (IMOD .xf of the stacks, with and without IMOD's per-view
magnification; or a RELION star's alignment) and per alignment made from the reference to rank (smooth drift, jitter);
for each the quality measures (tomo_quality: feature hold-out, common line) and the sub-tomogram average at the same
fixed picks - picks made once in the reference's tomogram (template matching, or a RELION particles star), placed in
every alignment's frame by triangulating their image positions, cut at bin 2 and refined locally (TomoExtract +
TomoRefine3D, no tilt fits): its resolution and its mean corrected FSC in a band.

usage (IMOD stacks):
  python scripts/tomo_align_engines.py PROJECT OUT.json --stacks DIR/TS_027.st --apix 3.3702 --tilt-axis 84.7 \
      --dose 2.35936 --xf-dir DIR --reference-map emd_3228.map --diameter 300 --sym C1 \
      --engines contours,features,bundle,reproject,projection,auto --perturb drift10,jitter5
usage (a RELION star, aligned):
  python scripts/tomo_align_engines.py PROJECT OUT.json --relion-star AlignTiltSeries/job005/aligned_tilt_series.star \
      --names TS_01 --particles-star Refine3D/run_data.star --reference-map merged.mrc --diameter 230 --sym C6
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from celeris import tomojobs                                               # noqa: E402
from celeris.jobspec import params_of                                      # noqa: E402
from celeris.project import Project                                        # noqa: E402
from celeris.tomo_align import TomoAlignSettings                           # noqa: E402
from celeris.tomo_io import ALIGN_COLUMNS, TiltSeriesSet, tilt_matrices, write_relion_tilt_series   # noqa: E402


def imod_geometry(xf_path, raw_tilt, apix, rows_z, shape, mag=True):
    """IMOD .xf (x_aligned = M (x - c) + d, stack pixels) -> per tilt (rows by stack slice rows_z): y_tilt, z_rot, shifts
    and, with mag, the linear part of M that is not a rotation as each tilt's image warp (tomo_warp 2 x 2 grid, mean
    zero; its constant in the shift): raw = u_rigid + (M^-1 Rz^T - I)(u_rigid - s)."""
    xf = np.loadtxt(xf_path).reshape(-1, 6)
    M = xf[:, :4].reshape(-1, 2, 2)
    Mi = np.linalg.inv(M)
    z_rot = np.degrees(np.arctan2(Mi[:, 1, 0], Mi[:, 0, 0]))
    s = -np.einsum("tij,tj->ti", Mi, xf[:, 4:]) * apix
    from celeris.tomo_warp import node_px
    nodes = (node_px(shape, 2) - np.array([shape[1] // 2, shape[0] // 2])) * apix
    out = dict(y_tilt=raw_tilt[rows_z], z_rot=z_rot[rows_z], shifts=s[rows_z].copy(), warps=None)
    if mag:
        warps = []
        for j, z in enumerate(rows_z):
            a = np.radians(z_rot[z])
            R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            L = Mi[z] @ R.T - np.eye(2)
            V = np.einsum("ab,gb->ga", L, nodes - s[z])
            mu = V.mean(0)
            out["shifts"][j] += mu
            warps.append((2, V - mu))
        out["warps"] = warps
    return out


def write_alignment(P, src_job, name, geo_by_series, method):
    """A finished TomoAlign job holding the given geometry ({series index: dict(rows, y_tilt, z_rot, shifts, warps)})."""
    from celeris.tomo_warp import write_warp
    src = TiltSeriesSet.load(P, src_job)
    for k in ALIGN_COLUMNS:
        if k not in src.tilts:
            src.tilts[k] = np.full(len(src.tilts["ts"]), np.nan, np.float32)
    fields = {}
    for i, g in geo_by_series.items():
        rows = g["rows"]
        src.tilts["x_tilt"][rows] = 0.0
        src.tilts["y_tilt"][rows] = g["y_tilt"]
        src.tilts["z_rot"][rows] = g["z_rot"]
        src.tilts["x_shift_a"][rows] = g["shifts"][:, 0]
        src.tilts["y_shift_a"][rows] = g["shifts"][:, 1]
        for j, r in enumerate(rows):
            fields[int(r)] = None if g.get("warps") is None else g["warps"][j]
        src.series[i]["aligned"] = True
        src.series[i]["alignment"] = dict(method=method)
    write_warp(src, {int(r): fields.get(int(r)) for r in range(len(src.tilts["ts"]))})
    j = P.new_job("TomoAlign", dict(params_of(TomoAlignSettings(engine="input")), tilts=src_job.id), [src_job], name)
    src.save(j)
    write_relion_tilt_series(P, src, os.path.join(j.path, "relion"))
    P.set_status(j, "finished", dict(tilt_series=len(src), methods=[method]))
    return j


def geometry_of(P, job, i):
    """(rows, A, shifts, warps, warp_shape, apix_img) of series i of an aligned job (enabled tilts)."""
    from celeris.tomo_align import _image_shape, mic_apix
    from celeris.tomo_warp import read_warp
    src = TiltSeriesSet.load(P, job)
    rows = src.rows(i)
    rows = rows[np.asarray(src.tilts["enabled"])[rows]]
    c = lambda k: np.asarray(src.tilts[k], np.float64)[rows]
    A = tilt_matrices(np.nan_to_num(c("x_tilt")), c("y_tilt"), c("z_rot"))
    sh = np.c_[c("x_shift_a"), c("y_shift_a")]
    w = read_warp(src, rows)
    shape = _image_shape(src.file(P, i, "micrograph", rows[0]))
    return rows, A, sh, (w if any(x is not None for x in w) else None), shape, mic_apix(P, src, i)


def map_picks(P, ref_job, alt_job, pick_job, name):
    """The picks of pick_job (in ref_job's frame) placed in alt_job's: projected with ref's geometry (warps included),
    the alt warp taken off to first order, triangulated with alt's; a TomoPick job on alt_job."""
    from celeris import tomo_quality as tq
    from celeris.tomo_pick import load_picks, picks_table, save_picks
    from celeris.tomo_warp import evaluate
    sa = TiltSeriesSet.load(P, alt_job)
    picks = load_picks(P, pick_job, keep_only=True)
    tables = {}
    for i, cols in picks.items():
        rr, Ar, sr, wr, shape, apix_img = geometry_of(P, ref_job, i)
        ra, Aa, sa_, wa, _, _ = geometry_of(P, alt_job, i)
        common = np.intersect1d(rr, ra)
        kr, ka = np.searchsorted(rr, common), np.searchsorted(ra, common)
        X = np.c_[cols["x_a"], cols["y_a"], cols["z_a"]].astype(np.float64)
        u = tq.tilt_positions(Ar[kr], sr[kr], X, None if wr is None else [wr[k] for k in kr], shape, apix_img)
        if wa is not None:
            cpx = np.array([shape[1] // 2, shape[0] // 2])
            for j, k in enumerate(ka):
                if wa[k] is not None:
                    u[j] = u[j] - evaluate(wa[k], u[j] / apix_img + cpx, shape)
        Xa = tq.triangulate(Aa[ka], sa_[ka], u)
        tables[i] = picks_table(sa.series[i]["name"], Xa, cols["score"],
                                np.c_[cols["sub_rot"], cols["sub_tilt"], cols["sub_psi"]],
                                np.c_[cols["rot"], cols["tilt"], cols["psi"]], np.c_[cols["tilt_prior"], cols["psi_prior"]])
    j = P.new_job("TomoPick", dict(mode="star", star="", tomograms=alt_job.id), [alt_job], name)
    save_picks(P, j, sa, tables)
    P.set_status(j, "finished", dict(picks=int(sum(len(t["x_a"]) for t in tables.values())), mode="mapped"))
    return j


def band_fsc(job, lo_a, hi_a):
    """Mean corrected FSC of a refinement's unfiltered half maps in its own mask, lo_a .. hi_a Å."""
    import torch
    from celeris import abinitio as ab
    from celeris import maputil
    h1, apix = maputil.read_mrc(job.find("half1_unfil.mrc"))
    h2, _ = maputil.read_mrc(job.find("half2_unfil.mrc"))
    m, _ = maputil.read_mrc(job.find("mask.mrc"))
    t = lambda x: torch.as_tensor(np.asarray(x, np.float32))
    f = np.asarray(ab.corrected_masked_fsc(t(h1), t(h2), t(np.clip(m, 0, 1))).cpu(), np.float64)
    n = h1.shape[0]
    k = np.arange(len(f)) / (n * apix)
    sel = (k >= 1 / lo_a) & (k <= 1 / hi_a)
    return round(float(np.mean(f[sel])), 4)


def quality_of(P, job, thickness):
    """tomo_quality measures of every series of an aligned job."""
    from celeris import tomo_quality as tq
    from celeris.tomo_align import _mic_loader
    src = TiltSeriesSet.load(P, job)
    out = {}
    for i, ser in enumerate(src.series):
        rows, A, sh, w, shape, apix_img = geometry_of(P, job, i)
        ims = [_mic_loader(src.file(P, i, "micrograph", r)) for r in rows]
        tilt = np.asarray(src.tilts["tilt_deg"], np.float64)[rows]
        q = tq.score_alignment(ims, apix_img, A, sh, tilt, w, shape, thickness_a=thickness)
        out[ser["name"]] = tq.brief(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project")
    ap.add_argument("out")
    ap.add_argument("--stacks", default="")
    ap.add_argument("--apix", type=float, default=0.0)
    ap.add_argument("--tilt-axis", type=float, default=None)
    ap.add_argument("--dose", type=float, default=0.0)
    ap.add_argument("--xf-dir", default="", help="IMOD .xf / .rawtlt of the stacks: reference alignments imod, imod_mag")
    ap.add_argument("--relion-star", default="")
    ap.add_argument("--names", default="")
    ap.add_argument("--particles-star", default="", help="RELION particles star: the picks (in the star's alignment)")
    ap.add_argument("--reference-map", default="")
    ap.add_argument("--diameter", type=float, default=300.0)
    ap.add_argument("--sym", default="C1")
    ap.add_argument("--engines", default="contours,features,bundle,auto")
    ap.add_argument("--perturb", default="")
    ap.add_argument("--variants", default="", help="engine jobs with own settings: name=engine;key=value;...,...")
    ap.add_argument("--auto-engines", default="", help="engine auto compares these (default: TomoAlign's)")
    ap.add_argument("--align", default="", help="further TomoAlign settings for every engine job: key=value;...")
    ap.add_argument("--thickness", type=float, default=3000.0)
    ap.add_argument("--bin2", default="2,192,96")
    ap.add_argument("--res-start", type=float, default=40.0)
    ap.add_argument("--n-iter", type=int, default=8)
    ap.add_argument("--band", default="60,20", help="low,high Å of the downstream band FSC")
    ap.add_argument("--dup", type=float, default=150.0)
    ap.add_argument("--max-dose", type=float, default=0.0)
    ap.add_argument("--pick", default="pick_apix=20;angle_step_deg=20", help="template matching settings")
    ap.add_argument("--skip-downstream", action="store_true")
    ap.add_argument("--particle-from", default="", help="template picks in this engine's tomogram drive the sharpness / "
                    "features engines from it")
    ap.add_argument("--particle-tag", default="")
    ap.add_argument("--particle-sharp-only", action="store_true")
    ap.add_argument("--sharp-rounds", type=int, default=6)
    ap.add_argument("--sharp-wedge", type=float, default=0.0)
    ap.add_argument("--swap-low", type=float, default=0.0, help="hybrids of the reference and --swap-engine below this |tilt|")
    ap.add_argument("--swap-engine", default="contours")
    ap.add_argument("--base", default="", help="without a reference alignment: the engine whose frame the picks are made in")
    a = ap.parse_args()
    os.makedirs(a.project, exist_ok=True)
    P = Project(a.project)
    reg = tomojobs.tomo_registry()
    out = json.load(open(a.out)) if os.path.isfile(a.out) else {}

    def save():
        json.dump(out, open(a.out, "w"), indent=1, default=str)

    def step(key, kind, inputs, settings):
        if key in out and out[key].get("job"):
            return P.job(out[key]["job"])
        t0 = time.time()
        j = tomojobs.new_job(P, kind, inputs, settings, label=key)
        reg[kind].run(P, j)
        summ = P.summary_of(j.id)
        out[key] = dict(job=j.id, seconds=round(time.time() - t0, 1),
                        summary={k: v for k, v in summ.items() if k in ("series", "particles", "resolution_a",
                                                                        "resolution_interp_a", "picks", "tilts")})
        print(key, json.dumps(out[key], default=str)[:2000], flush=True)
        save()
        return P.job(j.id)

    lo, hi = (float(x) for x in a.band.split(","))
    if a.relion_star:
        imp = step("import", "TomoImport", {}, dict(star=a.relion_star, names=tuple(x for x in a.names.split(",") if x)))
        mc = step("motionctf", "TomoMotionCtf", dict(tilts=imp.id), dict(use_movies=False, ctf="keep"))
        refs = {"reference": imp}
    else:
        imp = step("import", "TomoImport", {}, dict(stacks=a.stacks, tilt_axis_deg=a.tilt_axis, dose_per_tilt=a.dose,
                                                    apix=a.apix))
        mc = step("motionctf", "TomoMotionCtf", dict(tilts=imp.id), {})
        refs = {}
        if a.xf_dir:
            src = TiltSeriesSet.load(P, mc)
            for name, mag in (("imod", False), ("imod_mag", True)):
                if name in out:
                    refs[name] = P.job(out[name]["job"])
                    continue
                geo = {}
                for i, ser in enumerate(src.series):
                    rows = src.rows(i)
                    rows = rows[np.asarray(src.tilts["enabled"])[rows]]
                    raw = np.loadtxt(os.path.join(a.xf_dir, ser["name"] + ".rawtlt")).ravel()
                    z = np.asarray(src.tilts["z_value"])[rows].astype(int)
                    from celeris.tomo_align import _image_shape
                    shape = _image_shape(src.file(P, i, "micrograph", rows[0]))
                    g = imod_geometry(os.path.join(a.xf_dir, ser["name"] + ".xf"), raw, a.apix, z, shape, mag)
                    g["rows"] = rows
                    geo[i] = g
                j = write_alignment(P, mc, name, geo, "imod_xf" + ("_mag" if mag else ""))
                out[name] = dict(job=j.id)
                save()
                refs[name] = j
    aligned = dict(refs)
    variants = {}
    for item in [x for x in a.variants.split(",") if x]:            # name=engine;key=value;...
        name, _, rest = item.partition("=")
        parts = rest.split(";")
        variants[name] = (parts[0], dict(p.split("=") for p in parts[1:] if p))
    for e in [x for x in a.engines.split(",") if x] + list(variants):
        key = f"align_{e}"
        eng, extra = variants.get(e, (e, {}))
        if key in out and out[key].get("job"):
            aligned[e] = P.job(out[key]["job"])
            continue
        try:
            st = dict(engine=eng, thickness_a=a.thickness)
            if a.auto_engines:
                st["auto_engines"] = tuple(x for x in a.auto_engines.split(",") if x)
            st.update(dict(x.split("=") for x in a.align.split(";") if x))
            st.update(extra)
            pk_in = st.pop("picks_key", None)
            inp = dict(tilts=mc.id)
            if pk_in:                                     # a picks job of this project (by its key in OUT.json)
                inp["picks"] = out[pk_in]["job"]
            aligned[e] = step(key, "TomoAlign", inp, st)
            summ = P.summary_of(aligned[e].id)
            out[key]["series"] = [{k: v for k, v in s.items() if k in ("name", "engine", "engines", "halves", "psi",
                                                                       "resid_mean_a", "seconds", "bundle_model",
                                                                       "engine_errors", "poorly_determined")}
                                  for s in summ.get("series", [])]
            save()
        except Exception as ex:                                      # noqa: BLE001
            out[key] = dict(error=repr(ex)[:500])
            save()
            print(key, "failed", ex, flush=True)
    # alignments made from the reference to rank
    base_name = "imod_mag" if "imod_mag" in refs else next(iter(refs), None)
    if base_name is None and a.base in aligned:
        base_name = a.base
        refs[a.base] = aligned[a.base]
    if a.perturb and base_name:
        src = TiltSeriesSet.load(P, refs[base_name])
        for item in [x for x in a.perturb.split(",") if x]:
            if item in out:
                aligned[item] = P.job(out[item]["job"])
                continue
            geo = {}
            from celeris import tomo_align as ta
            for i in range(len(src.series)):
                rows, A, sh, w, shape, _ = geometry_of(P, refs[base_name], i)
                th = np.asarray(src.tilts["y_tilt"], np.float64)[rows] / 60.0
                if item.startswith("drift"):
                    pat = np.c_[th ** 2 - np.mean(th ** 2), th ** 3]
                    _, pat = ta.gauge_difference(A, sh + pat, sh)
                    pat *= float(item[5:]) / np.sqrt((pat ** 2).sum(1).mean())
                else:
                    pat = np.random.default_rng(7).normal(0, float(item[6:]) / np.sqrt(2), sh.shape)
                zr = np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
                geo[i] = dict(rows=rows, y_tilt=np.asarray(src.tilts["y_tilt"], np.float64)[rows], z_rot=zr,
                              shifts=sh + pat, warps=w)
            j = write_alignment(P, mc, item, geo, "perturbed")
            out[item] = dict(job=j.id)
            save()
            aligned[item] = j
    # hybrids: the base reference with one engine's tilts below --swap-low deg, and the other way round (which tilts
    # carry an engine's error downstream)
    if a.swap_low and base_name and a.swap_engine in aligned:
        from celeris import tomo_align as ta
        src = TiltSeriesSet.load(P, refs[base_name])
        for name, (frm, into) in ((f"{base_name}_low_{a.swap_engine}", (aligned[a.swap_engine], refs[base_name])),
                                  (f"{a.swap_engine}_low_{base_name}", (refs[base_name], aligned[a.swap_engine]))):
            if name in out:
                aligned[name] = P.job(out[name]["job"])
                continue
            geo = {}
            for i in range(len(src.series)):
                rf, Af, sf, wf, _, _ = geometry_of(P, frm, i)
                ri, Ai, si, wi, _, _ = geometry_of(P, into, i)
                d, _ = ta.gauge_difference(Af, sf, si)                 # frm's shifts in into's gauge
                sf = sf + np.einsum("tij,j->ti", Af[:, :2], d)
                tilt = np.asarray(src.tilts["tilt_deg"], np.float64)[ri]
                low = np.abs(tilt) < a.swap_low
                zr = lambda A: np.degrees(np.arctan2(A[:, 1, 0], A[:, 0, 0]))
                yt = lambda A: np.degrees(np.arctan2(A[:, 0, 2] * np.cos(np.radians(zr(A))) + A[:, 1, 2] * np.sin(np.radians(zr(A))),
                                                     A[:, 2, 2]))
                geo[i] = dict(rows=ri, y_tilt=np.where(low, yt(Af), yt(Ai)), z_rot=np.where(low, zr(Af), zr(Ai)),
                              shifts=np.where(low[:, None], sf, si),
                              warps=None if wi is None else [(wf[k] if (low[k] and wf is not None) else wi[k]) for k in range(len(ri))])
            j = write_alignment(P, mc, name, geo, "hybrid")
            out[name] = dict(job=j.id)
            save()
            aligned[name] = j
    # particle-driven: template picks in one engine's own tomogram as the features of the sharpness / features engines
    for k, v in list(out.items()):                       # earlier engine jobs (variants of other runs) and
        if k.startswith("align_") and isinstance(v, dict) and v.get("job"):       # particle-driven alignments
            aligned.setdefault(k[6:], P.job(v["job"]))
    for k, v in list(out.items()):
        if k.startswith("p") and not k.startswith("picks") and k.endswith(("_sharpness", "_features")) and \
                isinstance(v, dict) and v.get("job"):
            aligned.setdefault(k, P.job(v["job"]))
    if a.particle_from and a.particle_from in aligned:
        from celeris import tomo_engines as te
        from celeris import tomo_align as ta
        from celeris.tomo_pick import load_picks
        pf = a.particle_from
        rec0 = step(f"reconstruct_{pf}", "TomoReconstruct", dict(tilts=aligned[pf].id),
                    dict(apix=10.0, thickness_a=a.thickness, halves=False))
        kv = dict(x.split("=") for x in a.pick.split(";") if x)
        pk0 = step(f"picks_tm_{pf}", "TomoPick", dict(tomograms=rec0.id), dict(mode="template", reference=a.reference_map,
                                                                             diameter_a=a.diameter, **kv))
        c = load_picks(P, pk0, keep_only=True)[0]
        Xp = np.c_[c["x_a"], c["y_a"], c["z_a"]].astype(np.float64)
        src = TiltSeriesSet.load(P, aligned[pf])
        rows, A0, sh0, _, shape, apix_img = geometry_of(P, aligned[pf], 0)
        tilt = np.asarray(src.tilts["tilt_deg"], np.float64)[rows]
        zr = np.degrees(np.arctan2(A0[:, 1, 0], A0[:, 0, 0]))
        yt = np.degrees(np.arctan2(A0[:, 0, 2] * np.cos(np.radians(zr)) + A0[:, 1, 2] * np.sin(np.radians(zr)), A0[:, 2, 2]))
        T = len(rows)
        start = ta.AlignResult(float(np.median(zr)), sh0, np.zeros((0, 3)), np.zeros((0, 5)), np.zeros(T), np.ones(T, bool),
                               np.zeros(T), sh0.copy(), dict(method=pf), zr, yt)
        loaders = [ta._mic_loader(src.file(P, 0, "micrograph", r)) for r in rows]
        s_ = TomoAlignSettings(thickness_a=a.thickness)
        te.SHARP_WEDGE_DEG = a.sharp_wedge
        tag = a.particle_tag
        fns = [(f"p{tag}_sharpness", te.align_by_sharpness)] + ([(f"p{tag}_features", te.align_by_features)]
                                                               if not a.particle_sharp_only else [])
        for name, fn in fns:
            if name in out:
                aligned[name] = P.job(out[name]["job"])
                continue
            t0 = time.time()
            kw = dict(rounds=a.sharp_rounds) if fn is te.align_by_sharpness else {}
            r = fn(loaders, apix_img, tilt, start, s_, None, lambda m: print(m, flush=True), thickness_a=a.thickness,
                   features=Xp, **kw)
            j = write_alignment(P, mc, name, {0: dict(rows=rows, y_tilt=r.y_tilt, z_rot=r.z_rot, shifts=r.shifts,
                                                     warps=None)}, "particles")
            out[name] = dict(job=j.id, seconds=round(time.time() - t0, 1), picks=int(len(Xp)))
            save()
            aligned[name] = j
    # quality measures
    for name, j in aligned.items():
        key = f"quality_{name}"
        if key not in out:
            t0 = time.time()
            out[key] = quality_of(P, j, a.thickness)
            out[key]["seconds"] = round(time.time() - t0, 1)
            print(key, json.dumps(out[key]), flush=True)
            save()
    if a.skip_downstream or not base_name:
        return
    # the common picks, in the base reference's frame
    if a.particles_star:
        pk = step("picks", "TomoPick", dict(tomograms=refs[base_name].id), dict(mode="star", star=a.particles_star))
    else:
        rec = step("reconstruct_ref", "TomoReconstruct", dict(tilts=refs[base_name].id),
                   dict(apix=10.0, thickness_a=a.thickness, halves=False))
        kv = dict(x.split("=") for x in a.pick.split(";") if x)
        pk = step("picks", "TomoPick", dict(tomograms=rec.id), dict(mode="template", reference=a.reference_map,
                                                                     diameter_a=a.diameter, **kv))
    b, box, crop = (float(x) for x in a.bin2.split(","))
    for name, j in aligned.items():
        key = f"down_{name}"
        if key in out and "band_fsc" in out[key]:
            continue
        try:
            mp = pk if name == base_name else (P.job(out[f"picks_{name}"]["job"]) if f"picks_{name}" in out else None)
            if mp is None:
                mp = map_picks(P, refs[base_name], j, pk, f"picks_{name}")
                out[f"picks_{name}"] = dict(job=mp.id)
            ex = step(f"extract_{name}", "TomoExtract", dict(picks=mp.id),
                      dict(bin=b, box=int(box), crop=int(crop), max_dose=a.max_dose, layout="series"))
            rf = step(f"refine_{name}", "TomoRefine3D", dict(stacks=ex.id),
                      dict(sym=a.sym, n_iter=a.n_iter, res_start_a=a.res_start, min_step_deg=1.0, diameter_a=a.diameter,
                           sigma_tilt_deg=0.0, duplicate_distance_a=a.dup, reference_map=a.reference_map, sharpen=False))
            summ = P.summary_of(rf.id)
            out[key] = dict(resolution_a=summ.get("resolution_a"), resolution_interp_a=summ.get("resolution_interp_a"),
                            particles=summ.get("particles"), band_fsc=band_fsc(P.job(rf.id), lo, hi), band=[lo, hi])
        except Exception as ex_:                                     # noqa: BLE001
            out[key] = dict(error=repr(ex_)[:500])
        print(key, json.dumps(out[key]), flush=True)
        save()


if __name__ == "__main__":
    main()
