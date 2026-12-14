# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Per-tilt CTF of tilt series by several estimators on the same images, scored against a truth (simulated series,
scripts/tomo_sim_truth.py) or against each other and between even / odd frame sums (real series).

    python scripts/tomo_ctf_bench.py sim OUT.json --stack SIM.st --truth SIM_truth.json --arms celeris,ctffind4,... \
        [--work DIR] [--ctffind4 BIN] [--ctffind5 BIN] [--jobs 8] [--settings 'k=v;...'] [--case SIM_01]
    python scripts/tomo_ctf_bench.py project OUT.json --project P --job N [--series TS_01,TS_03] --arms ... [--halves]
    python scripts/tomo_ctf_bench.py score OUT.json [OUT2.json ...]     # the tables again

Arms: celeris (TomoMotionCtf as it is: CTF only on the stack's images; --settings overrides its settings),
celeris_series (tomo_ctf.fit_series: the joint tilt-series fit), ctffind4 (CTFFIND 4.1, as RELION 5's tomography
CtfFind runs it: box 512, 50 - 5 A, step 500), ctffind5 (CTFFIND 5 the same), ctffind5_tilt (CTFFIND 5 with its
sample-tilt fit), ctffind5_thick (tilt and thickness). Every CTFFIND arm searches the same defocus range as celeris.
Scores (sim): mean defocus error (U + V) / 2 - truth at the image centre on the specimen mid-plane, its median / rms /
90th percentile of |error|, share > 500 A, by |tilt| bands; astigmatism error as the Cartesian vector difference.
Real data: --halves fits the even and odd frame sums of each tilt too: |even - odd| / sqrt(2) is each arm's
per-image precision (not its accuracy).
"""
import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# the CTFFIND programs: --ctffind4 / --ctffind5, else the environment variables CTFFIND4 / CTFFIND5, else on PATH
CTFFIND4 = os.environ.get("CTFFIND4", "ctffind")
CTFFIND5 = os.environ.get("CTFFIND5", "ctffind5")
BANDS = ((0, 20), (20, 40), (40, 90))


def kv(text):
    out = {}
    for item in [x for x in (text or "").split(";") if x.strip()]:
        k, _, v = item.partition("=")
        out[k.strip()] = v.strip()
    return out


# ------------------------------------------------------------------------------------------------------ CTFFIND
def ctffind_one(binary, img, apix, kv_, cs, ac, df_range, mode, res=(50.0, 5.0), box=512, step=500.0):
    import mrcfile
    with tempfile.TemporaryDirectory() as d:
        mp = os.path.join(d, "img.mrc")
        mrcfile.new(mp, np.asarray(img, np.float32), overwrite=True).close()
        diag = os.path.join(d, "diag.mrc")
        ans = [mp, diag, apix, kv_, cs, ac, box, res[0], res[1], df_range[0], df_range[1], step, "no", "no", "no", "no"]
        if mode == "4":
            ans += ["no"]
        elif mode == "5":
            ans += ["no", "no", "no"]
        elif mode == "5tilt":
            ans += ["yes", "no", "no"]
        elif mode == "5thick":
            ans += ["yes", "yes", "yes", "yes", 20.0, max(4.0, 2.1 * apix), "no", "no", "no"]
        try:
            p = subprocess.run([binary], input="\n".join(str(a) for a in ans) + "\n", text=True,
                               capture_output=True, cwd=d, timeout=900)
        except subprocess.TimeoutExpired:
            return dict(error="no result in 900 s")
        txt = os.path.join(d, "diag.txt")
        if not os.path.exists(txt):
            return dict(error=(p.stdout + p.stderr)[-300:])
        rows = [ln for ln in open(txt) if not ln.startswith("#") and ln.strip()]
        v = [float(x) for x in rows[-1].split()]
    out = dict(defocus_u=v[1], defocus_v=v[2], defocus_angle=v[3] % 180, fit_res_a=v[6])
    if mode in ("5tilt", "5thick") and len(v) > 8:
        out.update(sample_axis_deg=v[7], sample_tilt_deg=v[8])
    if mode == "5thick" and len(v) > 9:
        out["thickness_a"] = v[9]
    return out


def arm_ctffind(name, images, meta, a):
    binary = a.ctffind4 if name == "ctffind4" else a.ctffind5
    mode = dict(ctffind4="4", ctffind5="5", ctffind5_tilt="5tilt", ctffind5_thick="5thick")[name]

    def one(item):
        key, img = item
        t0 = time.perf_counter()
        r = ctffind_one(binary, img(), meta["apix"], meta["kv"], meta["cs_mm"], meta["q0"], meta["df_range"], mode)
        r["seconds"] = round(time.perf_counter() - t0, 2)
        return key, r
    with ThreadPoolExecutor(a.jobs) as ex:
        return dict(ex.map(one, images))


# ------------------------------------------------------------------------------------------------------ Celeris
def arm_celeris_project(stack, meta, a, work, settings):
    """TomoImport (stack) + TomoMotionCtf, CTF only; per z_value."""
    from celeris import tomojobs
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    os.makedirs(work, exist_ok=True)
    P = Project(work)
    reg = tomojobs.tomo_registry()
    imp = dict(stacks=stack, apix=meta["apix"], dose_per_tilt=meta["dose_per_tilt"], tilt_axis_deg=meta["axis_nominal"],
               hand=meta["hand"], kv=meta["kv"], cs_mm=meta["cs_mm"], amp_contrast=meta["q0"])
    j = P.latest("TomoImport", "finished")
    if j is None:
        j = tomojobs.new_job(P, "TomoImport", {}, imp)
        reg["TomoImport"].run(P, j)
    st = dict(df_min_a=meta["df_range"][0], df_max_a=meta["df_range"][1], use_movies=False)
    st.update(settings)
    t0 = time.perf_counter()
    m = tomojobs.new_job(P, "TomoMotionCtf", {"tilts": j.id}, {k: str(v) for k, v in st.items()})
    reg["TomoMotionCtf"].run(P, m)
    sec = time.perf_counter() - t0
    ts = TiltSeriesSet.load(P, P.job(m.id))
    c = ts.tilts
    out = {}
    for r in range(len(c["z_value"])):
        out[int(c["z_value"][r])] = dict(defocus_u=float(c["defocus_u"][r]), defocus_v=float(c["defocus_v"][r]),
                                          defocus_angle=float(c["defocus_angle"][r]),
                                          fit_res_a=float(c["ctf_fit_res_a"][r]),
                                          seconds=round(sec / len(c["z_value"]), 2))
    return out, dict(job=m.name, axis_deg=float(ts.series[0].get("axis_deg", np.nan)))


def arm_celeris_series(images, tilts, meta, a, settings):
    """tomo_ctf.fit_series on the images (in-process, the GPU when there is one)."""
    import torch
    from celeris import gpu, tomo_ctf
    from celeris.engine import Optics
    dev = gpu.default() if gpu.available() else torch.device("cpu")
    keys = [k for k, _ in images]
    imgs = [torch.as_tensor(np.asarray(f(), np.float32), device=dev) for _, f in images]
    optics = Optics(meta["kv"], meta["cs_mm"], meta["q0"])
    t0 = time.perf_counter()
    res = tomo_ctf.fit_series(imgs, meta["apix"], optics, np.array([tilts[k] for k in keys]),
                              meta["axis_nominal"], hand=meta["hand"], df_range=meta["df_range"],
                              pre_exposure=np.array([meta["pre"][k] for k in keys]), **settings)
    sec = time.perf_counter() - t0
    out = {k: dict(r, seconds=round(sec / len(keys), 2)) for k, r in zip(keys, res["tilts"])}
    return out, {k: v for k, v in res.items() if k != "tilts"}


# ------------------------------------------------------------------------------------------------------ scoring
def astig_vec(u, v, ang):
    a = u - v
    return np.array([a * math.cos(2 * math.radians(ang)), a * math.sin(2 * math.radians(ang))])


def score(arm: dict, truth: dict) -> dict:
    tl = {int(t["z_value"]): t for t in truth["tilts"]}
    rows = []
    for k, r in arm.items():
        t = tl.get(int(k))
        if t is None or "error" in r or not np.isfinite(r.get("defocus_u", np.nan)):
            rows.append(dict(z=int(k), tilt=t["nominal"] if t else np.nan, failed=True))
            continue
        d = 0.5 * (r["defocus_u"] + r["defocus_v"]) - t["defocus_centre"]
        ae = astig_vec(r["defocus_u"], r["defocus_v"], r["defocus_angle"]) - astig_vec(
            t["defocus_u"], t["defocus_v"], t["astig_angle"])
        rows.append(dict(z=int(k), tilt=t["nominal"], err=float(d), astig_err=float(np.hypot(*ae)),
                         fit_res_a=r.get("fit_res_a"), failed=False))
    return dict(rows=rows, summary=summarise(rows))


def summarise(rows):
    def s(sel):
        e = np.array([r["err"] for r in sel if not r["failed"]])
        ae = np.array([r["astig_err"] for r in sel if not r["failed"]])
        nf = sum(r["failed"] for r in sel)
        if not len(e):
            return dict(n=len(sel), failed=nf)
        return dict(n=len(sel), failed=nf, median_abs=float(np.median(np.abs(e))), rms=float(np.sqrt(np.mean(e ** 2))),
                    p90_abs=float(np.percentile(np.abs(e), 90)), bias=float(np.median(e)),
                    over_500=float(np.mean(np.abs(e) > 500)), astig_median=float(np.median(ae)))
    out = dict(all=s(rows))
    for lo, hi in BANDS:
        out[f"{lo}-{hi}"] = s([r for r in rows if lo <= abs(r["tilt"]) < hi])
    return out


def table(results: dict):
    lines = ["| arm | n | median abs | rms | p90 abs | bias | > 500 A | astig median | 0-20 med | 20-40 med | 40+ med |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for arm, r in results.items():
        s = r["summary"]
        a = s["all"]
        if "median_abs" not in a:
            lines.append(f"| {arm} | {a['n']} | failed {a['failed']} |")
            continue
        band = [s[f"{lo}-{hi}"].get("median_abs", float("nan")) for lo, hi in BANDS]
        lines.append(f"| {arm} | {a['n']} | {a['median_abs']:.0f} | {a['rms']:.0f} | {a['p90_abs']:.0f} | "
                     f"{a['bias']:+.0f} | {a['over_500']:.2f} | {a['astig_median']:.0f} | "
                     + " | ".join(f"{b:.0f}" for b in band) + " |")
    return "\n".join(lines)


# ------------------------------------------------------------------------------------------------------ commands
def cmd_sim(a):
    import mrcfile
    truth = json.load(open(a.truth))
    tl = sorted(truth["tilts"], key=lambda t: t["z_value"])
    stack = mrcfile.mmap(a.stack, permissive=True, mode="r")
    meta = dict(apix=truth["apix"], kv=truth["kv"], cs_mm=truth["cs_mm"], q0=truth["q0"], hand=truth["hand"],
                axis_nominal=truth["axis_nominal"], dose_per_tilt=truth["dose_per_tilt"],
                df_range=(float(a.df_min), float(a.df_max)), pre={t["z_value"]: t["pre_exposure"] for t in tl})
    if a.df_around > 0:                     # around the nominal (the mdoc's target), as RELION's CtfFind searches
        c = float(truth["target_defocus_a"])
        meta["df_range"] = (max(a.df_min, c - a.df_around), c + a.df_around)
    images = [(t["z_value"], (lambda z=t["z_value"]: np.asarray(stack.data[z], np.float32))) for t in tl]
    tilts = {t["z_value"]: t["nominal"] for t in tl}
    out = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    from public_record import public_arguments
    out["arguments"] = public_arguments(a, case=a.case or None)
    res = out.setdefault("arms", {})
    for arm in a.arms.split(","):
        t0 = time.time()
        info = {}
        label = arm + (f"[{a.label}]" if a.label else "")
        if arm == "celeris":
            r, info = arm_celeris_project(os.path.abspath(a.stack), meta, a,
                                          os.path.join(a.work, f"proj_{truth['name']}_{a.label or 'default'}"),
                                          kv(a.settings))
        elif arm == "celeris_series":
            r, info = arm_celeris_series(images, tilts, meta, a, {k: float(v) if _num(v) else v
                                                                   for k, v in kv(a.settings).items()})
        else:
            r = arm_ctffind(arm, images, meta, a)
        sc = score(r, truth)
        res[label] = dict(per_tilt={str(k): v for k, v in r.items()}, info=info, rows=sc["rows"],
                          summary=sc["summary"], seconds=round(time.time() - t0, 1))
        print(f"{label}: {json.dumps(sc['summary']['all'])} ({time.time() - t0:.0f} s)", flush=True)
        json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(table(res))


def _project_images(P, job, names, images=True):
    """Per series: (name, meta, rows) with images (key = tilt order index) for micrograph / even / odd."""
    import mrcfile
    from celeris.tomo_io import TiltSeriesSet
    ts = TiltSeriesSet.load(P, P.job(job))
    c = ts.tilts
    out = []
    for i, ser in enumerate(ts.series):
        if names and ser["name"] not in names:
            continue
        r = ts.rows(i)
        files = ser.get("files", {})
        imgs = {}
        for kind in (("micrograph", "even", "odd") if images else ()):
            lst = files.get(kind) or []
            if len(lst) != len(r) or not all(lst):
                continue
            imgs[kind] = [(int(k), (lambda f=P.abs(f): np.asarray(mrcfile.open(f, permissive=True).data, np.float32)))
                          for k, f in enumerate(lst)]
        meta = dict(apix=float(ser.get("mic_apix") or ser["apix"]), kv=float(ser.get("kv", 300)),
                    cs_mm=float(ser.get("cs_mm", 2.7)), q0=float(ser.get("amp_contrast", 0.1)),
                    hand=int(ser.get("hand", -1)), axis_nominal=float(ser.get("axis_deg", 85.0)),
                    pre={k: float(c["pre_exposure"][rr]) for k, rr in enumerate(r)})
        mine = {k: dict(defocus_u=float(c["defocus_u"][rr]), defocus_v=float(c["defocus_v"][rr]),
                        defocus_angle=float(c["defocus_angle"][rr]), fit_res_a=float(c["ctf_fit_res_a"][rr]))
                for k, rr in enumerate(r)}
        tilts = {k: float(c["tilt_deg"][rr]) for k, rr in enumerate(r)}
        out.append((ser["name"], meta, imgs, mine, tilts, [int(c["tilt_uid"][rr]) for rr in r]))
    return out


def cmd_project(a):
    """Every arm on a project's tilt images (sum; with --halves even and odd too), per series."""
    from celeris.project import Project
    from public_record import public_arguments
    P = Project(a.project)
    out = json.load(open(a.out)) if os.path.isfile(a.out) else {}
    out["arguments"] = public_arguments(a, case=a.case or None)
    names = [x for x in a.series.split(",") if x]
    for name, meta, imgs, mine, tilts, uids in _project_images(P, int(a.job), names):
        meta["df_range"] = (float(a.df_min), float(a.df_max))
        S = out.setdefault("series", {}).setdefault(name, dict(tilt_deg={str(k): v for k, v in tilts.items()},
                                                               tilt_uid={str(k): u for k, u in enumerate(uids)},
                                                               arms={}))
        if P.job(int(a.job)).type == "TomoMotionCtf":                 # (an import's values are a job arm)
            S["arms"]["celeris_job"] = dict(micrograph={str(k): v for k, v in mine.items()})
        for spec in [x for x in a.job_arms.split(",") if x]:          # other jobs' values on the same tilts (by uid)
            jn, _, lab = spec.partition(":")
            for nm, _m, _i, vals, _t, uo in _project_images(P, int(jn), [name], images=False):
                pos = {u: k for k, u in enumerate(uo)}
                S["arms"][lab] = dict(micrograph={str(k): vals[pos[u]] for k, u in enumerate(uids) if u in pos})
        for arm in a.arms.split(","):
            label = arm + (f"[{a.label}]" if a.label else "")
            R = S["arms"].setdefault(label, {})
            for kind in (("micrograph", "even", "odd") if a.halves else ("micrograph",)):
                if kind not in imgs or kind in R:
                    continue
                t0 = time.time()
                if arm == "celeris_series":
                    r, info = arm_celeris_series(imgs[kind], tilts, meta, a, {k: float(v) if _num(v) else v
                                                                          for k, v in kv(a.settings).items()})
                    R.setdefault("info", {})[kind] = info
                else:
                    r = arm_ctffind(arm, imgs[kind], meta, a)
                R[kind] = {str(k): v for k, v in r.items()}
                print(f"{name} {label} {kind}: {time.time() - t0:.0f} s", flush=True)
                json.dump(out, open(a.out, "w"), indent=1, default=float)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    compare(out, a.reference)


def cmd_reference(a):
    """A particle-based reference: the tilts a TomoCtfRefine job (--job) changed against its base (--base-job), as
    {series: {nominal tilt: mean defocus}}."""
    from celeris.project import Project
    from celeris.tomo_io import TiltSeriesSet
    P = Project(a.project)
    out = {}
    tsr, tsb = TiltSeriesSet.load(P, P.job(int(a.job))), TiltSeriesSet.load(P, P.job(int(a.base_job)))
    for i, ser in enumerate(tsr.series):
        r = tsr.rows(i)
        rb = tsb.rows([x["name"] for x in tsb.series].index(ser["name"]))
        c, cb = tsr.tilts, tsb.tilts
        base = {round(float(cb["tilt_deg"][x]), 1): 0.5 * (cb["defocus_u"][x] + cb["defocus_v"][x]) for x in rb}
        d = {}
        for x in r:
            t = round(float(c["tilt_deg"][x]), 1)
            v = 0.5 * (c["defocus_u"][x] + c["defocus_v"][x])
            if t in base and abs(v - base[t]) > 1.0:
                d[f"{t:.1f}"] = float(v)
        out[ser["name"]] = d
        print(ser["name"], len(d), "tilts refined")
    json.dump(out, open(a.out, "w"), indent=1)


def _mean_df(r):
    return 0.5 * (r["defocus_u"] + r["defocus_v"]) if r and "defocus_u" in r else np.nan


def compare(out, reference=None):
    """Per series and arm: even / odd precision, agreement with every other arm, with a reference (tilt uid ->
    defocus, e.g. a particle CtfRefine)."""
    ref = json.load(open(reference)) if reference else {}
    rows = []
    for name, S in out["series"].items():
        arms = S["arms"]
        keys = sorted(S["tilt_deg"], key=int)
        tl = np.array([S["tilt_deg"][k] for k in keys])
        val = {arm: np.array([_mean_df(R.get("micrograph", {}).get(k)) for k in keys]) for arm, R in arms.items()}
        for arm, R in arms.items():
            row = dict(series=name, arm=arm)
            if "even" in R and "odd" in R:
                e = np.array([_mean_df(R["even"].get(k)) for k in keys])
                o = np.array([_mean_df(R["odd"].get(k)) for k in keys])
                d = np.abs(e - o) / math.sqrt(2)
                row.update(precision_median=float(np.nanmedian(d)), precision_lo=float(np.nanmedian(d[np.abs(tl) < 30])),
                           precision_hi=float(np.nanmedian(d[np.abs(tl) >= 40])))
            if ref.get(name):
                rv = np.array([ref[name].get(f"{S['tilt_deg'][k]:.1f}", np.nan) for k in keys], float)
                d = val[arm] - rv
                ok = np.isfinite(d)
                if ok.sum() >= 3:
                    row.update(ref_n=int(ok.sum()), ref_median_abs=float(np.median(np.abs(d[ok]))),
                               ref_rms=float(np.sqrt(np.mean(d[ok] ** 2))))
            for other in arms:
                if other != arm:
                    d = val[arm] - val[other]
                    ok = np.isfinite(d)
                    if ok.sum() >= 3:
                        row[f"vs_{other}"] = float(np.median(np.abs(d[ok])))
            rows.append(row)
    for r in rows:
        print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}))
    return rows


def _num(v):
    try:
        float(v)
        return True
    except ValueError:
        return False


def cmd_compare(a):
    """compare() over several project-mode files merged (arms of the same series side by side)."""
    out = {"series": {}}
    for f in [a.out] + a.more:
        for name, S in json.load(open(f))["series"].items():
            T = out["series"].setdefault(name, dict(S, arms={}))
            T["arms"].update(S["arms"])
    compare(out, a.reference)


def cmd_score(a):
    for f in [a.out] + a.more:
        r = json.load(open(f))
        print(f"## {os.path.basename(f)}")
        print(table(r["arms"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("sim", "score", "project", "reference", "compare"))
    ap.add_argument("out")
    ap.add_argument("more", nargs="*")
    ap.add_argument("--stack")
    ap.add_argument("--truth")
    ap.add_argument("--arms", default="celeris,ctffind4,ctffind5,ctffind5_tilt")
    ap.add_argument("--work", default=".")
    ap.add_argument("--settings", default="")
    ap.add_argument("--label", default="")
    ap.add_argument("--ctffind4", default=CTFFIND4)
    ap.add_argument("--ctffind5", default=CTFFIND5)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--df-min", type=float, default=5000.0)
    ap.add_argument("--df-max", type=float, default=50000.0)
    ap.add_argument("--df-around", type=float, default=0.0, help="search +- this around the nominal defocus (sim)")
    ap.add_argument("--case", default="")
    ap.add_argument("--project")
    ap.add_argument("--job")
    ap.add_argument("--base-job")
    ap.add_argument("--series", default="")
    ap.add_argument("--halves", action="store_true")
    ap.add_argument("--job-arms", default="", help="JOB:label,... other jobs' per-tilt values as arms")
    ap.add_argument("--reference", default="", help="JSON {series: {nominal tilt %.1f: defocus}} (a particle CtfRefine)")
    a = ap.parse_args()
    dict(sim=cmd_sim, score=cmd_score, project=cmd_project, reference=cmd_reference,
         compare=cmd_compare)[a.cmd](a)


if __name__ == "__main__":
    main()
