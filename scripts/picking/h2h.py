# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Picking head to head (records/benchmarks/picking-vs-cryosparc.md): every picker on the same
micrographs of a picking-panel set, every pick set through one Extract -> Class2D K50 -> selection-rule chain, scored
against the set's reference particles. $PICKBENCH = the work root (sets/ as scripts/picking/pb.py; projects/, arms/,
results/ written here); never a user's project.

    h2h.py setup SET                      projects/SET: Import + MotionCtf "even" + MotionCtf "odd" (the set's CTF, no copy)
    h2h.py pick SET ARM [--gpu N]         one picker on the odd micrographs, in a process of its own, timed:
                                          blob | tmpl | dpgen | dprt  (tmpl needs `templates`; dprt runs its even round)
    h2h.py templates SET                  the template stack T: even C-blob -> chain -> the rule's 10 most populated classes
    h2h.py external SET ARM FILE          picks of another program on the odd micrographs into arms/: a pb.py .npz (Topaz)
                                          or a cryoSPARC particles .cs (+ --mics-cs its micrographs, + --seconds)
    h2h.py chain SET ARM OP               OP own | 2x: a Pick job holding the picks -> Extract -> Class2D -> the rule
    h2h.py report [--out JSON]            every set's results -> one record (cases by ID; scripts/public_record) + tables
    h2h.py cryosparc SET --mode blob|tmpl cryoSPARC's picker on the same micrographs (cryosparc-tools; a saved login)

Scores: match greedy one-to-one within 0.25 x diameter (pb.match_ranked); recall before 2D (the operating point's
picks), after 2D (the rule's classes), precision after 2D, the pick-level curve (all candidates by score) and the
after-2D curve (classes in the rule's order, best class resolution first).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import pb  # noqa: E402

K = 50                                   # Class2D classes asked for (defaults otherwise)
EXTRACT_APIX = 1.6                       # downstream.py's binning
SELECT_STEPS = (10.0, 15.0, 20.0)        # panel_run.SELECT_STEPS
MIN_SHARE = 0.005                        # panel_run.MIN_SHARE (Live's rule)
MIN_CLASSES = 3                          # abinitio.MIN_START_CLASSES
N_TEMPLATES = 10
TWO_X = 2.0
P_LEVELS = (0.5, 0.6, 0.7, 0.8)
CELERIS_ARMS = ("blob", "tmpl", "dpgen", "dprt")
BLOB_VARIANTS = {"blob_now": {}, "blob_lc": dict(learned_confirm=True)}   # C-blob again under another label: the
#                                                    defaults of the code run, and with the learned confirmation (the
#                                                    Pick preset "Crowded micrographs (learned confirmation)")
TMPL_VARIANTS = {"tmpl_ref": {}, "tmpl_a5": dict(angle_step=5.0), "tmpl_a3": dict(angle_step=3.0), "tmpl_c": dict(template_ctf=True),
                 "tmpl_c_a3": dict(template_ctf=True, angle_step=3.0),
                 "tmpl_cf": dict(template_ctf=True)}      # tmpl_cf: template_ctf with the |CTF| applied after the rotations   # template pick candidates


def root(*a):
    return os.path.join(pb.ROOT, *a)


def rdir(st, *a):
    d = root("results", st)
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, *a)


def save(path, rec):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(rec, f, indent=1, default=float)
    os.replace(tmp, path)


def load(path, default=None):
    return json.load(open(path)) if os.path.exists(path) else default


# ------------------------------------------------------------------------------------------------ project
def halves(s):
    st = s.stems()
    return st[0::2], st[1::2]                     # even (first look), odd (scored): the panel's test half


def setup(s):
    from celeris import preprocess as pp
    from celeris.project import Project
    r = root("projects", s.name)
    os.makedirs(r, exist_ok=True)
    p = Project(r)
    jt = p.jobs()
    if len(jt) and (jt.type == "MotionCtf").sum() >= 2:
        return p
    imp = p.import_movies([os.path.abspath(x) for x in s.mics.path], label="bench", fingerprint="path")
    p.set_status(imp, "finished", dict(movies=len(s.mics)))
    with p._db() as c:
        ids = {os.path.abspath(path): i for i, path in c.execute("SELECT id, path FROM movies")}
    apix = float(s.mics.apix.iloc[0])
    for name, stems in zip(("even", "odd"), halves(s)):
        rows = s.mics[s.mics.stem.isin(stems)]
        mc = p.new_job("MotionCtf", dict(imported=True, kv=s.meta["kv"], cs_mm=s.meta["cs_mm"], amp_contrast=s.meta["q0"],
                                         apix=apix, bin=1.0, figures="none", dose_total=0, ctf="fit"), [imp], name)
        vals = [(ids[os.path.abspath(r.path)], os.path.abspath(r.path), apix, (int(r.ny), int(r.nx)),
                 pp.CTFFit(float(r.du), float(r.dv), float(r.ang), 5.0, 0.0, {}), {}) for r in rows.itertuples()]
        p.add_micrographs(mc, vals)
        p.set_status(mc, "finished", dict(micrographs=len(vals)))
    print(s.name, "project", r, len(s.mics), "micrographs", flush=True)
    return p


def project(s):
    from celeris.project import Project
    return Project(root("projects", s.name))


def mc_of(p, half):
    jt = p.jobs()
    return p.job(int(jt[(jt.type == "MotionCtf") & (jt.label == half)].id.iloc[0]))


def by_label(p, label, typ=None):
    jt = p.jobs()
    if not len(jt):
        return None
    k = jt[(jt.label == label) & (jt.status == "finished") & ((jt.type == typ) if typ else True)]
    return p.job(int(k.id.iloc[-1])) if len(k) else None


def stem_map(p, mc, s):
    """movie id -> the set's stem (by path)."""
    by = {os.path.abspath(x): st for x, st in zip(s.mics.path, s.mics.stem)}
    m = p.micrographs(mc)
    return {int(i): by.get(os.path.normpath(os.path.join(p.root, x))) for i, x in zip(m.movie_id, m.path)}


# ------------------------------------------------------------------------------------------------ pickers
def picks_rows(p, job, smap, filt=True):
    """stem -> dict(xy_a, score, keep, ok): every candidate of a picks job; ok = passes the picker's own non-score
    filters (local statistics, region map) as recorded, so a threshold alone can move."""
    z = p.table(job, "picks").read()
    prm = job.params
    ok = np.ones(len(z["x_a"]), bool)
    if filt:
        if "local_std" in z:
            ok &= z["local_std"] <= float(prm.get("max_std", 2.0))
        if "local_mean" in z:
            ok &= np.abs(z["local_mean"]) <= float(prm.get("max_mean", 3.0))
        if "region" in z and prm.get("region_filter", True):
            ok &= z["region"] >= float(prm.get("region_min", 0.05))
    rows = {}
    for m in np.unique(z["movie"]):
        k = z["movie"] == m
        st = smap.get(int(m))
        if st is None:
            continue
        rows[st] = dict(xy_a=np.stack([z["x_a"][k], z["y_a"][k]], 1).astype(np.float64), score=z["score"][k],
                        keep=z["keep"][k] > 0, ok=ok[k])
    return rows


def run_pick(s, arm):
    """One picker on the odd micrographs (this process: imports and CUDA start included in its wall time)."""
    from celeris import deeppick as dp, pipeline as pl
    t_proc = float(os.environ.get("H2H_T0") or time.time())
    p = project(s)
    odd, even = mc_of(p, "odd"), mc_of(p, "even")
    d = s.diameter
    out = dict(set=s.name, arm=arm)
    t0 = time.time()
    if arm == "blob" or arm in BLOB_VARIANTS:
        j = pl.pick_job(p, odd, pl.PickSettings(diameter_a=d, dark=bool(s.meta["dark"]), **BLOB_VARIANTS.get(arm, {})),
                        label=arm)
        pl.run(p, [j], log=print)
    elif arm == "tmpl" or arm in TMPL_VARIANTS:
        tf = rdir(s.name, "templates.mrcs")
        if not os.path.exists(tf):
            raise SystemExit(f"{s.name}: no template stack (h2h.py templates {s.name})")
        j = pl.pick_job(p, odd, pl.PickSettings(diameter_a=d, dark=bool(s.meta["dark"]), template_file=tf,
                                                **TMPL_VARIANTS.get(arm, {})), label=arm)
        pl.run(p, [j], log=print)
    elif arm == "dpgen":
        j = dp.deeppick_job(p, odd, None, dp.DeepPickSettings(diameter_a=d, dark=bool(s.meta["dark"])), label="dpgen")
        dp.run_deeppick(p, j, log=print)
    elif arm == "dprt":
        tr = by_label(p, "dprt_train", "DeepPick")
        if tr is None:
            raise SystemExit(f"{s.name}: no retrained network (h2h.py retrain {s.name})")
        j = dp.deeppick_job(p, odd, None, dp.DeepPickSettings(network=tr.id), label="dprt")
        dp.run_deeppick(p, j, log=print)
        out["train"] = load(rdir(s.name, "dprt_train.json"))
    else:
        raise SystemExit(arm)
    j = p.job(j.id)
    out.update(job=j.name, status=j.status, run_s=round(time.time() - t0, 1), process_s=round(time.time() - t_proc, 1),
               micrographs=int(len(p.micrographs(odd))), params={k: v for k, v in j.params.items()
                                                                  if k in ("threshold_auto", "blob_shape", "shape",
                                                                           "start", "loss_used", "model")},
               summary={k: v for k, v in (p.summary_of(j) or {}).items() if isinstance(v, (int, float, str))})
    rows = picks_rows(p, j, stem_map(p, odd, s))
    pb.save_arm(s.name, f"h2h_{arm}", rows, seconds=out["process_s"])
    save(rdir(s.name, f"pick_{arm}.json"), out)
    print(json.dumps({k: v for k, v in out.items() if k != "summary"}, default=float), flush=True)


def retrain(s):
    """DP-rt's even round: DP-gen on the even micrographs -> chain -> the rule's Select -> DeepPick on it (the retrain
    route; its rejected classes are the negatives)."""
    from celeris import deeppick as dp
    p = project(s)
    even = mc_of(p, "even")
    t0 = time.time()
    g = by_label(p, "dpgen_even", "DeepPick")
    if g is None:
        g = dp.deeppick_job(p, even, None, dp.DeepPickSettings(diameter_a=s.diameter, dark=bool(s.meta["dark"])),
                            label="dpgen_even")
        dp.run_deeppick(p, g, log=print)
    t_gen = time.time() - t0
    res = chain_job(s, p, even, p.job(g.id), "dpgen_even", "own", score_half="even")
    sel = p.job(res["select_job"])
    t1 = time.time()
    tr = by_label(p, "dprt_train", "DeepPick")
    if tr is None:
        tr = dp.deeppick_job(p, even, sel, dp.DeepPickSettings(), label="dprt_train")
        dp.run_deeppick(p, tr, log=print)
    tr = p.job(tr.id)
    sm = p.summary_of(tr) or {}
    save(rdir(s.name, "dprt_train.json"), dict(even_general_s=round(t_gen, 1), train_job_s=round(time.time() - t1, 1),
                                               select=res["rule"], selected=res["selected"],
                                               **{k: sm.get(k) for k in ("positives", "negatives", "loss_used", "loss_why",
                                                                         "train_seconds", "threshold", "retrain_of",
                                                                         "expected_estimated")}))


def templates(s):
    """T: the C-blob picks of the even micrographs -> chain -> the rule's classes, the N_TEMPLATES most populated, as
    one .mrcs of class averages (white protein) at the class pixel size."""
    import mrcfile
    import celeris as cel
    from celeris import pipeline as pl
    p = project(s)
    even = mc_of(p, "even")
    j = by_label(p, "blob_even", "Pick")
    if j is None:
        j = pl.pick_job(p, even, pl.PickSettings(diameter_a=s.diameter, dark=bool(s.meta["dark"])), label="blob_even")
        pl.run(p, [j], log=print)
    res = chain_job(s, p, even, p.job(j.id), "blob_even", "own", score_half="even")
    keep = res["rule"]["classes"]
    tab = {int(r["cls"]): int(r["particles"]) for r in res["class_table"]}
    top = sorted(keep, key=lambda c: -tab.get(c, 0))[:N_TEMPLATES]
    imgs, apix, _ = cel.open(p.root).job(res["class2d_job"]).classes()
    t = np.stack([np.asarray(imgs[c - 1], np.float32) for c in top])
    out = rdir(s.name, "templates.mrcs")
    with mrcfile.new(out + ".tmp.mrcs", overwrite=True) as f:
        f.set_data(t)
        f.voxel_size = float(apix)
    os.replace(out + ".tmp.mrcs", out)
    save(rdir(s.name, "templates.json"), dict(classes=top, of_rule=keep, apix=float(apix), box=int(t.shape[-1]),
                                              rule_limit_a=res["rule"]["limit_a"]))
    print(s.name, "templates", top, apix, flush=True)


def external(s, arm, path, a):
    """Another program's picks on the odd micrographs -> arms/<set>/h2h_<arm>.npz (pb.py format)."""
    odd = set(halves(s)[1])
    if path.endswith(".npz"):
        rows = {k: v for k, v in _load_npz(path).items() if k in odd}
        for r in rows.values():
            r["keep"] = np.asarray(r["keep"]) > 0
        sec = float(a.seconds or 0)
    else:
        rows, sec = cs_rows(s, path, a.mics_cs), float(a.seconds or 0)
    for r in rows.values():
        r.setdefault("ok", np.ones(len(r["score"]), bool))
    pb.save_arm(s.name, f"h2h_{arm}", rows, seconds=sec)
    save(rdir(s.name, f"pick_{arm}.json"), dict(set=s.name, arm=arm, process_s=sec, micrographs=len(odd),
                                                source=os.path.basename(path), note=a.note or ""))


def _load_npz(path):
    z = np.load(path, allow_pickle=False)
    out = {}
    cols = [k for k in z.files if k not in ("stems", "stem", "x_a", "y_a", "seconds", "info")]
    for i, st in enumerate(z["stems"]):
        m = z["stem"] == i
        d = {c: z[c][m] for c in cols}
        d["xy_a"] = np.stack([z["x_a"][m], z["y_a"][m]], 1).astype(np.float64)
        out[str(st)] = d
    return out


def cs_rows(s, parts_cs, inspected_cs=""):
    """cryoSPARC picks (location/center_x_frac, center_y_frac, micrograph_shape; pick_stats/ncc_score, power) on the
    set's micrographs (matched by file name: cryoSPARC's uid prefix dropped). Score = NCC; keep = the Inspect Picks
    job's output (by uid) when given, else its opening thresholds (NCC > 0, power within the robust range)."""
    import re
    z = np.load(parts_cs)
    kept_uid = set(np.asarray(np.load(inspected_cs)["uid"]).tolist()) if inspected_cs else None
    path = np.asarray(z["location/micrograph_path"]).astype(str)
    stem_of = {os.path.splitext(os.path.basename(x))[0]: st for x, st in zip(s.mics.path, s.mics.stem)}
    apix = dict(zip(s.mics.stem, s.mics.apix.astype(float)))
    ny_nx = np.asarray(z["location/micrograph_shape"])
    fx, fy = np.asarray(z["location/center_x_frac"], float), np.asarray(z["location/center_y_frac"], float)
    ncc = np.asarray(z["pick_stats/ncc_score"], float)
    pw = np.asarray(z["pick_stats/power"], float)

    def rng(v):                                   # cryoSPARC common.get_robust_range (extend 2)
        lo, hi = np.percentile(v, 1), np.percentile(v, 99)
        mid, r = 0.5 * (lo + hi), hi - lo
        return mid - r, mid + r
    plo, phi = rng(pw)
    keep_all = (ncc > 0) & (pw > plo) & (pw < phi)
    if kept_uid is not None:
        keep_all = np.array([int(u) in kept_uid for u in np.asarray(z["uid"])], bool)
    rows = {}
    for f in np.unique(path):
        b = re.sub(r"^\d{12,}_", "", os.path.splitext(os.path.basename(f))[0])
        st = stem_of.get(b)
        if st is None:
            continue
        k = path == f
        ap = apix[st]
        x = fx[k] * ny_nx[k, 1] * ap
        y = fy[k] * ny_nx[k, 0] * ap
        rows[st] = dict(xy_a=np.stack([x, y], 1), score=ncc[k].astype(np.float32), keep=keep_all[k],
                        power=pw[k].astype(np.float32), ok=(pw[k] >= plo) & (pw[k] <= phi))
    return rows


# ------------------------------------------------------------------------------------------------ chain
def holder(s, p, mc, rows, label, smap):
    """A finished Pick job holding rows (stem -> xy_a, score, keep) as candidates."""
    from celeris import pipeline as pl
    j = by_label(p, label, "Pick")
    if j is not None:
        return j
    j = p.new_job("Pick", dict(diameter_a=s.diameter, micrographs=mc.id, figures="none", threshold=None,
                               dark=bool(s.meta["dark"]), min_dist_frac=0.5), [mc], label)
    inv = {st: m for m, st in smap.items()}
    for st, r in rows.items():
        if st not in inv:
            continue
        n = len(r["score"])
        p.add_picks(j, int(inv[st]), dict(xy_a=r["xy_a"], score=np.asarray(r["score"], np.float32),
                                          local_std=np.zeros(n, np.float32), local_mean=np.zeros(n, np.float32),
                                          inside=np.ones(n, np.float32)), np.asarray(r["keep"], bool), 0.0)
    p.table(j, "picks").close()
    pl.finish(p, j)
    return p.job(j.id)


def operating(s, rows, op, stems):
    """rows with keep set for the operating point: own (as the picker kept them) or 2x (best-scored candidates
    passing the picker's non-score filters, pooled, cut at TWO_X x the reference count)."""
    if op == "own":
        return rows
    n = int(TWO_X * sum(len(s.truth.get(st, ())) for st in stems))
    sc = np.concatenate([np.where(rows[st]["ok"], rows[st]["score"], -np.inf) for st in stems if st in rows])
    sc = sc[np.isfinite(sc)]
    th = np.sort(sc)[::-1][min(n, len(sc)) - 1] if len(sc) else np.inf
    out = {}
    for st, r in rows.items():
        k = r["ok"] & (r["score"] >= th)
        out[st] = dict(r, keep=k)
    return out


def chain(s, arm, op, seed=0):
    """seed > 0: the same picks through a Class2D started from another seed (labels and record carry _s<seed>)."""
    if seed:
        from celeris import jobs as _jobs
        base = _jobs.class2d_params
        from celeris import jobs_class2d, jobs_initial  # (split: patched where used)
        _jobs.class2d_params = jobs_class2d.class2d_params = \
            jobs_initial.class2d_params = lambda *x, **k: dict(base(*x, **k), seed=int(seed))
    sfx = f"_s{seed}" if seed else ""
    p = project(s)
    odd = mc_of(p, "odd")
    smap = stem_map(p, odd, s)
    rows = _load_npz(pb.arm_path(s.name, f"h2h_{arm}"))
    for r in rows.values():
        r.setdefault("ok", np.ones(len(r["score"]), bool))
        r["ok"] = np.asarray(r["ok"]) > 0
        r["keep"] = np.asarray(r["keep"]) > 0
    rows = operating(s, rows, op, halves(s)[1])
    j = holder(s, p, odd, rows, f"{arm}_{op}", smap)
    res = chain_job(s, p, odd, j, f"{arm}_{op}{sfx}", op)
    res["before"] = before_2d(s, rows, halves(s)[1])
    res["class2d_seed"] = int(seed)
    save(rdir(s.name, f"chain_{arm}_{op}{sfx}.json"), res)
    print(json.dumps({k: res[k] for k in ("set", "label", "picks", "classes_nonempty", "rule", "before", "after")},
                     default=float), flush=True)


def before_2d(s, rows, stems):
    r = s.diameter * 0.25
    n_truth = tp = n = 0
    for st in stems:
        ref = s.truth.get(st, np.zeros((0, 2)))
        n_truth += len(ref)
        x = rows.get(st)
        if x is None:
            continue
        k = np.asarray(x["keep"], bool)
        o = np.argsort(-np.asarray(x["score"])[k], kind="stable")
        tp += int(pb.match_ranked(np.asarray(x["xy_a"])[k][o], ref, r).sum())
        n += int(k.sum())
    return dict(picks=n, recall=round(tp / max(n_truth, 1), 4), precision=round(tp / max(n, 1), 4),
                per_micrograph=round(n / max(len(stems), 1), 1), n_truth=n_truth)


def chain_job(s, p, mc, picks, label, op, score_half="odd"):
    """picks -> Extract -> Class2D K -> the rule (and the oracle, the after-2D curve) -> a dict."""
    from celeris import jobs, pipeline as pl
    from celeris.project import class_table
    stems = halves(s)[0 if score_half == "even" else 1]
    apix = float(s.mics.apix.iloc[0])
    want = max(1.5 * s.diameter * 1.3, s.diameter + 120)
    raw = pl.pk.suggest_box(want, apix) if want / apix <= max(pl.pk.NICE) else max(pl.pk.NICE)   # Extract's largest box
    box = min(pl.pk.suggest_box(raw * apix / EXTRACT_APIX, 1.0), raw)
    t0 = time.time()
    ej = by_label(p, f"{label}_extract", "Extract")
    if ej is None:
        ej = pl.extract_job(p, picks, pl.ExtractSettings(particle_a=1.3 * s.diameter, raw_box=raw, box_px=box,
                                                         dtype="float16"), label=f"{label}_extract")
        pl.run(p, [ej], log=print)
        ej = p.job(ej.id)
    t_ex = time.time() - t0
    cj = by_label(p, f"{label}_class2d", "Class2D")
    t1 = time.time()
    if cj is None:
        cj = jobs.class2d_job(p, ej, jobs.Class2DSettings(n_classes=K, gpus="auto"), label=f"{label}_class2d")
        jobs.run_class2d(p, cj, log=print)
        cj = p.job(cj.id)
    t_c2 = time.time() - t1
    sm = p.summary_of(cj) or {}
    tab = sm.get("table") or class_table(sm)
    tot = sum(float(r.get("particles") or 0) for r in tab) or 1.0
    keep, lim = [], SELECT_STEPS[0]
    for lim in SELECT_STEPS:
        keep = [int(r["cls"]) for r in tab if r.get("res_a") is not None and float(r["res_a"]) <= lim
                and float(r.get("particles") or 0) / tot >= MIN_SHARE]
        if len(keep) >= MIN_CLASSES:
            break
    sj = by_label(p, f"{label}_rule", "Select")
    if sj is None and keep:
        sj = jobs.select_classes(p, cj, keep, label=f"{label}_rule")
    # every extracted particle against the reference
    smap = stem_map(p, mc, s)
    ext = p.table(ej, "particles").read(["uid", "x_a", "y_a"])
    c2 = p.table(cj, "particles").read(["uid", "cls"])
    on = np.zeros(len(ext["uid"]), bool)
    n_truth = 0
    for m, st in smap.items():
        if st not in stems:
            continue
        ref = s.truth.get(st, np.zeros((0, 2)))
        n_truth += len(ref)
        k = np.nonzero(ext["movie"] == int(m))[0]
        if len(k):
            on[k] = pb.match_ranked(np.stack([ext["x_a"][k], ext["y_a"][k]], 1), ref, 0.25 * s.diameter)
    byuid = {int(u): i for i, u in enumerate(ext["uid"].tolist())}
    rr = np.array([byuid[int(u)] for u in c2["uid"]], int)
    hit, cls = on[rr], np.asarray(c2["cls"]).astype(int)
    per = {int(r["cls"]): dict(particles=int(r.get("particles") or 0), res_a=r.get("res_a")) for r in tab}
    for c in per:
        m = cls == c - 1
        per[c]["on_ref"] = int(hit[m].sum())
    sel = np.isin(cls, np.asarray(keep, int) - 1)
    oracle = [c for c, v in per.items() if v["particles"] and v["on_ref"] / v["particles"] >= 0.5]
    osel = np.isin(cls, np.asarray(oracle, int) - 1)
    order = sorted(per, key=lambda c: (per[c]["res_a"] if per[c]["res_a"] is not None else 1e9, -per[c]["particles"]))
    curve, tp, n = [], 0, 0
    for c in order:
        tp += per[c]["on_ref"]
        n += per[c]["particles"]
        curve.append((c, round(tp / max(n_truth, 1), 4), round(tp / max(n, 1), 4)))
    return dict(set=s.name, label=label, op=op, picks=int(len(ext["uid"])), extract_s=round(t_ex, 1),
                class2d_s=round(t_c2, 1), classes_nonempty=int(len(np.unique(cls))), class_table=tab,
                class2d_job=cj.id, select_job=(sj.id if sj is not None else None), per_class=per,
                rule=dict(limit_a=lim, classes=keep),
                selected=int(sel.sum()),
                after=dict(recall=round(float(hit[sel].sum()) / max(n_truth, 1), 4),
                           precision=round(float(hit[sel].sum()) / max(int(sel.sum()), 1), 4)),
                oracle=dict(classes=len(oracle), recall=round(float(hit[osel].sum()) / max(n_truth, 1), 4),
                            precision=round(float(hit[osel].sum()) / max(int(osel.sum()), 1), 4)),
                extracted=dict(recall=round(float(hit.sum()) / max(n_truth, 1), 4),
                               precision=round(float(hit.mean()) if len(hit) else 0.0, 4)),
                curve=curve, n_truth=n_truth, box=dict(raw=raw, out=box))


# ------------------------------------------------------------------------------------------------ report
def pick_curve(s, arm, stems):
    rows = _load_npz(pb.arm_path(s.name, f"h2h_{arm}"))
    for r in rows.values():
        r["keep"] = np.asarray(r["keep"]) > 0
    sc = pb.score_arm(rows, s.truth, stems, s.diameter)
    r_ = 0.25 * s.diameter
    allsc, allhit, n_truth = [], [], 0
    for st in stems:
        ref = s.truth.get(st, np.zeros((0, 2)))
        n_truth += len(ref)
        x = rows.get(st)
        if x is None or not len(x["score"]):
            continue
        o = np.argsort(-x["score"], kind="stable")
        allsc.append(x["score"][o])
        allhit.append(pb.match_ranked(x["xy_a"][o], ref, r_))
    out = dict(ap=sc.get("ap"), candidates=sc.get("candidates"), r1=sc.get("r1"), r15=sc.get("r15"))
    if allsc:
        sc_, h = np.concatenate(allsc), np.concatenate(allhit)
        o = np.argsort(-sc_, kind="stable")
        tp = np.cumsum(h[o])
        prec = tp / np.arange(1, len(tp) + 1)
        rec = tp / max(n_truth, 1)
        out["r_at_p"] = {f"{p:g}": round(float(rec[prec >= p].max()) if (prec >= p).any() else 0.0, 4) for p in P_LEVELS}
        idx = np.unique(np.linspace(0, len(tp) - 1, 60).astype(int))
        out["curve"] = [(round(float(rec[i]), 4), round(float(prec[i]), 4)) for i in idx]
    return out


def r_at(curve, p):
    """Largest recall at precision >= p on an after-2D curve [(cls, recall, precision)]."""
    v = [r for _, r, q in curve if q >= p]
    return round(max(v), 4) if v else 0.0


def report(a):
    import glob
    cases = load(root("private", "cases.json"), {})
    sets = sorted(d for d in os.listdir(root("results")) if os.path.isdir(root("results", d)))
    rec = dict(protocol="records/benchmarks/picking-vs-cryosparc.md", commit=os.environ.get("CELERIS_COMMIT", ""),
               match_radius_frac=0.25, k=K, select_steps=SELECT_STEPS, min_share=MIN_SHARE, two_x=TWO_X, cases=[])
    lines = []
    for st in sets:
        if st not in cases:
            continue
        s = pb.BenchSet(st)
        odd = halves(s)[1]
        c = dict(case=cases[st]["case"], role=cases[st]["role"], diameter_a=s.diameter, micrographs_scored=len(odd),
                 n_truth=sum(len(s.truth.get(x, ())) for x in odd), arms={})
        for f in sorted(glob.glob(rdir(st, "pick_*.json"))):
            arm = os.path.basename(f)[5:-5]
            pk = load(f)
            ent = dict(pick=dict(process_s=pk.get("process_s"), run_s=pk.get("run_s"),
                                 s_per_micrograph=round(float(pk.get("process_s") or 0) / max(len(odd), 1), 3),
                                 train=pk.get("train"), params=pk.get("params")),
                       pick_level=pick_curve(s, arm, odd))
            for op in ("own", "2x"):
                ch = load(rdir(st, f"chain_{arm}_{op}.json"))
                if ch:
                    ent[op] = dict(before=ch["before"], after=ch["after"], oracle=ch["oracle"], rule=ch["rule"],
                                   picks_extracted=ch["picks"], selected=ch["selected"],
                                   classes_nonempty=ch["classes_nonempty"], extract_s=ch["extract_s"],
                                   class2d_s=ch["class2d_s"], curve=[(r, q) for _, r, q in ch["curve"]],
                                   r_at_p={f"{p:g}": r_at(ch["curve"], p) for p in P_LEVELS})
            c["arms"][arm] = ent
        for ref in ("csblob", "cstmpl"):                       # recall at the cryoSPARC arms' rule precision
            for op in ("own", "2x"):
                rp = (c["arms"].get(ref, {}).get(op) or {}).get("after", {}).get("precision")
                if rp is None:
                    continue
                for arm, ent in c["arms"].items():
                    ch = load(rdir(st, f"chain_{arm}_{op}.json"))
                    if ch and op in ent:
                        ent[op][f"r_at_{ref}_precision"] = r_at(ch["curve"], rp)
        rec["cases"].append(c)
        lines.append(f"\n{c['case']} ({c['role']}, d {s.diameter:g} A, {len(odd)} micrographs, {c['n_truth']} reference)")
        lines.append("| arm | op | picks / mic | recall before | recall after | precision after | rule classes (limit) | "
                     "oracle R / P | after-2D R at P .5 / .6 / .7 / .8 | pick AP | s / mic |")
        lines.append("|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        for arm, ent in c["arms"].items():
            for op in ("own", "2x"):
                e = ent.get(op)
                if not e:
                    continue
                lines.append(f"| {arm} | {op} | {e['before']['per_micrograph']} | {e['before']['recall']:.3f} | "
                             f"{e['after']['recall']:.3f} | {e['after']['precision']:.3f} | "
                             f"{len(e['rule']['classes'])} ({e['rule']['limit_a']:g}) | "
                             f"{e['oracle']['recall']:.3f} / {e['oracle']['precision']:.3f} | "
                             f"{' / '.join(f'{v:.2f}' for v in e['r_at_p'].values())} | "
                             f"{ent['pick_level'].get('ap')} | {ent['pick']['s_per_micrograph']} |")
    from public_record import leftovers
    bad = leftovers(rec)
    if bad:
        print("path-like strings in the record:", bad[:10])
    if a.out:
        save(a.out, rec)
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ cryoSPARC
def gpu_idle(index, poll: float = 20.0) -> tuple:
    """Wait until one of the GPUs `index` ("3" or "0,2,3", nvidia-smi order) runs no compute process:
    (that GPU, seconds waited)."""
    t0 = time.time()
    want = [x.strip() for x in str(index).split(",")]
    while True:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], capture_output=True,
                           text=True).stdout
        uu = dict(ln.split(", ") for ln in q.strip().splitlines())
        apps = subprocess.run(["nvidia-smi", "--query-compute-apps=gpu_uuid", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.split()
        for g in want:
            if uu.get(g) not in apps:
                return int(g), round(time.time() - t0, 1)
        time.sleep(poll)


def cryosparc(s, a):
    """cryoSPARC's picker on the odd micrographs (cryosparc-tools; needs a saved login: python -m cryosparc.tools
    login): its own project / workspace, Import Micrographs -> Patch CTF -> Blob or Template Picker (Import Templates
    from T) -> Inspect Picks with its opening thresholds (auto_thresholds); the picks written as a .cs for `external`."""
    from cryosparc.tools import CryoSPARC
    c = CryoSPARC(a.master)
    recf = rdir(s.name, "cs_run.json")
    rec = load(recf, dict(jobs={}))
    pf = root("private", "cs_project.json")
    pj = load(pf)
    if pj is None:
        P = c.api.projects.create(title=a.title, description="Celeris picking head to head (scripts/picking/h2h.py)",
                                  parent_dir=a.project_dir).uid
        save(pf, dict(uid=P))
    else:
        P = pj["uid"]
    W = next((w.uid for w in c.find_workspaces(P) if w.model.title == s.name), None) or c.create_workspace(P, s.name).uid
    odd_dir = root("cs_mics", s.name)
    os.makedirs(odd_dir, exist_ok=True)
    for st in halves(s)[1]:
        src = s.mics[s.mics.stem == st].path.iloc[0]
        dst = os.path.join(odd_dir, os.path.basename(src))
        if not os.path.lexists(dst):
            os.symlink(os.path.abspath(src), dst)

    def run(key, typ, conn=None, params=None, gpu=True):
        r = rec["jobs"].get(key)
        if r and r.get("status") == "completed":
            return c.find_job(P, r["uid"])
        g_, waited = gpu_idle(a.gpu) if gpu else (None, 0)   # no other process on the job's GPU when it starts
        j = c.create_job(P, W, typ, connections=conn or {}, params=params or {}, title=f"{s.name} {key}")
        rec["jobs"][key] = r = dict(uid=j.uid, type=typ, params=params or {}, gpu_wait_s=waited, gpu=g_)
        save(recf, rec)
        if typ == "inspect_picks_v2":                # interactive type: no lane or host (it runs on the master)
            j.queue()
        else:
            j.queue(hostname=a.hostname, gpus=[g_]) if gpu else j.queue(hostname=a.hostname)
        st_ = j.wait_for_done()
        m = c.find_job(P, j.uid).model
        r.update(status=str(st_), seconds=(m.completed_at - m.started_at).total_seconds()
                 if m.completed_at and m.started_at else None)
        save(recf, rec)
        if str(st_) != "completed":
            raise RuntimeError(f"{key} {j.uid} {st_}")
        return j
    ext = os.path.splitext(s.mics.path.iloc[0])[1]
    ji = run("import", "import_micrographs", params=dict(blob_paths=os.path.join(odd_dir, "*" + ext),
                                                         psize_A=float(s.mics.apix.iloc[0]), accel_kv=float(s.meta["kv"]),
                                                         cs_mm=float(s.meta["cs_mm"]), total_dose_e_per_A2=1.0), gpu=False)
    jc = run("ctf", "patch_ctf_estimation_multi", {"exposures": (ji.uid, "imported_micrographs")},
             dict(amp_contrast=float(s.meta["q0"])))
    d = s.diameter
    if a.mode == "blob":
        jp = run("blob", "blob_picker_gpu", {"micrographs": (jc.uid, "exposures")},
                 dict(diameter=round(0.8 * d), diameter_max=round(1.2 * d)))
    else:
        tj = load(rdir(s.name, "templates.json"))
        jt = run("templates_import", "import_templates",
                 params=dict(blob_path=rdir(s.name, "templates.mrcs"), psize_A=float(tj["apix"])), gpu=False)
        jp = run("tmpl", "template_picker_gpu", {"micrographs": (jc.uid, "exposures"),
                                                 "templates": (jt.uid, "imported_templates")}, dict(diameter=d))
    key = f"inspect_{a.mode}"
    jx = run(key, "inspect_picks_v2", {"micrographs": (jp.uid, "micrographs"), "particles": (jp.uid, "particles")},
             dict(ncc_score_thresh=0.0), gpu=False)   # a threshold given = non-interactive
    parts = jp.load_output("particles")                 # every candidate the picker wrote (curve, 2x)
    parts.save(rdir(s.name, f"cs_{a.mode}_particles.cs"))
    kept = jx.load_output("particles")                   # Inspect Picks at its opening thresholds (own)
    kept.save(rdir(s.name, f"cs_{a.mode}_inspected.cs"))
    rec[f"{a.mode}_picks"] = len(parts)
    rec[f"{a.mode}_seconds"] = rec["jobs"][a.mode]["seconds"]
    rec[f"{a.mode}_inspected"] = len(kept)
    save(recf, rec)
    print(f"next: h2h.py external {s.name} cs{a.mode} {rdir(s.name, f'cs_{a.mode}_particles.cs')} "
          f"--mics-cs {rdir(s.name, f'cs_{a.mode}_inspected.cs')} --seconds {rec[f'{a.mode}_seconds']}")
    print(s.name, a.mode, len(parts), "picks", rec[f"{a.mode}_seconds"], "s", flush=True)


# ------------------------------------------------------------------------------------------------ DeepPick vs Topaz, 3D
# records/benchmarks/picking-vs-topaz-3d.md. Private per-case values (symmetry, model / map files) come from
# private/cases.json: {"<set>": {"case", "role", "sym", "band": [lo, hi], "model": file, "start_map": file}}.
TOPAZ_PIX = 5.28                         # the tutorial's working pixel (EMPIAR-10025 at 0.66 A/px, -s 8)
BUDGETS, SEEDS = (200, 1000), (0, 1, 2)


def private(st):
    return load(root("private", "cases.json"), {}).get(st, {})


def labels(s, n, seed):
    """n reference particles of the even micrographs, a random draw: stem -> (k, 2) A."""
    even = halves(s)[0]
    rows = [(st, i) for st in even for i in range(len(s.truth.get(st, ())))]
    pick = np.random.default_rng(seed).choice(len(rows), min(n, len(rows)), replace=False)
    out = {}
    for k in sorted(pick):
        st, i = rows[k]
        out.setdefault(st, []).append(s.truth[st][i])
    return {st: np.asarray(v, np.float64) for st, v in out.items()}


def topaz_arm(s, n, seed):
    """Topaz by the quick-start tutorial: preprocess -s S, train -n N (defaults otherwise), epoch-10 model, extract -r R
    -x S on the odd micrographs (default threshold -6); own point = score >= 0."""
    import glob
    import pandas as pd
    tb = os.environ.get("TOPAZ_BIN", root("env_topaz", "bin", "topaz"))
    apix = float(s.mics.apix.iloc[0])
    S = max(1, int(round(TOPAZ_PIX / apix)))
    R = int(round(0.5 * s.diameter / (apix * S)))
    base = root("topaz3d", s.name)
    pre, ln = os.path.join(base, "pre"), os.path.join(base, "links")
    os.makedirs(pre, exist_ok=True)
    os.makedirs(ln, exist_ok=True)
    even, odd = halves(s)
    import fcntl
    lockf = open(os.path.join(base, "pre.lock"), "w")
    fcntl.flock(lockf, fcntl.LOCK_EX)                 # one preprocess per set; others wait for it
    rec = load(os.path.join(base, "pre.json"), {})
    if not rec:
        for r in s.mics.itertuples():
            q = f"{ln}/{r.stem}.mrc"
            if not os.path.lexists(q):
                os.symlink(r.path, q)
        t0 = time.time()
        subprocess.run([tb, "preprocess", "-s", str(S), "-d", "0", "-o", pre + "/"] + sorted(glob.glob(f"{ln}/*.mrc")),
                       check=True, stdout=subprocess.DEVNULL)
        rec = dict(S=S, R=R, seconds=round(time.time() - t0, 1), micrographs=len(s.mics))
        save(os.path.join(base, "pre.json"), rec)
    fcntl.flock(lockf, fcntl.LOCK_UN)
    tag = f"topaz_{n}_{seed}"
    wd = os.path.join(base, tag)
    os.makedirs(wd, exist_ok=True)
    lab = labels(s, n, seed)
    tg = pd.DataFrame([(st, int(round(x / (apix * S))), int(round(y / (apix * S)))) for st, xy in lab.items()
                       for x, y in xy], columns=["image_name", "x_coord", "y_coord"])
    tg.to_csv(f"{wd}/targets.txt", sep="\t", index=False)
    pd.DataFrame(dict(image_name=even, path=[f"{pre}/{st}.mrc" for st in even])).to_csv(f"{wd}/images.txt", sep="\t",
                                                                                         index=False)
    n_exp = int(round(np.mean([len(s.truth.get(st, ())) for st in even])))
    t0 = time.time()
    if not os.path.exists(f"{wd}/model_epoch10.sav"):
        subprocess.run([tb, "train", "-n", str(n_exp), "--num-workers", "8", "-d", "0", "--train-images",
                        f"{wd}/images.txt", "--train-targets", f"{wd}/targets.txt", "--save-prefix", f"{wd}/model",
                        "-o", f"{wd}/training.txt"], check=True, stdout=subprocess.DEVNULL)
    t_train = time.time() - t0
    t1 = time.time()
    subprocess.run([tb, "extract", "-r", str(R), "-x", str(S), "-d", "0", "-m", f"{wd}/model_epoch10.sav", "-o",
                    f"{wd}/picks.txt"] + [f"{pre}/{st}.mrc" for st in odd], check=True, stdout=subprocess.DEVNULL)
    t_ext = time.time() - t1
    t = pd.read_csv(f"{wd}/picks.txt", sep="\t")
    rows = {}
    for st, g in t.groupby("image_name"):
        xy = g[["x_coord", "y_coord"]].to_numpy(np.float64) * apix
        sc = g["score"].to_numpy(np.float32)
        rows[str(st)] = dict(xy_a=xy, score=sc, keep=sc >= 0, ok=np.ones(len(sc), bool))
    pb.save_arm(s.name, f"h3d_{tag}", rows)
    pre_s = float(rec.get("seconds") or 0) / max(int(rec.get("micrographs") or 1), 1)
    out = dict(set=s.name, arm=tag, program="topaz", n=n, seed=seed, labels=int(sum(map(len, lab.values()))),
               n_expected=n_exp, S=S, R=R, train_s=round(t_train, 1), extract_s=round(t_ext, 1),
               preprocess_s_per_mic=round(pre_s, 3),
               pick_s_per_mic=round(t_ext / max(len(odd), 1) + pre_s, 3), micrographs=len(odd),
               gpu=os.environ.get("GPU_NAME", ""))
    save(rdir(s.name, f"pick3d_{tag}.json"), out)
    print(json.dumps(out), flush=True)


def deeppick_arm(s, n, seed):
    """DeepPick on defaults with the labels as positives (a Pick job of them on the even micrographs), then a DeepPick
    on the odd micrographs with that network."""
    from celeris import deeppick as dp, pipeline as pl
    p = project(s)
    even, odd = mc_of(p, "even"), mc_of(p, "odd")
    tag = f"dp_{n}_{seed}"
    lab = labels(s, n, seed)
    hj = by_label(p, f"lab_{n}_{seed}", "Pick")
    if hj is None:
        smap = stem_map(p, even, s)
        inv = {st: m for m, st in smap.items()}
        hj = p.new_job("Pick", dict(diameter_a=s.diameter, micrographs=even.id, figures="none", threshold=0.5,
                                    dark=bool(s.meta["dark"])), [even], f"lab_{n}_{seed}")
        for st, xy in lab.items():
            k = len(xy)
            p.add_picks(hj, int(inv[st]), dict(xy_a=xy, score=np.ones(k, np.float32), local_std=np.zeros(k, np.float32),
                                               local_mean=np.zeros(k, np.float32), inside=np.ones(k, np.float32)),
                        np.ones(k, bool), 0.5)
        p.table(hj, "picks").close()
        pl.finish(p, hj)
        hj = p.job(hj.id)
    t0 = time.time()
    tr = by_label(p, f"{tag}_train", "DeepPick")
    if tr is None:
        tr = dp.deeppick_job(p, even, hj, dp.DeepPickSettings(), label=f"{tag}_train")
        dp.run_deeppick(p, tr, log=print)
        tr = p.job(tr.id)
    t_train = time.time() - t0
    t1 = time.time()
    j = dp.deeppick_job(p, odd, None, dp.DeepPickSettings(network=tr.id), label=tag)
    dp.run_deeppick(p, j, log=print)
    t_pick = time.time() - t1
    j = p.job(j.id)
    rows = picks_rows(p, j, stem_map(p, odd, s))
    pb.save_arm(s.name, f"h3d_{tag}", rows)
    sm = p.summary_of(tr) or {}
    out = dict(set=s.name, arm=tag, program="deeppick", n=n, seed=seed, labels=int(sum(map(len, lab.values()))),
               train_s=round(t_train, 1), pick_s=round(t_pick, 1),
               pick_s_per_mic=round(t_pick / max(len(halves(s)[1]), 1), 3), micrographs=len(halves(s)[1]),
               threshold=j.params.get("threshold_auto"), gpu=os.environ.get("GPU_NAME", ""),
               **{k: sm.get(k) for k in ("loss_used", "loss_why", "expected_estimated", "train_seconds", "positives")})
    save(rdir(s.name, f"pick3d_{tag}.json"), out)
    print(json.dumps(out, default=str), flush=True)


def setup_odd(s, r):
    """A project of the odd micrographs only (downstream on the cluster)."""
    from celeris import preprocess as pp
    from celeris.project import Project
    os.makedirs(r, exist_ok=True)
    p = Project(r)
    if len(p.jobs()):
        return p, mc_of(p, "odd")
    rows = s.mics[s.mics.stem.isin(halves(s)[1])]
    imp = p.import_movies([os.path.abspath(x) for x in rows.path], label="bench", fingerprint="path")
    p.set_status(imp, "finished", dict(movies=len(rows)))
    with p._db() as c:
        ids = {os.path.abspath(path): i for i, path in c.execute("SELECT id, path FROM movies")}
    apix = float(rows.apix.iloc[0])
    mc = p.new_job("MotionCtf", dict(imported=True, kv=s.meta["kv"], cs_mm=s.meta["cs_mm"], amp_contrast=s.meta["q0"],
                                     apix=apix, bin=1.0, figures="none", dose_total=0, ctf="fit"), [imp], "odd")
    p.add_micrographs(mc, [(ids[os.path.abspath(r_.path)], os.path.abspath(r_.path), apix, (int(r_.ny), int(r_.nx)),
                            pp.CTFFit(float(r_.du), float(r_.dv), float(r_.ang), 5.0, 0.0, {}), {})
                           for r_ in rows.itertuples()])
    p.set_status(mc, "finished", dict(micrographs=len(rows)))
    return p, p.job(mc.id)


def extract_geometry(s):
    from celeris import picking as pk
    apix = float(s.mics.apix.iloc[0])
    raw = pk.suggest_box(max(1.5 * s.diameter * 1.3, s.diameter + 120), apix)
    out_apix = max(apix, 1.0)
    box = min(pk.suggest_box(raw * apix / out_apix, 1.0), raw)
    return raw, box, raw * apix / box


def start_map(s, emd_file):
    """The deposited map resampled to the extraction box and pixel (Refine3D low-passes it to 30 A itself)."""
    import celeris as cel
    raw, box, ap = extract_geometry(s)
    v, a0 = cel.read_mrc(emd_file, cube=True)
    m, reached = cel.resample(v, a0, ap, box)
    out = rdir(s.name, "start_map.mrc")
    cel.write_mrc(out, m, ap)
    print(s.name, "start map", m.shape, "pixel", round(ap, 4), "reached", round(reached, 4), "from", a0, flush=True)


def down(s, arm, op):
    """One arm downstream (the cluster): odd-micrograph project (node-local) -> holder -> Extract -> Class2D K50 + rule ->
    Refine3D, and Refine3D on every extracted particle; map-model scores of both; -> results/<set>/down_<arm>_<op>.json."""
    from celeris import jobs, pipeline as pl
    import tempfile
    pv = private(s.name)
    t_all = time.time()
    work = tempfile.mkdtemp(prefix=f"h3d_{s.name}_{arm}_{op}_", dir=os.environ.get("TMPDIR") or "/tmp")
    p, odd = setup_odd(s, os.path.join(work, "proj"))
    smap = stem_map(p, odd, s)
    rows = _load_npz(pb.arm_path(s.name, f"h3d_{arm}"))
    for r in rows.values():
        r["ok"] = np.asarray(r.get("ok", np.ones(len(r["score"]), bool))) > 0
        r["keep"] = np.asarray(r["keep"]) > 0
    stems = halves(s)[1]
    if op == "matched":
        n = int(sum(len(s.truth.get(st, ())) for st in stems))
        sc = np.sort(np.concatenate([r["score"][r["ok"]] for r in rows.values()]))[::-1]
        th = sc[min(n, len(sc)) - 1]
        rows = {st: dict(r, keep=r["ok"] & (r["score"] >= th)) for st, r in rows.items()}
    hj = holder(s, p, odd, rows, f"{arm}_{op}", smap)
    raw, box, ap = extract_geometry(s)
    ej = pl.extract_job(p, hj, pl.ExtractSettings(particle_a=1.3 * s.diameter, raw_box=raw, box_px=box, dtype="float16"),
                        label="extract")
    pl.run(p, [ej], log=print)
    ej = p.job(ej.id)
    res = dict(set=s.name, arm=arm, op=op, before=before_2d(s, rows, stems), extract=dict(raw=raw, box=box, apix=ap),
               host=os.uname().nodename.split(".")[0], gpu=os.environ.get("GPU_NAME", ""))
    t0 = time.time()
    cj = jobs.class2d_job(p, ej, jobs.Class2DSettings(n_classes=K, gpus="auto"), label="class2d")
    jobs.run_class2d(p, cj, log=print)
    from celeris.project import class_table
    cj = p.job(cj.id)
    sm = p.summary_of(cj) or {}
    tab = sm.get("table") or class_table(sm)
    tot = sum(float(r.get("particles") or 0) for r in tab) or 1.0
    keep, lim = [], SELECT_STEPS[0]
    for lim in SELECT_STEPS:
        keep = [int(r["cls"]) for r in tab if r.get("res_a") is not None and float(r["res_a"]) <= lim
                and float(r.get("particles") or 0) / tot >= MIN_SHARE]
        if len(keep) >= MIN_CLASSES:
            break
    sel = jobs.select_classes(p, cj, keep, label="rule")
    res["class2d"] = dict(seconds=round(time.time() - t0, 1), limit_a=lim, classes=keep, of=len(tab),
                          selected=int((p.summary_of(sel) or {}).get("particles", 0)))
    res["after_2d"] = after_select(s, p, odd, ej, cj, keep, stems)
    for kind, src in (("with2d", sel), ("no2d", ej)):
        t1 = time.time()
        rs = refine_settings(s)
        rj = jobs.refine3d_job(p, src, None, None, rs, label=f"refine_{kind}")
        out = jobs.run_refine3d(p, rj, log=print)
        rj = p.job(rj.id)
        sm = p.summary_of(rj) or {}
        r_ = dict(seconds=round(time.time() - t1, 1), resolution_a=sm.get("resolution_a"),
                  particles=sm.get("particles_used") or sm.get("particles"),
                  duplicates=sm.get("duplicates_removed") or sm.get("duplicates"))
        try:
            r_.update(map_model(s, p, rj))
        except Exception as e:                       # noqa: BLE001 - recorded
            r_["score_error"] = f"{type(e).__name__}: {e}"
        res[kind] = r_
        print(kind, json.dumps(r_, default=str), flush=True)
    res["seconds"] = round(time.time() - t_all, 1)
    save(rdir(s.name, f"down_{arm}_{op}.json"), res)
    import shutil
    shutil.rmtree(work, ignore_errors=True)


ROUTES = {"R0": {}, "R1": dict(res_start_a=15.0), "R2": dict(diameter_a=190.0),
          "R3": dict(res_start_a=15.0, diameter_a=190.0), "R4": dict(diameter_a=190.0, initial_model=True)}


def refine_settings(s):
    """Refine3D settings of a case: the start map, the stated symmetry, and the case's chosen route (private 'route')."""
    from celeris import jobs
    pv = private(s.name)
    rt = pv.get("route") or {}
    kw = {k: v for k, v in rt.items() if k in ("res_start_a", "diameter_a")}
    start = root("results", s.name, rt.get("start_map") or "start_map.mrc")
    return jobs.Refine3DSettings(sym=pv.get("sym", "C1"), reference_map=start, **kw)


def route(s, name):
    """A candidate refinement route on the reference particles (odd micrographs, extracted as the arms), no 2D."""
    import tempfile
    import celeris as cel
    from celeris import jobs, pipeline as pl
    pv = private(s.name)
    rt = ROUTES[name]
    work = tempfile.mkdtemp(prefix=f"h3d_route_{s.name}_{name}_", dir=os.environ.get("TMPDIR") or "/tmp")
    p, odd = setup_odd(s, os.path.join(work, "proj"))
    smap = stem_map(p, odd, s)
    stems = halves(s)[1]
    rows = {st: dict(xy_a=s.truth[st], score=np.ones(len(s.truth[st]), np.float32), keep=np.ones(len(s.truth[st]), bool))
            for st in stems if st in s.truth}
    hj = holder(s, p, odd, rows, "reference", smap)
    raw, box, ap = extract_geometry(s)
    ej = pl.extract_job(p, hj, pl.ExtractSettings(particle_a=1.3 * s.diameter, raw_box=raw, box_px=box, dtype="float16"),
                        label="extract")
    pl.run(p, [ej], log=print)
    t0 = time.time()
    start = root("results", s.name, "start_map.mrc")
    res = dict(set=s.name, route=name, settings=rt, gpu=os.environ.get("GPU_NAME", ""))
    if rt.get("initial_model"):
        ij = jobs.initial_model_job(p, ej, jobs.InitialModelSettings(sym=pv.get("sym", "C1"),
                                                                     diameter_a=rt.get("diameter_a", 0.0)), label="im")
        jobs.run_initial_model(p, ij, log=print)
        v, a = cel.open(p.root).job(ij.id).map()
        m, _ = cel.resample(v, a, ap, box)
        start = rdir(s.name, "start_map_R4.mrc")
        cel.write_mrc(start, m, ap)
        res["initial_model_s"] = round(time.time() - t0, 1)
    kw = {k: v for k, v in rt.items() if k in ("res_start_a", "diameter_a")}
    rj = jobs.refine3d_job(p, ej, None, None, jobs.Refine3DSettings(sym=pv.get("sym", "C1"), reference_map=start, **kw),
                           label=f"refine_{name}")
    jobs.run_refine3d(p, rj, log=print)
    rj = p.job(rj.id)
    sm = p.summary_of(rj) or {}
    res.update(seconds=round(time.time() - t0, 1), resolution_a=sm.get("resolution_a"),
               particles=sm.get("particles_used") or sm.get("particles"), **map_model(s, p, rj))
    save(rdir(s.name, f"route_{name}.json"), res)
    print(json.dumps(res, default=str), flush=True)
    import shutil
    shutil.rmtree(work, ignore_errors=True)


def after_select(s, p, mc, ej, cj, keep, stems):
    smap = stem_map(p, mc, s)
    ext = p.table(ej, "particles").read(["uid", "x_a", "y_a"])
    c2 = p.table(cj, "particles").read(["uid", "cls"])
    byuid = {int(u): i for i, u in enumerate(ext["uid"].tolist())}
    rr = np.array([byuid[int(u)] for u in c2["uid"]], int)
    sel = np.isin(np.asarray(c2["cls"]).astype(int), np.asarray(keep, int) - 1)
    rows = {}
    for m, st in smap.items():
        k = rr[sel & (ext["movie"][rr] == int(m))]
        rows[st] = dict(xy_a=np.stack([ext["x_a"][k], ext["y_a"][k]], 1), score=np.ones(len(k)), keep=np.ones(len(k), bool))
    return before_2d(s, rows, stems)


def map_model(s, p, rj):
    """Deposited model docked into the half-map average; FSC in the model's mask: 0.5 crossing, the case's band."""
    import celeris as cel
    from celeris import modelval
    from celeris.maputil import fsc_crossing
    from denmod_eval import dock
    pv = private(s.name)
    j = cel.open(p.root).job(rj.id)
    h1, h2, apix = j.half_maps()
    h1, h2 = np.asarray(h1, np.float32), np.asarray(h2, np.float32)
    avg = 0.5 * (h1 + h2)
    try:
        mk = np.asarray(j.mask()[0], np.float32)
    except Exception:                                # noqa: BLE001
        mk = None
    model = modelval.read_model(root("results", s.name, pv["model"]))
    model = modelval.subset(model, ~np.isin(model.resname.astype(str), ("HOH", "WAT", "DOD")))
    notes = []
    md = dock(model, avg, apix, mk, log=lambda *x: notes.append(" ".join(str(y) for y in x)))
    r = modelval.validate(avg, md, apix, h1, h2, q=False, log=lambda *x: None)
    cv = np.asarray(r["curves"]["map_model_masked"], float)
    box_a = h1.shape[0] * apix
    out = dict(mm_fsc05_a=round(box_a / max(float(fsc_crossing(cv, 0.5)), 1e-6), 3), cc_mask=r["summary"].get("cc_model_mask"),
               hand_mirrored="flipped True" in " ".join(notes))
    for lo, hi in [tuple(pv["band"])] + [(12, 7), (8, 5), (5, 4), (4, 3.5), (3.5, 3.0)]:
        k0, k1 = int(np.ceil(box_a / lo)), int(box_a / hi) + 1
        out[f"mm_{lo:g}_{hi:g}"] = round(float(np.nanmean(cv[k0:k1])), 4) if k0 < len(cv) else None
    out["band"] = out[f"mm_{pv['band'][0]:g}_{pv['band'][1]:g}"]
    return out


def report3d(a):
    """Tables, the pre-registered verdict and the record of the DeepPick vs Topaz 3D experiment."""
    cases = load(root("private", "cases.json"), {})
    rec = dict(protocol="picking-vs-topaz-3d", celeris_code="eb3f6fee", cases=[])
    lines = []
    for st in ("cryoppp_10017", "bgal", "cryoppp_10081", "cryoppp_10345c"):
        if st not in cases or not os.path.isdir(root("results", st)):
            continue
        s = pb.BenchSet(st)
        cv = cases[st]
        c = dict(case=cv["case"], role=cv["role"], sym=cv.get("sym"), band_a=cv.get("band"), arms=[])
        for prog, pre in (("deeppick", "dp"), ("topaz", "topaz")):
            for n in BUDGETS:
                for sd in SEEDS:
                    pk = load(rdir(st, f"pick3d_{pre}_{n}_{sd}.json")) or {}
                    if pk and os.path.exists(pb.arm_path(st, f"h3d_{pre}_{n}_{sd}")):
                        rows = _load_npz(pb.arm_path(st, f"h3d_{pre}_{n}_{sd}"))
                        for r in rows.values():
                            r["ok"] = np.asarray(r.get("ok", np.ones(len(r["score"]), bool))) > 0
                            r["keep"] = np.asarray(r["keep"]) > 0
                        odd = halves(s)[1]
                        nref = int(sum(len(s.truth.get(x, ())) for x in odd))
                        sc = np.sort(np.concatenate([r["score"][r["ok"]] for r in rows.values()]))[::-1]
                        th = sc[min(nref, len(sc)) - 1]
                        mrows = {k: dict(r, keep=r["ok"] & (r["score"] >= th)) for k, r in rows.items()}
                        c.setdefault("pick_level", []).append(dict(program=prog, n=n, seed=sd, own=before_2d(s, rows, odd),
                                                                   matched=before_2d(s, mrows, odd),
                                                                   train_s=pk.get("train_s"),
                                                                   pick_s_per_mic=pk.get("pick_s_per_mic")))
                    for op in ("own", "matched"):
                        d = load(rdir(st, f"down_{pre}_{n}_{sd}_{op}.json"))
                        if not d:
                            continue
                        c["arms"].append(dict(program=prog, n=n, seed=sd, op=op, before=d["before"],
                                              after_2d=d.get("after_2d"), class2d=d.get("class2d"),
                                              with2d=d.get("with2d"), no2d=d.get("no2d"), host=d.get("host"),
                                              gpu=d.get("gpu"), down_s=d.get("seconds"),
                                              train_s=pk.get("train_s"), pick_s_per_mic=pk.get("pick_s_per_mic"),
                                              pick_gpu=pk.get("gpu"), n_expected_topaz=pk.get("n_expected"),
                                              deeppick_loss=pk.get("loss_why"), deeppick_expected=pk.get("expected_estimated")))
        verdicts = {}
        for kind in ("with2d", "no2d"):
            def band(x):
                v = (x.get(kind) or {}).get("band")
                return None if v is None else float(v)
            diffs = []
            for prog in ("deeppick", "topaz"):
                for n in BUDGETS:
                    for op in ("own", "matched"):
                        v = [band(x) for x in c["arms"] if (x["program"], x["n"], x["op"]) == (prog, n, op)]
                        v = [x for x in v if x is not None]
                        if len(v) == len(SEEDS):
                            diffs.append(max(v) - min(v))
            spread = max(diffs) if diffs else None
            cells = {}
            for n in BUDGETS:
                for op in ("own", "matched"):
                    m, r = {}, {}
                    for prog in ("deeppick", "topaz"):
                        xs = [x for x in c["arms"] if (x["program"], x["n"], x["op"]) == (prog, n, op)]
                        b = [band(x) for x in xs if band(x) is not None]
                        rr = [float((x.get(kind) or {}).get("resolution_a") or np.nan) for x in xs]
                        m[prog] = float(np.mean(b)) if b else None
                        r[prog] = float(np.nanmean(rr)) if rr else None
                    n_d = [len([x for x in c["arms"] if (x["program"], x["n"], x["op"]) == (p_, n, op)
                                and band(x) is not None]) for p_ in ("deeppick", "topaz")]
                    if None in m.values() or spread is None or min(n_d) < len(SEEDS):
                        cells[f"{n}_{op}"] = dict(band=m, resolution=r, winner="incomplete")
                        continue
                    thr = max(spread, 0.005)
                    w = "tie"
                    for A, B in (("deeppick", "topaz"), ("topaz", "deeppick")):
                        if m[A] - m[B] > thr and not (r[A] - r[B] > 0.05):
                            w = A
                    cells[f"{n}_{op}"] = dict(band={k: round(v, 4) for k, v in m.items()},
                                              resolution={k: round(v, 3) for k, v in r.items()}, winner=w)
            wins = {p_: sum(1 for x in cells.values() if x["winner"] == p_) for p_ in ("deeppick", "topaz")}
            if any(x["winner"] == "incomplete" for x in cells.values()):
                verdict = "incomplete"
            elif wins["deeppick"] >= 3 and wins["topaz"] == 0:
                verdict = "deeppick"
            elif wins["topaz"] >= 3 and wins["deeppick"] == 0:
                verdict = "topaz"
            elif wins["deeppick"] and wins["topaz"]:
                verdict = "mixed"
            else:
                verdict = "tie"
            verdicts[kind] = dict(spread=None if spread is None else round(spread, 4), cells=cells, wins=wins,
                                  verdict=verdict)
        c["verdict"] = verdicts
        rec["cases"].append(c)
        lines.append(f"\n{c['case']} ({c['role']}, {c['sym']}, band {c['band_a']} A); spread with 2D "
                     f"{verdicts['with2d']['spread']}, without {verdicts['no2d']['spread']}; verdict with 2D "
                     f"{verdicts['with2d']['verdict']}, without {verdicts['no2d']['verdict']}")
        lines.append("| program | labels | seed | op | picks | R / P picks | after 2D: particles, R / P | refined | "
                     "res (A) | band | mm FSC 0.5 (A) | no 2D: refined, res, band | train s | pick s/mic |")
        lines.append("|---|--:|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|")
        for x in c["arms"]:
            w, o, b, a2 = x.get("with2d") or {}, x.get("no2d") or {}, x["before"], x.get("after_2d") or {}
            lines.append(f"| {x['program']} | {x['n']} | {x['seed']} | {x['op']} | {b['picks']} | {b['recall']:.3f} / "
                         f"{b['precision']:.3f} | {a2.get('picks')}, {a2.get('recall', 0):.3f} / {a2.get('precision', 0):.3f} | "
                         f"{w.get('particles')} | {w.get('resolution_a')} | {w.get('band')} | {w.get('mm_fsc05_a')} | "
                         f"{o.get('particles')}, {o.get('resolution_a')}, {o.get('band')} | {x['train_s']} | "
                         f"{x['pick_s_per_mic']} |")
    if a.out:
        save(a.out, rec)
    print("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=["setup", "pick", "retrain", "templates", "external", "chain", "report", "cryosparc",
                                     "topaz3d", "dp3d", "startmap", "down", "report3d", "route"])
    ap.add_argument("set", nargs="?", default="")
    ap.add_argument("arm", nargs="?", default="")
    ap.add_argument("extra", nargs="?", default="")
    ap.add_argument("--gpu", default="")
    ap.add_argument("--seed", default="0", help="chain: Class2D seed (0: as before)")
    ap.add_argument("--out", default="")
    ap.add_argument("--seconds", type=float, default=0.0)
    ap.add_argument("--mics-cs", default="")
    ap.add_argument("--note", default="")
    ap.add_argument("--mode", default="blob")
    ap.add_argument("--master", default="http://localhost:61000")
    ap.add_argument("--hostname", default="localhost")
    ap.add_argument("--title", default="Celeris picking head to head")
    ap.add_argument("--project-dir", default="")
    a = ap.parse_args()
    if a.gpu and a.what in ("pick", "retrain", "templates", "chain", "topaz3d", "dp3d", "down", "route") \
            and not os.environ.get("H2H_CHILD"):
        name = subprocess.run(["nvidia-smi", "-i", str(a.gpu), "--query-gpu=name", "--format=csv,noheader"],
                              capture_output=True, text=True).stdout.strip()
        env = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(a.gpu), H2H_CHILD="1",
                   H2H_T0=str(time.time()), GPU_NAME=name)
        sys.exit(subprocess.call([sys.executable, "-u"] + sys.argv, env=env))
    if a.what == "report":
        return report(a)
    if a.what == "report3d":
        return report3d(a)
    s = pb.BenchSet(a.set)
    if a.what == "setup":
        setup(s)
    elif a.what == "pick":
        run_pick(s, a.arm)
    elif a.what == "retrain":
        retrain(s)
    elif a.what == "templates":
        templates(s)
    elif a.what == "external":
        external(s, a.arm, a.extra, a)
    elif a.what == "chain":
        chain(s, a.arm, a.extra, int(a.seed or 0))
    elif a.what == "cryosparc":
        cryosparc(s, a)
    elif a.what == "topaz3d":
        topaz_arm(s, int(a.arm), int(a.extra))
    elif a.what == "dp3d":
        deeppick_arm(s, int(a.arm), int(a.extra))
    elif a.what == "startmap":
        start_map(s, a.arm)
    elif a.what == "down":
        down(s, a.arm, a.extra)
    elif a.what == "route":
        route(s, a.arm)


if __name__ == "__main__":
    main()
