# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What describes a good 2D class: per-class features of finished
Class2D runs - from the classification, the class image, the particles' metadata and the cross-talk between classes -
against the share of each class's particles that match a reference particle; per-feature AUCs, small models
(leave-one-set-out) against autoselect.auto_classes, and the data of a hand-labelling page.

    good2d_eval.py truth-panel PANEL_DIR WORK ID OUT.npz            deposited particles placed on a panel copy (read only)
    good2d_eval.py truth-bench BENCH_SET_DIR PROJECT MC_JOB OUT.npz  a picking-benchmark set's reference (truth.csv)
    good2d_eval.py truth-pool CANDIDATES_CSV OUT.npz                 a pooled-candidates set: candidates with source bit D
    good2d_eval.py collect PROJECT CLASS2D_JOB --truth T.npz --set ID --run RUN --out F.npz [--pair JOB2] [--cut C]
    good2d_eval.py page F.npz [F.npz ...] --out DIR                  128 px PNGs + classes.json (no truth) + truth.json
    good2d_eval.py analyze F.npz [F.npz ...] --json OUT.json         AUCs, models vs auto_classes

Everything is read from the job folders (celeris.tables.ShardedTable, 2d.result.npz): no project is opened, so
archived copies of job folders (holding the result npz and the tables) and live projects are
only read.

Truth (fixed in the record's protocol before any AUC): a particle matches when it lies within d/2 of a reference
particle (one-to-one, greedy by distance, on micrographs with reference particles); a class's rate = matched /
its particles on those micrographs; "good" = rate >= GOOD_FRAC x the particle-weighted 90th percentile of the class
rates of the set's reference run (--cut; scripts/pick_precision.good_cut).
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

GOOD_FRAC = 0.5
EXTRACT_TYPES = ("Extract", "ReExtract", "ImportParticles", "Import")
MC_TYPES = ("MotionCtf", "ImportMicrographs", "Preprocess", "CtfRefit", "CuratedMicrographs")
SIM_EDGE = 0.8                               # sim_deg: share of the other eligible classes this similar or more
MIN_PARTICLES, MIN_FRAC = 20, 0.002          # autoselect's eligibility (classes judged)

# the feature list, fixed with the protocol (name -> group); "_z" = robust z within the run is added in analyze
FEATURES = {
    # classification
    "log_res": "class", "n_share": "class", "conf": "class", "signal_nats": "class", "maxprob_mean": "class",
    "maxprob_median": "class", "post_entropy": "class", "loglik_z": "class", "psi_R1": "class", "psi_R2": "class",
    "offset_med": "class",
    # class image
    "contrast": "image", "edge_r2": "image", "edge_height": "image", "dot": "image", "rp_mid": "image",
    "rp_high": "image", "rp_slope": "image", "centre_off": "image", "gyration": "image", "rot_sym": "image",
    "size_ratio": "image", "size_dev": "image",
    # particles' metadata
    "pick_z": "meta", "noise_ok": "meta", "region": "meta", "local_std_z": "meta", "junk_box": "meta",
    "defocus_z": "meta", "defocus_spread": "meta", "ctf_fit_z": "meta", "ice_z": "meta", "mic_share": "meta",
    "mic_gini": "meta", "fixed_share": "meta",
    # cross-talk
    "post_self": "xtalk", "post_in": "xtalk", "post_partner": "xtalk", "post_hi": "xtalk", "sim_max": "xtalk",
    "sim_hi": "xtalk", "sim_deg": "xtalk", "stability": "xtalk",
}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------------------------------------ reading
def _job_dir(root, job):
    """A job folder by name, number or path."""
    if os.path.isdir(str(job)):
        return str(job)
    if os.path.isdir(os.path.join(root, "jobs", str(job))):
        return os.path.join(root, "jobs", str(job))
    m = sorted(glob.glob(os.path.join(root, "jobs", f"{int(job):03d}_*")))
    if not m:
        raise FileNotFoundError(f"job {job} in {root}")
    return m[0]


def _jj(d):
    with open(os.path.join(d, "job.json")) as f:
        return json.load(f)


def _table(d, name):
    from celeris.tables import ShardedTable
    p = os.path.join(d, name)
    if not os.path.exists(os.path.join(p, "index.json")):
        return None
    t = ShardedTable(p).read()
    return {k: np.asarray(v) for k, v in t.items()}


def _input(root, d, types=None):
    """The first input job folder of job folder d (optionally of one of the types)."""
    for k, name in (_jj(d).get("inputs") or {}).items():
        jd = os.path.join(root, "jobs", name)
        if os.path.isdir(jd) and (types is None or _jj(jd)["type"] in types):
            return jd
    return None


def micrographs(mc_dir):
    """movie_id -> dict(stem, apix, nx, ny, and the MotionCtf csv's per-micrograph values when present): from the job's
    micrographs.npz (a copy keeps one) or the catalog, opened read only."""
    f = os.path.join(mc_dir, "micrographs.npz")
    if os.path.exists(f):
        z = np.load(f, allow_pickle=True)
        rows = zip(z["movie_id"], z["stem"], z["apix"], z["nx"], z["ny"], z["ctf_fit_res"])
    else:
        import sqlite3
        db = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(mc_dir))), "project.db")
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        rows = c.execute("SELECT m.movie_id, v.stem, m.apix, m.nx, m.ny, m.ctf_fit_res FROM micrographs m JOIN movies v "
                         "ON v.id = m.movie_id WHERE m.job_id=?", (int(_jj(mc_dir)["id"]),)).fetchall()
        c.close()
    def num(v):
        try:
            v = float(v)
        except (TypeError, ValueError):                    # (None, or "None" in an old npz)
            return np.nan
        return v if np.isfinite(v) else np.nan
    out = {int(m): dict(stem=str(s), apix=float(a), nx=int(nx), ny=int(ny), ctf_fit_a=num(r))
           for m, s, a, nx, ny, r in rows}
    csv = glob.glob(os.path.join(mc_dir, "data", "j*_micrographs.csv"))
    if csv:
        import pandas as pd
        t = pd.read_csv(csv[0], dtype={"stem": str})
        by = {str(s): r for s, r in zip(t["stem"], t.to_dict("records"))}
        for v in out.values():
            r = by.get(v["stem"])
            if r is not None:
                for k in ("ctf_fit_a", "ice_a", "defocus_a"):
                    if k in r and r[k] == r[k]:
                        v[k] = float(r[k])
    return out


def _mc_of(root, d):
    """The MotionCtf / ImportMicrographs-fit job a picks / extract chain hangs off."""
    seen = 0
    while d is not None and seen < 8:
        if os.path.exists(os.path.join(d, "micrographs.npz")) or _jj(d)["type"] in MC_TYPES:
            return d
        d = _input(root, d)
        seen += 1
    return None


def load_run(root, job):
    """Everything collect needs from one finished Class2D job (read only)."""
    cd = _job_dir(root, job)
    cj = _jj(cd)
    z = np.load(os.path.join(cd, "session", "2d.result.npz"))
    r = {k: z[k] for k in z.files}
    with open(os.path.join(cd, "summary.json")) as f:
        summ = json.load(f)
    ed = _input(root, cd)
    for _ in range(12):                                     # Select -> Class2D -> ... -> the extraction
        if ed is None or _jj(ed)["type"] in EXTRACT_TYPES:
            break
        ed = _input(root, ed)
    assert ed is not None, "no extraction upstream"
    ext = _table(ed, "particles")
    part = _table(cd, "particles")
    assert part is not None and len(part["uid"]) == len(r["labels"]), "Class2D table and result differ"
    assert (np.asarray(part["cls"]) == r["labels"]).all(), "Class2D table order differs from the result's"
    pos = {int(u): i for i, u in enumerate(ext["uid"].tolist())}
    row = np.array([pos.get(int(u), -1) for u in part["uid"]])
    assert (row >= 0).all(), "particles not found in the extraction"
    es = json.load(open(os.path.join(ed, "summary.json")))
    box_a = float(es.get("box_a") or es["box"] * es["apix"])
    pk = _input(root, ed)
    picks = _table(pk, "picks") if pk is not None else None
    mc = _mc_of(root, ed)
    mics = micrographs(mc) if mc else {}
    return dict(cd=cd, job=cj, r=r, summ=summ, ext=ext, row=row, part=part, picks=picks, mics=mics,
                apix_img=box_a / r["images"].shape[-1], box_a=box_a,
                mask_a=float(summ.get("mask_a") or 0) or 0.8 * box_a,
                preserve_rare=bool(cj["params"].get("preserve_rare")), extract=os.path.basename(ed),
                pick=os.path.basename(pk) if pk else None, pick_type=_jj(pk)["type"] if pk else None)


# ------------------------------------------------------------------------------------------------ truth
def match_hits(mv, xy, ref_mv, ref_xy, r):
    """Per point: matched one-to-one (greedy by distance) to a reference point on its micrograph within r; and a mask
    of the points on micrographs with reference points."""
    from scipy.spatial import cKDTree
    hit = np.zeros(len(mv), bool)
    on = np.isin(mv, np.unique(ref_mv))
    for m in np.unique(ref_mv):
        a = np.flatnonzero(mv == m)
        b = ref_xy[ref_mv == m]
        if not len(a) or not len(b):
            continue
        pairs = cKDTree(xy[a]).sparse_distance_matrix(cKDTree(b), r, output_type="ndarray")
        pairs = pairs[np.argsort(pairs["v"], kind="stable")]
        ua, ub = np.zeros(len(a), bool), np.zeros(len(b), bool)
        for i, j in zip(pairs["i"], pairs["j"]):
            if not ua[i] and not ub[j]:
                ua[i] = ub[j] = True
        hit[a[ua]] = True
    return hit, on


def truth_panel(a):
    """Deposited particles placed on a panel copy's micrographs as scripts/pick_precision.Entry does (read only)."""
    import panel_run as pr
    from celeris.empiar import deposited_key
    root = os.path.join(a.work, f"EMPIAR-{a.id}")
    cfg = pr.entry_cfg(os.path.join(a.panel_dir, "panel.json"), a.id, a.panel_dir)
    d = float(cfg["diameter_a"])
    rec = json.load(open(os.path.join(a.work, f"panel_EMPIAR-{a.id}.json")))
    o = rec["orientation"]
    dep, _ = pr.read_deposited(cfg)
    mc = _job_dir(root, 2)
    z = np.load(os.path.join(mc, "micrographs.npz"), allow_pickle=True)
    key2mid = {deposited_key(str(s)): int(m) for s, m in zip(z["stem"], z["movie_id"])}
    wh = {int(m): (float(nx) * float(ap), float(ny) * float(ap)) for m, nx, ny, ap in zip(z["movie_id"], z["nx"],
                                                                                          z["ny"], z["apix"])}
    keys, pts = dep["key"].to_numpy(), dep[["x_a", "y_a"]].to_numpy(np.float64)
    mids = np.array([key2mid.get(k, -1) for k in keys])
    pk = _table(_job_dir(root, 3), "picks")
    kp = np.asarray(pk["keep"], bool)
    rmv, rxy = np.asarray(pk["movie"])[kp], np.stack([pk["x_a"], pk["y_a"]], 1)[kp]
    placed, offs = {}, {}
    for m in sorted(set(mids[mids >= 0].tolist())):
        W, H = wh[m]
        q = pr.apply_map(pts[mids == m] * o["scale"], o["best"], W, H)
        ia, ib, _ = pr.match(q, rxy[rmv == m], d / 4)
        offs[m] = np.median(rxy[rmv == m][ib] - q[ia], 0) if len(ia) >= 10 else None
        placed[m] = q
    allo = [v for v in offs.values() if v is not None]
    g = np.median(np.stack(allo), 0) if allo else np.zeros(2)
    mv = np.concatenate([np.full(len(q), m) for m, q in placed.items()])
    xy = np.concatenate([q + (offs[m] if offs[m] is not None else g) for m, q in placed.items()])
    np.savez(a.out, movie=mv.astype(np.int64), xy=xy, diameter_a=d)
    log(f"{a.id}: {len(mv):,} deposited particles on {len(placed)} micrographs (d {d:g} A)")


def truth_bench(a):
    """A picking-benchmark set (scripts/picking/pb.py layout): truth.csv (stem, x_a, y_a) on a project's MotionCtf."""
    import pandas as pd
    meta = json.load(open(os.path.join(a.set_dir, "meta.json")))
    t = pd.read_csv(os.path.join(a.set_dir, "truth.csv"), dtype={"stem": str})
    s2m = {}
    for j in str(a.mc_job).split(","):                       # (several MotionCtf jobs: the even and odd halves)
        s2m.update({v["stem"]: m for m, v in micrographs(_job_dir(a.project, j)).items()})
    # stems of the benchmark (sets/<name>/mics.csv) can differ from the import's by a suffix / extension
    def find(st):
        if st in s2m:
            return s2m[st]
        for k, m in s2m.items():
            if k.startswith(st) or st.startswith(k):
                return m
        return -1
    mid = np.array([find(s) for s in t["stem"]])
    ok = mid >= 0
    np.savez(a.out, movie=mid[ok].astype(np.int64), xy=t.loc[ok, ["x_a", "y_a"]].to_numpy(np.float64),
             diameter_a=float(meta["diameter_a"]))
    log(f"{os.path.basename(a.set_dir)}: {int(ok.sum()):,} of {len(ok):,} reference particles on "
        f"{len(np.unique(mid[ok]))} micrographs (d {meta['diameter_a']} A)")


def truth_pool(a):
    """Pooled candidates (deposited / curated source bit 1 = D): the D candidates' positions are the reference."""
    import pandas as pd
    c = pd.read_csv(a.candidates)
    d = (c["src"].astype(int) & 1) > 0
    b = json.load(open(os.path.join(os.path.dirname(a.candidates), "build.json")))
    dia = float(b.get("diameter_a") or b.get("diameter") or a.diameter)
    np.savez(a.out, movie=c.loc[d, "movie_id"].to_numpy(np.int64), xy=c.loc[d, ["x_a", "y_a"]].to_numpy(np.float64),
             diameter_a=dia)
    log(f"{int(d.sum()):,} reference candidates of {len(c):,} (d {dia:g} A)")


# ------------------------------------------------------------------------------------------------ image features
# the image features are the shipped module's (celeris/classquality.py): one code path for the record and the
# gallery score
from celeris.classquality import image_features as _image_features, lowpass as _lowpass, polar as _polar  # noqa: E402


def image_features(imgs, apix, d, res=None):
    return _image_features(imgs, apix, d)


def rot_similarity(imgs, apix, d, res_lp=15.0):
    """K x K: the best normalised correlation over in-plane rotations (3 deg) and the mirror, inside the mask, of the
    class images low-passed to max(res_lp, 2 x the pixel)."""
    K = imgs.shape[0]
    lp = max(res_lp, 2.5 * apix)
    P, rows = [], None
    for c in range(K):
        im = _lowpass(np.asarray(imgs[c], np.float64), apix, lp)
        pol, rr = _polar(im, apix, d / 2)
        pol = pol - (pol * rr[:, None]).sum() / (rr.sum() * pol.shape[1])
        nrm = np.sqrt((pol ** 2 * rr[:, None]).sum()) + 1e-30
        P.append(pol / nrm)
        rows = rr
    P = np.stack(P)                                          # K, nr, nt
    w = rows[None, :, None]
    F = np.fft.fft(P, axis=2)
    Fm = np.fft.fft(P[:, :, ::-1], axis=2)                   # mirror: theta -> -theta (up to a shift, searched)
    S = np.zeros((K, K))
    for i in range(K):
        a = (np.conj(F[i])[None] * F * w).sum(1)              # K, nt
        bm = (np.conj(F[i])[None] * Fm * w).sum(1)
        S[i] = np.maximum(np.real(np.fft.ifft(a, axis=1)).max(1), np.real(np.fft.ifft(bm, axis=1)).max(1))
    np.fill_diagonal(S, np.nan)
    return S


# ------------------------------------------------------------------------------------------------ collect
def _rz(v):
    v = np.asarray(v, np.float64)
    ok = np.isfinite(v)
    if ok.sum() < 3:
        return np.full(len(v), np.nan)
    med = np.median(v[ok])
    mad = 1.4826 * np.median(np.abs(v[ok] - med))
    if mad <= 0:
        mad = v[ok].std() + 1e-12
    return (v - med) / mad


def _gini(x):
    x = np.sort(np.asarray(x, np.float64))
    if not len(x) or x.sum() <= 0:
        return np.nan
    n = len(x)
    return float((2 * np.arange(1, n + 1) - n - 1).dot(x) / (n * x.sum()))


def _pos_key(mv, xy):
    return [f"{int(m)}:{x:.0f}:{y:.0f}" for m, (x, y) in zip(mv, np.round(xy).astype(int))]


def collect(a):
    from celeris import autoselect as au
    t0 = time.time()
    R = load_run(a.project, a.job)
    r, ext, row = R["r"], R["ext"], R["row"]
    lab = r["labels"].astype(int)
    K = int(r["images"].shape[0])
    N = len(lab)
    n = np.bincount(lab, minlength=K).astype(float)
    tab = {int(t["cls"]): t for t in R["summ"].get("table") or []}
    res = np.array([np.nan if (tab.get(k + 1) or {}).get("res_a") is None else float(tab[k + 1]["res_a"])
                    for k in range(K)])
    conf = np.array([float((tab.get(k + 1) or {}).get("conf") or np.nan) for k in range(K)])
    sig = np.array([float((tab.get(k + 1) or {}).get("signal_nats", np.nan)) for k in range(K)])
    d = R["mask_a"]
    mv = np.asarray(ext["movie"])[row].astype(np.int64)
    xy = np.stack([ext["x_a"], ext["y_a"]], 1)[row].astype(np.float64)
    if a.truth:
        tr = np.load(a.truth)
        dia = float(tr["diameter_a"])
        hit, on = match_hits(mv, xy, tr["movie"], tr["xy"], dia / 2)
    else:                                                  # (a user's Select only)
        tr = dict(movie=np.zeros(0))
        dia = float(a.diameter or d / 1.25)
        hit, on = np.zeros(N, bool), np.zeros(N, bool)
    user_keep = np.zeros(K, bool)
    if a.user_keep:
        user_keep[np.asarray([int(c) for c in a.user_keep.split(",") if c.strip()]) - 1] = True
    F = {}
    # ---- classification
    F["log_res"] = np.log(res)
    F["n_share"] = n / max(N, 1)
    F["conf"], F["signal_nats"] = conf, sig
    mp = r["maxprob"].astype(np.float64)
    cp = r["cpost0"].astype(np.float32) if "cpost0" in r else None
    ll = _rz(r["loglik"])
    psi = np.deg2rad(r["psi"].astype(np.float64))
    off = np.hypot(r["offsets"][:, 0], r["offsets"][:, 1]).astype(np.float64)
    for k in ("maxprob_mean", "maxprob_median", "post_entropy", "loglik_z", "psi_R1", "psi_R2", "offset_med"):
        F[k] = np.full(K, np.nan)
    ent = None
    if cp is not None:
        cpn = cp / np.maximum(cp.sum(1, keepdims=True), 1e-12)
        ent = -(cpn * np.log(np.maximum(cpn, 1e-12))).sum(1) / np.log(K)
    for k in range(K):
        m = lab == k
        if not m.any():
            continue
        F["maxprob_mean"][k], F["maxprob_median"][k] = mp[m].mean(), np.median(mp[m])
        F["loglik_z"][k] = np.nanmean(ll[m])
        F["psi_R1"][k] = np.abs(np.exp(1j * psi[m]).mean())
        F["psi_R2"][k] = np.abs(np.exp(2j * psi[m]).mean())
        F["offset_med"][k] = np.median(off[m]) / (d / 2)
        if ent is not None:
            F["post_entropy"][k] = ent[m].mean()
    # ---- image
    imgs, apix = r["images"].astype(np.float64), R["apix_img"]
    cs = au.class_scores(imgs, apix, d, n, [None if not np.isfinite(v) else v for v in res],
                         min_frac=0.0 if R["preserve_rare"] else MIN_FRAC)
    F["contrast"], F["edge_r2"], F["edge_height"], F["dot"] = cs["contrast"], cs["edge_r2"], cs["edge_height"], cs["dot"]
    F.update(image_features(imgs, apix, d, res))
    eligible = cs["eligible"]
    # ---- metadata
    def cmean(v):
        o = np.full(K, np.nan)
        v = np.asarray(v, np.float64)
        for k in range(K):
            m = (lab == k) & np.isfinite(v)
            if m.any():
                o[k] = v[m].mean()
        return o
    for k in ("pick_z", "noise_ok", "region", "local_std_z", "junk_box", "defocus_z", "defocus_spread", "ctf_fit_z",
              "ice_z", "mic_share", "mic_gini", "fixed_share"):
        F[k] = np.full(K, np.nan)
    sc = ext.get("score")
    if sc is not None and np.nanstd(sc[row]) > 0:
        F["pick_z"] = cmean(_rz(sc[row]))
    ls = ext.get("local_std")
    if ls is not None and np.nanstd(ls[row]) > 0:
        F["local_std_z"] = cmean(_rz(ls[row]))
    if ext.get("junk_box") is not None:
        F["junk_box"] = cmean(np.asarray(ext["junk_box"][row], np.float64))
    if ext.get("defocus_u") is not None:
        dfz = 0.5 * (ext["defocus_u"][row] + ext["defocus_v"][row]).astype(np.float64)
        if np.nanstd(dfz) > 0:
            F["defocus_z"] = cmean(_rz(dfz))
            sd_all = np.nanstd(dfz)
            F["defocus_spread"] = np.array([np.nanstd(dfz[lab == k]) / sd_all if (lab == k).sum() > 1 else np.nan
                                            for k in range(K)])
    mics = R["mics"]
    if mics:
        cf = np.array([mics.get(int(m), {}).get("ctf_fit_a", np.nan) for m in mv], np.float64)
        if np.isfinite(cf).sum() > 10 and np.nanstd(cf) > 0:
            F["ctf_fit_z"] = cmean(_rz(cf))
        ice = np.array([mics.get(int(m), {}).get("ice_a", np.nan) for m in mv], np.float64)
        if np.isfinite(ice).sum() > 10 and np.nanstd(ice) > 0:
            F["ice_z"] = cmean(_rz(ice))
    if R["picks"] is not None:                              # the pick table's columns by position
        pk = R["picks"]
        pkey = {k: i for i, k in enumerate(_pos_key(pk["movie"], np.stack([pk["x_a"], pk["y_a"]], 1)))}
        pi = np.array([pkey.get(k, -1) for k in _pos_key(mv, xy)])
        got = pi >= 0
        if got.mean() > 0.5:
            for col, name in (("noise_ok", "noise_ok"), ("region", "region")):
                if col in pk:
                    v = np.full(N, np.nan)
                    v[got] = np.asarray(pk[col], np.float64)[pi[got]]
                    if np.nanstd(v) > 0 or col == "noise_ok":
                        F[name] = cmean(v)
    umv, mic_n = np.unique(mv, return_counts=True)
    mic_tot = dict(zip(umv.tolist(), mic_n.tolist()))
    half = max(au.FIXED_HALF * d, au.FIXED_HALF_MIN_A)
    det = np.zeros(K, bool)
    for k in range(K):
        m = lab == k
        if not m.any():
            continue
        um, c = np.unique(mv[m], return_counts=True)
        F["mic_share"][k] = len(um) / max(len(umv), 1)
        frac = np.zeros(len(umv))
        idx = {u: i for i, u in enumerate(umv.tolist())}
        for u, cc in zip(um.tolist(), c.tolist()):
            frac[idx[u]] = cc / mic_tot[u]
        F["mic_gini"][k] = _gini(frac)
        fp = au.fixed_position(xy[m], mv[m], half)
        if fp is not None:
            F["fixed_share"][k] = fp["share"]
            det[k] = fp["flag"]
    # ---- cross-talk
    for k in ("post_self", "post_in", "post_partner", "post_hi", "sim_max", "sim_hi", "sim_deg", "stability"):
        F[k] = np.full(K, np.nan)
    # the high-resolution group: eligible classes at or finer than the particle-weighted 25th percentile of resolution
    rr_ = np.where(np.isfinite(res), res, np.nanmax(res) if np.isfinite(res).any() else 99.0)
    el = np.flatnonzero(eligible)
    o = el[np.argsort(rr_[el])]
    cw = np.cumsum(n[o]) / max(n[o].sum(), 1)
    hi_set = set(o[: max(1, int(np.searchsorted(cw, 0.25)) + 1)].tolist()) if len(o) else set()
    if cp is not None:
        cpn = cp / np.maximum(cp.sum(1, keepdims=True), 1e-12)
        M = np.zeros((K, K))
        np.add.at(M, lab, cpn)                                 # M[k, j] = sum over members of k of P(j)
        hi_m = np.zeros(K, bool)
        hi_m[list(hi_set)] = True
        for k in range(K):
            if n[k] <= 0:
                continue
            F["post_self"][k] = M[k, k] / n[k]
            F["post_in"][k] = (M[:, k].sum() - M[k, k]) / n[k]
            oth = M[k].copy()
            oth[k] = 0
            F["post_partner"][k] = oth.max() / n[k]
            h = hi_m.copy()
            h[k] = False
            F["post_hi"][k] = oth[h].sum() / max(oth.sum(), 1e-12)
    S = rot_similarity(imgs, apix, d)
    for k in range(K):
        oth = [j for j in el if j != k]
        if not oth:
            continue
        F["sim_max"][k] = np.nanmax(S[k, oth])
        F["sim_deg"][k] = float((S[k, oth] >= SIM_EDGE).mean())
        hs = [j for j in hi_set if j != k]
        if hs:
            F["sim_hi"][k] = np.mean(np.sort(S[k, hs])[::-1][:3])
    if a.pair:                                                 # another run on the same particles: best-match Jaccard
        P2 = load_run(a.project, a.pair)
        lab2 = P2["r"]["labels"].astype(int)
        e2 = P2["ext"]
        k2 = {k: i for i, k in enumerate(_pos_key(np.asarray(e2["movie"])[P2["row"]],
                                                   np.stack([e2["x_a"], e2["y_a"]], 1)[P2["row"]]))}
        j2 = np.array([k2.get(k, -1) for k in _pos_key(mv, xy)])
        both = j2 >= 0
        log(f"pair {os.path.basename(P2['cd'])}: {both.mean():.3f} of the particles found")
        l1, l2 = lab[both], lab2[j2[both]]
        K2 = int(lab2.max()) + 1
        C = np.zeros((K, K2))
        np.add.at(C, (l1, l2), 1)
        s1, s2 = C.sum(1), C.sum(0)
        J = C / np.maximum(s1[:, None] + s2[None, :] - C, 1)
        F["stability"] = np.where(s1 > 0, J.max(1), np.nan)
    # ---- truth and the automatic choice
    th = np.array([hit[(lab == k) & on].sum() for k in range(K)], float)
    tn = np.array([((lab == k) & on).sum() for k in range(K)], float)
    rate = np.where(tn > 0, th / np.maximum(tn, 1), np.nan)
    keep = cs["keep"] & ~det
    out = dict(set=a.set, run=a.run, project=os.path.basename(os.path.normpath(a.project)), job=os.path.basename(R["cd"]),
               extract=R["extract"], pick=R["pick"] or "", pick_type=R["pick_type"] or "", K=K, N=N,
               apix_img=apix, mask_a=d, diameter_a=dia, box_a=R["box_a"], cut=float(a.cut) if a.cut is not None else np.nan,
               cls=np.arange(1, K + 1), n=n, res=res, eligible=eligible, auto_keep=keep, auto_score=cs["score"],
               truth_hits=th, truth_n=tn, rate=rate, user_keep=user_keep, has_user=bool(a.user_keep),
               user_select=str(a.user_select or ""), images=r["images"].astype(np.float32), sim=S,
               hi_set=np.array(sorted(hi_set)), has_pair=bool(a.pair), particles_on=int(on.sum()),
               refs=int(len(tr["movie"])))
    for k in FEATURES:
        out["f_" + k] = np.asarray(F[k], np.float64)
    # per-class summaries of the particles' defocus / ice / pick score for the labelling page
    dfa = (0.5 * (ext["defocus_u"][row] + ext["defocus_v"][row])).astype(np.float64) if ext.get("defocus_u") is not None \
        else np.full(N, np.nan)
    icea = np.array([mics.get(int(m), {}).get("ice_a", np.nan) for m in mv], np.float64) if mics else np.full(N, np.nan)
    sca = sc[row].astype(np.float64) if sc is not None else np.full(N, np.nan)
    for nm, v in (("defocus", dfa), ("ice", icea), ("score", sca)):
        s6 = np.full((K, 6), np.nan)
        for k in range(K):
            m = (lab == k) & np.isfinite(v)
            if m.sum():
                s6[k] = [v[m].min(), np.percentile(v[m], 25), np.median(v[m]), v[m].mean(), np.percentile(v[m], 75),
                         v[m].max()]
        out["s6_" + nm] = s6
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, **{k: (np.asarray(v) if not isinstance(v, str) else np.array(v)) for k, v in out.items()})
    g = np.isfinite(rate) & (rate >= (a.cut if a.cut is not None else np.inf))
    log(f"{a.set} {a.run}: K {K}, {N:,} particles ({int(on.sum()):,} on reference micrographs), "
        f"{int(eligible.sum())} eligible, auto keeps {int(keep.sum())}, good {int(g.sum())} at cut {a.cut}, "
        f"{time.time() - t0:.0f} s")


# ------------------------------------------------------------------------------------------------ labelling page
def _png(im, path, size=128):
    from PIL import Image
    v = np.asarray(im, np.float64)
    lo, hi = np.percentile(v, 0.5), np.percentile(v, 99.5)
    v = np.clip((v - lo) / max(hi - lo, 1e-12), 0, 1)
    Image.fromarray((v * 255).astype(np.uint8), "L").resize((size, size), Image.BICUBIC).save(path, optimize=True)


def page(a):
    """images/<run>_<cls>.png (low-passed to the class's resolution, grey, 128 px), classes.json, truth.json."""
    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    runs, truth = [], {}
    for i, path in enumerate(a.files):
        z = np.load(path, allow_pickle=True)
        run = f"{a.prefix}{i + a.start:02d}"                         # anonymous on the page; the source run in truth.json
        if a.prefix == "=":                                     # (runs collected under anonymous ids already)
            run = str(z["run"])
        K, apix, N = int(z["K"]), float(z["apix_img"]), int(z["N"])
        rows = []
        for k in range(K):
            if z["n"][k] <= 0:
                continue
            res = float(z["res"][k]) if np.isfinite(z["res"][k]) else None
            im = _lowpass(z["images"][k].astype(np.float64), apix, max(res or 30.0, 2 * apix))
            name = f"{run}_{k + 1:02d}.png"
            _png(im, os.path.join(a.out, "images", name))

            def f(key, nd=3):
                v = float(z["f_" + key][k])
                return None if not np.isfinite(v) else round(v, nd)

            def s6(key):
                v = z["s6_" + key][k]
                return None if not np.isfinite(v).all() else [round(float(x), 3 if key == "score" else 1) for x in v]
            rows.append(dict(cls=k + 1, image=f"images/{name}", particles=int(z["n"][k]),
                             share=round(float(z["n"][k]) / max(N, 1), 4), res_a=res,
                             features=dict(contrast=f("contrast"), maxprob_mean=f("maxprob_mean"),
                                           post_entropy=f("post_entropy"), signal_nats=f("signal_nats", 1),
                                           dot=f("dot"), edge_r2=f("edge_r2"), micrograph_share=f("mic_share"),
                                           micrograph_gini=f("mic_gini"), fixed_position_share=f("fixed_share"),
                                           sim_max=f("sim_max"), pick_score_z=f("pick_z"), defocus_z=f("defocus_z")),
                             defocus_a=s6("defocus"), ice_a=s6("ice"), pick_score=s6("score")))
        runs.append(dict(run=run, apix=round(float(z["box_a"]) / 128, 3), diameter_a=round(float(z["diameter_a"]), 1),
                         mask_a=round(float(z["mask_a"]), 1), particles=N, classes=rows,
                         six_numbers="min, 25th percentile, median, mean, 75th percentile, max"))
        cut = float(z["cut"])
        if not np.isfinite(cut):                               # a reference run itself: its own p90 cut
            from good2d_analyze import _p90_cut
            cut = _p90_cut(z["rate"], z["n"])
        good = (np.isfinite(z["rate"]) & (z["rate"] >= cut))
        truth[run] = dict(set=str(z["set"]), source_run=str(z["run"]), cut=round(cut, 4), user_select=str(z["user_select"]),
                          classes={str(k + 1): dict(rate=None if not np.isfinite(z["rate"][k]) else round(float(z["rate"][k]), 4),
                                                    good=bool(good[k]), auto_keep=bool(z["auto_keep"][k]),
                                                    user_keep=bool(z["user_keep"][k]) if bool(z["has_user"]) else None,
                                                    eligible=bool(z["eligible"][k]))
                                   for k in range(K) if z["n"][k] > 0})
    with open(os.path.join(a.out, "classes.json"), "w") as f:
        json.dump(dict(note="images low-passed to each class's resolution; apix = the PNG's pixel size (box / 128)",
                       runs=runs), f, indent=1)
    with open(os.path.join(a.out, "truth.json"), "w") as f:
        json.dump(dict(note="good = reference match rate >= cut (0.5 x the particle-weighted 90th percentile of the "
                            "set's reference run); auto_keep = autoselect.auto_classes", runs=truth), f, indent=1)
    log(f"{len(runs)} runs, {sum(len(r['classes']) for r in runs)} classes -> {a.out}")


# ------------------------------------------------------------------------------------------------ main
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("truth-panel")
    p.add_argument("panel_dir"), p.add_argument("work"), p.add_argument("id"), p.add_argument("out")
    p = sub.add_parser("truth-bench")
    p.add_argument("set_dir"), p.add_argument("project"), p.add_argument("mc_job"), p.add_argument("out")
    p = sub.add_parser("truth-pool")
    p.add_argument("candidates"), p.add_argument("out"), p.add_argument("--diameter", type=float, default=0.0)
    p = sub.add_parser("collect")
    p.add_argument("project"), p.add_argument("job")
    p.add_argument("--truth"), p.add_argument("--set", required=True), p.add_argument("--run", required=True)
    p.add_argument("--user-keep", help="1-based classes the user kept (a Select job)"), p.add_argument("--user-select")
    p.add_argument("--diameter", type=float, help="particle diameter without a truth file")
    p.add_argument("--out", required=True), p.add_argument("--pair"), p.add_argument("--cut", type=float)
    p = sub.add_parser("page")
    p.add_argument("files", nargs="+"), p.add_argument("--out", required=True), p.add_argument("--prefix", default="r"), p.add_argument("--start", type=int, default=1)
    p = sub.add_parser("analyze")
    p.add_argument("files", nargs="+"), p.add_argument("--json"), p.add_argument("--groups")
    p.add_argument("--page-labels", help="our labels from the labelling page (run, cls, label, reason)")
    p.add_argument("--page-truth", help="the page's truth.json (anonymous run -> source run)")
    p.add_argument("--page-only", action="store_true", help="only the page labels' numbers")
    p.add_argument("--amend3", action="store_true", help="amendment 3: our labels on every page run")
    p.add_argument("--amend4", action="store_true", help="amendment 4: hybrid, keep none, gallery-order labels, edits")
    p.add_argument("--train", help="write the shipped class-quality model (celeris/data/class_quality.json) here")
    p.add_argument("--eval-shipped", help="the shipped recipe left out one sample group at a time (JSON here)")
    a = ap.parse_args(argv)
    if a.cmd == "truth-panel":
        truth_panel(a)
    elif a.cmd == "truth-bench":
        truth_bench(a)
    elif a.cmd == "truth-pool":
        truth_pool(a)
    elif a.cmd == "collect":
        collect(a)
    elif a.cmd == "page":
        page(a)
    elif a.cmd == "analyze":
        import good2d_analyze
        good2d_analyze.analyze(a)


if __name__ == "__main__":
    main()
