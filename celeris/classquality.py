# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Predicted quality of 2D classes: a score in 0-1 per class of a Class2D job and a one-line reason, for sorting the
class gallery (an order to look at, not a selection: the Select job's automatic mode is autoselect.auto_classes).

The model (data/class_quality.json) is a logistic regression on 23 per-class features, each a robust z-score among the
run's classes judged (autoselect's eligibility: >= max(20, 0.2 %) of the particles), clipped at +-5. Features come from
the job alone: its class averages and class table, and its particles' assignments (maxprob, loglik, class posteriors,
in-plane angles, offsets). Trained on the reference-particle labels of public EMPIAR / CryoPPP sets and one of our
sets, and on our own labels of 75 runs (grouped by
anonymous id for training). A ranking: the user chooses where to cut.

    for_job(project, job)      the scores of a Class2D (computed once and kept as class_quality.json; older jobs on
                               first use)
    from_folder(job_dir)       the same from a job folder alone, read only (no project opened)
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
from . import pathmap

MODEL_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "class_quality.json")
RESULT = "class_quality.json"
MIN_PARTICLES, MIN_FRAC = 20, 0.002             # autoselect's eligibility (classes judged)

# the reason's phrases: features grouped by what they say (collinear ones together); (raises the score, lowers it)
REASONS = {
    "sharpness": (("log_res",), ("sharp", "blurry")),
    "assignment": (("conf", "maxprob_mean", "maxprob_median", "post_entropy", "loglik_z"),
                   ("particles assigned confidently", "particles assigned uncertainly")),
    "signal": (("signal_nats", "n_share"), ("strong signal", "weak signal")),
    "contrast": (("contrast",), ("stands out from the background", "faint against the background")),
    "size": (("size_ratio", "size_dev", "gyration"), ("particle-sized", "not the particle's size")),
    "centring": (("offset_med", "centre_off"), ("centred", "off centre")),
    "edge": (("edge_r2", "edge_height"), ("no straight edge", "a straight edge or line")),
    "spot": (("dot",), ("density spread over the particle", "one bright spot")),
    "detail": (("rp_mid", "rp_high", "rp_slope", "rot_sym"), ("fine detail", "little detail")),
    "angles": (("psi_R1", "psi_R2"), ("even in-plane angles", "uneven in-plane angles")),
}


def load_model(path: str = MODEL_FILE) -> dict:
    with open(path, encoding="utf-8") as f:
        m = json.load(f)
    missing = [k for k in m["features"] if k not in m["weights"]]
    if missing:
        raise ValueError(f"class quality model without weights for {missing}")
    return m


# ------------------------------------------------------------------------------------------------ features
def lowpass(im: np.ndarray, apix: float, res_a: float) -> np.ndarray:
    b = im.shape[-1]
    f = np.fft.fftfreq(b)
    k = np.hypot(f[:, None], f[None, :]) / apix
    return np.real(np.fft.ifft2(np.fft.fft2(im) * np.exp(-0.5 * (k * res_a) ** 2)))


def polar(im: np.ndarray, apix: float, rmax_a: float, n_t: int = 120, rmin_a: float = 0.0):
    from scipy.ndimage import map_coordinates
    b = im.shape[-1]
    rr = np.arange(max(rmin_a, apix), rmax_a, apix) / apix
    t = np.linspace(0, 2 * np.pi, n_t, endpoint=False)
    y = b // 2 + rr[:, None] * np.sin(t)[None]
    x = b // 2 + rr[:, None] * np.cos(t)[None]
    return map_coordinates(im, [y, x], order=1, mode="nearest"), rr


def image_features(imgs: np.ndarray, apix: float, d: float) -> dict:
    """Per class: radial power bands and slope, centredness, gyration, rotational symmetry, size at the mask
    diameter d (A)."""
    K, b = imgs.shape[0], imgs.shape[-1]
    y, x = np.mgrid[:b, :b] - b // 2
    r = np.hypot(x, y) * apix
    R = d / 2
    ring = (r >= R) & (r < min(1.5 * R, b // 2 * apix))
    if not ring.any():
        ring = r >= R
    soft = np.clip((R * 1.1 - r) / (0.1 * R), 0, 1)
    f = np.fft.fftfreq(b)
    kk = (np.hypot(f[:, None], f[None, :]) / apix)
    out = {k: np.full(K, np.nan) for k in ("rp_mid", "rp_high", "rp_slope", "centre_off", "gyration", "rot_sym",
                                           "size_ratio")}
    nyq = 0.5 / apix
    for c in range(K):
        im = np.asarray(imgs[c], np.float64)
        if not np.isfinite(im).all() or im.std() <= 0:
            continue
        v = (im - im[ring].mean()) * soft
        P = np.abs(np.fft.fft2(v)) ** 2
        low, mid, high = kk < 1 / 40, (kk >= 1 / 40) & (kk < 1 / 15), (kk >= 1 / 15) & (kk < nyq)
        tot = P[low | mid | high].sum() + 1e-30
        out["rp_mid"][c], out["rp_high"][c] = P[mid].sum() / tot, P[high].sum() / tot
        lo, hi = 1 / 60, min(1 / 10, 0.8 * nyq)
        if hi > lo * 1.5:
            edges = np.geomspace(lo, hi, 9)
            ks, ps = [], []
            for e0, e1 in zip(edges[:-1], edges[1:]):
                m = (kk >= e0) & (kk < e1)
                if m.any():
                    ks.append(np.sqrt(e0 * e1))
                    ps.append(P[m].mean())
            if len(ks) >= 3:
                out["rp_slope"][c] = np.polyfit(np.log(ks), np.log(np.asarray(ps) + 1e-30), 1)[0]
        lp = lowpass(im, apix, 20.0)
        bg = np.median(lp[ring])
        w = np.where(r < min(1.5 * R, b // 2 * apix), np.maximum(lp - bg, 0), 0)
        if w.sum() <= 0:
            continue
        cy, cx = (w * y).sum() / w.sum(), (w * x).sum() / w.sum()
        out["centre_off"][c] = np.hypot(cy, cx) * apix / R
        out["gyration"][c] = np.sqrt((w * ((y - cy) ** 2 + (x - cx) ** 2)).sum() / w.sum()) * apix / R
        rs = np.sort(r[w > 0].ravel())
        cw = np.cumsum(w[w > 0].ravel()[np.argsort(r[w > 0].ravel())])
        out["size_ratio"][c] = rs[np.searchsorted(cw, 0.9 * cw[-1])] / R
        pol, rr = polar(lp - bg, apix, 0.9 * R, rmin_a=0.15 * R)
        if len(rr) >= 2:
            F = np.abs(np.fft.rfft(pol, axis=1)) ** 2 * rr[:, None]
            Pn = F.sum(0)
            if Pn[1:].sum() > 0:
                out["rot_sym"][c] = Pn[2:13].max() / Pn[1:].sum()
    out["size_dev"] = np.abs(np.log(np.maximum(out["size_ratio"], 1e-3)))
    return out


def robust_z(v: np.ndarray, ok: np.ndarray | None = None) -> np.ndarray:
    """(v - median) / (1.4826 MAD) over the finite values where ok; NaN when fewer than 3 (MAD 0: the sd)."""
    v = np.asarray(v, np.float64)
    m = np.isfinite(v) if ok is None else ok & np.isfinite(v)
    out = np.full(len(v), np.nan)
    if m.sum() < 3:
        return out
    med = np.median(v[m])
    mad = 1.4826 * np.median(np.abs(v[m] - med))
    if mad <= 0:
        mad = v[m].std()
    if mad <= 0:
        return np.where(np.isfinite(v), 0.0, np.nan)
    return (v - med) / mad


def class_features(images, apix, mask_a, labels, res=None, conf=None, signal_nats=None, maxprob=None, psi_deg=None,
                   offsets_a=None, loglik=None, cpost=None, preserve_rare=False) -> tuple[dict, np.ndarray]:
    """(features {name: (K,)}, eligible (K,)) of one 2D classification. labels: each particle's class (0-based);
    the per-particle arrays are optional (a feature without them is NaN: the model scores it as the run's median)."""
    from .autoselect import class_scores
    imgs = np.asarray(images, np.float64)
    K = imgs.shape[0]
    lab = np.asarray(labels, int)
    n = np.bincount(lab[lab >= 0], minlength=K)[:K].astype(float)
    N = max(float(n.sum()), 1.0)
    nanK = np.full(K, np.nan)
    res = nanK if res is None else np.asarray(res, float)
    F = dict(log_res=np.log(res), n_share=n / N, conf=nanK if conf is None else np.asarray(conf, float),
             signal_nats=nanK if signal_nats is None else np.asarray(signal_nats, float))
    for k in ("maxprob_mean", "maxprob_median", "post_entropy", "loglik_z", "psi_R1", "psi_R2", "offset_med"):
        F[k] = np.full(K, np.nan)
    ll = robust_z(loglik) if loglik is not None else None
    ent = None
    if cpost is not None:
        cp = np.asarray(cpost, np.float32)
        cpn = cp / np.maximum(cp.sum(1, keepdims=True), 1e-12)
        ent = -(cpn * np.log(np.maximum(cpn, 1e-12))).sum(1) / np.log(cp.shape[1])
    psi = None if psi_deg is None else np.deg2rad(np.asarray(psi_deg, np.float64))
    off = None if offsets_a is None else np.hypot(*np.asarray(offsets_a, np.float64).T)
    mp = None if maxprob is None else np.asarray(maxprob, np.float64)
    for k in range(K):
        m = lab == k
        if not m.any():
            continue
        if mp is not None:
            F["maxprob_mean"][k], F["maxprob_median"][k] = mp[m].mean(), np.median(mp[m])
        if ll is not None:
            F["loglik_z"][k] = np.nanmean(ll[m])
        if psi is not None:
            F["psi_R1"][k] = np.abs(np.exp(1j * psi[m]).mean())
            F["psi_R2"][k] = np.abs(np.exp(2j * psi[m]).mean())
        if off is not None:
            F["offset_med"][k] = np.median(off[m]) / (mask_a / 2)
        if ent is not None:
            F["post_entropy"][k] = ent[m].mean()
    cs = class_scores(imgs, apix, mask_a, n, [None if not np.isfinite(v) else v for v in res],
                      min_frac=0.0 if preserve_rare else MIN_FRAC)
    F.update(contrast=cs["contrast"], edge_r2=cs["edge_r2"], edge_height=cs["edge_height"], dot=cs["dot"])
    F.update(image_features(imgs, apix, mask_a))
    return F, np.asarray(cs["eligible"], bool)


# ------------------------------------------------------------------------------------------------ scores
def score(F: dict, eligible: np.ndarray, model: dict | None = None) -> dict:
    """{score (K,) 0-1, z {feature: (K,)}, contribution (K, features), why [str]}: robust z of each feature among the
    eligible classes, clipped, through the logistic model; NaN features count as the median (0)."""
    model = model or load_model()
    feats = model["features"]
    clip = float(model.get("clip", 5.0))
    el = np.asarray(eligible, bool)
    Z = np.stack([np.clip(np.nan_to_num(robust_z(F[k], el), nan=0.0), -clip, clip) for k in feats], 1)
    w = np.array([model["weights"][k] for k in feats])
    contrib = Z * w[None]
    s = 1 / (1 + np.exp(-np.clip(contrib.sum(1) + model["intercept"], -30, 30)))
    why = [reason(contrib[i], feats, s[i]) for i in range(len(s))]
    return dict(score=s, contribution=contrib, why=why)


def reason(contrib: np.ndarray, feats: list, s: float, top: int = 3) -> str:
    """The reason in a few words: the feature groups that move this class's score most in its direction."""
    idx = {k: i for i, k in enumerate(feats)}
    g = {name: sum(contrib[idx[f]] for f in fs if f in idx) for name, (fs, _) in REASONS.items()}
    up = s >= 0.5
    cand = sorted(((v, name) for name, v in g.items() if (v > 0) == up and abs(v) > 0.05), key=lambda t: -abs(t[0]))
    return "; ".join(REASONS[name][1][0 if v > 0 else 1] for v, name in cand[:top])


# ------------------------------------------------------------------------------------------------ jobs
def _first(paths):
    return next((p for p in paths if os.path.exists(p)), None)


def from_folder(job_dir: str, model: dict | None = None, summary: dict | None = None) -> dict:
    """The class-quality record of a Class2D job folder, read only: the session result's class images (else
    classes.mrcs), the class table and mask of summary.json (or `summary`, while the job finishes), the particles'
    assignments."""
    from .maputil import read_mrc
    from .tables import ShardedTable
    model = model or load_model()
    if summary is None:
        with open(os.path.join(job_dir, "summary.json"), encoding="utf-8") as f:
            summary = json.load(f)
    summ = summary
    with open(os.path.join(job_dir, "job.json"), encoding="utf-8") as f:
        jj = json.load(f)
    npz = os.path.join(job_dir, "session", "2d.result.npz")
    z = np.load(npz) if os.path.exists(npz) else None
    mrcs = _first(sorted(glob.glob(os.path.join(job_dir, "maps", "*classes.mrcs")))
                  + sorted(glob.glob(os.path.join(job_dir, "*classes.mrcs"))))
    # the classification's own averages (session result) at the extraction's exact pixel, as the model was trained;
    # classes.mrcs otherwise (its header pixel is rounded: 3.21 for 3.2104 moves the edge and contrast features at the
    # mask's rim, and a later rewrite of it - a recentring - is not what was classified)
    imgs = apix = None
    if z is not None and "images" in z.files:
        try:
            imgs = z["images"]
            apix = _npz_apix(job_dir, jj, imgs.shape[-1])
        except ValueError:
            imgs = None
    if imgs is None and mrcs is not None:
        imgs, apix = read_mrc(mrcs)
        imgs = imgs[None] if imgs.ndim == 2 else imgs
        try:
            apix = _npz_apix(job_dir, jj, imgs.shape[-1])
        except ValueError:
            pass
    if imgs is None:
        raise ValueError(f"{os.path.basename(job_dir)} has no class averages")
    K = imgs.shape[0]
    tab = {int(r["cls"]): r for r in summ.get("table") or [] if isinstance(r, dict) and "cls" in r}

    def col(key):
        return np.array([np.nan if (tab.get(k + 1) or {}).get(key) is None else float(tab[k + 1][key])
                         for k in range(K)])
    # the per-particle arrays from ONE source, so they stay in one order: the session result (labels, maxprob, psi,
    # offsets, loglik, posteriors, all in the classification's own order) when it has them; else the particle table
    # (stored sorted by micrograph: its rows need not follow the session's order), without loglik / posteriors
    sess = z is not None and all(k in z.files for k in ("labels", "maxprob", "psi", "offsets"))
    if sess:
        labels = np.asarray(z["labels"], int)
        n_p = len(labels)
        get = (lambda k: z[k] if k in z.files and len(z[k]) == n_p else None)
        mp, psi, off = get("maxprob"), get("psi"), get("offsets")
        loglik, cpost = get("loglik"), get("cpost0")
    else:
        pt = ShardedTable(os.path.join(job_dir, "particles"))
        cols = [c for c in ("cls", "psi", "shift_x_a", "shift_y_a", "maxprob") if c in pt.index.get("columns", {})]
        t = pt.read(cols) if cols else {}
        if "cls" not in t:
            raise ValueError(f"{os.path.basename(job_dir)} has no particle assignments")
        labels = np.asarray(t["cls"], int)
        mp = np.asarray(t["maxprob"]) if "maxprob" in t else None
        psi = np.asarray(t["psi"]) if "psi" in t else None
        off = np.stack([t["shift_x_a"], t["shift_y_a"]], 1) if "shift_x_a" in t else None
        loglik = cpost = None
    mask_a = float(summ.get("mask_a") or 0) or 0.8 * imgs.shape[-1] * apix
    conf = col("conf")
    conf[conf <= 0] = np.nan                               # 0: not measured (as the model was trained)
    F, el = class_features(imgs, float(apix), mask_a, labels, res=col("res_a"), conf=conf,
                           signal_nats=col("signal_nats"), maxprob=mp, psi_deg=psi, offsets_a=off,
                           loglik=loglik, cpost=cpost,
                           preserve_rare=bool((jj.get("params") or {}).get("preserve_rare")))
    s = score(F, el, model)
    n = np.bincount(labels[labels >= 0], minlength=K)[:K]
    return dict(model_version=model["version"], classes=[
        dict(cls=k + 1, particles=int(n[k]), score=round(float(s["score"][k]), 4), judged=bool(el[k]),
             why=s["why"][k] if el[k] else "too few particles to judge") for k in range(K) if n[k] > 0])


def _npz_apix(job_dir, jj, box):
    """The session images' pixel: the extraction's box in A over the working box."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(job_dir)))
    for name in (jj.get("inputs") or {}).values():
        d = os.path.join(root, "jobs", name)
        for _ in range(8):
            try:
                with open(os.path.join(d, "summary.json"), encoding="utf-8") as f:
                    s = json.load(f)
                with open(os.path.join(d, "job.json"), encoding="utf-8") as f:
                    j2 = json.load(f)
            except OSError:
                break
            if s.get("box_a") or (s.get("box") and s.get("apix")):
                return float(s.get("box_a") or s["box"] * s["apix"]) / box
            nxt = list((j2.get("inputs") or {}).values())
            if not nxt:
                break
            d = os.path.join(root, "jobs", nxt[0])
    raise ValueError("the class images' pixel size is not known (no classes.mrcs, no extraction summary)")


def for_job(project, job, write: bool = True) -> dict | None:
    """The class-quality record of a finished Class2D (a Select of one: its source's): class_quality.json when made
    with the current model, else computed now (seconds, CPU) and kept. None for any other job."""
    j = project.job(job)
    if j.type == "Select" and j.params.get("source"):
        j = project.job(j.params["source"])
    if j.type != "Class2D" or j.status != "finished":
        return None
    model = load_model()
    p = j.find(RESULT)
    if p:
        try:
            with open(p, encoding="utf-8") as f:
                rec = json.load(f)
            if rec.get("model_version") == model["version"]:
                return rec
        except (OSError, ValueError):
            pass
    rec = from_folder(j.path, model)
    from .access import viewing
    if write and not viewing():                  # (a view-only server: computed for the page, not kept)
        keep(j, rec)
    return rec


def keep(job, rec: dict):
    """class_quality.json into the job folder (temp + replace); a folder that cannot be written: not kept."""
    try:
        out = job.out(RESULT)
        with open(out + ".tmp", "w", encoding="utf-8") as f:
            json.dump(rec, f)
        pathmap.replace(out + ".tmp", out)
    except OSError:
        pass


def by_class(rec: dict | None) -> dict:
    """{cls: row} of a record (empty for None)."""
    return {int(r["cls"]): r for r in (rec or {}).get("classes", [])}
