# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Best micrographs (job BestMicrographs): which micrographs gave the good particles, the best n of them as a micrograph
set with the resolution their particles reach, and the micrographs that gave (almost) nothing, to purge.

    j = best_job(project, refine, None, None, None, BestMicrographsSettings(n_best=500))
    run_best(project, j)                       # ranking, measured ladder, features, dry-run purge plan

Good particles: the particles of the input (a refinement, one class of it, or a Select of one) with their poses, per
micrograph (the poses table's movie column; never one file per particle). Per micrograph besides: picks (the picking
job behind the extraction), particles extracted, the share of picks that survived, quality (rank = "quality": the sum
of each good particle's weight - P(real) of a MapScore job when one is given, else its fit to the map as a percentile
within the set), the MotionCtf statistics (CTF fit, defocus, astigmatism, tilt, drift, local motion, ice, water ring),
drift in the first frames (Stats files), the picks' mean score and P(ice), acquisition order, exposure group, EPU grid
square / shot (micfeatures.grid_names). Ranked by good particles (ties: quality, then CTF fit) or by quality.

Resolution, two ways:
    predicted  a Rosenthal-Henderson line 1/d^2 = m ln N + c (particlecurve.fit_curve) through random micrograph subsets
               of the measured counts (random micrographs give random particles) and the full set: d for any N on the
               page's slider. Without such points: B of a ParticleCurve job on the same poses, else the map's Guinier B,
               anchored at the full set.
    measured   the top-n micrographs' particles reconstructed at the refinement's fixed poses and half sets for a
               log-spaced ladder of n (+ the set's n), in one mask, with the same number of particles from random
               micrographs beside each (random_draws): best-first vs any micrographs. Nested running sums
               (particlecurve._Curve), so a ladder costs about one pass over the particles.
Fixed poses read optimistic for small sets (particlecurve.FIXED_POSES_NOTE): a fresh refinement of a subset reads worse.

Outputs: the job holds "micrographs" - its set (the best n_best, all with >= min_good good particles when n_best is 0)
of the MotionCtf job, an input of Pick / ManualPick / DeepPick / TemplateMatch / FilamentNet exactly as a Curate or
Starred job (curate.accepted asks accepted() here); data/jNNN_bestmics.csv (the ranking), a RELION micrographs .star of
the set; from the page: the set at another n (set_choice: in place while nothing that uses the job has started, else a
copy), the good particles of the set as a Select with their poses (subset), a Refine3D of them (refine), Curate limits
or Live gate rules from the features (micfeatures.suggest), and the purge (purge_plan: the dry run; purge: moves the
files of micrographs with fewer than purge_below good particles - or outside the set - into a quarantine,
storage.quarantine; restore / empty_quarantine). The job's run never moves a file.
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from . import pathmap
from . import micfeatures as mf
from .jobspec import params_of, settings_of
from .plotstyle import T, grid_y, plt, themed, title, warnings_text
from .project import CLASS_JOBS, SET_JOBS, Job, Project, logged

RULES = ("good", "quality")
DATA = "bestmics.json"
SET = "set.json"
SHARES = (0.5, 0.8, 0.9)


@dataclass
class BestMicrographsSettings:
    rank: str = "good"              # rank the micrographs by "good" (good particles on each; ties by quality, then CTF
                                    # fit) or "quality" (the sum of the good particles' weights: P(real) of a MapScore
                                    # job when given, else each particle's fit to the map as a percentile)
    n_best: int = 0                 # the micrograph set: the n best; 0: every micrograph with at least min_good
    min_good: int = 1               # a micrograph with fewer good particles is never in the set
    classes: tuple = ()             # poses from a job with classes: only the particles of these 1-based classes
    measure: bool = True            # reconstruct the best n micrographs' particles at the refinement's fixed poses for a
                                    # ladder of n (one GPU; about one pass over the particles per ladder): measured
                                    # resolution beside the predicted one
    n_counts: int = 6               # micrograph counts on the measured ladder, log-spaced (+ the set's n)
    random_draws: int = 1           # random micrograph subsets with the same number of particles at each count (also
                                    # the points of the predicted line); 0: none
    purge_below: int = 2            # the purge's dry run: micrographs with fewer good particles than this (0: none)
    purge_outside: bool = False     # ... and every micrograph outside the set
    sym: str = ""                   # symmetry of the measured maps; empty: the poses job's own
    mask: str = "auto"              # the one mask of every measured FSC: auto (from the full set's map), none, a
                                    # MaskCreate job or .mrc
    max_res_a: float = 0.0          # images and maps to Nyquist here; 0: 0.75 x the poses job's resolution
    pad: int = 0                    # padding of the 3D spectra: 0 automatic, 1 or 2
    diameter_a: float = 0.0         # particle diameter for the sphere / mask (0: from the extraction)
    pose_defocus: bool = True       # per-particle defocus of the poses job (TemplateMatch), as Reconstruct
    seed: int = 0                   # random micrograph subsets and folds of the feature analysis
    gpus: str = "auto"              # GPUs: "auto" or a list like "0,2"
    scratch: str = "auto"           # copy the particle stacks to the scratch disk (scratch.py): auto, on, off


# ------------------------------------------------------------------------------------------------- the jobs behind
def behind(project: Project, pj: Job) -> dict:
    """The jobs behind a particle job: the images job, the Extract behind them, its picking job and the MotionCtf job
    of the micrographs (through a Curate / Starred / Best micrographs set)."""
    from .jobinputs import images_of
    try:
        img = images_of(project, pj)
    except ValueError:
        img = pj
    ex = img if img.type == "Extract" else project.ancestor(img, "Extract")
    picks = mc = None

    def _get(j, key):
        try:
            return project.job(j.params[key]) if j is not None and j.params.get(key) not in (None, "", 0) else None
        except KeyError:
            return None
    picks, mc = _get(ex, "picks"), _get(ex, "micrographs")
    if mc is None:
        mc = _get(picks, "micrographs")
    while mc is not None and mc.type in SET_JOBS:
        mc = _get(mc, "micrographs")
    if mc is None:
        raise ValueError(f"{pj.name}: no Motion correction & CTF job behind its particles (the micrographs)")
    return dict(images=img, ex=ex, picks=picks, mc=mc)


def _chain(project: Project, job: Job) -> dict:
    """The jobs this one reads: particles (pj), poses (qj), behind(pj); scores (a MapScore) and extracted (another
    particle job) when given."""
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    sc = project.job(job.params["scores"]) if job.params.get("scores") not in (None, "", 0) else None
    xj = project.job(job.params["extracted"]) if job.params.get("extracted") not in (None, "", 0) else None
    return dict(behind(project, pj), pj=pj, qj=qj, scores=sc, extracted=xj)


def good_particles(project: Project, job: Job, ch: dict | None = None, s=None) -> dict:
    """The good particles, one per uid: uid, movie, weight (quality in 0 - 1), half (or None)."""
    ch = ch or _chain(project, job)
    s = s or settings_of(job, BestMicrographsSettings)
    qj, pj = ch["qj"], ch["pj"]
    tab = project.table(qj, "particles")
    have = tab.columns
    cols = ["uid"] + [c for c in ("fit", "maxprob", "half", "cls") if c in have]
    p = tab.read(cols)
    keep = np.ones(len(p["uid"]), bool)
    if s.classes:
        if "cls" not in p:
            raise ValueError(f"{qj.name} has no classes")
        keep &= np.isin(p["cls"], np.asarray(s.classes, int) - 1)
    if pj.id != qj.id:                               # the images input's particles only (any type: an Extract
        keep &= np.isin(p["uid"], project.selected_uids(pj))   # of some micrographs too), as the measurement reads
    uid = np.asarray(p["uid"], np.int64)[keep]
    uid, first = np.unique(uid, return_index=True)
    sel = np.flatnonzero(keep)[first]
    movie = np.asarray(p["movie"], np.int64)[sel]
    fit = np.asarray(p["fit"] if "fit" in p else p["maxprob"] if "maxprob" in p else np.ones(len(keep)), float)[sel]
    weight = (pd.Series(fit).rank(pct=True).to_numpy() if len(fit) else np.zeros(0))
    source = "fit to the map (percentile)" if ("fit" in p or "maxprob" in p) else "none (every particle 1)"
    if ch.get("scores") is not None:
        z = project.table(ch["scores"], "particles").read(["uid", "p_real"])
        u, i = np.unique(np.asarray(z["uid"], np.int64), return_index=True)
        pos = np.clip(np.searchsorted(u, uid), 0, max(len(u) - 1, 0))
        hit = (u[pos] == uid) if len(u) else np.zeros(len(uid), bool)
        pr = np.asarray(z["p_real"], float)[i]
        weight = np.where(hit, pr[pos] if len(u) else 0.0, 0.0)
        source = f"P(real) of {ch['scores'].name}"
    half = np.asarray(p["half"], np.int64)[sel] if "half" in p else None
    return dict(uid=uid, movie=movie, weight=weight.astype(float), half=half, weight_source=source)


def _counts(ids: np.ndarray, movie: np.ndarray, w=None) -> np.ndarray:
    pos = np.searchsorted(ids, movie)
    ok = (pos < len(ids)) & (ids[np.clip(pos, 0, max(len(ids) - 1, 0))] == movie) if len(ids) else np.zeros(len(movie), bool)
    return np.bincount(pos[ok], weights=None if w is None else np.asarray(w)[ok], minlength=len(ids))


def _early_drift(project: Project, mc: Job, stems, frames: int = 4) -> np.ndarray:
    """Path length (A) of the first frames' whole-frame shifts, from each micrograph's Stats file (NaN without)."""
    from .micview import _stats_path
    out = np.full(len(stems), np.nan)
    for i, st in enumerate(stems):
        try:
            with open(_stats_path(project, mc, st), encoding="utf-8") as fh:
                sh = np.asarray(json.load(fh).get("shifts") or [], float)
        except (OSError, ValueError):
            continue
        if sh.ndim == 2 and len(sh) > frames:
            out[i] = float(np.linalg.norm(np.diff(sh[:frames + 1], axis=0), axis=1).sum())
    return out


def micrograph_table(project: Project, job: Job, log=print, early: bool = True) -> tuple[pd.DataFrame, dict]:
    """One row per micrograph of the MotionCtf job: movie_id, stem, good, quality, picks, extracted, share (good /
    picks), the features (micfeatures.FEATURES and GROUPS). Returns (table, the good particles)."""
    from .curate import micrograph_table as features
    from .preprocess import ICE_MFP_A  # noqa: F401  (ice_a comes from curate's table)
    s = settings_of(job, BestMicrographsSettings)
    ch = _chain(project, job)
    gp = good_particles(project, job, ch, s)
    df = features(project, ch["mc"])
    df = df.sort_values("movie_id", ignore_index=True)
    ids = df["movie_id"].to_numpy(np.int64)
    outside = ~np.isin(gp["movie"], ids)
    if outside.any():
        log(f"[best] {int(outside.sum()):,} good particles on micrographs not in {ch['mc'].name}: left out")
    df["good"] = _counts(ids, gp["movie"]).astype(np.int64)
    df["quality"] = _counts(ids, gp["movie"], gp["weight"])
    with project._db() as c:
        if ch["picks"] is not None:
            pk = dict(c.execute("SELECT movie_id, n_kept FROM picks WHERE job_id=?", (ch["picks"].id,)).fetchall())
            df["picks"] = [float(pk[m]) if m in pk else np.nan for m in ids]
        xj = ch["extracted"] or ch["ex"]
        if xj is not None:
            n = dict(c.execute("SELECT movie_id, n FROM chunks WHERE job_id=?", (xj.id,)).fetchall())
            if not n and os.path.isdir(os.path.join(xj.path, "particles")):      # a Select: its own table's segments
                sid, cnt = project.table(xj, "particles").segments()
                n = dict(zip(sid.tolist(), cnt.tolist()))
            df["extracted"] = [float(n.get(m, 0)) for m in ids]
    base = df["picks"] if "picks" in df else df.get("extracted")
    if base is not None:
        b = base.to_numpy(float)
        df["share"] = np.where(b > 0, df["good"].to_numpy(float) / np.maximum(b, 1), np.nan)
    if ch["picks"] is not None:                      # the kept picks' mean score and P(ice)
        try:
            tab = project.table(ch["picks"], "picks")
            want = [c for c in ("keep", "score", "region") if c in tab.columns]
            if "keep" in want and len(want) > 1:
                z = tab.read(want)
                k = np.asarray(z["keep"], bool)
                mv = np.asarray(z["movie"], np.int64)[k]
                n = np.maximum(_counts(ids, mv), 1)
                for col, out in (("score", "pick_score"), ("region", "region_ice")):
                    if col in z:
                        v = np.asarray(z[col], float)[k]
                        f = np.isfinite(v)
                        nn = _counts(ids, mv[f])
                        df[out] = np.where(nn > 0, _counts(ids, mv[f], v[f]) / np.maximum(nn, 1), np.nan)
                del n
        except (OSError, ValueError, KeyError) as e:
            log(f"[best] picks' scores not read: {e}")
    df["order"] = np.arange(len(df), dtype=float)    # movie ids follow the import (acquisition) order
    if early:
        df["early_drift_a"] = _early_drift(project, ch["mc"], df["stem"].tolist())
    mv = project.movies().set_index("id")
    paths = [str(mv.at[m, "path"]) if m in mv.index else "" for m in ids]
    names = [mf.grid_names(p) for p in paths]
    for k in ("square", "hole", "shot"):
        if any(k in n for n in names):
            df[k] = [n.get(k) for n in names]
    try:
        from .beamtilt import movie_groups
        g = movie_groups(project, ids)
        if g is not None and len(g["names"]) > 1:
            df["group"] = [g["names"][i] for i in g["group"]]
    except Exception as e:                           # noqa: BLE001 - a feature only
        log(f"[best] exposure groups not read: {e}")
    return df, gp


def ranked(df: pd.DataFrame, rule: str = "good") -> np.ndarray:
    """Row order of the micrographs, best first: by good particles (ties: quality, then the finer CTF fit) or by
    quality (ties: good particles)."""
    if rule not in RULES:
        raise ValueError(f"rank {rule!r}: {' or '.join(RULES)}")
    ctf = df["ctf_fit_a"].to_numpy(float) if "ctf_fit_a" in df else np.zeros(len(df))
    ctf = np.where(np.isfinite(ctf), ctf, 1e9)
    g, q = df["good"].to_numpy(float), df["quality"].to_numpy(float)
    keys = (ctf, -q, -g) if rule == "good" else (ctf, -g, -q)
    return np.lexsort(keys)


def choose(df: pd.DataFrame, order: np.ndarray, n_best: int, min_good: int) -> np.ndarray:
    """Movie ids of the set: the first n_best of the ranking among those with >= min_good good particles (all of
    those when n_best is 0)."""
    o = order[df["good"].to_numpy()[order] >= max(int(min_good), 0)]
    if n_best and n_best > 0:
        o = o[:int(n_best)]
    return df["movie_id"].to_numpy(np.int64)[o]


def holding(cum_share: np.ndarray, share: float) -> int:
    """Micrographs (ranked) it takes to hold this share of the good particles."""
    return int(np.searchsorted(cum_share, share - 1e-12) + 1) if len(cum_share) and cum_share[-1] > 0 else 0


# ------------------------------------------------------------------------------------------------------ prediction
def line_d(pred: dict, n: float) -> float | None:
    """Predicted resolution (A) for n particles on the line {m, c} (1/d^2 = m ln n + c)."""
    if not pred or not pred.get("m") or n <= 0:
        return None
    y = pred["m"] * math.log(n) + pred["c"]
    return 1 / math.sqrt(y) if y > 0 else None


def _fallback_b(project: Project, qj: Job, classes=()) -> tuple[float | None, str]:
    """B for the line when this job measured none: a ParticleCurve job on the same poses, else the map's Guinier B."""
    jobs = project.jobs("ParticleCurve")
    for r in reversed(list(jobs.itertuples())):
        if r.status != "finished":
            continue
        try:
            if int(json.loads(r.params).get("poses") or 0) != qj.id:
                continue
        except (ValueError, TypeError):
            continue
        b = project.summary_of(int(r.id)).get("b_a2")
        if isinstance(b, (int, float)) and b > 0:
            return float(b), f"B of {r.name} (Particles vs resolution)"
    from .particlecurve import guinier_b
    try:
        gu = guinier_b(project, qj, tuple(classes))
    except Exception:                                # noqa: BLE001 - no Guinier B
        gu = None
    if gu and gu.get("b_a2"):
        return float(gu["b_a2"]), f"the map's Guinier B ({gu['job']}): a fit to the map's amplitudes, a rougher guide"
    return None, ""


# ------------------------------------------------------------------------------------------------------- measuring
def ladder(m: int, n_counts: int, n_set: int = 0) -> list[int]:
    """Micrograph counts to measure: log-spaced from ~2 % of m (at least 5) below m, plus the set's n."""
    lo = max(5, m // 50)
    if m <= lo:
        return []
    k = max(2, int(n_counts))
    c = {int(round(v)) for v in np.exp(np.linspace(math.log(lo), math.log(m), k + 1))[:-1]}
    if 0 < n_set < m:
        c.add(int(n_set))
    return sorted(x for x in c if 0 < x < m)


def _measure(project: Project, job: Job, s, order_movies: np.ndarray, n_set: int, log=print) -> dict:
    """The ladder: top-n micrographs' particles at fixed poses and random micrographs with as many particles; the full
    set first (its mask is every point's). Returns rows, the full set's crossing, the fitted line, box / apix."""
    from .engine import release_cache
    from .jobs import _posed_particles, map_job, session_3d
    from .maputil import fsc_crossing  # noqa: F401
    from . import abinitio as ab
    from . import particlecurve as pc
    import torch
    pj, qj = project.job(job.params["particles"]), project.job(job.params["poses"])
    t_start = time.perf_counter()
    src, poses, t0, half, n_dup, dist, img = _posed_particles(project, job, pj, qj, tuple(s.classes), log,
                                                              expand=qj.type not in CLASS_JOBS, with_img=True)
    uid_rows = src.parts["celUid"].to_numpy(np.int64)[img]
    mov_rows = src.parts["celMovie"].to_numpy(np.int64)[img]
    halves = "poses"
    if half is None:
        halves = "random"
        uu, inv = np.unique(uid_rows, return_inverse=True)
        half = (np.random.default_rng(int(s.seed) + 1).permutation(len(uu)) % 2)[inv]
    unit, half_units = pc.particle_units(uid_rows, np.asarray(half, np.int64))
    n = len(half_units)
    unit_movie = np.zeros(n, np.int64)
    unit_movie[unit] = mov_rows
    pos = {int(m): i for i, m in enumerate(order_movies)}
    unit_rank = np.array([pos.get(int(m), len(order_movies)) for m in unit_movie], np.int64)
    mics_here = np.unique(unit_movie)
    m_all = len(mics_here)
    # counts in micrographs of the ranking that hold particles here
    rank_here = np.sort(np.unique(unit_rank[unit_rank < len(order_movies)]))
    counts = ladder(len(rank_here), s.n_counts, int(np.searchsorted(rank_here, n_set)) if n_set else 0)
    cut = [int(rank_here[c - 1]) + 1 for c in counts]            # ranks below this: the top c micrographs held here
    P = [int((unit_rank < k).sum()) for k in cut]
    keep = [i for i, p in enumerate(P) if p >= 100 and min(((half_units == h) & (unit_rank < cut[i])).sum() for h in (0, 1)) >= 20]
    counts, cut, P = [counts[i] for i in keep], [cut[i] for i in keep], [P[i] for i in keep]
    sf = project.summary_of(map_job(project, qj)) if qj.status == "finished" else {}
    poses_res = sf.get("resolution_solvent_mask_a") or sf.get("resolution_a")
    max_res = float(s.max_res_a) or (0.75 * float(poses_res) if poses_res else 0.0)
    max_res = max(max_res, 2.0 * src.apix)
    log(f"[best] measuring {n:,} particles on {m_all:,} micrographs at the poses of {qj.name}: top-n ladder "
        f"{', '.join(f'{c:,} ({p:,})' for c, p in zip(counts, P))} micrographs (particles), {s.random_draws} random "
        f"draw(s) each")
    ses, clf, _ = session_3d(project, job, src, s.diameter_a, max_res, s.gpus, log)
    b, box_a = clf.bmax, clf.box_a
    apix = box_a / b
    A = ab.euler_to_matrix(torch.as_tensor(poses["rot"]), torch.as_tensor(poses["tilt"]), torch.as_tensor(poses["psi"])).float()
    t = torch.as_tensor(t0).float()
    from .subtract import frame_note, images_frame
    rf = images_frame(project, pj, qj, apix, b)     # a re-centring Subtract's images: the region's frame (ParticleCurve's)
    if rf is not None:
        t = rf.shifts(A, t)
        log(f"[best] {frame_note(rf, qj)}")
    ctf_rows = pc._pose_ctf(clf, img, poses, s.pose_defocus, log)
    pad = int(s.pad) if s.pad else ab.refine_pad(b, 1, clf.dev)    # (particlecurve._Curve)
    sym = str(job.params.get("sym") or s.sym or "C1").upper()
    curve = pc._Curve(clf, img, A, t, torch.as_tensor(np.asarray(half)), ctf_rows, sym, pad, log=log)
    h1, h2, mask, mask_source, full_k = pc.full_set(project, curve, s.mask, clf.p.diameter_a, log, rf=rf,
                                                            like=qj)
    ab._save_mrc(job.out("mask.mrc"), mask, apix)
    del h1, h2
    release_cache()
    d_of = lambda k: box_a / max(k, 1e-6)                                        # noqa: E731
    log(f"[best] all {n:,} particles: {d_of(full_k):.2f} A (mask {mask_source}; {time.perf_counter() - t_start:.0f} s)")
    rows = [dict(mics=c, particles=p, best_a=None, random_a=[]) for c, p in zip(counts, P)]

    def run_levels(level_units, what, put):
        lv_rows = level_units[unit]
        vols = curve.running()
        for i in range(len(P)):
            curve.insert(vols, np.flatnonzero(lv_rows == i))
            a, bb = curve.half_maps(vols)
            k = curve.crossing(a, bb, mask)
            put(i, k)
            log(f"[best] {what}: {P[i]:,} particles {d_of(k):.2f} A ({time.perf_counter() - t_start:.0f} s)")
            del a, bb
            release_cache()
        for v in vols:
            v.free_acc()

    points = [dict(n=n, draw=0, shell=full_k)]
    if P:
        top = np.searchsorted(np.asarray(cut), unit_rank, side="right")             # first count holding the unit
        run_levels(top, "best micrographs", lambda i, k: rows[i].update(best_a=round(d_of(k), 3), best_shell=round(k, 4)))
        for d in range(max(0, int(s.random_draws))):
            rng = np.random.default_rng([int(s.seed) + 17, d])
            perm = {int(m): i for i, m in enumerate(rng.permutation(mics_here))}
            o = np.lexsort((rng.random(n), np.array([perm[int(m)] for m in unit_movie])))
            place = np.empty(n, np.int64)
            place[o] = np.arange(n)
            lev = np.searchsorted(np.asarray(P), place, side="right")
            run_levels(lev, f"random micrographs (draw {d + 1})",
                       lambda i, k: (rows[i]["random_a"].append(round(d_of(k), 3)), points.append(dict(n=P[i], draw=d, shell=k))))
    ses.clf = clf = None
    curve.clf = None
    release_cache()
    fit = pc.fit_curve(points, box_a, b, 10.0, 0.85) if len(points) >= 3 else {}
    return dict(rows=rows, full_a=round(d_of(full_k), 3), full_particles=int(n), micrographs=int(m_all), box=int(b),
                apix=round(apix, 4), nyquist_a=round(2 * apix, 3), mask=mask_source, sym=sym, pad=pad, halves=halves,
                duplicates_removed=int(n_dup), poses_resolution_a=poses_res, fit=fit,
                seconds=round(time.perf_counter() - t_start, 1))


# ------------------------------------------------------------------------------------------------------------ figure
@themed
def figure(path: str, cum: np.ndarray, pred: dict, rows: list, n_set: int, tag: str = "", warnings=None):
    """Cumulative good particles over the ranked micrographs; resolution over the micrographs (predicted line,
    measured best-first and random)."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.subplots_adjust(top=0.82, bottom=0.14, left=0.07, right=0.98, wspace=0.28)
    x = np.arange(1, len(cum) + 1)
    a1.plot(x, cum, color=T.series[0], lw=1.6, label="good particles, best first")
    if n_set:
        a1.axvline(n_set, color=T.series[1], ls="--", lw=1.0, label=f"the set: {n_set:,}")
    a1.set(xlabel="micrographs, ranked", ylabel="good particles (cumulative)")
    grid_y(a1)
    a1.legend(loc="lower right", fontsize=8)
    if pred.get("m"):
        xs = x[cum > 0]
        ds = [line_d(pred, float(cum[i - 1])) for i in xs]
        xs = [xi for xi, d in zip(xs, ds) if d]
        a2.plot(xs, [d for d in ds if d], color=T.series[0], lw=1.4, label="predicted (line)")
    m = [r for r in rows if r.get("best_a")]
    if m:
        a2.plot([r["mics"] for r in m], [r["best_a"] for r in m], "o", color=T.series[1], label="measured, best first")
        rr = [(r["mics"], v) for r in m for v in r.get("random_a") or [] if v < 50]
        if rr:
            a2.plot([a for a, _ in rr], [v for _, v in rr], "s", mfc="none", color=T.series[2], label="measured, random micrographs")
        far = [(r["mics"], [v for v in r.get("random_a") or [] if v >= 50]) for r in m]
        far = [(a, v) for a, v in far if v]          # (one mark per count; a random set past 50 Å would flatten the rest)
        if far:
            top = max([v for _, v in rr] + [r["best_a"] for r in m]) * 1.12
            a2.plot([a for a, _ in far], [top] * len(far), "^", mfc="none", color=T.series[2], label="random, off the scale",
                    gid="hover:" + "|".join(f"{a:,} micrographs: " + ", ".join(f"{x:.0f}" for x in v) + " Å (off the scale)" for a, v in far))
            for a, v in far:
                a2.annotate(", ".join(f"{x:.0f}" for x in v) + " Å", (a, top), xytext=(0, 6), textcoords="offset points",
                            ha="center", fontsize=7.5, color=T.ink2)
    if n_set:
        a2.axvline(n_set, color=T.series[1], ls="--", lw=1.0)
    a2.set(xlabel="micrographs, ranked", ylabel="resolution (Å)")
    a2.set_xscale("log")
    grid_y(a2)
    if a2.lines:
        a2.legend(loc="upper right", fontsize=8)
    title(fig, "Best micrographs", f"{tag} · resolution at fixed poses (corrected masked FSC 0.143)")
    warnings_text(fig, list(warnings or []))
    fig.savefig(path)
    plt.close(fig)


# ------------------------------------------------------------------------------------------------------------ the job
def best_job(project: Project, particles, poses, extracted, scores, s: BestMicrographsSettings, label: str = "") -> Job:
    """particles: the good particles (a refinement, one class of it, a Select of one); poses: the job whose poses are
    measured (default the particles job's); extracted: a particle job counted as "extracted" per micrograph (default:
    the extraction behind the particles); scores: a MapScore job whose P(real) weighs the particles."""
    from .jobinputs import holds
    from .jobs import mask_jobs
    from .reconstruct import default_poses
    if s.rank not in RULES:
        raise ValueError(f"rank {s.rank!r}: {' or '.join(RULES)}")
    if int(s.n_best) < 0 or int(s.min_good) < 0 or int(s.purge_below) < 0:
        raise ValueError("n_best, min_good and purge_below are counts (>= 0)")
    p = project.job(particles)
    q = project.job(poses) if poses not in (None, "", 0) else default_poses(project, p)
    if q is None or "poses" not in holds(project, q):
        raise ValueError(f"Best micrographs needs the good particles with their poses: {p.name} has none (give a "
                         f"refinement, one class of it, or a Select of one)")
    sc = project.job(scores) if scores not in (None, "", 0) else None
    if sc is not None and sc.type != "MapScore":
        raise ValueError(f"{sc.name} is not a MapScore job")
    xj = project.job(extracted) if extracted not in (None, "", 0) else None
    from .particlecurve import resolve_sym
    sym = resolve_sym(project, s, q) if s.measure else (str(s.sym or "").upper())
    ins = [p, q] + [j for j in (xj, sc) if j is not None] + (mask_jobs(project, s.mask) if s.measure else [])
    ins = [j for i, j in enumerate(ins) if j.id not in [x.id for x in ins[:i]]]
    mc = behind(project, p)["mc"]
    return project.new_job("BestMicrographs", dict(params_of(s), sym=sym, particles=p.id, poses=q.id, micrographs=mc.id,
                                                   extracted=xj.id if xj else 0, scores=sc.id if sc else 0),
                           ins, label or (f"n{s.n_best}" if s.n_best else f"min{s.min_good}") + f"_of{q.id:03d}")


def _set_summary(df: pd.DataFrame, order, ids, pred: dict, s) -> dict:
    inset = np.isin(df["movie_id"].to_numpy(np.int64), ids)
    good = int(df["good"].to_numpy()[inset].sum())
    d = line_d(pred, good) if good else None
    return dict(set_micrographs=int(inset.sum()), set_particles=good, set_rule=s.rank, n_best=int(s.n_best),
                min_good=int(s.min_good), set_predicted_a=round(d, 2) if d else None,
                set_picks=int(np.nansum(df["picks"].to_numpy(float)[inset])) if "picks" in df else None)


def _write_set(project: Project, job: Job, mc: Job, ids, s, log=print) -> dict:
    data = dict(version=1, micrographs=mc.id, movie_ids=[int(m) for m in ids], n_best=int(s.n_best),
                min_good=int(s.min_good), rule=s.rank, made=time.time())
    p = job.out(SET)
    tmp = f"{p}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    pathmap.replace(tmp, p)
    files = {}
    if len(ids):
        try:
            from .export import _relion_micrographs
            files["relion"] = project.rel(_relion_micrographs(project, mc, movies=[int(m) for m in ids], into=job, prefix="best_"))
        except Exception as e:                       # noqa: BLE001 - the set stands without its RELION file
            log(f"[best] RELION file not written: {e}")
    return files


def _write_csv(path: str, df: pd.DataFrame, order: np.ndarray, ids):
    out = df.iloc[order].copy()
    out.insert(0, "rank", np.arange(1, len(out) + 1))
    out["in_set"] = np.isin(out["movie_id"].to_numpy(np.int64), ids)
    out.to_csv(path, index=False, float_format="%.5g")


def _purge_ids(df: pd.DataFrame, ids, below: int, outside: bool) -> np.ndarray:
    g = df["good"].to_numpy()
    m = df["movie_id"].to_numpy(np.int64)
    take = g < int(below) if below else np.zeros(len(df), bool)
    if outside:
        take |= ~np.isin(m, ids)
    return m[take]


@logged
def run_best(project: Project, job, log=print) -> dict:
    job = project.job(job)
    s = settings_of(job, BestMicrographsSettings)
    t_start = time.perf_counter()
    if job.params.get("from_job"):                  # a set made from another job's ranking (set_choice): no measuring
        return _run_copy(project, job, log)
    ch = _chain(project, job)
    df, gp = micrograph_table(project, job, log)
    order = ranked(df, s.rank)
    g = df["good"].to_numpy()[order].astype(float)
    total = float(g.sum())
    if total <= 0:
        raise ValueError(f"no good particles of {ch['pj'].name} lie on the micrographs of {ch['mc'].name}")
    cum = np.cumsum(g)
    share = cum / total
    ids = choose(df, order, s.n_best, s.min_good)
    n_set = len(ids)
    log(f"[best] {len(df):,} micrographs of {ch['mc'].name}, {int(total):,} good particles on "
        f"{int((df['good'] > 0).sum()):,}; set: {n_set:,} micrographs ({s.rank}, n_best {s.n_best}, min_good {s.min_good})")
    warnings = []
    meas = None
    if s.measure:
        meas = _measure(project, job, s, df["movie_id"].to_numpy(np.int64)[order], n_set, log)
    # the line: through this job's random subsets, else a B from elsewhere anchored at the full set
    pred = {}
    fit = (meas or {}).get("fit") or {}
    if fit.get("m") and fit["m"] > 0:
        pred = dict(m=fit["m"], c=fit["c"], b_a2=fit.get("b_a2"), b_se_a2=fit.get("b_se_a2"),
                    source=f"random micrograph subsets of this job ({len(fit.get('used_counts', []))} counts)")
    else:
        b, src = _fallback_b(project, ch["qj"], s.classes)
        d0 = (meas or {}).get("full_a") or (project.summary_of(ch["qj"]).get("resolution_a"))
        n0 = (meas or {}).get("full_particles") or int(total)
        if b and d0:
            m = 2.0 / b
            pred = dict(m=m, c=1 / float(d0) ** 2 - m * math.log(n0), b_a2=b, b_se_a2=None, source=src + f", anchored at "
                        f"{float(d0):.2f} Å with {n0:,} particles")
        elif fit.get("why_no_fit") or s.measure:
            warnings.append("No line for predicted resolutions: " + (fit.get("why_no_fit") or "no B from this job, a "
                            "Particles vs resolution job or a sharpened map") + ".")
    if meas and meas["rows"]:
        better = [r for r in meas["rows"] if r.get("best_a") and r.get("random_a")]
        if better:
            gain = [np.mean(r["random_a"]) - r["best_a"] for r in better]
            meas["best_vs_random_a"] = round(float(np.median(gain)), 3)
    summ = dict(micrographs=int(len(df)), micrographs_with_good=int((df["good"] > 0).sum()), good_particles=int(total),
                picks=int(np.nansum(df["picks"])) if "picks" in df else None, rank=s.rank, weight=gp["weight_source"],
                particles_job=ch["pj"].name, poses=ch["qj"].name, micrographs_job=ch["mc"].name,
                picks_job=ch["picks"].name if ch["picks"] is not None else None)
    for sh in SHARES:
        k = holding(share, sh)
        summ[f"mics_{int(sh * 100)}"] = k
        summ[f"mics_{int(sh * 100)}_pct"] = round(100 * k / len(df), 1)
    zero = int((df["good"] == 0).sum())
    summ["micrographs_without_good"] = zero
    summ.update(_set_summary(df, order, ids, pred, s))
    summ["prediction"] = {k: (round(v, 6) if isinstance(v, float) else v) for k, v in pred.items()} if pred else None
    if meas:
        summ["measured"] = {k: v for k, v in meas.items() if k != "fit"}
        r = next((r for r in meas["rows"] if r["mics"] and n_set and r["particles"] == summ["set_particles"]), None)
        if r is None and n_set == summ["micrographs_with_good"]:
            summ["set_measured_a"] = meas["full_a"]
        elif r is not None:
            summ["set_measured_a"] = r["best_a"]
        summ["full_set_resolution_a"] = meas["full_a"]
        # (Particles vs resolution measured the optimism: 0.3 A at 250 particles on beta-gal, about 1 A at 400 - 10,000
        # on HCN1)
        summ["note_fixed_poses"] = ("Measured at the refinement's fixed poses: a subset reads finer than a new refinement "
                                    "of it would. Compare best-first against random at the same particle count, since "
                                    "both carry the same optimism.")
    # features: where the good particles come from
    try:
        rep = mf.report(df, "good", int(s.seed))
        sug = mf.suggest(df, rep, "good")
        if sug["limits"]:
            d = line_d(pred, sug["kept_good"]) if pred else None
            sug["predicted_a"] = round(d, 2) if d else None
        summ["features"] = dict(verdict=rep["verdict"], says=rep["says"], where=rep["where"],
                                best_r2_cv=rep["best_r2_cv"], top=[dict(name=r["name"], r2_cv=r["r2_cv"], rho=r["rho"])
                                                                   for r in rep["features"][:5]],
                                suggested=sug["lines"], suggested_kept=[sug["kept_micrographs"], sug["kept_good"]])
    except Exception as e:                           # noqa: BLE001 - the ranking stands without the analysis
        log(f"[best] feature analysis failed: {type(e).__name__}: {e}")
        rep, sug = None, None
    # the purge's dry run (nothing moves in a job)
    pids = _purge_ids(df, ids, s.purge_below, s.purge_outside)
    from .storage import plan_purge
    plan = plan_purge(project, pids, by=job.id)
    lost = int(df["good"].to_numpy()[np.isin(df["movie_id"].to_numpy(np.int64), pids)].sum())
    summ["purge"] = dict(below=int(s.purge_below), outside=bool(s.purge_outside), micrographs=int(len(pids)),
                         good_lost=lost, files=plan["files"], bytes=plan["bytes"], raw_bytes=plan["raw_bytes"],
                         refused=plan["refused"], by_kind=plan["by_kind"])
    if zero:
        summ["purge"]["without_good"] = zero
    # files
    files = _write_set(project, job, ch["mc"], ids, s, log)
    _write_csv(job.out("bestmics.csv"), df, order, ids)
    data = dict(version=1, columns={c: df[c].tolist() for c in df.columns}, order=order.tolist(),
                cumulative=cum.tolist(), prediction=pred or None, measured=(meas or {}).get("rows", []),
                features=rep, suggestion=sug, full=dict(a=(meas or {}).get("full_a"), particles=(meas or {}).get("full_particles")))
    _dump(job.out(DATA), mf.nan_to_none(data))
    figure(job.out("best_micrographs.png"), cum, pred, (meas or {}).get("rows", []), n_set,
           f"{job.name} · {int(total):,} good particles on {len(df):,} micrographs", warnings)
    summ.update(files=files, figures=["best_micrographs.png"], warnings=warnings,
                seconds=round(time.perf_counter() - t_start, 1))
    log(f"[best] {summ['mics_50']:,} / {summ['mics_80']:,} / {summ['mics_90']:,} micrographs hold 50 / 80 / 90 % of the "
        f"good particles; dry-run purge: {len(pids):,} micrographs, {plan['bytes'] / 1e9:.2f} GB in the project "
        f"(+ {plan['raw_bytes'] / 1e9:.2f} GB raw movies)")
    project.set_status(job, "finished", mf.nan_to_none(summ))
    return summ


def _dump(path: str, obj):
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, separators=(",", ":"))
    pathmap.replace(tmp, path)


def data_of(job: Job) -> dict:
    p = job.find(DATA)
    if p is None:
        raise ValueError(f"{job.name} has no ranking yet")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def table_of(job: Job) -> tuple[pd.DataFrame, np.ndarray, dict]:
    d = data_of(job)
    df = pd.DataFrame({k: (np.asarray([np.nan if v is None else v for v in c], float)
                           if c and all(v is None or isinstance(v, (int, float)) for v in c) else c)
                       for k, c in d["columns"].items()})
    df["movie_id"] = df["movie_id"].astype(np.int64)
    return df, np.asarray(d["order"], np.int64), d


def _run_copy(project: Project, job: Job, log=print) -> dict:
    """A set made from another job's ranking at other n_best / min_good: its files copied, the set and summary new."""
    s = settings_of(job, BestMicrographsSettings)
    src = project.job(job.params["from_job"])
    df, _, d = table_of(src)
    order = ranked(df, s.rank)
    ids = choose(df, order, s.n_best, s.min_good)
    mc = project.job(_set_data(src)["micrographs"])
    summ = dict(project.summary_of(src))
    pred = d.get("prediction") or {}
    summ.update(_set_summary(df, order, ids, pred, s))
    summ["from_job"] = src.name
    summ["files"] = _write_set(project, job, mc, ids, s, log)
    _write_csv(job.out("bestmics.csv"), df, order, ids)
    d = dict(d, order=order.tolist(), cumulative=np.cumsum(df["good"].to_numpy(float)[order]).tolist())
    _dump(job.out(DATA), d)
    summ.pop("figures", None)
    log(f"[best] the set of {src.name} at n_best {s.n_best}, min_good {s.min_good}: {len(ids):,} micrographs")
    project.set_status(job, "finished", mf.nan_to_none(summ))
    return summ


# ----------------------------------------------------------------------------------------- the set as an input
def _set_data(job: Job) -> dict:
    p = job.find(SET)
    if p is None:
        raise ValueError(f"{job.name} has no micrograph set yet")
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


_acc: dict = {}


def accepted(project: Project, job, movie_id: int) -> bool:
    """Is this micrograph in the job's set (curate.accepted for a Best micrographs job)?"""
    if not isinstance(job, Job):
        job = project.job(job)
    if job.status != "finished":
        raise ValueError(f"{job.name} has not run yet")
    p = job.find(SET)
    key = (os.path.realpath(project.root), job.id)
    stamp = os.stat(p).st_mtime_ns if p else 0
    hit = _acc.get(key)
    if hit is None or hit[0] != stamp:
        hit = (stamp, set(int(m) for m in _set_data(job)["movie_ids"]))
        if len(_acc) > 16:
            _acc.clear()
        _acc[key] = hit
    return int(movie_id) in hit[1]


def _started_users(project: Project, job: Job) -> list[str]:
    """Jobs that started with this job as an input (its set is theirs now); copies made from its ranking do not count."""
    from .scheduler import resumes_from
    out = []
    for d in project.dependents(job):
        j = project.job(d)
        if j.status in ("queued", "waiting", "cancelled", "deleted") and not resumes_from(j):
            continue                                 # (a stopped picker keeps what it picked of this set: in use)
        if j.type == "BestMicrographs" and int(j.params.get("from_job") or 0) == job.id:
            continue
        if j.type == "Select" and int(j.params.get("best_of") or 0) == job.id:
            continue                                 # (a particle subset names its own micrographs)
        out.append(d)
    return out


def set_choice(project: Project, job, n_best: int, min_good: int | None = None, log=print) -> Job:
    """The set at another n: this job's set changed in place while no job that uses it has started, else a new Best
    micrographs job made from this one's ranking (no measuring, a second). Returns the job holding the set."""
    job = project.job(job)
    s = settings_of(job, BestMicrographsSettings)
    n_best = int(n_best)
    min_good = s.min_good if min_good is None else int(min_good)
    if n_best < 0 or min_good < 0:
        raise ValueError("n and min_good are counts (>= 0)")
    if job.status != "finished":
        raise ValueError(f"{job.name} has not finished")
    if not _started_users(project, job):
        df, _, d = table_of(job)
        s2 = replace(s, n_best=n_best, min_good=min_good)
        order = ranked(df, s2.rank)
        ids = choose(df, order, n_best, min_good)
        project.update_params(job, n_best=n_best, min_good=min_good)
        summ = dict(project.summary_of(job))
        summ.update(_set_summary(df, order, ids, d.get("prediction") or {}, s2))
        meas = summ.get("measured") or {}
        r = next((r for r in meas.get("rows", []) if r.get("particles") == summ["set_particles"]), None)
        summ["set_measured_a"] = r["best_a"] if r else (meas.get("full_a") if summ["set_micrographs"] == summ.get("micrographs_with_good") else None)
        summ["files"] = _write_set(project, job, project.job(_set_data(job)["micrographs"]), ids, s2, log)
        _write_csv(job.out("bestmics.csv"), df, order, ids)
        project.write_summary(job, mf.nan_to_none(summ))
        return project.job(job.id)
    p = dict(params_of(s), n_best=n_best, min_good=min_good, measure=False)
    new = project.new_job("BestMicrographs", dict(p, sym=job.params.get("sym", ""), particles=job.params["particles"],
                                                  poses=job.params["poses"], micrographs=job.params["micrographs"],
                                                  extracted=job.params.get("extracted", 0),
                                                  scores=job.params.get("scores", 0), from_job=job.id),
                          [job], f"n{n_best}_from{job.id:03d}" if n_best else f"min{min_good}_from{job.id:03d}")
    run_best(project, new, log=log)
    return project.job(new.id)


def _set_uids(project: Project, job: Job, ids) -> tuple[np.ndarray, np.ndarray]:
    gp = good_particles(project, job)
    from .storage import purged_movies
    gone = purged_movies(project)
    on = np.isin(gp["movie"], np.asarray(ids, np.int64)) & ~np.isin(gp["movie"], np.fromiter(gone, np.int64, len(gone)))
    return gp["uid"][on], gp["uid"][~on]


def subset(project: Project, job, n_best: int | None = None, min_good: int | None = None, label: str = "") -> Job:
    """A Select of the good particles on the set's micrographs (n_best / min_good: of another n, not changing the set),
    with the refinement's poses (source = the poses job), the others its rejected ones. Purged micrographs are out."""
    job = project.job(job)
    s = settings_of(job, BestMicrographsSettings)
    if n_best is None and min_good is None:
        ids = np.asarray(_set_data(job)["movie_ids"], np.int64)
        n_best = s.n_best
    else:
        df, _, _ = table_of(job)
        ids = choose(df, ranked(df, s.rank), s.n_best if n_best is None else int(n_best),
                     s.min_good if min_good is None else int(min_good))
    keep, rest = _set_uids(project, job, ids)
    if not len(keep):
        raise ValueError("no good particles on those micrographs")
    qj = project.job(job.params["poses"])
    what = (f"{len(keep):,} good particles of {project.job(job.params['particles']).name} on the best "
            f"{len(ids):,} micrographs ({job.name})")
    sel = project.select(qj, keep, label=label or f"best{len(ids)}_of{job.id:03d}", note=what, inputs=(job,), rejected=rest)
    project.update_params(sel, best_of=job.id, **({"classes": list(s.classes)} if len(s.classes) == 1 else {}))
    return project.job(sel.id)


def refine(project: Project, job, n_best: int | None = None, min_good: int | None = None, label: str = "") -> dict:
    """subset(), then a Refine3D of it queued (from the refinement's poses and half maps; its symmetry)."""
    from .scheduler import queue_job
    job = project.job(job)
    sel = subset(project, job, n_best, min_good)
    qj = project.job(job.params["poses"])
    from .symalign import applied_sym
    sym = applied_sym(project, qj, "") or job.params.get("sym") or "C1"
    rj = queue_job(project, "Refine3D", {"particles": sel.id}, {"sym": sym}, label or f"best{sel.params.get('particles', '')}_of{job.id:03d}")
    return dict(select=sel.name, refine=rj.name, particles=int(project.summary_of(sel).get("particles") or 0))


# ------------------------------------------------------------------------------------------------------ purge
def purge_ids(project: Project, job, below: int | None = None, outside: bool | None = None, n_best: int | None = None,
              min_good: int | None = None) -> tuple[np.ndarray, dict]:
    """Movie ids a purge would take (fewer than `below` good particles, or outside the set at n_best / min_good) and
    what they hold: micrographs, good particles lost."""
    job = project.job(job)
    s = settings_of(job, BestMicrographsSettings)
    df, order, _ = table_of(job)
    below = s.purge_below if below is None else int(below)
    outside = s.purge_outside if outside is None else bool(outside)
    ids = choose(df, order, s.n_best if n_best is None else int(n_best), s.min_good if min_good is None else int(min_good))
    pids = _purge_ids(df, ids, below, outside)
    on = np.isin(df["movie_id"].to_numpy(np.int64), pids)
    return pids, dict(micrographs=int(len(pids)), good_lost=int(df["good"].to_numpy()[on].sum()),
                      picks_lost=int(np.nansum(df["picks"].to_numpy(float)[on])) if "picks" in df else None,
                      below=below, outside=outside)


def purge_plan(project: Project, job, below=None, outside=None, n_best=None, min_good=None,
               kinds=("micrograph", "stack", "cache"), raw: bool = False) -> dict:
    """The dry run of a purge (nothing moves): storage.plan_purge of purge_ids'."""
    from .storage import plan_purge, purged_movies
    pids, info = purge_ids(project, job, below, outside, n_best, min_good)
    gone = purged_movies(project)
    fresh = [int(m) for m in pids if int(m) not in gone]
    out = plan_purge(project, fresh, kinds, raw, by=project.job(job).id)
    out.update(info, already=int(len(pids) - len(fresh)), micrographs=len(fresh))
    return out


def purge(project: Project, job, confirm, below=None, outside=None, n_best=None, min_good=None,
          kinds=("micrograph", "stack", "cache"), raw: bool = False, log=print) -> dict:
    """Move the files of the micrographs purge_ids names into a quarantine (storage.quarantine): confirm = the number
    of micrographs, typed by the user. Restore or empty it later (restore / empty below)."""
    from .storage import purged_movies, quarantine, quarantines
    job = project.job(job)
    pids, info = purge_ids(project, job, below, outside, n_best, min_good)
    gone = purged_movies(project)
    fresh = [int(m) for m in pids if int(m) not in gone]
    k = 1 + sum(1 for q in quarantines(project) if q["tag"].startswith(job.name))
    out = quarantine(project, fresh, f"{job.name}_{k}", confirm, kinds, raw, job_id=job.id, log=log)
    out.update(info)
    return out


# ----------------------------------------------------------------------------------- the features' limits, applied
def _suggestion(job: Job) -> dict:
    sug = data_of(job).get("suggestion") or {}
    if not sug.get("limits"):
        raise ValueError(f"{job.name}: no micrograph feature predicts the yield well enough for limits "
                         f"(nothing to apply)")
    return sug


def curate_from_features(project: Project, job, mode: str = "review") -> dict:
    """A Curate job of the MotionCtf job's micrographs with the default limits and the suggested ones over them,
    queued (mode review: it waits for the user's pass through the micrographs)."""
    from .curate import CurateSettings, default_limits, settings_for
    from .scheduler import queue_job
    job = project.job(job)
    sug = _suggestion(job)
    if not sug.get("curate"):
        raise ValueError("the suggested limits are on values a Curate job does not limit")
    mcj = project.job(int(job.params["micrographs"]))
    lim = default_limits(bool(mcj.params.get("stain")))
    for k, (lo, hi) in sug["curate"].items():
        a, b = (list(lim.get(k) or [None, None]) + [None, None])[:2]
        lim[k] = [lo if lo is not None else a, hi if hi is not None else b]
    st = dict(settings_for(lim), mode=mode if mode in ("review", "auto") else "review")
    CurateSettings(**{k: v for k, v in st.items() if k in CurateSettings.__dataclass_fields__})   # (a bad value fails here)
    mc = int(job.params["micrographs"])
    cj = queue_job(project, "Curate", {"micrographs": mc}, st, f"features_of{job.id:03d}")
    return dict(job=cj.name, id=cj.id, limits=sug["curate"], lines=sug["lines"],
                kept_micrographs=sug["kept_micrographs"], kept_good=sug["kept_good"])


def live_gate(project: Project, job) -> dict:
    """The suggested limits as the Live session's gate rules (those on the same values replaced, others kept)."""
    from . import livesession as ls
    job = project.job(job)
    sug = _suggestion(job)
    if not sug.get("gate"):
        raise ValueError("the suggested limits are on values the Live gate does not read")
    if not os.path.exists(ls.path(project)):
        raise ValueError("this project has no Live session")
    old = ls.load(project)["stages"]["gate"]["options"].get("rules") or []
    cols = {g["col"] for g in sug["gate"]}
    rules = [r for r in old if r.get("col") not in cols] + [dict(g) for g in sug["gate"]]
    ls.set_stage(project, "gate", options={"rules": rules})
    return dict(rules=rules, lines=sug["lines"])


def key(s: dict) -> str:
    if not s.get("micrographs"):
        return ""
    t = f"{s.get('set_micrographs', 0):,} of {s['micrographs']:,} micrographs"
    if s.get("set_measured_a") or s.get("set_predicted_a"):
        t += f" · {s.get('set_measured_a') or s.get('set_predicted_a'):.2f} Å"
    return t


def spec():
    """The BestMicrographs entry of jobs.registry()."""
    from .jobs import _IMPORTED, _PARTICLES, _POSES_CLS, _TM
    from .jobspec import Input, JobSpec
    return JobSpec("BestMicrographs", "which micrographs gave the good particles: a ranking, the best n as a micrograph "
                   "set with the resolution their particles reach (predicted and measured at fixed poses, against "
                   "random micrographs), what micrograph features go with a high yield, and a dry run of purging the "
                   "micrographs that gave (almost) nothing",
                   BestMicrographsSettings,
                   (Input("particles", _PARTICLES, kind="particles",
                          doc="the good particles: a refinement (its particles and poses), one class of it, a Select of one"),
                    Input("poses", _POSES_CLS + _IMPORTED + _TM, optional=True, kind="poses",
                          doc="the 3D poses, matched by particle uid (default: the particles job's)"),
                    Input("extracted", ("Extract", "Select", "Polish", "CtfRefine", "ParticleSets"), optional=True,
                          kind="job", doc="the particles counted as extracted per micrograph (default: the extraction "
                                          "behind the good particles)"),
                    Input("scores", ("MapScore",), optional=True, kind="job",
                          doc="a MapScore job: its P(real) weighs each particle in the quality ranking")),
                   best_job, run_best, key=key, figures=("best_micrographs.png",), holds=("micrographs",))
