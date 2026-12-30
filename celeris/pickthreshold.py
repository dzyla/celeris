# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A picking job's threshold changed on the job itself (the Pick page's threshold slider and Apply; DeepPick,
FilamentNet and TemplateMatch pages the same), never by a new job - a new Pick job per change would duplicate the picks, and
none of the copies would follow the micrographs still coming.

The job's parameters hold the threshold (threshold, region_filter / region_min = the P(ice) limit) and its record:
threshold_rev (int, +1 per change), threshold_t (when), threshold_history (the values before each change: Undo),
threshold_applied {rev, n, t} (the rev its stored candidates were last re-flagged at). Every candidate stays in the
picks table; a change re-flags `keep` (and the catalog's n_kept / threshold per micrograph) from the stored scores and
filter columns - no picking again. Who writes:

  running job      the dashboard only writes the parameters (Project.set_params: one statement, the job's own writes of
                   other keys stay); the job, before writing each micrograph (job_write), re-reads them: a micrograph
                   made at an older rev gets the new keep, and while threshold_applied lags threshold_rev it re-flags
                   every micrograph so far (reflag). The job is the one writer of its rows.
  not running      the dashboard re-flags at once (set_threshold), under the job's threshold lock, which the job takes
                   for every micrograph it writes and at its end (catch_up): a job resumed or started meanwhile waits,
                   then sees the new rev.

A finished job some started job used (an Extract cut particles from its picks): the change is refused until the user
chooses (choice): "here" (the same job; the particles already cut stay as they are, micrographs extracted later use the
new keep) or "new" (a new picking job). A running / following Extract needs no choice: what it has
extracted stays, what it extracts next uses the new keep (both pages say so: users / extract_note).

Each mode's threshold has its own field, never read from another's: the automatic z of each micrograph (column auto_th
of its candidates, float64 in tables made since; a candidate without one has none - nothing is kept "automatic" there),
a fixed z (params threshold), the FDR's snr cut (the whole job's, tmfdr: given to keep_for as params _fdr_cut). The
catalog's threshold column says what a micrograph's keep was made with; it is never read back as a threshold.
threshold_for gives the one that applies; keep_for, so reflag, a running job's write, preview and the pages' payloads,
keep by it.

Rules (params `rules`, ParticleSets' form: {col, min, max} or "log_p >= 8", "ice_a 0..800"): ranges on the candidates'
other values, kept or changed the same way (set_threshold rules=; history and Undo carry them). A TemplateMatch job's
values are its picks table's columns and tm2d.PICK_COLUMNS (the search's statistics at the pick, its micrograph's CTF fit
and ice; made from the stored columns for jobs that ran before they were stored: with_rule_columns). A rule on a value a
candidate does not have (NaN) leaves it out."""
from __future__ import annotations

import math
import os
import threading
import time
from contextlib import contextmanager

import numpy as np

from . import flocks as fcntl
from .project import Job, Project

TYPES = ("Pick", "DeepPick", "FilamentNet", "TemplateMatch", "TomoPick")
HISTORY_MAX = 20                                     # earlier thresholds kept (Undo goes back one at a time)
STARTED = ("running", "finished", "failed")          # a job that used the picks (cancelled: only if it had started)

_held = threading.local()
_tlocks: dict = {}
_tl = threading.Lock()


@contextmanager
def lock(job: Job):
    """The job's threshold lock: an flock on data/NNN/.threshold.lock (every process), re-entrant in one thread. Held
    while the picks table and its catalog rows are re-flagged, and by the job while it writes a micrograph."""
    path = os.path.join(job.data_path, ".threshold.lock")
    depth = getattr(_held, "d", None)
    if depth is None:
        depth = _held.d = {}
    if depth.get(path):
        depth[path] += 1
        try:
            yield
        finally:
            depth[path] -= 1
        return
    with _tl:
        tl = _tlocks.setdefault(path, threading.Lock())
    with tl:
        os.makedirs(job.data_path, exist_ok=True)
        fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o666)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            depth[path] = 1
            try:
                yield
            finally:
                depth[path] = 0
                fcntl.flock(fd, fcntl.LOCK_UN)
        finally:
            os.close(fd)


# ------------------------------------------------------------------------------------------------- the values
def kind(job: Job) -> str:
    """tm (TemplateMatch: z-scores), fil (filament segments: whole filaments by their score), tomo (TomoPick: per tilt
    series, tomo_pick.reflag) or blob (every other picker: blob, templates, learned)."""
    if job.type == "TemplateMatch":
        return "tm"
    if job.type == "TomoPick":
        return "tomo"
    return "fil" if float(job.params.get("filament_width_a") or 0) > 0 else "blob"


def _rev(params: dict) -> int:
    return int(params.get("threshold_rev") or 0)


def _mrev(params: dict) -> int:
    return int(params.get("membrane_rev") or 0)


def _applied(params: dict) -> int:
    a = params.get("threshold_applied")
    return int(a.get("rev", 0)) if isinstance(a, dict) else 0


def pending(job: Job) -> bool:
    """A change saved that its stored candidates do not show yet (a running job applies it before its next
    micrograph)."""
    return _applied(job.params) < _rev(job.params)


def rules_of(params: dict) -> list[dict]:
    """The rules of a job's parameters as {col, min, max} (particlesets.parse_rules)."""
    from .particlesets import parse_rules
    return parse_rules(params.get("rules") or ())


def rules_mask(rules: list, z: dict) -> np.ndarray:
    """Candidates inside every rule's range ({col, min, max}; a missing bound is open; NaN or a missing column: out)."""
    n = len(z["score"]) if "score" in z else len(z.get("xy_a", ()))
    keep = np.ones(n, bool)
    for r in rules or ():
        if r["col"] not in z:
            keep[:] = False
            continue
        v = np.asarray(z[r["col"]], np.float64)
        ok = np.isfinite(v)
        if r.get("min") is not None:
            ok &= v >= float(r["min"])
        if r.get("max") is not None:
            ok &= v <= float(r["max"])
        keep &= ok
    return keep


def rule_columns(project: Project, job: Job) -> list[str]:
    """The values a job's rules can name: its picks table's numeric columns (not positions / bookkeeping) and, for a
    TemplateMatch job, tm2d.PICK_COLUMNS (made for older tables)."""
    try:
        have = list(project.table(job, "picks").columns)
    except Exception:                                # noqa: BLE001 - nothing picked yet
        have = []
    skip = {"x_a", "y_a", "keep", "auto_th", "inside", "noise_ok", "learned_ok", "mrev", "movie"}
    out = [c for c in have if c not in skip]
    if job.type == "TemplateMatch":                  # (also while it runs and has written nothing yet)
        from .tm2d import PICK_COLUMNS
        out += [c for c in ("cc", "local_mean", "local_std", "defocus_offset") + PICK_COLUMNS if c not in out]
    return out


def page_columns(project: Project, job: Job) -> list[str]:
    """The values a TemplateMatch page gets for its Filters / colours (jobview.pick_stats, micview.picks_of): the
    search's values at each pick (cc, local mean / sd, defocus offset, tm2d.PICK_COLUMNS) and any other column the
    job's rules name. pickrules.js counts a pick whose rule column the page lacks as out, so a rule the server takes
    (defocus_offset >= 200, given through MCP) showed every pick left out."""
    from .tm2d import PICK_COLUMNS
    out = ["cc", "local_mean", "local_std", "defocus_offset"] + [c for c in PICK_COLUMNS]
    out += [r["col"] for r in rules_of(job.params) if r["col"] != "score"]
    return list(dict.fromkeys(out))


def with_rule_columns(project: Project, job: Job, z: dict, rules=None) -> dict:
    """z with the values its rules name that a TemplateMatch job's older picks table lacks (tm2d.stat_columns: from
    cc, local_mean, local_std and score; the micrograph's values by z's movie column). Other jobs: z as it is."""
    want = {r["col"] for r in (rules if rules is not None else rules_of(job.params))}
    if job.type != "TemplateMatch" or not want or want <= set(z):
        return z
    from . import tm2d
    mics = None
    if want & set(tm2d.MIC_COLUMNS) and "movie" in z:
        try:
            mics = tm2d.mic_values(project, int(job.params["micrographs"]))     # (kept until its rows change)
        except (KeyError, ValueError):
            mics = {}
    n_trials = float((project.summary_of(job) or {}).get("trials") or 0) or float(job.params.get("trials") or 1.0)
    return dict(z, **tm2d.stat_columns(z, n_trials, mics))


def rule_values(project: Project, job: Job, z: dict, params: dict | None = None) -> dict:
    """z (stored candidates: score ..., movie, x_a, y_a) with every value keep_for reads under params (default the
    job's): the columns the rules name (with_rule_columns) and, while a P(ice) limit is on, the region column where z
    has none or NaN (regionview.column_for). The one place for both reflag and a running TemplateMatch's
    write_micrograph: they drifted apart once (a P(ice) limit set during a run went unapplied to later micrographs,
    the region column missing there)."""
    p = job.params if params is None else params
    z = with_rule_columns(project, job, z, rules_of(p))
    if _limit(job, p) <= 0 or not len(z.get("score", ())):     # (a table with no micrograph yet has no columns)
        return z
    reg = np.asarray(z["region"], np.float32) if "region" in z else None
    miss = np.ones(len(z["score"]), bool) if reg is None else ~np.isfinite(reg)
    if miss.any():                                  # a job that ran without the column, or its micrographs picked before
        from .regionview import column_for          # it (NaN there: tables.py _missing): their region values now
        reg = np.full(len(miss), np.nan, np.float32) if reg is None else reg.copy()
        reg[miss] = column_for(project, job, z["movie"][miss], np.stack([z["x_a"][miss], z["y_a"][miss]], 1),
                               float(p.get("diameter_a") or 0)).astype(np.float32)
        z = dict(z, region=reg)
    return z


def _unmeasured(project: Project, job: Job, rules: list) -> list[str]:
    """The columns of rules that no candidate of the job has a finite value of (a job without picks yet: none)."""
    cols = sorted({r["col"] for r in rules} - {"score"})
    if not cols:
        return []
    try:
        t = project.table(job, "picks")
        have = set(t.columns)
        if not have:
            return []
        z = t.read([c for c in ["score", "cc", "local_mean", "local_std"] + cols if c in have])
    except Exception:                                # noqa: BLE001 - nothing picked yet
        return []
    if not len(z.get("score", ())):
        return []
    z = with_rule_columns(project, job, z, [dict(col=c) for c in cols])
    return [c for c in cols if c in z and not np.isfinite(np.asarray(z[c], np.float64)).any()]


def values(job: Job) -> dict:
    """{threshold, min_ice, rules}: the job's threshold now (None: automatic per micrograph; TemplateMatch's 0 is None),
    its P(ice) limit (0: none) and its rules on other values ({col, min, max}; the key only when it has some)."""
    p = job.params
    th = p.get("threshold")
    if job.type == "TemplateMatch" and th is not None and float(th) == 0:
        th = None
    if kind(job) == "tomo":
        return dict(threshold=None if th is None else float(th), min_ice=0.0)
    from .regions import MIN_ICE
    ice = float(p.get("region_min", MIN_ICE)) if p.get("region_filter") and kind(job) != "fil" else 0.0
    out = dict(threshold=None if th is None else float(th), min_ice=round(ice, 4))
    if job.type == "TemplateMatch" and p.get("threshold_by") is not None:     # (jobs made before it: as before)
        out.update(threshold_by="fdr" if _tm_fdr(p) else "z", fdr=float(p.get("fdr") or 0.05))
    rl = rules_of(p)
    if rl:                                           # (only a job with rules: older histories compare as before)
        out["rules"] = rl
    if kind(job) == "blob":                          # the other limits a blob / template pick's keep reads (keep_for)
        out.update(max_std=_num(p, "max_std", 2.0), max_mean=_num(p, "max_mean", 3.0))
    return out


def _num(params: dict, k: str, default: float) -> float:
    """A limit of the parameters; missing or null (Project.update_params keeps OWNED_KEYS by json_set, which writes a
    null for a key the catalog's row lacks - a TemplateMatch has no max_mean) is the default."""
    v = params.get(k)
    return default if v is None else float(v)


def _tm_fdr(params: dict) -> bool:
    """A TemplateMatch job keeping its picks by the false-discovery rate against its decoys (tmfdr; threshold_by
    "fdr"), not by z."""
    return str(params.get("threshold_by") or "z").lower() == "fdr"


def _limit(job: Job, params: dict) -> float:
    from .regions import MIN_ICE
    if kind(job) == "fil" or not params.get("region_filter"):
        return 0.0
    return float(params.get("region_min", MIN_ICE))


def threshold_for(job: Job, params: dict, auto: float | None) -> tuple[str, float | None]:
    """The threshold that applies to a micrograph's candidates under params, from the mode's own field: ("snr", the
    job's FDR cut params _fdr_cut) for a TemplateMatch kept by the FDR; ("score", the fixed z params threshold);
    ("score", auto) - the micrograph's own automatic threshold (its candidates' auto_th). None: no threshold (TemplateMatch:
    nothing kept; other kinds: their own automatic rule, keep_for)."""
    th = params.get("threshold")
    if kind(job) == "tm":
        if _tm_fdr(params):
            cut = params.get("_fdr_cut")
            return "snr", None if cut is None else float(cut)
        if th is not None and float(th) == 0:
            th = None
    if th is not None:
        return "score", float(th)
    return "score", float(auto) if auto is not None and np.isfinite(auto) else None


def own_automatic(job: Job, params: dict, scores: np.ndarray) -> float:
    """A blob / learned picker's automatic threshold of a micrograph whose candidates have none stored (auto_th): the
    job's own rule - a learned picker's network threshold (params threshold_auto: DeepPick, a Pick re-thresholding
    one), LoG's LOG_THRESHOLD, else the mode of the scores (picking.auto_threshold, the disk route). Never the
    catalog's threshold of the micrograph: a fixed one applied since came back as automatic."""
    from . import picking as pk
    if job.type == "DeepPick" or params.get("learned"):
        a = params.get("threshold_auto")
        if a is not None and np.isfinite(float(a)):
            return float(a)
    elif params.get("blob_shape") == "log":
        return float(pk.LOG_THRESHOLD)
    sc = np.asarray(scores, np.float32)              # (the scores as stored: the mode of float64 ones fell in another
    return float(pk.auto_threshold(sc)) if len(sc) else float("nan")     # histogram bin than the stored ones')


def keep_for(job: Job, params: dict, z: dict, auto: float | None) -> tuple[np.ndarray, float]:
    """(keep, threshold used) of one micrograph's stored candidates z (score, local_std, local_mean, inside, region,
    edge columns) under the parameters params - the rules the job picked with (pipeline.process_movie_pick,
    deeppick, filamentnet, tm2d); auto = this micrograph's automatic threshold (None / nan: picking.auto_threshold of
    its scores, the mode; own_automatic)."""
    from . import picking as pk
    k_ = kind(job)
    sc = np.asarray(z["score"], np.float64)
    n = len(sc)
    ok = np.ones(n, bool)
    if "inside" in z:
        ok &= np.asarray(z["inside"]) > 0
    if "noise_ok" in z and params.get("threshold") is None:   # automatic blob noise_floor (process_movie_pick): a
        ok &= ~(np.asarray(z["noise_ok"]) <= 0)       # floor of the automatic threshold, never of one the user set; NaN
        #                                               (a micrograph picked without the floor: tables.py _missing) none
    if "membrane_ok" in z:                           # Pick membrane avoid / outside / inside (process_movie_pick)
        ok &= np.asarray(z["membrane_ok"]) > 0
    lim = _limit(job, params)
    if lim > 0 and "region" in z:
        ok &= np.asarray(z["region"]) >= lim
    on, th = threshold_for(job, params, auto)
    mean = np.abs(np.asarray(z["local_mean"])) if "local_mean" in z else np.zeros(n)
    max_mean = _num(params, "max_mean", 3.0)
    if on == "snr":                                  # ranked by snr, cut at the job's false-discovery rate (tmfdr):
        th = float("nan") if th is None else th      # the cut of the whole job, given by the caller (reflag,
        snr = np.asarray(z["snr"], np.float64) if "snr" in z else np.full(n, np.nan)    # write_micrograph); none: nothing kept
        k = snr >= th if not np.isnan(th) else np.zeros(n, bool)
    elif k_ == "tm":
        if th is None:
            th = float("nan")
        k = sc >= th if not np.isnan(th) else np.zeros(n, bool)
    elif k_ == "fil":
        from .filament import KEEP_Z, MAX_EDGE
        if th is None:
            th = KEEP_Z if job.type == "Pick" else float(params.get("threshold") or 0.3)
        k = mean <= max_mean
        k &= sc >= th
        if "edge" in z:
            k &= np.asarray(z["edge"]) <= MAX_EDGE
    else:
        if th is None:
            th = own_automatic(job, params, sc[ok])
        std = np.asarray(z["local_std"]) if "local_std" in z else np.zeros(n)
        above = sc >= th
        if "learned_ok" in z and params.get("threshold") is None:   # automatic blob learned_confirm (process_movie_pick):
            above |= np.asarray(z["learned_ok"]) > 0                 # confirmed by the learned picker, kept with the
        #                                                              automatic threshold only (NaN: not confirmed)
        k = above & (std <= _num(params, "max_std", 2.0)) & (mean <= max_mean)
        up = params.get("upper_threshold")
        if up is not None and float(up) > 0:
            k &= sc <= float(up)
    rules = rules_of(params)
    if rules:
        k &= rules_mask(rules, z)
    return k & ok, float(th)


def eligible(job: Job, z: dict, rules: bool = True) -> np.ndarray:
    """Candidates that pass everything but the score and P(ice) limits (inside, contamination, edges, upper
    threshold, the rules): the page counts and draws "kept at threshold t" as eligible & score >= t & region >= limit.
    rules False: without the job's rules (the page applies the rules being edited itself)."""
    p = dict(job.params, threshold=-np.inf, region_filter=False, threshold_by="z")
    if not rules:
        p["rules"] = ()
    if kind(job) == "fil":
        p["threshold"] = -np.inf
    return keep_for(job, p, z, None)[0]


def page_values(a, wide: bool = False) -> list:
    """A column for a page that counts what a threshold keeps itself: each value as the table stores it (float32, as
    its shortest decimal, which the page turns back into that float32 exactly - dash.js storedValues, Math.fround - so
    its v >= t is keep_for's for the same t; rounded to 4 places a z of 10.0000001 read 10.0 and the page kept what
    Apply left out), None for NaN; wide: float64 values as they are (auto_th)."""
    a = np.asarray(a, np.float64 if wide else np.float32)
    v = a.astype(np.float64) if wide else a.astype(str).astype(np.float64)
    fin = math.isfinite                               # (on Python floats: numpy's took half of the function)
    return [x if fin(x) else None for x in v.tolist()]


def auto_thresholds(z: dict) -> np.ndarray:
    """Each candidate's automatic z threshold (float64; NaN: none - nothing kept "automatic" there): its stored auto_th
    alone (module docstring: never another mode's value, never the catalog's). One rule for reflag, preview and the
    pages' payloads (jobview, micview)."""
    n = len(z["score"])
    return np.asarray(z["auto_th"], np.float64).copy() if "auto_th" in z else np.full(n, np.nan, np.float64)


def _segments(movie: np.ndarray):
    """(movie id, start, end) of rows grouped by micrograph, in table order."""
    mv = np.asarray(movie)
    if not len(mv):
        return []
    cut = np.flatnonzero(mv[1:] != mv[:-1]) + 1
    starts = np.r_[0, cut]
    ends = np.r_[cut, len(mv)]
    return [(int(mv[a]), int(a), int(b)) for a, b in zip(starts, ends)]


# ------------------------------------------------------------------------------------------------- re-flagging
def reflag(project: Project, job: Job, log=None, apply_fdr: bool = False) -> dict:
    """Every stored micrograph's keep (and its catalog n_kept / threshold) under the job's parameters now; the
    TemplateMatch poses table's keep and per-micrograph numbers with it; summary numbers; threshold_applied = the rev.
    The caller holds lock(job) and is the job's one writer (the running job itself, or the dashboard when it is not
    running). A running TemplateMatch job with threshold_by fdr is kept by z (its cut moves with every micrograph:
    tmfdr.finish applies it at the end, apply_fdr). Returns {micrographs, candidates, picks}."""
    job = project.job(job.id)
    if kind(job) == "tomo":                          # (its own tables: tilt series, spheres)
        from .tomo_pick import reflag as tomo_reflag
        info = tomo_reflag(project, job, log)
        project.set_params(job, threshold_applied=dict(rev=_rev(job.params), n=info["micrographs"],
                                                       t=round(time.time(), 1)))
        return info
    from . import membranepick as mpk
    if mpk.pending(job):                             # a membrane change first: the micrographs' candidates again
        mpk.reapply(project, job, log)
        job = project.job(job.id)
    p = job.params
    rev = _rev(p)
    tab = project.table(job, "picks")
    z = tab.read()
    if "score" not in z:                             # (no micrograph written yet - a limit applied to a running job
        z = dict(z, score=np.zeros(0, np.float32), movie=np.zeros(0, np.uint32))    # before its first: none to flag)
    z = rule_values(project, job, z, p)              # (rules' values an older TemplateMatch table lacks, P(ice))
    est = None
    if job.type == "TemplateMatch" and _tm_fdr(p) and job.status == "running" and not apply_fdr:
        p = dict(p, threshold_by="z")                # (while it runs: by z, tmfdr.finish at the end)
    if job.type == "TemplateMatch" and _tm_fdr(p):   # the whole job's cut against its decoys (tmfdr), every micrograph
        from . import tmfdr                          # kept by it
        est = tmfdr.job_estimate(project, job, p, z)
        p = dict(p, _fdr_cut=est.get("cut"))
    cat = project.pick_table(job)
    new_keep = np.zeros(len(z["score"]), bool)
    auto_col = auto_thresholds(z)
    rows = []
    for m, a, b in _segments(z["movie"]):
        part = {k: v[a:b] for k, v in z.items() if k != "movie"}
        auto = float(auto_col[a]) if b > a and np.isfinite(auto_col[a]) else None
        k, th = keep_for(job, p, part, auto)
        new_keep[a:b] = k
        rows.append((int(k.sum()), th if np.isfinite(th) else None, job.id, m))
    per = {m: (a, b) for m, a, b in _segments(z["movie"])}
    have_region = "region" in z

    def fn(cols, mv):
        out = dict(cols)
        keep = np.asarray(cols["keep"]).copy()
        reg = np.asarray(cols["region"], np.float32).copy() if "region" in cols else (
            np.full(len(keep), np.nan, np.float32) if have_region else None)
        for m, a, b in _segments(mv):
            r = per.get(m)
            if r is None or r[1] - r[0] != b - a:   # (a shard's rows of a micrograph staged again: not read)
                continue
            keep[a:b] = new_keep[r[0]:r[1]]
            if reg is not None:
                reg[a:b] = z["region"][r[0]:r[1]]
        out["keep"] = keep.astype(bool)
        if reg is not None:
            out["region"] = reg
        return out
    if len(z["score"]) or len(tab.movies()):
        tab.rewrite(fn)
    with project._db() as c:
        c.executemany("UPDATE picks SET n_kept=?, threshold=? WHERE job_id=? AND movie_id=?", rows)
    if job.type == "TemplateMatch":
        _tm_poses(project, job, per, new_keep)
    from .pipeline import _mem_picks                 # the chain's Extract in the job's own process reads these first
    _mem_picks.clear()                               # (this thread's; a GPU worker's holds only the micrograph it is on,
                                                     # whose keep job_write gave it)
    # (micrographs: the catalog's rows, as the run's own summary counts them - one picked with no candidate has a row
    # there and none in the table)
    n_m, n_c, n_k = max(len(rows), len(cat)), int(len(new_keep)), int(new_keep.sum())
    s = dict(project.summary_of(job))
    if s:                                            # the job list's key numbers ("N picks")
        s.update(picks=n_k, micrographs=n_m, candidates=n_c, picks_per_micrograph=round(n_k / max(n_m, 1), 1))
        if job.type == "FilamentNet" and "filaments" in s:      # (its key numbers: kept (micrograph, filament) pairs)
            from .filamentnet import _filament_count
            s["filaments"] = _filament_count(project, job)
        if job.type == "TemplateMatch":             # (a no-cut warning of an earlier keep goes; said again if it holds)
            from . import tmfdr
            s["warnings"] = [w for w in s.get("warnings") or [] if not str(w).startswith(tmfdr.NO_CUT)]
            for k_ in ("z_decoys_kept", "z_fdr_estimate"):
                s.pop(k_, None)
        if est is not None:                          # (the cut is on snr; the summary says so and how it was set)
            s.update(tmfdr.summary_block(est), threshold_by="fdr",
                     threshold=None if est.get("cut") is None else round(float(est["cut"]), 4))
            if est.get("cut") is None and est.get("note"):
                s["warnings"].append(est["note"])
        elif job.type == "TemplateMatch" and ("threshold_by" in s or tmfdr.has_decoys(project, job)):
            s["threshold_by"] = "z"
            if tmfdr.has_decoys(project, job):       # (the z picks' FDR by the same decoys, as they are kept now)
                e_ = tmfdr.job_estimate(project, job, dict(p, threshold_by="z"), z)
                s.update(tmfdr.summary_block(e_))
                s.update(tmfdr.z_estimate(project, job, e_, picks=n_k))
        if "threshold" in s and est is None:         # (back to automatic: the micrographs' median, as at the run's end)
            th_now = values(job)["threshold"]
            if th_now is None:
                ths = project.pick_table(job)["threshold"].to_numpy(np.float64)
                ths = ths[np.isfinite(ths)]
                th_now = round(float(np.median(ths)), 3) if len(ths) else None
            s["threshold"] = th_now
        project.write_summary(job, s)
    if job.type == "TemplateMatch" and {"rot", "tilt"} <= set(z):    # the saved angular distribution of the kept
        try:                                                         # picks (tm.plot.json): the picks kept now
            from . import angdist
            js = job.find("tm.plot.json")
            if js:
                angdist.keep_in_plot_json(js, [angdist.record(np.asarray(z["rot"])[new_keep],
                                                              np.asarray(z["tilt"])[new_keep], "kept picks")],
                                          sym=str(p.get("sym") or ""))
        except Exception as e:                       # a figure never fails a threshold change
            if log:
                log(f"angular distribution: {e!r}")
    if job.type == "Pick" and job.status == "finished" and job.find("micrographs.csv"):   # (the run's end drew them
        from .pipeline import overview                                                    # with the old numbers; a
        try:                                                                              # running job redraws at
            overview(project, job)                                                        # its end)
        except Exception as e:                       # a figure never fails a threshold change
            if log:
                log(f"overview figure: {e!r}")
    project.set_params(job, threshold_applied=dict(rev=rev, n=n_m, t=round(time.time(), 1)))
    if log:
        log(f"threshold {_text(values(job))}: {n_k:,} of {n_c:,} candidates kept on {n_m} micrographs"
            + (f" (snr >= {est['cut']:.3f}: estimated FDR {est['estimate']:.3g} against {est['decoys']} decoys on "
               f"{est['decoy_micrographs']} decoy micrographs)" if est and est.get("cut") is not None else
               f" ({est.get('note')})" if est else ""))
    return dict(micrographs=n_m, candidates=n_c, picks=n_k)


def _tm_poses(project: Project, job: Job, per: dict, keep: np.ndarray):
    """A TemplateMatch job's poses table (rows as its picks table's, micrograph by micrograph) keeps what its picks
    keep, and its per-micrograph numbers (tm_mics.jsonl) are made again from the picks kept now."""
    pt = project.table(job, "particles")
    if os.path.isdir(pt.path) and pt.columns:
        def fn(cols, mv):
            out = dict(cols)
            k = np.asarray(cols["keep"]).copy()
            for m, a, b in _segments(mv):
                r = per.get(m)
                if r is not None and r[1] - r[0] == b - a:
                    k[a:b] = keep[r[0]:r[1]]
            out["keep"] = k.astype(bool)
            return out
        pt.rewrite(fn)
    from .tm2d import BASIS_KEYS, GHOST_KEYS, RULE_KEYS, mic_record, mic_records, rewrite_mic_records
    recs = mic_records(job)
    if not recs:
        return
    mv = project.movies().set_index("stem")
    records = []
    for stem, rc in recs.items():
        if stem not in mv.index:
            continue
        m = int(mv.loc[stem, "id"])
        p_ = project.picks(job, m)
        k = np.asarray(p_["keep"], bool)
        r_ = dict(xy_a=p_["xy_a"], z=np.asarray(p_["score"]), dz=np.asarray(p_["defocus_offset"]),
                  threshold=float(p_["threshold"]), n_sites=rc.get("sites"),
                  **{g: rc.get(g) for g in GHOST_KEYS + BASIS_KEYS + RULE_KEYS})   # (counts, basis, rule stay)
        records.append((m, mic_record(stem, r_, k, rc.get("seconds") or 0.0)))
    rewrite_mic_records(job, records)


def catch_up(project: Project, job: Job, log=None) -> dict | None:
    """A change the job has not applied yet, applied now (under its lock): a picking job's end, and the dashboard for
    a job that is not running (its process ended between the change and its next micrograph), and a Live Pick waiting
    for micrographs (pipeline._live, every few seconds: one catalog read when nothing is pending)."""
    from .membranepick import pending as m_pending
    j = project.job(job.id)
    if not pending(j) and not m_pending(j):
        return None
    with lock(j):
        j = project.job(job.id)
        if not pending(j) and not m_pending(j):
            return None
        return reflag(project, j, log)


def job_write(project: Project, job: Job, movie_id: int, cols: dict, keep: np.ndarray, th: float, rev: int,
              log=None, snap: dict | None = None) -> tuple[np.ndarray, float]:
    """A running picking job's write of one micrograph's candidates (its one writer thread): under its threshold
    lock, the parameters read again - made at another rev, the micrograph's keep is made again with the values now
    (cols' auto_th: its automatic threshold; rule_values: a P(ice) limit set since gets the region values); a change
    not applied yet re-flags every micrograph so far, this one included. Returns (keep, threshold) as written - after
    that re-flag (it may change this micrograph's keep: a P(ice) limit's values for candidates picked without the
    column, membranes made again). snap: filled with the micrograph's candidates as the table holds them after this
    write (keep included) and the revisions they show (_rev, _mrev): what the chain's Extract may cut."""
    with lock(job):
        cur = project.job(job.id)
        if "mrev" in cols and len(cols["mrev"]) and int(np.asarray(cols["mrev"])[0]) != _mrev(cur.params):
            from .membranepick import mic_columns       # membranes changed on the page since this micrograph was read:
            new = mic_columns(project, cur, cur.params, movie_id, {k: v for k, v in cols.items() if k != "keep"})
            cols.clear()                             # its candidates / membrane columns again (in place: the caller's)
            cols.update(new)
            rev = -1                                 # (its keep with them)
        if _rev(cur.params) != int(rev):
            z = {k: v for k, v in cols.items() if k != "xy_a"}
            xy = np.asarray(cols["xy_a"], np.float64).reshape(-1, 2)
            z = rule_values(project, cur, dict(z, movie=np.full(len(xy), int(movie_id)), x_a=xy[:, 0], y_a=xy[:, 1]),
                            cur.params)
            at = auto_thresholds(dict(z, score=np.asarray(cols["score"])))
            auto = float(at[0]) if len(at) and np.isfinite(at[0]) else None
            keep, th = keep_for(cur, cur.params, z, auto)
        stored = project.add_picks(cur, movie_id, cols, keep, th)
        from .membranepick import pending as m_pending
        flagged = pending(cur) or m_pending(cur)
        if flagged:
            reflag(project, cur, log)
            after = project.job(job.id)
            z = project.picks(after, movie_id)       # (this micrograph as the re-flag left it)
            keep, th = np.asarray(z["keep"], bool), float(z["threshold"])
        else:
            after = cur
        if snap is not None:
            snap.clear()
            snap.update(z if flagged else stored)    # (float32 positions: the uids the table gives them)
            snap.update(_rev=_rev(after.params), _mrev=_mrev(after.params))
    return keep, th


# ------------------------------------------------------------------------------------------------- the dashboard
def _live_jobs(project: Project) -> set:
    """The jobs of the Live session's running stages (live.json): they go on with the micrographs to come, as a
    following job does (their params also say live=True since the continuous Live stages)."""
    if not os.path.exists(os.path.join(project.root, "live.json")):
        return set()
    from .livesession import load
    try:
        return {int(s["job"]) for s in load(project)["stages"].values() if s.get("job") is not None
                and s.get("state") == "running"}
    except (TypeError, ValueError, KeyError):
        return set()


def users(project: Project, job: Job) -> list[dict]:
    """The jobs made from this one's picks: name, type, status, started (it read them: running / finished / failed, a
    stopped one that had started), running, and an Extract's micrographs extracted so far."""
    out = []
    rows = project.jobs()
    import json
    live = _live_jobs(project)
    for r in rows.itertuples():
        if job.id not in json.loads(r.inputs) or r.status == "deleted":
            continue
        params = json.loads(r.params or "{}")
        started = r.status in STARTED or (r.status == "cancelled" and bool(params.get("run_started")))
        d = dict(name=r.name, type=r.type, status=r.status, started=started, running=r.status == "running",
                 live=int(r.id) in live or bool(params.get("live")))
        if r.type == "Extract":
            with project._db() as c:
                d["micrographs"] = int(c.execute("SELECT COUNT(*) FROM chunks WHERE job_id=?", (int(r.id),)).fetchone()[0])
            d["follow"] = bool(params.get("follow"))
        out.append(d)
    return out


def _text(v: dict) -> str:
    if v.get("threshold_by") == "fdr":
        return f"FDR {v.get('fdr', 0.05):g} (snr)" + (f", P(ice) >= {v['min_ice']:g}" if v.get("min_ice") else "")
    t = "automatic" if v.get("threshold") is None else f"{v['threshold']:g}"
    return t + (f", P(ice) >= {v['min_ice']:g}" if v.get("min_ice") else "")


def state(project: Project, job, heal: bool = True) -> dict:
    """The page's view of a picking job's threshold: values now, rev, applied (rev, micrographs, when), pending, the
    previous values (Undo), the jobs that used the picks, and what Apply will do (mode: here / running / choice /
    cluster). heal: a change pending on a job that is not running (its process ended) is applied first."""
    j = project.job(job)
    if heal and j.type in TYPES and pending(j) and not project.is_running(j) and j.params.get("run_device") != "cluster":
        try:
            catch_up(project, j)
        except Exception:                            # noqa: BLE001 - the page still shows the state
            pass
        j = project.job(j.id)
    p = j.params
    us = users(project, j)
    hist = p.get("threshold_history") or []
    running = j.status == "running"
    cluster = running and p.get("run_device") == "cluster"
    done_users = [u for u in us if u["started"] and not u["running"] and not u["live"]]
    if p.get("live") or int(j.id) in _live_jobs(project):     # a Live session's Pick: its Extract goes on with it
        done_users = []
    mode = "cluster" if cluster else "running" if running else "choice" if done_users else "here"
    if kind(j) == "tomo":
        n = len(project.summary_of(j).get("picks_per_tomogram") or {})
    else:
        with project._db() as c:
            n = int(c.execute("SELECT COUNT(*) FROM picks WHERE job_id=?", (j.id,)).fetchone()[0])
    out = dict(job=j.name, type=j.type, kind=kind(j), status=j.status, **values(j), rev=_rev(p),
               applied=p.get("threshold_applied"), pending=pending(j), micrographs=n, running=running, mode=mode,
               users=us, changed_t=p.get("threshold_t"),
               previous=(dict(threshold=hist[-1].get("threshold"), min_ice=hist[-1].get("min_ice", 0.0),
                              **({"rules": hist[-1]["rules"]} if hist[-1].get("rules") else {}),
                              **{k: hist[-1][k] for k in ("threshold_by", "fdr") if k in hist[-1]})
                         if hist else None),
               rule_columns=rule_columns(project, j) if j.type == "TemplateMatch" else None,
               history=len(hist))
    if j.type == "TemplateMatch" and out["previous"] and out["previous"]["threshold"] in (0, 0.0):
        out["previous"]["threshold"] = None
    if j.type == "TemplateMatch":                    # the decoys and the false-discovery rate (tmfdr; the summary's
        from . import tmfdr                          # numbers as the last re-flag / the run's end made them)
        summ = project.summary_of(j) or {}
        out["decoy_share"] = tmfdr.share_of(p)
        out["fdr_state"] = {k: summ[k] for k in summ if k.startswith(("fdr_", "decoy", "z_fdr", "z_decoys"))}
    return out


def set_threshold(project: Project, job, threshold: float | None, min_ice: float | None = None,
                  choice: str | None = None, undo: bool = False, log=None, max_std: float | None = None,
                  max_mean: float | None = None, rules=None, fdr: float | None = None,
                  threshold_by: str | None = None) -> dict:
    """The threshold (None: automatic per micrograph) and P(ice) limit (None: as it is; 0: none) of a picking job,
    on the job itself (module docstring); max_std / max_mean (None: as they are) the contamination limits of a blob /
    template pick (local standard deviation and |local mean| of a candidate, in the micrograph's standard deviations:
    keep_for), changed the same way - from the stored candidates, no picking again. rules (None: as they are; []: none):
    ranges on other values ({col, min, max} or text, module docstring), checked against rule_columns. A TemplateMatch
    job's threshold_by ("z" / "fdr", None: as it is) and fdr (the false-discovery rate its snr cut is set for against
    its decoys, tmfdr; None: as it is) change the same way; "fdr" needs a job that searched decoys (decoy_share > 0); a
    number as threshold with neither of them given is a z threshold, so it switches a threshold_by fdr job to z.
    choice: None, or after a refusal "here" (the same job although a finished
    job used its picks) / "new" (a new picking job with these values: pipeline.rethreshold, tm2d.rethreshold). Returns
    {job, changed, in_place, pending, needs_choice, users, state, new}."""
    j = project.job(job)
    if j.type not in TYPES:
        raise ValueError(f"{j.name} is a {j.type} job: thresholds are changed on Pick, DeepPick, FilamentNet and "
                         f"TemplateMatch jobs")
    if j.status in ("deleted",):
        raise ValueError(f"{j.name} was deleted")
    if kind(j) == "tomo":
        from .tomo_pick import REFLAG_MODES
        mode = j.params.get("mode") or "template"
        if mode not in REFLAG_MODES:
            raise ValueError(f"{j.name} picks in mode {mode}: its threshold is changed by a new job (Pick again), on "
                             f"the same job only in modes {', '.join(REFLAG_MODES)}")
        if rules:
            raise ValueError(f"{j.name}: rules on other values are for 2D picking jobs")
        min_ice, rules = 0.0, []
    cur = values(j)
    th = None if threshold is None else float(threshold)
    ice = cur["min_ice"] if min_ice is None else max(0.0, float(min_ice))
    if kind(j) == "fil":
        ice = 0.0
    if rules is None:
        rl = cur.get("rules") or []
    else:
        from .particlesets import parse_rules
        rl = parse_rules(rules)
        bad = sorted({r["col"] for r in rl} - set(rule_columns(project, j)) - {"score"})
        if bad:
            raise ValueError(f"{j.name} has no value {', '.join(bad)} for a rule; its values: "
                             + ", ".join(rule_columns(project, j)))
        empty = _unmeasured(project, j, rl)
        if empty:                                    # (a rule on a value no pick has would keep none, silently)
            raise ValueError(f"{j.name}: no pick has a value of {', '.join(empty)} (e.g. ice_a needs the micrographs' "
                             f"exposures), so a rule on it would keep nothing")
    want = dict(threshold=th, min_ice=round(ice, 4), **({"rules": rl} if rl else {}))
    if j.type == "TemplateMatch" and ("threshold_by" in cur or threshold_by is not None or fdr is not None):
        tb = (cur.get("threshold_by") or "z") if threshold_by is None else str(threshold_by).lower()
        if threshold_by is None and fdr is None and th is not None:
            tb = "z"                                 # (a z threshold given alone keeps by z: what the caller asked for)
        if tb not in ("z", "fdr"):
            raise ValueError(f"threshold_by is z or fdr, not {threshold_by!r}")
        fd = float(cur.get("fdr") or 0.05) if fdr is None else float(fdr)
        if not 0 < fd < 1:
            raise ValueError(f"fdr is a rate between 0 and 1 (0.05: 5 %), not {fdr!r}")
        if tb == "fdr" and cur.get("threshold_by") != "fdr":
            from . import tmfdr
            if not tmfdr.has_decoys(project, j) and not (j.status in ("running", "queued", "waiting")
                                                         and tmfdr.share_of(j.params) > 0):
                raise ValueError(f"{j.name} searched no decoys (decoy_share {tmfdr.share_of(j.params):g}): a "
                                 f"false-discovery rate needs them - a new TemplateMatch job with decoy_share > 0")
        if tb == "fdr":
            from . import tmfdr
            gap = tmfdr.rule_gap(project, j, rl, j.params)
            if gap:
                raise ValueError(f"{j.name}: a rule on {', '.join(gap)} cannot go with the false-discovery rate - the "
                                 "decoys have no such value, so it would filter the picks and not the decoys; keep by "
                                 "z with it, or leave the rule out")
        want.update(threshold_by=tb, fdr=fd)
    if "max_std" in cur:
        want.update(max_std=cur["max_std"] if max_std is None else max(0.0, float(max_std)),
                    max_mean=cur["max_mean"] if max_mean is None else max(0.0, float(max_mean)))
    st = state(project, j, heal=False)
    if choice == "new":
        if j.status != "finished":
            raise ValueError(f"{j.name} is {j.status}: a new job is made from a finished one (or Apply here)")
        if j.type == "TemplateMatch":
            from .tm2d import rethreshold as tm_rt
            nj = tm_rt(project, j, 0.0 if th is None else th, min_ice=ice, rules=rl,
                       **{k: want[k] for k in ("threshold_by", "fdr") if k in want})
        elif kind(j) == "tomo":
            if th is None:
                raise ValueError("a new TomoPick job takes a threshold (automatic: change this job's)")
            from .tomo_pick import rethreshold as tomo_rt
            nj = tomo_rt(project, j, th)
        else:
            from .pipeline import rethreshold
            lim = {k: want[k] for k in ("max_std", "max_mean") if k in want}   # (the limits asked for / the job's:
            if kind(j) == "fil" and "max_mean" not in lim:                      # without them its defaults 2 / 3; a
                lim["max_mean"] = _num(j.params, "max_mean", 3.0)              # filament job's contamination limit)
            nj = rethreshold(project, j, th, min_ice=ice, rules=rl, **lim)
        return dict(job=nj.name, new=True, changed=True, in_place=False, pending=False, needs_choice=False,
                    users=st["users"], state=state(project, nj))
    if want == cur and not pending(j):
        return dict(job=j.name, changed=False, in_place=True, pending=False, needs_choice=False, users=st["users"],
                    state=st)
    if st["mode"] == "cluster":
        raise ValueError(f"{j.name} runs on a cluster (its node has its own copy of the catalog): change the threshold "
                         f"when it has ended")
    if st["mode"] == "choice" and choice != "here":
        return dict(job=j.name, changed=False, in_place=False, pending=False, needs_choice=True, users=st["users"],
                    state=st)
    from .regions import MIN_ICE
    with lock(j):
        j = project.job(j.id)
        p = j.params
        hist = list(p.get("threshold_history") or [])
        if undo:
            hist = hist[:-1]
        else:
            was = dict(values(j), rev=_rev(p), t=p.get("threshold_t"))
            if j.type == "TemplateMatch" and was.get("threshold_by") == "fdr" and j.status != "running":
                from . import tmfdr                  # (a stopped FDR job with no decoy searched was kept by z: the
                if not tmfdr.has_decoys(project, j):     # history says z, so Undo goes back to it - FDR it refused)
                    was["threshold_by"] = "z"
            hist.append(was)
        kw = dict(threshold=(0.0 if th is None else th) if j.type == "TemplateMatch" else th,
                  threshold_rev=_rev(p) + 1, threshold_t=round(time.time(), 1),
                  threshold_history=hist[-HISTORY_MAX:])
        if "max_std" in want:
            kw.update(max_std=want["max_std"], max_mean=want["max_mean"])
        if "threshold_by" in want:
            kw.update(threshold_by=want["threshold_by"], fdr=want["fdr"])
        if rl or p.get("rules"):
            kw["rules"] = [dict(r) for r in rl]
        if kind(j) == "tomo":
            pass
        elif kind(j) != "fil":
            kw.update(region_filter=ice > 0, region_min=ice if ice > 0 else float(p.get("region_min", MIN_ICE)))
        else:
            kw.update(region_filter=bool(p.get("region_filter", False)), region_min=p.get("region_min", MIN_ICE))
        if "threshold_applied" not in p:
            kw["threshold_applied"] = dict(rev=_rev(p), n=0, t=None)
        project.set_params(j, _audit=("picks.threshold_changed", dict(before=cur, after=want, rev=kw["threshold_rev"],
                                                                     undo=bool(undo), choice=choice)), **kw)
        running = j.status == "running"
        info = None if running else reflag(project, j, log)
    if info is not None and j.status == "finished":       # its picks table and summary changed: their new size / time
        try:
            from . import integrity
            integrity.register_outputs(project, project.job(j.id))
        except Exception:                                  # noqa: BLE001 - the threshold is set
            pass
    return dict(job=j.name, changed=True, in_place=True, pending=running, needs_choice=False, users=st["users"],
                applied=info, state=state(project, j, heal=False))


def undo(project: Project, job, choice: str | None = None) -> dict:
    """Back to the threshold before the last change (one step; the history keeps HISTORY_MAX)."""
    j = project.job(job)
    hist = j.params.get("threshold_history") or []
    if not hist:
        raise ValueError(f"{j.name}: no earlier threshold to go back to")
    prev = hist[-1]
    th = prev.get("threshold")
    return set_threshold(project, j, th, prev.get("min_ice", 0.0), choice=choice, undo=True,
                         max_std=prev.get("max_std"), max_mean=prev.get("max_mean"), rules=prev.get("rules") or [],
                         fdr=prev.get("fdr"), threshold_by=prev.get("threshold_by"))


def extract_note(project: Project, extract: Job) -> str:
    """An Extract job's page: its picks' threshold changed after it had extracted some micrographs - those keep their
    particles, the ones extracted since used the new threshold."""
    ex = project.job(extract)
    if ex.params.get("picks") in (None, 0, "0"):
        return ""
    try:
        pj = project.job(int(ex.params["picks"]))
    except (KeyError, ValueError, TypeError):
        return ""
    t = pj.params.get("threshold_t")
    if pj.type not in TYPES or not t:
        return ""
    with project._db() as c:
        before, after = c.execute("SELECT SUM(created < ?), SUM(created >= ?) FROM chunks WHERE job_id=?",
                                  (float(t), float(t), ex.id)).fetchone()
    before, after = int(before or 0), int(after or 0)
    if not before:
        return ""
    when = time.strftime("%H:%M %d %b", time.localtime(float(t)))
    return (f"{pj.name}'s threshold was changed to {_text(values(pj))} at {when}, after {before} micrograph"
            f"{'s' if before != 1 else ''} had been extracted here: those keep the particles cut from the old picks"
            + (f"; the {after} extracted since used the new threshold" if after else
               "; micrographs extracted from now on use the new threshold" if ex.status in ("running", "queued")
               else "; a new Extract job cuts the new picks") + ".")


# ------------------------------------------------------------------------------------------------- what a change does
PREVIEW_MICS = 400                                   # micrographs read for a preview (evenly through the job's)
SAME = "same"                                        # preview(): a value as the job has it


def preview(project: Project, job, threshold=SAME, min_ice=None, max_std=None, max_mean=None, rules=None,
            fdr=None, threshold_by=None) -> dict:
    """What these limits would keep, from the stored candidates (no picking again), next to what the job keeps now:
    picks in all, per micrograph (mean, median) and the micrographs read. threshold: a number, None (automatic per
    micrograph) or SAME; min_ice / max_std / max_mean: None = as the job has them. At most PREVIEW_MICS micrographs
    are read (evenly spaced in the job's order): totals then scale the job's own total by the sample's ratio. Also the
    score range of the candidates (1st-99.5th percentile, for a slider) and the median automatic threshold."""
    j = project.job(job)
    cur = values(j)
    want = dict(cur)
    if threshold != SAME:
        want["threshold"] = None if threshold is None else float(threshold)
    for k, v in (("min_ice", min_ice), ("max_std", max_std), ("max_mean", max_mean)):
        if v is not None and (k in cur or k == "min_ice"):
            want[k] = max(0.0, float(v))
    if rules is not None:
        from .particlesets import parse_rules
        want["rules"] = parse_rules(rules)
    if j.type == "TemplateMatch" and (fdr is not None or threshold_by is not None):
        want["threshold_by"] = (want.get("threshold_by") or "z") if threshold_by is None else str(threshold_by).lower()
        want["fdr"] = float(want.get("fdr") or 0.05) if fdr is None else float(fdr)
    if j.type == "TemplateMatch" and threshold_by is None and fdr is None and threshold not in (SAME, None):
        want["threshold_by"] = "z"                   # (a z threshold given alone keeps by z, as set_threshold)
    if kind(j) == "fil":
        want["min_ice"] = 0.0
    cat = project.pick_table(j)
    n_m = int(len(cat))
    now_total = int(cat["n_kept"].sum()) if n_m else 0
    out = dict(job=j.name, kind=kind(j), micrographs=n_m, now=dict(picks=now_total), values_now=cur, values_new=want,
               pending=pending(j))
    if not n_m:
        return dict(out, sampled=0, new=dict(picks=0), score_range=None, auto_median=None)
    mv = cat["movie_id"].astype(int).to_numpy()
    take = mv if n_m <= PREVIEW_MICS else mv[np.unique(np.linspace(0, n_m - 1, PREVIEW_MICS).round().astype(int))]
    tab = project.table(j, "picks")
    have = set(tab.columns)
    want.setdefault("rules", [])
    need = {r["col"] for r in want["rules"]}
    cols = [c for c in ("score", "keep", "local_std", "local_mean", "inside", "noise_ok", "learned_ok", "region", "edge",
                        "auto_th", "membrane_ok", "cc", "snr")      # (every column keep_for reads: membrane_ok was left out -
            if c in have and (c != "cc" or need)] + sorted(c for c in need if c in have)   # vetoed picks previewed kept)
    z = tab.read(list(dict.fromkeys(cols)), movies=[int(m) for m in take])
    z = with_rule_columns(project, j, z, want["rules"])
    p = dict(j.params, threshold=want["threshold"], region_filter=want["min_ice"] > 0, rules=want["rules"],
             region_min=want["min_ice"] if want["min_ice"] > 0 else j.params.get("region_min", 0.0))
    if "max_std" in want:
        p.update(max_std=want["max_std"], max_mean=want["max_mean"])
    if j.type == "TemplateMatch" and p["threshold"] is None:
        p["threshold"] = 0.0
    if j.type == "TemplateMatch":                    # (the mode asked for, not the job's: z previewed as z)
        p["threshold_by"] = want.get("threshold_by") or "z"
    est = None
    if j.type == "TemplateMatch" and want.get("threshold_by") == "fdr":     # the whole job's cut (tmfdr: every
        from . import tmfdr                                                # candidate and decoy, not the sample)
        p.update(threshold_by="fdr", fdr=want["fdr"])
        est = tmfdr.job_estimate(project, j, p)
        p["_fdr_cut"] = est.get("cut")
        out["fdr"] = tmfdr.summary_block(est)
    now_k, new_k, autos, scores = [], [], [], []
    auto_col = auto_thresholds(z)
    no_region = want["min_ice"] > 0 and "region" not in z
    if not no_region and _limit(j, p) > 0 and "region" in z and not np.isfinite(np.asarray(z["region"], np.float64)).all():
        xy = tab.read(["x_a", "y_a"], movies=[int(m) for m in take])     # (candidates without a stored P(ice): measured,
        z = rule_values(project, j, dict(z, x_a=xy["x_a"], y_a=xy["y_a"]), p)   # as Apply measures them)
    for m, a, b in _segments(z["movie"]):
        part = {k: v[a:b] for k, v in z.items() if k != "movie"}
        if no_region:
            part.pop("region", None)
        auto = float(auto_col[a]) if b > a and np.isfinite(auto_col[a]) else None
        k_new, th = keep_for(j, p if not no_region else dict(p, region_filter=False), part, auto)
        now_k.append(int(np.asarray(part["keep"], bool).sum()))
        new_k.append(int(k_new.sum()))
        if auto is not None and np.isfinite(auto):
            autos.append(auto)
        scores.append(np.asarray(part["score"], np.float64))
    s_now, s_new = sum(now_k), sum(new_k)
    est = int(round(now_total * s_new / s_now)) if s_now else int(round(s_new * n_m / max(len(new_k), 1)))
    sc = np.concatenate(scores) if scores else np.zeros(0)
    out.update(sampled=len(new_k),
               now=dict(picks=now_total, per_mic=round(float(np.mean(now_k)), 1) if now_k else 0.0,
                        median=float(np.median(now_k)) if now_k else 0.0),
               new=dict(picks=est if len(new_k) < n_m else s_new, per_mic=round(float(np.mean(new_k)), 1) if new_k else 0.0,
                        median=float(np.median(new_k)) if new_k else 0.0, estimated=len(new_k) < n_m),
               score_range=[round(float(np.percentile(sc, 1)), 4), round(float(np.percentile(sc, 99.5)), 4)]
               if len(sc) else None,
               auto_median=round(float(np.median(autos)), 4) if autos else None,
               note="P(ice) is not stored for these candidates (the job ran without the region filter): counted "
                    "without it" if no_region else "")
    return out
