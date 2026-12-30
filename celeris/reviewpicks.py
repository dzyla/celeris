# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""ReviewPicks job: go through the micrographs of a picking job (Pick, DeepPick or ManualPick) and remove the picks you
do not want - a manual check on top of automatic picking. The input's candidates are
kept as they are (score, local contrast, ...); the review only changes which of them are kept, per micrograph:

    a score threshold (for every micrograph, or this micrograph's own), the input's contamination filters still on
    picks removed / candidates restored by hand (indices into the micrograph's candidates)
    picks added by hand ([x_a, y_a])
    the whole micrograph rejected (none of its picks kept)

    rv = reviewpicks_job(project, pick_job, ReviewPicksSettings())     status "waiting" (for the user)
    set_mic(project, rv, stem, dict(off=[3, 7], add=[[1200.0, 840.0]]))   saved as the user goes (the dashboard)
    confirm(project, rv)                                                the picks table, status finished
    reopen(project, rv)                                                 back to waiting, until a job used it

Edits live in data/jNNN_review.json (global threshold, per micrograph {th, off, on, add, reject, seen}). confirm
writes a Pick job's output - a "picks" table (the input's columns, keep from the review, the added picks as rows with
manual = 1) and catalog rows - so Extract (and DeepPick's positives) read it like any picking job's.
"""
from __future__ import annotations

import hashlib
import contextlib
import json
import math
import os
import threading
import time
import types
from dataclasses import dataclass

import numpy as np

from . import pathmap
from .jobrules import PICK2D_JOB_TYPES
from .jobspec import params_of, settings_of
from .project import Job, Project, logged

PICK_TYPES = tuple(t for t in PICK2D_JOB_TYPES if t != "TemplateMatch")   # jobs with a picks table to review
INHERIT = ("micrographs", "diameter_a", "dark", "curate", "filament_width_a", "filament_step_a")   # read downstream


@dataclass
class ReviewPicksSettings:
    threshold: float | None = None      # lowest score kept on every micrograph to start from (each micrograph's own can
                                        # be set while reviewing); empty: the input job's picks as they are


# the dashboard's plain-language entry (uimeta.TYPES["ReviewPicks"])
UI = dict(
    name="Review picks",
    blurb="Go through the micrographs and remove the picks you do not want: click a pick to remove or restore it, "
          "click empty space to add one, drag over a region to clear it, reject whole micrographs, and move the score "
          "threshold for one micrograph or all.",
    needs="A picking job: blob / template picks, learned picks or a manual picking job.",
    typical="After picking, before extraction: take out carbon edges, ice and aggregates the picker kept, and see "
            "how well it did. Then extract from this job.",
    inputs={"picks": dict(label="Picks", help="The picking job whose picks you go through (Pick, Learned picking or "
                                              "Manual picking).")},
    fields={"threshold": dict(label="Starting score threshold", help="Keep candidates scoring at least this on every "
                                                                     "micrograph when the review starts. Empty: the "
                                                                     "picks of the input job as they are. Once the "
                                                                     "review has started it is changed on the review "
                                                                     "page only.",
                              level="basic", section="")},
)


def reviewpicks_job(project: Project, picks, s: ReviewPicksSettings, label: str = "") -> Job:
    """A ReviewPicks job on a picking job: waiting for the user at once when the picks are there, else queued (it
    starts waiting when they are: run_reviewpicks)."""
    src = project.job(picks)
    if src.type not in PICK_TYPES:
        raise ValueError(f"{src.name} has no picks to review (a Pick, DeepPick or ManualPick job)")
    params = dict(params_of(s), picks=src.id, **{k: src.params[k] for k in INHERIT if k in src.params})
    j = project.new_job("ReviewPicks", params, [src], label or f"of{src.id:03d}")
    if src.status == "finished":
        project.set_status(j, "waiting", dict(waiting="go through the micrographs and remove the picks you do not want"))
    return project.job(j.id)


# ------------------------------------------------------------------------------------------- interactive state
_locks: dict = {}
_glock = threading.Lock()


def _lock(job: Job) -> threading.RLock:
    with _glock:
        return _locks.setdefault(job.path, threading.RLock())


@contextlib.contextmanager
def _held(job: Job):
    """The job's edits and its confirmation one at a time: this process's lock, then a flock on the job's
    .edit.lock (another process's - a second dashboard, the API; skipped where there is no flock)."""
    with _lock(job):
        fd = None
        try:
            from . import flocks as fcntl
            fd = os.open(os.path.join(job.path, ".edit.lock"), os.O_CREAT | os.O_RDWR, 0o666)
            fcntl.flock(fd, fcntl.LOCK_EX)
        except OSError:
            pass
        try:
            yield
        finally:
            if fd is not None:
                os.close(fd)


def load_state(job: Job) -> dict:
    """{threshold (global; None: the input's picks), mics: {movie id: {th, off, on, add, reject, seen}}, t_edit}."""
    p = job.find("review.json")
    if p is None:
        return dict(threshold=settings_of(job, ReviewPicksSettings).threshold, mics={}, t_edit=0.0)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _save_state(job: Job, st: dict):
    p = job.out("review.json")
    tmp = f"{p}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh)
    pathmap.replace(tmp, p)


def _editable(job: Job):
    if job.status != "waiting":
        raise ValueError(f"{job.name} is {job.status}: open it again to change the picks")


# ------------------------------------------------------------------------------------------- the input's candidates
class _Cands:
    """Every candidate of the input job, grouped by micrograph: positions, score, the input's own keep, and whether a
    threshold may keep it (elig: not on the micrograph's padded border, not in a region the input's contamination
    filters leave out - or kept by the input), hand picks of a ManualPick (always kept unless removed)."""

    FIELDS = ("ids", "start", "end", "xy", "score", "keep0", "elig", "manual")

    def __init__(self, project: Project | None, src: Job | None, arrays: dict | None = None):
        if arrays is not None:                        # (a copy in the local cache: _saved)
            for k in self.FIELDS:
                setattr(self, k, arrays.get(k))
            self.seg = {int(m): (int(a), int(b)) for m, a, b in zip(self.ids, self.start, self.end)}
            self.n = int(len(self.score))
            return
        t = project.table(src, "picks")
        from . import pickthreshold as pt
        rule_cols = [r["col"] for r in pt.rules_of(src.params)]
        cols = [c for c in dict.fromkeys(("x_a", "y_a", "keep", "score", "local_std", "local_mean", "inside", "region",
                                          "manual", "membrane_ok", "edge", *rule_cols)) if c in t.columns]
        fil = float(src.params.get("filament_width_a") or 0) > 0
        from .regions import MIN_ICE
        # the column is there for every Learned picking job; it limits only where the input's filter was on (older Pick
        # jobs wrote it only then)
        ice = (float(src.params.get("region_min", MIN_ICE)) if src.params.get("region_filter", src.type == "Pick") and not fil
               else 0.0)

        def part(z, mv):                              # a shard at a time: its five filter columns not kept (0.35 GB
            n = len(mv)                               # at 10M candidates, whole-table at once)
            keep0 = np.asarray(z["keep"], bool) if "keep" in z else np.ones(n, bool)
            # the input's own limits but the score (pickthreshold.eligible: inside, contamination, membrane, edges, upper
            # threshold, its rules - a review threshold restored candidates its membrane filter or rules left out)
            zz = dict(z, score=z["score"] if "score" in z else np.ones(n, np.float32), movie=mv)
            ok = pt.eligible(src, pt.with_rule_columns(project, src, zz)) if n else np.ones(0, bool)
            if "region" in z:
                ok &= z["region"] >= ice
            manual = (np.asarray(z["manual"]) > 0) if "manual" in z else None
            ids, start = np.unique(mv, return_index=True)
            o = np.argsort(start)
            return dict(n=n, ids=ids[o], start=start[o], xy=np.stack([z["x_a"], z["y_a"]], 1).astype(np.float32),
                        score=np.asarray(z["score"], np.float32) if "score" in z else np.ones(n, np.float32),
                        keep0=keep0, elig=ok | keep0 | (manual if manual is not None else False), manual=manual)
        got = t.map_parts(part, cols) if cols else []
        sizes = np.asarray([g["n"] for g in got], np.int64)
        n = int(sizes.sum())
        offs = np.r_[0, np.cumsum(sizes)[:-1]] if len(got) else np.zeros(0, np.int64)

        def join(k, empty):                           # each field's pieces let go as it is joined: no second copy of it all
            out = np.concatenate([g.pop(k) for g in got]) if got else empty
            return out
        self.ids = join("ids", np.zeros(0, np.uint32)).astype(np.int64)
        self.start = np.concatenate([g.pop("start") + a for g, a in zip(got, offs)]) if got else np.zeros(0, np.int64)
        self.end = np.append(self.start[1:], n)
        self.seg = {int(m): (int(a), int(b)) for m, a, b in zip(self.ids, self.start, self.end)}
        self.xy = join("xy", np.zeros((0, 2), np.float32))
        self.score = join("score", np.zeros(0, np.float32))
        self.keep0 = join("keep0", np.zeros(0, bool))
        self.elig = join("elig", np.zeros(0, bool))
        self.manual = join("manual", None) if got and "manual" in cols else None
        self.n = n

    def base(self, a: int, b: int, th) -> np.ndarray:
        """Kept by a threshold (None: the input's own picks) on candidates a:b."""
        if th is None:
            return self.keep0[a:b].copy()
        k = (self.score[a:b] >= th) & self.elig[a:b]
        if self.manual is not None:
            k |= self.manual[a:b]
        return k


_cache: dict = {}
_cache_lock = threading.Lock()
_locks: dict = {}
CACHE_JOBS = 3                                        # inputs' candidates kept in memory (~16 bytes per candidate)


def _saved(project: Project, src: Job, stamp) -> str | None:
    """The candidates' copy in the dashboard's local cache (localcache.py) when the input's table lies on a slow disk:
    a 12.8 M-candidate Pick job's 451 MB table read from a busy hard disk took 50 - 80 s at each first open (dashboard
    restarted, or the in-memory copy dropped), its copy 0.11 s. The name holds the table's index stamp and the filter
    settings elig is made with."""
    from . import localcache
    if stamp is None or not localcache.wanted(src.path):
        return None
    keys = {k: src.params.get(k) for k in ("max_std", "max_mean", "region_min", "region_filter", "filament_width_a")}
    h = hashlib.sha1(json.dumps([stamp, src.type, keys], sort_keys=True, default=str).encode()).hexdigest()[:12]
    return os.path.join(localcache.project_dir(project.root), "candidates", f"{src.id:03d}_{h}.npz")


def _load(project: Project, src: Job, stamp) -> _Cands:
    from . import localcache
    path = _saved(project, src, stamp)
    if path is not None and os.path.exists(path):
        try:
            with np.load(path, allow_pickle=False) as z:
                c = _Cands(None, None, {k: z[k] if k in z.files else None for k in _Cands.FIELDS})
            localcache.touch(path)
            return c
        except (OSError, ValueError, KeyError, EOFError):
            localcache.remove(path)
    c = _Cands(project, src)
    if path is not None:
        import io
        buf = io.BytesIO()
        np.savez(buf, **{k: getattr(c, k) for k in _Cands.FIELDS if getattr(c, k) is not None})
        localcache.write(path, buf.getvalue())
    return c


def cands(project: Project, src) -> _Cands:
    """The input's candidates, read once per dashboard process (the input is finished: its table does not change);
    from the local cache's copy when its disk is slow (_saved)."""
    src = project.job(src)
    p = os.path.join(src.path, "picks", "index.json")
    try:
        st = os.stat(p)
        stamp = (st.st_mtime_ns, st.st_size)
    except OSError:
        stamp = None
    key = (os.path.realpath(project.root), src.id)
    with _cache_lock:
        lk = _locks.setdefault(key, threading.Lock())
    with lk:                                          # (the page's first requests come together: one read per input)
        hit = _cache.get(key)
        if hit is None or hit[0] != stamp:
            hit = (stamp, _load(project, src, stamp))
            with _cache_lock:
                _cache.pop(key, None)
                while len(_cache) >= CACHE_JOBS:      # the oldest one out (all of them went before)
                    _cache.pop(next(iter(_cache)))
                _cache[key] = hit
    return hit[1]


def _clean_mic(m: dict, n: int) -> dict:
    """A micrograph's edits as stored: indices in range, unique; nothing to store -> {}."""
    out = {}
    th = m.get("th")
    if th is not None and math.isfinite(float(th)):
        out["th"] = round(float(th), 5)
    for k in ("off", "on"):
        v = sorted({int(i) for i in (m.get(k) or []) if 0 <= int(i) < n})
        if v:
            out[k] = v
    add = [[round(float(q[0]), 1), round(float(q[1]), 1)] for q in (m.get("add") or [])]
    if add:
        out["add"] = add
    for k in ("reject", "seen"):
        if m.get(k):
            out[k] = True
    return out


def kept(c: _Cands, movie_id: int, threshold, m: dict | None) -> tuple[np.ndarray, list]:
    """(kept mask over the micrograph's candidates, added picks) for the global threshold and its edits."""
    a, b = c.seg.get(int(movie_id), (0, 0))
    m = m or {}
    if m.get("reject"):
        return np.zeros(b - a, bool), []
    k = c.base(a, b, m["th"] if m.get("th") is not None else threshold)
    for i in m.get("off", ()):
        if 0 <= i < b - a:
            k[i] = False
    for i in m.get("on", ()):
        if 0 <= i < b - a:
            k[i] = True
    return k, list(m.get("add", ()))


def _num(v, nd=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else (round(v) if nd is None else round(v, nd))


def review(project: Project, job) -> dict:
    """What the review page shows: every micrograph (stem, CTF numbers, candidates, the input's picks, the picks now,
    its own threshold, rejected / seen / edited), the global threshold, the score range, totals."""
    job = project.job(job)
    src = project.job(job.params["picks"])
    st = load_state(job)
    tab = project.pick_table(src)
    mics = project.micrographs(job.params["micrographs"])[["movie_id", "defocus_u", "defocus_v", "ctf_fit_res"]]
    tab = tab.merge(mics, on="movie_id", how="left")
    c = cands(project, src)
    th = st.get("threshold")
    base = c.keep0 if th is None else ((c.score >= th) & c.elig) | (c.manual if c.manual is not None else False)
    cs = np.concatenate([[0], np.cumsum(base)])
    cs0 = np.concatenate([[0], np.cumsum(c.keep0)])
    rows = []
    for r in tab.itertuples():
        mid = int(r.movie_id)
        a, b = c.seg.get(mid, (0, 0))
        m = st["mics"].get(str(mid)) or {}
        if m and any(k in m for k in ("th", "off", "on", "add", "reject")):
            k, add = kept(c, mid, th, m)
            n = int(k.sum()) + len(add)
        else:
            n = int(cs[b] - cs[a])
        rows.append(dict(stem=r.stem, movie_id=mid, candidates=b - a, input=int(cs0[b] - cs0[a]), picks=n,
                         th=m.get("th"), reject=bool(m.get("reject")), seen=bool(m.get("seen")),
                         edited=bool(m.get("off") or m.get("on") or m.get("add")),
                         defocus_a=_num(0.5 * (r.defocus_u + r.defocus_v)) if r.defocus_u is not None else None,
                         ctf_fit_a=_num(r.ctf_fit_res, 2)))
    sc = c.score[c.elig] if c.n else np.zeros(0)
    sc = sc[np.isfinite(sc)]
    lo, hi = (float(np.min(sc)), float(np.max(sc))) if len(sc) else (0.0, 1.0)
    ths = tab["threshold"].to_numpy(float) if len(tab) else np.zeros(0)
    ths = ths[np.isfinite(ths)]
    return dict(job=job.name, status=job.status, source=src.name, source_type=src.type,
                diameter_a=float(src.params.get("diameter_a") or job.params.get("diameter_a") or 150),
                threshold=th, input_threshold=_num(np.median(ths), 4) if len(ths) else None,
                score_lo=round(lo, 4), score_hi=round(hi, 4), mics=rows,
                picks=int(sum(r["picks"] for r in rows)), input_picks=int(sum(r["input"] for r in rows)),
                seen=int(sum(r["seen"] for r in rows)), rejected=int(sum(r["reject"] for r in rows)),
                t_edit=st.get("t_edit", 0.0))


def mic(project: Project, job, stem: str) -> dict:
    """One micrograph for the review page: pixel size, shape, display binning (micview.raw_png's), the candidates
    (xy A, score, the input's keep, elig, manual) and the edits."""
    job = project.job(job)
    src = project.job(job.params["picks"])
    row = types.SimpleNamespace(**project.micrograph(job.params["micrographs"], stem=os.path.basename(stem)))
    mid = int(row.movie_id)
    c = cands(project, src)
    a, b = c.seg.get(mid, (0, 0))
    st = load_state(job)
    ny, nx = int(row.ny), int(row.nx)
    return dict(stem=row.stem, movie_id=mid, apix=float(row.apix), shape=[ny, nx],
                bin=max(1, int(math.ceil(max(ny, nx) / 1024))),
                xy=np.round(c.xy[a:b], 1).tolist(), score=[None if not math.isfinite(v) else round(float(v), 4)
                                                             for v in c.score[a:b]],
                keep0=c.keep0[a:b].astype(int).tolist(), elig=c.elig[a:b].astype(int).tolist(),
                manual=None if c.manual is None else c.manual[a:b].astype(int).tolist(),
                edit=st["mics"].get(str(mid)) or {}, threshold=st.get("threshold"),
                defocus_a=_num(0.5 * (row.defocus_u + row.defocus_v)) if row.defocus_u is not None else None,
                ctf_fit_a=_num(row.ctf_fit_res, 2))


def _movie(project: Project, job: Job, stem: str) -> int:
    return int(project.micrograph(job.params["micrographs"], stem=os.path.basename(stem))["movie_id"])


def set_mic(project: Project, job, stem: str, edit: dict) -> dict:
    """A micrograph's edits, replaced as a whole ({th, off, on, add, reject, seen}). Returns its picks now."""
    job = project.job(job)
    _editable(job)
    mid = _movie(project, job, stem)
    c = cands(project, job.params["picks"])
    a, b = c.seg.get(mid, (0, 0))
    m = _clean_mic(edit or {}, b - a)
    if m.get("add") and float(job.params.get("filament_width_a") or 0) > 0:
        # a box alone has no filament, direction or track length: it would reach Extract with filament -1 and psi prior
        # 0, and helical refinement would hold its pose within 10 deg of that
        raise ValueError("a filament segment cannot be added as a single box: draw the filament with Pick filaments "
                         "by hand (removing segments here is fine)")
    with _held(job):
        _editable(project.job(job.id))       # (confirmed meanwhile: refused, not lost)
        st = load_state(job)
        if m:
            st["mics"][str(mid)] = m
        else:
            st["mics"].pop(str(mid), None)
        st["t_edit"] = time.time()
        _save_state(job, st)
    k, add = kept(c, mid, st.get("threshold"), m)
    return dict(stem=os.path.basename(stem), picks=int(k.sum()) + len(add), edit=m)


def set_threshold(project: Project, job, threshold, clear: bool = False) -> dict:
    """The threshold of every micrograph (None: the input's picks); clear: the micrographs' own thresholds go."""
    job = project.job(job)
    _editable(job)
    with _held(job):
        _editable(project.job(job.id))       # (confirmed meanwhile: refused, not lost)
        st = load_state(job)
        st["threshold"] = None if threshold is None else round(float(threshold), 5)
        if clear:
            for k in list(st["mics"]):
                st["mics"][k].pop("th", None)
                if not st["mics"][k]:
                    st["mics"].pop(k)
        st["t_edit"] = time.time()
        _save_state(job, st)
    return review(project, job)


# ------------------------------------------------------------------------------------------- the job
def _sync(project: Project, job: Job) -> Job:
    """The input's particle size and micrographs (a Pick job made without a size gets one later)."""
    src = project.job(job.params["picks"])
    new = {k: src.params[k] for k in INHERIT if k in src.params and job.params.get(k) != src.params[k]}
    if new:
        project.update_params(job, **new)
        job = project.job(job.id)
    return job


@logged
def run_reviewpicks(project: Project, job, log=print) -> dict:
    """Not confirmed yet: wait for the user (the picks are there now). Confirmed: write the picks table, finish."""
    job = _sync(project, project.job(job))
    src = project.job(job.params["picks"])
    if src.status != "finished":
        raise ValueError(f"{src.name} is {src.status}: its picks are not there yet")
    if not job.params.get("confirmed"):
        r = review(project, job)
        summ = dict(micrographs=len(r["mics"]), picks=r["picks"], input_picks=r["input_picks"],
                    waiting="go through the micrographs and remove the picks you do not want")
        project.set_status(job, "waiting", summ)
        log(f"[review] {len(r['mics']):,} micrographs, {r['input_picks']:,} picks of {src.name} to review: waiting "
            f"for you")
        return summ
    return _finish(project, job, log)


def _finish(project: Project, job: Job, log=print) -> dict:
    src = project.job(job.params["picks"])
    st = load_state(job)
    th = st.get("threshold")
    z = project.table(src, "picks").read()
    c = cands(project, src)
    keep = np.zeros(c.n, bool)
    add_xy, add_mv, add_sc = [], [], []
    rows, n_add, per_in, per_out = [], 0, [], []
    tab = project.pick_table(src)
    for r in tab.itertuples():
        mid = int(r.movie_id)
        m = st["mics"].get(str(mid)) or {}
        a, b = c.seg.get(mid, (0, 0))
        k, add = kept(c, mid, th, m)
        keep[a:b] = k
        if add:
            top = float(np.nanmax(c.score[a:b])) if b > a and np.isfinite(c.score[a:b]).any() else 1.0
            add_xy += add
            add_mv += [mid] * len(add)
            add_sc += [top] * len(add)
            n_add += len(add)
        t = m.get("th", th)
        rows.append((job.id, mid, "picks", int(b - a) + len(add), int(k.sum()) + len(add),
                     float("nan") if t is None else float(t), time.time()))
        per_in.append(int(c.keep0[a:b].sum()))
        per_out.append(int(k.sum()) + len(add))
    na = len(add_xy)
    axy = np.asarray(add_xy, np.float32).reshape(-1, 2)
    fill = dict(x_a=axy[:, 0], y_a=axy[:, 1], score=np.asarray(add_sc, np.float32), local_std=np.ones(na),
                local_mean=np.zeros(na), inside=np.ones(na), region=np.ones(na), manual=np.ones(na),
                template=np.full(na, -1), filament_id=np.full(na, -1))
    cols = {}
    for k, v in z.items():
        if k == "movie":
            continue
        v = keep if k == "keep" else np.asarray(v)
        extra = np.ones(na, bool) if k == "keep" else np.asarray(fill.get(k, np.zeros(na)), v.dtype)
        cols[k] = np.concatenate([v, extra])
    if "manual" not in cols:
        cols["manual"] = np.concatenate([np.zeros(c.n, np.float32), np.ones(na, np.float32)])
    movie = np.concatenate([np.asarray(z["movie"]), np.asarray(add_mv, z["movie"].dtype)])
    project.table(job, "picks").write(cols, movie)
    with project._db() as db:
        db.execute("DELETE FROM picks WHERE job_id=?", (job.id,))
        db.executemany("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", rows)
    removed = int((c.keep0 & ~keep).sum())
    restored = int((~c.keep0 & keep).sum())
    rej = sum(1 for m in st["mics"].values() if m.get("reject"))
    summ = dict(micrographs=len(rows), picks=int(keep.sum()) + na, input_picks=int(c.keep0.sum()), removed=removed,
                restored=restored, added=na, rejected_micrographs=rej,
                seen=sum(1 for m in st["mics"].values() if m.get("seen")), threshold=th, source=src.name,
                diameter_a=job.params.get("diameter_a"))
    try:
        _figure(job.out("review.png"), np.asarray(per_in), np.asarray(per_out), c.score, c.keep0, keep[:c.n],
                f"{job.name}: {summ['picks']:,} picks kept of {summ['input_picks']:,} ({removed:,} removed, "
                f"{restored + na:,} restored or added, {rej} micrographs rejected)")
    except Exception as e:                            # noqa: BLE001 - a figure never fails the job
        log(f"[review] no figure: {e}")
    log(f"[review] {summ['picks']:,} picks on {len(rows):,} micrographs (input {summ['input_picks']:,}: {removed:,} "
        f"removed, {restored:,} restored, {na:,} added, {rej} micrographs rejected)")
    project.set_status(job, "finished", summ, _when=("waiting", "running"))   # (atomic: not over a job cancelled
    return summ                                                               # while its picks were written)


def confirm(project: Project, job) -> dict:
    """The review is done: the picks table is written and the job finishes (jobs queued on it can run)."""
    job = project.job(job)
    with _held(job):                         # (after any edit in progress, and one confirmation only)
        job = project.job(job.id)
        if job.status != "waiting":
            raise ValueError(f"{job.name} is {job.status}, not waiting for a review")
        project.update_params(job, confirmed=True)
        out = run_reviewpicks(project, job)
    from . import audit
    audit.record(project, "picks.review_confirmed", job, **{k: out.get(k) for k in ("picks", "input_picks", "removed",
                                                                                   "restored", "added") if k in out})
    return out


def reopen(project: Project, job) -> Job:
    """A finished review back to waiting, while no job that uses it has started."""
    job = project.job(job)
    if job.status != "finished":
        raise ValueError(f"{job.name} is {job.status}")
    from .scheduler import resumes_from
    used = [project.job(d) for d in project.dependents(job)]
    started = [d.name for d in used if d.status in ("running", "finished") or resumes_from(d)]   # (a stopped Extract
    #                                                                       resumes with the particles it cut from these)
    if started:
        raise ValueError(f"{', '.join(started)} already used it: make a new Review picks job instead")
    project.update_params(job, confirmed=False)
    project.set_status(job, "waiting", dict(project.summary_of(job), waiting="go through the micrographs and confirm"))
    from . import audit
    audit.record(project, "picks.review_reopened", job)
    return project.job(job.id)


def key(s: dict) -> str:
    if s.get("waiting") and s.get("input_picks") is not None and s.get("removed") is None:
        return f"{s['input_picks']:,} picks to review"
    if s.get("picks") is None:
        return "picks to review"
    return f"{s['picks']:,} picks · {s.get('removed', 0):,} removed"


def _figure(path, per_in, per_out, score, keep0, keep, title_: str):
    from .plotstyle import STATUS, T, grid_y, plt, themed, title, top

    @themed
    def draw(path):
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
        title(fig, "Reviewed picks", title_)
        fig.subplots_adjust(top=top(fig, 0.86), bottom=0.16, left=0.07, right=0.98, wspace=0.25)
        ax = axes[0]
        f = np.isfinite(score)
        bins = np.histogram_bin_edges(score[f], bins=50) if f.any() else 10
        ax.hist([score[f & keep], score[f & keep0 & ~keep]], bins=bins, stacked=True,
                color=[T.series[0], STATUS["critical"]], label=["kept", "removed"])
        ax.set(xlabel="score", ylabel="candidates")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        grid_y(ax)
        ax = axes[1]
        x = np.arange(1, len(per_in) + 1)
        ax.plot(x, per_in, color=T.ink3, lw=1, label="input")
        ax.plot(x, per_out, color=T.series[0], lw=1.4, label="reviewed")
        ax.set(xlabel="micrograph", ylabel="picks")
        ax.legend(loc="upper right", fontsize=8, frameon=False)
        grid_y(ax)
        fig.savefig(path)
    draw(path)
