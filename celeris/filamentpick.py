# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""FilamentPick job: filaments picked by hand. On each micrograph you click a filament's start and end (and points
between them for a bent one); boxes are placed every step along the curve through those points (filament.curve, a
centripetal Catmull-Rom spline), each with the psi prior of the curve's local direction, one filament id per drawn
filament, the track length from its first box. It may start from an automatic job's filaments (traces: a filament
Pick job, a FilamentNet job, an earlier FilamentPick): those are shown with their score and a threshold, and you keep,
delete or redraw them. The job waits for you (as ReviewPicks); Finish writes a Pick job's output - the picks table
with the filament columns (psi_prior_deg, filament_id, track_len_a, bend_deg; manual = 1 for drawn segments) - so
Extract, the helical refinement's priors and gold-standard halves by filament, the RELION export and FilamentNet's
training read it as any filament picking job's.

    fp = filamentpick_job(project, 2, None, FilamentPickSettings(filament_width_a=180, filament_step_a=28))
    set_mic(project, fp, stem, dict(fil=[[[100, 200], [900, 260]]], off=[2]))    saved as the user goes
    confirm(project, fp)                                                          the picks table, status finished
    reopen(project, fp)

Edits live in data/jNNN_filaments.json: the threshold for the traces, and per micrograph {fil: hand-drawn filaments
(lists of clicked points, A), off: ids of the traces' filaments removed, on: ids kept below the threshold, reject,
seen}. A trace that is edited becomes a drawn filament (its points copied, its id in off).
"""
from __future__ import annotations

import contextlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass, replace

import numpy as np

from . import pathmap
from . import filament as fl
from .jobspec import params_of, settings_of
from .project import SET_JOBS, Job, Project, logged

TRACE_TYPES = ("Pick", "FilamentNet", "FilamentPick", "ReviewPicks")     # inputs with filament segments
INHERIT = ("micrographs", "dark", "curate")


@dataclass
class FilamentPickSettings:
    filament_width_a: float = 0.0       # filament diameter (A); 0: the traces job's (needed without one)
    filament_step_a: float = 0.0        # distance between segment centres along a filament (A; usually a whole number
                                        # of helical rises); 0: the traces job's, or half the width
    threshold: float | None = None      # the traces' filaments kept from this score on (each micrograph's own can be
                                        # set on the page); empty: the traces job's own picks
    curate: int = 0                     # a micrograph set job (SET_JOBS): only its micrographs are shown and
                                        # picked, and an Extract of this job reads only those (set by choosing that job
                                        # as the micrographs input); 0: the traces job's, else every micrograph


UI = dict(
    name="Pick filaments by hand",
    blurb="Click each filament's start and end (and points in between for a bent one) on the micrographs; boxes are "
          "placed along it with its direction. Can start from automatically traced filaments that you keep, delete or "
          "redraw.",
    needs="Motion-corrected micrographs; optionally a job with traced filaments to start from.",
    typical="To pick a few filaments for training learned filament picking, to clean up automatic traces, or to pick "
            "a dataset with few filaments by hand. Then extract from this job.",
    inputs={"micrographs": dict(label="Micrographs", help="The motion-corrected, CTF-fitted micrographs: all of a "
                                "Motion & CTF job, those a Curate job kept, the starred ones or a Best micrographs "
                                "set. An Extract of this job then reads only those."),
            "traces": dict(label="Start from traced filaments", help="Optional: a job with filaments already traced "
                                                                    "(Pick in filament mode, learned filament picking, "
                                                                    "or another hand-picking job).")},
    fields={
        "filament_width_a": dict(label="Filament width (Å)", help="The filament's diameter. 0: that of the traced "
                                 "filaments' job.", level="basic", section=""),
        "filament_step_a": dict(label="Distance between segments (Å)", help="How far apart the boxes are along each "
                                "filament, usually a whole number of helical rises. 0: that of the traced filaments' "
                                "job, or half the width.", level="basic", section=""),
        "curate": dict(label="Only these micrographs", help="A micrograph set (Curate, Starred, Best micrographs or "
                       "Micrograph subset): only its micrographs are shown and picked, and an Extract of this job "
                       "reads only those. Set by choosing that job as the micrographs. 0: the traced filaments' job's, else all.", level="advanced",
                       section="Micrographs", job_types=SET_JOBS),
        "threshold": dict(label="Starting score threshold", help="Keep traced filaments scoring at least this when "
                          "you start. Empty: the traced job's own picks. You can change it on the page.",
                          level="basic", section=""),
    })


def _width_step(project: Project, s: FilamentPickSettings, traces: Job | None) -> tuple[float, float]:
    w = s.filament_width_a or (float(traces.params.get("filament_width_a") or 0) if traces is not None else 0.0)
    if not w > 0:
        raise ValueError("Pick filaments by hand: set the filament width (filament_width_a)")
    st = s.filament_step_a or (float(traces.params.get("filament_step_a") or 0) if traces is not None else 0.0)
    return float(w), float(st or 0.5 * w)


def filamentpick_job(project: Project, micrographs=None, traces=None, s: FilamentPickSettings | None = None,
                     label: str = "") -> Job:
    """A FilamentPick job: waiting for the user at once when its inputs are there, else queued (run_filamentpick
    makes it wait when they are). micrographs: a MotionCtf job (default: the traces job's)."""
    s = s or FilamentPickSettings()
    from .jobspec import refuse
    if s.threshold is not None and not traces:      # (stored, nothing to threshold: refused)
        refuse("threshold keeps the traced filaments of a traces job from this score on: give the traces "
               "input, or leave threshold empty")
    tj = project.job(traces) if traces else None
    if tj is not None and not fl.is_filament_job(tj):
        raise ValueError(f"{tj.name} holds no traced filaments (a Pick job with a filament width, a FilamentNet or "
                         f"FilamentPick job)")
    if micrographs is None:
        if tj is None:
            raise ValueError("Pick filaments by hand needs micrographs (or a job with traced filaments)")
        micrographs = tj.params["micrographs"]
    mj = project.job(micrographs)
    if mj.type in SET_JOBS:                                   # a micrograph set (jobinputs.apply stores these as
        s = replace(s, curate=mj.id)                          # curate already): its micrographs only
        mj = project.job(mj.params["micrographs"])
    w, st = _width_step(project, s, tj)
    params = dict(params_of(s), filament_width_a=w, filament_step_a=st, diameter_a=w, micrographs=mj.id,
                  traces=tj.id if tj is not None else 0, dark=bool(tj.params.get("dark", True)) if tj else True)
    if not s.curate and tj is not None and tj.params.get("curate"):
        params["curate"] = tj.params["curate"]
    cj = project.job(params["curate"]) if params.get("curate") else None
    if cj is not None and int(cj.params.get("micrographs") or -1) != mj.id:     # (a set of another job's micrographs
        refuse(f"curate {cj.name} is a set of other micrographs than {mj.name}: give a set of {mj.name}'s "  # keeps
               f"micrographs, or leave curate empty")                                                     # none)
    j = project.new_job("FilamentPick", params, [mj] + ([tj] if tj is not None else []) + ([cj] if cj is not None else []),
                        label or (f"of{tj.id:03d}" if tj is not None else "hand"))
    if mj.status == "finished" and all(x is None or x.status == "finished" for x in (tj, cj)):
        project.set_status(j, "waiting", dict(waiting="draw the filaments on the micrographs"))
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
    p = job.find("filaments.json")
    if p is None:
        return dict(threshold=settings_of(job, FilamentPickSettings).threshold, mics={}, t_edit=0.0)
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


def _save_state(job: Job, st: dict):
    p = job.out("filaments.json")
    tmp = f"{p}.tmp{os.getpid()}.{threading.get_ident()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(st, fh)
    pathmap.replace(tmp, p)


def _editable(job: Job):
    if job.status != "waiting":
        raise ValueError(f"{job.name} is {job.status}: open it again to change the filaments")


class _Traces:
    """The traces job's segments grouped by micrograph and filament: per micrograph its rows a:b, per filament its
    rows (ordered along it), score, the input's keep, edge share."""

    def __init__(self, project: Project, src: Job):
        z = project.table(src, "picks").read()
        n = len(z["movie"])
        self.z = z
        ids, start = np.unique(z["movie"], return_index=True)
        o = np.argsort(start)
        ids, start = ids[o].astype(np.int64), start[o]
        end = np.append(start[1:], n)
        self.seg = {int(m): (int(a), int(b)) for m, a, b in zip(ids, start, end)}
        self.keep0 = np.asarray(z.get("keep", np.ones(n)), bool)
        self.score = np.asarray(z.get("score", np.ones(n)), np.float64)
        self.fid = np.asarray(z.get("filament_id", np.zeros(n)), np.int64)
        self.track = np.asarray(z.get("track_len_a", np.zeros(n)), np.float64)
        self.edge = np.asarray(z["edge"], np.float64) if "edge" in z else None
        self.ok = np.ones(n, bool)
        if "inside" in z:
            self.ok &= np.asarray(z["inside"]) > 0
        if "local_mean" in z:
            self.ok &= np.abs(np.asarray(z["local_mean"])) <= float(src.params.get("max_mean", 3.0) or 3.0)
        if self.edge is not None:
            self.ok &= self.edge <= fl.MAX_EDGE
        self.n = n

    def filaments(self, movie_id: int) -> list[dict]:
        """The micrograph's traced filaments: id, rows (absolute, ordered along it), score, keep0."""
        a, b = self.seg.get(int(movie_id), (0, 0))
        out = []
        f = self.fid[a:b]
        for i in np.unique(f[f > 0]):
            r = a + np.flatnonzero(f == i)
            r = r[np.argsort(self.track[r], kind="stable")]         # (pieces: along the trace, the gaps between)
            out.append(dict(id=int(i), rows=r, score=float(np.nanmax(self.score[r])), keep0=bool(self.keep0[r].any())))
        return out

    def kept_rows(self, movie_id: int, th, m: dict) -> np.ndarray:
        """Boolean over the micrograph's rows a:b: the traced segments kept for threshold th and the edits m."""
        a, b = self.seg.get(int(movie_id), (0, 0))
        k = np.zeros(b - a, bool)
        if m.get("reject"):
            return k
        off, on = set(m.get("off", ())), set(m.get("on", ()))
        for f in self.filaments(movie_id):
            r = f["rows"] - a
            if f["id"] in off:
                continue
            if f["id"] in on:
                k[r] = self.ok[f["rows"]] | self.keep0[f["rows"]]
            elif th is None:
                k[r] = self.keep0[f["rows"]]
            else:
                k[r] = (self.score[f["rows"]] >= th) & self.ok[f["rows"]]
        return k


_cache: dict = {}


def traces_of(project: Project, src) -> _Traces:
    src = project.job(src)
    p = os.path.join(src.path, "picks", "index.json")
    try:
        stamp = os.stat(p).st_mtime_ns
    except OSError:
        stamp = None
    key = (os.path.realpath(project.root), src.id)
    hit = _cache.get(key)
    if hit is None or hit[0] != stamp:
        if len(_cache) > 3:
            _cache.clear()
        hit = _cache[key] = (stamp, _Traces(project, src))
    return hit[1]


def _clean_mic(m: dict) -> dict:
    out = {}
    fil = []
    for q in m.get("fil") or []:
        pts = [[round(float(p[0]), 1), round(float(p[1]), 1)] for p in q
               if len(p) >= 2 and math.isfinite(float(p[0])) and math.isfinite(float(p[1]))]
        if len(pts) >= 2:
            fil.append(pts)
    if fil:
        out["fil"] = fil
    for k in ("off", "on"):
        v = sorted({int(i) for i in (m.get(k) or [])})
        if v:
            out[k] = v
    th = m.get("th")
    if th is not None and math.isfinite(float(th)):
        out["th"] = round(float(th), 5)
    for k in ("reject", "seen"):
        if m.get(k):
            out[k] = True
    return out


def _hand_segments(job: Job, m: dict) -> list[dict]:
    """The drawn filaments' segments (filament.segments_along): one dict per filament."""
    step = float(job.params["filament_step_a"])
    return [fl.segments_along(q, step) for q in (m.get("fil") or [])] if not m.get("reject") else []


def _counts(project: Project, job: Job, tr, mid: int, th, m: dict) -> tuple[int, int]:
    """(segments, filaments) on a micrograph for the threshold and edits."""
    n = f = 0
    if tr is not None:
        a, _ = tr.seg.get(mid, (0, 0))
        k = tr.kept_rows(mid, m.get("th", th) if m.get("th") is not None else th, m)
        n += int(k.sum())
        f += len(np.unique(tr.fid[a + np.flatnonzero(k)])) if k.any() else 0
    for s in _hand_segments(job, m):
        n += len(s["xy_a"])
        f += 1
    return n, f


def _num(v, nd=None):
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if not math.isfinite(v) else (round(v) if nd is None else round(v, nd))


def state(project: Project, job) -> dict:
    """What the page shows: every micrograph (stem, CTF numbers, segments and filaments now, drawn, traced, own
    threshold, rejected / seen), the threshold, the traces' score range, totals."""
    job = project.job(job)
    st = load_state(job)
    tj = project.job(job.params["traces"]) if job.params.get("traces") else None
    tr = traces_of(project, tj) if tj is not None else None
    mics = project.micrographs(job.params["micrographs"])
    if job.params.get("curate"):
        from . import curate as cur
        cj = project.job(job.params["curate"])
        mics = mics[~mics["movie_id"].astype(int).isin(cur.rejected(project, cj, mics["movie_id"], strict=True))]
    th = st.get("threshold")
    rows = []
    for r in mics.itertuples():
        mid = int(r.movie_id)
        m = st["mics"].get(str(mid)) or {}
        n, f = _counts(project, job, tr, mid, th, m)
        rows.append(dict(stem=r.stem, movie_id=mid, segments=n, filaments=f, drawn=len(m.get("fil") or []),
                         traced=len(tr.filaments(mid)) if tr is not None else 0, th=m.get("th"),
                         reject=bool(m.get("reject")), seen=bool(m.get("seen")),
                         edited=bool(m.get("fil") or m.get("off") or m.get("on")),
                         defocus_a=_num(0.5 * (r.defocus_u + r.defocus_v)) if r.defocus_u is not None else None,
                         ctf_fit_a=_num(r.ctf_fit_res, 2)))
    lo, hi = 0.0, 1.0
    if tr is not None and tr.n:
        sc = tr.score[np.isfinite(tr.score) & (tr.fid > 0)]
        if len(sc):
            lo, hi = float(sc.min()), float(sc.max())
    in_th = None
    if tj is not None:
        tab = project.pick_table(tj)
        ths = tab["threshold"].to_numpy(float) if len(tab) else np.zeros(0)
        ths = ths[np.isfinite(ths)]
        in_th = _num(np.median(ths), 4) if len(ths) else None
    return dict(job=job.name, status=job.status, traces=tj.name if tj is not None else None,
                traces_type=tj.type if tj is not None else None,
                width_a=float(job.params["filament_width_a"]), step_a=float(job.params["filament_step_a"]),
                threshold=th, input_threshold=in_th, score_lo=round(lo, 4), score_hi=round(hi, 4), mics=rows,
                segments=int(sum(r["segments"] for r in rows)), filaments=int(sum(r["filaments"] for r in rows)),
                drawn=int(sum(r["drawn"] for r in rows)), seen=int(sum(r["seen"] for r in rows)),
                rejected=int(sum(r["reject"] for r in rows)), t_edit=st.get("t_edit", 0.0))


def _row(project: Project, job: Job, stem: str):
    mi = project.micrographs(job.params["micrographs"])
    row = mi[mi["stem"] == os.path.basename(stem)]
    if not len(row):
        raise KeyError(f"no micrograph {stem}")
    return row.iloc[0]


def mic(project: Project, job, stem: str) -> dict:
    """One micrograph: pixel size, shape, display binning (micview.raw_png's), the traced filaments (id, points
    along them, score, the input's keep, segment centres, the piece of the filament each lies on) and the edits."""
    job = project.job(job)
    row = _row(project, job, stem)
    mid = int(row.movie_id)
    st = load_state(job)
    tj = project.job(job.params["traces"]) if job.params.get("traces") else None
    fils = []
    if tj is not None:
        tr = traces_of(project, tj)
        z = tr.z
        for f in tr.filaments(mid):
            r = f["rows"]
            xy = np.stack([z["x_a"][r], z["y_a"][r]], 1)
            pc = np.asarray(z["piece"])[r] if "piece" in z else np.zeros(len(r))    # (a filament cut at contamination:
            fils.append(dict(id=f["id"], xy=np.round(xy, 1).tolist(), score=_num(f["score"], 4), keep0=f["keep0"],
                             ok=bool(tr.ok[r].any()), piece=np.nan_to_num(pc).astype(int).tolist()))   # piece by piece)
    ny, nx = int(row.ny), int(row.nx)
    return dict(stem=row.stem, movie_id=mid, apix=float(row.apix), shape=[ny, nx],
                bin=max(1, int(math.ceil(max(ny, nx) / 1024))), traces=fils, edit=st["mics"].get(str(mid)) or {},
                threshold=st.get("threshold"), width_a=float(job.params["filament_width_a"]),
                step_a=float(job.params["filament_step_a"]),
                defocus_a=_num(0.5 * (row.defocus_u + row.defocus_v)) if row.defocus_u is not None else None,
                ctf_fit_a=_num(row.ctf_fit_res, 2))


def set_mic(project: Project, job, stem: str, edit: dict) -> dict:
    """A micrograph's edits, replaced as a whole ({fil, off, on, th, reject, seen}). Returns its counts now and the
    drawn filaments' segments (for the page to draw the boxes)."""
    job = project.job(job)
    _editable(job)
    mid = int(_row(project, job, stem).movie_id)
    m = _clean_mic(edit or {})
    with _held(job):
        _editable(project.job(job.id))       # (confirmed meanwhile: refused, not lost)
        st = load_state(job)
        if m:
            st["mics"][str(mid)] = m
        else:
            st["mics"].pop(str(mid), None)
        st["t_edit"] = time.time()
        _save_state(job, st)
    tr = traces_of(project, job.params["traces"]) if job.params.get("traces") else None
    n, f = _counts(project, job, tr, mid, st.get("threshold"), m)
    segs = [dict(xy=np.round(s["xy_a"], 1).tolist(), psi=np.round(s["psi_prior_deg"], 2).tolist())
            for s in _hand_segments(job, m)]
    return dict(stem=os.path.basename(stem), segments=n, filaments=f, edit=m, drawn=segs)


def preview(project: Project, job, points: list) -> dict:
    """The segments a drawn filament would get (for the page while drawing)."""
    job = project.job(job)
    s = fl.segments_along(points, float(job.params["filament_step_a"]))
    return dict(xy=np.round(s["xy_a"], 1).tolist(), psi=np.round(s["psi_prior_deg"], 2).tolist())


def set_threshold(project: Project, job, threshold, clear: bool = False) -> dict:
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
    return state(project, job)


# ------------------------------------------------------------------------------------------- the job
@logged
def run_filamentpick(project: Project, job, log=print) -> dict:
    """Not confirmed yet: wait for the user. Confirmed: write the picks table, finish."""
    job = project.job(job)
    for i in ("micrographs", "traces"):
        if job.params.get(i):
            src = project.job(job.params[i])
            if src.status != "finished":
                raise ValueError(f"{src.name} is {src.status}: it is not there yet")
    if not job.params.get("confirmed"):
        r = state(project, job)
        summ = dict(micrographs=len(r["mics"]), segments=r["segments"], filaments=r["filaments"],
                    waiting="draw the filaments on the micrographs")
        project.set_status(job, "waiting", summ)
        log(f"[filamentpick] {len(r['mics']):,} micrographs" + (f", {r['filaments']:,} traced filaments of "
                                                                f"{r['traces']}" if r["traces"] else "")
            + ": waiting for you")
        return summ
    return _finish(project, job, log)


def _finish(project: Project, job: Job, log=print) -> dict:
    st = load_state(job)
    th = st.get("threshold")
    tj = project.job(job.params["traces"]) if job.params.get("traces") else None
    tr = traces_of(project, tj) if tj is not None else None
    base = {} if tr is None else {k: np.asarray(v) for k, v in tr.z.items() if k != "movie"}
    names = list(base) if base else []
    for c in ("x_a", "y_a", "keep", "score", "local_std", "local_mean", "psi_prior_deg", "filament_id",
              "track_len_a", "bend_deg", "inside", "manual"):
        if c not in names:
            names.append(c)
    fill = dict(keep=True, score=np.nan, local_std=1.0, local_mean=0.0, inside=1.0, manual=1.0, bend_deg=0.0, piece=0.0,
                seg_score=np.nan, edge=0.0, region=1.0, template=-1.0)
    mics = project.micrographs(job.params["micrographs"])
    if job.params.get("curate"):
        from . import curate as cur
        cj = project.job(job.params["curate"])
        mics = mics[~mics["movie_id"].astype(int).isin(cur.rejected(project, cj, mics["movie_id"], strict=True))]
    parts, movies, rows = [], [], []
    n_hand = n_traced = n_fil = 0
    top = float(np.nanmax(tr.score)) if tr is not None and tr.n and np.isfinite(tr.score).any() else 1.0
    for r in mics.itertuples():
        mid = int(r.movie_id)
        m = st["mics"].get(str(mid)) or {}
        t = m["th"] if m.get("th") is not None else th
        cols = {c: [] for c in names}
        nk = 0
        fid_next = 1
        if tr is not None:
            a, b = tr.seg.get(mid, (0, 0))
            k = tr.kept_rows(mid, t, m)
            for c in names:
                cols[c].append(k if c == "keep" else base[c][a:b] if c in base else
                               np.zeros(b - a) if c == "manual" else np.full(b - a, fill.get(c, 0.0)))
            nk += int(k.sum())
            n_traced += int(k.sum())
            n_fil += len(np.unique(tr.fid[a + np.flatnonzero(k)])) if k.any() else 0
            fid_next = int(tr.fid[a:b].max()) + 1 if b > a else 1
        for i, s in enumerate(_hand_segments(job, m)):
            n = len(s["xy_a"])
            if not n:
                continue
            vals = dict(x_a=s["xy_a"][:, 0], y_a=s["xy_a"][:, 1], psi_prior_deg=s["psi_prior_deg"],
                        track_len_a=s["track_len_a"], bend_deg=s["bend_deg"], filament_id=np.full(n, fid_next + i),
                        keep=np.ones(n, bool), score=np.full(n, top), seg_score=np.full(n, top))
            for c in names:
                cols[c].append(np.asarray(vals[c]) if c in vals else np.full(n, fill.get(c, 0.0)))
            nk += n
            n_hand += n
            n_fil += 1
        cat = {c: (np.concatenate(v) if v else np.zeros(0)) for c, v in cols.items()}
        nn = len(cat["x_a"])
        if nn:
            parts.append(cat)
            movies.append(np.full(nn, mid))
        rows.append((job.id, mid, "picks", nn, nk, float("nan") if t is None else float(t), time.time()))
    out = {c: np.concatenate([p[c] for p in parts]) if parts else np.zeros(0) for c in names}
    out["keep"] = out["keep"].astype(bool)
    for c in names:
        if c != "keep":
            out[c] = out[c].astype(np.float32)
    movie = np.concatenate(movies).astype(np.uint32) if movies else np.zeros(0, np.uint32)
    project.table(job, "picks").write(out, movie)
    with project._db() as db:
        db.execute("DELETE FROM picks WHERE job_id=?", (job.id,))
        db.executemany("INSERT OR REPLACE INTO picks VALUES (?,?,?,?,?,?,?)", rows)
    rej = sum(1 for m in st["mics"].values() if m.get("reject"))
    drawn = sum(len(m.get("fil") or []) for m in st["mics"].values() if not m.get("reject"))
    summ = dict(micrographs=len(rows), picks=n_hand + n_traced, segments=n_hand + n_traced, filaments=n_fil,
                drawn_filaments=drawn, drawn_segments=n_hand, traced_segments=n_traced, rejected_micrographs=rej,
                seen=sum(1 for m in st["mics"].values() if m.get("seen")), threshold=th,
                traces=tj.name if tj is not None else None, filament_width_a=job.params["filament_width_a"],
                filament_step_a=job.params["filament_step_a"])
    log(f"[filamentpick] {n_hand + n_traced:,} segments of {n_fil:,} filaments on {len(rows):,} micrographs "
        f"({drawn} drawn: {n_hand:,} segments; {n_traced:,} traced segments kept; {rej} micrographs rejected)")
    project.set_status(job, "finished", summ, _when=("waiting", "running"))   # (atomic: not over a job cancelled
    return summ                                                               # while its picks were written)


def confirm(project: Project, job) -> dict:
    job = project.job(job)
    with _held(job):                         # (after any edit in progress, and one confirmation only)
        job = project.job(job.id)
        if job.status != "waiting":
            raise ValueError(f"{job.name} is {job.status}, not waiting for filaments")
        project.update_params(job, confirmed=True)
        out = run_filamentpick(project, job)
    from . import audit
    audit.record(project, "filaments.confirmed", job, **{k: v for k, v in (out or {}).items()
                                                        if isinstance(v, (int, float, str)) and k != "seconds"})
    return out


def reopen(project: Project, job) -> Job:
    """A finished job back to waiting, while no job that uses it has started."""
    job = project.job(job)
    if job.status != "finished":
        raise ValueError(f"{job.name} is {job.status}")
    used = [project.job(d) for d in project.dependents(job)]
    started = [d.name for d in used if d.status in ("running", "finished")]
    if started:
        raise ValueError(f"{', '.join(started)} already used it: make a new Pick filaments by hand job instead")
    project.update_params(job, confirmed=False)
    project.set_status(job, "waiting", dict(project.summary_of(job), waiting="draw the filaments and confirm"))
    return project.job(job.id)


def key(s: dict) -> str:
    if s.get("waiting") and s.get("drawn_filaments") is None:
        return "filaments to draw"
    if s.get("segments") is None:
        return ""
    return f"{s['segments']:,} segments · {s.get('filaments', 0):,} filaments"
