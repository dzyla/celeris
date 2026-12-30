# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Micrographs of a movie job for the dashboard, while it runs and after (live processing during collection): the per-micrograph
numbers so far (mic_rows: CTF, motion, picks) and, per micrograph, preview files the dashboard's worker makes as
micrographs come in (warm: data/NNN/Preview/<stem>.png raw binned micrograph, .ps.png spectrum beside the fitted CTF,
.json the 1D CTF fit, global and local motion, patch defocus) - the page filters and draws from them. Read-only
for the jobs' own files; the job never waits for any of this.
"""
from __future__ import annotations

import collections
import functools
import glob
import io
import json
import math
import os
import threading
import time

import numpy as np

from . import pathmap
from .figjson import _clean
from .jobrules import PICK2D_JOB_TYPES
from .project import Project


def _mc_job(project: Project, job):
    j = project.job(job)
    if j.type == "ImportMicrographs":                 # its page is the panel of the MotionCtf job it made
        mc = j.params.get("micrographs_job")
        return project.job(int(mc)) if mc else None
    return project.motion_job(j)             # (a micrograph set: its own MotionCtf job)


def _stats_dir(project: Project, mc) -> str:
    """mc: the MotionCtf job or its number."""
    return os.path.join(project.root, "data", f"{getattr(mc, 'id', mc):03d}", "Stats")


def _stats_files(project: Project, mc) -> list[str]:
    """Every micrograph's stats file: Stats/<movie subdir>/<stem>.json (Project.per_movie; the subdir is the movies'
    folder under the import root, often one level or more)."""
    return glob.glob(os.path.join(_stats_dir(project, mc), "**", "*.json"), recursive=True)


def _stats_path(project: Project, mc, stem: str) -> str:
    p = os.path.join(_stats_dir(project, mc), stem + ".json")
    if os.path.exists(p):
        return p
    mv = project.movie_by_stem(stem)
    if mv is not None and mv["subdir"]:
        return os.path.join(_stats_dir(project, mc), mv["subdir"], stem + ".json")
    return p


def _failed_defocus(s: dict, du, dv):
    """A failed fit's defocus as drop_failed_ctf judges it (curate._failed_defocus, not rounded: _build_rows gives the
    row ctf_failed_drop from it with curate.failed_drops); None for a fit that did not fail."""
    if not s.get("ctf_failed"):
        return None
    from .curate import _failed_defocus as fd
    d = fd(s, None if du is None or dv is None else 0.5 * (float(du) + float(dv)))
    return None if not math.isfinite(d) else d


def _ctf_row(s: dict) -> dict:
    du, dv = s.get("defocus_u"), s.get("defocus_v")
    r = dict(defocus_a=None if du is None else round(0.5 * (du + dv)),
             astigmatism_a=None if du is None else round(abs(du - dv)), angle=s.get("angle"),
             ctf_fit_a=None if s.get("fit_res_a") is None else round(float(s["fit_res_a"]), 2),
             ctf_score=s.get("ctf_score"), drift_a=s.get("motion_path_a"), local_rms_a=s.get("local_rms_a"),
             tilt_deg=s.get("ctf_tilt_deg"), frames=s.get("frames"), ice_ring=s.get("ice_ring"),
             exposure_e_a2=s.get("exposure_e_a2"), ctf_failed=s.get("ctf_failed") or None,
             ctf_failed_code=s.get("ctf_failed_code") or None,
             ctf_failed_defocus_a=_failed_defocus(s, du, dv),
             ctf_unflipped=bool(s.get("ctf_failed_fit")) and du is not None and float(du) + float(dv) == 0,
             ctf_warning=s.get("ctf_warning") or None, ctf_rings=s.get("ctf_rings"),
             ice_share=s.get("ice_share"), phase_shift_deg=s.get("phase_shift_deg"))
    if (s.get("ctf_phase_test") or {}).get("reason") == "ambiguous_sign":
        r["phase_ambiguous"] = True
    if s.get("ctf_phase_unresolved"):
        r["phase_unresolved"] = True     # (pipeline_movie.phase_unresolved: defocus and phase not resolved)
        from .pipeline_movie import PHASE_MIN_WINDOWS
        r["phase_min_windows"] = PHASE_MIN_WINDOWS                # (the page's tip says the number)
    from .curate import defocus_spread_a, supported_phase_fit
    if supported_phase_fit(s):
        r["ctf_rings_exempt"] = True   # plot the measured ring count but apply the same limit as Curate
    dz = defocus_spread_a(s.get("ctf_patch"))        # (_build_rows: ctf_fit_floor_a, as curate.judge)
    if dz is not None:
        r["ctf_dz_a"] = round(dz, 1)
    return {k: (None if isinstance(v, float) and not math.isfinite(v) else v) for k, v in r.items()}


def family(project: Project, job) -> dict:
    """The movie jobs shown together: the MotionCtf job, its Pick job and that Pick job's Extract job (the job asked
    about, or the latest one; a running one first) - motion, CTF and picks of each micrograph on one panel."""
    j = project.job(job)
    mc = _mc_job(project, j)
    out = dict(mc=mc, pick=None, extract=None, denoise=None)
    if mc is None:
        return out
    from .denoise import latest_for                   # its denoised pictures: the panel's raw / denoised switch
    out["denoise"] = j if j.type == "Denoise" else latest_for(project, mc)
    jobs = project.jobs()

    def latest(typ, key, parent):
        c = [project.job(int(r.id)) for r in jobs[jobs["type"] == typ].itertuples()]
        c = [x for x in c if int(x.params.get(key, -1)) == parent.id and x.status not in ("cancelled", "deleted")]
        c.sort(key=lambda x: (x.status == "running", x.id))
        return c[-1] if c else None
    out["pick"] = j if j.type in PICK2D_JOB_TYPES else (
        (project.job(j.params["picks"]) if j.params.get("picks") else None) if j.type == "Extract"   # 0: imported
        else latest("Pick", "micrographs", mc))
    if out["pick"] is None and j.type == "Extract":     # an imported Extract (ImportParticles) has no Pick job
        out["extract"] = j
    if out["pick"] is not None:
        out["extract"] = j if j.type == "Extract" else latest("Extract", "picks", out["pick"])
    return out


# ------------------------------------------------------------------------------- the panel's rows, incrementally
# Polled every 5 s while a movie job runs, opened again at every page view; 10,000 micrographs = 10,000 stats files of
# up to 110 kB, 3.5 MB of rows. What keeps it cheap: _Stats (a folder unchanged: not one stat per file; a file changed:
# only its head parsed; after a restart the sidecar), a chain's rows made again only when its signature changed
# (_chain), and mic_rows_since (a poll carries the rows changed since the last one).
_HEAD = 16384                     # MotionCtf's numbers come before the motion paths, which are most of the file
_ROWS_VERSION = 7                 # of _ctf_row: the sidecars of another version are not read (2: ctf_dz_a,
                                  # 3: ctf_failed_defocus_a, 4: ctf_unflipped, 5: phase_ambiguous, 6: ctf_rings_exempt,
                                  # 7: phase_unresolved)
_SIDECAR_S = 60.0                 # a sidecar written at most this often while files change
_FULL_S = 30.0                    # every file looked at again this often, folder changed or not (a file written in place)
_RACY_S = 2.0                     # a folder changed this recently may change again within its mtime's resolution
_KEEP = 4                         # MotionCtf jobs / chains kept in memory (~1 kB per micrograph each)


def _stats_row(path: str) -> dict:
    """_ctf_row of a stats file, parsing its head alone when the file is MotionCtf's (these keys, in this order: all
    the row's numbers before "shifts"; pipeline.process_movie_motion). Anything else: the whole file."""
    with open(path, "rb") as fh:
        head = fh.read(_HEAD)
        k = head.find(b', "shifts": ')
        if k >= 0:
            try:
                s = json.loads(head[:k] + b"}")
            except ValueError:
                s = {}
            if "ctf" in s and "fit_res_a" in s:
                return _ctf_row(s)
        return _ctf_row(json.loads(head + fh.read()))


class _Stats:
    """The rows of one MotionCtf job's stats files, kept current with as few file-system calls as it can: while no
    folder under Stats changed, none per file (stats files are replaced by rename, so a new or remade one changes its
    folder's mtime; a file written in place is seen within _FULL_S). rev counts the changes."""

    def __init__(self, top: str, sidecar: str):
        self.top, self.sidecar = top, sidecar
        self.dirs: dict = {}      # folder -> its mtime_ns at the last look
        self.files: dict = {}     # path -> ((mtime_ns, size), mtime, row)
        self.rev = 0
        self.looked = 0.0         # time of the last look at every file
        self.dirty = True         # a file could not be read (being written), or a folder changed just before the look
        self.loaded = False
        self.saved = (0, 0.0)     # rev and time of the last sidecar

    def _unchanged(self) -> bool:
        if self.dirty or not self.dirs or time.time() - self.looked > _FULL_S:
            return False
        try:
            return all(os.stat(d).st_mtime_ns == m for d, m in self.dirs.items())
        except OSError:
            return False

    def _walk(self):
        """(every *.json file under Stats as glob's "**/*.json" finds them, folder mtimes before they were listed)."""
        dirs, found, todo = {}, [], [self.top]
        while todo:
            d = todo.pop()
            try:
                dirs[d] = os.stat(d).st_mtime_ns
                with os.scandir(d) as it:
                    for e in it:
                        if e.name.startswith("."):
                            continue
                        if e.is_dir():
                            todo.append(e.path)
                        elif e.name.endswith(".json"):
                            found.append(e.path)
            except OSError:
                continue
        return dirs, found

    def _load_sidecar(self) -> dict:
        try:
            with open(self.sidecar, encoding="utf-8") as fh:
                d = json.load(fh)
            if d.get("version") != _ROWS_VERSION:
                return {}
            return {os.path.join(self.top, k): ((v[0], v[1]), v[2]) for k, v in d["rows"].items()}
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError):
            return {}

    def _save_sidecar(self):
        """Beside the stats (not under Stats: its files are the micrographs); a read-only project just has none."""
        rows = {os.path.relpath(p, self.top): [k[0], k[1], r] for p, (k, _, r) in self.files.items()}
        tmp = f"{self.sidecar}.tmp{os.getpid()}_{threading.get_ident()}"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(dict(version=_ROWS_VERSION, rows=rows), fh)
            pathmap.replace(tmp, self.sidecar)
        except OSError:
            pass
        self.saved = (self.rev, time.time())

    def refresh(self) -> int:
        if self._unchanged():
            return self.rev
        start = time.time()
        known = self._load_sidecar() if not self.loaded else {}
        self.loaded = True
        dirs, found = self._walk()
        files, todo = {}, []
        for p in found:
            try:
                st = os.stat(p)
            except OSError:
                continue
            key = (st.st_mtime_ns, st.st_size)
            hit = self.files.get(p)
            if hit is not None and hit[0] == key:
                files[p] = hit
            elif p in known and known[p][0] == key:
                files[p] = (key, st.st_mtime, known[p][1])
            else:
                todo.append((p, key, st.st_mtime))
        parsed = _parse_all(todo)
        self.dirty = len(parsed) < len(todo) or any(start - m / 1e9 < _RACY_S for m in dirs.values())
        for p, key, t, row in parsed:
            files[p] = (key, t, row)
        if files.keys() != self.files.keys() or parsed or known:
            self.rev += 1
        self.files, self.dirs, self.looked = files, dirs, start
        if self.rev != self.saved[0] and (parsed or not os.path.exists(self.sidecar)) \
                and (not self.saved[1] or time.time() - self.saved[1] > _SIDECAR_S):
            self._save_sidecar()
        return self.rev


def _parse_all(todo: list) -> list:
    """[(path, key, mtime, row)] of the files that could be read (the others: being written). Threads for the reads
    (a network disk's waits; the parsing itself takes turns)."""
    def one(a):
        try:
            return (*a, _stats_row(a[0]))
        except (OSError, ValueError):
            return None
    if len(todo) < 32:
        got = [one(a) for a in todo]
    else:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(8) as ex:
            got = list(ex.map(one, todo))
    return [g for g in got if g is not None]


class _Chain:
    """One job's panel: its rows, and the revision each last changed at (mic_rows_since)."""
    _next = 0

    def __init__(self):
        _Chain._next += 1
        self.uid = f"{os.getpid()}-{_Chain._next}"
        self.sig = None
        self.rows: list = []
        self.revs: dict = {}      # stem -> the rev its row last changed
        self.rev = 0
        self.floor = 0            # a row left at this rev: an older client needs everything
        self.ice = None           # {ref, mfp}: every row's ice_a follows from its exposure (see _chain)
        self.lock = threading.Lock()


_STATS: "collections.OrderedDict" = collections.OrderedDict()
_CHAINS: "collections.OrderedDict" = collections.OrderedDict()
_cache_lock = threading.Lock()


def _kept(cache, key, make):
    """The cached object under key (least recently used ones go past _KEEP)."""
    with _cache_lock:
        v = cache.get(key)
        if v is None:
            v = cache[key] = make()
        cache.move_to_end(key)
        while len(cache) > _KEEP:
            cache.popitem(last=False)
        return v


def failed_drop_rows(rows, mc):
    """Each row of a failed CTF fit gets ctf_failed_drop: curate drop_failed_ctf's rule (curate.failed_drops on the
    fit's own, unrounded defocus, ctf_failed_defocus_a), so the panel's page leaves out what Curate and the Extract
    gate leave out - the page does not decide it again from rounded numbers."""
    rows = [r for r in rows if r.get("ctf_failed")]
    if not rows:
        return
    from .curate import failed_bounds, failed_drops
    b = failed_bounds(mc)
    stain = bool(mc.params.get("stain"))
    for r in rows:
        d = r.get("ctf_failed_defocus_a")             # (negative stain: a flip fit not phase-flipped is kept, as
        r["ctf_failed_drop"] = (not (stain and r.get("ctf_unflipped"))       # curate._no_ctf)
                                and failed_drops(r, float("nan") if d is None else d, b))


def _build_rows(project: Project, fam: dict, files: dict) -> list[dict]:
    mc = fam["mc"]
    rows = {}
    for p, (_, t, row) in files.items():
        stem = os.path.splitext(os.path.basename(p))[0]
        rows[stem] = dict(stem=stem, t=t, **row)
    if not rows and mc.params.get("imported") and not mc.params.get("from_micrographs"):
        rows = _catalog_rows(project, mc)             # an import's stand-in MotionCtf: no stats files, its catalog rows
    if any(r.get("ctf_dz_a") for r in rows.values()):    # tilted micrographs: their CTF-fit limit's floor (curate.judge)
        from .curate import TILT_FIT_MARGIN
        from .engine import Optics
        lam = Optics(float(mc.params.get("kv") or 300.0), 2.7, 0.1).wavelength
        for r in rows.values():
            if r.get("ctf_dz_a"):
                r["ctf_fit_floor_a"] = round(TILT_FIT_MARGIN * math.sqrt(lam * float(r["ctf_dz_a"])), 2)
    failed_drop_rows(rows.values(), mc)
    if fam["pick"] is not None:
        with project._db() as c:
            got = c.execute("SELECT v.stem, p.n_candidates, p.n_kept, p.threshold, p.created "
                            "FROM picks p JOIN movies v ON v.id = p.movie_id "
                            "WHERE p.job_id=?", (fam["pick"].id,)).fetchall()
        running_tm = fam["pick"].type == "TemplateMatch" and fam["pick"].status == "running"
        for stem, nc, nk, th, created in got:
            r = rows.get(stem)
            if r is not None:
                r["candidates"], r["picks"] = int(nc), int(nk)
                if running_tm:                       # the figure and timing record may follow the catalog commit
                    r.update(threshold=th, done_t=created)
        if float(fam["pick"].params.get("filament_width_a") or 0) > 0:
            for stem, n in _filament_counts(project, fam["pick"], project.pick_table(fam["pick"])).items():
                if stem in rows:
                    rows[stem]["filaments"] = n
        if fam["pick"].type == "Pick":                # automatic blob: candidates above every noise copy's highest peak
            from .pipeline import noise_picks         # (0: the picks are not told from noise - a warning)
            for stem, d in noise_picks(fam["pick"]).items():
                if stem in rows:
                    rows[stem]["pick_above"] = d.get("above")
        if fam["pick"].type == "TemplateMatch":       # its own numbers per micrograph: z, depth, ice tilt, time
            for stem, d in _tm_records(fam["pick"]).items():
                if stem in rows:
                    r = rows[stem]
                    r.update({k: d.get(k) for k in TM_KEYS if k not in r})
                    r.setdefault("done_t", d.get("t"))
    if fam["extract"] is not None:
        with project._db() as c:
            got = c.execute("SELECT v.stem, k.n FROM chunks k JOIN movies v ON v.id = k.movie_id WHERE k.job_id=?",
                            (fam["extract"].id,)).fetchall()
        for stem, n in got:
            if stem in rows:
                rows[stem]["particles"] = int(n)
    out = sorted(rows.values(), key=lambda r: (r["t"], r["stem"]))        # (same mtime on a coarse clock: not listing order)
    from .preprocess import ICE_MFP_A, relative_thickness   # relative to the brightest micrographs so far
    ice = relative_thickness([np.nan if r.get("exposure_e_a2") is None else r["exposure_e_a2"] for r in out],
                             mc.params.get("ice_mfp_a", ICE_MFP_A))
    for i, r in enumerate(out):
        r["ice_a"] = None if not np.isfinite(ice[i]) else round(float(ice[i]), 1)
        r["i"] = i + 1
        r["t"] = round(r["t"], 1)
    return out


def _catalog_stats(row) -> dict:
    """Catalog-only micrographs have the same CTF in the list, detail and spectrum overlay."""
    du, dv, angle, res = (float(row[k]) if row[k] is not None else math.nan
                          for k in ("defocus_u", "defocus_v", "defocus_angle", "ctf_fit_res"))
    have = math.isfinite(du) and math.isfinite(dv) and (du or dv)
    s = json.loads(row["meta"] or "{}") or {}
    s.update(micrograph=row["path"], apix=float(row["apix"]), defocus_u=du if have else None,
             defocus_v=dv if have else None, angle=angle if have and math.isfinite(angle) else None,
             fit_res_a=res if math.isfinite(res) else None)
    return s


def _catalog_rows(project: Project, mc) -> dict:
    """The rows of a MotionCtf job an import made (ImportParticles, a ParticleSets join: importinfo.py), which has no
    stats files: each micrograph's catalog row - its pixel size, shape and the defocus the import gave it (an
    ImportParticles: the median of its particles'; nothing was fitted, so no fit resolution, motion or ice)."""
    return {r.stem: dict(stem=r.stem, t=float(r.created or 0), **_ctf_row(_catalog_stats(r._asdict())))
            for r in project.micrographs(mc).itertuples()}


def _signature(project: Project, fam: dict, rev: int) -> tuple:
    """Everything the rows are made from, in one catalog read: unchanged, the rows are too."""
    mc, pick, ex = fam["mc"], fam["pick"], fam["extract"]
    picks = chunks = catalog = None
    with project._db() as c:
        if mc.params.get("imported") and not mc.params.get("from_micrographs"):
            # Catalog-only joins have no Stats files to advance the panel revision.
            catalog = c.execute("SELECT COUNT(*), MAX(created) FROM micrographs WHERE job_id=?", (mc.id,)).fetchone()
        if pick is not None:
            picks = c.execute("SELECT COUNT(*), MAX(created), SUM(n_candidates), SUM(n_kept) FROM picks WHERE job_id=?",
                              (pick.id,)).fetchone()
        if ex is not None:
            chunks = c.execute("SELECT COUNT(*), MAX(created), SUM(n) FROM chunks WHERE job_id=?", (ex.id,)).fetchone()
    tm = None
    if pick is not None and pick.type == "TemplateMatch":
        tm = (pick.status, _tm_record_key(pick))
    if pick is not None and pick.type == "Pick":
        p = pick.find("noise_picks.jsonl")
        tm = _mtime_ns(p) if p else None
    thr = None if pick is None else (pick.params.get("threshold_rev"), str(pick.params.get("threshold_applied")))
    return (rev, catalog, mc.id, mc.params.get("ice_mfp_a"), None if pick is None else pick.id, picks,
            None if ex is None else ex.id, chunks, tm, thr)


def _chain(project: Project, job) -> "_Chain | None":
    """The job's chain with its rows current; None: no MotionCtf job above it."""
    fam = family(project, job)
    mc = fam["mc"]
    if mc is None:
        return None
    top = _stats_dir(project, mc)
    from .access import cache_path               # (a view-only server's: its own folder, access.cache_path)
    rows_file = cache_path(os.path.join(os.path.dirname(top), "mic_rows.json"))
    st = _kept(_STATS, (top, rows_file), lambda: _Stats(top, rows_file))
    ch = _kept(_CHAINS, (project.root, project.job(job).id), _Chain)
    with ch.lock:
        rev = st.refresh()
        sig = _signature(project, fam, rev)
        if sig != ch.sig:
            rows = _build_rows(project, fam, st.files)     # (_ctf_row's numbers are finite; only TM's may not be)
            if fam["pick"] is not None and fam["pick"].type == "TemplateMatch":
                rows = _clean(rows)
            old = {r["stem"]: r for r in ch.rows}
            ch.rev += 1
            if old.keys() - {r["stem"] for r in rows}:
                ch.floor = ch.rev
            # ice_a is relative to the 98th percentile of all exposures so far: every new micrograph moves every row's
            # a little. Not a change of the row: a poll sends the reference and the page works ice_a out (dash.js)
            revs = {}
            for r in rows:
                o, stem = old.get(r["stem"]), r["stem"]
                if o is None:
                    revs[stem] = ch.rev
                else:
                    ice, r["ice_a"] = r["ice_a"], o["ice_a"]
                    revs[stem] = ch.revs[stem] if o == r else ch.rev
                    r["ice_a"] = ice
            from .preprocess import ICE_MFP_A, ice_reference
            ch.ice = dict(ref=ice_reference([np.nan if r.get("exposure_e_a2") is None else r["exposure_e_a2"] for r in rows]),
                          mfp=mc.params.get("ice_mfp_a", ICE_MFP_A))
            ch.rows, ch.revs, ch.sig = rows, revs, sig
    return ch


def mic_rows(project: Project, job) -> list[dict]:
    """One row per micrograph done so far, in processing order: stem, its CTF / motion numbers and - from the Pick and
    Extract jobs of the same chain (family) - candidates, picks, particles."""
    ch = _chain(project, job)
    return [] if ch is None else [dict(r) for r in ch.rows]


def mic_rows_since(project: Project, job, since: str | None = None) -> dict:
    """mic_rows for a poll: {rows, rev, n, partial, ice}. since = the rev of an earlier answer: partial and rows = only
    the rows changed since (n = the number of rows there are now: merged by stem and ordered by i, with ice_a = mfp
    ln(ref / exposure) for every row from ice {ref, mfp} rounded to 0.1 A, they are mic_rows). A rev it cannot answer
    for (another process, a row went) gives every row, partial False."""
    ch = _chain(project, job)
    if ch is None:
        return dict(rows=[], rev="", n=0, partial=False, ice=None)
    with ch.lock:
        rows, revs, rev, floor, uid, ice = ch.rows, ch.revs, ch.rev, ch.floor, ch.uid, ch.ice
    at = None
    if since:
        u, _, r = str(since).rpartition(".")
        if u == uid and r.isdigit() and floor <= int(r) <= rev:
            at = int(r)
    if at is None:
        return dict(rows=rows, rev=f"{uid}.{rev}", n=len(rows), partial=False, ice=ice)
    return dict(rows=[r for r in rows if revs[r["stem"]] > at], rev=f"{uid}.{rev}", n=len(rows), partial=True, ice=ice)


_fil_cache: dict = {}


def _filament_counts(project: Project, job, tab) -> dict:
    """Kept filaments per micrograph (stem -> count) of a filament picking job (segments with a filament_id); {} for
    particle picking. Read again only when the job's picks table changed."""
    if not float(job.params.get("filament_width_a") or 0) > 0:
        return {}
    key = (len(tab), float(tab["created"].max()) if len(tab) and "created" in tab else 0.0,
           int(tab["n_kept"].sum()) if len(tab) else 0)
    hit = _fil_cache.get(job.path)
    if hit is not None and hit[0] == key:
        return hit[1]
    out = {str(st): 0 for st in tab["stem"]}
    try:
        z = project.table(job, "picks").read(["filament_id", "keep"])
        stems = dict(zip(tab["movie_id"].astype(int), tab["stem"]))
        mv, fid = np.asarray(z["movie"], np.int64), np.asarray(z["filament_id"], np.int64)
        keep = np.asarray(z["keep"], bool) & (fid > 0)
        for m in np.unique(mv):
            sel = (mv == m) & keep
            if int(m) in stems:
                out[stems[int(m)]] = int(len(np.unique(fid[sel])))
    except (KeyError, OSError, ValueError):           # no filament column: an older job
        out = {}
    _fil_cache[job.path] = (key, out)
    return out


TM_KEYS = ("z_median", "dz_median_a", "depth_spread_a", "depth_spread_raw_a", "ice_tilt_deg", "ice_tilt_dir_deg",
           "plane", "seconds", "threshold")
_tm_cache: dict = {}


def _tm_record_key(job) -> tuple:
    from .tm2d import MIC_RESULT_DIR
    paths = (job.find("tm_mics.jsonl"), job.find(MIC_RESULT_DIR))
    return tuple((p, _mtime_ns(p)) for p in paths if p)


def _tm_records(job) -> dict:
    """A TemplateMatch job's per-micrograph numbers, cached until the diagnostics or saved results change."""
    from .tm2d import mic_records
    key = _tm_record_key(job)
    if not key:                                       # a job from before the file: from its picks table
        return _tm_from_picks(job)
    hit = _tm_cache.get(job.path)
    if hit is None or hit[0] != key:
        hit = (key, mic_records(job))
        _tm_cache[job.path] = hit
    return hit[1]


def _tm_from_picks(job) -> dict:
    """tm2d.mic_record of every micrograph from a TemplateMatch job's picks table (no times), cached by its size."""
    from .tm2d import mic_record
    project = Project(job.root)
    tab = project.pick_table(job)
    key = ("picks", len(tab), float(tab["created"].max()) if len(tab) else 0.0)
    hit = _tm_cache.get(job.path)
    if hit is not None and hit[0] == key:
        return hit[1]
    out = {}
    try:
        z = project.table(job, "picks").read(["x_a", "y_a", "score", "keep", "defocus_offset"])
    except Exception:                                 # noqa: BLE001 - nothing searched yet
        z = None
    if z is not None and len(z["score"]):
        stems = dict(zip(tab["movie_id"].astype(int), tab["stem"]))
        ths = dict(zip(tab["movie_id"].astype(int), tab["threshold"].astype(float)))
        mv = np.asarray(z["movie"])
        ids, start = np.unique(mv, return_index=True)
        order = np.argsort(start)
        ids, start = ids[order], start[order]
        end = np.append(start[1:], len(mv))
        for m, a, b in zip(ids, start, end):
            if int(m) not in stems:
                continue
            r = dict(xy_a=np.stack([z["x_a"][a:b], z["y_a"][a:b]], 1), z=np.asarray(z["score"][a:b]),
                     dz=np.asarray(z["defocus_offset"][a:b]), threshold=ths[int(m)])
            rec = mic_record(stems[int(m)], r, np.asarray(z["keep"][a:b], bool), 0.0)
            rec.update(seconds=None, t=None)
            out[rec["stem"]] = rec
    _tm_cache[job.path] = (key, out)
    return out


def _micrograph(project: Project, mc, stem: str):
    st = _stats_path(project, mc, stem)
    if os.path.exists(st):
        with open(st, encoding="utf-8") as fh:
            s = json.load(fh)
    else:                                             # no stats file (micrographs registered directly): the catalog
        try:
            r = project.micrograph(mc, stem=stem)
        except KeyError:
            raise FileNotFoundError(f"no micrograph {stem} in {mc.name}") from None
        s = _catalog_stats(r)
    from .maputil import read_micrograph
    try:
        img = read_micrograph(project.abs(s["micrograph"]), np.float32)
    except FileNotFoundError:                         # freed to save space (micfree.py): its previews stay
        from .micfree import Freed, missing_message
        why = missing_message(project, s["micrograph"], stem)
        if why is None:
            raise
        raise Freed(why) from None
    return img, float(s.get("apix") or mc.params["apix"]), s


def _bin(img: np.ndarray, size: int):
    """Block-mean binning to <= size pixels on the long side."""
    f = max(1, int(math.ceil(max(img.shape) / size)))
    h, w = (img.shape[0] // f) * f, (img.shape[1] // f) * f
    return img[:h, :w].reshape(h // f, f, w // f, f).mean((1, 3)), f


def _png(a: np.ndarray, lo_hi=(0.5, 99.5)) -> "Image":
    from PIL import Image
    lo, hi = np.percentile(a, lo_hi)
    return Image.fromarray((np.clip((a - lo) / max(hi - lo, 1e-12), 0, 1) * 255).astype(np.uint8))


@functools.lru_cache(maxsize=64)
def mic_png(root: str, job_id: int, stem: str, size: int = 1024, picks: bool = True, lowpass_a: float = 20.0) -> bytes:
    """One micrograph for display: binned to `size`, low-passed to `lowpass_a`; a Pick job's candidates drawn as
    circles (kept: blue, rejected: faint)."""
    from PIL import ImageDraw
    from .plots_preprocess import display_blur
    project = Project(root)
    j = project.job(job_id)
    mc = _mc_job(project, j)
    img, apix, _ = _micrograph(project, mc, stem)
    small, f = _bin(img, size)
    small = display_blur(small, apix * f, lowpass_a)
    im = _png(small).convert("RGB")
    pj = family(project, j)["pick"]
    if picks and pj is not None:
        mv = project.movie_by_stem(stem)
        if mv is not None:
            try:
                p = project.picks(pj, int(mv["id"]))
            except Exception:                         # noqa: BLE001 - not picked yet
                p = None
            if p is not None and len(p["xy_a"]):
                d = ImageDraw.Draw(im)
                r = 0.5 * float(pj.params.get("diameter_a", 150)) / (apix * f)
                keep = np.asarray(p.get("keep", np.ones(len(p["xy_a"]), bool)), bool)
                for (x, y), k in zip(np.asarray(p["xy_a"]) / (apix * f), keep):
                    if not k:
                        d.ellipse([x - r, y - r, x + r, y + r], outline=(120, 120, 120), width=1)
                for (x, y), k in zip(np.asarray(p["xy_a"]) / (apix * f), keep):
                    if k:
                        d.ellipse([x - r, y - r, x + r, y + r], outline=(57, 135, 229), width=2)
    buf = io.BytesIO()
    im.save(buf, format="PNG", optimize=False)
    return buf.getvalue()


def _fit_tile(shape, tile: int = 512) -> int:
    """The spectrum tile for a picture of this shape: `tile`, else 256, else the picture's short side (even) - a
    micrograph smaller than the tile (binned, cropped) has no tile of that size to average."""
    m = int(min(shape))
    return tile if m >= tile else 256 if m >= 256 else m // 2 * 2


@functools.lru_cache(maxsize=32)
def _spectrum(root: str, mc_id: int, stem: str, tile: int = 512, spots: bool = True):
    """The micrograph's tile power spectrum (amplitudes) as the full centred plane, cached: the 2D picture and the
    1D fit plot share it. Computed in the dashboard (its request threads), never in the job's process.
    spots False: sharp peaks (lattice / ice reflections, layer lines) left as they are (the full-spectrum view).
    Returns (plane, apix, stats, MotionCtf job, tile): the tile is smaller than asked for a smaller micrograph."""
    import torch
    from .preprocess import power_spectrum
    project = Project(root)
    mc = project.job(mc_id)
    img, apix, s = _micrograph(project, mc, stem)
    from .engine import freqs
    from .preprocess import spot_mask
    tile = _fit_tile(img.shape, tile)
    ps = power_spectrum(torch.as_tensor(img), apix, tile).sqrt()
    fy, fx = freqs(tile, ps.device)
    k = torch.sqrt(fy[:, None] ** 2 + fx[None, :] ** 2) / (tile * apix)
    spots = spot_mask(ps, k, z=6.0 if spots else 0.0)  # layer lines / ice spots: shown as their ring's median, so the
    if bool(spots.any()):                             # picture's contrast is set by the Thon rings (and the fit used
        r = torch.round(k / k[0, 1]).long()           # these pixels the same way)
        n = torch.bincount(r[~spots], minlength=int(r.max()) + 1).clamp_min(1)
        mean = torch.bincount(r[~spots], ps[~spots], minlength=int(r.max()) + 1) / n
        ps = torch.where(spots, mean[r], ps)
    return _full_plane(ps.numpy(), tile), apix, s, mc, tile


def _flat(full: np.ndarray, tile: int, apix: float):
    """The spectrum less its smooth radial background (rings stand out); radius map."""
    from scipy import ndimage
    yy, xx = np.indices((tile, tile)) - tile // 2
    r = np.hypot(yy, xx)
    ri = np.round(r).astype(int)
    prof = ndimage.median(full, labels=ri, index=np.arange(ri.max() + 1))
    return full - ndimage.uniform_filter1d(prof, 15)[ri], r, ri


def _ctf2(s: dict, mc, tile: int, apix: float) -> np.ndarray | None:
    import torch
    from .engine import Optics, ctf_2d
    if s.get("defocus_u") is None:
        return None
    p = torch.zeros(1, 6)
    p[0, 0], p[0, 1], p[0, 2], p[0, 5] = s["defocus_u"], s["defocus_v"], s["angle"], 1.0
    p[0, 3] = float(s.get("phase_shift_deg") or 0.0)    # a phase plate's shift (fitted or imported)
    opt = Optics(mc.params["kv"], mc.params["cs_mm"], mc.params["amp_contrast"])
    g = torch.as_tensor(np.arange(tile) - tile // 2, dtype=torch.float32)
    return ctf_2d(p, opt, g, g, tile * apix)[0].pow(2).numpy()


def _phase_terms(s: dict, mc):
    from .engine import Optics
    opt = Optics(mc.params["kv"], mc.params["cs_mm"], mc.params["amp_contrast"])
    lam, cs = opt.wavelength, opt.cs_mm * 1e7
    return (math.pi * lam, 0.5 * math.pi * cs * lam ** 3,       # (constant phase: amplitude contrast + a phase plate's)
            math.atan(opt.q0 / math.sqrt(1 - opt.q0 ** 2)) + math.radians(float(s.get("phase_shift_deg") or 0.0)))


def _equiphase_radius(s: dict, mc, tile: int, apix: float) -> np.ndarray | None:
    """Each pixel of the centred full plane at the radius (Fourier pixels) where the CTF at the mean defocus has the
    phase the fitted, astigmatic CTF has at that pixel (engine.ctf_2d's convention: df = mean + half the difference
    x cos 2(angle - defocus angle), angle = atan2(y, x)); averaging over it keeps the Thon rings of an astigmatic
    spectrum sharp. None without a fit or without astigmatism."""
    du, dv, da = s.get("defocus_u"), s.get("defocus_v"), s.get("angle")
    if du is None or dv is None or abs(float(du) - float(dv)) < 1.0 or float(du) + float(dv) <= 0:
        return None
    a1, a2, _ = _phase_terms(s, mc)
    yy, xx = np.indices((tile, tile)) - tile // 2
    k2 = (xx * xx + yy * yy) / (tile * apix) ** 2
    dfm = 0.5 * (float(du) + float(dv))
    df = dfm + 0.5 * (float(du) - float(dv)) * np.cos(2 * (np.arctan2(yy, xx) - math.radians(float(da or 0))))
    c = a1 * df * k2 - a2 * k2 * k2                       # the pixel's phase (less the constant)
    b = a1 * dfm                                          # a2 u^2 - b u + c = 0, u = k_eq^2 (the root near c / b)
    disc = np.clip(b * b - 4 * a2 * c, 0, None)
    u = 2 * c / (b + np.sqrt(disc)) if a2 > 0 else c / b
    return np.sqrt(np.clip(u, 0, None)) * tile * apix


def _equiphase_ring(s: dict, mc, k0: float, n: int = 360):
    """(angles, |k| in 1/A) of the line where the fitted, astigmatic CTF has the phase the mean-defocus CTF has at k0:
    _equiphase_radius' level line at k0, angles as atan2(row, column) of the centred plane. None without astigmatism."""
    du, dv, da = s.get("defocus_u"), s.get("defocus_v"), s.get("angle")
    if du is None or dv is None or abs(float(du) - float(dv)) < 1.0 or float(du) + float(dv) <= 0:
        return None
    a1, a2, _ = _phase_terms(s, mc)
    dfm = 0.5 * (float(du) + float(dv))
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    df = dfm + 0.5 * (float(du) - float(dv)) * np.cos(2 * (th - math.radians(float(da or 0))))
    c0 = a1 * dfm * k0 * k0 - a2 * k0 ** 4                # a2 u^2 - a1 df u + c0 = 0, u = k^2 (the root near c0 / (a1 df))
    b = a1 * df
    u = 2 * c0 / (b + np.sqrt(np.clip(b * b - 4 * a2 * c0, 0, None)))
    return th, np.sqrt(np.clip(u, 0, None))


def _ctf2_1d(s: dict, mc, k: np.ndarray) -> np.ndarray:
    """CTF^2 at the mean defocus at spatial frequencies k (1/A): the curve the equi-phase average follows."""
    a1, a2, k3 = _phase_terms(s, mc)
    dfm = 0.5 * (float(s["defocus_u"]) + float(s["defocus_v"]))
    return np.sin(a1 * dfm * k * k - a2 * k ** 4 + k3) ** 2


def _preview_dir(project: Project, mc_id: int) -> str:
    return os.path.join(project.root, "data", f"{mc_id:03d}", "Preview")


def mic_state(root: str, job_id: int, stem: str) -> dict:
    """Can this micrograph be shown? For the pages when its picture does not load: {ok, purged, message}. Its statistics,
    picks and particles live elsewhere and stay, whatever happened to the file."""
    project = Project(root)
    mc = _mc_job(project, project.job(job_id))
    st = _stats_path(project, mc, stem)
    path = None
    if os.path.exists(st):
        with open(st, encoding="utf-8") as fh:
            path = json.load(fh).get("micrograph")
    try:
        row = project.micrograph(mc, stem=stem)
    except KeyError:
        row = {}
    path = path or row.get("path")
    if path and os.path.exists(project.abs(path)):
        return dict(ok=True, purged=False, message="")
    purged, movie = bool(mc.params.get("purged")), row.get("movie_path")
    kept = "Its statistics, picks and particles are kept."
    from .micfree import is_freed
    fr = is_freed(project, path) if path else None
    if fr is not None:                               # freed while its chain ran (micfree.py): Rebuild makes it again
        mj = project.job(fr["job_id"])
        again = movie and os.path.exists(project.abs(movie))
        msg = (f"This micrograph's file was freed to save disk space once it had been picked and extracted ({mj.name}). "
               f"Its statistics, previews, picks and particles are kept. "
               + ("Its rebuild is queued." if fr["state"] == "rebuild" else
                  "Rebuild makes it again from its movie." if again else
                  "Its movie is gone, so it cannot be made again."))
        return dict(ok=False, purged=False, freed=True, rebuild=bool(again) and fr["state"] != "rebuild",
                    rebuilding=fr["state"] == "rebuild", job=mj.name, movie_id=fr["movie_id"], message=msg)
    if row.get("movie_id") is not None:              # one micrograph purged (Best micrographs page): which quarantine
        from .storage import purged_movies
        tag = purged_movies(project).get(int(row["movie_id"]))
        if tag:
            return dict(ok=False, purged=True, message=f"This micrograph was purged ({tag}): its files are in that "
                        f"quarantine or deleted. {kept} Restore the quarantine on its Best micrographs page to see it.")
    mk = mc.params.get("made_by")
    if mc.params.get("imported") and mk and not mc.params.get("from_micrographs"):     # an import's stand-in
        try:
            mj = project.job(int(mk))
            who = f"{mj.name} ({mj.type})"
        except (KeyError, ValueError, TypeError):
            who = "the import"
        return dict(ok=False, purged=False, imported=True,
                    message=f"Not on this machine: {who} registered this micrograph by the path its file names "
                            f"({path or stem}); no micrograph or movie was imported. Its CTF (from the file), particles "
                            f"and their images are kept - the images are read from the particles' own files.")
    head = f"This micrograph's file was deleted to free disk space (job {mc.name} was purged), so it cannot be shown. {kept}" \
        if purged else f"This micrograph's file is missing, so it cannot be shown: {path or stem}. Celeris did not record " \
                       f"deleting it; it may have been moved. {kept}"
    if not movie or not os.path.exists(project.abs(movie)):
        again = "Its movie is gone too" + (f" ({movie})" if movie else "") + ", so it cannot be made again."
    elif purged:
        again = f"Its movie is still there, so rebuild_job {mc.name} in the MCP server makes it again."
    else:
        again = f"Its movie is still there: {movie}"
    return dict(ok=False, purged=purged, message=f"{head} {again}")


# previews made before this time are made again when asked (not by the warm worker: it only fills missing ones):
# the 1D CTF fit averaged at astigmatism-corrected radii and the fit-resolution ring drawn as an ellipse
_REMADE_AFTER = {".json": 1793913688, ".ps.png": 1793913688}


def _preview(project: Project, mc, stem: str, kind: str) -> str:
    return os.path.join(_preview_dir(project, mc.id), stem + kind)


def _cached(project: Project, mc, stem: str, kind: str, make):
    """A preview file of one micrograph (the dashboard's worker makes them as micrographs come in, see warm()):
    read when it is there and newer than the micrograph's stats, else made and written now."""
    from .access import cache_path
    p0 = _preview(project, mc, stem, kind)
    p = cache_path(p0)                                 # (a view-only server's: its own folder, access.cache_path; it
    st = _stats_path(project, mc, stem)                # reads the project's file when that one is current)
    floor = max(os.path.getmtime(st) if os.path.exists(st) else 0, _REMADE_AFTER.get(kind, 0))
    for q in dict.fromkeys((p0, p)):
        if os.path.exists(q) and os.path.getmtime(q) >= floor:
            with open(q, "rb") as fh:
                data = fh.read()
            return json.loads(data) if kind.endswith(".json") else data
    out = make()
    data = json.dumps(out).encode() if kind.endswith(".json") else out
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p + ".tmp", "wb") as fh:
        fh.write(data)
    pathmap.replace(p + ".tmp", p)
    return out


def detail(root: str, job_id: int, stem: str) -> dict:
    project = Project(root)
    return _detail(project, _mc_job(project, project.job(job_id)), stem)


def _detail(project: Project, mc, stem: str) -> dict:
    return _cached(project, mc, stem, ".json", lambda: _clean_json(mic_detail(project.root, mc.id, stem)))


def spectrum_png(root: str, job_id: int, stem: str, full: bool = False) -> bytes:
    project = Project(root)
    return _spectrum_png(project, _mc_job(project, project.job(job_id)), stem, full)


def _spectrum_png(project: Project, mc, stem: str, full: bool = False) -> bytes:
    if full:                                          # on request only (the preview worker makes the fit view)
        return _cached(project, mc, stem, ".psfull.png", lambda: ps_full_png(project.root, mc.id, stem))
    return _cached(project, mc, stem, ".ps.png", lambda: ps_png(project.root, mc.id, stem))


def raw_png(root: str, job_id: int, stem: str, size: int = 1024) -> bytes:
    """The micrograph binned to <= `size` px (1024; 2048 / 4096 for a page zoomed in: web/mictools.js), unfiltered, 8
    bits (median +- 4 sd): the page low-passes it and sets its grey levels itself (web/micdisplay.js, in floats: the
    noise dithers the 8 bits - 22 - 34 levels per sd of the ice on one of our sets / beta-gal / CB1 / T20S / stain - so the
    low-passed picture has no banding), and draws the picks."""
    project = Project(root)
    return _raw_png(project, _mc_job(project, project.job(job_id)), stem, size)


RAW_SIZES = (1024, 2048, 4096)


def _raw_png(project: Project, mc, stem: str, size: int = 1024) -> bytes:
    size = min(RAW_SIZES, key=lambda s: abs(s - int(size or 1024)))

    def make():
        img, apix, _ = _micrograph(project, mc, stem)
        small, _ = _bin(img, size)
        m, sd = float(np.median(small)), float(small.std())
        from PIL import Image
        a = np.clip((small - (m - 4 * sd)) / max(8 * sd, 1e-12), 0, 1)
        buf = io.BytesIO()
        Image.fromarray((a * 255).astype(np.uint8)).save(buf, format="PNG")
        return buf.getvalue()
    if size != 1024:                                   # on request only, for a zoomed page (the worker makes 1024)
        return _cached(project, mc, stem, f".{size}.png", make)
    return _cached(project, mc, stem, ".png", make)


def image_png(root: str, job_id: int, stem: str, size: int = 0, lowpass_a: float = 20.0, bar_a: float = 0.0,
              display: dict | None = None) -> bytes:
    """One micrograph of any micrograph job (MotionCtf, a picking job, Extract ...: its MotionCtf) as a picture from its
    full-size file, the micrograph tools' "Whole micrograph" download (starred.render_png: low-pass, the grey levels as
    the page shows them - `display`: contrast, invert, levels, flat, black, white -, scale bar)."""
    from .starred import render_png
    project = Project(root)
    mc = _mc_job(project, project.job(job_id))
    return render_png(project, mc, stem, size=size, lowpass_a=lowpass_a, bar_a=bar_a, **(display or {}))


def picks_of(project: Project, job, stem: str) -> dict:
    """The candidates of one micrograph of the chain's Pick job: centres (A), kept or not, the blob diameter."""
    fam = family(project, job)
    pj = fam["pick"]
    if pj is None:
        return dict(xy=[], keep=[])
    mv = project.movie_by_stem(stem)
    try:
        p = project.picks(pj, int(mv["id"]))
    except Exception:                                 # noqa: BLE001 - not picked yet
        return dict(xy=[], keep=[], diameter_a=pj.params.get("diameter_a"))
    keep = np.asarray(p.get("keep", np.ones(len(p["xy_a"]), bool)), bool)
    sc = p.get("score")
    from .pickthreshold import page_values           # (the page counts kept at a threshold itself: values as stored)
    out = dict(xy=np.round(np.asarray(p["xy_a"], np.float32), 1).tolist(), keep=keep.astype(int).tolist(),
               score=None if sc is None else page_values(sc),
               diameter_a=pj.params.get("diameter_a"), job=pj.name)
    if "region" in p:                                 # P(ice) of each candidate: the page's region slider
        out["region"] = page_values(p["region"])
    if pj.type in ("Pick", "DeepPick", "FilamentNet", "TemplateMatch") and sc is not None:
        from .pickthreshold import eligible, values    # the page redraws the picks at any threshold itself: kept =
        out["elig"] = eligible(pj, p).astype(int).tolist()   # elig & score >= threshold & region >= the limit
        th = float(p["threshold"])
        out["threshold"] = th if np.isfinite(th) else None          # (the one this micrograph's keep was made with)
        out["limit"] = values(pj)["min_ice"]
        out["rev"] = int(pj.params.get("threshold_rev") or 0)
        if "learned_ok" in p:                        # Pick learned_confirm: kept below the automatic threshold too
            out["learned"] = (np.nan_to_num(np.asarray(p["learned_ok"], np.float64)) > 0).astype(int).tolist()
        if pj.type == "TemplateMatch":               # the values the page colours by / its rules read
            from .pickthreshold import page_columns, with_rule_columns
            cols = page_columns(project, pj)              # (the rules' columns among them)
            q = with_rule_columns(project, pj, dict(p, movie=np.full(len(keep), int(mv["id"]))),
                                  [dict(col=c) for c in cols])
            out["values"] = {c: page_values(q[c]) for c in cols if c in q}
            out["elig"] = eligible(pj, q).astype(int).tolist()              # (the rules on the values made here)
            out["elig_nr"] = eligible(pj, q, rules=False).astype(int).tolist()
            # this micrograph's automatic z threshold: what "automatic" keeps by (its stored auto_th alone; the
            # catalog's threshold - its keep's, maybe a fixed z or the snr cut - is never read as it)
            from .pickthreshold import auto_thresholds
            at = auto_thresholds(dict(score=np.asarray(sc), **({"auto_th": p["auto_th"]} if "auto_th" in p else {})))
            if len(at) and np.isfinite(at[0]):
                out["auto_threshold"] = float(at[0])
    if "membrane_dist_a" in p:                        # Pick membranes: each pick's signed distance (A, + outside), the
        for k in ("membrane_dist_a", "membrane_normal_deg"):      # outward normal at its membrane, side decided, kept
            out[k] = [None if not np.isfinite(v) else round(float(v), 1) for v in np.asarray(p[k], np.float32)]
        for k in ("membrane_decided", "membrane_ok"):
            if k in p:
                out[k] = np.asarray(p[k]).astype(int).tolist()
        if "elig" in out and "membrane_ok" in p:      # eligible without the membrane rule: the page tries other values
            from .pickthreshold import eligible
            out["elig_nm"] = eligible(pj, dict(p, membrane_ok=np.ones(len(keep), np.float32))).astype(int).tolist()
        out["membrane_rev"] = int(pj.params.get("membrane_rev") or 0)
    if "filament_id" in p and len(p["filament_id"]):  # filament segments: the page draws each filament as a line
        out["fid"] = np.asarray(p["filament_id"], np.int64).tolist()
        if "piece" in p:                              # ... piece by piece (a filament cut at contamination: no line
            out["fpiece"] = np.nan_to_num(np.asarray(p["piece"], np.float64)).astype(np.int64).tolist()   # across)
        out["width_a"] = float(pj.params.get("filament_width_a") or pj.params.get("diameter_a") or 0)
    if "defocus_offset" in p:                         # TemplateMatch: each pick's depth (its defocus offset, A)
        out["dz"] = np.round(np.asarray(p["defocus_offset"], np.float32), 1).tolist()
        if "tilt" in p and "psi" in p and len(p["tilt"]):   # ... and its orientation: the template's z axis in the
            t, q = np.radians(np.asarray(p["tilt"], np.float64)), np.radians(np.asarray(p["psi"], np.float64))   # image
            # frame, the third column of the pose (RELION's Euler matrix: image = A @ map): x along the columns, y
            # along the rows, z = x cross y (into the picture)
            ax = np.stack([-np.cos(q) * np.sin(t), np.sin(q) * np.sin(t), np.cos(t)], 1)
            from .symalign import applied_sym
            if applied_sym(project, pj)[:1] in ("D", "T", "O", "I"):   # a 2-fold turns z over: the
                ax *= np.where(ax[:, 2:] > 0, -1.0, 1.0)     # axis has no sign - drawn pointing up (z <= 0)
                out.update(axis_signless=True, sym=applied_sym(project, pj))
            out["axis"] = np.round(ax, 3).tolist()
            if "rot" in p and len(p["rot"]) == len(p["tilt"]):   # ... and its viewing direction (RELION rot / tilt:
                from . import angdist                           # the page's angular distribution: each pick's BIN
                out["view"] = dict(bin=angdist.bin_index(p["rot"], p["tilt"]).tolist(),    # (angdist.bin_index - the
                                   nlon=angdist.NLON, nlat=angdist.NLAT)   # page bins no angle itself; -1: no angle)
                out["view_sym"] = applied_sym(project, pj)
        out["threshold"] = float(p["threshold"]) if np.isfinite(p["threshold"]) else None
    try:                                              # the page scales the picks to its picture of the micrograph (every
        r = project.micrograph(fam["mc"], int(mv["id"]))      # picker: a MotionCtf's stats have the size, imported or
        out.update(apix=float(r["apix"]), shape=[int(r["ny"]), int(r["nx"])])   # hand-made ones may not)
    except KeyError:
        pass
    from .jobview import _clean                       # NaN -> None: a column its older micrographs lack reads NaN there
    return _clean(out)                                # (tables.py _missing), and JSON has no NaN (Starlette refuses it)


_KINDS = (".json", ".ps.png", ".png")
_ACTIVE = ("running", "queued", "waiting")
_WARM_CAP = 400                                       # micrographs per job: the newest ones get previews
_RETRY_S, _TRIES = 30.0, 3                           # a micrograph whose previews failed (being written): again


class _Warmed:
    """What the preview worker knows of one MotionCtf job, so that a pass with nothing to do does almost no file
    system calls (each pass looked at every micrograph: 3-4 s of metadata calls per pass on a Windows drive)."""

    def __init__(self):
        self.done = {}            # stem -> its stats file's mtime_ns when its previews were there, newer than it
        self.failed = {}          # (stem, stats mtime_ns) -> (failures, when the last one was)
        self.run = None           # the run whose stats files were all looked at once (a running job: new ones only)
        self.complete = None      # (status, updated) of a job not running whose micrographs were all done
        self.seen = None          # the Preview folder's mtime after the worker's last look at it
        self.missing = 0          # micrographs given up because their file is not there (a job that has ended)


_warmed: dict = {}
_warmed_lock = threading.Lock()


def _mtime_ns(path: str):
    try:
        return os.stat(path).st_mtime_ns
    except OSError:
        return None


def _fresh(project: Project, mc_id: int, stem: str, stats_ns: int) -> bool:
    """All preview files of the micrograph are there and not older than its stats file."""
    d = _preview_dir(project, mc_id)
    for k in _KINDS:
        m = _mtime_ns(os.path.join(d, stem + k))
        if m is None or m < stats_ns:
            return False
    return True


def warm(project: Project, budget_s: float = 4.0) -> int:
    """The dashboard's preview worker: makes the preview files of micrographs that have none yet - the running
    MotionCtf jobs first, newest micrographs first (the newest _WARM_CAP of each job) - for at most budget_s seconds.
    Returns how many it made. Remembers per job which micrographs are done (by their stats file's mtime): a running
    job's pass lists its stats files and looks only at new ones; a finished job whose micrographs are all done is
    skipped until its catalog row changes (run again, more movies) or its Preview folder does (files deleted)."""
    t0, n = time.time(), 0
    jobs = project.jobs()
    rows = sorted(jobs[jobs["type"] == "MotionCtf"].itertuples(), key=lambda r: (r.status != "running", -int(r.id)))
    for r in rows:
        mc_id, active = int(r.id), r.status in _ACTIVE
        with _warmed_lock:
            w = _warmed.setdefault((project.root, mc_id), _Warmed())
        pdir = _preview_dir(project, mc_id)
        seen = _mtime_ns(pdir)
        if seen != w.seen:                            # changed since the worker's last look (deleted, purged, made by
            w.done.clear()                            # the page): every micrograph looked at again
            w.complete = w.run = None
        token = (r.status, float(r.updated))
        if not active and w.complete == token:
            continue
        try:
            run = (r.status, json.loads(r.params).get("run_started")) if active else None
        except (TypeError, ValueError):
            run = None
        known = active and run is not None and w.run == run     # a running job's done micrographs: not looked at
        todo = []
        for p in _stats_files(project, mc_id):
            stem = os.path.splitext(os.path.basename(p))[0]
            if known and stem in w.done:
                continue
            m = _mtime_ns(p)
            if m is not None and w.done.get(stem) != m:
                todo.append((m, stem))
        w.run = run
        todo.sort(reverse=True)
        for m, stem in todo[_WARM_CAP:]:             # older than the newest _WARM_CAP: no previews
            w.done[stem] = m
        todo = todo[:_WARM_CAP]
        mc, left = None, False
        for m, stem in todo:
            if time.time() - t0 > budget_s:
                w.seen = _mtime_ns(pdir)
                return n
            if _fresh(project, mc_id, stem, m):
                w.done[stem] = m
                continue
            tries, last = w.failed.get((stem, m), (0, 0.0))
            if tries >= _TRIES:                       # given up until its stats change (the page still tries)
                w.done[stem] = m
                continue
            if time.time() - last < _RETRY_S:
                left = True
                continue
            try:
                mc = mc or project.job(mc_id)
                from .micpreview import produce             # (and into the local cache on a slow disk)
                for kind in (".json", ".ps.png", ".png"):
                    produce(project, mc, stem, kind)
                w.done[stem] = m
                w.failed.pop((stem, m), None)
                n += 1
            except (FileNotFoundError, KeyError) if not active else ():
                # a job that has ended and has no file for this micrograph (purged, moved, a project of statistics
                # alone): nothing to retry - given up at once until its stats file changes (it was tried three times
                # 30 s apart, and while any was left every pass listed and looked at all the job's stats files again:
                # a 10,000-movie project kept the dashboard at 11 % CPU)
                w.done[stem] = m
                w.failed.pop((stem, m), None)
                w.missing += 1
            except Exception:                         # noqa: BLE001 - being written; again in a while
                w.failed[(stem, m)] = (tries + 1, time.time())
                left = True
        w.seen = _mtime_ns(pdir)
        w.complete = token if not active and not left else None
    return n


def _clean_json(d):
    if isinstance(d, dict):
        return {k: _clean_json(v) for k, v in d.items()}
    if isinstance(d, (list, tuple)):
        return [_clean_json(v) for v in d]
    if isinstance(d, (float, np.floating)):
        return float(d) if math.isfinite(d) else None
    if isinstance(d, np.integer):
        return int(d)
    return d


def _catalog_shape(project: Project, mc, stem: str):
    """(ny, nx) of a micrograph from the catalog's micrograph row, None if it has none."""
    mv = project.movie_by_stem(stem)
    try:
        r = project.micrograph(mc, int(mv["id"]))
        return [int(r["ny"]), int(r["nx"])]
    except (KeyError, ValueError, TypeError):
        return None


@functools.lru_cache(maxsize=64)
def mic_detail(root: str, job_id: int, stem: str, tile: int = 512) -> dict:
    """Data for the per-micrograph plots (drawn by the browser): the 1D CTF fit - the spectrum (background subtracted)
    averaged over each pixel's astigmatism-corrected radius (`_equiphase_radius`, as CTFFIND's 1D plot: with 1-2 kA of
    astigmatism a plain rotational average smeared the rings past the first few, and the fit curve drawn over it did
    not follow them) and the CTF^2 at the mean defocus scaled to it, against resolution - and the motion (global frame
    shifts; patch shifts when there are any)."""
    from scipy import ndimage
    project = Project(root)
    mc = _mc_job(project, project.job(job_id))
    full, apix, s, _, tile = _spectrum(root, mc.id, stem, tile)
    flat, r, ri = _flat(full, tile, apix)
    n = tile // 2
    idx = np.arange(1, n)
    k = idx / (tile * apix)                                        # 1/A
    eq = _equiphase_radius(s, mc, tile, apix)
    if eq is not None:
        ri = np.round(eq).astype(int)
    meas = ndimage.mean(flat, labels=ri, index=idx)
    loc = s.get("local") or None
    out = dict(stem=stem, res_a=[round(1 / x, 3) for x in k], measured=np.round(meas, 5).tolist(),
               fit_res_a=s.get("fit_res_a"), defocus_u=s.get("defocus_u"), defocus_v=s.get("defocus_v"),
               angle=s.get("angle"), phase_shift_deg=s.get("phase_shift_deg"), ctf_band_hi_a=s.get("ctf_band_hi_a"),
               frames=s.get("frames"),
               shifts=s.get("shifts"), apix=apix,
               shape=s.get("shape"), local=loc, ctf_patch=s.get("ctf_patch"),
               drift_a=s.get("motion_path_a"), local_rms_a=s.get("local_rms_a"))
    if not out["shape"]:                  # the page scales picks to the preview by it: without it (stats written by hand,
        out["shape"] = _catalog_shape(project, mc, stem)    # imports) the preview read as full size, picks 3x off
    c2 = _ctf2(s, mc, tile, apix)
    if c2 is not None:
        fit = _ctf2_1d(s, mc, k) if eq is not None else ndimage.mean(c2, labels=ri, index=idx)
        band = (k >= 1 / 30) & (k <= 1 / max(float(s.get("fit_res_a") or 6), 2.2 * apix))
        if band.sum() > 5:                      # scaled to the spectrum's local ring amplitude (its envelope)
            w = 15
            mf = ndimage.uniform_filter1d(fit, w)
            sf = np.sqrt(ndimage.uniform_filter1d((fit - mf) ** 2, w)) + 1e-9
            mm = ndimage.uniform_filter1d(meas, w)
            sm = np.sqrt(ndimage.uniform_filter1d((meas - mm) ** 2, w))
            out["fit"] = np.round(mm + (fit - mf) / sf * sm, 5).tolist()
    return {k_: (None if isinstance(v, float) and not math.isfinite(v) else v) for k_, v in out.items()}


@functools.lru_cache(maxsize=64)
def ps_png(root: str, job_id: int, stem: str, tile: int = 512) -> bytes:
    """The micrograph's power spectrum (left half, background subtracted, sharp peaks such as layer lines shown as their
    ring's median) beside the CTF^2 of its fit (right half, its rings fading beyond the fit resolution), centred and
    zoomed to 1.25 x the fit resolution, with a ring at the fit resolution: Thon rings that continue across the middle
    line = a good fit."""
    from PIL import ImageDraw
    from scipy import ndimage
    project = Project(root)
    mc = _mc_job(project, project.job(job_id))
    full, apix, s, _, tile = _spectrum(root, mc.id, stem, tile)
    flat, r, _ = _flat(full, tile, apix)
    flat = ndimage.gaussian_filter(flat, 1.0)
    band = (r > tile * apix / 30) & (r < tile * apix / 4)
    lo, hi = np.percentile(flat[band], [1, 99])
    left = np.clip((flat - lo) / max(hi - lo, 1e-12), 0, 1)
    out = left
    c2 = _ctf2(s, mc, tile, apix)
    if c2 is not None:
        kf = tile * apix / max(float(s.get("fit_res_a") or 0), 2 * apix)       # fit resolution (Fourier pixels)
        w = np.exp(-np.clip((r - kf) / (0.15 * kf), 0, None) ** 2)             # the model's rings fade beyond it: the
        c2 = 0.5 + (c2 - 0.5) * w                                               # fit claims nothing there
        out = np.where((np.arange(tile) >= tile // 2)[None, :], c2, left)
    # zoomed to where the rings are: 1.25 x the fit resolution's radius (at most Nyquist)
    rc = int(min(tile // 2, 1.25 * tile * apix / max(float(s.get("fit_res_a") or 0), 5.0)))
    out = out[tile // 2 - rc:tile // 2 + rc, tile // 2 - rc:tile // 2 + rc]
    from PIL import Image
    im = _png(out, (0, 100)).convert("RGB").resize((512, 512), Image.BICUBIC)
    z = 512 / (2 * rc)
    d = ImageDraw.Draw(im)
    if c2 is not None:                                # data | model; no CTF (ctf none): the plain spectrum
        d.line([(256, 0), (256, 512)], fill=(60, 60, 60), width=1)
    if s.get("fit_res_a"):
        rr = tile * apix / float(s["fit_res_a"]) * z
        ring = _equiphase_ring(s, mc, 1 / float(s["fit_res_a"]))
        if ring is not None:                          # the ring of the fit resolution's phase: an ellipse when
            th, kk = ring                             # astigmatic (a circle there cut across the rings it marks)
            pts = [(256 + float(q * tile * apix * z * math.cos(a)), 256 + float(q * tile * apix * z * math.sin(a)))
                   for a, q in zip(th, kk)]
            if max(math.hypot(x - 256, y - 256) for x, y in pts) < 256:
                d.line(pts + pts[:1], fill=(250, 178, 25), width=1)
        elif rr < 256:
            d.ellipse([256 - rr, 256 - rr, 256 + rr, 256 + rr], outline=(250, 178, 25), width=1)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


# reflections marked on the full spectrum (A): crystalline ice (hexagonal, strongest 3.67 / 3.90 / 3.44 A; the 3.7 A
# water ring of vitreous ice), graphene / graphene oxide support (2.13 A {1-100}, 1.23 A {11-20})
SPECTRUM_MARKS = ((3.7, "ice 3.7 Å"), (2.13, "graphene 2.13 Å"), (1.23, "graphene 1.23 Å"))


def full_window(flat: np.ndarray, r: np.ndarray, tile: int, apix: float):
    """The whole spectrum's grey window: 1 - 99.5 % of the flattened spectrum from 30 A to Nyquist; on a micrograph
    whose Nyquist is near or coarser than 30 A (screening, apix >= ~14 A) that band is (nearly) empty, so then every
    radius past the centre (an empty band made np.percentile raise)."""
    band = (r > tile * apix / 30) & (r < tile // 2)
    if band.sum() < 64:
        band = (r > 2) & (r < tile // 2)
    return np.percentile(flat[band], [1, 99.5])


def ps_full_png(root: str, job_id: int, stem: str, tile: int = 512) -> bytes:
    """The micrograph's whole power spectrum to Nyquist, nothing masked: sharp peaks (a graphene or graphene-oxide
    support's 2.13 / 1.23 A reflections, crystalline-ice spots, layer lines) stay. Background-flattened as the fit view
    (ps_png), contrast from 30 A to Nyquist; dashed circles at SPECTRUM_MARKS inside Nyquist, the fit resolution's
    ring in amber. The zoomed fit view stays the one to judge the CTF fit by."""
    from PIL import Image, ImageDraw
    from scipy import ndimage
    project = Project(root)
    mc = _mc_job(project, project.job(job_id))
    full, apix, s, _, tile = _spectrum(root, mc.id, stem, tile, False)
    flat, r, _ = _flat(full, tile, apix)
    flat = ndimage.gaussian_filter(flat, 0.6)
    lo, hi = full_window(flat, r, tile, apix)
    out = np.clip((flat - lo) / max(hi - lo, 1e-12), 0, 1)
    im = Image.fromarray((out * 255).astype(np.uint8)).convert("RGB").resize((512, 512), Image.BICUBIC)
    z = 512 / tile
    d = ImageDraw.Draw(im)
    font = None
    try:                                              # matplotlib's DejaVu Sans (has Å); else Pillow's own font
        from PIL import ImageFont
        from matplotlib import font_manager
        font = ImageFont.truetype(font_manager.findfont("DejaVu Sans"), 13)
    except (OSError, ImportError, ValueError):
        try:
            font = ImageFont.load_default(size=13)
        except (TypeError, OSError):
            font = None

    def label_at(x, y, text, fill):
        box = d.textbbox((x, y), text, font=font)
        d.rectangle([box[0] - 2, box[1] - 1, box[2] + 2, box[3] + 1], fill=(0, 0, 0))
        d.text((x, y), text, fill=fill, font=font)
    for res, label in SPECTRUM_MARKS:
        rr = tile * apix / res * z
        if rr >= 256 * 0.98:                          # beyond Nyquist: not in this spectrum
            continue
        for a0 in range(0, 360, 12):                  # dashed
            d.arc([256 - rr, 256 - rr, 256 + rr, 256 + rr], a0, a0 + 6, fill=(110, 190, 255), width=1)
        label_at(256 + rr * 0.71 + 2, 256 - rr * 0.71 - 16, label, (110, 190, 255))
    if s.get("fit_res_a"):
        rr = tile * apix / float(s["fit_res_a"]) * z
        if rr < 256:
            d.ellipse([256 - rr, 256 - rr, 256 + rr, 256 + rr], outline=(250, 178, 25), width=1)
    label_at(6, 492, f"edge: Nyquist {2 * apix:.2f} Å", (210, 210, 210))
    if s.get("fit_res_a"):
        label_at(6, 6, f"fit {float(s['fit_res_a']):.2f} Å", (250, 178, 25))
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return buf.getvalue()


_VIEW_MICS: "collections.OrderedDict" = None      # (root, MotionCtf id, stem, file mtime) -> (micrograph, apix): the last 2
_VIEW_LOCK = threading.Lock()


def _view_micrograph(project: Project, mc, stem: str):
    """The full-size micrograph for the view spectrum, the last two kept (a view that pans asks again and again)."""
    import collections
    global _VIEW_MICS
    st = _stats_path(project, mc, stem)
    key = (project.root, mc.id, stem, os.path.getmtime(st) if os.path.exists(st) else 0)
    with _VIEW_LOCK:
        if _VIEW_MICS is None:
            _VIEW_MICS = collections.OrderedDict()
        if key in _VIEW_MICS:
            _VIEW_MICS.move_to_end(key)
            return _VIEW_MICS[key]
    img, apix, _ = _micrograph(project, mc, stem)
    with _VIEW_LOCK:
        _VIEW_MICS[key] = (img, apix)
        while len(_VIEW_MICS) > 2:
            _VIEW_MICS.popitem(last=False)
    return img, apix


VIEW_PS_MIN = 256           # the view spectrum's smallest region (px): a smaller view is widened about its centre


def view_spectrum(root: str, job_id: int, stem: str, box_a=None, size: int = 256, edge_a: float = 0.0):
    """The power spectrum of the part of a micrograph in view (the micrograph tools' FFT inset, as EPU's): from the
    full-size micrograph file, not the binned preview, so the Thon rings reach Nyquist at any zoom. box_a = (x0, y0, x1,
    y1) in Å from the micrograph's corner (None: all of it); widened to VIEW_PS_MIN px about its centre. edge_a: the
    resolution at the picture's edge (0 or finer than Nyquist: Nyquist) - the inset's wheel zoom. Tiles of up to
    512 px (half-overlapping, tapered: preprocess.power_spectrum), amplitudes less their smooth radial background
    (_flat), grey window from 30 Å to Nyquist (full_window), at size x size px. Returns (PNG bytes, info)."""
    import torch
    from PIL import Image
    from scipy import ndimage
    from .preprocess import power_spectrum
    project = Project(root)
    mc = _mc_job(project, project.job(job_id))
    img, apix = _view_micrograph(project, mc, stem)
    return spectrum_of_region(img, apix, box_a, size, edge_a)


def spectrum_of_region(img: np.ndarray, apix: float, box_a=None, size: int = 256, edge_a: float = 0.0):
    """view_spectrum's picture of one micrograph array (apix Å / px): (PNG bytes, info)."""
    import torch
    from PIL import Image
    from scipy import ndimage
    from .preprocess import power_spectrum
    h, w = img.shape
    if box_a is None:
        x0, y0, x1, y1 = 0, 0, w, h
    else:
        x0, y0, x1, y1 = (int(round(float(v) / apix)) for v in box_a)
        x0, x1 = sorted((max(0, min(w, x0)), max(0, min(w, x1))))
        y0, y1 = sorted((max(0, min(h, y0)), max(0, min(h, y1))))
    m = min(VIEW_PS_MIN, w, h)                       # (a small view widened about its centre, inside the micrograph)
    if x1 - x0 < m:
        c = (x0 + x1) // 2
        x0 = max(0, min(w - m, c - m // 2)); x1 = x0 + m
    if y1 - y0 < m:
        c = (y0 + y1) // 2
        y0 = max(0, min(h - m, c - m // 2)); y1 = y0 + m
    crop = np.ascontiguousarray(img[y0:y1, x0:x1], dtype=np.float32)
    tile = _fit_tile(crop.shape)
    ps = power_spectrum(torch.as_tensor(crop), apix, tile).sqrt().numpy()
    full = _full_plane(ps, tile)
    flat, r, _ = _flat(full, tile, apix)
    flat = ndimage.gaussian_filter(flat, 0.6)
    edge = max(float(edge_a or 0), 2 * apix)
    c = max(8, int(round(tile / 2 * 2 * apix / edge)))          # half-width of the shown part (Fourier px)
    edge = 2 * apix * (tile / 2) / c
    if c < tile // 2:
        sl = slice(tile // 2 - c, tile // 2 + c)
        flat, r = flat[sl, sl], r[sl, sl]
    band = (r > tile * apix / 30) & (r < c)
    if band.sum() < 64:
        band = (r > 2) & (r < c)
    lo, hi = np.percentile(flat[band], [1, 99.5])
    out = np.clip((flat - lo) / max(hi - lo, 1e-12), 0, 1)
    size = int(max(64, min(1024, size)))
    im = Image.fromarray((out * 255).astype(np.uint8)).resize((size, size), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    info = dict(apix=apix, nyquist_a=2 * apix, edge_a=edge, tile=tile, region_px=[int(x0), int(y0), int(x1), int(y1)],
                tiles=int(max(1, (crop.shape[0] - tile) // (tile // 2) + 1) * max(1, (crop.shape[1] - tile) // (tile // 2) + 1)))
    return buf.getvalue(), info


def _full_plane(half: np.ndarray, tile: int) -> np.ndarray:
    """A real image's rfft2 half-plane (tile, tile//2+1) as the full, centred plane (tile, tile)."""
    full = np.empty((tile, tile), half.dtype)
    full[:, :tile // 2 + 1] = half
    # F(-ky, -kx) = conj F(ky, kx): column -kx comes from column kx at row -ky
    idx = (-np.arange(tile)) % tile
    full[:, tile // 2 + 1:] = half[idx][:, 1:tile // 2][:, ::-1]
    return np.fft.fftshift(full)
