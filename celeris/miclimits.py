# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The micrograph panel's limits (the "Every micrograph" plots of a MotionCtf / Extract page and of the Live session's
Motion stage; web/miclimits.js): a low and / or high limit on every plotted statistic, and micrographs kept or left
out by hand, which override the limits. Saved per MotionCtf job (its data/jNNN_miclimits.json), so the Live view keeps
them across ticks and page loads; "Review with these limits..." makes a Curate job from them (curate.py: the limits
as its settings, the hand verdicts as its decisions.json).

Where a value comes from (`source` per statistic): "typed" / "selection" (set on this page, saved for the job),
"Curate NNN" (the newest Curate job of these micrographs, when the page has saved none), "MotionCtf NNN" (another
MotionCtf job's saved limits: a new job of the same project starts from the last ones used) or "default" (a Curate
job's defaults).

    st = state(project, mc)                      # {limits, source, hand, shown, updated, job, used_by}
    save(project, mc, limits={"ctf_fit_a": [None, 6]}, hand={"mic_0012": False})
    cur = review_job(project, mc)                # a Curate job (mode review) with these limits and verdicts
    v = verdicts(project, mc)                    # {movie_id: (keep, stem, why)} of every micrograph now

The Live session's micrograph gate is a Curate job in mode "panel" on the MotionCtf job (curate.py): it has no
limits of its own; the picking job given it as its curate job takes only the micrographs this panel keeps, judged
when it reaches each one (panel_accepted), so a change saved here applies at once to every micrograph not picked yet.
"""
from __future__ import annotations

import json
import os
import threading
import time

import pandas as pd

from . import pathmap
from . import curate as cu
from .project import PARTICLE_JOBS, Job, Project

# the panel's column -> the Curate statistic it limits (the panel's tilt_deg is the local-defocus plane's tilt)
COLUMNS = {"defocus_a": "defocus_a", "astigmatism_a": "astigmatism_a", "ctf_fit_a": "ctf_fit_a",
           "ctf_score": "ctf_score", "drift_a": "drift_a", "local_rms_a": "local_rms_a", "tilt_deg": "ctf_tilt_deg",
           "ice_a": "ice_a", "ice_ring": "ice_ring", "ctf_rings": "ctf_rings", "phase_shift_deg": "phase_shift_deg"}
_NAME = "miclimits.json"
_SOURCES = ("typed", "selection")       # set on the page (saved); the others are where an unsaved value came from
FORMER = "former default"               # a "default" value that is no longer the default (curate.LEGACY_LIMITS: the
                                        # limits of older Curate settings versions - astigmatism 2,000 A, defocus 3,000 A,
                                        # CTF fit 8 A - pinned by an older gate or used by an older Extract job)


def _mc(project: Project, job) -> Job:
    """The MotionCtf job whose micrographs the panel of `job` shows (the job itself, or its chain's: micview.family)."""
    from .micview import family
    j = project.job(job)
    if j.type == "MotionCtf":
        return j
    mc = family(project, j)["mc"]
    if mc is None:
        raise ValueError(f"{j.name} has no Motion correction & CTF job above it")
    return mc


def _read(job: Job) -> dict | None:
    p = job.find(_NAME)
    if p is None:
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def _sides(v) -> list:
    v = list(v or [None, None]) + [None, None]
    return [None if x is None or x == "" else float(x) for x in v[:2]]


def _from_settings(params: dict) -> dict:
    """{column: [lo, hi]} of a Curate job's settings, migrated from its settings version as the job
    itself reads them (jobspec.settings_of: a version-1 job without an astigmatism value has the 2,000 A limit)."""
    from types import SimpleNamespace

    from .jobspec import settings_of
    s = settings_of(SimpleNamespace(params=dict(params)), cu.CurateSettings)
    lim = cu.limits(s, pd.DataFrame())
    return {col: lim[c] for col, c in COLUMNS.items()}


def _newest(project: Project, type_: str, where) -> Job | None:
    jobs = project.jobs()
    for r in sorted(jobs[jobs["type"] == type_].itertuples(), key=lambda r: -int(r.id)):
        if r.status in ("cancelled", "deleted", "failed"):
            continue
        j = project.job(int(r.id))
        if where(j):
            return j
    return None


def gate_defaults_version(extract_version: int) -> int | None:
    """The Curate settings version whose defaults an Extract job of this settings version judges by where the panel
    saved no value (None: today's): before 4 version 1 (astigmatism limited), 4 version 2 (astigmatism flagged; defocus
    3,000 A and CTF fit 8 A limited)."""
    v = int(extract_version)
    return 1 if v < FLAGS_VERSION else 2 if v < FLAGS_VERSION_2 else None


def _defaults_version(project: Project, job) -> int | None:
    """The Curate defaults version `job` judges by (gate_defaults_version), None for today's or a job that is no
    Extract. Change settings keeps an older job's: param gate_defaults (gate_legacy True, written before: version 1)."""
    try:
        j = job if isinstance(job, Job) else project.job(job)
    except (KeyError, ValueError, TypeError):
        return None
    if getattr(j, "type", None) != "Extract":
        return None
    if j.params.get("gate_defaults"):
        return int(j.params["gate_defaults"])
    if j.params.get("gate_legacy"):
        return 1
    return gate_defaults_version(int(j.params.get("settings_version", 1)))


def _legacy_of(project: Project, job) -> bool:
    """Does `job` judge by an older version's defaults (_defaults_version)?"""
    return _defaults_version(project, job) is not None


def _label(kind: str, job: Job) -> str:
    """"MotionCtf 012" / "MotionCtf 1000": the job's whole number (labels made before were the name's first three
    characters, "100" for job 1000: _carried_job reads both)."""
    return f"{kind} {job.id:03d}"


def _carried_job(project: Project, src: str) -> Job | None:
    """The MotionCtf job a carried source names ("MotionCtf 012"), or None (gone, not a MotionCtf job). An older label
    of three digits may be the first three of a longer number (name[:3]: job 1000 was "100"): when that number is no
    MotionCtf job with a saved panel, the one MotionCtf job with a saved panel whose number starts with them."""
    try:
        d = src.split()[1]
        n = int(d)
    except (AttributeError, IndexError, ValueError):
        return None
    try:
        j = project.job(n)
        if j.type == "MotionCtf" and _read(j) is not None:
            return j
    except (KeyError, ValueError, TypeError):
        j = None
    if len(d) == 3:
        jobs = project.jobs("MotionCtf")
        cand = [int(i) for i in jobs["id"] if len(str(int(i))) > 3 and str(int(i)).startswith(d)]
        cand = [project.job(i) for i in cand]
        cand = [c for c in cand if _read(c) is not None]
        if len(cand) == 1:
            return cand[0]
    return j if j is not None and j.type == "MotionCtf" else None


def _origin(project: Project, src: str, col: str, seen: set | None = None) -> str:
    """Where a value carried from another MotionCtf job ("MotionCtf 012") came from in the end: the origin recorded
    when it was saved (save: "origin"), else that job's saved source for the column, followed through further carries
    ("default" / FORMER: a default saved there; "" when the job or its file is gone: _former_carry decides)."""
    seen = set() if seen is None else seen
    while isinstance(src, str) and src.startswith("MotionCtf "):
        j = _carried_job(project, src)
        if j is None or j.id in seen:
            return ""
        seen.add(j.id)
        doc = _read(j) or {}
        src = ((doc.get("source") or {}).get(col) or "")
        if src.startswith("MotionCtf ") and (doc.get("origin") or {}).get(col):
            return doc["origin"][col]
    return src


def _former(project: Project, src: str, col: str, value, stain: bool) -> bool:
    """Is this panel value an old default rather than a choice: saved as "default" / FORMER, or carried from one -
    also when where it came from cannot be read any more (the job deleted, its file gone) and the value is a former
    default (curate.LEGACY_LIMITS: astigmatism 2,000 A), which must not come back that way. Today's default is not
    "former" (the caller decides what to do with a carried default of today: not carried)."""
    if not isinstance(src, str) or not src:
        return False
    c = COLUMNS.get(col)
    v = _sides(value)
    now = cu.default_limits(stain).get(c)
    old = [_sides(cu.default_limits(stain, version=k).get(c)) for k in cu.LEGACY_LIMITS]
    if src in ("default", FORMER):
        return True
    if not src.startswith("MotionCtf "):
        return False
    o = _origin(project, src, col)
    if o in ("default", FORMER):
        return True
    return o == "" and v in old and v != _sides(now)


def state(project: Project, job, legacy: bool | int | None = None) -> dict:
    """The panel's limits for `job`'s micrographs: {job (the MotionCtf job), limits {column: [lo, hi]}, source
    {column: where the value came from}, hand {stem: keep}, shown [columns whose inputs the page shows], updated
    (time saved, None if never), defaults {column: [lo, hi]}, flags {column: [lo, hi]} (curate.FLAGS on the sides
    these limits leave open: micrographs beyond them are flagged and kept), rules (judge_limits), flags_version}.
    legacy: unsaved values default to a Curate job's defaults of that settings version (True: version 1, astigmatism limited at 2,000 A; False: today's) - an
    Extract job made before the flags; None: those of `job` when it is such an Extract job (_defaults_version: its page
    shows the limits it applies). A "default" value that is not today's default has the source FORMER."""
    ver = (_defaults_version(project, job) if legacy is None else 1 if legacy is True else None if legacy is False
           else int(legacy))
    mc = _mc(project, job)
    stain = bool(mc.params.get("stain"))            # negative stain: the stain Curate defaults (no CTF-fit limit)
    saved = _read(mc) or {}
    lim, src = {}, {}
    for col, v in (saved.get("limits") or {}).items():
        if col in COLUMNS:
            lim[col] = _sides(v)
            s = (saved.get("source") or {}).get(col)
            src[col] = s if s in _SOURCES or (isinstance(s, str) and s) else "typed"
    missing = [c for c in COLUMNS if c not in lim]
    if missing:
        fills = []
        cur = _newest(project, "Curate", lambda j: int(j.params.get("micrographs", -1)) == mc.id
                      and not cu.is_panel(j))                 # (a gate following this panel has no limits of its own)
        if cur is not None:
            fills.append((_label("Curate", cur), _from_settings(cur.params)))
        other = _newest(project, "MotionCtf", lambda j: j.id != mc.id and _read(j) is not None
                        and bool(j.params.get("stain")) == stain)      # (stain limits never carried to cryo-EM, nor back)
        if other is not None:
            o = _read(other)
            osrc = o.get("source") or {}               # (another job's saved defaults are not carried, also when it
            fills.append((_label("MotionCtf", other),       # had carried them from a third, whose file may be gone:
                          {c: _sides(v) for c, v in (o.get("limits") or {}).items()   # the defaults of now)
                           if c in COLUMNS and not _former(project, osrc.get(c) or "typed", c, v, stain)}))
        defaults = cu.default_limits(stain, version=ver)
        fills.append(("default", {col: defaults[c] for col, c in COLUMNS.items()}))
        for col in missing:
            for name, vals in fills:
                if col in vals:
                    lim[col], src[col] = list(vals[col]), name
                    break
    hand = {str(k): bool(v) for k, v in (saved.get("hand") or {}).items()}
    shown = [c for c in saved.get("shown") or [] if c in COLUMNS]
    d = cu.default_limits(stain, version=ver)
    now = cu.default_limits(stain)
    for col, c in COLUMNS.items():                  # a default of an older settings version (saved, or carried from
        if _sides(lim.get(col)) != _sides(now[c]) and src.get(col) not in _SOURCES \
                and _former(project, src.get(col), col, lim.get(col), stain):   # one): named so
            src[col] = FORMER
    inv = {c: col for col, c in COLUMNS.items()}
    flags = cu.flags_for(ver)
    fl = cu.flag_limits({COLUMNS[c]: v for c, v in lim.items() if c in COLUMNS}, flags)
    return dict(job=mc.name, limits=lim, source=src, hand=hand, shown=shown, updated=saved.get("updated"),
                defaults={col: d[c] for col, c in COLUMNS.items()}, used_by=used_by(project, mc),
                flags={inv[c]: v for c, v in fl.items() if c in inv},
                flag_defs={inv[c]: list(v) for c, v in flags.items() if c in inv},
                flag_under_limit=[inv[c] for c in cu.FLAG_UNDER_LIMIT if c in inv],
                rules={c: list(d[c]) for c in cu._SWITCHES if c in d}, flags_version=ver,
                failed_rule=_failed_rule(mc))


def _failed_rule(mc) -> dict:
    """What the page's failed-CTF-fit rule leaves out (= curate._failed_dropped): codes, and for micrographs of older
    jobs without a code the defocus at or beyond [lo, hi] (the job's search range within pipeline.BOUND_RATIO)."""
    from .pipeline import BOUND_RATIO, FAILED_DROPPED, MotionSettings
    lo = float(mc.params.get("defocus_min_a") or MotionSettings.defocus_min_a)
    hi = float(mc.params.get("defocus_max_a") or MotionSettings.defocus_max_a)
    return dict(codes=list(FAILED_DROPPED), bounds=[lo * BOUND_RATIO, hi / BOUND_RATIO])


def judge_limits(st: dict) -> dict:
    """{Curate statistic: [lo, hi]} a state() judges by: the panel's limits and the fixed rules of its version (rules:
    a failed CTF fit left out, curate.drop_failed_ctf - not a panel limit, never saved there)."""
    out = {COLUMNS[c]: list(v) for c, v in st["limits"].items() if c in COLUMNS}
    out.update({c: list(v) for c, v in (st.get("rules") or {}).items()})
    return out


def used_by(project: Project, mc) -> list[str]:
    """The Curate jobs in mode panel that follow this MotionCtf job's panel (the Live micrograph gate): the panel
    says a change applies to what they pass."""
    mc = project.job(mc)
    jobs = project.jobs("Curate")
    out = []
    for r in jobs.itertuples():
        if r.status in ("deleted", "cancelled", "failed"):
            continue
        try:
            pr = json.loads(r.params or "{}")
        except (TypeError, ValueError):
            continue
        if str(pr.get("mode") or "") == "panel" and int(pr.get("micrographs") or 0) == mc.id:
            out.append(str(r.name))
    return out


def save(project: Project, job, limits: dict | None = None, hand: dict | None = None, shown=None,
         source: dict | None = None) -> dict:
    """Save the page's limits (every column given; a column left out keeps its saved value), hand verdicts (the
    whole map: {stem: true keep / false leave out}) and shown inputs; returns state()."""
    mc = _mc(project, job)
    old = _read(mc) or {}
    lim = dict(old.get("limits") or {})
    src = dict(old.get("source") or {})
    org = dict(old.get("origin") or {})
    for col, v in (limits or {}).items():
        if col not in COLUMNS:
            raise ValueError(f"no limit on {col!r} (known: {sorted(COLUMNS)})")
        a, b = _sides(v)
        if a is not None and b is not None and a > b:
            raise ValueError(f"{col}: the low limit {a:g} is above the high limit {b:g}")
        s = (source or {}).get(col, "typed")
        if s == FORMER and _sides(lim.get(col)) != [a, b]:
            continue                                # (an older Extract job's page: its old default stays its own)
        lim[col] = [a, b]
        src[col] = s if isinstance(s, str) and s else "typed"
        if src[col].startswith("MotionCtf "):      # a carried value: where it came from, kept with it (a later
            o = _origin(project, src[col], col, {mc.id})   # panel reads it if that job is deleted)
            if o == "" and _former(project, src[col], col, [a, b], bool(mc.params.get("stain"))):
                o = FORMER
            if o:
                org[col] = o
        else:
            org.pop(col, None)
    out = dict(limits=lim, source=src, origin=org,
               hand={str(k): bool(v) for k, v in (old.get("hand") or {} if hand is None else hand).items()},
               shown=[c for c in (old.get("shown") or [] if shown is None else shown) if c in COLUMNS],
               updated=time.time())
    p = mc.out(_NAME)
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh)
    pathmap.replace(tmp, p)
    return state(project, mc)


def pin(project: Project, job) -> dict:
    """The limits the panel shows saved for its MotionCtf job as they are (values filled from a Curate job, another
    MotionCtf job or the defaults keep their source): what a gate following the panel judges by from now on, whatever
    other jobs are made later. Nothing changes when they are saved already. Returns state()."""
    st = state(project, job)
    if st["updated"] is not None and not [c for c in COLUMNS if c not in (_read(project.job(st["job"])) or {}).get(
            "limits", {})]:
        return st
    return save(project, st["job"], limits=st["limits"], source=st["source"])


KEPT_BY_HAND = "kept by hand"
_verdicts: dict = {}    # (project root, MotionCtf id) -> dict(mtime, lim, ice, hand {movie: keep}, seen {movie: (keep,
_vlk = threading.Lock()  #                                    stem, why)}, at, full)
FULL_S = 300.0          # every micrograph judged again at most this often with the limits unchanged (the ice thickness
                        # is above the job's thinnest ice, which new micrographs may lower)


def stamp(project: Project, mc) -> tuple:
    """What the panel's verdicts depend on that the user changes: the saved file (limits, hand verdicts) - its time and
    inode (save() replaces the file: a new inode even within one tick of a coarse file-system clock) - a live picking
    job looks again at the micrographs it held back when it moves (curate.revision). (): not saved."""
    mc = project.job(mc) if not isinstance(mc, Job) else mc
    p = mc.find(_NAME)
    try:
        st = os.stat(p) if p else None
    except OSError:
        st = None
    return () if st is None else (st.st_mtime_ns, st.st_ino, st.st_size)


def _entry(project: Project, mc: Job) -> dict:
    """The cached judgement of a MotionCtf job's panel, started again when its file changed or FULL_S passed."""
    key = (os.path.realpath(project.root), mc.id)
    mt, now = stamp(project, mc), time.monotonic()
    with _vlk:
        e = _verdicts.get(key)
        if e is not None and e["mtime"] == mt and now - e["full"] < FULL_S:
            return e
    st = state(project, mc)
    lim = judge_limits(st)
    mv = project.movies()
    ids = dict(zip(mv["stem"].astype(str), mv["id"].astype(int)))
    e = dict(mtime=mt, lim=lim, ice=any(v is not None for v in lim.get("ice_a") or []),
             hand={int(ids[s_]): bool(k) for s_, k in st["hand"].items() if s_ in ids}, seen={}, flag={}, ctf_why={},
             revisions={},
             full=now)
    with _vlk:
        if len(_verdicts) > 16:
            _verdicts.clear()
        _verdicts[key] = e
    return e


def _judge(project: Project, mc: Job, e: dict, revisions: dict, movies=None):
    df = cu.micrograph_table(project, mc, movies, job_ice=e["ice"] or movies is None)
    if not len(df):
        return
    ok, why = cu.judge(df, e["lim"])
    fl = cu.flagged(df, e["lim"])
    got = {}
    fw = df["ctf_failed_why"].astype(str).tolist() if "ctf_failed_why" in df else [""] * len(df)
    cw = {int(i): (f if "ctf_failed" in str(w).split(", ") else "")     # (the limits' reason, before a hand verdict:
          for i, w, f in zip(df["movie_id"].astype(int), why, fw)}     # curate.dropped_reasons counts it so)
    for i, s_, k, w in zip(df["movie_id"].astype(int), df["stem"].astype(str), ok, why):
        h = e["hand"].get(int(i))
        if h is not None:                            # the user's verdict wins
            k, w = h, (KEPT_BY_HAND if h else HAND)
        got[int(i)] = (bool(k), s_, w)
    with _vlk:
        e["seen"].update(got)
        e["revisions"].update({mid: revisions.get(mid) for mid in got})
        e["flag"].update({int(i): f for i, f in zip(df["movie_id"].astype(int), fl)})
        e["ctf_why"].update(cw)


def failed_reasons(project: Project, mc) -> list[str]:
    """The "CTF fit failed: ..." reasons of the rejected micrographs whose fit the panel's rule judges failed (also
    when left out by hand: as curate.dropped_reasons, so the review and the summary agree), from the judgement
    verdicts() just made - its cache entry as it is, no catalog read (a Live gate asks every poll)."""
    mc = project.job(mc) if not isinstance(mc, Job) else mc
    e = _entry(project, mc)
    if not e["seen"]:
        e = _judged_entry(project, mc)
    with _vlk:
        return [e["ctf_why"][m] for m, (k, _s, _w) in e["seen"].items() if not k and e["ctf_why"].get(m)]


def verdicts(project: Project, mc, need: int | None = None) -> dict:
    """{movie_id: (keep, stem, why)} by the panel's limits and hand verdicts now - why: the limits failed
    ("ctf_fit_a, defocus_a"), HAND, KEPT_BY_HAND or "". need (a movie id): only that micrograph is made sure of (one
    indexed revision check per movie, rejudging changed rows; with an ice limit the whole job, as without need). Otherwise check the whole job (rows this
    process has not written yet included). Judged by curate.judge; kept until the saved file changes (limits, hand
    verdicts), every micrograph judged again after FULL_S."""
    return _judged_entry(project, mc, need)["seen"]


def _judged_entry(project: Project, mc, need: int | None = None) -> dict:
    """verdicts()' cache entry, judged as verdicts() asks (one entry: its seen and flag belong together)."""
    mc = project.job(mc) if not isinstance(mc, Job) else mc
    e = _entry(project, mc)
    # A rebuild can replace a row under the same movie id in a different worker.
    # Check the write timestamp before reusing a decision, also for the single-movie gate.
    # A writer removes a pending row only after committing. Snapshot first so
    # a commit between these reads cannot hide a new or replaced measurement.
    # With an ice limit (thickness above the job's thinnest ice) every row counts: the revisions of the whole job are
    # checked, also for one micrograph, and any change judges the whole job again (as curate._live_rejected).
    pending = cu.pending_ids(mc)
    whole = need is None or e["ice"]
    query = "SELECT movie_id, created FROM micrographs WHERE job_id=?"
    args = (mc.id,)
    if not whole:
        query += " AND movie_id=?"
        args += (int(need),)
    with project._db() as c:
        current = dict(c.execute(query, args))
    if not whole:
        pending.intersection_update([int(need)])
    for mid in pending:
        current[mid] = None
    with _vlk:
        old = e["revisions"]
        stale = set(e["seen"]) - current.keys() if whole else {int(need)} - current.keys()
        for mid in stale:
            for column in ("seen", "flag", "ctf_why", "revisions"):
                e[column].pop(mid, None)
        changed = [mid for mid, rev in current.items()
                   if rev is None or mid not in e["seen"] or rev != old.get(mid)]
    if changed or (e["ice"] and stale):
        full = e["ice"] or (need is None and (len(changed) > 2000 or len(changed) == len(current)))
        _judge(project, mc, e, current, None if full else changed)
    return e


def flags_of(project: Project, mc, kept_only: bool = True) -> dict:
    """{statistic: micrographs flagged for it} by the panel now (curate.flagged: beyond curate.FLAGS where no limit is
    set; only the micrographs the panel keeps, kept_only), with key "_n" = the micrographs flagged."""
    e = _judged_entry(project, mc)
    with _vlk:
        v, fl = dict(e["seen"]), dict(e["flag"])
    why = [fl.get(int(m), "") for m in v]
    keep = [bool(x[0]) for x in v.values()] if kept_only else None
    out = cu.flag_counts(why, keep)
    if out:
        out["_n"] = sum(1 for w, k in zip(why, keep or [True] * len(why)) if w and k)
    return out


def panel_accepted(project: Project, mc, movie_id: int) -> bool:
    """Does the panel keep this micrograph now (a Curate job in mode panel: curate.accepted)? One without a row yet is
    not left out (as a missing value never rejects)."""
    v = verdicts(project, mc, need=int(movie_id))
    return bool(v.get(int(movie_id), (True,))[0])


def curate_settings(limits: dict) -> dict:
    """The Curate settings of the panel's limits {column: [lo, hi]}."""
    return cu.settings_for({COLUMNS[c]: v for c, v in limits.items() if c in COLUMNS})


def review_job(project: Project, job, label: str = "", mode: str = "review") -> Job:
    """A Curate job (queued; mode review: it waits for the user) of the panel's micrographs with its limits as the
    settings and its hand verdicts as the job's own decisions."""
    from .jobs import new_job
    st = state(project, job)
    mc = project.job(st["job"])
    settings = dict(cu.settings_for(judge_limits(st)), mode=mode)     # (with the fixed rules: failed CTF fits)
    dec = {}
    if st["hand"]:
        mv = project.movies()
        ids = dict(zip(mv["stem"].astype(str), mv["id"].astype(int)))
        dec = {ids[s]: k for s, k in st["hand"].items() if s in ids}
    j = new_job(project, "Curate", {"micrographs": mc.id}, settings, label)
    if dec:                                         # before it is queued: the job never runs without them
        cu.seed_decisions(j, dec)
    project.update_params(j, limits_from=f"{mc.name} micrograph panel")
    project.set_status(j, "queued")
    return project.job(j.id)


class Gate:
    """The panel's selection as an Extract job applies it (ExtractSettings.micrograph_limits "panel"): limits and hand
    verdicts read once when the job starts (state(): saved, else the Curate / default values the panel shows), each
    micrograph judged by curate.judge on its own statistics (one catalog read per micrograph not yet seen - with an ice
    limit also the job's exposures, its reference; prefetch() reads every existing one at once; a micrograph of this
    process's movie chain whose row is not written yet is judged from it: curate.note_pending). A micrograph without a
    statistic is never left out (judge). Left-out micrographs are written to the Extract job's left_out.json
    ({stem: reason}) for its page and summary (write False: nothing written - the Live session asking what the job
    would take, pipeline.pending), and so are the micrographs it takes though they are flagged (curate.FLAGS:
    "flagged" {stem: statistics}). An Extract job of an older settings version keeps the defaults it was made with
    where the panel has no saved value (_defaults_version: astigmatism 2,000 A, defocus 3,000 A, CTF fit 8 A limited)."""

    def __init__(self, project: Project, mc, extract: Job, write: bool = True):
        import threading
        self.write = write                          # (False: a look from outside the job - the Live session's)
        ver = _defaults_version(project, extract)
        st = state(project, mc, legacy=False if ver is None else ver)
        self.project, self.mc, self.job = project, project.job(st["job"]), extract
        self.lim = judge_limits(st)
        self.flags = cu.flags_for(ver)               # (an older job counts what it flagged then)
        self.ice = any(v is not None for v in self.lim.get("ice_a") or [])   # (its reference: every micrograph's exposure)
        self.source = st["source"]
        mv = project.movies()
        ids = dict(zip(mv["stem"].astype(str), mv["id"].astype(int)))
        self.hand = {ids[s]: k for s, k in st["hand"].items() if s in ids}
        self.seen, self.left = {}, left_out(extract)  # (a resumed / following job: the earlier passes' list)
        self.flag, self.flagged = {}, flagged_of(extract)
        self._lk = threading.Lock()
        self.judged: set = set()            # stems this Gate judged: the only ones its writes change
        # a write skipped (left_out.json unreadable then) - or the file there and read as empty (unreadable when
        # this Gate began: an entry it judges otherwise now would stay): the next verdict writes
        self._unwritten = not self.left and extract.find(LEFT_OUT) is not None

    def _judge(self, movies=None):
        df = cu.micrograph_table(self.project, self.mc, movies, job_ice=self.ice)
        ok, why = cu.judge(df, self.lim)
        fl = cu.flagged(df, self.lim, self.flags)
        with self._lk:
            for i, s, k, w, f in zip(df["movie_id"].astype(int), df["stem"].astype(str), ok, why, fl):
                self.seen[int(i)] = (bool(k), s, w)
                self.flag[int(i)] = f

    def prefetch(self):
        self._judge()

    def judge(self, movies):
        """These micrographs judged at once (one catalog read), not every one of the job (prefetch)."""
        new = [int(i) for i in movies if int(i) not in self.seen]
        if new:
            self._judge(new if len(new) <= 2000 else None)      # (many: every one, without a long IN list)

    def accepted(self, movie_id: int) -> bool:
        i = int(movie_id)
        if i not in self.seen:
            self._judge([i])
        keep, stem, why = self.seen.get(i, (True, None, ""))
        if i in self.hand:                          # the user's verdict wins
            keep, why = self.hand[i], HAND
        if stem is not None:
            with self._lk:
                self.judged.add(stem)
                f = self.flag.get(i, "") if keep else ""
                changed = ((stem not in self.left) if not keep else (stem in self.left)) \
                    or self.flagged.get(stem, "") != f
                if not keep:
                    self.left[stem] = why
                else:
                    self.left.pop(stem, None)
                if f:
                    self.flagged[stem] = f
                else:
                    self.flagged.pop(stem, None)
            if changed or self._unwritten:
                self._write()
        return keep

    def _write(self):
        """left_out.json with this Gate's verdicts merged into the file as it is now (under a lock on
        data/NNN/.left_out.lock): the parts of a split cluster run, each with its own Gate over its own micrographs, wrote
        their own lists over one another - the last part's alone was left. Stems this Gate has not judged keep the
        file's entries."""
        if not self.write:
            return
        from . import flocks
        p = self.job.out(LEFT_OUT)
        os.makedirs(self.job.data_path, exist_ok=True)
        fd = os.open(os.path.join(self.job.data_path, ".left_out.lock"), os.O_RDWR | os.O_CREAT, 0o666)
        try:
            try:
                flocks.flock(fd, flocks.LOCK_EX)
            except OSError:                          # (a file system refusing locks: merged without one, as before)
                pass
            src = self.job.find(LEFT_OUT) or p       # (an older job's file where find has it)
            try:
                with open(src, encoding="utf-8") as fh:
                    cur = json.load(fh)
            except FileNotFoundError:
                cur = {}
            except ValueError:                       # (not JSON: rewritten from this Gate's verdicts)
                cur = {}
            except OSError:                          # (unreadable now: not written over - the next verdict writes)
                self._unwritten = True
                return
            left, flagged = dict(cur.get("left_out") or {}), dict(cur.get("flagged") or {})
            with self._lk:
                for st in self.judged:
                    left.pop(st, None)
                    flagged.pop(st, None)
                    if st in self.left:
                        left[st] = self.left[st]
                    if st in self.flagged:
                        flagged[st] = self.flagged[st]
                doc = dict(limits=self.lim, source=self.source, hand=len(self.hand), micrographs=self.mc.name,
                           left_out=left, flagged=flagged, flags=cu.flag_limits(self.lim, self.flags),
                           updated=time.time())
            tmp = f"{p}.{os.getpid()}.{id(self)}.tmp"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(doc, fh)
            pathmap.replace(tmp, p)
            self._unwritten = False
        finally:
            os.close(fd)


LEFT_OUT = "left_out.json"
HAND = "left out by hand"
FLAGS_VERSION = 4       # ExtractSettings version from which the panel's defaults flag astigmatism instead of limiting it
FLAGS_VERSION_2 = 5     # ... and from which they flag defocus under 3,000 A and CTF fits 8 - 10 A (curate.FLAGS)


MOST_LEFT_OUT = 0.5     # limits leaving out more than this share of the micrographs are called out first in a warning
                        # (EMPIAR panel: the defaults left out 100 of 100 tilted-grid micrographs of 10097 - CTF fit
                        # 8 A - and 51 of 100 of 10031 - astigmatism 2000 A, defocus 4 um - whose fits reached 3.5 - 6 A;
                        # astigmatism is now a flag, curate.FLAGS, and 10031 loses 9 to the defocus limit)


def _limit_parts(by: dict, lim: dict, src: dict) -> list[str]:
    """"ctf_fit_a <= 8 (default): 100" per statistic, most first."""
    col_of = {v: k for k, v in COLUMNS.items()}
    parts = []
    for stat, k in sorted(by.items(), key=lambda kv: -kv[1]):
        if stat == HAND:
            parts.append(f"by hand: {k}")
            continue
        a, b = (list(lim.get(stat) or [None, None]) + [None, None])[:2]
        rng = " and ".join(x for x in (f">= {a:g}" if a is not None else "", f"<= {b:g}" if b is not None else "") if x)
        where = src.get(col_of.get(stat, stat))
        parts.append(f"{stat} {rng or 'limit'}" + (f" ({where})" if where else "") + f": {k}")
    return parts


def most_text(n: int, total: int) -> str:
    """"All 100 micrographs" / "Most micrographs (51 of 100)" when n is over MOST_LEFT_OUT of total, else ""."""
    if not total or n <= MOST_LEFT_OUT * total:
        return ""
    return f"All {total:,} micrographs" if n >= total else f"Most micrographs ({n:,} of {total:,})"


def left_out_report(job: Job, total: int | None = None) -> dict | None:
    """What an Extract job's panel limits left out, for its summary and page: {n, by {statistic or "by hand": count},
    warning (how many, which limit with its value and where it came from - "default" = a Curate job's defaults - and
    which micrographs)}, or None when it left none out. Not a refusal: the job goes on with the others. total (the
    micrographs it judged): over MOST_LEFT_OUT of them left out, the warning says so first ("Most micrographs ...")."""
    p = job.find(LEFT_OUT)
    if p is None:
        return None
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
    except (OSError, ValueError):
        return None
    lo = dict(doc.get("left_out") or {})
    if not lo:
        return None
    by: dict = {}
    for why in lo.values():
        for r in ([HAND] if not why or why == HAND else [x.strip() for x in str(why).split(",") if x.strip()]):
            by[r] = by.get(r, 0) + 1
    parts = _limit_parts(by, doc.get("limits") or {}, doc.get("source") or {})
    stems = sorted(lo)
    names = ", ".join(stems[:10]) + (f" and {len(stems) - 10} more" if len(stems) > 10 else "")
    most = most_text(len(lo), int(total or 0))
    warning = ((f"{most} were left out by the micrograph panel's limits. " if most else "")
               + f"{len(lo)} micrograph{'s' if len(lo) != 1 else ''} left out by the micrograph panel's limits ("
               f"{'; '.join(parts)}): {names}. Change the limits on the Motion correction page's micrograph panel (or "
               f"set micrograph_limits none) and extract again to include them")
    return dict(n=len(lo), by=by, warning=warning, **({"most": True} if most else {}))


def panel_report(project: Project, mc) -> dict | None:
    """What the micrograph panel's limits (saved, else the Curate / default values it shows) and hand verdicts leave
    out of a MotionCtf job's micrographs now: {n, total, by, warning} when that is over MOST_LEFT_OUT of them (the
    MotionCtf job's summary warns before anything is extracted), else None."""
    mc = project.job(mc)
    st = state(project, mc)
    lim = judge_limits(st)
    df = cu.micrograph_table(project, mc, job_ice=any(v is not None for v in lim.get("ice_a") or []))
    if not len(df):
        return None
    ok, why = cu.judge(df, lim)
    mv = project.movies()
    ids = dict(zip(mv["stem"].astype(str), mv["id"].astype(int)))
    hand = {ids[s]: k for s, k in st["hand"].items() if s in ids}
    by: dict = {}
    n = 0
    for i, k, w in zip(df["movie_id"].astype(int), ok, why):
        if int(i) in hand:
            k, w = hand[int(i)], HAND
        if k:
            continue
        n += 1
        for r in [x.strip() for x in str(w or HAND).split(",") if x.strip()]:
            by[r] = by.get(r, 0) + 1
    most = most_text(n, len(df))
    if not most:
        return None
    warning = (f"{most} are outside the micrograph panel's limits ({'; '.join(_limit_parts(by, lim, st['source']))}): an "
               f"Extract job would leave them out. If the limit does not fit this data set (a tilted collection, a "
               f"large but well-fitted astigmatism), change it on this page's micrograph panel before extracting")
    return dict(n=n, total=len(df), by=by, warning=warning)


def no_particles_message(project: Project, job, micrographs: int | None = None) -> str:
    """Why an Extract job (or a particle job made from one) holds no particles, and what to change: the panel's limits
    when they left out every micrograph, else the picks. micrographs: how many it extracted (else its summary's). A
    finished job whose summary counts particles while its table reads none is named as such (table_problem)."""
    job = project.job(job)
    lost = table_problem(project, job)
    if lost:
        return lost
    ex = job if job.type == "Extract" else project.ancestor(job, "Extract")
    if ex is not None and ex.id != job.id and project.summary_of(ex).get("particles"):
        ex = None                                    # (its Extract has particles: this job's own selection kept none)
    if ex is not None:
        lo = left_out_report(ex)
        n_ex = int(project.summary_of(ex).get("micrographs") or 0) if micrographs is None else int(micrographs)
        if lo and n_ex == 0:
            mc = project.ancestor(ex, "MotionCtf")
            return (f"{ex.name} holds 0 particles: the micrograph panel's limits left out all {lo['n']:,} micrographs "
                    f"({'; '.join(_limit_parts(lo['by'], *_doc_limits(ex)))}). Change that limit on the micrograph "
                    f"panel of {mc.name if mc is not None else 'the Motion correction job'} (the 'Every micrograph' "
                    f"plots), or make the Extract with micrograph_limits none, and extract again")
        return (f"{ex.name} holds 0 particles: the picks kept none" + (f" on its {n_ex:,} micrographs" if n_ex else "")
                + (f" ({lo['n']:,} more left out by the micrograph panel's limits)" if lo else "")
                + ". Check the picking job's threshold, then extract again")
    return f"{job.name} holds 0 particles"


def table_problem(project: Project, job) -> str | None:
    """Why a finished job whose summary counts particles reads none from its particle table, or None (the summary
    counts none - a real empty result - or the table and the catalog give rows). A project copied without a job's
    particles/ folder read as "the picks kept none", although the summary counted particles."""
    job = project.job(job)
    if job.status != "finished":
        return None
    try:
        n = int(project.summary_of(job).get("particles") or 0)
    except (TypeError, ValueError):
        return None
    if n <= 0:
        return None
    t = project.table(job, "particles")
    if not os.path.exists(os.path.join(t.path, "index.json")):
        return (f"{job.name} finished with {n:,} particles, but its particle table is missing ({t.path} has no "
                f"index.json): that folder was removed, or this project (or the job's folder) was copied without it. "
                f"Copy the folder back from the project the job ran in, or run the job again")
    movies, rows = t.segments()
    if not int(rows.sum()):
        return (f"{job.name} finished with {n:,} particles, but its particle table ({t.path}) holds no rows: it was "
                f"emptied or replaced after the job ended. Copy the folder back from the project the job ran in, or run "
                f"the job again")
    if job.type not in PARTICLE_JOBS:                # (a selection's rows name the stacks of its extraction)
        return None
    with project._db() as c:
        have = {int(m) for (m,) in c.execute("SELECT movie_id FROM chunks WHERE job_id=?", (job.id,))}
    if not have.intersection(int(m) for m in movies):
        return (f"{job.name} finished with {n:,} particles and its particle table ({t.path}) holds {int(rows.sum()):,} "
                f"rows, but the project's catalog (project.db) lists no particle stacks of this job for their "
                f"micrographs: the catalog is not the one these files were written with (a copy of the project made at "
                f"another time, or a catalog restored from a backup). Use the catalog the job ran with, or run the job "
                f"again")
    return None


def _doc_limits(job: Job) -> tuple[dict, dict]:
    p = job.find(LEFT_OUT)
    try:
        with open(p, encoding="utf-8") as fh:
            doc = json.load(fh)
        return doc.get("limits") or {}, doc.get("source") or {}
    except (OSError, ValueError, TypeError):
        return {}, {}


def flagged_of(job: Job) -> dict:
    """{stem: statistics} of the micrographs an Extract job took although flagged (curate.FLAGS; {} if none / never)."""
    p = job.find(LEFT_OUT)
    if p is None:
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            return dict(json.load(fh).get("flagged") or {})
    except (OSError, ValueError):
        return {}


def flagged_report(job: Job, total: int | None = None) -> dict | None:
    """What an Extract job took although flagged, for its summary and page: {n, by {statistic: count}, note}, or None."""
    fl = flagged_of(job)
    if not fl:
        return None
    _lim, _src = _doc_limits(job)
    counts = cu.flag_counts(list(fl.values()))
    return dict(n=len(fl), by=counts, note=cu.flag_text(counts, _lim, total, "a limit on the Motion correction page's "
                                                         "micrograph panel (then extract again)", n=len(fl)))


def flag_report(project: Project, mc) -> dict | None:
    """The micrographs of a MotionCtf job the panel keeps but flags now (curate.FLAGS): {n, total, by, note}, or None."""
    mc = project.job(mc)
    fc = flags_of(project, mc, kept_only=True)
    if not fc:
        return None
    n = fc.pop("_n", 0)
    total = len(verdicts(project, mc))
    lim = {COLUMNS[c]: v for c, v in state(project, mc)["limits"].items() if c in COLUMNS}
    return dict(n=n, total=total, by=fc, note=cu.flag_text(fc, lim, total, "a limit on this page's micrograph panel",
                                                           n=n))


def left_out(job: Job) -> dict:
    """{stem: reason} of the micrographs an Extract job left out by the panel's limits ({} if none / never)."""
    p = job.find(LEFT_OUT)
    if p is None:
        return {}
    try:
        with open(p, encoding="utf-8") as fh:
            return dict(json.load(fh).get("left_out") or {})
    except (OSError, ValueError):
        return {}
