# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Starred micrographs: micrographs (and tilt series) marked by hand while looking at them - for a figure, to pick by
hand, as an example - kept by the PROJECT, not by the job the page showed. A star names the movie (its stem, stable
across MotionCtf / Pick / Extract jobs and re-processing), so starring on a MotionCtf page, a Pick page, ReviewPicks,
ManualPick, Curate, the Live page or a tilt-series view marks the same micrograph everywhere it appears.

    stars(kind, name, movie_id, tags, note, job_id, created, updated)    PRIMARY KEY (kind, name)
        kind      "micrograph" (name = the movie stem, movie_id its catalog id) or "tilt_series" (name = the series)
        tags      JSON list of short words: publication / picking / example or your own; [] = untagged
        job_id    the job whose page it was starred on (where it was seen)
    stars_rev(id 0, rev)      bumped by every change in the same transaction: readers ask only for this one number
                              and keep the rows they read last (read(): one cached read per revision, never one per
                              micrograph per poll)

Stars are dashboard / API actions on the machine that holds project.db: a job running on a cluster node works on a
copy of the catalog and never writes them (Project.remote: refused). Writes are single statements in WAL mode, so a
star lands while MotionCtf / Pick write their own rows.

A Starred job (starred.py) takes a snapshot of the stars into a micrograph set of its own number - an ordinary input
of Pick, ManualPick, DeepPick, TemplateMatch, FilamentNet (through its picks: Extract), as a Curate job is.
"""
from __future__ import annotations

import json
import threading
import time

SCHEMA = """
CREATE TABLE IF NOT EXISTS stars (
    kind TEXT, name TEXT, movie_id INTEGER, tags TEXT, note TEXT, job_id INTEGER, created REAL, updated REAL,
    PRIMARY KEY (kind, name));
CREATE TABLE IF NOT EXISTS stars_rev (id INTEGER PRIMARY KEY, rev INTEGER);
"""
KINDS = ("micrograph", "tilt_series")
TAGS = ("publication", "picking", "example")     # offered on every star; any other short word is allowed too
MAX_TAGS, MAX_TAG, MAX_NOTE = 12, 40, 2000

_cache: dict = {}            # catalog path -> (rev, rows)
_lock = threading.Lock()


def clean_tags(tags) -> list:
    """Tags as a list of distinct short words ("publication, picking" or a list), in their first order."""
    if tags is None:
        return []
    if isinstance(tags, str):
        tags = tags.replace(";", ",").split(",")
    out = []
    for t in tags:
        t = " ".join(str(t).split())[:MAX_TAG]
        if t and t.lower() not in [x.lower() for x in out]:
            out.append(t)
    return out[:MAX_TAGS]


def _writable(project):
    if getattr(project, "remote", False):
        raise ValueError("stars are not written on a cluster node (a copy of the catalog): star on the dashboard")


def _bump(c):
    c.execute("INSERT INTO stars_rev (id, rev) VALUES (0, 1) ON CONFLICT(id) DO UPDATE SET rev = rev + 1")


def _kind(kind: str) -> str:
    kind = kind or "micrograph"
    if kind not in KINDS:
        raise ValueError(f"kind {kind!r}: {' / '.join(KINDS)}")
    return kind


def rev(project) -> int:
    """The stars' revision: changes with every star, unstar, tag or note."""
    with project._db() as c:
        r = c.execute("SELECT rev FROM stars_rev WHERE id = 0").fetchone()
    return int(r[0]) if r else 0


def star(project, name: str, kind: str = "micrograph", tags=None, note: str | None = None, job=None,
         add_tags=None, remove_tags=None) -> dict:
    """Star a micrograph (by its movie stem) or a tilt series (by name); starred already: its tags / note changed where
    given (tags replaces them, add_tags / remove_tags change some), the rest kept. job: the job whose page it was
    starred on. Returns the star's row."""
    _writable(project)
    kind, name = _kind(kind), str(name or "").strip()
    if not name:
        raise ValueError("no micrograph named")
    movie_id = None
    if kind == "micrograph":
        mv = project.movie_by_stem(name)
        if mv is None:
            raise ValueError(f"no movie {name!r} in this project")
        movie_id = int(mv["id"])
    job_id = None
    if job not in (None, "", 0):
        try:
            job_id = project.job(job).id
        except KeyError:
            job_id = None
    now = time.time()
    with project._db() as c:
        c.execute("BEGIN IMMEDIATE")
        r = c.execute("SELECT tags, note, job_id, created FROM stars WHERE kind=? AND name=?", (kind, name)).fetchone()
        old = clean_tags(json.loads(r[0] or "[]")) if r else []
        new = clean_tags(tags) if tags is not None else old
        if add_tags:
            new = clean_tags(new + clean_tags(add_tags))
        if remove_tags:
            drop = {t.lower() for t in clean_tags(remove_tags)}
            new = [t for t in new if t.lower() not in drop]
        nt = (str(note)[:MAX_NOTE] if note is not None else (r[1] if r else "")) or ""
        if r is None:
            c.execute("INSERT INTO stars VALUES (?,?,?,?,?,?,?,?)",
                      (kind, name, movie_id, json.dumps(new), nt, job_id, now, now))
        else:
            c.execute("UPDATE stars SET tags=?, note=?, updated=?, movie_id=COALESCE(?, movie_id) WHERE kind=? AND name=?",
                      (json.dumps(new), nt, now, movie_id, kind, name))
        _bump(c)
    return one(project, name, kind)


def unstar(project, name: str, kind: str = "micrograph") -> bool:
    """Take a star off; False when there was none."""
    _writable(project)
    with project._db() as c:
        n = c.execute("DELETE FROM stars WHERE kind=? AND name=?", (_kind(kind), str(name))).rowcount
        if n:
            _bump(c)
    return bool(n)


def one(project, name: str, kind: str = "micrograph") -> dict | None:
    return next((r for r in read(project)[1] if r["kind"] == kind and r["name"] == name), None)


def read(project) -> tuple[int, list]:
    """(rev, every star as a dict: kind, name, stem (micrographs), movie_id, tags, note, job, created, updated), oldest
    first. One small query for the revision; the rows are read again only when it changed."""
    r = rev(project)
    key = project.db_path
    with _lock:
        hit = _cache.get(key)
    if hit is not None and hit[0] == r:
        return hit
    with project._db() as c:
        got = c.execute("SELECT s.kind, s.name, s.movie_id, s.tags, s.note, s.job_id, j.name, s.created, s.updated "
                        "FROM stars s LEFT JOIN jobs j ON j.id = s.job_id ORDER BY s.created, s.name").fetchall()
        r2 = c.execute("SELECT rev FROM stars_rev WHERE id = 0").fetchone()
    rows = [dict(kind=k, name=n, stem=n if k == "micrograph" else None, movie_id=m, tags=clean_tags(json.loads(t or "[]")),
                 note=nt or "", job=jn or "", job_id=ji, created=round(float(cr), 3), updated=round(float(up), 3))
            for k, n, m, t, nt, ji, jn, cr, up in got]
    out = (int(r2[0]) if r2 else 0, rows)
    with _lock:
        _cache[key] = out
        while len(_cache) > 16:
            _cache.pop(next(iter(_cache)))
    return out


def table(project, tags=None, kind: str | None = "micrograph") -> list:
    """The stars (of a kind; None: every kind), only those with one of `tags` when given ("untagged" names the stars
    without a tag)."""
    rows = read(project)[1]
    if kind:
        rows = [r for r in rows if r["kind"] == kind]
    want = {t.lower() for t in clean_tags(tags)}
    if want:
        rows = [r for r in rows if want & {t.lower() for t in r["tags"]} or ("untagged" in want and not r["tags"])]
    return rows


def tag_counts(rows: list) -> dict:
    out: dict = {}
    for r in rows:
        for t in r["tags"] or ["untagged"]:
            out[t] = out.get(t, 0) + 1
    return out
