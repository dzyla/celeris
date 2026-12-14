# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Draw the figures of finished jobs again with the current figure code, from the numbers each job saved. Nothing is
measured again: no summary, table, map or curve file is written, only x.png and x.plot.json (and x.light.png where the
job has one). Figures (DRAW):

    *fsc_directional    from fsc_directional.json: no best / worst direction where the cones were not measured
    progress            from the summary's history
    variance            Modes3D: from the summary (its hatched bars were not in the figure data before version 2)
    particles           a job that did not refine orientations: no fit per particle (one value for all), or the scores its
                        poses came with (Reconstruct, Sieve, SubParticles), named so

A figure is left alone when its data are gone, do not give the job's own numbers, or draw what is there already. Other
figures keep the picture their job drew (the page shows the saved picture where the old figure data lack marks:
dash.js OLDMARKS). Not drawn again on purpose: a mode plot (its quantile edges are saved rounded, its sample of a
large table follows the table's row order) and a rebalancing's bins (the summary holds counts, not the bins).

Only real files of the job's own figures/ folder are written (no link from the job folder down; a file named for another
job is left). The job is reserved in the catalog as a Restart or a Trash reserves it (no Trash, clear, Restart or rename
meanwhile; job.json is not rewritten) and its refresh lock is held. One change (a redraw or an undo of a job) goes:
  1. the new files are written whole beside the old ones (figures/.redraw_<id>/): a full disk stops here, nothing changed;
  2. a journal (data/.figures_before_redraw/journal.json) lists the moves, then each old file is linked aside (a hard
     link, else a copy) and the new one moved over it in one rename (the path never lacks a file; a file the redraw
     would leave as it is, byte for byte, is not moved at all);
  3. the integrity rows of the files, then the audit entry (job.figures_redrawn / _undone) carrying the change's id: the
     audit entry is the commit;
  4. the files moved aside become the originals (data/.figures_before_redraw/, a dot folder outside the integrity record:
     the first original of a file is kept) or go, the index is written, the journal removed.
A change cut short (an error, a killed process) is finished by the next redraw or undo of the job when its audit entry
exists, else rolled back: a file is moved back only while it is the one the change moved in (a figure written since by
something else, refreshdiag, stays). A second redraw of a figure written again by something else takes that one as the
original. --undo puts the originals back, except a figure written again since (it stays; its originals go). The other
writer of a finished job's figures, refreshdiag, takes the same lock: the two never write at once. Not to be called
inside Project.transaction() (its audit entry would not be durable when the journal goes); a journal of another project
on a shared job folder is left to that project.

    python -m celeris.redraw PROJECT_ROOT JOB [JOB ...]       (job numbers or names; "all": every finished job)
    python -m celeris.redraw --dry-run PROJECT_ROOT all       (what would be drawn again; nothing is written)
    python -m celeris.redraw --undo PROJECT_ROOT JOB [JOB ...]

CPU only; runs where the project's catalog may be written (refreshdiag.catalog_refusal)."""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

import numpy as np

from . import pathmap          # (replace: tried again on Windows while a reader holds the file)

BACKUP_DIR = ".figures_before_redraw"        # in the job's data/ folder: copies, index.json, a journal while changing
INDEX = "index.json"
JOURNAL = "journal.json"
STAGED = re.compile(r"\.redraw_[0-9a-f]{16}")             # (the folder in figures/ this module stages a change in)
KINDS = (".light.png", ".plot.json", ".png")


class _Gone(Exception):
    """What a figure was drawn from is not there: the reason."""


def _json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _sub(spec: dict, cut: str = "") -> str:
    """The figure's subtitle (its second text), up to the part the figure function writes itself (cut: a regex)."""
    t = [x["text"] for x in spec.get("texts") or []]
    s = t[1] if len(t) > 1 else ""
    return re.split(cut, s)[0].strip(" ·") if cut else s


def _rows(job, pattern: str):
    """(matching columns in the order of their numbers, the whole table) of the particle table."""
    from .jobdata import table, tables
    if "particles" not in tables(job):
        raise _Gone("the job has no particle table")
    df = table(job, "particles")
    cols = sorted((c for c in df.columns if re.fullmatch(pattern, c)), key=lambda c: int(re.search(r"\d+", c).group()))
    return cols, df


def directional(prj, job, s, name, spec, out):
    from .diagnostics import directional_fsc_figure, directional_of
    p = job.find(name + ".json")
    if not p:
        return "its numbers are not in the job"
    j = _json(p)
    if j.get("cross_validated"):
        return "it shows what was measured"          # (DensityModify's cross-validated cones: their limit in the note)
    d, saved = directional_of(j)
    directional_fsc_figure(out, d, _sub(spec, r"(?:^| · )\d+ cones of "), saved)


def progress(prj, job, s, name, spec, out):
    from .plots3d import refine_history_figure
    h = s.get("history")
    if [t["text"] for t in (spec.get("texts") or [])[:1]] != ["Refinement progress"]:
        return "another kind of progress figure"
    if not h or not all(k in h[0] for k in ("it", "align_res", "step")):
        return "no history of a refinement in the summary"
    classes = len(spec["panels"]) == 4
    if classes and all(isinstance(x.get("class_res"), list) for x in h):      # (SubtomoRefine: per class in class_res)
        h = [dict(x, res=x["class_res"]) for x in h]
    if classes and not all(isinstance(x.get("res"), list) and "pops" in x for x in h):
        return "the summary's history has no values per class"
    # (a refinement of one model has class sizes in its history too: the figure's panels say which it was; the figure
    # function adds the run time to the subtitle itself)
    refine_history_figure(out, h, _sub(spec, r" · [\d.,]+ s$"), classes=classes)
    if len(_json(out[:-4] + ".plot.json")["panels"]) != len(spec["panels"]):
        return "another kind of progress figure"


def variance(prj, job, s, name, spec, out):
    from .modes import variance_figure
    m = s.get("modes")
    if job.type != "Modes3D" or not m or "sd_rel_mean" not in m[0]:
        return "no mode sizes in the summary"
    cc = [x.get("half_cc") for x in m]
    warn = [w[2:] for x in (spec.get("texts") or [])[2:] for w in x["text"].split("\n") if w.startswith("⚠ ")]
    variance_figure(out, [x["sd_rel_mean"] for x in m], None if None in cc else cc, s.get("history") or [], _sub(spec), warn)


def particles(prj, job, s, name, spec, out):
    from .plots3d import particle_stats_figure
    _, df = _rows(job, r"none\d")
    carried = job.type in ("Reconstruct", "Sieve", "SubParticles")       # (its scores are the pose job's)
    if "fit" not in df or "shift_x_a" not in df or s.get("orientation_change_deg_median") is not None \
            or (np.ptp(df["fit"].to_numpy(float)) > 0 and not carried):
        return "it shows what was measured"
    used = df["used"].to_numpy(bool) if "used" in df else np.ones(len(df), bool)
    particle_stats_figure(out, df["fit"].to_numpy(float), used, df[["shift_x_a", "shift_y_a"]].to_numpy(float), None, _sub(spec), carried=carried)


DRAW = [(r"(class\d+_)?fsc_directional", directional), (r"progress", progress), (r"variance", variance),
        (r"particles", particles)]


def figures(job) -> list:
    """[(name, png path, draw function)] of the job's figures this module can draw: files named for this job (or with no
    job number, an older layout), none of them a link."""
    out = []
    d = _figdir(job)
    if _redirect(d) or not os.path.isdir(d):
        return out
    for f in sorted(os.listdir(d)):
        m = re.fullmatch(r"(?:j(\d+)_)?(.+)\.plot\.json", f)
        if not m or (m.group(1) and int(m.group(1)) != int(job.id)):
            continue
        png = os.path.join(d, f[:-10] + ".png")
        fn = next((g for r, g in DRAW if re.fullmatch(r, m.group(2))), None)
        if fn and all(os.path.isfile(p) and not _redirect(p) for p in _companions(png)):
            out.append((m.group(2), png, fn))
    return out


def _companions(png: str) -> list:
    return [png, png[:-4] + ".plot.json"] + [p for p in (png[:-4] + ".light.png",) if os.path.lexists(p)]


def _figdir(job) -> str:
    return os.path.join(job.path, "figures")


def _store(job) -> str:
    return os.path.join(job.path, "data", BACKUP_DIR)


def _sha(p: str) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


FIG_REL = re.compile(r"figures/(?:\.redraw_[0-9a-f]{16}/)?[^/\\]+")
STORE_REL = re.compile(r"data/\.figures_before_redraw/(?:txn/)?[^/\\]+")


def _path(job, rel: str) -> str:
    """The file at rel (relative to the job folder, "/" separated): a figure file in figures/ or a file of the copies
    folder, with no link from the job folder down and no ".." (ValueError else). The path returned is the one used."""
    fig = FIG_REL.fullmatch(rel) and rel.endswith(KINDS)
    if not (fig or STORE_REL.fullmatch(rel)) or ".." in rel.split("/"):
        raise ValueError(f"not a figure file of the job: {rel}")
    p = job.path
    for c in rel.split("/"):
        p = os.path.join(p, c)
        if _redirect(p):
            raise ValueError(f"a link on the way to {rel}")
    root = os.path.realpath(job.path)
    if os.path.commonpath([root, os.path.realpath(p)]) != root:      # (whatever kind of link: never outside the job)
        raise ValueError(f"{rel} lies outside the job folder")
    return p


def _redirect(p: str) -> bool:
    """A symbolic link, or on Windows a junction or any other reparse point (os.path.islink does not see a junction:
    a figures/ folder junctioned elsewhere had its files replaced there)."""
    if os.path.islink(p) or (getattr(os.path, "isjunction", None) and os.path.isjunction(p)):
        return True
    try:
        return bool(getattr(os.lstat(p), "st_file_attributes", 0) & 0x400)    # FILE_ATTRIBUTE_REPARSE_POINT
    except OSError:
        return False


def _stagedir(job, txn: str) -> str:
    """figures/.redraw_<change>: where a change's new files are written whole before they move in."""
    return os.path.dirname(_path(job, f"figures/.redraw_{txn}/x.png"))


MARK = ".celeris_redraw"         # (in a staging folder this module made: a copy left there by a kill is its own)


def _made(job, txn: str) -> str:
    """The change's staging folder, made with its mark."""
    d = _stagedir(job, txn)
    os.makedirs(d, exist_ok=True)
    open(os.path.join(d, MARK), "a").close()
    return d


def _unstage(job, txn: str) -> None:
    d = _stagedir(job, txn)
    if os.path.isdir(d) and not _redirect(d):
        _clear_stage(d)


def _clear_stage(d: str) -> None:
    """A staging folder emptied of what this module puts there - figure files, then its mark, last - and removed when
    nothing else is in it (never a whole tree: a file someone else put there stays, with its folder)."""
    for x in os.listdir(d):
        q = os.path.join(d, x)
        if x != MARK and x.endswith(KINDS) and os.path.isfile(q) and not _redirect(q):
            os.remove(q)
    if os.listdir(d) == [MARK] and os.path.isfile(os.path.join(d, MARK)):
        os.remove(os.path.join(d, MARK))
    if not os.listdir(d):
        os.rmdir(d)


def _rel(job, p: str) -> str:
    return os.path.relpath(p, job.path).replace(os.sep, "/")


def _rm(p: str) -> None:
    if os.path.lexists(p):
        os.remove(p)


def _reserved(prj, job):
    """The job reserved in the catalog (Project._reserve_clearing: refused while another reservation holds it or its
    status changed), released by its token; job.json is not rewritten (the release of Project.reserve writes it, with
    the running version)."""
    from contextlib import contextmanager

    @contextmanager
    def held():
        t = prj._reserve_clearing(job, "redrawn")
        try:
            yield
        finally:
            try:
                with prj._db() as c:
                    c.execute("UPDATE jobs SET params=json_remove(params, '$.clearing') WHERE id=? AND "
                              "json_extract(params, '$.clearing.id')=?", (job.id, t))
            except Exception as e:                   # noqa: BLE001 - a reservation left is stale once this process ends
                print(f"[redraw] {job.name}: its reservation was not removed ({e!r})", flush=True)
    return held()


def _linked(prj, job) -> str:
    """Why the job is left for being reached through a link (its folder - a copied project can share it -, data/, the
    copies folder or figures/), else ""."""
    if os.path.realpath(job.path) != os.path.join(os.path.realpath(prj.root), "jobs", os.path.basename(job.path)):
        return "its folder is a link (another project may share it): left as it is"
    if any(_redirect(x) for x in (os.path.join(job.path, "data"), _store(job), _figdir(job))):
        return "a link on the way to its figures or its copies (left as it is)"
    return ""


def _held(prj, job):
    """Refresh lock and reservation held while the job is finished; yields why not (or "")."""
    from contextlib import ExitStack, contextmanager

    from .refreshdiag import LOCK_SKIP, _locked

    @contextmanager
    def held():
        with ExitStack() as st:
            now = prj.job(job.id)
            if now.status != "finished":
                yield f"not finished (status {now.status})"
                return
            if _linked(prj, job):
                yield _linked(prj, job)
                return
            from .project import _open_tx
            if _open_tx(prj.db_path) is not None:
                raise RuntimeError("redraw / undo inside Project.transaction(): the audit entry must be committed first")
            if not st.enter_context(_locked(now)):
                yield LOCK_SKIP
                return
            try:
                st.enter_context(_reserved(prj, now))
            except ValueError as e:
                yield str(e)
                return
            now = prj.job(job.id)
            yield "" if now.status == "finished" and now.path == job.path else f"changed meanwhile (status {now.status})"
    return held()


def _identity(prj) -> str:
    """The project as project.json names it when it was made (the same after the project folder moves)."""
    try:
        d = _json(os.path.join(prj.root, "project.json"))
        return f"{d.get('name')}@{d.get('created')}"
    except (OSError, ValueError):
        return ""


def _committed(prj, txn: str) -> bool:
    with prj._db() as c:
        return c.execute("SELECT 1 FROM audit WHERE ext_key=?", (f"redraw:{txn}",)).fetchone() is not None


def _recover(prj, job, log) -> None:
    """A change cut short: finished when its audit entry exists, else rolled back; with no journal, staged files a
    killed process left are removed. Raises (the journal kept, for the next run) when it cannot be."""
    jp = os.path.join(_store(job), JOURNAL)
    if not os.path.exists(jp):
        fd = _figdir(job)
        for f in os.listdir(fd) if os.path.isdir(fd) else []:
            q = os.path.join(fd, f)
            mk = os.path.join(q, MARK)
            mine = os.path.isdir(q) and os.path.isfile(mk) and not _redirect(mk) and os.path.getsize(mk) == 0
            # (a folder this module made - its empty mark file - loses its figure files and mark; an empty folder named
            # like a stage goes too (a kill between the folder and its mark); nothing else is ever removed)
            if STAGED.fullmatch(f) and os.path.isdir(q) and not _redirect(q):
                if mine:
                    _clear_stage(q)
                elif not os.listdir(q):
                    os.rmdir(q)
        sd = _store(job)
        for f in os.listdir(sd) if os.path.isdir(sd) else []:
            if re.fullmatch(r"\.(journal|index)\.json\.tmp\d+", f):     # (a journal or index write cut short)
                _rm(_path(job, f"data/{BACKUP_DIR}/{f}"))
        tx = os.path.join(sd, "txn")
        if os.path.isdir(tx) and not _redirect(tx):
            shutil.rmtree(tx)                        # (asides and probes of no change: no journal names them)
        if os.path.isdir(sd) and not os.listdir(sd):
            os.rmdir(sd)                             # (an undo killed between its journal and the folder)
        return
    j = _json(jp)
    if "txn" not in j or "root" not in j:
        raise ValueError(f"{job.name}: a journal of an older redraw ({jp}): undo it with the version that wrote it")
    if j["root"] != os.path.realpath(prj.root) and j.get("project") != _identity(prj):   # (a moved project: its own)
        raise ValueError(f"{job.name}: a change of another project ({j['root']}) on this job folder: that project finishes it")
    if _committed(prj, j["txn"]):
        _finish(job, j, log)
        log(f"[redraw] {job.name}: a change cut short after its audit entry was finished")
    else:
        _rollback(prj, job, j, log)
        log(f"[redraw] {job.name}: a change cut short was rolled back")


def _rollback(prj, job, j, log) -> None:
    """Every file the change moved in (still holding its bytes) gets its old file back, in one rename; asides and staged
    files go."""
    from .refreshdiag import _registered
    for m in reversed(j["moves"]):
        t = _path(job, m["rel"])
        if not m.get("aside"):                       # (put where no file was: taken out again if it holds its bytes)
            if not os.path.exists(_path(job, m["src"])) and os.path.isfile(t) and _sha(t) == m["new"]:
                os.remove(t)
            continue
        a = _path(job, m["aside"])
        _rm(a + ".part")                             # (a copy cut short: never a complete aside)
        if os.path.exists(a):
            # moved in only when its staged file is gone (consumed by the rename) and the bytes are still the new ones
            if not os.path.exists(_path(job, m["src"])) and os.path.isfile(t) and _sha(t) == m["new"]:
                pathmap.replace(a, t)
            else:                                    # (not moved in yet, or written since by something else: it stays)
                os.remove(a)
    for m in j["moves"]:
        _rm(_path(job, m["src"]))
    _unstage(job, j["txn"])
    # every file of the change registered as it now is (a rollback cut short after a restore is done again here)
    _registered(prj, job, [t for t in (_path(job, m["rel"]) for m in j["moves"]) if os.path.isfile(t)], [], log, strict=True)
    os.remove(os.path.join(_store(job), JOURNAL))


def _finish(job, j, log) -> None:
    """After the audit entry (idempotent): the files moved aside kept as originals or removed, the index written (or
    removed), the copies listed in drop removed, the journal removed."""
    for m in j["moves"]:
        a = _path(job, m["aside"]) if m.get("aside") else None
        if a and os.path.exists(a):
            if m.get("keep"):
                pathmap.replace(a, _path(job, m["keep"]))
            else:
                os.remove(a)
    for q in j.get("drop") or []:
        _rm(_path(job, q))
    _unstage(job, j["txn"])
    from .refreshdiag import _write_json
    ix = os.path.join(_store(job), INDEX)
    if j.get("index") is None:
        _rm(ix)
    else:
        _write_json(ix, j["index"])
    if j.get("clear"):                               # (an undo: nothing of the copies folder is needed; emptied while
        d = _store(job)                              # the journal still says so, so a kill here is finished again)
        for f in os.listdir(d):
            if f != JOURNAL:
                q = os.path.join(d, f)
                shutil.rmtree(q) if os.path.isdir(q) and not _redirect(q) else os.remove(q)
    os.remove(os.path.join(_store(job), JOURNAL))
    if j.get("clear"):
        os.rmdir(_store(job))


def _change(prj, job, moves, index, drop, action, details, log, clear: bool = False) -> None:
    """moves [{rel, src, aside, keep}] (job-relative; src: a new file or an original copy, moved to rel; the file at rel
    moved to aside first; keep: where the aside goes after the commit, else removed): steps 2 - 4 of the module's
    docstring."""
    from . import audit
    from .refreshdiag import _registered, _write_json
    txn = details["change"]
    d = _store(job)
    os.makedirs(os.path.join(d, "txn"), exist_ok=True)
    _path(job, _rel(job, os.path.join(d, "txn", "x")))
    if moves:                                            # (a rollback renames copies back into figures/: refused before
        probe = os.path.join(d, "txn", f".probe_{txn}")  # anything moves where it cannot, e.g. separate mounts)
        open(probe, "wb").close()
        try:
            _made(job, txn)
            pathmap.replace(probe, _path(job, f"figures/.redraw_{txn}/probe.png"))
            os.remove(_path(job, f"figures/.redraw_{txn}/probe.png"))
        except OSError as e:
            _rm(probe)
            raise ValueError(f"{job.name}: figures/ and data/{BACKUP_DIR} do not rename into each other ({e.strerror})") from None
    for m in moves:
        for k in ("rel", "src", "aside", "keep"):
            if m.get(k):
                _path(job, m[k])
        if m.get("aside") and (not os.path.isfile(_path(job, m["rel"])) or _redirect(_path(job, m["rel"]))):
            raise ValueError(f"{job.name}: {m['rel']} is not a file")
        if not m.get("aside") and os.path.lexists(_path(job, m["rel"])):     # (no aside: only where no file is)
            raise ValueError(f"{job.name}: {m['rel']} is in the way")
        if m.get("aside") and os.path.lexists(_path(job, m["aside"])) or m.get("keep") and os.path.lexists(_path(job, m["keep"])):
            raise ValueError(f"{job.name}: a copy is in the way ({m.get('aside')}, {m.get('keep')})")
        m["new"] = _sha(_path(job, m["src"]))
    j = dict(txn=txn, root=os.path.realpath(prj.root), project=_identity(prj), moves=moves, index=index, drop=drop, clear=clear)
    _write_json(os.path.join(d, JOURNAL), j)         # (from here a failure or a kill is finished or rolled back)
    try:
        for m in moves:
            t = _path(job, m["rel"])
            if m.get("aside"):
                a = _path(job, m["aside"])
                try:
                    os.link(t, a)                    # (the old file kept under a second name: no space, no gap)
                except OSError:                      # (no hard links: a whole copy, renamed in when complete)
                    shutil.copy2(t, a + ".part")
                    pathmap.replace(a + ".part", a)
            pathmap.replace(_path(job, m["src"]), t)
        _registered(prj, job, [_path(job, m["rel"]) for m in moves], [], log, strict=True)
        with prj._db() as c:
            audit.append(c, action, job, details, ext_key=f"redraw:{txn}")       # (the commit)
    except BaseException:
        if not _committed(prj, txn):
            _rollback(prj, job, j, log)
            raise
    try:
        _finish(job, j, log)
    except Exception as e:                           # noqa: BLE001 - done and recorded: the next run finishes it
        log(f"[redraw] {job.name}: drawn and recorded; the copies are put in order by the next redraw or undo ({e!r})")


def redraw(prj, ref, log=print, dry: bool = False) -> dict:
    """Draw job `ref`'s figures again. Returns {drawn: [names], left: {name: why}} or {skipped: why}."""
    from contextlib import nullcontext

    from .refreshdiag import catalog_refusal
    job = prj.job(ref)
    why = catalog_refusal(prj) or ("" if job.status == "finished" else f"not finished (status {job.status})")
    if why or not (figures(job) or not dry and os.path.exists(os.path.join(_store(job), JOURNAL))):
        return dict(skipped=why or "no figure to draw again")
    tmp = tempfile.mkdtemp(prefix="celeris_redraw_")
    try:
        with (nullcontext(_linked(prj, job)) if dry else _held(prj, job)) as why:
            if why:
                return dict(skipped=why)
            if not dry:
                _recover(prj, job, log)
            new, left = _draw(prj, job, figures(job), tmp)
            if new and not dry:
                _commit(prj, job, new, log)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    log(f"[redraw] {job.name}: " + (f"{'would draw' if dry else 'drew'} {', '.join(new)}" if new else "nothing to draw again")
        + "".join(f"; {k} left as it is: {v}" for k, v in left.items() if v != "up to date"))
    return dict(drawn=sorted(new), left=left)


def _draw(prj, job, todo, tmp) -> tuple:
    """({name: [(new file, its path)]}, {name: why left}): the figures drawn in tmp (outside the project)."""
    from . import plotstyle
    s, new, left = prj.summary_of(job), {}, {}
    for name, png, fn in todo:
        themes = plotstyle.THEMES
        try:
            spec = _json(png[:-4] + ".plot.json")
            if len(_companions(png)) > 2:
                plotstyle.THEMES = ("dark", "light")
            out = os.path.join(tmp, os.path.basename(png))
            r = fn(prj, job, s, name, spec, out)
            if not r and not all(os.path.isfile(os.path.join(tmp, os.path.basename(p))) for p in _companions(png)):
                r = "not drawn (a file of the figure was not written)"
            if not r and all(os.path.isfile(os.path.join(tmp, os.path.basename(p))) and
                             _sha(os.path.join(tmp, os.path.basename(p))) == _sha(p) for p in _companions(png)):
                r = "up to date"
        except _Gone as e:
            r = str(e)
        except FileNotFoundError as e:
            r = f"its data are not on disk ({os.path.basename(str(e.filename or '')) or 'purged'})"
        except Exception as e:                           # noqa: BLE001 - the other figures are still drawn
            r = f"not drawn ({e!r})"
        finally:
            plotstyle.THEMES = themes
        if r:
            left[name] = r
        else:
            new[name] = [(os.path.join(tmp, os.path.basename(p)), p) for p in _companions(png)]
    return new, left


def _commit(prj, job, new, log) -> None:
    """Step 1 (the new files beside the old ones), then _change. A figure whose files are not the ones the last redraw
    drew (written since by something else) takes its present files as the originals. A file drawn byte for byte as it
    is stays where it is."""
    import uuid
    txn = uuid.uuid4().hex[:16]
    d = _store(job)
    ix = os.path.join(d, INDEX)
    index = _json(ix) if os.path.exists(ix) else {}
    moves, drop = [], []
    try:
        for name, pairs in new.items():
            key = _rel(job, pairs[0][1])
            g = index.get(key) or {}
            if g and not all(os.path.isfile(_path(job, r)) and _sha(_path(job, r)) == e["drawn"] for r, e in g.items()):
                drop += [f"data/{BACKUP_DIR}/{os.path.basename(e['before'])}" for e in g.values()]
                g = {}                                       # (written since by something else: that is the original)
            same = all(_sha(src) == _sha(_path(job, _rel(job, p))) for src, p in pairs)
            for src, p in pairs:
                rel = _rel(job, p)
                sha = _sha(src)
                if same:                                     # (the whole figure drawn as it is: nothing moves; one
                    if rel in g:                             # file of several identical still moves, so the undo
                        g[rel] = dict(g[rel], drawn=sha)     # checks and puts back the figure as one)
                    continue
                st = _stage(job, src, txn, os.path.basename(p))
                m = dict(rel=rel, src=_rel(job, st), aside=f"data/{BACKUP_DIR}/txn/{txn}_{len(moves)}_{os.path.basename(p)}")
                if rel not in g:
                    b = f"{txn}_{len(moves)}_{os.path.basename(p)}.before"
                    m["keep"] = f"data/{BACKUP_DIR}/{b}"
                    g[rel] = dict(before=b)
                g[rel] = dict(g[rel], drawn=sha)
                moves.append(m)
            index[key] = {r: e for r, e in g.items() if "before" in e}
        if not moves:
            return
        _change(prj, job, moves, {k: v for k, v in index.items() if v}, drop, "job.figures_redrawn",
                dict(change=txn, files=sorted(m["rel"] for m in moves), originals=f"data/{BACKUP_DIR}"), log)
    finally:
        if not os.path.exists(os.path.join(d, JOURNAL)):    # (staged but not moved in: a failure before the journal)
            for m in moves:
                _rm(_path(job, m["src"]))
            _unstage(job, txn)


def _stage(job, src: str, txn: str, name: str) -> str:
    """src copied whole beside the figures as .redraw_<change>_<name> (a full disk: the copy goes, nothing else)."""
    _made(job, txn)
    st = _path(job, f"figures/.redraw_{txn}/{name}")
    try:
        shutil.copyfile(src, st)
    except BaseException:
        _rm(st)
        raise
    return st


def undo(prj, ref, log=print) -> dict:
    """The figures as their job drew them, from data/.figures_before_redraw/; a figure written again since by something
    else stays as it is (its originals go). A figure still showing the redraw is put back whole, a file of it removed
    since too (a PNG whose .plot.json was deleted gets both originals back); a figure removed entirely stays removed."""
    import uuid

    from .refreshdiag import catalog_refusal
    job, why = prj.job(ref), catalog_refusal(prj)
    d = _store(job)
    if why or not os.path.isdir(d):                 # (a copies folder left empty by an undo killed between its journal
        return dict(skipped=why or "its figures were not drawn again")    # and its folder: recovery removes it)
    with _held(prj, job) as why:
        if why:
            return dict(skipped=why)
        _recover(prj, job, log)
        ix = os.path.join(d, INDEX)
        if not os.path.exists(ix):
            return dict(skipped="its figures were not drawn again")
        index, txn = _json(ix), uuid.uuid4().hex[:16]
        moves, back, kept, drop = [], [], [], []
        try:
            for fig, g in index.items():
                for r in g:
                    _path(job, r)
                drawn = [r for r, e in g.items() if os.path.isfile(_path(job, r)) and _sha(_path(job, r)) == e["drawn"]]
                if not drawn or any(os.path.lexists(_path(job, r)) and r not in drawn for r in g):
                    # (written again since: the job's newer figure stays; all of it removed since: it stays removed)
                    kept.append(fig)
                    drop += [f"data/{BACKUP_DIR}/{os.path.basename(e['before'])}" for e in g.values()]
                    continue
                for r, e in g.items():
                    src = _path(job, f"data/{BACKUP_DIR}/{os.path.basename(e['before'])}")
                    if not os.path.isfile(src):
                        raise FileNotFoundError(f"the original of {r} is gone")
                    there = os.path.lexists(_path(job, r))
                    if there and _sha(src) == e["drawn"]:
                        continue                                 # (drawn as it was: nothing to put back)
                    moves.append(dict(rel=r, src=_rel(job, _stage(job, src, txn, os.path.basename(r))),
                                      aside=f"data/{BACKUP_DIR}/txn/{txn}_{len(moves)}_{os.path.basename(r)}" if there else None))
                    back.append(r)
            _change(prj, job, moves, None, drop, "job.figures_redraw_undone",
                    dict(change=txn, files=sorted(back), kept=sorted(kept)), log, clear=True)
        finally:
            if not os.path.exists(os.path.join(d, JOURNAL)):
                for m in moves:
                    _rm(_path(job, m["src"]))
                _unstage(job, txn)
    log(f"[redraw] {job.name}: {len(back)} files put back" + (f"; written again since, left as they are: {', '.join(kept)}" if kept else ""))
    return dict(restored=sorted(back), kept=sorted(kept))


def _opened_before(root: str) -> bool:
    """The catalog read only: its schema complete, its audit trail started and its journal mode the one opening it sets
    (opening it then writes nothing)."""
    import sqlite3

    from . import audit, catalogdb, mapcatalog, stars
    from .project import SCHEMA
    try:
        db = os.path.realpath(os.path.join(os.path.abspath(root), "project.db"))   # (SQLite opens a link's target)
        try:
            frames = os.path.getsize(db + "-wal") > 0
        except OSError:
            frames = False
        if not os.path.isfile(db) or frames:
            return False                             # (WAL frames left: closing a writable connection checkpoints them)
        c = sqlite3.connect(catalogdb.file_uri(db, mode="ro"), uri=True)
        try:
            mode = str(c.execute("PRAGMA journal_mode").fetchone()[0]).lower()
            return (mode == catalogdb.journal_for(db) and not catalogdb.schema_needed(c, SCHEMA + mapcatalog.SCHEMA + stars.SCHEMA + audit.SCHEMA)
                    and c.execute("SELECT 1 FROM audit LIMIT 1").fetchone() is not None)
        finally:
            c.close()
    except sqlite3.Error:
        return False


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    dry, back = "--dry-run" in argv, "--undo" in argv
    argv = [a for a in argv if a not in ("--dry-run", "--undo")]
    if len(argv) < 2 or any(a.startswith("--") for a in argv) or (dry and back):
        print(__doc__)
        return 2
    from . import gpu
    gpu.host_only(True, "redraw: on the CPU, beside running jobs")
    from .project import Project
    from .refreshdiag import catalog_refusal
    if not all(os.path.exists(os.path.join(argv[0], f)) for f in ("project.json", "project.db")):
        print(f"[redraw] nothing done: no project at {argv[0]}")
        return 3
    if dry and not _opened_before(argv[0]):
        print("[redraw] nothing done: open the project in the dashboard first (it brings its catalog up to date)")
        return 3
    prj = Project(argv[0], sync_maps=False)       # (an up-to-date catalog: opening it writes nothing)
    why = catalog_refusal(prj)
    if why:
        print(f"[redraw] nothing done: {why}")
        return 3
    refs = argv[1:]
    if refs == ["all"]:
        refs = [int(r.id) for r in prj.jobs().itertuples() if getattr(r, "status", "") == "finished"]
    n = bad = 0
    for r in refs:
        try:
            ref = int(r) if str(r).isdigit() else r
            d = undo(prj, ref) if back else redraw(prj, ref, dry=dry)
            n += bool(d.get("drawn") or d.get("restored"))
            if d.get("skipped") and argv[1:] != ["all"]:
                print(f"[redraw] {r}: {d['skipped']}")
        except Exception as e:                               # noqa: BLE001 - one job's problem never stops the others
            bad += 1
            print(f"[redraw] {r}: failed ({e!r})")
    print(f"[redraw] {n} of {len(refs)} jobs {'put back' if back else 'would change' if dry else 'changed'}"
          + (f", {bad} failed" if bad else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
