# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: the project pages (/project, /docs, terms, overview, e2e), the job list (/api/project) and one job,
its log and files, job types, new jobs, citations, presets. Moved from webapp.create.
"""
from __future__ import annotations

import collections
import json
import os
import re
import sys
import threading
import time

from . import webtasks
from .filesend import SnapshotFileResponse
from .webtiming import note as _note_step, step as _step


PAGE_KEEP_S = 2.0               # the project page's stamped and compressed text is kept this long (project_page)
LISTING_ACTIVE_S = 30.0         # an active job's folder listing (_listing) is walked again after this long
LISTING_SETTLE_S = 2.0          # ... and at the next poll when a folder in it changed less than this before the walk


def live_pick_progress(j, summ):
    """DeepPick's last Steps loop covers one batch. The Live note counts single arrivals too."""
    if j.type != "DeepPick" or j.status != "running":
        return None
    params = json.loads(j.params) if isinstance(j.params, str) else j.params
    live = (summ or {}).get("live") or {}
    if not params.get("live") or live.get("done") is None or live.get("state") == "ended":
        return None
    state = live.get("state")
    done = int(live["done"])
    if state == "working":  # the summary refreshes during long batches, the Live note between them
        done = max(done, int(summ.get("micrographs") or 0))
    text = f"{done:,} micrograph{'s' if done != 1 else ''} picked"
    status = {"waiting": "Waiting for new micrographs", "paused": "Paused", "ending": "Finishing"}.get(state)
    return dict(i=done, live=state, text=text + (" · " + status if status else ""))


class EditedModelResponse(SnapshotFileResponse):
    """The editor's current.cif / .pdb under its snapshot lock; path: the resolved file (filesend.served), folder and
    kind from the path as written."""
    def __init__(self, path, *, revision: str, written: str = "", **kwargs):
        super().__init__(path, **kwargs)
        self.revision, self.written = revision, written or path

    def _open_fd(self):
        from fastapi import HTTPException
        from .modelmarkers import committed_model_files
        from .modelzone import edit_snapshot

        folder = os.path.dirname(self.written)
        kind = os.path.splitext(self.written)[1][1:]
        with edit_snapshot(folder, read=True):
            revision, files = committed_model_files(folder)
            if kind not in files or (self.revision and self.revision != revision):
                raise HTTPException(409, "Open the editor again and use the latest model download link.")
            fd = super()._open_fd()
            if sys.platform != "win32":
                return fd
            import shutil
            import tempfile

            # Windows can refuse to replace current.cif while a slow download holds it open. Copy under the
            # snapshot lock and close the original before streaming so the next autosave can publish.
            with os.fdopen(fd, "rb") as current, tempfile.TemporaryFile() as snapshot:
                self.set_stat_headers(os.fstat(fd))
                shutil.copyfileobj(current, snapshot)
                snapshot.seek(0)
                return os.dup(snapshot.fileno())


def add_routes(app, *, _bad_request, _batched, _catalog_note, _cur_root, _in_project, _job, JOBS_SHARE_S, _kick,
                _lane_hosts, _maybe_prj, password, _prj, _project, RAIL_PROGRESS, _rail_progress, _read_with, _reap,
                _rows, _runs, _scope, _small, SUMM_ACTIVE, _summaries, _view):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move); returns the ones create's later code uses."""
    from fastapi import Body, HTTPException, Header
    from fastapi.responses import HTMLResponse, JSONResponse, Response
    from . import access as _access, audit as _audit

    e2e_thumbs: dict = {}                               # (root, job id, updated) -> a picture's path, looked for once

    terms_start = f"{os.getpid()}-{int(time.time())}"       # this start of the dashboard (the browser's acknowledgement)

    @app.get("/api/terms")
    def api_terms():
        """The licence terms the dashboard shows (terms.py) and this start's id: each browser acknowledges them once
        per version of the terms, also across restarts of the dashboard (web/terms.js)."""
        from . import terms
        ask = os.environ.get("CELERIS_TERMS_DIALOG", "1").strip().lower() not in ("0", "off", "no", "false")
        return dict(ask=ask,                # (off: the browser tests' pages, whose clicks a dialog would catch)
                    version=terms.VERSION, licence=terms.LICENCE, summary=list(terms.SUMMARY),
                    commercial=terms.COMMERCIAL, commercial_url=terms.COMMERCIAL_URL, start=terms_start,
                    licence_url="https://github.com/dzyla/celeris/blob/main/LICENSE")

    @app.get("/api/project/overview")
    def project_overview(target: int = 0):
        """One branch's overview, from the cached catalog and summaries; no thumbnails or folder walks."""
        from . import e2e
        prj = _prj()
        with _step("rows"):
            frame = _rows(prj)
        with _step("summaries"):
            summs = _summaries(prj.root, frame)
        with _step("overview"):
            return e2e.home_overview(e2e.rows_of(frame), summs, target=target or None, finals=set(_finals(prj)))

    @app.get("/api/project/e2e")
    def project_e2e(target: int = 0):
        """The End to end page (e2e.py, web/e2e.js): catalog rows and _summaries' cached summaries, no walk of the
        project; a job's picture is looked for once per catalog change, only for jobs on the route."""
        from . import e2e
        prj = _prj()
        frame = _rows(prj)
        rows = e2e.rows_of(frame)
        d = e2e.overview(rows, _summaries(prj.root, frame), target=target or None, finals=set(_finals(prj)))
        upd = {r["id"]: r["updated"] for r in rows}
        thumbs = {}
        for j in d["route"]:
            if j["status"] != "finished":
                continue
            try:                                   # (a snapshot viewed since: a picture where there was none)
                snap = os.stat(os.path.join(prj.root, "data", j["name"].split("_")[0], "snapshots")).st_mtime_ns
            except OSError:
                snap = 0
            key = (prj.root, j["id"], upd[j["id"]], snap)
            if key not in e2e_thumbs:
                if len(e2e_thumbs) > 5000:
                    e2e_thumbs.clear()
                try:
                    main = e2e.main_map(prj.job(j["id"]))
                except Exception:                  # noqa: BLE001 - a busy catalog / unreadable job: picked without it
                    main = ""
                e2e_thumbs[key] = e2e.thumb(prj.root, j["name"], j["type"], main=main)
            if e2e_thumbs[key]:
                thumbs[j["id"]] = e2e_thumbs[key]
        d["thumbs"] = thumbs
        return d

    @app.get("/docs/wiki", response_class=HTMLResponse)
    @app.get("/docs/wiki/{name}", response_class=HTMLResponse)
    def wiki_page(name: str = "index"):
        """The wiki (wiki.py, docs/wiki/*.md): how each computational job works - the math and its live code."""
        from . import wiki
        out = wiki.page(name)
        if out is None:
            raise HTTPException(404, f"no wiki page {name}")
        return HTMLResponse(out, headers={"Cache-Control": "no-cache"})

    @app.get("/docs/wiki/figures/{fname}")
    def wiki_figure(fname: str):
        """A wiki page's figure (wiki.figure_path: a figure file directly in docs/wiki/figures, nothing else). SVG is
        shown through <img> only; the headers forbid scripts should one be opened by itself."""
        from .filesend import SnapshotFileResponse
        from . import wiki
        p = wiki.figure_path(fname)
        if p is None:
            raise HTTPException(404, fname)
        return SnapshotFileResponse(p, headers={"Cache-Control": "no-cache", "X-Content-Type-Options": "nosniff",
                                        "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; img-src data:"})

    @app.get("/docs/explain/{name}", response_class=HTMLResponse)
    def explain_page(name: str):
        """An interactive explainer of docs/explain (wiki.explain_path): one self-contained page, no outside requests."""
        from .filesend import SnapshotFileResponse
        from . import wiki
        p = wiki.explain_path(name)
        if p is None:
            raise HTTPException(404, name)
        return SnapshotFileResponse(p, media_type="text/html", headers={"Cache-Control": "no-cache",
                                                                    "X-Content-Type-Options": "nosniff"})

    @app.get("/docs/{name}", response_class=HTMLResponse)
    def docs_page(name: str):
        """A user guide of docs/ (mdpage.DOCS: clusters, scratch) as a page; the repository's copy when the package
        was installed without its docs folder."""
        from . import mdpage
        if name in mdpage.PAGES:                    # a page made beforehand, not from Markdown (jobconnections.py)
            return HTMLResponse(mdpage.built_page(name), headers={"Cache-Control": "no-cache"})
        if name not in mdpage.DOCS:
            raise HTTPException(404, name)
        out = mdpage.page(name)
        if out is None:
            from fastapi.responses import RedirectResponse
            return RedirectResponse(mdpage.REPO + name + ".md", 302)
        return HTMLResponse(out, headers={"Cache-Control": "no-cache"})

    page_kept = [None]                               # project_page: (time, stamped page, its gzip)

    @app.get("/project", response_class=HTMLResponse)
    def project_page(accept_encoding: str = Header("")):
        """The project page, its scripts' URLs stamped with their versions (webfiles.stamped: kept by the browser, no
        revalidation per load), gzip-compressed (164 kB -> 36 kB)."""
        import gzip
        from . import webfiles
        hit = page_kept[0]
        if hit is None or time.monotonic() - hit[0] >= PAGE_KEEP_S:     # stamped (a stat of each of its ~120 scripts
            with open(os.path.join(os.path.dirname(__file__), "web", "project.html"), encoding="utf-8") as fh:   # and
                html = webfiles.stamped(fh.read())                       # styles) and compressed once per PAGE_KEEP_S,
            hit = page_kept[0] = (time.monotonic(), html, gzip.compress(html.encode(), 6, mtime=0))   # not per load
        head = {"Cache-Control": "no-store", "Vary": "Accept-Encoding"}
        if webfiles.takes_gzip(accept_encoding):
            return Response(hit[2], media_type="text/html; charset=utf-8",
                            headers=dict(head, **{"Content-Encoding": "gzip"}))
        return HTMLResponse(hit[1], headers=head)

    def _json_etag(payload, if_none_match: str = "", accept_encoding: str = "") -> Response:
        """payload as JSON with an ETag (a hash of it): 304 when the page has it already; gzip-compressed (level 1)
        above 32 kB when the client takes it. The job list of 1,500 jobs was 680 kB every 4 s per tab; unchanged, it is
        now a 304, and changed, ~70 kB."""
        return _etag_answer(_encoded(payload), if_none_match, accept_encoding)

    def _encoded(payload) -> list:
        """[body, ETag, gzip-compressed body or None] of a JSON payload (_etag_answer)."""
        import hashlib
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
        return [body, '"' + hashlib.blake2b(body, digest_size=12).hexdigest() + '"', None]

    def _etag_answer(enc: list, if_none_match: str = "", accept_encoding: str = "") -> Response:
        import gzip
        body, tag = enc[0], enc[1]
        head = {"ETag": tag, "Cache-Control": "no-cache", "Vary": "Accept-Encoding"}
        from .webfiles import answer_tag, etag_matches, takes_gzip
        big = len(body) > 32_768 and takes_gzip(accept_encoding)
        sent = (tag[:-1] + '-gz"') if big else answer_tag(tag, len(body), accept_encoding)  # (compressed here or by JsonGzip)
        if etag_matches(if_none_match, sent):
            return Response(status_code=304, headers=dict(head, ETag=sent))
        if big:
            if enc[2] is None:                       # (compressed once for every tab sharing the answer)
                enc[2] = gzip.compress(body, 1, mtime=0)
            return Response(enc[2], media_type="application/json",        # (one tag per encoding: tag + "-gz")
                            headers=dict(head, **{"Content-Encoding": "gzip", "ETag": sent}))
        return Response(body, media_type="application/json", headers=head)

    from . import startinfo
    login_host = startinfo.login_node()              # a cluster's login node: the page says so once (dash.js loginBanner)
    login_note = dict(host=login_host, text=startinfo.login_warning(login_host)) if login_host else None
    jobs_answer = {}                                 # root -> (token, monotonic time, _encoded answer)

    live_seen = {}                                   # root -> (live.json mtime, its attention items)

    def _live_attention(root):
        """The Live session's open items (livesession.notify: a choice waited for, its end, a failure) for the banner
        and the browser's notification on every page; [] without a session. live.json read again only when changed."""
        p = os.path.join(root, "live.json")
        try:
            mt = os.stat(p).st_mtime_ns
        except OSError:
            return []
        hit = live_seen.get(root)
        if hit is not None and hit[0] == mt:
            return hit[1]
        try:
            with open(p, encoding="utf-8") as f:
                items = [i for i in json.load(f).get("attention") or () if isinstance(i, dict)]
        except (OSError, ValueError, AttributeError):
            return hit[1] if hit is not None else []
        live_seen[root] = (mt, items)
        return items

    @app.get("/api/project")
    @_batched
    def project_jobs(root: str = "", if_none_match: str = Header(""), accept_encoding: str = Header("")):
        """Every job: number, type, label, status, inputs, key numbers; newest last. root: another project's, which stays
        closed (a link must not change what the queue runs: /api/project/open does). With an ETag (304 when unchanged)
        and gzip (_json_etag)."""
        from .jobs import registry
        from .jobspec import key_of
        cur = _cur_root()
        if not (root or cur):                        # no project open: an answer the page shows as such (the start
            return JSONResponse(dict(root=None, jobs=[], running=[], open=False, login=bool(password), login_node=login_note))     # page), not an error in its log
        with _step("project"):
            prj = _project(root) if root else _project(cur)
        if prj is None and not root:                 # the project's folder holds no project.db (a --project with a
            return JSONResponse(dict(root=None, jobs=[], running=[], open=False, login=bool(password),    # typo, a disk
                                     login_node=login_note, missing=cur))     # not mounted): the start page says so - before,
        if prj is None:                              # the page took the 404 for a lost connection and waited for ever
            raise HTTPException(404, f"no Celeris project in {root}")
        runs = _runs(prj.root)
        live = {t["job"].name for t in runs.values() if t.get("job") and t["thread"].is_alive()}
        try:                                         # jobs whose process died: failed, not running for ever
            with _step("reap"):
                _reap(prj)
        except Exception:                            # noqa: BLE001 - the list must still load
            pass
        with _step("rows"):
            rows = _rows(prj)
        running = [k for k, t in runs.items() if t["thread"].is_alive()]
        # One answer for every tab while the catalog has not changed, for at most JOBS_SHARE_S (what else it shows - a
        # running job's progress, a summary written without a catalog change - is at most that old): each tab's poll
        # built the whole list again (24 % of the dashboard's CPU under 16 polling tabs, the largest part of it).
        token = (rows.attrs.get("snapshot"), frozenset(live), tuple(running))
        hit = jobs_answer.get(prj.root)
        if hit is not None and hit[0] == token and token[0] is not None and time.monotonic() - hit[1] < JOBS_SHARE_S:
            return _etag_answer(hit[2], if_none_match, accept_encoding)
        t_built = time.monotonic()
        reg = registry()
        with _step("finals"):
            finals = _finals(prj)
        out = []
        names = dict(zip(rows["id"].astype(int), rows["name"]))
        with _step("summaries"):
            summs = _summaries(prj.root, rows)
        try:                                         # stopped / failed movie jobs that kept micrographs / picks /
            from .scheduler import _movie_inputs      # particles: inputs like finished ones (the page's job picker
            with _step("kept"):                      # and input lists offer them too)
                kept, pending = _movie_inputs(prj, rows)
        except Exception:                            # noqa: BLE001 - the list must still load
            kept, pending = set(), {}
        try:                                         # versions of the jobs a page may still change (one query)
            ids = [int(r.id) for r in rows.itertuples() if r.status in ("queued", "waiting", "failed", "cancelled")]
            with _step("revs"):
                revs = _read_with(prj, lambda c: _access.job_revs(prj, ids, conn=c)) if ids else {}
        except Exception:                            # noqa: BLE001 - the list must still load
            revs = {}
        lane_hosts = None                            # {lane: its default nodes}, read once when a job needs it
        for r in rows.itertuples():
            summ = summs[int(r.id)]
            where = {}
            if '"lane"' in r.params or '"cluster_' in r.params:      # on a cluster lane (cluster.py)
                pp = json.loads(r.params)
                ln = (pp.get("lane") or {}).get("name") if isinstance(pp.get("lane"), dict) else None
                where = dict(lane=pp.get("cluster_lane") or ln,
                             cluster=dict(id=pp.get("cluster_id"), state=pp.get("cluster_state"),
                                          where=pp.get("cluster_where") or "", note=pp.get("cluster_note") or "",
                                          waiting=bool(pp.get("cluster_waiting")))     # (after another job of its
                             if pp.get("cluster_id") or pp.get("cluster_state") else None)     # submission: cluster._waiting)
                hs = pp.get("cluster_hosts") if pp.get("cluster_state") else None     # the nodes it may run on: as
                if hs is None and isinstance(pp.get("lane"), dict):                    # submitted, else its own choice,
                    hs = pp["lane"].get("hosts")                                       # else the lane's default
                if hs is None and ln:
                    if lane_hosts is None:
                        lane_hosts = _lane_hosts(prj)
                    hs = lane_hosts.get(ln)
                if hs:
                    where["hosts"] = list(hs)
                    if not (isinstance(pp.get("lane"), dict) and "hosts" in pp["lane"]):
                        where["hosts_default"] = True     # (the lane's default, not the job's own choice)
                if pp.get("cluster_hosts_note"):
                    where["hosts_note"] = pp["cluster_hosts_note"]
            if '"follow"' in r.params and json.loads(r.params).get("follow"):     # may start beside a running input
                where["follow"] = True
            if '"live"' in r.params and json.loads(r.params).get("live"):
                where["live_stage"] = True
            if '"live_replaced"' in r.params and r.status in ("cancelled", "failed") and \
                    json.loads(r.params).get("live_replaced"):      # the Live session stopped it for another job of
                where["replaced"] = True                            # its stage: no Resume in the queue (a duplicate)
            if '"cleared"' in r.params or '"rerun_after_clear"' in r.params:    # heavy files cleared (clearing.py)
                pp = json.loads(r.params)
                c = pp.get("cleared") or ((pp.get("rerun_after_clear") or {}).get("cleared")
                                          if not (pp.get("rerun_after_clear") or {}).get("done") else None)
                if c:
                    where["cleared"] = dict(bytes=c.get("bytes", 0), held=bool(c.get("trash")) and not c.get("deleted"))
            if '"requested_by"' in r.params:         # who asked for it (Project.new_job: the logged-in user, else the
                rb = json.loads(r.params).get("requested_by") or {}  # OS account and the front end)
                where["by"] = rb.get("name") or ""
                if rb.get("agent"):                  # made by an AI agent (audit.requester): its name, for the list
                    where["agent"] = (rb["agent"].get("name") or "agent")
                    where["agent_text"] = _audit.agent_text(rb["agent"])
            if r.status in ("queued", "waiting", "failed", "cancelled") and int(r.id) in revs:
                where["rev"] = revs[int(r.id)]       # the version a change to it must name (access.check_rev)
            if r.status == "running" and r.type in RAIL_PROGRESS:      # how far it is (the rail: dash.js keyText)
                pg = live_pick_progress(r, summ) or _rail_progress(prj.root, r, summ)
                if pg:
                    where["prog"] = pg
            if isinstance(summ, dict) and (summ.get("review") or summ.get("review_hold")):   # review.py: flagged /
                from .review import page_state as _review_state                                # held (its badge)
                rv_ = _review_state(json.loads(r.params), r.status, summ)
                if rv_:
                    where["review"] = dict(needs=rv_["needs_review"], accepted=rv_["accepted"],
                                           held=bool(rv_["held"]))
            if r.type == "Select" and '"rejected_of"' in r.params:  # the two halves of a 2D selection, told apart
                where["selection"] = "rejected"
            elif r.type == "Select" and '"classes"' in r.params:
                where["selection"] = "selected"
            out.append(dict(id=int(r.id), name=r.name, type=r.type, label=r.label, **where,
                            # a stopped / finished job's own status wins over its watcher thread, still waiting for
                            # the process to end (Stop: SIGTERM, then up to 15 s)
                            status=pending[int(r.id)] if int(r.id) in pending else
                            "running" if r.name in live and r.status in ("queued", "running") else r.status,
                            final=int(r.id) in finals,
                            **({"kept": True} if int(r.id) in kept else {}),
                            final_note=finals.get(int(r.id), {}).get("note", ""),
                            inputs=[names.get(int(i), f"{int(i):03d}") for i in json.loads(r.inputs)],
                            created=float(r.created), updated=float(r.updated),
                            key=key_of(r.type, summ, reg), summary=_small(summ)))
        # plain JSON values already (catalog rows, json.load): FastAPI's encoder walk took ~8 ms of every call
        _note_step("build", time.monotonic() - t_built)
        enc = _encoded(dict(root=prj.root, jobs=out, running=running, catalog=_catalog_note(prj.root),
                            login=bool(password), login_node=login_note, live_attention=_live_attention(prj.root)))
        jobs_answer[prj.root] = (token, t_built, enc)
        return _etag_answer(enc, if_none_match, accept_encoding)

    listing_cache, listing_lock = collections.OrderedDict(), threading.Lock()
    LIST_SKIP = ("particles", "picks", "rejected", "session", "staging", "movies", "live", ".index")
    LIST_EXT = (".png", ".gif", ".mp4", ".mrc", ".mrcs", ".star", ".cs", ".csg", ".json", ".xml", ".csv", ".md", ".cif", ".pdb", ".cxc", ".defattr")

    def _listing(prj, j, active: bool, stamp=None):
        """(files, movie_files, names in the job folder) of a job folder. The walk and a stat per file took 0.05 -
        0.17 s on a Windows drive (9p): kept per folder with the mtime of every folder walked, and walked again only
        when one of them changed (a file added, removed or replaced) or the catalog row changed (`stamp`: its status
        and `updated`). An active job's folder is also walked again LISTING_ACTIVE_S after its last walk, for the
        sizes and times of files written in place (a figure is saved by temp + replace: its folder's time moves, and
        it is listed at the next poll). Before, an active job's folder was walked at every poll of its page."""
        key = (prj.root, j.path)
        with listing_lock:
            hit = listing_cache.get(key)
        if hit is not None and hit[2] == stamp and (not active or time.monotonic() - hit[3] < LISTING_ACTIVE_S):
            try:                                     # (hit[4]: every folder's time was older than LISTING_SETTLE_S at
                if hit[4] and all(os.stat(d).st_mtime_ns == m for d, m in hit[0]):     # the walk - a file made in the
                    return hit[1]                    # same tick of the file system's clock after it was listed would
            except OSError:                          # not move the time)
                pass
        dirs, files, top, seen = [], [], [], {}
        walked = time.time()

        def mtime(d):
            try:
                return os.stat(d).st_mtime_ns
            except OSError:
                return None
        # A folder's time is read BEFORE its entries are listed (the top one here, each sub-folder when its parent
        # yields it): read after, a file made between the listing and the stat was missing from the list while the
        # kept time already included it, and the next polls trusted that list.
        seen[j.path] = mtime(j.path)
        for dp, dn, fn in os.walk(j.path):
            if seen.get(dp) is None:
                continue
            dirs.append((dp, seen[dp]))
            if dp == j.path:
                top = list(fn)
            dn[:] = sorted(d for d in dn if d not in LIST_SKIP)
            for d_ in dn:
                seen[os.path.join(dp, d_)] = mtime(os.path.join(dp, d_))
            for f in sorted(fn):
                if f.endswith(LIST_EXT) and f not in ("job.json", "summary.json"):
                    full = os.path.join(dp, f)
                    try:
                        stt = os.stat(full)
                    except OSError:                  # removed meanwhile
                        continue
                    files.append(dict(path=prj.rel(full), size=stt.st_size, mtime=stt.st_mtime))
        movies = os.path.join(j.path, "figures", "movies")
        movie_files = []
        if os.path.isdir(movies):
            try:
                dirs.append((movies, os.stat(movies).st_mtime_ns))       # (before its listing, as above)
                movie_files = sorted(prj.rel(os.path.join(movies, f)) for f in os.listdir(movies)
                                     if f.endswith(".png") and ".light." not in f)
            except OSError:
                pass
        out = (files, movie_files, set(top))
        with listing_lock:
            listing_cache[key] = (dirs, out, stamp, time.monotonic(),
                                  all(walked - m / 1e9 > LISTING_SETTLE_S for _d, m in dirs))
            listing_cache.move_to_end(key)
            while len(listing_cache) > 256:
                listing_cache.popitem(last=False)
        return out

    finals_cache = {}

    def _finals(prj) -> dict:
        """prj.final_marks(), read again only when final.json changed."""
        p = os.path.join(prj.root, "final.json")
        try:
            m = os.stat(p).st_mtime_ns
        except OSError:
            return {}
        hit = finals_cache.get(prj.root)
        if hit is None or hit[0] != m:
            hit = (m, prj.final_marks())
            finals_cache[prj.root] = hit
        return hit[1]

    @app.get("/api/project/job")
    def project_job(job: str):
        """One job: parameters, full summary, lineage, dependents, its files (figures shown, maps listed). From one
        read of the catalog (it was ~1.3 s on a Windows drive: a catalog query per lookup - the job, each ancestor of
        the lineage, the dependents), the summaries' cache (_summaries) and the folder listing's (_listing)."""
        prj = _prj()
        cp = _view(prj)
        rows = cp.rows
        j = cp.job(job)
        active = j.status in SUMM_ACTIVE
        row = rows[rows["id"] == j.id]
        stamp = (j.status, float(row["updated"].iloc[0])) if len(row) else None
        files, movie_files, top = _listing(prj, j, active, stamp)
        run = _runs(prj.root).get(j.name)
        from .cluster import cluster_log
        clog = cluster_log(j)
        summ = cp.summary_of(j)                      # _summaries: read again when the row changed, or while active
        deps, deps_as = [], {}
        from .jobinputs import names_job, reference_keys
        for r in rows.itertuples():
            if j.id in json.loads(r.inputs):
                deps.append(r.name)
                # the dependent's settings that name this job ({key: classes}): the page labels its role (connections)
                try:
                    dp = json.loads(r.params) if isinstance(r.params, str) else (r.params or {})
                except ValueError:
                    dp = {}
                refs = reference_keys(r.type)        # (only parameters that are references: not every number)
                deps_as[r.name] = {k: c for k, v in dp.items() if k in refs and (c := names_job(v, j.id))}
        from .figjson import _clean                  # summaries may hold NaN (FSC past the half maps): JSON null
        try:                                         # what this job holds (an imported map without halves: no halves)
            from .jobinputs import holds as _holds
            held = sorted(_holds(cp, j))
        except Exception:                            # noqa: BLE001 - the page falls back to the type's
            held = None
        try:                                         # the settings as the job's version reads them (the edit / copy
            from .scheduler import effective_settings     # forms: settings added since keep the job's values)
            eff = effective_settings(cp, j)           # (cp: the page's one catalog read, no connection of its own)
        except Exception:                            # noqa: BLE001 - the form falls back to the stored parameters
            eff = None
        try:                                         # the inputs as the user chose them where params keep another job
            from .jobs import registry as _reg        # (jobspec.input_refs: a CtfRefine's particle job, a TomoExtract's
            from .jobspec import input_refs, make_inputs     # Select): the copy / edit forms start from them
            sp = _reg().get(j.type)
            cls = any((j.params or {}).get(k) not in (None, "", 0, [], ()) for k in ("cls", "classes", "reference_class"))
            refs = {} if sp is None or j.type == "InitialModel" or cls else {   # (InitialModel: dash.js's own rule;
                i.name: v for i, v in zip(make_inputs(sp), input_refs(sp, j.params))     # a class number counts in
                if v != j.params.get(i.name)}                                            # the job behind: "10:2")
        except Exception:                            # noqa: BLE001 - the form falls back to the stored parameters
            refs = {}
        from .scheduler import job_status
        return _clean(dict(id=j.id, name=j.name, type=j.type, status=job_status(j), params=j.params, settings=eff,
                    input_refs=refs, summary=summ, holds=held,
                    lineage=cp.lineage(j), dependents=deps, dependents_as=deps_as, files=files,
                    paths=dict(job=j.path, data=j.data_path),
                    movie_figures=len(movie_files), movie_files=movie_files, final=j.id in _finals(prj),
                    log=prj.rel(j.log_path) if os.path.basename(j.log_path) in top else None,
                    cluster_log=prj.rel(clog) if os.path.basename(clog) in top else None,
                    error=run["error"] if run else _cluster_error(j, summ), now=time.time(),
                    progress=live_pick_progress(j, summ) or _progress_of(j),
                    run_note=_run_note(prj, j), edit_rev=_edit_rev(prj, j), imported=_imported_of(prj, j, stamp), review=_review_of(prj, j, summ),
                    unavailable=_unavailable(j), last_iteration=_last_iteration(prj, j)))

    def _last_iteration(prj, j):
        """A stopped or failed job's last kept iteration (lastiter.py): the page's note and its classes / maps; None
        for other jobs. A few stats: no file is read but record.json."""
        if j.status in SUMM_ACTIVE or j.status == "finished":
            return None
        try:
            from . import lastiter
            return lastiter.page(prj, j)
        except Exception:                            # noqa: BLE001 - the page shows without it
            return None

    @app.get("/api/project/jobstate")
    def project_jobstate(job: str):
        """What a running job's page asks every few seconds (dash.js: the run strip): its status, the server's time,
        its progress and its figures (path and time, newest first) - not the whole job (parameters, summary, lineage,
        dependents, settings, file list: /api/project/job), which the page reads again when the status changes."""
        prj = _prj()
        cp = _view(prj)
        rows = cp.rows
        j = cp.job(job)
        row = rows[rows["id"] == j.id]
        stamp = (j.status, float(row["updated"].iloc[0])) if len(row) else None
        files, movie_files, _top = _listing(prj, j, j.status in SUMM_ACTIVE, stamp)
        summ = cp.summary_of(j)
        figs = sorted((dict(path=f["path"], mtime=f["mtime"]) for f in files
                       if f["path"].endswith(".png") and not f["path"].endswith((".light.png", ".dark.png"))),
                      key=lambda f: -f["mtime"])
        from .figjson import _clean
        from .scheduler import job_status
        return _clean(dict(name=j.name, status=job_status(j), now=time.time(), figures=figs,
                           movie=movie_files[-1] if movie_files else None,
                           progress=live_pick_progress(j, summ) or _progress_of(j)))

    def _unavailable(j):
        """A job of a type this version does not have (made by an older one): the page's note, else None."""
        from .project import UNAVAILABLE_NOTE, type_available
        return None if type_available(j.type) else UNAVAILABLE_NOTE

    def _run_note(prj, j):
        """A running row of another host whose heartbeat is stale: "no heartbeat since <time> on <host>" (runstate.note;
        still running for every guard), else ""."""
        try:
            from . import runstate
            return runstate.note(prj, j)
        except Exception:                            # noqa: BLE001 - the page goes without it
            return ""

    def _review_of(prj, j, summ):
        """The job page's review state (review.page_state: reasons in summ["review"]); the project's gate read only
        for a job that is flagged or held (project.json, one small file)."""
        from . import review as _rv
        st_ = _rv.page_state(j.params, j.status, summ)
        if st_ is not None:
            st_["project_gate"] = _rv.project_gate(prj)
        return st_

    def _imported_of(prj, j, stamp):
        """What an import did (importinfo.py) for an import's job and the stand-ins it made; None for other jobs."""
        from . import importinfo
        if not importinfo.wants(j):
            return None
        try:
            return importinfo.of(prj, j, stamp)
        except Exception:                            # noqa: BLE001 - the page draws without it
            return None

    def _edit_rev(prj, j):
        """The job's version (access.job_rev) for a page that may change it: sent back as `rev` with the change."""
        try:
            return _read_with(prj, lambda c: _access.job_rev(prj, j.id, conn=c))["rev"]
        except Exception:                            # noqa: BLE001 - the page loads without it
            return None

    def _guard_change(prj, ref):
        """A change of a job's settings by a project user: another user's edit lease of the job refuses it, and on a
        stopped / failed job (run again in place: its last run goes to the Trash) it needs the right to remove."""
        j = prj.job(ref)
        _access.check_lease(prj, j)
        if j.status in ("failed", "cancelled"):
            _access.require("remove", "run a stopped job again in place (its last run goes to the Trash)")

    def _check_rev(prj, body):
        """A change naming the version its page saw (`rev`): refused (409) when another user changed the job since."""
        if body.get("rev") not in (None, "") and body.get("job") not in (None, ""):
            _access.check_rev(prj, body["job"], body["rev"])

    def _cluster_error(j, summ):
        """Why a job on a cluster failed, when its summary.json lost it (the node wrote the job's summary after this
        machine had marked it failed): its cluster_error parameter, which only this machine writes."""
        if j.status in ("failed", "cancelled") and not (summ or {}).get("error"):
            return (j.params or {}).get("cluster_error") or None
        return None

    def _progress_of(j):
        """A running job's progress.json (progress.py: stages, the loop it is in, the time left), else None."""
        if j.status != "running":
            return None
        try:
            with open(os.path.join(j.path, "progress.json"), encoding="utf-8") as f:
                return json.load(f)
        except (OSError, ValueError):
            return None

    @app.get("/api/project/log")
    def project_log(job: str, offset: int = 0, tail: int = 0):
        """The job's run log from byte `offset` on (the page polls it while the job runs). tail > 0: its last `tail`
        bytes instead, from the start of a line - a page that shows the last line or the last few hundred asks for
        that on its first call, not for a log of several MB (offset=0 is the whole log: the Run log tab)."""
        prj = _prj()
        j = _job(prj, job)
        if not os.path.exists(j.log_path):
            return dict(text="", offset=0, status=j.status)
        from .filesend import open_checked
        with open_checked(prj.root, j.log_path) as fh:       # (through its links, checked on what it opened: filesend)
            size = fh.seek(0, 2)
            start = max(0, size - tail) if tail > 0 else offset if 0 <= offset <= size else max(0, size - 200_000)
            cut_line = tail > 0 and start > 0
            lead = min(start, 4) if cut_line else 0          # (the bytes before: is `start` the start of a line, of a
            fh.seek(start - lead)                            # character?)
            data = fh.read(size - start + lead)     # (to `size` only: lines written meanwhile come in the next poll, not twice)
            if cut_line:
                pre, data = data[:lead], data[lead:]
                cut = 0 if pre.endswith(b"\n") else data.find(b"\n") + 1     # inside a line: from the next one
                if not pre.endswith(b"\n") and (not cut or cut == len(data)):   # the last line is longer than the
                    cut = 0                          # tail: its end, from a whole character - the tail starts inside
                    while data and 0x80 <= data[0] < 0xC0 and pre and len(pre) > lead - 3:     # a UTF-8 sequence: from
                        data, pre, start = pre[-1:] + data, pre[:-1], start - 1                 # that character's start
                data, start = data[cut:], start + cut
            if j.status == "running" and data.endswith(b"\r"):          # (half of a Windows line end: with its other half)
                data = data[:-1]
            return dict(text=data.decode(errors="replace").replace("\r\n", "\n"), offset=start + len(data), status=j.status)

    @app.get("/api/project/file")
    def project_file(path: str, download: bool = False, name: str = "", revision: str = ""):
        """A file of the project (figures are shown in the page; others download), streamed from disk, always with its
        own name (Content-Disposition: a download was saved as "file", the endpoint's name); download: as an
        attachment; name: the name to save it as instead (the edited model's current.cif as j051_RefineModel_v012.cif;
        a plain file name with the file's own extension, else ignored)."""
        prj = _prj()
        full = _in_project(prj, path)
        from .filesend import served
        real = served(prj.root, full)               # (opened by its resolved path: a link changed since is not followed)
        mt = {".png": "image/png", ".gif": "image/gif", ".mp4": "video/mp4", ".svg": "image/svg+xml", ".md": "text/markdown",
              ".csv": "text/csv", ".json": "application/json"}.get(os.path.splitext(full)[1], "application/octet-stream")
        own = os.path.basename(full)
        if name and re.fullmatch(r"[A-Za-z0-9._ -]{1,120}", name) and os.path.splitext(name)[1].lower() == os.path.splitext(own)[1].lower():
            own = name
        options = dict(media_type=mt, filename=own, headers={"Cache-Control": "no-cache"},
                       content_disposition_type="attachment" if download else "inline")
        if os.path.basename(os.path.dirname(full)) == "model_edit" and os.path.basename(full) in ("current.cif", "current.pdb"):
            return EditedModelResponse(real, revision=revision, written=full, root=prj.root, **options)
        return SnapshotFileResponse(real, root=prj.root, **options)

    types_cache = {}

    @app.get("/api/project/jobtypes")
    def project_jobtypes(if_none_match: str = Header(""), accept_encoding: str = Header("")):
        """Every particle job type (jobs.registry()): title, inputs with the job types they accept, settings with
        their kinds, defaults and help (from the settings dataclasses) - the New job form is built from this. Made once
        per process (0.1 - 0.17 s and 900 kB on every page load before), with an ETag and gzip (_json_etag)."""
        return _json_etag(_jobtypes(), if_none_match, accept_encoding)

    def _jobtypes():
        hit = types_cache.get("types")
        if hit is None:
            from .jobs import registry
            from .jobspec import describe
            from .moviejobs import movie_registry
            from .uimeta import annotate        # + plain names, groups, labels, basic / advanced (uimeta.py)
            from fastapi.encoders import jsonable_encoder
            hit = types_cache["types"] = jsonable_encoder(
                annotate([describe(sp) for sp in [*movie_registry().values(), *registry().values()]]))
        return hit

    def _warm_types():                               # the first call imports every job's module (seconds): at start
        try:
            _jobtypes()
        except Exception:                            # noqa: BLE001 - the page asks again
            pass

    threading.Thread(target=_warm_types, daemon=True, name="warm-jobtypes").start()

    made_by_request = {}                             # (root, request_id) -> (time.monotonic(), answer)

    def _new_key(kw):
        """The task key of a /api/project/new: its request_id (the form's, kept until the job is made: a retry or a
        second click joins the making, or gets the job made), else the whole request."""
        b = kw.get("body") or {}
        rid = str(b.get("request_id") or "")
        return ("rid", _cur_root(), rid) if rid else json.dumps(b, sort_keys=True, default=str)

    def _made_before(prj, rid: str):
        """The answer for a request_id whose job was made already (this process remembers it for a day; after a restart
        the catalog's params `request_id`: every job it made - one job per class makes several, all with it - as jobs,
        the first as job; a job taken back to the Trash is not one), else None."""
        hit = made_by_request.get((prj.root, rid))
        if hit is not None:
            return dict(hit[1], again=True)
        try:
            with prj._db() as c:
                rs = c.execute("SELECT name, status FROM jobs WHERE json_extract(params, '$.request_id') = ? "
                               "AND status != 'deleted' ORDER BY id", (rid,)).fetchall()
        except Exception:                            # noqa: BLE001 - not known: made now
            return None
        if not rs:
            return None
        return dict(job=rs[0][0], status=rs[0][1], again=True, **({"jobs": [r[0] for r in rs]} if len(rs) > 1 else {}))

    @app.post("/api/project/new")
    @webtasks.endpoint(what="making the job", changes=True, key=_new_key, scope=_scope)
    def project_new(body: dict = Body(...)):
        """Make and run a job of any registered type: {type, inputs: {name: job}, settings: {...}, label, request_id, each}
        (each: one job per reference of the input given several - jobeach.py - answered as jobs: [names]).
        Runs as a task (webtasks.py: the page polls after 1 s and shows the step). request_id (the form's, one per job it
        makes): the same request again - a retry after a lost answer, a second click - never makes a second job; it
        joins the making or answers the job made (again: true)."""
        from .jobs import registry
        from .moviejobs import movie_registry
        spec = registry().get(body.get("type")) or movie_registry().get(body.get("type"))
        if spec is None:
            raise HTTPException(400, f"unknown job type {body.get('type')!r}")
        prj = _prj()
        rid = str(body.get("request_id") or "")[:64]
        if rid:
            again = _made_before(prj, rid)
            if again is not None:
                return again
        from . import jobgraph
        taken = None                                    # a draft of the Jobs graph (its form): taken first, so it makes one
        if body.get("graph_draft"):                     # job (Run, a second form); put back when the job is refused
            with _bad_request(KeyError):
                taken = jobgraph.drop_draft(prj, str(body["graph_draft"]))
        return _project_new(prj, spec, body, rid, taken)

    def _project_new(prj, spec, body, rid, taken=None):
        from .livesession import queue_user_job, running_live_extract
        from . import jobgraph
        with _bad_request(ValueError, TypeError, KeyError, LookupError), \
                jobgraph.put_back_if_refused(prj, taken):
            from .scheduler import gpu_options
            more = dict(gpu_options(body.get("gpu_share")),
                        **({"follow": bool(body["follow"])} if "follow" in body else {}))
            if rid:
                more["request_id"] = rid
            from . import audit
            each = []
            from .livesession import form_stage
            with form_stage(prj, body.get("live_stage"), new=True) as assign, audit.making(preset=body.get("preset") or None):
                from .jobinputs import _truthy
                from .jobs import poses_carried
                carried_ = jobgraph.carries_found_poses(prj, taken, body.get("inputs") or {})
                if _truthy(body.get("each", False)):    # one job per class ticked (jobeach.py), all or none
                    if body.get("live_stage"):
                        raise ValueError("Choose one job for the live stage.")
                    from .jobeach import queue_each
                    with poses_carried(carried_):
                        each = queue_each(prj, spec.type, body.get("inputs") or {}, body.get("settings") or {},
                                          body.get("label") or "", lane=body.get("lane") or None,
                                          params=more or None)
                    j = each[0]
                else:
                    with poses_carried(carried_):
                        j = queue_user_job(prj, spec.type, body.get("inputs") or {}, body.get("settings") or {},
                                           body.get("label") or "", lane=body.get("lane") or None,
                                           params=more or None)
                assign(j)
        j = prj.job(j.id)                        # (assign may have renamed it: a Live extraction binned, its label too)
        answer = dict(job=j.name, status=j.status, **({"jobs": [x.name for x in each]} if each else {}))
        if spec.type == "Class2D" and any(running_live_extract(prj, x.params) for x in each or [j]):
            answer["live_extract"] = True  # no second assignment from the Live page, including for a regular job
        if rid:
            now = time.monotonic()
            for k in [k for k, v in made_by_request.items() if now - v[0] > 86400]:
                made_by_request.pop(k, None)
            made_by_request[(prj.root, rid)] = (now, answer)
        if "preset" in body:                            # the form's preset (or none): remembered for the next form
            from .jobpresets import set_last_used
            try:
                set_last_used(spec.type, body.get("preset") or None)
            except OSError:
                pass
        _kick()
        return answer

    # ---------------------------------------------------------------- references (citations.py)
    @app.get("/api/citations")
    def citations_list(type: str = ""):                 # noqa: A002 - the job type, as the other endpoints
        """The references Celeris builds on (all, or those of one job type: each with `when`, the setting that brings
        it in)."""
        from . import citations as cit
        with _bad_request(ValueError):
            return dict(type=type, refs=cit.citations(type or None))

    @app.get("/api/project/citations")
    def project_citations(job: str):
        """The references a job's type rests on (web/cite.js: the job page's References tab), each with `when` (the
        setting that brings it in, "" for those the type always uses) and `used`: whether this job's settings did."""
        from . import citations as cit
        from .report import _with_defaults
        j = _view(_prj()).job(job)
        try:
            refs = cit.citations(j.type)
        except ValueError:                              # a type without an entry in citations.JOB_REFS
            return dict(type=j.type, refs=[])
        used = set(cit.keys_for(j.type, _with_defaults(j)))
        return dict(type=j.type, refs=[dict(r, used=r["key"] in used) for r in refs])

    # ---------------------------------------------------------------- settings presets (jobpresets.py)
    @app.get("/api/project/presets")
    def project_presets(type: str):                     # noqa: A002 - the job type, as the other endpoints
        """The presets of a job type (built-in, the user's, the open project's; each checked against the current
        settings) and the last one used for it."""
        from .jobpresets import current, last_used, load
        prj = _maybe_prj()
        old = last_used(type)                           # a retired name: its replacement (jobpresets.RETIRED)
        last = current(type, old, prj)
        return dict(presets=load(type, prj), last=last, **({"last_was": old} if old and last != old else {}))

    @app.post("/api/project/presets/values")
    def project_preset_values(body: dict = Body(...)):
        """{type, name, scope, inputs, settings}: the preset's settings for this form (completed from the inputs where
        it needs them: Extract's box in pixels), the settings it asks to look at, notes and what it could not use.
        scope: the card chosen when a user and a project preset share the name."""
        from .jobpresets import get, resolve
        prj = _maybe_prj()
        with _bad_request(ValueError, KeyError, LookupError):
            return resolve(get(body.get("type", ""), body.get("name", ""), prj, scope=body.get("scope") or None),
                           prj, body.get("inputs") or {},
                           body.get("settings") or {})

    @app.post("/api/project/presets/save")
    def project_preset_save(body: dict = Body(...)):
        """{type, name, settings (the form's), description, scope user | project, old_name}: the settings that differ
        from the defaults saved as the user's preset (settings naming jobs are left out, listed in `left_out`)."""
        from .jobpresets import non_default, save
        prj = _prj() if body.get("scope") == "project" else None
        if body.get("scope") != "project":           # the OS account's own presets (every project): an owner's
            _access.require("dashboard", "change the account's presets (scope user)")
        with _bad_request(ValueError, KeyError, OSError):
            vals, dropped = non_default(body.get("type", ""), body.get("settings") or {})
            if body.get("values") is not None:          # exact values (a rename keeps the preset's own)
                vals = body["values"]
            p = save(body.get("type", ""), body.get("name", ""), vals, body.get("description", ""),
                     scope=body.get("scope") or "user", project=prj, old_name=body.get("old_name") or None,
                     ask=body.get("ask") or (), special=body.get("special") or None)
        return dict(preset=p, left_out=dropped)

    @app.post("/api/project/presets/delete")
    def project_preset_delete(body: dict = Body(...)):
        """{type, name, scope}: remove one of the user's (or the project's) presets."""
        from .jobpresets import delete
        prj = _prj() if body.get("scope") == "project" else None
        if body.get("scope") != "project":           # the OS account's own presets (every project): an owner's
            _access.require("dashboard", "change the account's presets (scope user)")
        with _bad_request(ValueError, OSError):
            delete(body.get("type", ""), body.get("name", ""), body.get("scope") or "user", prj)
        return dict(ok=True)
    return _check_rev, _guard_change, finals_cache, jobs_answer, listing_cache, listing_lock
