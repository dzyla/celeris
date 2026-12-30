# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the care of what it serves - the catalog's claim kept, its checks, backup and repair routes, the record of
the served projects for a restart; and the update's hooks (quiet, busy, drain, release), the site configuration's
report and what a restart leaves to say. Moved from webapp.create.
"""
from __future__ import annotations

import json
import os
import time

from . import pathmap, webapp_start

__all__ = ('add_catalog_care', 'add_updates')


def add_catalog_care(ctx):
    """The catalog's care and its routes (create's closures before the move), at their old place in create."""
    from fastapi.responses import JSONResponse
    from fastapi import Body, HTTPException
    app, _background, cat_conns, cat_lock = ctx.app, ctx._background, ctx.cat_conns, ctx.cat_lock
    end_loops, _has_work_to_keep, host = ctx.end_loops, ctx._has_work_to_keep, ctx.host
    migrate_legacy, owner_url, _prj, prj_cache = ctx.migrate_legacy, ctx.owner_url, ctx._prj, ctx.prj_cache
    prj_lock, project_dir, _serve, served = ctx.prj_lock, ctx.project_dir, ctx._serve, ctx.served
    served_file, served_host, _served_roots = ctx.served_file, ctx.served_host, ctx._served_roots
    serving, st, start_live, start_roots = ctx.serving, ctx.st, ctx.start_live, ctx.start_roots
    _sweep_served, switch_lock, view_only = ctx._sweep_served, ctx.switch_lock, ctx.view_only

    # ------------------------------------------------------------------ the catalog's file (catalogdb.py)
    cat_note = {}                                # root -> (monotonic time, note)

    def _catalog_note(root):
        """What the page's banner needs about the catalog (None when all is well): damage record, why this dashboard may
        not write it, a WAL catalog waiting to leave WAL. Looked at every 5 s at most (the list's poll carries it)."""
        from . import catalogdb
        now = time.monotonic()
        hit = cat_note.get(root)
        if hit is not None and now - hit[0] < 5.0:
            return hit[1]
        d = catalogdb.damaged(root)
        why = catalogdb.write_refusal(root)
        note = None
        if d or why:
            note = dict(damaged=dict(reason=d.get("reason"), time=d.get("time"), how=d.get("how")) if d else None,
                        refusal=why, repairable=bool(d))
        cat_note[root] = (now, note)
        return note
    ctx._catalog_note = _catalog_note

    def _catalog_url():
        if owner_url:
            return owner_url
        port = os.environ.get(webapp_start.PORT_ENV)
        return f"http://{host}:{port}/project" if port else ""
    ctx._catalog_url = _catalog_url

    def _catalog_care():
        """The served projects' catalogs: this dashboard recorded as their writer (network file systems), each backed up
        every catalogdb.BACKUP_EVERY_S when it changed, its backup copy given a full integrity_check hourly; projects
        nobody asks about and with nothing to run leave (_sweep_served); this port's record of the served projects with
        work kept (`served_file`: what a start after --replace or a crash brings back)."""
        from . import catalogdb
        while not end_loops.wait(catalogdb.OWNER_BEAT_S):
            try:
                _sweep_served()
            except Exception as e:                # noqa: BLE001 - the loop must keep running
                st._log(f"[projects] {type(e).__name__}: {e}")
            for root in _served_roots():
                try:
                    with switch_lock:                # (a close meanwhile: never a claim left on a project not served)
                        if root not in serving or not os.path.isfile(os.path.join(root, "project.db")):
                            continue
                        catalogdb.hold(root, _catalog_url(), local=served)
                    if not catalogdb.write_refusal(root):
                        catalogdb.care(root, log=st._log)
                except Exception as e:            # noqa: BLE001 - the loop must keep running
                    st._log(f"[catalog] {type(e).__name__}: {e}")
            _record_served()
        _record_served(clean=True)
        for root in _served_roots():
            try:
                catalogdb.release(root)
            except Exception:                     # noqa: BLE001
                pass

    served_noted = [None]

    def _record_served(clean: bool = False):
        """This host and port's record of served projects with pending or running jobs, a running Live session, or a
        running tutorial worker. A start on this port brings them back only after an unclean end of this process (a crash)
        or when that start replaced it (--replace: webapp.REPLACED); clean: the loops ended in order (Ctrl+C, a stop) -
        marked so, a later start does not serve them again by itself (an update's restart carries its own state)."""
        if not served_file or view_only:
            return
        try:
            keep = [r for r in _served_roots() if _has_work_to_keep(r)]
        except Exception:                         # noqa: BLE001 - kept as it was
            return
        if keep == served_noted[0] and not clean:
            return
        try:
            os.makedirs(os.path.dirname(served_file), exist_ok=True)
            tmp = f"{served_file}.tmp{os.getpid()}"
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(dict(host=served_host, projects=keep, pid=os.getpid(), time=time.time(), clean=bool(clean)),
                          fh, indent=1)
            pathmap.replace(tmp, served_file)
            served_noted[0] = keep
        except OSError:
            pass

    if not view_only and not migrate_legacy:
        _background(_catalog_care, "catalog-care")
    for r in start_roots:                        # the start's projects: claimed as any open, or not opened; one
        if r != (start_roots[-1] if project_dir else None) and not view_only:     # brought back only with work
            try:                                 # (the command line's project, or a restart's open one, always)
                if not _has_work_to_keep(r) and r not in start_live:
                    continue
            except Exception:                    # noqa: BLE001 - not known: not brought back
                continue
        st_ = _serve(r, recent=True)
        if st_ != "ok":
            print(f"The project {r} was not opened: "
                  + ("another dashboard on this computer serves it" if st_ == "taken" else st_)
                  + ". Open a project on the page.", flush=True)
            continue
        if not served and not view_only:
            try:
                from . import catalogdb
                catalogdb.hold(r, _catalog_url(), local=served)
            except Exception:                    # noqa: BLE001
                pass
    if migrate_legacy:
        _record_served()
        _background(_catalog_care, "catalog-care")

    @app.get("/api/project/catalog")
    def catalog_state():
        """The catalog file's state (catalogdb.status): journal mode, damage, refusal, owner, backups, last repair."""
        from . import catalogdb
        prj = _prj()
        return JSONResponse(json.loads(json.dumps(dict(catalogdb.status(prj.root), mode=catalogdb.journal_mode(
            prj.db_path)), default=str)))

    @app.post("/api/project/catalog/check")
    def catalog_check(body: dict = Body(default={})):
        """quick_check (full: integrity_check) of the request's project's catalog; a damaged one is recorded."""
        from . import catalogdb
        prj = _prj()
        full = bool((body or {}).get("full"))
        probs = catalogdb.check(prj.db_path, full=full)
        if probs:
            catalogdb.mark_damaged(prj.root, probs, "integrity_check" if full else "quick_check")
        cat_note.pop(prj.root, None)
        return dict(ok=not probs, problems=probs[:20])

    @app.post("/api/project/catalog/backup")
    def catalog_backup():
        from . import catalogdb
        prj = _prj()
        p = catalogdb.backup(prj.root, log=st._log)
        if p is None:
            raise HTTPException(409, "no backup made: the catalog is damaged, or another backup is running")
        return dict(path=prj.rel(p))

    @app.post("/api/project/catalog/repair")
    def catalog_repair(body: dict = Body(default={})):
        """Repair the request's project's damaged catalog (catalogdb.repair): the queue and the live session paused, this
        dashboard's catalog reader closed, other processes of this machine given `wait_s` to close the file (force:
        go on), the damaged files copied aside. Returns the repair's record."""
        from . import catalogdb
        prj = _prj()
        b = body or {}
        try:
            release = ctx._update_quiet()
        except TimeoutError as e:
            raise HTTPException(409, str(e))
        try:
            with cat_lock:
                ents = list(cat_conns.values())
            for ent in ents:                      # (this dashboard's own reader must not hold the old file)
                with ent[1]:
                    if ent[0] is not None:
                        try:
                            ent[0].close()
                        except Exception:         # noqa: BLE001
                            pass
                        ent[0] = ent[4] = None
            try:
                rep = catalogdb.repair(prj.root, log=st._log, wait_s=float(b.get("wait_s") or 30.0),
                                       force=bool(b.get("force")))
            except catalogdb.CatalogBusy as e:
                raise HTTPException(409, str(e))
            except (RuntimeError, FileNotFoundError, OSError) as e:
                raise HTTPException(500, f"{type(e).__name__}: {e}")
            with prj_lock:
                prj_cache.pop(prj.root, None)
            cat_note.pop(prj.root, None)
            return JSONResponse(json.loads(json.dumps(rep, default=str)))
        finally:
            release()


def add_updates(ctx):
    """The update's hooks, the site configuration's report, and the notes after a restart."""
    from . import selfupdate
    app, changing, draining, _has_work_to_keep = ctx.app, ctx.changing, ctx.draining, ctx._has_work_to_keep
    host, _leave, live_pass, password, port = ctx.host, ctx._leave, ctx.live_pass, ctx.password, ctx.port
    proj_state, _project, queue_pass, restarted = ctx.proj_state, ctx._project, ctx.queue_pass, ctx.restarted
    served, _served_roots, serving, st, wake = ctx.served, ctx._served_roots, ctx.serving, ctx.st, ctx.wake
    workdir = ctx.workdir

    # ------------------------------------------------------------------ a newer version (selfupdate.py, web/update.js)
    def _update_quiet():
        """The queue and the live session stop between passes, so no job starts on half-replaced code and none is caught by the
        restart between being marked running and getting its process. Returns the function that lets them go on."""
        for lk in (queue_pass, live_pass):
            if not lk.acquire(timeout=180.0):
                if lk is live_pass:
                    queue_pass.release()
                raise TimeoutError("the queue is busy (a cluster that does not answer?): try again")

        def release():
            queue_pass.release()
            live_pass.release()
            wake.set()
        return release
    ctx._update_quiet = _update_quiet

    def _update_context():
        """What stands in the way of a restart now (blocks) and what the dialog must say about what is running (notes)."""
        blocks, notes = [], []
        if st.job and not st.job.get("done"):
            blocks.append(f"The 2D {st.job['kind']} '{st.job['name']}' runs inside the dashboard's own process (the /api 2D endpoints), "
                          "and a restart would end it. Wait for it or stop it.")
        if st.session is not None and getattr(st.session, "clf", None) is not None and not blocks:
            notes.append("The 2D dataset loaded in the dashboard's memory (the /api 2D endpoints) is dropped; load it again after.")
        from . import runstate
        here, far, queued, live = [], [], 0, False
        prjs = [p for p in (_project(r) for r in reversed(_served_roots())) if p is not None]
        many = len(prjs) > 1
        for prj in prjs:                         # (every served project's)
            rows = prj.jobs()
            for r in rows[rows["status"] == "running"].itertuples():
                j = prj.job(int(r.id))
                name = f"{os.path.basename(prj.root)}/{j.name}" if many else j.name
                if j.params.get("run_device") == "cluster":
                    far.append(name)
                elif runstate.holds_update(prj, j):      # (the weaker question: a stale heartbeat on another host
                    here.append(name)                    # does not count - runstate.py)
            queued += int((rows["status"] == "queued").sum())
            try:
                with open(os.path.join(prj.root, "live.json"), encoding="utf-8") as fh:
                    live = live or any(s_.get("state") == "running" for s_ in json.load(fh).get("stages", {}).values())
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        if not prjs:
            return dict(blocks=blocks, notes=notes)
        if here:
            notes.append(f"{len(here)} job{'s are' if len(here) != 1 else ' is'} running ({', '.join(here[:6])}{', ...' if len(here) > 6 else ''}). Jobs run in "
                         "processes of their own and go on through the restart, with the code they have loaded; a part of the program a job "
                         "first needs later comes from the new version. If one is hours in and that matters, wait for it.")
        if queued:
            notes.append(f"{queued} queued job{'s start' if queued != 1 else ' starts'} with the new code.")
        if far:
            notes.append(f"{len(far)} job{'s run' if len(far) != 1 else ' runs'} on a cluster ({', '.join(far[:4])}{', ...' if len(far) > 4 else ''}): they go on, and the "
                         "dashboard follows them again after the restart. A node uses its own lane's environment, so this update reaches it only if "
                         "that environment runs this same folder.")
        if live:
            notes.append("A Live session is running: it pauses for the restart and goes on by itself; its next jobs use the new code.")
        return dict(blocks=blocks, notes=notes)

    def _update_busy():
        """Why an automatic update (selfupdate.Updates.auto_tick) must wait now, in words; [] : idle. A running job reads the new
        code in its lazy imports, so any job of a served project running on this machine waits it, a job running on another machine
        that imported this same checkout (runstate.holds_update: its heartbeat or run log says which, compared by samefile - a
        path this machine does not see counts as this checkout; a row whose heartbeat is stale or that has no sign of its
        process does not count), and a cluster job whose node imported this same checkout (its started.json, the lane's
        path_map taken back; a node that did not say: as if it did);
        a pending cluster job imports whatever is on disk when it starts. A running Live session, and a request that changes
        something, wait it too."""
        from . import webtasks
        out = []
        if changing[0] > 0 or webtasks.running(changes=True) > 0:
            out.append("a request that changes something is in progress")
        prjs = [p for p in (_project(r) for r in reversed(_served_roots())) if p is not None]
        if not prjs:
            return out
        from . import cluster as _cluster
        from . import runstate
        here_root = os.path.realpath(selfupdate.package_root())
        here, far, live = [], [], False
        many = len(prjs) > 1
        for prj in prjs:                             # (every served project's)
            rows = prj.jobs()
            for r in rows[rows["status"] == "running"].itertuples():
                j = prj.job(int(r.id))
                name = f"{os.path.basename(prj.root)}/{j.name}" if many else j.name
                if j.params.get("run_device") == "cluster":
                    try:
                        roots = _cluster.node_code_roots(prj, j)
                    except Exception:                # noqa: BLE001 - not known: as if it ran this checkout
                        roots = [None]
                    if any(x is None or os.path.realpath(x) == here_root for x in roots):
                        far.append(name)
                elif runstate.holds_update(prj, j):          # (only here and in the dialog: every guard asks is_running)
                    here.append(name)
            try:
                with open(os.path.join(prj.root, "live.json"), encoding="utf-8") as fh:
                    live = live or any(s_.get("state") == "running" for s_ in json.load(fh).get("stages", {}).values())
            except (OSError, ValueError, TypeError, AttributeError):
                pass
        if here:
            out.append(f"{len(here)} job{'s' * (len(here) != 1)} running ({', '.join(here[:4])}{', ...' if len(here) > 4 else ''})")
        if far:
            out.append(f"{len(far)} cluster job{'s' * (len(far) != 1)} running from this checkout ({', '.join(far[:4])}"
                       f"{', ...' if len(far) > 4 else ''})")
        if live:
            out.append("a Live session is running")
        return out

    def _update_state():
        """What the next process must keep; the rest of the command line and environment is the same. (The served
        projects it does not carry leave in _update_release, right before the restart.)"""
        roots = _served_roots()                     # (project: the most recent - an older dashboard's state key; projects:
        keep = [r for r in roots[:-1] if _has_work_to_keep(r)]  # the others with work, brought back by the start)
        d = dict(project=roots[-1] if roots else None, projects=keep,
                 auto_select={r: serving[r].auto_select for r in roots if r in serving})
        if "jobs_per_gpu" in proj_state:
            d["jobs_per_gpu"] = proj_state["jobs_per_gpu"]
        return d

    def _update_release(state):
        """Right before the restart (selfupdate's hook "release", once the guard started): the served projects the
        state does not carry leave, their claims given back - an exec keeps this pid and start time, so their owner
        records would still name this live dashboard and every other dashboard would be refused them for ever."""
        carried = set(state.get("projects") or []) | ({state["project"]} if state.get("project") else set())
        for r in _served_roots():
            if r not in carried:
                _leave(r, "not carried over the restart (nothing of it runs or waits)")

    def _update_drain(limit=60.0) -> bool:
        """New changes are refused (503), the ones in progress finish; False (and changes accepted again) when one is
        still running after limit s - the restart then does not happen. It waited 10 s and restarted anyway, with new
        changes still coming in: a long POST (a picks reflag, an import, a purge moving files) was cut part-way."""
        from . import storage, webtasks
        draining[0] = True
        t0 = time.monotonic()

        def busy():                                 # (a change running as a task, or a storage clean-up on its thread:
            return (changing[0] > 0 or webtasks.running(changes=True) > 0    # its request answered already)
                    or storage.ops_running() > 0)
        while busy() and time.monotonic() - t0 < limit:
            time.sleep(0.1)
        if busy():
            draining[0] = False
            return False
        return True

    def _update_undrain():
        draining[0] = False

    def _update_audit(action, **details):
        """An update setting changed (selfupdate_api /setting): in the audit trail of every project this dashboard serves."""
        from . import audit
        for r0 in _served_roots():
            p0 = _project(r0)
            if p0 is not None:
                audit.record(p0, action, None, **details)

    updates = selfupdate.Updates(workdir, password=bool(password), host=host, served=served, port=port,
                                 hooks=dict(quiet=_update_quiet, context=_update_context, state=_update_state, release=_update_release,
                                            drain=_update_drain, undrain=_update_undrain, busy=_update_busy, log=st._log,
                                            audit=_update_audit))
    app.state.updates = updates                         # (tests: its hooks - the restart's drain waits for change tasks)
    from .selfupdate_api import router as update_router
    app.include_router(update_router(updates))

    @app.get("/api/project/siteconfig")
    def siteconfig_report():
        """The administrator's machine-wide configuration and each setting in effect with where it comes from
        (siteconfig.report; Compute & storage, `celeris config`). Read only; secrets show as "(set)"."""
        from . import lanes as _lanes, siteconfig
        try:
            loc = _lanes._read_user().get("local") or {}
        except Exception:                               # noqa: BLE001 - a broken lanes.yaml: shown as none
            loc = {}
        return siteconfig.report(loc)
    if served:
        updates.start()
    asked = bool(restarted and restarted.get("kind") == "restart")     # a restart asked for (Restart dashboard), not an update
    if asked:
        by = (restarted.get("requested_by") or {}).get("name") or ""
        st._log(f"[restart] restarted{' as ' + by + ' asked' if by else ' when asked'} on "
                f"{str(restarted.get('to_commit') or '')[:7] or 'the code on disk'} (it ran {str(restarted.get('from_commit') or '?')[:7]})")
    elif restarted and restarted.get("to_commit"):
        rq = restarted.get("requested_by")              # (an update asked for by a script or an agent: celeris web update)
        line = (f"[update] {'updated automatically' if restarted.get('auto') else 'updated'} from "
                f"{str(restarted.get('from_commit') or '?')[:7]} to {str(restarted['to_commit'])[:7]}"
                + (f" on request: {selfupdate.requester_text(rq)}" if rq else ""))
        st._log(line)
        if rq:                                           # (also in the terminal / log file the dashboard was started with)
            print(line, flush=True)
    for r0 in (_served_roots() if restarted and (asked or restarted.get("to_commit")) else []):
        try:                                             # the update / restart, in every served project's trail
            from . import audit
            p0 = _project(r0)
            if p0 is not None and asked:
                audit.record(p0, "dashboard.restarted", None, **{"from": restarted.get("from_commit"), "to": restarted.get("to_commit"),
                                                                 "at": restarted.get("at"), "requested_by": restarted.get("requested_by") or {},
                                                                 "files_changed": int(restarted.get("files_changed") or 0)})
            elif p0 is not None:
                audit.record(p0, "software.updated", None, **{"from": restarted.get("from_commit"),
                                                              "to": restarted.get("to_commit"), "at": restarted.get("at"),
                                                              "auto": bool(restarted.get("auto")),
                                                              **({"requested_by": restarted["requested_by"]} if restarted.get("requested_by") else {})})
        except Exception:                                # noqa: BLE001 - the dashboard starts all the same
            pass
    for r0 in (_served_roots() if restarted else []):    # (same pid: a job marked with it was caught in this process: not running any more)
        prj = _project(r0)
        if prj is not None:
            rows = prj.jobs()
            for r in rows[rows["status"] == "running"].itertuples():
                j = prj.job(int(r.id))
                if j.params.get("run_pid") == os.getpid() and j.params.get("run_device") != "cluster":
                    prj.set_status(j, "failed", dict(prj.summary_of(j), error="ended by a restart of the dashboard"))
