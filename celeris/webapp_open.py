# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard routes: opening and closing projects, the project and dashboard lists, background tasks.
Moved from webapp.create.
"""
from __future__ import annotations

import asyncio
import errno
import json
import logging
import os
import shlex
import sqlite3
import threading
import time

from .webtiming import step as _step

CATALOG_FILES = ("project.db", "project.db-wal", "project.db-shm")
_TERMINAL = "The full error is in the terminal where the dashboard runs."


def _account_of(path: str) -> str:
    """The OS account that owns a file ("" when not known: Windows, or the file cannot be looked at)."""
    try:
        uid = os.stat(path).st_uid
    except OSError:
        return ""
    try:
        import pwd
        return pwd.getpwuid(uid).pw_name
    except (ImportError, KeyError):
        return "" if os.name == "nt" else f"uid {uid}"


def _file_refusal(root: str, path: str, account: bool = False) -> str:
    """The open's refusal for a file of the project this account cannot read and write: which file (relative to the
    project) and what to do. Account names and the command to run only for the OS account running the dashboard (a
    project's users with the dashboard right open it too; they learn which file, not the machine's accounts)."""
    rel = os.path.relpath(path, root)
    what = f"the project's catalog file {rel}" if rel in CATALOG_FILES else f"the project's file {rel}"
    if not account:
        return (f"This dashboard's account cannot read and write {what}: ask the person who runs this dashboard to give "
                "that account read and write access to it, then open the project again.")
    if os.name == "nt":
        return (f"This dashboard's account cannot read and write {what}: give that account full access to the file (its "
                "Properties, Security tab) or clear its read-only attribute, then open the project again.")
    from .users import os_account
    me, who = os_account(), _account_of(path)
    if who and who != me:
        return (f"This dashboard runs as {me} and cannot read and write {what}, which belongs to the account {who}: give "
                f"the file to {me} (for example: sudo chown {me} {shlex.quote(path)}) or start the dashboard as {who}, "
                "then open the project again.")
    return (f"This dashboard runs as {me} and cannot read and write {what}: allow it (for example: chmod u+rw "
            f"{shlex.quote(path)}), then open the project again.")


def catalog_file_problem(root: str, account: bool = False) -> str:
    """Why this process cannot use the project's catalog ("" when it can): project.db and an existing -wal / -shm
    must each be readable and writable by this account - the folder's own permission says nothing about them (a
    dashboard once started under another account, or with sudo, leaves them that account's). os.access, never a
    probe that opens the file: closing any descriptor of a catalog drops this process's SQLite locks on it. A
    -wal / -shm that SQLite removed meanwhile is no problem."""
    root = os.path.abspath(root)
    for name in CATALOG_FILES:
        p = os.path.join(root, name)
        if os.path.exists(p) and not os.access(p, os.R_OK | os.W_OK) and os.path.exists(p):
            return _file_refusal(root, p, account)
    return ""


def _chain(e: BaseException) -> list:
    """e and the errors it was raised from (__cause__, or __context__ unless suppressed)."""
    out, seen = [], set()
    while e is not None and id(e) not in seen and len(out) < 8:
        seen.add(id(e))
        out.append(e)
        e = e.__cause__ or (None if e.__suppress_context__ else e.__context__)
    return out


def _inside(path, root: str) -> str:
    """path as an absolute path when it names a file inside root, else ""."""
    try:
        s = os.fspath(path)
        if not isinstance(s, str) or not s or len(s) > 4096 or "\n" in s:
            return ""
        p = os.path.abspath(s)
        return p if p.startswith(root.rstrip("/\\") + os.sep) and os.path.isfile(p) else ""
    except Exception:                                    # noqa: BLE001 - any value a frame holds: not a file name
        return ""


def _unreadable(p: str, e: ValueError) -> bool:
    """The JSON file p fails to decode as e did (cut short, or not UTF-8): the check that makes a file found in a
    traceback's frames the one the error was about. Only .json files, never a catalog file (closing a descriptor of
    project.db would drop this process's SQLite locks on it)."""
    if not p.endswith(".json") or os.path.basename(os.path.realpath(p)).startswith("project.db"):
        return False
    try:
        if os.path.getsize(p) > 64 << 20:
            return False
        with open(p, "rb") as f:
            raw = f.read()
        if isinstance(e, UnicodeDecodeError):
            raw.decode("utf-8")
        else:
            json.loads(raw.decode("utf-8"))
        return False
    except ValueError:                                   # (UnicodeDecodeError and JSONDecodeError are ValueErrors)
        return True
    except OSError:
        return False


def _decode_file(e: ValueError, root: str) -> str:
    """The project file a decode error (JSON cut short, not UTF-8) was about: a path to a .json file inside root held
    by a frame of its traceback (innermost first) that fails to decode itself; "" when none is found."""
    frames, tb = [], e.__traceback__
    while tb is not None:
        frames.append(tb.tb_frame)
        tb = tb.tb_next
    for fr in reversed(frames):
        for v in list(fr.f_locals.values()):
            p = _inside(v, root) if isinstance(v, (str, os.PathLike)) else ""
            if p and _unreadable(p, e):
                return p
    return ""


def _text(e: BaseException) -> str:
    t = f"{type(e).__name__}: {e}"
    return t if len(t) <= 400 else t[:400] + "..."


def open_failure(root: str, e: BaseException, account: bool = False) -> tuple[int, str]:
    """(status, detail) for an error an open of the project at root raised that is not a refusal of its own (an
    HTTPException): the cause in words and what the user can do - a full disk, a catalog this process may not write
    now, a damaged catalog, a catalog file this account cannot read and write (which), another project file it
    cannot read and write or that is cut short (which); otherwise the error itself. Before, all of them answered a
    bare "Internal Server Error" and the reason was only in the dashboard's terminal. account: the requester is the
    OS account running the dashboard - only it reads the error's own words (they may name the machine's other folders,
    accounts and processes); a project's users get the cause in fixed words, a file only relative to the project."""
    from . import catalogdb
    root = os.path.abspath(root)
    chain = _chain(e)
    if any(isinstance(x, OSError) and x.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1)) or
           isinstance(x, sqlite3.Error) and "disk is full" in str(x).lower() for x in chain):
        return 503, ("The disk that holds the project is full, or this account's disk quota is used up: free some space "
                     "there, then open the project again.")
    if isinstance(e, catalogdb.CatalogRefused):
        return 503, (f"The project's catalog cannot be written now: {str(e)[:400]}." if account else
                     "The project's catalog cannot be written now: it is damaged, being repaired, or served from "
                     f"another computer. {_TERMINAL}")
    if any(catalogdb.looks_damaged(x) for x in chain):
        q = shlex.quote(root) if account else "<project folder>"
        return 503, ("The project's catalog file project.db looks damaged" + (f" ({_text(e)})" if account else "")
                     + f": check it with `celeris check-catalog {q}` and repair it with `celeris repair-catalog {q}` (the "
                     "damaged files are kept aside), then open the project again.")
    if any(isinstance(x, (OSError, sqlite3.Error)) for x in chain):
        bad = catalog_file_problem(root, account)
        if bad:
            return 503, bad
    for x in chain:
        if isinstance(x, PermissionError) and _inside(x.filename or "", root):
            return 503, _file_refusal(root, _inside(x.filename, root), account)
    if any(isinstance(x, sqlite3.OperationalError) and "readonly" in str(x).replace(" ", "").lower() for x in chain):
        return 503, ("This dashboard's account cannot write the project's catalog (project.db and the project.db-wal / "
                     "project.db-shm files SQLite makes next to it in the project folder): give that account write "
                     "access to the folder and those files, then open the project again.")
    for x in chain:
        f = _decode_file(x, root) if isinstance(x, (json.JSONDecodeError, UnicodeDecodeError)) else ""
        if f:
            return 500, (f"The project's file {os.path.relpath(f, root)} could not be read"
                         + (f" ({_text(x)})" if account else "") + ": it may have been cut short by a crash or a full "
                         "disk; restore it from a backup, then open the project again.")
    return 500, (f"An unexpected error stopped the open ({_text(e) if account else type(e).__name__}). {_TERMINAL}")


def failure_answer(root, e: BaseException, account: bool = False) -> tuple[int, str]:
    """open_failure, with the traceback logged to the dashboard's terminal first and a fixed answer if wording it
    fails; the detail made safe for a JSON answer (a lone surrogate from a file name cannot be encoded)."""
    try:
        logging.getLogger("uvicorn.error").error("Opening the project %s failed", root, exc_info=e)
    except Exception:                                    # noqa: BLE001 - the answer is still given
        pass
    try:
        code, detail = open_failure(root, e, account)
    except Exception:                                    # noqa: BLE001 - never a bare 500 over the wording
        code, detail = 500, f"An unexpected error stopped the open ({type(e).__name__}). {_TERMINAL}"
    return code, detail.encode("utf-8", "replace").decode("utf-8")


def add_routes(app, *, _asked, asked_at, asked_lock, asked_waiting, _bad_request, _busy, closed, _default_root,
                _full_text, _is_account, _leave, MAX_PROJECTS, _may_change, _may_see, _named, open_n, opened_at, order,
                _project, project_dirs, _project_or_none, projects, _query, _serve, served, _served_roots, serving, st,
                switch_lock, view_only, _viewed, _work_of):
    """The routes, registered at their old place in create (route order kept); the keywords are create's names they
    use (closures before the move)."""
    from fastapi import Body, HTTPException, Request as _WebRequest
    from fastapi.responses import JSONResponse
    from . import users as _users

    def _joined_open(root, seq):
        """An open that joined the same open running already (webtasks: one task per key) brings its newer number:
        the project becomes the most recent as of this open, not of the first one (open A, open B, open A again while
        A's first open runs: A is the project of requests naming none). Recorded for that open's place() (_serve), and
        applied at once when the project was placed by an explicit open already - by a thread of its own when a claim
        holds switch_lock: the request answers as the first one does (202 after FIRST_WAIT_S), never waiting for it."""
        from .moviejobs import _wsl
        root = os.path.abspath(_wsl(str(root)))       # (as _project_open_steps: prj.root of the folder asked for)
        with asked_lock:                              # (on the event loop: never waits for switch_lock)
            asked_at[root] = max(asked_at.get(root, 0), seq)
        if switch_lock.acquire(blocking=False):
            try:
                _apply_asked(root)
            finally:
                switch_lock.release()
            return
        with asked_lock:                              # (switch_lock busy - a claim: one thread per root waits for it)
            if root in asked_waiting:
                return
            asked_waiting.add(root)

        def later():
            with switch_lock:                         # (waiting marked until the lock is held: the clicks meanwhile
                with asked_lock:                      # start no thread; each wrote its number before this apply)
                    asked_waiting.discard(root)
                _apply_asked(root)
        threading.Thread(target=later, daemon=True, name="open-joined").start()

    def _apply_asked(root):
        """(Under switch_lock.) A joined open's number applied to a project already placed by an explicit open; one
        not placed yet takes it in its own place() (_serve)."""
        if root in serving and root in opened_at:
            n = _asked(root)
            if n > opened_at[root]:
                opened_at[root] = n
                order[:] = sorted(order, key=lambda r: opened_at.get(r, 0))

    async def project_open(req, body: dict = Body(...)):
        """Open another project (a folder with project.db): {root}; {root, create: true} makes a new one there (an
        empty or new folder). Runs as a task (webtasks.py): the request answers at once when the project opens within
        a second, else 202 and the page waits for it, showing the step; the same open asked again (repeated clicks,
        other tabs) joins it instead of starting another. The project joins the served set (the others stay served:
        each tab shows its own) and becomes the most recent (requests naming none act on it). Opens run on a pool of
        their own: never behind the page's long requests. A project another dashboard serves is refused (409) with
        `other` {url, pid, answers, own, can_stop} for the page to show (can_stop: the requester is the OS account
        running this dashboard - _is_account); one more than MAX_PROJECTS too. Rights: the request's subject is the
        project opened (?root=, as dash.js sends it: Access checks its login and the dashboard right there); a project
        with users opened without naming it so needs the OS account (_may_change)."""
        import functools
        from . import webtasks
        root = os.path.abspath(str(body.get("root", "")))
        _target_or_400(req, root)
        if not await asyncio.to_thread(_may_change, req, root):
            raise HTTPException(403, _CHANGE_REFUSED)
        seq = req.scope.get("celeris.open_seq") or next(open_n)    # (the order asked in, numbered as it arrived:
        # _PinProject; _serve's most recent)
        acct = await asyncio.to_thread(_is_account, req)
        key = ("open", json.dumps([root, bool(body.get("create")), body.get("group"), bool(body.get("force")), acct]))
        with webtasks.unscoped("opens the project asked for: keyed by it"):
            t = webtasks.tasks("open").start(key, functools.partial(_project_open_work, dict(body, _account=acct, _seq=seq)),
                                             "opening the project", changes=True,
                                             on_join=lambda _t: _joined_open(body.get("root", ""), seq))
        return await webtasks.answer(t)                  # (a joined open answers as the first: 202 after FIRST_WAIT_S)
    project_open.__annotations__ = {"req": _WebRequest, "body": dict}
    app.post("/api/project/open")(project_open)

    @app.get("/api/task")
    async def task_result(id: str):                     # noqa: A002 - the task's id, as webtasks gives it
        """A long request's answer (webtasks.py): 202 while its work runs (each call waits up to a second), then the
        answer the request would have given."""
        from . import webtasks
        return await webtasks.poll(id)

    @app.get("/api/tasks")
    async def tasks_wait(ids: str = ""):
        """One poll for all the long requests a page waits for (webtasks.wait_any): which ended within a second (their
        answers then come from /api/task?id=), the others' steps."""
        from fastapi.responses import JSONResponse
        from . import webtasks
        return JSONResponse(await webtasks.wait_any([i for i in ids.split(",") if i]), headers={"Cache-Control": "no-store"})

    def other_dashboard_refusal(root, account: bool = False):
        """The 409 answer for a project another dashboard of this machine serves, None when none does. That one is
        asked whether it answers (dashboards.state_of): one that no longer listens on its port is a stale record (its
        pid reused: Windows), and one that does not answer is said to be so, with how to end it."""
        from . import catalogdb, dashboards
        other = catalogdb.other_dashboard(root)
        if not other:
            return None
        how = dashboards.state_of(other)
        if how == "gone":
            catalogdb.drop_stale_owner(root, other)
            return None
        base = dashboards.base_of(other.get("url") or "")
        url = base + "/project" if base else ""
        pid = other.get("pid")
        # a link only to a dashboard proven this account's, and built from ITS private record: the project's owner record
        # lies in a folder others may write - one copying a real dashboard's pid with another port would send the
        # browser's cookies there (cookies are not kept apart by port). Its own address, unproven, is text only.
        mine = dashboards.verified(pid=int(pid or 0))[0]
        own = mine is not None and mine.get("base") == base
        if own:
            url = mine["base"] + "/project"
            msg = ("This project is open in another of your Celeris dashboards"
                   + (f" ({url}, process {pid})" if how == "answers" else f" (process {pid}, {url}), which is not "
                      "responding") + ". One dashboard works on a project at a time: "
                   + ("open that dashboard, or stop it and open the project here." if account else
                      "use that dashboard (the account running the dashboards can stop it)."))
        elif how == "answers":
            msg = (f"This project is open in another Celeris dashboard on this computer"
                   + (f" ({url}, process {pid})" if url else f" (process {pid})") + ". One dashboard works on a project "
                   "at a time: use that one, or stop it (Ctrl+C in its window, or close the window) and open the project "
                   "here again. That dashboard may belong to another user account.")
        else:
            msg = (f"This project is held by another Celeris dashboard on this computer (process {pid}"
                   + (f", {url}" if url else "") + "), which does not answer. End that process "
                   f"({dashboards.end_command(int(pid or 0))} in a terminal, or close the window it runs in), then open the "
                   "project again.")
        o = dict(url=url, pid=pid, answers=how == "answers", own=own, end=dashboards.end_command(int(pid or 0)),
                 can_stop=own and account)
        if own and account:                              # (what the page's Stop button names: a verified own one, for the
            o["port"] = int(mine.get("port") or 0)       # OS account running this dashboard only)
        return JSONResponse(dict(detail=msg, other=o), 409)

    def _project_open_work(body):
        from . import webtiming
        rec, tok = webtiming.begin()             # (a task's thread: a record of its own, printed with CELERIS_WEB_TIMING)
        t0 = time.perf_counter()
        try:
            return _project_open_steps(body)
        except HTTPException:
            raise
        except Exception as e:                   # noqa: BLE001 - said in words (open_failure), the traceback to the terminal
            try:
                from .moviejobs import _wsl
                root = os.path.abspath(_wsl(str(body.get("root", ""))))
            except Exception:                    # noqa: BLE001
                root = str(body.get("root", ""))
            code, detail = failure_answer(root, e, bool(body.get("_account")))     # (not st._log: /api/status shows
            raise HTTPException(code, detail) from e                                 # that to the project's users)
        finally:
            webtiming.end(tok)
            if webtiming.printing():
                print(f"[timing] open {body.get('root', '')}: {webtiming.header(rec, time.perf_counter() - t0)}", flush=True)

    def _project_open_steps(body):
        from . import webtasks
        from .moviejobs import _wsl
        from .project import Project
        root = _wsl(body.get("root", ""))                  # a Windows path typed into WSL: E:\x -> /mnt/e/x
        webtasks.say("looking at the folder")
        if body.get("create") and not os.path.isfile(os.path.join(root, "project.db")):
            if os.path.isdir(root) and os.listdir(root):
                raise HTTPException(400, f"{root} is not empty: choose a new or empty folder for a new project")
            group = str(body.get("group") or "")
            if group:
                if not hasattr(os, "chown"):
                    raise HTTPException(400, "Leave the group field empty on this system.")
                import grp
                try:
                    gid = grp.getgrnam(group).gr_gid
                except KeyError:
                    raise HTTPException(400, f"Choose a group that exists on this machine. There is no group {group!r}.")
                try:
                    os.makedirs(root, exist_ok=True)
                    os.chown(root, -1, gid)
                except OSError as e:
                    raise HTTPException(400, f"Could not assign the folder to group {group!r} ({e.strerror}). "
                                             "Ask the administrator for access or choose a different folder or group.") from e
            with _bad_request(ValueError):
                Project(root)
            if group:
                with _bad_request(ValueError, OSError):
                    shared = _users.share_with_group(os.path.abspath(root), group, log=st._log)
                if shared["problems"]:
                    raise HTTPException(400, f"Could not finish sharing the project with group {group!r}. "
                                             f"{shared['problems'][0]}. Ask the administrator to fix the folder permissions.")
        why = _users.serve_refusal(os.path.abspath(root)) if os.path.isfile(os.path.join(root, "project.db")) else ""
        if why:                                          # a project with users served by another OS account
            raise HTTPException(409, why)
        from . import catalogdb
        if not body.get("force") and os.path.isfile(os.path.join(root, "project.db")):
            webtasks.say("looking for another dashboard serving it")
            with _step("other_dashboard"):
                refused = other_dashboard_refusal(root, bool(body.get("_account")))   # (each would run its queue, previews and live session on it)
            if refused is not None:
                return refused
        if served and not view_only and os.path.isfile(os.path.join(root, "project.db")) and not os.access(root, os.W_OK):
            raise HTTPException(503, f"The project could not be claimed for this dashboard ({catalogdb.UNWRITABLE}).")
        bad = catalog_file_problem(root, bool(body.get("_account"))) if not view_only and os.path.isfile(os.path.join(root, "project.db")) else ""
        if bad:                                          # (project.db / -wal / -shm another account's: before, a bare 500)
            raise HTTPException(503, bad.encode("utf-8", "replace").decode("utf-8"))
        with _step("project"):
            prj = _project(root)
        if prj is None:
            raise HTTPException(404, f"There is no Celeris project in {root} (no project.db in that folder).")
        with _step("serve"):
            how = _serve(prj.root, recent=True, seq=body.get("_seq"))     # (claimed first, under switch_lock: two opens
        if how == "full":                                # at once: one after the other)
            raise HTTPException(409, _full_text())
        if how == "taken":                               # (another dashboard claimed it after the look above)
            return other_dashboard_refusal(prj.root, bool(body.get("_account"))) or JSONResponse(
                dict(detail="This project was opened by another Celeris dashboard on this computer a moment ago."), 409)
        if how.startswith("failed"):                     # (not claimed: never served unclaimed)
            raise HTTPException(503, f"The project could not be claimed for this dashboard ({how[8:]}). Try again; if "
                                     "this goes on, check that its folder can be written.")
        _viewed()                                        # (awake: the page asks for its list next)
        threading.Thread(target=projects.add, args=(prj.root,), daemon=True, name="projects-add").start()
        return dict(root=prj.root)

    ACCOUNT_ONLY = ("Only the account that runs this dashboard may see or stop its other dashboards: log in with this "
                    "dashboard's own password or its login link (a login of the project's users is not enough; a "
                    "dashboard started without a password cannot tell who connects here: give it one).")

    def dashboards_list(req):
        """This account's other dashboards on this machine, each proven its own (dashboards.others): the start page and
        the Open dialog list them with Open / Stop - a dashboard keeps its project, which no other may open meanwhile.
        Only for the OS account running this dashboard (_is_account): they name other projects' folders."""
        from . import dashboards
        if not _is_account(req):
            raise HTTPException(403, ACCOUNT_ONLY)
        return dict(others=dashboards.others())
    dashboards_list.__annotations__ = {"req": _WebRequest}
    app.get("/api/dashboards")(dashboards_list)

    async def dashboards_stop(req, body: dict = Body(...)):
        """End another dashboard of this account: {pid, port, open?} - only one proven this account's
        (dashboards.stop_own: verify, then stop() with its checks before every signal), only for the OS account running
        this dashboard (_is_account), and with `open` checked before anything is stopped (a project folder this
        dashboard may serve: the trail the stop is recorded in). Its running jobs go on. A task (the other's shutdown:
        up to ~20 s)."""
        import functools
        from . import webtasks
        if not await asyncio.to_thread(_is_account, req):
            raise HTTPException(403, ACCOUNT_ONLY)
        try:
            pid, port = int(body.get("pid") or 0), int(body.get("port") or 0)
        except (TypeError, ValueError):
            raise HTTPException(400, "pid and port are numbers") from None
        target = body.get("open")
        if target is not None:
            if not isinstance(target, str) or not target:
                raise HTTPException(400, "open: a project folder")
            from .moviejobs import _wsl
            target = os.path.abspath(_wsl(target))
            if not os.path.isfile(os.path.join(target, "project.db")):
                raise HTTPException(404, f"There is no Celeris project in {target}: nothing was stopped.")
            why = _users.serve_refusal(target)
            if why:
                raise HTTPException(409, f"{why}: nothing was stopped.")
        key = ("stopdash", json.dumps([pid, port]))
        with webtasks.unscoped("another dashboard's process: keyed by its pid and port"):
            t = webtasks.tasks("open").start(key, functools.partial(_stop_other_work, pid, port, target),
                                             "stopping the other dashboard", changes=True)
        return await webtasks.answer(t)
    dashboards_stop.__annotations__ = {"req": _WebRequest, "body": dict}
    app.post("/api/dashboards/stop")(dashboards_stop)

    def _stop_other_work(pid, port, target):
        from . import audit, dashboards, webtasks
        webtasks.say("checking that it is yours")
        ok, why = dashboards.stop_own(pid, port)
        if not ok:
            raise HTTPException(409, f"The other dashboard was not stopped: {why}.")
        target = target or _default_root()              # (checked above, or the project open here)
        prj = _project(target) if target else None
        if prj is not None:
            audit.record(prj, "dashboard.stopped", None, pid=pid, port=port, by_pid=os.getpid())
        return dict(stopped=pid)

    def projects_list(req):
        """Projects opened here before (newest first), the request's own (current: the page's, else the most recently
        opened) and the ones this dashboard serves now (open)."""
        h = {k.lower(): v for k, v in req.headers.items()}
        mine = _named(req.scope, h)
        seen = [r for r in _served_roots() if _may_see(req, r)]
        cur = mine if mine in serving else _default_root()
        return dict(projects=projects.list(), current=cur if cur in seen else None, open=seen)
    projects_list.__annotations__ = {"req": _WebRequest}
    app.get("/api/projects")(projects_list)

    def projects_served(req):
        """The projects this dashboard serves now, the most recently opened first: {root, name, running, queued,
        waiting, live, recent (requests naming no project act on it), mine (this page's)} - the header's project list.
        Counts from the cached catalog rows (no walk of a project)."""
        h = {k.lower(): v for k, v in req.headers.items()}
        mine = _named(req.scope, h)
        roots = _served_roots()
        out = []
        adopt = bool(mine) and mine in serving and _may_see(req, mine)
        # (adopt: a page given ?project= may show it - served and visible only: a link from another site naming a project
        # not served, even one with users this browser is logged in to, must not get it opened by the page's next call;
        # a project user's login serves its project itself - add_login's on_login)
        for r in reversed([x for x in roots if _may_see(req, x)]):     # (only what the requester may see: a project's
            # users see their project, the account / dashboard password every one; before, the most recent project's)
            w = _work_of(r)
            out.append(dict(root=r, name=os.path.basename(r.rstrip("/\\")) or r, recent=r == roots[-1], mine=r == mine,
                            missing=_project_or_none(r) is None, **w))
        return dict(served=out, max=MAX_PROJECTS, adopt=adopt)
    projects_served.__annotations__ = {"req": _WebRequest}
    app.get("/api/projects/served")(projects_served)

    def project_close(req, body: dict = Body(...)):
        """{root, force?}: this dashboard stops serving a project (its claim released: another dashboard may open it; a
        page's poll does not open it again here - only an open does). Refused (409) while it has queued / waiting /
        running jobs or a running Live session - nothing of it would start here any more - unless force (running jobs
        go on in their own processes either way). Rights as an open (?root= = the project closed; a project with users
        otherwise only for the OS account: before, the most recent project's users could close any)."""
        root = os.path.abspath(str(body.get("root") or ""))
        _target_or_400(req, root)
        if not _may_change(req, root):
            raise HTTPException(403, _CHANGE_REFUSED)
        if root not in serving:
            raise HTTPException(404, f"{root} is not open in this dashboard")
        w = _work_of(root)
        if _busy(w) and not body.get("force"):
            what = [f"{w[k]} {k} job{'s' * (w[k] != 1)}" for k in ("running", "queued", "waiting") if w[k]] + \
                (["a running Live session"] if w["live"] else [])
            raise HTTPException(409, f"{os.path.basename(root)} has {', '.join(what)}. Closed here, its queued jobs would "
                                     "not start and its Live session would stop; running jobs go on in their own "
                                     "processes (force: close it all the same).")
        with switch_lock:
            closed[root] = time.time()
        _leave(root, "closed")                           # (a queue pass under way starts nothing of it after this:
                                                         # _queue_one's starts look under switch_lock - _launch_served)
        return dict(closed=root, open=[r for r in _served_roots() if _may_see(req, r)])
    project_close.__annotations__ = {"req": _WebRequest, "body": dict}
    app.post("/api/project/close")(project_close)

    _CHANGE_REFUSED = ("This project has users: open or close it from a page logged in to it (the request names it: "
                       "?root=), or as the account that runs this dashboard.")

    def _target_or_400(req, root):
        q = _query(req.scope, "root")
        if q and os.path.abspath(q) != root:
            raise HTTPException(400, "?root= and the body's root name different projects")

    @app.post("/api/projects/forget")
    def projects_forget(body: dict = Body(...)):
        """Drop a project from the list (its folder is not touched)."""
        projects.forget(body.get("root", ""))
        return dict(projects=projects.list())

    @app.get("/api/projects/browse")
    def projects_browse(path: str = ""):
        """A folder's sub-folders with Celeris projects marked (default: next to the last project opened)."""
        from .moviejobs import _wsl
        if not path:                                 # (next to the last project: not a look at every listed one)
            last = projects.last_known() or _default_root()
            path = os.path.dirname(last) if last else "~"
        return project_dirs(_wsl(path))
