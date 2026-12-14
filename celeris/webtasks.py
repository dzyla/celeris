# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Long dashboard requests as background tasks, so a request never waits minutes on a thread of the server's pool or
on one of the browser's connections.

A handler marked with `endpoint` runs on this module's own small pool. A request of the page (dash.js `api()`, header
X-Celeris-Tasks: 1) answers with the result when that is ready within FIRST_WAIT_S; otherwise it answers 202 {task,
detail, step} at once, and the page asks GET /api/task?id= (each poll waits up to POLL_WAIT_S) until the result comes,
showing how long the work has taken. Other clients get the answer when it is ready, as before. The same request made again while its task runs -
a second click, another tab, a page reloaded - joins that task instead of starting the work again.

Why: a handler doing long work (training the hand-picking templates: up to 85 s on a large project; a project
open behind a cold catalog: up to 125 s) held one of the server's 40 request threads and one of the browser's six
connections to the host for all that time. With several tabs and a few such requests, every other request of the
page - the job list, a click on a job, opening another project - waited behind them; repeated clicks added more.

Tasks that change something (`changes=True`) count as changes in progress for an
update's restart (webapp _update_drain waits for them), as their requests did. One pool per process (`tasks()`).
"""
from __future__ import annotations

import asyncio
import contextlib
import contextvars
import functools
import json
import os
import secrets
import threading
import time
from concurrent.futures import ThreadPoolExecutor

FIRST_WAIT_S = 1.0          # the request answers with the result when the work is done by then, else 202 {task}
POLL_WAIT_S = 1.0           # a poll waits this long for the result (a connection is held ~1 s at most)
KEEP_S = 600.0              # a finished task's result is kept this long for its polls
KEEP_GIVEN_S = 30.0         # ... once it was given to a request: this long (for the others that joined it)
WORKERS = 6                 # long requests run at once (more wait their turn: they share the CPU with every request)
REQUEST_THREADS = 128       # the server's pool for ordinary sync handlers (anyio's default: 40)
_step = contextvars.ContextVar("celeris_task_step", default=None)
# the request can take a 202 (dash.js api() says so with X-Celeris-Tasks: 1; webapp's outer middleware sets this): other
# clients - scripts, tests, the MCP server - get the answer when it is ready, as before (the work still runs here)
polls = contextvars.ContextVar("celeris_task_polls", default=False)


def say(step: str):
    """A task's current step in words (shown by the page while it waits: "checking the catalog"); a no-op outside a
    task. Each step's time is kept: a slow task's log line says which step took it."""
    t = _step.get()
    if t is not None:
        now = time.monotonic()
        if t.step:
            t.times.append((t.step, now - t.step_t))
        t.step, t.step_t = str(step), now


def raise_request_threads(n: int = REQUEST_THREADS):
    """anyio's default thread limiter (sync handlers, run_in_threadpool) raised to n on the running event loop: with 40,
    handlers waiting on a slow disk or a worker process took every thread and the page's polls queued behind them."""
    try:
        import anyio.to_thread
        lim = anyio.to_thread.current_default_thread_limiter()
        if lim.total_tokens < n:
            lim.total_tokens = n
    except Exception:                                   # noqa: BLE001 - not inside an event loop: nothing to raise
        pass


class Task:
    __slots__ = ("id", "key", "what", "future", "started", "ended", "step", "changes", "given", "step_t", "times")

    def __init__(self, key, what: str, changes: bool):
        self.id = secrets.token_urlsafe(18)
        self.key, self.what, self.changes = key, what, changes
        self.future = None
        self.started, self.ended, self.step, self.given = time.monotonic(), None, "", None
        self.step_t, self.times = self.started, []

    def breakdown(self) -> str:
        """The steps said (say()) and their seconds, the slow ones: "inputs 41.2 s, making the job 0.3 s"."""
        end = self.ended or time.monotonic()
        steps = self.times + ([(self.step, end - self.step_t)] if self.step else [])
        return ", ".join(f"{k} {v:.1f} s" for k, v in steps if v >= 0.05)

    def pending(self) -> dict:
        return dict(task=self.id, detail=f"{self.what}: still working", what=self.what, step=self.step,
                    seconds=round(time.monotonic() - self.started, 1))


class Tasks:
    """The dashboard's long requests. log: a line for each task that took SLOW_S or more (webapp: its output)."""
    SLOW_S = 2.0

    def __init__(self, workers: int = WORKERS, log=None):
        self.pool = ThreadPoolExecutor(workers, thread_name_prefix="celeris-task")
        self.lock = threading.Lock()
        self.by_id: dict[str, Task] = {}
        self.by_key: dict = {}
        self.log = log or (lambda s: print(s, flush=True))

    # ------------------------------------------------------------------ running
    def start(self, key, fn, what: str = "", changes: bool = False, on_join=None) -> Task:
        """The task of key: the one running now (joined), or fn() started on the pool. on_join(task): called (outside
        the tasks' lock) when this request joins a running task - what the joining request brings that the running
        one lacks (a dashboard open: the newer open's number, webapp.project_open). Only from endpoint(scope=) or
        inside unscoped(reason): with CELERIS_TASKS_STRICT=1 (the tests) any other start raises."""
        if _strict() and not _starting.get():
            raise RuntimeError("a dashboard task started outside webtasks.endpoint(scope=...) or webtasks.unscoped(reason): "
                               "its work could run on another project than the one it was asked from")
        with self.lock:
            self._forget_old()
            t = self.by_key.get(key)
            joined = t is not None and not t.future.done()
            if not joined:
                t = Task(key, what or getattr(fn, "__name__", "request"), changes)
                ctx = contextvars.copy_context()      # (the request's: audit actor, project user)
                t.future = self.pool.submit(ctx.run, self._run, t, fn)
                self.by_id[t.id] = t
                self.by_key[key] = t
        if joined and on_join is not None:
            try:                                      # (a hint for the joining request - an open's number: its error
                on_join(t)                            # must not turn the joined request into a 500 while the task runs)
            except Exception as e:                    # noqa: BLE001
                self.log(f"[task] {t.what}: joining it: {type(e).__name__}: {e}")
        return t

    def _run(self, t: Task, fn):
        tok = _step.set(t)
        try:
            return fn()
        finally:
            _step.reset(tok)
            t.ended = time.monotonic()
            if t.ended - t.started >= self.SLOW_S:
                b = t.breakdown()
                self.log(f"[slow task] {t.what} {t.ended - t.started:.1f} s" + (f" ({b})" if b else ""))

    def _forget_old(self):
        now = time.monotonic()
        for k, t in list(self.by_id.items()):
            if t.ended is not None and (now - t.ended > KEEP_S or t.given is not None and now - t.given > KEEP_GIVEN_S):
                self.by_id.pop(k, None)
                if self.by_key.get(t.key) is t:
                    self.by_key.pop(t.key, None)

    def get(self, tid: str) -> Task | None:
        with self.lock:
            return self.by_id.get(tid)

    def running(self, changes: bool = False) -> int:
        """Tasks not finished (changes: only those that change something - an update's restart waits for them)."""
        with self.lock:
            return sum(1 for t in self.by_id.values() if t.ended is None and (t.changes or not changes))

    # ------------------------------------------------------------------ answers
    @staticmethod
    async def wait(t: Task, s: float) -> bool:
        if not t.future.done():
            fut = asyncio.wrap_future(t.future)
            try:
                await asyncio.wait_for(asyncio.shield(fut), timeout=s)
            except asyncio.TimeoutError:
                # the task's error is given by a later poll from t.future; this request's copy is read when it ends,
                # or asyncio logs "Future exception was never retrieved" with the whole traceback
                fut.add_done_callback(_retrieved)
                return False
            except Exception:                         # noqa: BLE001 - the task's own error: given with its result
                pass
        return True


    async def poll(self, tid: str):
        """GET /api/task?id=: the result (as the handler's own answer: its value, a Response, or its HTTP error) when
        done within POLL_WAIT_S, else 202 again; 404 for a task not known (finished long ago, or another dashboard
        process's)."""
        from fastapi import HTTPException
        from fastapi.encoders import jsonable_encoder
        from fastapi.responses import JSONResponse
        from starlette.responses import Response
        t = self.get(tid)
        if t is None:
            raise HTTPException(404, "no such task (it ended more than 10 minutes ago, or the dashboard was restarted)")
        if not await self.wait(t, POLL_WAIT_S):
            return _pending(t)
        t.given = time.monotonic()
        try:
            out = t.future.result()
        except HTTPException as e:
            return JSONResponse({"detail": e.detail}, e.status_code, headers=getattr(e, "headers", None))
        except Exception as e:                         # noqa: BLE001 - as an unhandled error of the handler would
            return JSONResponse({"detail": f"{type(e).__name__}: {e}"}, 500)
        return out if isinstance(out, Response) else JSONResponse(jsonable_encoder(out))


_tasks: dict = {}
_tasks_lock = threading.Lock()
# pools besides the default one: work that waits on something of its own (a model-editing process answering one request
# at a time) must not take the default pool's WORKERS threads from every other long request while it waits
POOLS = {"modelzone": 16, "open": 2}    # open: opening a project never waits behind the page's long requests


def tasks(pool: str = "default") -> Tasks:
    """This process's task pool `pool` (made on first use)."""
    with _tasks_lock:
        t = _tasks.get(pool)
        if t is None:
            t = _tasks[pool] = Tasks(POOLS.get(pool, WORKERS))
        return t


def _pools() -> list:
    with _tasks_lock:
        return list(_tasks.values())


def find(tid: str) -> Task | None:
    for p in _pools():
        t = p.get(tid)
        if t is not None:
            return t
    return None


def running(changes: bool = False) -> int:
    """Tasks not finished in every pool (changes: those that change something)."""
    return sum(p.running(changes) for p in _pools())


async def poll(tid: str):
    """GET /api/task?id= in whichever pool runs it."""
    for p in _pools():
        if p.get(tid) is not None:
            return await p.poll(tid)
    return await tasks().poll(tid)                     # (404)


async def wait_any(ids: list[str], s: float = POLL_WAIT_S) -> dict:
    """GET /api/tasks?ids=a,b: one poll for every task a page waits for (the browser keeps six connections per host: a
    poll per task held one each, so a page waiting on five model edits left one for everything else). Waits up to s for
    any of them to end: {done: [ids ended - their answers are asked for with /api/task?id=, at once], pending: {id:
    task.pending()}, unknown: [ids not known]}."""
    ts = {i: find(i) for i in ids[:64]}
    unknown = [i for i, t in ts.items() if t is None]
    live = {i: t for i, t in ts.items() if t is not None}
    futs = [asyncio.wrap_future(t.future) for t in live.values() if not t.future.done()]
    if futs and len(futs) == len(live):
        await asyncio.wait([asyncio.shield(f) for f in futs], timeout=s, return_when=asyncio.FIRST_COMPLETED)
    done = [i for i, t in live.items() if t.future.done()]
    return dict(done=done, pending={i: t.pending() for i, t in live.items() if not t.future.done()}, unknown=unknown)


def _strict() -> bool:
    return os.environ.get("CELERIS_TASKS_STRICT") == "1"


# how the task being started was asked for: "scoped" (endpoint with a scope) or "unscoped: <why>" (unscoped)
_starting = contextvars.ContextVar("celeris_task_starting", default=None)


@contextlib.contextmanager
def unscoped(reason: str):
    """Tasks started inside this block on purpose without the open project's scope; reason says why their work does
    not depend on which project is open (another project's open, another dashboard's process, a project taken at the
    request and passed in)."""
    tk = _starting.set("unscoped: " + reason)
    try:
        yield
    finally:
        _starting.reset(tk)


_probe = []


def _thread_probe():
    """(strict mode) every thread remembers the project bound where it was started: a scoped task's handler that hands
    work to a plain thread or an executor (they do not inherit the binding) and looks the project up there is caught
    by check_lookup instead of working on whatever project is open by then."""
    if _probe:
        return
    _probe.append(True)
    start = threading.Thread.start

    def started(self, *a, **k):
        self._celeris_task_project = bound.get()
        return start(self, *a, **k)
    threading.Thread.start = started


def check_lookup():
    """(strict mode) called by webapp._prj when no project is bound: refuses in a thread started by a scoped task."""
    if _strict() and getattr(threading.current_thread(), "_celeris_task_project", None) is not None:
        raise RuntimeError("a thread started by a scoped dashboard task looked up the open project: pass it the task's "
                           "project instead")


# the project a scoped task works on (endpoint's scope): the handler's project lookups (webapp._prj, the routers'
# project_of) give it and look nothing up again - a switch between the task's check and a lookup ran /storage/free on
# the other project
bound = contextvars.ContextVar("celeris_task_project", default=None)


def endpoint(fn=None, *, what: str = "", changes: bool = False, key=None, pool: str = "default", scope=None):
    """A sync handler made into one whose work runs as a task of tasks(pool) (same parameters: FastAPI reads them
    through functools.wraps). what: the work in words ("training the templates"); changes: the handler changes something
    (an update's restart waits for it: give True for a POST); key: (kwargs) -> what joins repeated requests (default:
    the handler and all its arguments; a key None: never joined). scope: the open project's identity - an object with
    token() (the open project's folder and generation, on a worker thread: a project switch or one made anew at the
    same folder is another token) and enter(token) (atomically: the open project if its token is still this one, else
    HTTPException 409); the token is in the task's key and the task runs with enter's project `bound`. Without it a
    request after a project switch joined the first project's task and got its data."""
    if fn is None:
        return functools.partial(endpoint, what=what, changes=changes, key=key, pool=pool, scope=scope)

    @functools.wraps(fn)
    async def handler(*a, **kw):
        kk = key(kw) if key is not None else _key(a, kw)
        work = functools.partial(fn, *a, **kw)
        tok = None
        if scope is not None:
            import anyio
            tok = await anyio.to_thread.run_sync(scope.token)
            work = functools.partial(_scoped, scope, tok, work)
        k = (fn.__module__, fn.__qualname__, tok, kk if kk is not None else secrets.token_hex(8))
        st = _starting.set("scoped") if scope is not None else None
        try:
            t = tasks(pool).start(k, work, what or fn.__name__.replace("_", " "), bool(changes))
        finally:
            if st is not None:
                _starting.reset(st)
        return await answer(t)
    handler.celeris_task = dict(scope=scope, pool=pool)        # (tests walk the routes: every task scoped)
    return handler


class Fixed:
    """A scope of one project that never changes (an app serving one project, the tests): token / enter as webapp's
    _OpenScope."""

    def __init__(self, project=None):
        self.project = project

    def token(self):
        r = getattr(self.project, "root", None)
        return (os.path.realpath(r) if r else "", 0)

    def enter(self, tok):
        return self.project


def _scoped(scope, tok, work):
    """work with the project of `tok` bound (scope.enter refuses with 409 when another one is open now)."""
    prj = scope.enter(tok)
    if _strict():
        _thread_probe()
    b = bound.set(prj)
    try:
        return work()
    finally:
        bound.reset(b)


async def answer(t: Task, wait: float = FIRST_WAIT_S):
    """A request's answer for its task: the result (or the handler's error, raised) when done within wait s, else 202
    {task, ...} for the page to poll - when the request says it polls (`polls`); otherwise when the task is done."""
    if polls.get():
        if not await Tasks.wait(t, wait):
            return _pending(t)
    else:
        while not await Tasks.wait(t, 60.0):
            pass
    t.given = time.monotonic()
    return t.future.result()


def _retrieved(f) -> None:
    if not f.cancelled():
        f.exception()


def _pending(t: Task):
    from fastapi.responses import JSONResponse
    return JSONResponse(t.pending(), 202, headers={"Cache-Control": "no-store"})


def _key(a, kw) -> str:
    try:
        return json.dumps([a, kw], sort_keys=True, default=_plain)
    except (TypeError, ValueError):
        return secrets.token_hex(8)                     # (arguments it cannot compare: never joined)


def _plain(x):
    raise TypeError(type(x).__name__)
