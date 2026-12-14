# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard endpoints of a Refine model in map page's model editing (modelzone.py; web/modeledit.js): Refine zone, Tug,
Anneal zone, Accept / Reject, Undo / Redo, pins, Save as a new model. Each finished RefineModel job being edited has one
worker process of its own (`python -m celeris.modelzone serve ROOT JOB`: topology and map kept in memory, so a zone
refine takes about a second), started by the first request and ending by itself after 20 minutes without one; accepted
edits live in the job's data/NNN/model_edit/state.json, so a new worker goes on where the last one stopped.

    POST /api/project/modelzone/open    {job}            the worker started (or the running one): device, map weight,
                                                         resolution, edits / redo / pins, every atom the edits moved
    POST /api/project/modelzone/op      {job, op, ...}   live_start | live_frame | live_grab | live_release | live_weight |
                                                         pepflip | backrub | rotamer | rotamers | rigid | swing | problems |
                                                         refine | anneal | accept | reject | undo | redo | pin | unpin_all |
                                                         tug_start | tug_step | tug_end | coords | save; building
                                                         (modelzone.BUILD_OPS: mutate | add_residue | delete_residue |
                                                         delete_side_chain | cis_trans | add_sugar | next_sugar |
                                                         build_glycan | add_waters | place_atom | build_side_chains:
                                                         sidechains.py on the zone or the model, in the job's map),
                                                         glycan | glycan_nav
                                                         (a glycan's sugars, trees and expected next sugars; parent / child /
                                                         next branch), ss_partners | ss_form | ss_break
                                                         (modelzone.SS_OPS: a cysteine's partners in reach, Form /
                                                         Break disulfide, then a live refinement),
                                                         find_waters | trace | stats | versions | save_version |
                                                         restore_version | numbers (stats + the open edit's effect + the
                                                         fix queue's counts) | effect (modelstats.effect: the open edit's
                                                         deltas before Accept) | queue (fixqueue.py: to fix / fixed / made
                                                         worse, the moves) | sequence (seqview.live)
                                                         (modelzone._handle); an edit that changed the
                                                         atoms answers with the new trace (the page rebuilds its buffers);
                                                         a running refinement (live_*) is polled by the page each frame
    POST /api/project/modelzone/close   {job, attachment} release a browser attachment; the last one ends the worker
    POST /api/project/modelzone/sequence {job, fasta}    the sequence viewer (seqview.py): live from the running worker,
                                                         else from the job's files (none started)
    GET  /api/project/modelzone/status?job               {edits, redo, running}: the edits kept in state.json, no worker
                                                         started (the page measures the edited model when there are some)
    GET  /api/project/modelzone/maps?job                 the page's map menu (modelmaps.choices), the trace's map, B limit,
                                                         the sampling entries (modelmaps.sampling_options), the Maps
                                                         panel's saved state (modelmaps.read_panel; null: none yet), the
                                                         map the editor refines against (modelmaps.applied_target), the
                                                         work half (use_half) and the panel's limits
    POST /api/project/modelzone/mapspanel {job, panel}   the Maps panel's state checked and kept (modelmaps.write_panel):
                                                         its maps, levels, colours, visibility, styles, target row
    POST /api/project/modelzone/map     {job, key, b}    that map on the job's grid with B (modelmaps.prepare, cached):
                                                         the file the viewer shows (rel), rmsd, cc with the job's map, hand
    GET  /api/project/modelzone/mapbox?job&key&b&x&y&z&r[&s]  a float32 sub-box of it around (x, y, z) voxels for the page's
                                                         Coot mesh (modelmaps.box_payload; header X-Server-Ms); s > 1:
                                                         on a grid s times finer (display only: the editor's map stays)
The editor refines against the chosen map through the worker's op set_map {key, b} (modelzone.target_entry: an undoable
edit, kept in state.json). The maps endpoints run in the dashboard's own process (mapped files, no worker needed).
"""
from __future__ import annotations

import functools
import json
import os
import select
import subprocess
import sys
import threading
import time
from concurrent.futures import wait
from uuid import uuid4
from . import pathmap

OPEN_TIMEOUT_S = 180.0
OP_TIMEOUT_S = 300.0
TRACE = os.environ.get("CELERIS_ZONE_TRACE", "")   # a file: every editor request's time to open / answer appended (profiling)
SPAWNED_ENV = "CELERIS_ZONE_SPAWNED"    # time.time() when the dashboard started the worker (its log's opening line)
_workers: dict = {}
_lock = threading.Condition()
_attachments: dict = {}
_detached: dict = {}
_draining: set = set()
_EXPORTS: dict = {}                     # a lock per session root: one export written at a time


def env_seconds(name: str, default: float) -> float:
    """A positive number of seconds from the environment; the default for an empty, unreadable or non-positive value."""
    try:
        v = float(os.environ.get(name) or default)
    except ValueError:
        return default
    return v if v > 0 and v == v and v != float("inf") else default


def _stacks_after() -> float:
    return env_seconds("CELERIS_ZONE_STACKS_S", 120.0)               # (modelzone.STACKS_AFTER_S)


_ERROR_BROKEN_PIPE, _ERROR_NO_DATA, _ERROR_PIPE_NOT_CONNECTED = 109, 232, 233


def pipe_peek(fd: int):
    """A function -> bytes waiting on the pipe `fd` now, without reading them (-1 at its end); None when that cannot be
    asked (not a pipe). Windows: PeekNamedPipe (a closed pipe is the end; any other failure raises). POSIX: select +
    FIONREAD (readable with nothing in it: the end). Only for a pipe no other thread reads with a blocking read (the
    worker's own stdin): on Windows a synchronous handle's PeekNamedPipe / GetFileType waits behind a pending ReadFile."""
    if sys.platform == "win32":
        import ctypes
        import msvcrt
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetFileType.argtypes = [wintypes.HANDLE]
        k32.GetFileType.restype = wintypes.DWORD
        k32.PeekNamedPipe.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD, ctypes.c_void_p,
                                      ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
        k32.PeekNamedPipe.restype = wintypes.BOOL
        h = msvcrt.get_osfhandle(fd)
        if k32.GetFileType(h) != 3:            # FILE_TYPE_PIPE (a console or a file)
            return None

        def peek() -> int:
            n = wintypes.DWORD(0)
            if not k32.PeekNamedPipe(h, None, 0, None, ctypes.byref(n), None):
                e = ctypes.get_last_error()
                if e in (_ERROR_BROKEN_PIPE, _ERROR_NO_DATA, _ERROR_PIPE_NOT_CONNECTED):
                    return -1                  # the other end closed it: the end of input
                raise ctypes.WinError(e)
            return int(n.value)
        return peek
    try:
        import array
        import fcntl
        import termios
    except ImportError:
        return None

    def peek() -> int:
        r, _w, _x = select.select([fd], [], [], 0)
        if not r:
            return 0
        n = array.array("i", [0])
        fcntl.ioctl(fd, termios.FIONREAD, n)
        return n[0] if n[0] > 0 else -1
    return peek


class LineReader:
    """readline() with a time-out on a pipe: select on POSIX; on Windows (select takes sockets only) a thread reads the
    lines ahead into a queue. Used at both ends: the dashboard reading its worker, the worker reading its requests."""

    def __init__(self, stream, pump: bool | None = None):
        """pump: read on a thread into a queue (default: on Windows). The worker reads its requests so on POSIX too: the
        dashboard sends a request before the last is answered, and select() on a buffered stream does not see the lines
        already read into its buffer (they waited for the next request)."""
        self.s, self.q = stream, None
        if sys.platform == "win32" if pump is None else pump:
            import queue
            self.q = queue.Queue()
            threading.Thread(target=self._pump, daemon=True).start()

    def _pump(self):
        while True:
            try:
                line = self.s.readline()
            except (OSError, ValueError):       # (the pipe closed under us)
                line = b"" if "b" in getattr(self.s, "mode", "") else ""
            self.q.put(line)
            if not line:
                return

    def readline(self, timeout: float):
        """The next line ('' / b'' at EOF); TimeoutError when none came in `timeout` seconds."""
        if self.q is None:
            r, _w, _x = select.select([self.s], [], [], timeout)
            if not r:
                raise TimeoutError
            return self.s.readline()
        import queue
        try:
            return self.q.get(timeout=timeout)
        except queue.Empty:
            raise TimeoutError from None


class Worker:
    """One job's worker process: JSON lines in, one JSON line back per request. Each request carries an id ("_id") and
    its answer the same id: the worker answers the ops that only read (modelzone.CONCURRENT_READS) on threads of its own,
    so a quick request (a residue's rotamers) is not held behind a long one (a large model's first whole-model numbers),
    and answers can come in another order than the requests. One thread here reads the answers and hands each to its
    request."""

    _in_read = None                            # time the reply thread entered its read (None: not in a read)
    _lines = 0                                 # lines the reply thread has read

    def __init__(self, root: str, job: str, data_dir: str):
        env = dict(os.environ)
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        env["PYTHONPATH"] = here + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        dev = env.get("CELERIS_ZONE_DEVICE", "cpu")       # small zones: the CPU is faster than a GPU (modelzone docstring);
        # zones of modelzone.GPU_MIN_ATOMS moving atoms or more (a chain, Refine all) run on a GPU when one is free then
        # (modelzone.Route; each such answer says device / device_label / device_why), CELERIS_ZONE_BIG_DEVICE=cpu: never
        os.makedirs(data_dir, exist_ok=True)
        self.log_path = os.path.join(data_dir, "worker.log")
        self._log = open(self.log_path, "ab")
        env[SPAWNED_ENV] = repr(time.time())         # (the worker's log line: how long Python and its imports took)
        from .oomguard import child_env    # (the kernel's first choice when memory runs out, not the dashboard)
        self.p = subprocess.Popen([sys.executable, "-m", "celeris.modelzone", "serve", root, job, "--device", dev],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, env=child_env(env),
                                  start_new_session=True)
        self.lock = threading.Lock()                 # (writes to the worker's stdin)
        self.info = None
        self.started = time.time()
        self._opened = threading.Event()
        self._waiting: dict = {}                     # request id -> [event, answer]
        self._wlock = threading.Lock()
        self._next = 0
        self._ended = None
        threading.Thread(target=self._pump, daemon=True, name=f"zone-answers-{job}").start()

    def alive(self) -> bool:
        return self.p.poll() is None

    def _pump(self):
        """The worker's lines: the first (no id) its opening, then each answer to the request of its id."""
        while True:
            self._in_read = time.monotonic()         # (entering its read: _drained's clock)
            try:
                line = self.p.stdout.readline()
            except (OSError, ValueError):
                line = b""
            self._in_read = None
            self._lines += 1
            if not line:
                break
            try:
                d = json.loads(line)
            except ValueError:
                continue
            rid = d.pop("_id", None) if isinstance(d, dict) else None
            if rid is None:
                if self.info is None:
                    self.info = d
                    self._opened.set()
                continue
            with self._wlock:
                w = self._waiting.pop(rid, None)
            if w is not None:
                w[1] = d
                w[0].set()
        self._end()

    def _end(self):
        """The worker is gone (its output ended, or the process exited while something it started still holds the
        pipe): every waiting request is told at once, with the exit code and the end of its log."""
        code = None
        poll = getattr(self.p, "poll", None)
        for _ in range(10 if poll is not None else 0):     # (its exit code, when it ends within 0.5 s of its output)
            code = poll()
            if code is not None:
                break
            time.sleep(0.05)
        with self._wlock:
            if not self._ended:
                self._ended = ("the model editing process ended" + (f" (exit code {code})" if code is not None else "")
                               + ": " + self.tail() + f" (its log: {self.log_path})")
            ws, self._waiting = list(self._waiting.values()), {}
        for w in ws:
            w[0].set()
        self._opened.set()

    def _wait(self, ev: threading.Event, timeout: float | None) -> bool:
        """ev.wait, but in steps that look whether the process still runs: an ended worker is said at once."""
        end = None if timeout is None else time.monotonic() + timeout
        poll = getattr(self.p, "poll", None)
        while True:
            step = 2.0 if end is None else max(0.0, min(2.0, end - time.monotonic()))
            if ev.wait(step):
                return True
            if poll is not None and poll() is not None:
                if self._drained(ev):
                    self._end()
                return True
            if end is not None and time.monotonic() >= end:
                return False

    def _drained(self, ev: threading.Event, quiet_s: float = 1.0, grace_s: float = 8.0, most_s: float = 30.0) -> bool:
        """The process has exited (seen now): wait until the reply thread has read everything it wrote (True: nothing
        more can come; False: ev was set meanwhile). Drained when the reply thread reached the pipe's end (_ended), or
        - it entered a read AFTER the exit was seen and has stayed in it quiet_s: the worker wrote nothing more after
          the lines it has taken (a read blocks only when no whole line is buffered or in the pipe), or
        - it has been in one read since before the exit and read nothing since for grace_s: blocked with nothing to
          read (a process the worker started keeps the pipe open), or held up longer than any scheduling pause.
        A reply thread paused between entering its read and reading (or while handling a line) takes the waiting reply
        first, so a reply flushed just before the exit is delivered. Nothing here touches the pipe: on Windows its
        handle is synchronous, and PeekNamedPipe / GetFileType on it wait behind the reply thread's pending ReadFile
        (the hang this module avoids on the worker's side) - pipe_peek is for a handle no other thread reads."""
        t_exit, n0 = time.monotonic(), self._lines
        while time.monotonic() - t_exit < most_s:
            if ev.wait(0.1):
                return False
            if self._ended:
                return True
            since, now = self._in_read, time.monotonic()
            if since is None:
                continue                                # (handling a line: it comes back to its read)
            if since > t_exit and now - since >= quiet_s:
                return not ev.is_set()
            if since <= t_exit and self._lines == n0 and now - t_exit >= grace_s:
                return not ev.is_set()
        return not ev.is_set()

    def tail(self, n: int = 6) -> str:
        try:
            with open(self.log_path, "rb") as f:
                return " | ".join(f.read().decode(errors="replace").strip().splitlines()[-n:])
        except OSError:
            return ""

    def opened(self) -> dict:
        if not self._wait(self._opened, OPEN_TIMEOUT_S):
            raise TimeoutError(f"the model editing process did not open in {OPEN_TIMEOUT_S:.0f} s (it still runs; "
                               f"its log: {self.log_path})")
        if self.info is None:
            raise RuntimeError(self._ended or "the model editing process ended")
        return self.info

    def call(self, q: dict, timeout: float = OP_TIMEOUT_S) -> dict:
        from .webtasks import say
        op = str(q.get("op") or "")
        t0 = time.perf_counter()
        if self.info is None:
            say(f"{op}: the editor is starting")
        self.opened()
        t1 = time.perf_counter()
        try:
            return self._call(q, op, timeout)
        finally:
            if TRACE:                                     # (CELERIS_ZONE_TRACE: a file, one line per request)
                try:
                    with open(TRACE, "a", encoding="utf-8") as fh:
                        fh.write(json.dumps(dict(t=round(time.time(), 3), op=op, r=q.get("residue"), opening=round(t1 - t0, 3),
                                                 answer=round(time.perf_counter() - t1, 3))) + "\n")
                except OSError:
                    pass

    def _call(self, q: dict, op: str, timeout: float) -> dict:
        from .webtasks import say
        ev = threading.Event()
        w = [ev, None]
        with self._wlock:
            if self._ended:
                raise RuntimeError(self._ended)
            self._next += 1
            rid = self._next
            self._waiting[rid] = w
            ahead = len(self._waiting) - 1
        if ahead:
            say(f"{op}: the editor has {ahead} request{'s' if ahead > 1 else ''} before it")
        else:
            say(op)
        try:
            with self.lock:
                if op == "build_missing":
                    q = dict(q, _build_deadline=time.monotonic() + timeout)
                self.p.stdin.write((json.dumps(dict(q, _id=rid)) + "\n").encode())
                self.p.stdin.flush()
        except (OSError, ValueError):
            with self._wlock:
                self._waiting.pop(rid, None)
            raise RuntimeError("the model editing process ended: " + self.tail()) from None
        # A gap can finish and autosave after the deadline. Keep its reply so the page sees that edit.
        if not self._wait(ev, None if op == "build_missing" else timeout):
            with self._wlock:
                self._waiting.pop(rid, None)
            print(f"[zone] {op}: no answer in {timeout:.0f} s from the editing process of {os.path.basename(self.log_path)}"
                  f" (pid {self.p.pid}); the end of its log: {self.tail(12)}", flush=True)
            raise TimeoutError(f"the model editing process did not answer {op} in {timeout:.0f} s (it still runs; its "
                               f"log, with every thread's stack after {_stacks_after():.0f} s: {self.log_path})")
        if w[1] is None:
            raise RuntimeError(self._ended or "the model editing process ended")
        return w[1]

    def close(self, *, drain: bool = False):
        try:
            if drain:
                # EOF follows requests already sent, so the worker finishes their writes before dropping the claim.
                with self.lock:
                    self.p.stdin.close()
                self.p.wait()
                return
            if self.alive():
                with self.lock:
                    self.p.stdin.write(b'{"op": "close"}\n')
                    self.p.stdin.flush()
                self.p.wait(5)
        except Exception:                      # noqa: BLE001 - ending anyway
            if drain:
                self.p.wait()
                raise
            self.p.kill()
        finally:
            self._log.close()


def worker(project, job, start: bool = True, *, attachment: str = "", attach: bool = False) -> Worker | None:
    from .modelzone import edit_dir
    j = project.job(job)
    key = (project.root, j.name)
    with _lock:
        if not start and key in _draining:
            return None
        _lock.wait_for(lambda: key not in _draining)
        if attachment:
            attached = _attachments.get(key, set())
            if (*key, attachment) in _detached or (not attach and attachment not in attached):
                raise ValueError("Open the editor again before editing this model.")
        w = _workers.get(key)
        if w is not None and not w.alive():
            w._log.close()                     # ended by itself (idle): a new one reads the saved edits
            _workers.pop(key, None)
            w = None
        if w is None and start:
            from .modelzone import EDIT_JOBS
            if j.type not in EDIT_JOBS or j.status != "finished":
                raise ValueError(f"{j.name}: only a finished Refine model in map or Fit model into map job can be edited")
            w = _workers[key] = Worker(project.root, j.name, edit_dir(j))
        if attachment and attach:
            _attachments.setdefault(key, set()).add(attachment)
        return w


def _detach(project, job, attachment: str):
    j = project.job(job)
    key = (project.root, j.name)
    with _lock:
        now = time.monotonic()
        # A tab can close before its queued open runs. Remember the close until that request could have run.
        while _detached and now - next(iter(_detached.values())) > OP_TIMEOUT_S + OPEN_TIMEOUT_S:
            del _detached[next(iter(_detached))]
        _detached.setdefault((*key, attachment), now)
        attached = _attachments.get(key)
        if not attached or attachment not in attached:
            return
        attached.remove(attachment)
        if attached:
            return
        _attachments.pop(key)
        w = _workers.pop(key, None)
        if w is None:
            return
        _draining.add(key)
    try:
        w.close(drain=True)
    finally:
        with _lock:
            _draining.remove(key)
            _lock.notify_all()


def ncs_from_file(prj, job) -> tuple[dict, str]:
    """modelncs.from_file of the job's own model - the one its model_trace.json (the page's trace before the editor
    starts) was made from, so the residue columns are the trace's -, with that trace's origin and pixel size (the
    operators in its voxels): (payload, path). Kept edits that change atoms: the page asks the editor after its trace."""
    from . import modelncs
    from .modelzone import model_path
    j = prj.job(job)
    tp = j.find("model_trace.json")
    if not tp:
        raise ValueError(f"{j.name}: no model trace")
    with open(tp, encoding="utf-8") as fh:
        t = json.load(fh)
    path = model_path(prj, j)
    from .modelzone import edit_dir
    return modelncs.from_file(path, t.get("origin") or [0, 0, 0], float(t.get("apix") or 1.0), edit_dir(j)), path


_NCS_WARM: dict = {}


def warm_ncs(prj, job) -> None:
    """ncs_from_file on a thread, once per job and model file (a model page asks /status when it opens)."""
    try:
        key = (prj.root, str(job))
        t = _NCS_WARM.get(key)
        if t is not None and t.is_alive():
            return

        def work():
            try:
                ncs_from_file(prj, job)
            except Exception:                   # noqa: BLE001 - /ncs says what is wrong when the page asks
                pass
        th = threading.Thread(target=work, daemon=True, name=f"ncs-{job}")
        _NCS_WARM[key] = th
        th.start()
    except Exception:                           # noqa: BLE001 - a warm-up never fails the page
        pass


def edit_status(project, job) -> dict:
    """{edits, redo, running}: the accepted edits kept in the job's data/NNN/model_edit/state.json (0 without one) and
    whether its worker runs; nothing is started."""
    from .modelzone import edit_dir
    j = project.job(job)
    p = os.path.join(edit_dir(j), "state.json")
    st = {}
    if os.path.exists(p):
        try:
            with open(p, encoding="utf-8") as f:
                st = json.load(f)
        except (OSError, ValueError):
            st = {}
    w = worker(project, job, start=False)
    folded = (int(st.get("folded") or 0) or 1) if st.get("base") else 0     # (edits folded into the base model count)
    return dict(edits=len(st.get("history") or []) + folded, redo=len(st.get("future") or []), running=bool(w is not None and w.alive()))


def close_all():
    with _lock:
        ws = list(_workers.values())
        _workers.clear()
        _attachments.clear()
        _detached.clear()
    for w in ws:
        w.close()


# ops that only read the editor's state: the same request made again while one waits (the page's numbers, the fix
# queue, a live frame) joins it; every other op is its own request (two Undo clicks are two undos)
READ_OPS = frozenset(("info", "live_frame", "rotamers", "problems", "coords", "glycan", "trace", "atom_info", "stats",
                      "numbers", "effect", "rama", "domains", "chains", "sequence", "queue", "versions"))


def _op_key(kw):
    b = kw.get("body") or {}
    if b.get("op") not in READ_OPS:
        if b.get("attachment"):
            return ("edit", str(b.get("job")), str(b["attachment"]), uuid4().hex)
        return None                                 # (webtasks: never joined)
    return json.dumps(b, sort_keys=True, default=str)


def router(project_of, kick=lambda: None, scope=None):
    from fastapi import APIRouter, Body, HTTPException

    from . import webtasks
    # The editor's requests run as tasks of their own pool (webtasks.POOLS "modelzone"): the worker answers one request
    # at a time, so a long one (a zone refine, opening on a large model, a chain's flexible fit) kept every request
    # behind it - up to 103 s on a large model - on one of the server's threads and one of the browser's six
    # connections to the host each (several at once: the other tabs waited too). Now each answers within a second
    # (202 after it; the page's one shared poll, dash.js taskPolls, waits for all of them on one connection), and none
    # takes a thread of the default pool from other long requests while it waits for the worker.
    # scope: the open project's identity (webapp._OpenScope): a queued undo ran on another project after a switch
    zone = functools.partial(webtasks.endpoint, pool="modelzone", scope=scope)

    r = APIRouter(prefix="/api/project/modelzone")

    def checked(out: dict) -> dict:
        if not out.get("ok"):
            raise HTTPException(400, out.get("error") or "failed")
        return out

    def get(body, *, attach=False):
        prj = project_of()
        try:
            attachment = body.get("attachment")
            if attachment:
                return prj, worker(prj, body.get("job"), attachment=str(attachment), attach=attach)
            return prj, worker(prj, body.get("job"))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/open")
    @zone(what="starting the model editor", changes=True)
    def open_(body: dict = Body(...)):
        prj, w = get(body, attach=True)
        try:
            info = checked(dict(w.opened()))            # as the worker started; the live state below is today's
            c = checked(w.call(dict(op="coords")))
            info.update(edits=c.get("edits", info.get("edits")), redo=c.get("redo", info.get("redo")),
                        live=c.get("live", False), pending=c.get("pending", False), pins=c.get("pins", info.get("pins")),
                        model_revision=c.get("model_revision", info.get("model_revision")),
                        target=c.get("target", info.get("target")))
            if c.get("autosaved"):
                info["autosaved"] = c["autosaved"]
            if c.get("trace"):                          # atoms added or removed: the page takes the whole model again
                info.update(trace=c["trace"], atoms=c.get("atoms_now"))
            elif c.get("atoms"):
                info.update(atoms_changed=c["atoms"], xyz_changed=c["xyz"])
        except (TimeoutError, RuntimeError) as e:
            raise HTTPException(500, str(e))
        info["log"] = pathmap.rel(w.log_path, prj.root)
        return info

    @r.post("/op")
    @zone(what="model edit", changes=True, key=_op_key)
    def op(body: dict = Body(...)):
        prj, w = get(body)
        q = {k: v for k, v in body.items() if k not in ("job", "attachment")}
        if not q.get("op"):
            raise HTTPException(400, "no op")
        t0 = time.perf_counter()
        try:
            out = w.call(q)
        except (TimeoutError, RuntimeError) as e:
            raise HTTPException(500, str(e))
        out = checked(out)
        out["server_ms"] = round(1000 * (time.perf_counter() - t0), 1)
        if q["op"] in ("save", "launch_job"):     # (a job queued by the worker: the queue starts it)
            kick()
        return out

    # ---------------------------------------------------------------- the page's maps (modelmaps.py), in this process
    paths: dict = {}                                    # (root, job, key, b) -> prepared file (its sub-boxes, often)

    def prepared(prj, job, key, b):
        from . import modelmaps
        k = (prj.root, str(job), key or "job", round(float(b or 0)))
        p = paths.get(k)
        if p is None or not os.path.exists(p["path"]):
            p = paths[k] = modelmaps.prepare(prj, job, key or "job", float(b or 0))
        return p

    @r.get("/maps")
    def maps(job: str):
        from . import modelmaps
        prj = project_of()
        try:
            j = prj.job(job)
            # ref = the file the page shows first; a use_half job's is its work half on the trace's grid (the page loads it)
            ref = prepared(prj, j.name, "job", 0)["rel"] if modelmaps.work_half(prj, j) else prj.rel(modelmaps.ref_path(prj, j))
            apix = modelmaps._header(modelmaps.ref_path(prj, j))["apix"]
            return dict(choices=modelmaps.choices(prj, j), ref=ref, b_limit=modelmaps.B_LIMIT,
                        samplings=modelmaps.sampling_options(apix), panel=modelmaps.read_panel(prj, j),
                        target=modelmaps.applied_target(j), work_half=modelmaps.work_half(prj, j),
                        panel_max=modelmaps.PANEL_MAX, colours=list(modelmaps.PANEL_COLOURS))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/map")
    def map_(body: dict = Body(...)):
        """A map of the menu on the job's grid with B applied (modelmaps.prepare; cached): the file the viewer shows."""
        prj = project_of()
        try:
            out = dict(prepared(prj, body.get("job"), body.get("key") or "job", body.get("b") or 0))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        out.pop("path", None)
        return out

    @r.post("/mapspanel")
    def mapspanel(body: dict = Body(...)):
        """The Maps panel's state for a job (modelmaps.write_panel: checked - every map one the job may show, a use_half
        job's own half only - and kept in data/NNN/model_edit/maps_panel.json): what a reload or another browser opens."""
        from . import modelmaps
        prj = project_of()
        try:
            return dict(panel=modelmaps.write_panel(prj, body.get("job"), body.get("panel") or {}))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.get("/mapbox")
    def mapbox(job: str, key: str = "job", b: float = 0.0, x: float = 0.0, y: float = 0.0, z: float = 0.0, r: float = 15.0,
               smooth: float = 0.0, s: float = 1.0):
        """A float32 sub-box of the shown map around (x, y, z) (voxels of the job's map) for the page's mesh:
        modelmaps.box_payload (uint32 header length, JSON header, voxels z, y, x); smooth = the 3D view's smoothing
        (its head's smooth_a, A), so the mesh is of the same map as the surface; s = the menu's sampling (1, or one of
        modelmaps.SAMPLINGS: the sub-box on that finer grid, header step = 1 / s, start in the job map's voxels)."""
        from fastapi import Response
        from . import modelmaps
        prj = project_of()
        t0 = time.perf_counter()
        try:
            p = prepared(prj, job, key, b)
            data = modelmaps.box_payload(p["path"], (x, y, z), r, dict(key=key, b=p.get("b", 0.0), rms=p.get("rms"), mean=p.get("mean")),
                                         smooth_a=max(0.0, min(float(smooth), 10.0)), sampling=modelmaps.sampling_of(s))
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return Response(content=data, media_type="application/octet-stream",
                        headers={"Cache-Control": "no-store", "X-Server-Ms": f"{1000 * (time.perf_counter() - t0):.1f}"})

    @r.post("/sequence")
    @zone(what="reading the sequence")
    def sequence(body: dict = Body(...)):
        """The sequence viewer's chains (seqview.py): from the running editing process (the model as edited, its live
        numbers) when there is one, else from the job's files (no process started). {job, fasta}: an optional FASTA text
        aligned besides the sample's sequences."""
        from . import seqview
        prj = project_of()
        try:
            w = worker(prj, body.get("job"), start=False)
            if w is not None and w.alive() and w.info is not None:
                return dict(checked(w.call(dict(op="sequence", fasta=body.get("fasta") or "", wait=False))).get("sequence"), live=True)
            return dict(seqview.from_job(prj, body.get("job"), body.get("fasta") or ""), live=False)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))
        except (TimeoutError, RuntimeError) as e:
            raise HTTPException(500, str(e))

    @r.get("/ncs")
    def ncs(job: str):
        """The NCS copies of the job's model as edited (the autosaved current.cif when edits are kept, else the job's
        model) without the editing process (modelncs.from_file; cached per file, made ahead by /status): the page draws
        the copies before the editor has started. After a change of atoms the page asks the editor (op ncs) instead."""
        prj = project_of()
        t0 = time.perf_counter()
        try:
            out, path = ncs_from_file(prj, job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except (OSError, ValueError) as e:
            raise HTTPException(400, str(e))
        return dict(out, source=os.path.basename(path), ms=round(1000 * (time.perf_counter() - t0), 1))

    @r.get("/session")
    def session(job: str):
        """Whether the open project is a standalone Exemplar session (exemplar.py: session.json at its root) and this
        job is the one it edits; the page's export then writes the session's export folder."""
        from . import exemplar
        prj = project_of()
        p = os.path.join(prj.root, exemplar.SESSION_FILE)
        if not os.path.isfile(p):
            return dict(session=False)
        try:
            d = exemplar.read_session(prj.root)
        except SystemExit:
            return dict(session=False)
        return dict(session=True, edit=(d.get("jobs") or {}).get("edit"), inputs=d.get("inputs"), place=d.get("place"))

    @r.post("/export")
    def export(body: dict = Body(...)):
        """A standalone session's export (exemplar.export: model.cif / .pdb, report, validation report) from the page;
        format html / pdf. In an ordinary project the page's Save makes a job instead."""
        from . import exemplar
        prj = project_of()
        if not os.path.isfile(os.path.join(prj.root, exemplar.SESSION_FILE)):
            raise HTTPException(400, "not an Exemplar session: Save as job makes a Refine model job of the edits")
        try:
            d = exemplar.read_session(prj.root)
        except SystemExit as e:
            raise HTTPException(400, str(e))
        edit = (d.get("jobs") or {}).get("edit")
        if body.get("job") and edit and str(body["job"]) != str(edit):
            raise HTTPException(400, f"this session exports job {edit}, not {body['job']}: Save as job makes a job of these edits")
        lock = _EXPORTS.setdefault(prj.root, threading.Lock())
        if not lock.acquire(blocking=False):   # (a second click while the first export is written)
            raise HTTPException(409, "an export of this session is being written")
        try:
            info = exemplar.export(prj.root, "", body.get("format") or "html", log=lambda *a: None)
        except SystemExit as e:
            raise HTTPException(400, str(e))
        finally:
            lock.release()
        out = os.path.join(prj.root, "export")
        info["paths"] = [pathmap.rel(os.path.join(out, f), prj.root) for f in info.get("files", [])]
        return info

    @r.get("/status")
    def status(job: str):
        """The edits kept for a job (its state.json) without starting a worker: the page measures the edited model
        (modeledit.js measure) only when there are some. Also starts the NCS copies' search from the model file on a
        thread (its first call imports the model reader, ~3 s): /ncs then answers from the cache."""
        prj = project_of()
        try:
            out = edit_status(prj, job)
        except KeyError as e:
            raise HTTPException(404, str(e))
        warm_ncs(prj, job)
        return out

    @r.post("/close")
    def close(body: dict = Body(...)):
        prj = project_of()
        if body.get("attachment"):
            attachment = str(body["attachment"])
            key = ("edit", str(body.get("job")), attachment)
            pool = webtasks.tasks("modelzone")
            # A write may already have returned HTTP 202 while it still waits for a task thread.
            with pool.lock:
                pending = [t.future for t in pool.by_id.values()
                           if isinstance(t.key[-1], tuple) and t.key[-1][:3] == key and not t.future.done()]
            wait(pending)
            try:
                _detach(prj, body.get("job"), attachment)
            except KeyError as e:
                raise HTTPException(404, str(e))
            return dict(ok=True)
        w = worker(prj, body.get("job"), start=False)
        if w is not None:
            with _lock:
                _workers.pop((prj.root, prj.job(body.get("job")).name), None)
            w.close()
        return dict(ok=True)

    return r
