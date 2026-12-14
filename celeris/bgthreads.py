# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Background threads that end before the interpreter does.

A daemon thread still running when Python finalises is ended by pthread_exit the next time it takes the GIL. Inside a
torch call that is the destructor of the call's GIL release (pybind11::gil_scoped_release, noexcept): the forced unwind
runs into it and the process aborts ("terminate called without an active exception", exit 134, a core dump) after the
script or job has done its work - on the CPU as on the GPU. A thread cut there in a file write leaves the file cut short
(a non-atomic write) or a stray temporary file (an atomic one).

`watch(thread, stop)` registers a daemon thread; an atexit callback (atexit runs while threads still run normally, before
daemon threads are cut) calls each live thread's stop() and joins it, all within EXIT_JOIN_S. `stop_join` is the same for
one thread at the end of the function that started it (in a finally: a job that raises must not leave its threads
running into the exit). engine.Classifier2D's loader has its own hook (engine._stop_loaders_at_exit).
"""
from __future__ import annotations

import atexit
import collections
import sys
import threading
import time

EXIT_JOIN_S = 60.0              # at exit: the most time spent waiting for watched threads, all together
GONE_S = 1.0                    # after a join: the most time spent waiting for the OS threads themselves to end

_LOCK = threading.Lock()
_WATCHED: dict = {}             # thread -> stop callable (or None: joined only)
_ENDED = collections.deque(maxlen=256)  # native ids of watched threads dropped after they ended (see wait_gone)


def watch(thread: threading.Thread, stop=None) -> threading.Thread:
    """Have the interpreter's exit call stop() (if given) and join this thread first. Returns the thread."""
    with _LOCK:
        for t in [t for t in _WATCHED if not t.is_alive() and t.ident is not None]:
            _WATCHED.pop(t, None)                     # (ended ones dropped as new ones come; their OS threads
            if t.native_id is not None:               # are waited for at exit all the same)
                _ENDED.append(t.native_id)
        _WATCHED[thread] = stop
    return thread


def start(target, *, name: str, args=(), kwargs=None, stop=None) -> threading.Thread:
    """A daemon thread running target(*args, **kwargs), started and watched (see watch)."""
    th = threading.Thread(target=target, args=tuple(args), kwargs=dict(kwargs or {}), daemon=True, name=name)
    watch(th, stop)
    th.start()
    return th


def stop_join(thread: threading.Thread | None, stop=None, timeout: float | None = 30.0) -> bool:
    """stop() (if given), then wait up to timeout s for the thread to end. True: it has ended (or was never started)."""
    if stop is not None:
        try:
            stop()
        except Exception:                             # noqa: BLE001 - the join still matters
            pass
    if thread is None or thread is threading.current_thread() or thread.ident is None:
        return True
    thread.join(timeout)
    wait_gone([thread])
    return not thread.is_alive()


def wait_gone(threads, timeout: float = GONE_S, ids=()) -> None:
    """Wait until joined threads have ended in the OS too. Thread.join returns once Python releases the thread's state
    lock, while the OS thread still runs its native teardown (torch's thread-local destructors take the GIL): an
    interpreter finalising in those 5-15 ms aborts as an unjoined thread would (seen in 3 of 7 interrupted movie chains;
    0 of 8 with this wait). Linux: until /proc/self/task/<native_id> is gone, `timeout` s at most for all of them;
    elsewhere a short sleep."""
    ids = [t.native_id for t in threads
           if t is not None and t.ident is not None and not t.is_alive() and t is not threading.current_thread()
           and getattr(t, "native_id", None) is not None] + list(ids)
    if not ids:
        return
    import os
    if not os.path.isdir("/proc/self/task"):
        time.sleep(min(0.05, timeout))
        return
    end = time.monotonic() + timeout
    for i in ids:
        while os.path.exists(f"/proc/self/task/{i}") and time.monotonic() < end:
            time.sleep(0.002)


def interrupted(e: BaseException | None) -> bool:
    """An interruption (KeyboardInterrupt, cluster.Signalled, SystemExit: not an Exception) rather than an error. On
    an interruption a function only stops its threads and re-raises: the caller's cleanup comes first (a cluster node
    runner has seconds before SIGKILL to write its last catalog copy and exit.json), and the atexit callback below
    waits for the threads after it."""
    return e is not None and not isinstance(e, Exception)


def join_all(threads, stop=None, timeout: float = 30.0) -> list[str]:
    """stop() (if given), then wait for all the threads within one shared deadline. Returns the names still running."""
    if stop is not None:
        try:
            stop()
        except Exception:                             # noqa: BLE001
            pass
    end = time.monotonic() + timeout
    left = []
    for t in threads:
        if t is None or t is threading.current_thread() or t.ident is None:
            continue
        t.join(max(0.0, end - time.monotonic()))
        if t.is_alive():
            left.append(t.name)
    wait_gone(threads)
    return left


SAY_AFTER_S = 3.0               # at exit: a line when waiting for the threads takes longer than this


def stop_all(timeout: float = EXIT_JOIN_S) -> list[str]:
    """Stop and join every watched thread still running (the atexit callback). Returns the names of those still running
    after `timeout` (said on stderr)."""
    with _LOCK:
        started = [t for t in _WATCHED if t.ident is not None and t is not threading.current_thread()]
        items = [(t, s) for t, s in _WATCHED.items() if t.is_alive()]
        ended = list(_ENDED)
    for t, s in items:                                # every stop first: the threads wind down together
        if s is not None:
            try:
                s()
            except Exception:                         # noqa: BLE001
                pass
    items = [(t, s) for t, s in items if t is not threading.current_thread()]
    t0 = time.monotonic()
    end = t0 + timeout
    said = False
    for t, _ in items:
        if not said:                                  # (a line once the wait is noticeable: why the exit takes time)
            t.join(max(0.0, min(end, t0 + SAY_AFTER_S) - time.monotonic()))
            if t.is_alive() and time.monotonic() < end:
                said = True
                busy = [x.name for x, _ in items if x.is_alive()]
                try:
                    print(f"[celeris] waiting for {len(busy)} background thread(s) to end (at most "
                          f"{timeout:.0f} s): {', '.join(busy)}", file=sys.stderr, flush=True)
                except Exception:                     # noqa: BLE001 - stderr closed
                    pass
        t.join(max(0.0, end - time.monotonic()))
    wait_gone(started, ids=ended)                    # every one: also those already ended in Python (is_alive
    left = [t.name for t, _ in items if t.is_alive()]  # False) whose OS thread may still be in its teardown
    if left:
        try:
            print(f"[celeris] background thread(s) still running at exit after {timeout:.0f} s: {', '.join(left)}",
                  file=sys.stderr, flush=True)
        except Exception:                             # noqa: BLE001 - stderr closed
            pass
    return left


atexit.register(stop_all)
