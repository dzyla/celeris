# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The model-editing worker's pipes and how the dashboard waits for it (Windows: an editor op answered only after 300 s).

- The worker never leaves a read pending on its stdin pipe (_StdinRequests polls and reads only bytes that are there):
  on Windows a pending read hangs any DLL another thread loads meanwhile.
- A request unanswered for a while writes every thread's stack to the worker's log (_Inflight).
- The dashboard says at once that its worker ended (exit code and log), also when something the worker started still
  holds the pipe, and a slow answer is still received.
- A polled task's error is read (no "Future exception was never retrieved").
Everything runs on Windows too (os.pipe is an anonymous pipe there: modelzone_api.pipe_peek is PeekNamedPipe on it);
the native stdin path is checked there by test_the_windows_stdin_pipe_is_polled."""
import asyncio
import concurrent.futures
import gc
import json
import os
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import pytest

WIN = sys.platform == "win32"


def test_requests_are_read_only_when_bytes_are_there(monkeypatch):
    from celeris import modelzone as mz
    r, w = os.pipe()
    reads = []
    real_read = os.read

    def counting_read(fd, n):
        reads.append(n)
        return real_read(fd, n)
    monkeypatch.setattr(mz.os, "read", counting_read)
    from celeris.modelzone_api import pipe_peek
    req = mz._StdinRequests(1e9, fd=r, peek=pipe_peek(r))
    got = []
    th = threading.Thread(target=lambda: got.append(req.readline(1.0)))
    th.start()
    time.sleep(0.3)
    assert reads == [] and th.is_alive()           # waiting: polled, no read left pending
    os.write(w, b'{"op": "st')
    time.sleep(0.1)
    os.write(w, b'ats"}\n{"op": "coords"}\n{"op": "ra')
    th.join(5)
    assert got == ['{"op": "stats"}\n'] and all(n > 0 for n in reads)
    assert req.readline(1.0) == '{"op": "coords"}\n'
    os.write(w, b'ma"}')
    os.close(w)
    assert req.readline(1.0) == '{"op": "rama"}'   # the rest, then the end of input
    assert req.readline(1.0) == ""
    os.close(r)


def test_a_request_unanswered_for_long_writes_every_threads_stack(tmp_path):
    """Timed from the moment it was read from the pipe (a read still waiting in the queue or for a lock counts)."""
    from celeris import modelzone as mz
    log = open(tmp_path / "worker.log", "w+")
    infl = mz._Inflight(after_s=0.05, out=log, watch=False)
    k = infl.start("stats")                        # (dispatched, not yet on a thread)
    with infl.running("refine"):
        time.sleep(0.15)
        late = infl.check()
        assert sorted(op for op, _s in late) == ["refine", "stats"]
        assert infl.check() == []                  # once per request
    infl.done(k)
    assert infl.now == {}
    log.flush()
    text = (tmp_path / "worker.log").read_text()
    assert "not answered yet:" in text and "refine" in text and "Thread" in text and "File" in text
    log.close()


def test_a_bad_stacks_setting_does_not_stop_the_editor():
    r = subprocess.run([sys.executable, "-c", "import celeris.modelzone as m, celeris.modelzone_api as a; "
                        "print(m.STACKS_AFTER_S, a._stacks_after())"], capture_output=True, text=True,
                       env=dict(os.environ, CELERIS_ZONE_STACKS_S="invalid", CELERIS_DEVICE="cpu"), timeout=300)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.split() == ["120.0", "120.0"]


@pytest.mark.skipif(not WIN, reason="the Windows stdin path: PeekNamedPipe on an anonymous pipe")
def test_the_windows_stdin_pipe_is_polled():
    from celeris import modelzone as mz
    r, w = os.pipe()
    req = mz._StdinRequests(1e9, fd=r)             # (the default peek: PeekNamedPipe)
    assert req.peek is not None and req.peek() == 0
    os.write(w, b'{"op": "stats"}\r\n{"op": "co')
    assert req.readline(1.0) == '{"op": "stats"}\r\n'
    os.write(w, b'ords"}')
    os.close(w)
    assert req.readline(1.0) == '{"op": "coords"}'  # the rest, then the end (a broken pipe is the end, not an error)
    assert req.readline(1.0) == ""
    os.close(r)


def _no_peek(*_a, **_k):
    raise AssertionError("the dashboard touched the pipe its reply thread reads (on Windows: waits behind its ReadFile)")


def _worker(p, tmp_path):
    from celeris import modelzone_api as mza
    w = mza.Worker.__new__(mza.Worker)
    w.p, w.lock, w.info, w.started = p, threading.Lock(), None, time.time()
    w.log_path = str(tmp_path / "worker.log")
    (tmp_path / "worker.log").write_text("[zone] opened\nTraceback: ImportError: DLL load failed\n")
    w._opened, w._waiting, w._wlock, w._next, w._ended = threading.Event(), {}, threading.Lock(), 0, None
    threading.Thread(target=w._pump, daemon=True).start()
    return w


def test_a_worker_that_ends_while_its_pipe_stays_open_is_said_at_once(tmp_path, monkeypatch):
    """The worker exits (code 3) while a process it started still holds its output pipe: no end of the pipe, but the
    request fails within seconds with the exit code and the log, not after the time-out."""
    pidfile = tmp_path / "child.pid"
    code = ("import subprocess, sys, time\n"
            f"c = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])\n"
            f"open({str(pidfile)!r}, 'w').write(str(c.pid))\n"
            "sys.stdout.write('{\"atoms\": 1}\\n'); sys.stdout.flush()\n"
            "sys.stdin.readline(); time.sleep(0.2); sys.exit(3)\n")
    from celeris import modelzone_api as mza
    monkeypatch.setattr(mza, "pipe_peek", _no_peek)
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        w = _worker(p, tmp_path)
        t0 = time.monotonic()
        with pytest.raises(RuntimeError) as e:
            w.call(dict(op="stats"), timeout=60)
        assert time.monotonic() - t0 < 15
        assert "exit code 3" in str(e.value) and "DLL load failed" in str(e.value) and "worker.log" in str(e.value)
    finally:
        p.kill()
        try:
            os.kill(int(pidfile.read_text()), 9)
        except (OSError, ValueError):
            pass


def test_an_answer_flushed_just_before_the_worker_exits_is_kept(tmp_path, monkeypatch):
    """The worker writes its answer and exits 0 while the dashboard's reply thread is held up (here: 4.5 s in reading
    the answer): the answer is delivered, not replaced by "the process ended"."""
    from celeris import modelzone_api as mza
    code = ("import json, sys\n"
            "sys.stdout.write('{\"atoms\": 1}\\n'); sys.stdout.flush()\n"
            "q = json.loads(sys.stdin.readline())\n"
            "sys.stdout.write(json.dumps(dict(ok=True, op=q['op'], _id=q['_id'])) + '\\n'); sys.stdout.flush()\n")
    real = mza.json.loads

    def slow_loads(s, *a, **kw):
        d = real(s, *a, **kw)
        if isinstance(d, dict) and "_id" in d:
            time.sleep(4.5)
        return d
    monkeypatch.setattr(mza.json, "loads", slow_loads)
    monkeypatch.setattr(mza, "pipe_peek", _no_peek)
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        w = _worker(p, tmp_path)
        out = w.call(dict(op="save"), timeout=30)
        assert out["ok"] and out["op"] == "save"
    finally:
        p.kill()


def test_an_answer_waiting_while_the_reply_thread_is_paused_in_its_read_is_kept(tmp_path, monkeypatch):
    """The reply thread has entered its read (its clock set) and is paused there 4.5 s before reading, while the worker
    flushes its answer and exits: the answer is delivered (the drain does not take a reader that entered its read
    before the exit for one with nothing left to read)."""
    from celeris import modelzone_api as mza
    monkeypatch.setattr(mza, "pipe_peek", _no_peek)
    code = ("import json, sys\n"
            "sys.stdout.write('{\"atoms\": 1}\\n'); sys.stdout.flush()\n"
            "q = json.loads(sys.stdin.readline())\n"
            "sys.stdout.write(json.dumps(dict(ok=True, op=q['op'], _id=q['_id'])) + '\\n'); sys.stdout.flush()\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)

    class Paused:
        def __init__(self, f):
            self.f, self.n = f, 0

        def readline(self):
            self.n += 1
            if self.n == 2:                        # (the read after the opening line: paused before it reads)
                time.sleep(4.5)
            return self.f.readline()
    try:
        w = _worker(SimpleNamespace(stdin=p.stdin, stdout=Paused(p.stdout), poll=p.poll, pid=p.pid), tmp_path)
        out = w.call(dict(op="save"), timeout=30)
        assert out["ok"] and out["op"] == "save"
    finally:
        p.kill()


def test_a_slow_answer_is_still_received(tmp_path):
    """An answer 3.5 s late (more than one of _wait's 2 s steps) reaches its request, within the default time-out
    (OP_TIMEOUT_S, as the dashboard's requests have): the time-out is no measure here. With 30 s the test failed in a
    gate's GPU shard while the node stalled: the test took 313 s, and five other tests of that shard reported around
    it (other workers, other files) took 310 - 390 s each."""
    from celeris import modelzone_api as mza
    code = ("import json, sys, time\n"
            "sys.stdout.write('{\"atoms\": 1}\\n'); sys.stdout.flush()\n"
            "q = json.loads(sys.stdin.readline()); time.sleep(3.5)\n"
            "sys.stdout.write(json.dumps(dict(ok=True, op=q['op'], _id=q['_id'])) + '\\n'); sys.stdout.flush()\n"
            "sys.stdin.readline()\n")
    p = subprocess.Popen([sys.executable, "-c", code], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        w = _worker(p, tmp_path)
        out = w.call(dict(op="numbers"), timeout=mza.OP_TIMEOUT_S)
        assert out["ok"] and out["op"] == "numbers" and w._ended is None
    finally:
        p.kill()


def test_a_polled_tasks_error_is_read():
    """A poll that times out leaves asyncio's copy of the task's future; when the task then fails, that copy's error is
    read - before, asyncio logged "Future exception was never retrieved" with the whole traceback."""
    from celeris import webtasks
    seen = []
    loop = asyncio.new_event_loop()
    loop.set_exception_handler(lambda _l, ctx: seen.append(ctx.get("message", "")))

    async def go():
        cf = concurrent.futures.Future()
        r = await webtasks.Tasks.wait(SimpleNamespace(future=cf), 0.05)
        cf.set_exception(TimeoutError("the model editing process did not answer stats in 300 s"))
        await asyncio.sleep(0.1)
        return r
    try:
        assert loop.run_until_complete(go()) is False
        gc.collect()
        loop.run_until_complete(asyncio.sleep(0.05))
        gc.collect()
    finally:
        loop.close()
    assert not [m for m in seen if "never retrieved" in m]
