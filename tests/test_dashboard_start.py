# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Starting the dashboard ends in a page that answers, and opening a project is never silent (dashboards.py; a report on
Windows: "the website opens but I cannot change the project. click and nothing happens").

- A start finds this account's dashboard already serving the port: it opens that one (no second dashboard on the next
  port); one that does not answer is named with how to end it; --replace ends it and starts here.
- An open of a project another dashboard serves is refused (409) with that dashboard's address and whether it answers;
  a stale owner record (its dashboard no longer listens: Windows reuses pids) does not refuse it.
- A dashboard started with a folder that holds no project shows the start page, not "waiting for the connection".
- Ctrl+C stops it with two lines and exit status 0, not uvicorn's re-raised KeyboardInterrupt traceback.
- Without exec (Windows, macOS) the dashboard runs under a supervisor that starts it again after an update's restart, so
  the command keeps running in its window.

    CELERIS_DEVICE=cpu pytest -q tests/test_dashboard_start.py
"""
import json
import os
import signal
import socket
import subprocess
import sys
import time

import pytest

from celeris import catalogdb, dashboards, selfupdate, webapp
from celeris.project import Project

posix_only = pytest.mark.skipif(not hasattr(signal, "SIGSTOP"), reason="SIGSTOP stands for a stuck dashboard")


def _has_pidfd() -> bool:
    """Whether this system can hold a process by a pidfd (Linux >= 5.3; not RHEL / Rocky 8's 4.18 kernel, not macOS):
    without one a dashboard is never signalled and the user is told to end it by hand (test_no_stable_handle_no_signal)."""
    try:
        os.close(dashboards._pidfd_open(os.getpid()))
        return True
    except OSError:
        return False


ends_processes = pytest.mark.skipif(not _has_pidfd(), reason="no pidfd here: another dashboard is ended by hand")


def _port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _env(tmp_path):
    return dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]),
                CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_GPU_LOCKS="off", CELERIS_DEVICE="cpu",
                CELERIS_UPDATE_CHECK="off", CUDA_VISIBLE_DEVICES="", CELERIS_WEB_NO_PASSWORD="1",
                CELERIS_ACCEPT_LICENSE="1")


def _start(tmp_path, port, *extra, workdir="w"):
    return subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--workdir",
                             str(tmp_path / workdir), *extra], env=_env(tmp_path), cwd=str(tmp_path),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)


def _wait_answers(port, wait=90):
    t0 = time.time()
    while time.time() - t0 < wait:
        how, info = dashboards.ping(f"http://127.0.0.1:{port}", timeout=2)
        if how == "answers" and info:
            return info
        time.sleep(0.3)
    raise AssertionError(f"no dashboard answered on {port}")


def _end(pr):
    if os.name == "nt":                     # (the venv launcher and the supervisor: end the whole tree)
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(pr.pid)], capture_output=True)
    if pr.poll() is None:
        try:
            os.kill(pr.pid, signal.SIGCONT)
        except (OSError, AttributeError):
            pass
        pr.terminate()
        try:
            pr.wait(30)
        except subprocess.TimeoutExpired:
            pr.kill()
            pr.wait(10)


def test_ping_is_public_and_names_the_process(tmp_path):
    from fastapi.testclient import TestClient
    os.makedirs(tmp_path / "w")
    app = webapp.create(str(tmp_path / "w"), password="pw-123456", port=8765)
    r = TestClient(app).get("/api/ping")
    assert r.status_code == 200 and r.json() == dict(app="celeris", pid=os.getpid(), port=8765)
    assert dashboards.ping(f"http://127.0.0.1:{_port()}", timeout=3)[0] == "closed"     # (nothing listens there)


def test_a_start_without_a_project_shows_the_start_page(tmp_path):
    from fastapi.testclient import TestClient
    app = webapp.create(str(tmp_path / "w"), project_dir=str(tmp_path / "no_such_project"))
    d = TestClient(app).get("/api/project").json()
    assert d["root"] is None and d["jobs"] == [] and d["missing"] == str(tmp_path / "no_such_project")


def test_a_second_start_opens_the_running_dashboard(tmp_path):
    port = _port()
    first = _start(tmp_path, port)
    try:
        pid = _wait_answers(port)["pid"]       # (first.pid on Linux; a supervised child on Windows / macOS)
        second = _start(tmp_path, port, "--project", str(tmp_path / "no_project_here"), workdir="w2")
        out = second.communicate(timeout=120)[0]
        assert second.returncode == 0, out
        assert f"already running at http://127.0.0.1:{port}/project (process {pid}" in out, out
        replacement = "--replace" if dashboards.supports_replace() else "by hand"
        assert replacement in out and "There is no Celeris project in" in out, out
        assert "Celeris dashboard on" not in out, out                  # (no second dashboard on the next port)
        assert first.poll() is None
    finally:
        _end(first)
    if selfupdate.uses_exec():              # (ended by SIGTERM: its own shutdown; Windows' taskkill leaves the record,
        names = os.listdir(tmp_path / "cfg" / "dashboard")             # which running() drops once its process is gone)
        assert not [n for n in names if n.startswith("running-")], names   # (its record goes with it)


@pytest.mark.skipif(not selfupdate.uses_exec(), reason="Ctrl+C reaches the supervised child on Windows / macOS")
def test_ctrl_c_stops_the_dashboard_without_a_traceback(tmp_path):
    port = _port()
    pr = _start(tmp_path, port)
    try:
        _wait_answers(port)
        pr.send_signal(signal.SIGINT)       # (Ctrl+C in its window: uvicorn shuts down, then re-raises the signal)
        out = pr.communicate(timeout=60)[0]
    finally:
        _end(pr)
    assert pr.returncode == 0, out
    assert "Traceback" not in out and "KeyboardInterrupt" not in out, out
    assert "Stopping the dashboard" in out and out.rstrip().endswith("Dashboard stopped."), out
    assert not [n for n in os.listdir(tmp_path / "cfg" / "dashboard") if n.startswith("running-")]


def test_a_start_on_a_served_project_does_not_advise_another_port(tmp_path):
    """A start with its own --port on a project another dashboard of the account serves: the conflict is the project,
    so "give it another port with --port" (which it did) is not the advice."""
    prj = Project(str(tmp_path / "p"))
    port = _port()
    first = _start(tmp_path, port, "--project", prj.root)
    try:
        _wait_answers(port)
        t0 = time.time()
        while catalogdb.other_dashboard(prj.root) is None and time.time() - t0 < 30:
            time.sleep(0.2)
        second = _start(tmp_path, _port(), "--project", prj.root, workdir="w2")
        out = second.communicate(timeout=120)[0]
        assert second.returncode == 0, out
        assert f"already running at http://127.0.0.1:{port}/project" in out, out
        assert "another port with --port" not in out and "one dashboard works on a project at a time" in out, out
        assert "--second" not in out, out
        replacement = "--replace" if dashboards.supports_replace() else "by hand"
        assert replacement in out and "Celeris dashboard on" not in out, out
    finally:
        _end(first)


@posix_only
@ends_processes
def test_a_stuck_dashboard_is_named_and_replace_ends_it(tmp_path, monkeypatch):
    port = _port()
    first = _start(tmp_path, port)
    third = None
    try:
        _wait_answers(port)
        monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
        with dashboards.starting(wait=20):  # (its start finished: the start lock given back - dashboards.starting)
            pass
        os.kill(first.pid, signal.SIGSTOP)                             # (stuck: the port accepts, nothing answers)
        second = _start(tmp_path, port, workdir="w2")
        out = second.communicate(timeout=120)[0]
        assert second.returncode == 1, out
        assert f"process {first.pid}" in out and "does not answer" in out and f"kill {first.pid}" in out, out
        assert "--replace" in out and "Celeris dashboard on" not in out, out
        third = _start(tmp_path, port, "--replace", workdir="w3")
        t0 = time.time()                    # (the stopped one, continued to take its TERM, may answer once more)
        while _wait_answers(port)["pid"] != third.pid and time.time() - t0 < 60:
            time.sleep(0.3)
        assert _wait_answers(port)["pid"] == third.pid
        first.wait(30)                                                 # (ended by the replace)
    finally:
        _end(first)
        if third is not None:
            _end(third)


@posix_only
def test_open_names_the_dashboard_that_serves_the_project(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))    # (the other one is this account's: proven)
    prj = Project(str(tmp_path / "p"))
    port = _port()
    other = _start(tmp_path, port, "--project", prj.root)
    try:
        _wait_answers(port)
        t0 = time.time()
        while catalogdb.other_dashboard(prj.root) is None and time.time() - t0 < 30:
            time.sleep(0.2)
        os.makedirs(tmp_path / "w2", exist_ok=True)
        app = webapp.create(str(tmp_path / "w2"), password="acct-pw-123")
        c = TestClient(app, headers={"X-Celeris-Password": "acct-pw-123"})   # (the dashboard's own login: the account)
        r = c.post("/api/project/open", json=dict(root=prj.root))
        assert r.status_code == 409, r.text
        d = r.json()
        served = _wait_answers(port)["pid"]    # (other.pid where updates restart by exec - Linux; without /proc, macOS,
        #                                         the dashboard is selfupdate.supervise's child and serves under its pid)
        assert d["other"] == dict(url=f"http://127.0.0.1:{port}/project", pid=served, answers=True, own=True,
                                  end=f"kill {served}", port=port, can_stop=True), d
        assert "open in another of your Celeris dashboards" in d["detail"] and "stop it" in d["detail"], d
        os.kill(served, signal.SIGSTOP)
        try:
            r = c.post("/api/project/open", json=dict(root=prj.root))
        finally:
            os.kill(served, signal.SIGCONT)
        d = r.json()
        assert r.status_code == 409 and d["other"]["answers"] is False and d["other"]["own"] is True, d
        assert "not responding" in d["detail"], d                      # (stuck, but proven its own: still offered)
    finally:
        _end(other)


def test_a_stale_owner_record_does_not_refuse_the_open(tmp_path):
    """The record's pid runs (reused), but nothing of it listens on the record's port any more."""
    from fastapi.testclient import TestClient
    prj = Project(str(tmp_path / "p"))
    sleeper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        rec = dict(host=catalogdb._host(), pid=sleeper.pid, start=catalogdb._proc_start(sleeper.pid), time=time.time(),
                   url=f"http://127.0.0.1:{_port()}/project", user=catalogdb._user(), since=time.time(), beat=time.time())
        (tmp_path / "p" / catalogdb.OWNER).write_text(json.dumps(rec), encoding="utf-8")
        assert catalogdb.other_dashboard(prj.root)["pid"] == sleeper.pid
        r = TestClient(webapp.create(str(tmp_path / "w"))).post("/api/project/open", json=dict(root=prj.root))
        assert r.status_code == 200 and r.json()["root"] == prj.root, r.text
        assert catalogdb.other_dashboard(prj.root) is None             # (the stale record is gone)
    finally:
        sleeper.kill()
        sleeper.wait()


def test_a_record_older_than_its_pids_process_is_not_that_process(tmp_path):
    """Windows records had no start time: a pid reused by a later process read as the dashboard still running."""
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        rec = dict(host=catalogdb._host(), pid=p.pid, start=None)
        assert catalogdb._alive(dict(rec, since=time.time()))                  # (written after it started: may be it)
        assert not catalogdb._alive(dict(rec, since=time.time() - 3600))      # (written before it started: not it)
        assert catalogdb._alive(rec)                                           # (no time at all: as before)
    finally:
        p.kill()
        p.wait()


def test_supervisor_starts_the_dashboard_again_after_an_update(tmp_path, capsys):
    child = tmp_path / "child.py"
    out = tmp_path / "out.json"
    child.write_text(f"""
import json, os, sys
sys.path.insert(0, {os.getcwd()!r})
from celeris import selfupdate
state = selfupdate.take_restart_state()
if not state:
    selfupdate.uses_exec = lambda: False            # (as on Windows: no exec)
    selfupdate.restart(dict(auto=True, open_project="/x"))
with open({str(out)!r}, "w") as f:
    json.dump(dict(state=state, supervised=bool(os.environ.get(selfupdate.SUPERVISOR_ENV))), f)
sys.exit(0)
""", encoding="utf-8")
    code = selfupdate.supervise([sys.executable, str(child)])
    assert code == 0
    assert json.loads(out.read_text(encoding="utf-8")) == dict(state=dict(auto=True, open_project="/x"), supervised=True)
    assert "Restarting the dashboard" in capsys.readouterr().out


def test_supervisor_ends_with_the_dashboard(tmp_path, capsys):
    assert selfupdate.supervise([sys.executable, "-c", "import sys; sys.exit(1)"]) == 1
    assert capsys.readouterr().out == ""                               # (1: the dashboard said why itself)
    assert selfupdate.supervise([sys.executable, "-c", "import sys; sys.exit(15)"]) == 15
    assert "was stopped (exit code 15)" in capsys.readouterr().out
    assert selfupdate.needs_supervisor() == (not selfupdate.uses_exec())


# ---------------------------------------------------------------------------------------------- trust
class _FakeDashboard:
    """An HTTP server that answers /api/ping like a dashboard (pid of its choice, no proof) and logs every request:
    stands for another account's server, or one a forged owner record names."""

    def __init__(self, pid, mode="answer", proof="0" * 64):
        import http.server
        import threading
        self.requests = []
        outer = self

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                outer.requests.append(self.path)
                if mode == "silent":
                    time.sleep(10)
                    return
                body = json.dumps(dict(app="celeris", pid=pid, port=outer.port, proof=proof)).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        self.srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.port = self.srv.server_address[1]
        self.base = f"http://127.0.0.1:{self.port}"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def _sleeper():
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])


def _args(port, **kw):
    import argparse
    return argparse.Namespace(**dict(dict(port=port, open_browser=True, replace=False, page="/project"), **kw))


def test_a_forged_owner_record_gets_no_login_link_and_nothing_ended(tmp_path, monkeypatch, capsys):
    """A project's .catalog-owner.json (in a folder others may write) names a server and a process of this account:
    the start names the address as text and ends; no browser, no login link, no signal - with or without --replace."""
    import webbrowser
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url))
    prj = Project(str(tmp_path / "p"))
    victim = _sleeper()
    fake = _FakeDashboard(victim.pid)
    try:
        rec = dict(host=catalogdb._host(), pid=victim.pid, start=catalogdb._proc_start(victim.pid), time=time.time(),
                   url=fake.base + "/project", user=catalogdb._user(), since=time.time(), beat=time.time())
        (tmp_path / "p" / catalogdb.OWNER).write_text(json.dumps(rec), encoding="utf-8")
        for replace in (False, True):
            code = webapp._hand_over(_args(_port(), replace=replace), "pw-123456", prj.root, "http")
            out = capsys.readouterr().out
            assert code == 1, out
            assert fake.base in out and "One dashboard works on a project at a time" in out, out
            assert ("--replace ends only your own dashboards" in out) == dashboards.supports_replace(), out
        assert opened == [] and not any("login" in r or "token" in r for r in fake.requests), (opened, fake.requests)
        assert victim.poll() is None                                   # (never signalled)
    finally:
        fake.close()
        victim.kill()
        victim.wait()


def _private_record(tmp_path, pid, base, key="k" * 48, port=None):
    d = tmp_path / "cfg" / "dashboard"
    d.mkdir(parents=True, exist_ok=True)
    port = port or _port()
    rec = dict(pid=pid, start=catalogdb._proc_start(pid), port=port, listen="127.0.0.1", base=base, key=key,
               time=time.time())
    (d / f"running-{dashboards._host_tag()}-{port}.json").write_text(json.dumps(rec), encoding="utf-8")
    return rec


def test_replace_ends_only_a_dashboard_proven_this_accounts(tmp_path, monkeypatch, capsys):
    """Even a record in this account's private folder is not enough: a process of this account that answers without
    the record key's proof, or does not answer and is no dashboard, or another account's process, is never ended."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    victim = _sleeper()
    fake, silent = _FakeDashboard(victim.pid), _FakeDashboard(victim.pid, mode="silent")
    try:
        rec = _private_record(tmp_path, victim.pid, fake.base)
        assert dashboards.verify(rec) is None                           # (answers, but no proof of the key)
        code = webapp._hand_over(_args(rec["port"], replace=True), "pw-123456", None, "http")
        assert code is None and victim.poll() is None, capsys.readouterr().out
        rec2 = _private_record(tmp_path, victim.pid, silent.base)
        if dashboards._names_celeris(victim.pid) is False:             # (Linux: its command line is no dashboard's)
            assert dashboards.verify(rec2) is None
        if hasattr(os, "getuid") and os.getuid() != 0 and os.path.exists("/proc/1"):
            other = _private_record(tmp_path, 1, fake.base)             # (another account's process: init)
            assert dashboards.owned_by_me(1) is False and dashboards.verify(other) is None
        assert dashboards.owned_by_me(victim.pid) is True and dashboards.owned_by_me(os.getpid()) is True
        assert victim.poll() is None
    finally:
        fake.close()
        silent.close()
        victim.kill()
        victim.wait()


def test_stop_never_signals_a_reused_pid(tmp_path):
    victim = _sleeper()
    try:
        start = catalogdb._proc_start(victim.pid)
        rec = dict(pid=victim.pid, start=(start or 0) + 1, time=time.time())  # (not it)
        # True: the pid is another process now; where no process start can be read (macOS) stop cannot tell and
        # refuses (False) - never a signal either way
        assert dashboards.stop(rec, wait=1) is (start is not None) and victim.poll() is None
    finally:
        victim.kill()
        victim.wait()


def test_two_starts_at_once_serve_once(tmp_path):
    port = _port()
    a, b = _start(tmp_path, port), _start(tmp_path, port, workdir="w2")
    try:
        _wait_answers(port)
        t0 = time.time()
        while a.poll() is None and b.poll() is None and time.time() - t0 < 90:
            time.sleep(0.2)
        ended, serving = (a, b) if a.poll() is not None else (b, a)
        out = ended.communicate(timeout=30)[0]
        assert ended.returncode == 0 and "already running" in out, out
        assert serving.poll() is None
        recs = [n for n in os.listdir(tmp_path / "cfg" / "dashboard") if n.startswith("running-")]
        assert len(recs) == 1, recs
    finally:
        _end(a)
        _end(b)


@pytest.mark.parametrize("slow", ["claim", "checks"])
def test_concurrent_opens_leave_one_claim(tmp_path, monkeypatch, slow):
    """Open A, then B while A is claiming: both are served and claimed, B (asked for last) is the project of calls
    naming none; closing A releases its claim (before multi-project serving: A stayed claimed, unserved).
    slow "checks": A's request checks (its users, looked at before the open is numbered) take longer than the time
    to B's request - an open was numbered after them, so B got the earlier number and A stayed the most recent (seen
    on a loaded CI runner, where the first request's checks took over 0.3 s)."""
    from fastapi.testclient import TestClient
    import threading
    from celeris import users
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    pa, pb = Project(str(tmp_path / "a")), Project(str(tmp_path / "b"))
    orig, orig_users = catalogdb.claim, users.has_users

    def slow_claim(root, *a, **k):
        if os.path.abspath(root) == pa.root and slow == "claim":
            time.sleep(1.0)
        return orig(root, *a, **k)

    def slow_users(root, *a, **k):
        if os.path.abspath(str(root)) == pa.root and slow == "checks":
            time.sleep(0.6)
        return orig_users(root, *a, **k)
    monkeypatch.setattr(catalogdb, "claim", slow_claim)
    monkeypatch.setattr(users, "has_users", slow_users)
    app = webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV]))
    c = TestClient(app)
    out = {}
    ta = threading.Thread(target=lambda: out.__setitem__("a", c.post("/api/project/open", json=dict(root=pa.root))))
    ta.start()
    time.sleep(0.3)
    rb = c.post("/api/project/open", json=dict(root=pb.root))
    ta.join(30)
    assert rb.status_code == 200 and rb.json()["root"] == pb.root, rb.text
    assert out["a"].status_code == 200 and out["a"].json()["root"] == pa.root
    assert c.get("/api/project").json()["root"] == pb.root
    mine = lambda r: (catalogdb._read_json(os.path.join(r, catalogdb.OWNER)) or {}).get("pid") == os.getpid()   # noqa: E731
    assert mine(pb.root) and mine(pa.root)
    assert c.post("/api/project/close", json=dict(root=pa.root)).status_code == 200
    assert mine(pb.root) and not mine(pa.root)
    assert set(app.state.serving) == {pb.root}
    webapp.stop_background()


@pytest.mark.parametrize("held", ["claim", "after_place"])
def test_a_repeated_open_joining_a_running_one_is_the_most_recent(tmp_path, monkeypatch, held):
    """Open A (number 1), open B (2), open A again (3) while A's first open still runs: the third request joins the
    first one's task, and A - clicked last - is the project of calls naming none. The joined task kept number 1, so B
    stayed the most recent. held: where A's first open waits until the third has joined - in its claim (before it is
    placed; B's open waits for that claim) or after it was placed (its "serving" log line; B is served meanwhile).
    The joining request answers within FIRST_WAIT_S (202) also while A's claim holds switch_lock: it records its number
    without waiting for that lock (it used to wait in a worker thread for the claim)."""
    from fastapi.testclient import TestClient
    import threading
    from celeris import webtasks
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    pa, pb = Project(str(tmp_path / "a")), Project(str(tmp_path / "b"))
    gate, starts = threading.Event(), {pa.root: [], pb.root: []}
    orig_claim, orig_log, orig_start = catalogdb.claim, webapp.App._log, webtasks.Tasks.start

    def held_claim(root, *a, **k):
        if os.path.abspath(root) == pa.root and held == "claim":
            gate.wait(30)
        return orig_claim(root, *a, **k)

    def held_log(self, *a):
        line = " ".join(str(x) for x in a)
        if held == "after_place" and line.startswith(f"[projects] serving {pa.root}"):
            gate.wait(30)
        return orig_log(self, *a)

    def counted_start(self, key, *a, **k):
        t = orig_start(self, key, *a, **k)
        if key[0] == "open":
            starts[json.loads(key[1])[0]].append(t)
        return t
    monkeypatch.setattr(catalogdb, "claim", held_claim)
    monkeypatch.setattr(webapp.App, "_log", held_log)
    monkeypatch.setattr(webtasks.Tasks, "start", counted_start)
    app = webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV]))
    c = TestClient(app)
    out, threads = {}, []

    def ask(name, root, polls=False):                    # (polls: the page's header - a 202 after FIRST_WAIT_S)
        h = {"X-Celeris-Tasks": "1"} if polls else {}
        th = threading.Thread(target=lambda: out.__setitem__(name, c.post("/api/project/open", json=dict(root=root),
                                                                           headers=h)))
        th.start()
        threads.append(th)

    def until(cond):
        t_end = time.time() + 20
        while not cond() and time.time() < t_end:
            time.sleep(0.02)
        assert cond()
    try:
        ask("a1", pa.root)
        until(lambda: len(starts[pa.root]) == 1)
        if held == "after_place":                        # (A placed, then held: A is the most recent so far)
            until(lambda: pa.root in app.state.serving)
        ask("b", pb.root)
        until(lambda: len(starts[pb.root]) == 1)        # (B's open numbered and started)
        if held == "after_place":
            threads[-1].join(30)
            assert out["b"].status_code == 200 and c.get("/api/project").json()["root"] == pb.root
        t3 = time.time()
        ask("a3", pa.root, polls=True)
        until(lambda: len(starts[pa.root]) == 2)
        assert starts[pa.root][1] is starts[pa.root][0]  # (the third open joined the first one's task)
        threads[-1].join(webtasks.FIRST_WAIT_S + 2.0)    # (answers as the first open: 202 after FIRST_WAIT_S, while
        assert not threads[-1].is_alive(), "the joined open waited for switch_lock"   # A's claim holds switch_lock)
        assert out["a3"].status_code == 202 and time.time() - t3 < webtasks.FIRST_WAIT_S + 2.0
        if held == "claim":                              # (more clicks while the claim holds switch_lock: one thread
            for k in (4, 5, 6):                          # waits for it - not one more start per click)
                ask(f"a{k}", pa.root, polls=True)
            until(lambda: len(starts[pa.root]) == 5)
            waiting = [th for th in threading.enumerate() if th.name == "open-joined"]
            assert len(waiting) == 1, waiting
    finally:
        gate.set()
    for th in threads:
        th.join(30)
    for t in starts[pa.root] + starts[pb.root]:
        t.future.result(30)
    assert pa.root in app.state.serving and pb.root in app.state.serving
    assert c.get("/api/project").json()["root"] == pa.root
    webapp.stop_background()


def test_a_joined_open_answers_when_its_ordering_hint_fails(tmp_path, monkeypatch):
    """The joining request's on_join (the newer open's number: _joined_open) is a hint for the order only: when it
    raises, the request still joins the running open and answers as it does (202, then the open's result), not 500."""
    from fastapi.testclient import TestClient
    import threading
    from celeris import moviejobs, webtasks
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    pa = Project(str(tmp_path / "a"))
    gate, starts = threading.Event(), []
    orig_claim, orig_start, orig_wsl = catalogdb.claim, webtasks.Tasks.start, moviejobs._wsl

    def held_claim(root, *a, **k):
        if os.path.abspath(root) == pa.root:
            gate.wait(30)
        return orig_claim(root, *a, **k)

    def counted_start(self, key, *a, **k):
        t = orig_start(self, key, *a, **k)
        if key[0] == "open":
            starts.append(t)
        return t

    def wsl(path):                                       # (fails only in the hint: the open's own steps use it too)
        if sys._getframe(1).f_code.co_name == "_joined_open":
            raise RuntimeError("hint failed")
        return orig_wsl(path)
    monkeypatch.setattr(catalogdb, "claim", held_claim)
    monkeypatch.setattr(webtasks.Tasks, "start", counted_start)
    monkeypatch.setattr(moviejobs, "_wsl", wsl)
    app = webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV]))
    c = TestClient(app)
    out = {}
    H = {"X-Celeris-Tasks": "1"}
    first = threading.Thread(target=lambda: out.__setitem__("a1", c.post("/api/project/open", json=dict(root=pa.root),
                                                                          headers=H)))
    try:
        first.start()
        t_end = time.time() + 20
        while not starts and time.time() < t_end:
            time.sleep(0.02)
        r = c.post("/api/project/open", json=dict(root=pa.root), headers=H)
        assert len(starts) == 2 and starts[1] is starts[0]
        assert r.status_code == 202, r.text
    finally:
        gate.set()
    first.join(30)
    assert starts[0].future.result(30) == dict(root=pa.root)
    assert c.get(f"/api/task?id={r.json()['task']}").json() == dict(root=pa.root)
    assert c.get("/api/project").json()["root"] == pa.root
    webapp.stop_background()


def test_a_supervised_restart_keeps_the_port_it_served(tmp_path):
    """The port a supervised dashboard chose (a fallback one) is in its own environment only: the restart state
    carries it, and the restarted dashboard serves there again (webapp.main reads restart_state["port"])."""
    child, out = tmp_path / "child.py", tmp_path / "out.json"
    child.write_text(f"""
import json, os, sys
sys.path.insert(0, {os.getcwd()!r})
from celeris import selfupdate
state = selfupdate.take_restart_state()
if not state:
    os.environ["CELERIS_WEB_PORT"] = "8766"            # (8765 was taken: the start moved on)
    selfupdate.uses_exec = lambda: False
    selfupdate.restart(dict(auto=False))
with open({str(out)!r}, "w") as f:
    json.dump(state, f)
""", encoding="utf-8")
    assert selfupdate.supervise([sys.executable, str(child)], env=dict(os.environ, CELERIS_WEB_PORT="8765")) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["port"] == 8766


def test_the_supervised_child_never_imports_from_the_start_folder(tmp_path, monkeypatch):
    """Started in a folder others may write, with a celeris/ planted there: the supervisor's child runs in this
    account's home with PYTHONSAFEPATH, every path option absolute."""
    planted = tmp_path / "shared"
    (planted / "celeris").mkdir(parents=True)
    marker = tmp_path / "planted_ran"
    (planted / "celeris" / "__init__.py").write_text(f"open({str(marker)!r}, 'w').close()\n", encoding="utf-8")
    (planted / "celeris" / "webapp.py").write_text("", encoding="utf-8")
    monkeypatch.chdir(planted)
    here = os.path.dirname(os.path.dirname(os.path.abspath(webapp.__file__)))
    monkeypatch.setenv("PYTHONPATH", here)
    a = _args(8765, project="proj", workdir="celeris_web", password_file="", ssl_certfile="", ssl_keyfile="",
              host="127.0.0.1", accept_license=False, open_browser=False)
    cmd, env, cwd = webapp._supervised_command(a)
    assert cmd[1:3] == ["-m", "celeris.webapp"] and env["PYTHONSAFEPATH"] == "1" and cwd == os.path.expanduser("~")
    assert cmd[cmd.index("--project") + 1] == str(planted / "proj")
    assert cmd[cmd.index("--workdir") + 1] == str(planted / "celeris_web")
    probe = [sys.executable, "-m", "celeris.dashboards"]               # (as the child imports celeris: from where?)
    assert selfupdate.supervise(probe, env, cwd=cwd) == 0
    assert selfupdate.supervise(probe, env, cwd=str(planted)) == 0     # (PYTHONSAFEPATH alone already keeps it out)
    assert not marker.exists()


# ---------------------------------------------------------------------------------------------- owner records, links
def test_a_record_copying_a_real_dashboards_pid_gets_no_link(tmp_path, monkeypatch, capsys):
    """The project's owner record names this account's real, proven dashboard's pid but another port (a server of
    someone else's): the 409 shows that address as text (own False) - a link would take the browser, and its cookies,
    there - and a start names it without a login link."""
    import webbrowser
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    opened = []
    monkeypatch.setattr(webbrowser, "open", lambda url, *a, **k: opened.append(url))
    port = _port()
    real = _start(tmp_path, port)
    fake = None
    try:
        pid = _wait_answers(port)["pid"]
        assert dashboards.verified(pid=pid)[0]["base"] == f"http://127.0.0.1:{port}"
        fake = _FakeDashboard(pid)
        prj = Project(str(tmp_path / "p"))
        rec = dict(host=catalogdb._host(), pid=pid, start=catalogdb._proc_start(pid), time=time.time(),
                   url=fake.base + "/project", user=catalogdb._user(), since=time.time(), beat=time.time())
        (tmp_path / "p" / catalogdb.OWNER).write_text(json.dumps(rec), encoding="utf-8")
        r = TestClient(webapp.create(str(tmp_path / "w2"))).post("/api/project/open", json=dict(root=prj.root))
        d = r.json()
        assert r.status_code == 409 and d["other"]["own"] is False and d["other"]["url"] == fake.base + "/project", d
        assert "port" not in d["other"], d                               # (nothing the page could ask to stop)
        assert "may belong to another user account" in d["detail"]
        code = webapp._hand_over(_args(_port()), "pw-123456", prj.root, "http")
        out = capsys.readouterr().out
        assert code == 1 and fake.base in out and opened == [], out
        assert not any("token" in q for q in fake.requests), fake.requests
    finally:
        if fake is not None:
            fake.close()
        _end(real)


def test_a_non_ascii_proof_is_refused_cleanly(tmp_path, monkeypatch):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    victim = _sleeper()
    fake = _FakeDashboard(victim.pid, proof="\u00e9" * 64)
    try:
        assert dashboards.verify(_private_record(tmp_path, victim.pid, fake.base)) is None
    finally:
        fake.close()
        victim.kill()
        victim.wait()


def test_the_start_lock_is_held_by_the_system(tmp_path, monkeypatch):
    """Exclusive while held (a second start waits, then refuses - never goes on without it); a holder that ends in any
    way has given it back; the file stays (nothing to delete, no stale lock to take over)."""
    import threading
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    inside, go = threading.Event(), threading.Event()

    def holder():
        with dashboards.starting():
            inside.set()
            go.wait(20)
    th = threading.Thread(target=holder)
    th.start()
    assert inside.wait(10)
    said = []
    with pytest.raises(dashboards.StartBusy, match="has not finished"):
        with dashboards.starting(wait=2.5, say=said.append):
            raise AssertionError("entered while another start held the lock")
    assert said and "is under way" in said[0]
    go.set()
    th.join(10)
    with dashboards.starting(wait=2):
        pass
    child = subprocess.Popen([sys.executable, "-c", "import sys, time; sys.path.insert(0, %r)\n"
                              "from celeris import dashboards\n"
                              "with dashboards.starting():\n    print('in', flush=True); time.sleep(60)" % os.getcwd()],
                             env=dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path / "cfg")), stdout=subprocess.PIPE,
                             text=True)
    try:
        assert child.stdout.readline().strip() == "in"
        with pytest.raises(dashboards.StartBusy):
            with dashboards.starting(wait=0.5):
                pass
        child.kill()                                                    # (ended without letting go)
        child.wait()
        t0 = time.time()
        with dashboards.starting(wait=5):
            assert time.time() - t0 < 2
    finally:
        if child.poll() is None:
            child.kill()
            child.wait()
    assert any(n.startswith("start-") for n in os.listdir(tmp_path / "cfg" / "dashboard"))


def test_a_read_in_flight_never_undoes_a_switch(tmp_path, monkeypatch):
    """A request reading project A (its Project still being made) while B is opened: B is the project of calls naming
    none after, both are claimed and served (a read never changes the served set: before, a read in flight wrote A
    back as the open project)."""
    from fastapi.testclient import TestClient
    import threading
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    pa, pb = Project(str(tmp_path / "a")), Project(str(tmp_path / "b"))
    orig = Project.__init__

    def slow_init(self, root, *aa, **kw):
        if os.path.abspath(root) == pa.root:
            time.sleep(1.5)                                             # (A's Project being made)
        return orig(self, root, *aa, **kw)
    monkeypatch.setattr(Project, "__init__", slow_init)
    app = webapp.create(str(tmp_path / "w"), project_dir=pa.root, served=True, port=int(os.environ[webapp.PORT_ENV]))
    c = TestClient(app)
    th = threading.Thread(target=lambda: c.get("/api/project/learn"))   # (a read through _prj on A)
    th.start()
    time.sleep(0.3)
    r = c.post("/api/project/open", json=dict(root=pb.root))
    th.join(30)
    assert r.status_code == 200, r.text
    assert c.get("/api/project").json()["root"] == pb.root
    mine = lambda r: (catalogdb._read_json(os.path.join(r, catalogdb.OWNER)) or {}).get("pid") == os.getpid()   # noqa: E731
    assert mine(pb.root) and mine(pa.root) and set(app.state.serving) == {pa.root, pb.root}
    webapp.stop_background()


def test_an_error_in_a_window_made_for_it_waits_for_enter():
    asked = []
    ours = [r"C:\x\celeris-web.exe", r"C:\x\venv\Scripts\python.exe", r"C:\py\python.exe"]
    assert dashboards.started_without_a_shell(ours)
    assert not dashboards.started_without_a_shell(ours + [r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe"])
    assert not dashboards.started_without_a_shell([])
    assert webapp._keep_window_on_error(1, ours, asked.append, interactive=True) and asked
    assert not webapp._keep_window_on_error(0, ours, asked.append, interactive=True)            # (no error)
    assert not webapp._keep_window_on_error(0xC000013A, ours, asked.append, interactive=True)   # (Ctrl+C)
    assert not webapp._keep_window_on_error(1, ours + ["cmd.exe"], asked.append, interactive=True)
    assert len(asked) == 1


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_windows_private_folder_and_files(tmp_path, monkeypatch):
    """Native: a config folder others may change (also through an inherit-only entry) or read is given its private list
    before anything secret is written in it; the password then made there has no entry for anyone else; a record file
    whose own list lets others change it is not believed."""
    from celeris import webauth, winacl
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    d = tmp_path / "cfg" / "dashboard"
    d.mkdir(parents=True)
    for grant in ("*S-1-1-0:(OI)(IO)(W)", "*S-1-1-0:(OI)(CI)(R)"):      # (Everyone: inherit-only write; read)
        subprocess.run(["icacls", str(d), "/grant", grant], capture_output=True, check=True)
        why = winacl.problem(str(d))
        assert "S-1-1-0" in why, why
    assert dashboards.records_problem() == ""                          # (repaired: its own private list)
    assert winacl.problem(str(d)) == ""
    owner, aces = winacl.read(str(d))
    assert owner == winacl.my_sid() and not [a for a in aces if a[3] == "S-1-1-0"], aces
    pw = webauth.generated()
    assert len(pw) >= 12
    assert not [a for a in winacl.read(webauth.password_path())[1] if a[3] == "S-1-1-0"]
    victim = _sleeper()
    try:
        rec = _private_record(tmp_path, victim.pid, "http://127.0.0.1:1")
        f = str(d / f"running-{dashboards._host_tag()}-{rec['port']}.json")
        assert [r["pid"] for r in dashboards.running()] == [victim.pid]
        subprocess.run(["icacls", f, "/grant", "*S-1-1-0:(W)"], capture_output=True, check=True)
        assert dashboards.running() == []                               # (the file's own list: not this account's alone)
    finally:
        victim.kill()
        victim.wait()


def test_the_access_rule_on_parsed_lists():
    """winacl.judge on mocked access lists: an inherit-only write entry for Everyone, an inheritable read,
    an owner that is not this account (Administrators only for an elevated member)."""
    from celeris import winacl
    me = "S-1-5-21-1-2-3-1001"
    clean = [(0, 0x3, 0x1F01FF, me), (0, 0x3, 0x1F01FF, winacl.SYSTEM), (0, 0x3, 0x1F01FF, winacl.ADMINS),
             (0, 0x0B, 0x10000000, winacl.OWNER_RIGHTS)]
    assert winacl.judge(me, clean, me) == ""
    io_write = clean + [(0, 0x09, 0x40000000, "S-1-1-0")]               # (OI)(IO) GENERIC_WRITE
    assert "S-1-1-0" in winacl.judge(me, io_write, me) and "made in it" in winacl.judge(me, io_write, me)
    read = clean + [(0, 0x03, 0x120089, "S-1-5-11")]                    # (OI)(CI) FILE_GENERIC_READ, Authenticated Users
    assert "may read" in winacl.judge(me, read, me)
    assert winacl.judge(me, clean + [(1, 0, 0x1F01FF, "S-1-1-0")], me) == ""      # (a deny entry)
    assert "owner" in winacl.judge("S-1-5-21-9-9-9-500", clean, me)
    assert "owner" in winacl.judge(winacl.ADMINS, clean, me)
    assert winacl.judge(winacl.ADMINS, clean, me, admin_owner_ok=True) == ""
    assert "type 5" in winacl.judge(me, clean + [(5, 0, 0, "?")], me)
    assert winacl.problem("/anything") == "" if os.name != "nt" else True
    assert winacl.private_sddl(me, True) == f"O:{me}D:P(A;OICI;FA;;;{me})(A;OICI;FA;;;SY)(A;OICI;FA;;;BA)"


def test_a_page_opening_a_project_claims_it_before_using_it(tmp_path, monkeypatch):
    """No project open, a page names P: P is opened only once claimed (its owner record this dashboard's at once, not
    at the next 30 s beat); one another dashboard claimed in between is refused (409), nothing opened."""
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    p = Project(str(tmp_path / "p"))
    app = webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV]))
    c = TestClient(app)
    r = c.get("/api/project", headers={"X-Celeris-Project": p.root})
    assert r.status_code == 200 and r.json()["root"] == p.root, r.text
    assert (catalogdb._read_json(os.path.join(p.root, catalogdb.OWNER)) or {}).get("pid") == os.getpid()

    q = Project(str(tmp_path / "q"))
    app2 = webapp.create(str(tmp_path / "w2"), served=True, port=int(os.environ[webapp.PORT_ENV]))
    orig, calls = catalogdb.other_dashboard, []

    def raced(root):                         # (free when looked at, claimed by another dashboard right after)
        calls.append(root)
        return None if len(calls) == 1 else dict(pid=1, host=catalogdb._host(), url="http://127.0.0.1:1/project")
    monkeypatch.setattr(catalogdb, "other_dashboard", raced)
    r = TestClient(app2).get("/api/project", headers={"X-Celeris-Project": q.root})
    monkeypatch.setattr(catalogdb, "other_dashboard", orig)
    assert r.status_code == 409 and "another dashboard" in r.json()["detail"], r.text
    assert TestClient(app2).get("/api/project").json()["root"] is None


def test_a_request_for_a_project_waits_for_a_switch_under_way(tmp_path, monkeypatch):
    """No project open; an open of B is claiming it while a page asks for A: the request waits for that claim, then A
    is claimed and served too and the request answered for A - never dispatched against B."""
    from fastapi.testclient import TestClient
    import threading
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    pa, pb = Project(str(tmp_path / "a")), Project(str(tmp_path / "b"))
    orig, entered = catalogdb.claim, threading.Event()

    def slow_claim(root, *a, **k):
        if os.path.abspath(root) == pb.root:
            entered.set()                                               # (the switch to B holds the lock now)
            time.sleep(1.0)
        return orig(root, *a, **k)
    monkeypatch.setattr(catalogdb, "claim", slow_claim)
    c = TestClient(webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV])))
    th = threading.Thread(target=lambda: c.post("/api/project/open", json=dict(root=pb.root)))
    th.start()
    assert entered.wait(20)
    r = c.get("/api/project", headers={"X-Celeris-Project": pa.root})
    th.join(30)
    assert r.status_code == 200 and r.json()["root"] == pa.root, r.text
    assert set(c.app.state.serving) == {pa.root, pb.root}
    assert c.get("/api/project").json()["root"] == pb.root            # (the open asked for: the project naming none)
    webapp.stop_background()


@posix_only
def test_a_start_lock_that_cannot_be_used_is_not_called_busy(tmp_path, monkeypatch):
    import errno
    import fcntl
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))

    def broken(fd, op):
        raise OSError(errno.ENOLCK, "No locks available")
    monkeypatch.setattr(fcntl, "flock", broken)
    with pytest.raises(OSError) as e:
        with dashboards.starting(wait=1):
            raise AssertionError("entered without the lock")
    assert not isinstance(e.value, dashboards.StartBusy) and e.value.errno == errno.ENOLCK


def test_an_unattended_start_never_waits_for_enter(monkeypatch):
    asked = []
    ours = [r"C:\x\celeris-web.exe", r"C:\py\python.exe"]
    monkeypatch.setenv("CELERIS_NONINTERACTIVE", "1")
    assert not webapp._keep_window_on_error(1, ours, asked.append, interactive=True) and not asked


# ---------------------------------------------------------------------------------------------- other own dashboards
@posix_only
@ends_processes
def test_other_own_dashboards_are_listed_offered_and_stopped_only_when_proven(tmp_path, monkeypatch, capsys):
    """Other Celeris dashboards of the same user are reported and can be stopped.
    A start names each proven own dashboard (any port, any project) and asks; y stops it, N leaves it. The page's list
    (/api/dashboards) holds only proven ones, and its Stop route ends only those: a record of this account's own
    process without the key's proof, or of another account's process, is never listed and never stopped."""
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    prj = Project(str(tmp_path / "p"))
    port = _port()
    real = _start(tmp_path, port, "--project", prj.root)
    victim = _sleeper()
    fake = None
    try:
        pid = _wait_answers(port)["pid"]
        fake = _FakeDashboard(victim.pid)
        forged = _private_record(tmp_path, victim.pid, fake.base)       # (this account's process, no proof)
        os.makedirs(tmp_path / "w2", exist_ok=True)
        c = TestClient(webapp.create(str(tmp_path / "w2"), password="acct-pw-123"),
                       headers={"X-Celeris-Password": "acct-pw-123"})   # (the dashboard's own login: the account)
        listed = c.get("/api/dashboards").json()["others"]
        assert [(o["pid"], o["port"], o["project"], o["answers"]) for o in listed] == [(pid, port, prj.root, True)], listed
        r = c.post("/api/dashboards/stop", json=dict(pid=victim.pid, port=forged["port"]))
        assert r.status_code == 409 and "not stopped" in r.json()["detail"] and victim.poll() is None, r.text
        if os.path.exists("/proc/1") and os.getuid() != 0:
            init = _private_record(tmp_path, 1, fake.base)               # (another account's process)
            assert c.post("/api/dashboards/stop", json=dict(pid=1, port=init["port"])).status_code == 409

        asked = []
        code = webapp._hand_over(_args(_port()), "", None, "http", prompt=lambda q: asked.append(q) or "n")
        out = capsys.readouterr().out
        assert code is None and len(asked) == 1 and "and start here? [y/N]" in asked[0], (asked, out)
        assert f"Another Celeris dashboard of yours is running: http://127.0.0.1:{port} (process {pid}, project " \
               f"{prj.root}" in out and "can't open that project" in out, out
        assert real.poll() is None and victim.poll() is None

        r = c.post("/api/dashboards/stop", json=dict(pid=pid, port=port, open=prj.root))
        assert r.status_code == 200 and r.json() == dict(stopped=pid), r.text
        real.wait(30)
        assert victim.poll() is None
        assert c.post("/api/project/open", json=dict(root=prj.root)).status_code == 200    # (it is free now)
    finally:
        if fake is not None:
            fake.close()
        victim.kill()
        victim.wait()
        _end(real)


@posix_only
@ends_processes
def test_a_start_asked_y_stops_the_other_and_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    port = _port()
    real = _start(tmp_path, port)
    try:
        pid = _wait_answers(port)["pid"]
        code = webapp._hand_over(_args(port), "", None, "http", prompt=lambda q: "y")    # (its own port: replaced)
        out = capsys.readouterr().out
        assert code is None and f"Ending your dashboard at http://127.0.0.1:{port} (process {pid})" in out, out
        real.wait(30)
    finally:
        _end(real)


def test_no_question_without_a_person_at_the_terminal(monkeypatch):
    monkeypatch.setenv("CELERIS_NONINTERACTIVE", "1")
    assert not webapp._interactive()


@posix_only
def test_every_own_dashboard_is_named_before_any_question(tmp_path, monkeypatch, capsys):
    """A "no" to replacing the dashboard on the asked port ended the start before the others were
    named. Now all proven own dashboards are listed first, then the questions come."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    pa, pb = _port(), _port()
    a = _start(tmp_path, pa)
    b = _start(tmp_path, pb, workdir="w2")
    try:
        ida, idb = _wait_answers(pa)["pid"], _wait_answers(pb)["pid"]
        asked = []
        code = webapp._hand_over(_args(pa), "", None, "http", prompt=lambda q: asked.append(q) or "n")
        out = capsys.readouterr().out
        assert code == 0, out                                              # (no: that one is used, as before)
        assert f"running: http://127.0.0.1:{pa} (process {ida}" in out and f"running: http://127.0.0.1:{pb} (process {idb}" in out, out
        assert out.index(f"127.0.0.1:{pb} (process {idb}") < out.index("already running at"), out
        if dashboards.supports_replace():
            assert len(asked) == 1 and f"process {ida}" in asked[0], asked
        else:
            assert not asked
        assert a.poll() is None and b.poll() is None
    finally:
        _end(a)
        _end(b)


# ---------------------------------------------------------------------------------------------- the OS account's dashboards
def test_only_the_os_account_may_list_or_stop_its_dashboards(tmp_path, monkeypatch):
    """A project's owner or co-owner is not the OS account running the dashboard: with only their project login they
    get 403 for the list (which names other projects' folders) and for Stop - nothing is stopped. With the
    dashboard's own login as well, the account may."""
    from fastapi.testclient import TestClient
    from celeris import users
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    prj = Project(str(tmp_path / "prj"))
    users.add_user(prj, "Ana", "ana-secret-1")
    users.add_user(prj, "Bo", "bo-secret-11", role="co_owner")
    called = []
    monkeypatch.setattr(dashboards, "stop_own", lambda pid, port: called.append(pid) or (True, ""))
    monkeypatch.setattr(dashboards, "others", lambda: [dict(url="http://127.0.0.1:1/project", pid=7, port=1,
                                                             project="/elsewhere/other", started=0, answers=True)])
    app = webapp.create(str(tmp_path / "wd"), prj.root, password="shared-pw-1")
    webapp.stop_background()
    for name, pw in (("Ana", "ana-secret-1"), ("Bo", "bo-secret-11")):
        c = TestClient(app, raise_server_exceptions=False)
        c.headers["X-Celeris-Project"] = prj.root
        assert c.post("/login", data=dict(user=name, password=pw, next="/project"), follow_redirects=False).status_code == 303
        r = c.get("/api/dashboards")
        assert r.status_code == 403 and "/elsewhere/other" not in r.text, (name, r.text)
        r = c.post("/api/dashboards/stop", json=dict(pid=7, port=1))
        assert r.status_code == 403, (name, r.text)
    assert called == []
    from celeris import webauth
    acct = TestClient(app, raise_server_exceptions=False)               # (the dashboard's own login: its login link)
    acct.headers["X-Celeris-Project"] = prj.root
    link = webauth.login_url("http://testserver", "shared-pw-1", 60).replace("http://testserver", "")
    assert acct.get(link, follow_redirects=False).status_code == 303
    assert acct.post("/login", data=dict(user="Ana", password="ana-secret-1", next="/project"),
                     follow_redirects=False).status_code == 303
    r = acct.get("/api/dashboards")
    assert r.status_code == 200 and r.json()["others"][0]["project"] == "/elsewhere/other", r.text
    r = acct.post("/api/dashboards/stop", json=dict(pid=7, port=1, open=str(tmp_path / "no_such")))
    assert r.status_code == 404 and called == [], r.text            # (open checked before anything is stopped)
    r = acct.post("/api/dashboards/stop", json=dict(pid=7, port=1, open=prj.root))
    assert r.status_code == 200 and called == [7], r.text


def test_ensure_never_adopts_another_accounts_file(monkeypatch):
    """Windows rule (mocked): a file another account owns is refused as it is - never re-owned by protect() and then
    trusted (its content could be anyone's)."""
    from celeris import winacl
    protected = []
    monkeypatch.setattr(winacl.os, "name", "nt")
    monkeypatch.setattr(winacl, "problem", lambda p: f"{p}: its owner is S-1-5-21-9-9-9-1002, not this account")
    monkeypatch.setattr(winacl, "owner_problem", lambda p: f"{p}: its owner is S-1-5-21-9-9-9-1002, not this account")
    monkeypatch.setattr(winacl, "protect", lambda p: protected.append(p) or True)
    assert "S-1-5-21-9-9-9-1002" in winacl.ensure("C:/x/password") and protected == []
    monkeypatch.setattr(winacl, "owner_problem", lambda p: "")          # (ours, but others may read it: repaired)
    calls = iter([f"x: another account (S-1-1-0) may read it", ""])
    monkeypatch.setattr(winacl, "problem", lambda p: next(calls))
    assert winacl.ensure("C:/x/password") == "" and protected == ["C:/x/password"]


def test_a_claim_is_one_dashboards_among_processes_racing(tmp_path):
    """Several processes of this machine claim one project at the same moment: exactly one gets it (the OS lock
    around read-check-write-confirm; before, each read "unclaimed" and each served it)."""
    root = str(tmp_path / "p")
    Project(root)
    go = time.time() + 3
    code = (f"import sys, time; sys.path.insert(0, {os.getcwd()!r})\n"
            f"from celeris import catalogdb\n"
            f"time.sleep(max(0, {go} - time.time()))\n"
            f"print(catalogdb.claim({root!r}, 'http://127.0.0.1:1/project')[0], flush=True)\n"
            f"time.sleep(max(0, {go} + 20 - time.time()))\n")      # alive until every claim is made: a slow start
    #                                    (a loaded machine) must not find the first claimer gone and rightly win too
    ps = [subprocess.Popen([sys.executable, "-c", code], stdout=subprocess.PIPE, text=True) for _ in range(4)]
    out = [p.communicate(timeout=60)[0].strip() for p in ps]
    assert sorted(out) == ["False", "False", "False", "True"], out


def test_a_claim_that_cannot_be_written_never_opens_the_project(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    p = Project(str(tmp_path / "p"))

    def no_write(path, d):
        raise PermissionError(13, "denied", path)
    monkeypatch.setattr(catalogdb, "_write_json", no_write)
    c = TestClient(webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV])),
                   raise_server_exceptions=False)
    r = c.post("/api/project/open", json=dict(root=p.root))
    assert r.status_code == 503 and "could not be claimed" in r.json()["detail"], r.text
    assert c.get("/api/project").json()["root"] is None


@pytest.mark.skipif(os.name != "nt", reason="Windows access lists")
def test_windows_sid_and_protected_list(tmp_path):
    from celeris import winacl
    out = subprocess.run(["whoami", "/user", "/fo", "csv", "/nh"], capture_output=True, text=True).stdout
    assert winacl.my_sid() and winacl.my_sid() in out, (winacl.my_sid(), out)
    f = tmp_path / "secret.txt"
    f.write_text("x", encoding="utf-8")
    assert winacl.protect(str(f)) and winacl.dacl_protected(str(f)) is True and winacl.problem(str(f)) == ""


# ---------------------------------------------------------------------------------------------- account routes without a password
def test_a_passwordless_dashboard_needs_a_known_peer_for_account_routes(tmp_path, monkeypatch):
    """Without a password only a peer whose socket this very account owns (peer_uid, Linux) is the account: an
    unknown peer (Windows, macOS, a socket not found, a local proxy) or another account's is refused."""
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setattr(dashboards, "others", lambda: [])
    c = TestClient(webapp.create(str(tmp_path / "w")), client=("127.0.0.1", 50000))
    cases = ((None, 403), (os.getuid() + 1, 403)) if hasattr(os, "getuid") else ((None, 403),)   # (Windows: never known)
    for uid, code in cases:
        monkeypatch.setattr("celeris.webapp_security.peer_uid", lambda *a, uid=uid: uid)
        assert c.get("/api/dashboards").status_code == code, uid
        assert c.post("/api/dashboards/stop", json=dict(pid=1, port=1)).status_code == code, uid
    if hasattr(os, "getuid"):
        monkeypatch.setattr("celeris.webapp_security.peer_uid", lambda *a: os.getuid())
        assert c.get("/api/dashboards").status_code == 200


@pytest.mark.skipif(not os.path.exists("/proc/net/tcp"), reason="peer_uid reads /proc/net/tcp")
def test_a_real_connection_of_this_account_is_known(tmp_path):
    """The real lookup: a passwordless dashboard sees this test's own socket as this account's (200)."""
    import httpx
    port = _port()
    pr = _start(tmp_path, port)
    try:
        _wait_answers(port)
        r = httpx.get(f"http://127.0.0.1:{port}/api/dashboards", timeout=10)
        assert r.status_code == 200 and r.json() == dict(others=[]), r.text
    finally:
        _end(pr)


@pytest.mark.skipif(not hasattr(os, "getuid") or os.getuid() == 0, reason="a folder this account cannot write")
def test_a_project_folder_this_account_cannot_write_is_not_served(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    monkeypatch.setenv("CELERIS_UPDATE_CHECK", "off")
    monkeypatch.setenv(webapp.PORT_ENV, str(_port()))
    p = Project(str(tmp_path / "p"))
    os.chmod(p.root, 0o555)
    try:
        ok, why = catalogdb.claim(p.root)
        assert not ok and "cannot write the project folder" in why
        c = TestClient(webapp.create(str(tmp_path / "w"), served=True, port=int(os.environ[webapp.PORT_ENV])),
                       raise_server_exceptions=False)
        r = c.post("/api/project/open", json=dict(root=p.root))
        assert r.status_code == 503 and "cannot write the project folder" in r.json()["detail"], r.text
        assert c.get("/api/project").json()["root"] is None
    finally:
        os.chmod(p.root, 0o755)


@posix_only
def test_no_stable_handle_no_signal(monkeypatch):
    """No pidfd (Linux < 5.3, macOS) or one refused: a live process is never signalled by pid - stop() says it was
    not ended (end it by hand); an ended one is still seen ended."""
    import errno
    victim = _sleeper()
    try:
        rec = dict(pid=victim.pid, start=catalogdb._proc_start(victim.pid), time=time.time())
        def refused(pid):
            raise OSError(errno.ENOSYS, "no")
        monkeypatch.setattr(dashboards, "_pidfd_open", refused)        # (os.pidfd_open and the system call both)
        assert dashboards.stop(rec, wait=1) is False and victim.poll() is None
    finally:
        victim.kill()
        victim.wait()
    assert dashboards.stop(rec, wait=1) is True                         # (ended: nothing to do)


@pytest.mark.skipif(os.name != "nt", reason="Windows process handles")
def test_a_process_this_account_may_not_open_is_not_called_ended():
    """OpenProcess refused (here: the System process) is not an end: stop() says it was not ended."""
    assert dashboards.stop(dict(pid=4, start=None, time=time.time()), wait=1) is False


# ---------------------------------------------------------------------------------------------- the work folder
@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="folder modes: POSIX, not root")
def test_the_work_folder_defaults_to_the_config_folder_and_a_refusal_is_one_line(tmp_path):
    """Started in a folder it cannot write (a data share, /) and without --workdir: the work folder is <config>/web,
    nothing is made in the start folder; a --workdir that cannot be made is one line naming it, no traceback."""
    ro = tmp_path / "share"
    ro.mkdir()
    os.chmod(ro, 0o555)
    try:
        bad = subprocess.run([sys.executable, "-m", "celeris.webapp", "--port", str(_port()), "--workdir",
                              str(ro / "w")], env=_env(tmp_path), cwd=str(ro), capture_output=True, text=True, timeout=120)
        assert bad.returncode != 0 and "Traceback" not in bad.stderr + bad.stdout, bad.stderr
        assert str(ro / "w") in bad.stderr and "--workdir" in bad.stderr, bad.stderr
        port = _port()
        pr = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port)], env=_env(tmp_path),
                              cwd=str(ro), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        try:
            _wait_answers(port)
        finally:
            _end(pr)
        assert os.listdir(ro) == [] and os.path.isdir(tmp_path / "cfg" / "web")
    finally:
        os.chmod(ro, 0o755)


def test_a_folder_that_ran_a_dashboard_before_keeps_its_work_folder(tmp_path, monkeypatch):
    """A dashboard started in a folder before the default moved (its ./celeris_web holds the dashboard's files: a restart
    by an update runs the same command there) keeps it; any other start uses <config>/web."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    assert webapp.default_workdir() == str(tmp_path / "cfg" / "web")
    (tmp_path / "celeris_web").mkdir()
    assert webapp.default_workdir() == str(tmp_path / "cfg" / "web")          # (an empty folder of that name: not one)
    (tmp_path / "celeris_web" / "recent.json").write_text("[]", encoding="utf-8")
    assert webapp.default_workdir() == str(tmp_path / "celeris_web")


@pytest.mark.skipif(os.name == "nt" or (hasattr(os, "geteuid") and os.geteuid() == 0),
                    reason="folder modes: POSIX, not root")
def test_a_read_only_old_work_folder_is_not_used(tmp_path, monkeypatch):
    """A ./celeris_web of an earlier dashboard on a read-only share (recent.json, no .web_key): not used - the start
    would fail writing its key - <config>/web is."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.chdir(tmp_path)
    old = tmp_path / "celeris_web"
    old.mkdir()
    (old / "recent.json").write_text("[]", encoding="utf-8")
    os.chmod(old, 0o555)
    try:
        assert webapp.default_workdir() == str(tmp_path / "cfg" / "web")
    finally:
        os.chmod(old, 0o755)
