# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's code against the files on disk, and the restart that is always there (selfupdate.CodeWatch, Updates.code_state /
begin_restart, POST /api/project/update/restart, GET /api/project/update/boot, `celeris web restart`, web/update.js's reload on a new
process). CPU only; the end-to-end test runs a real dashboard on 127.0.0.1 of a scratch checkout (Linux: exec + /proc)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time

import pytest

from celeris import selfupdate as su
from test_selfupdate import FAKE, REPO, Repo, Web, _fill, _finish, _free_port, _updates, _wait, client, flow, g, repo  # noqa: F401

HANG_S = 600.0     # a hang guard: the waits below return as soon as the dashboard / process gets there

UPDATE_JS = os.path.join(REPO, "celeris", "web", "update.js")


def _write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def _hashed(w: su.CodeWatch, s=HANG_S):
    assert _wait(lambda: len(w.hashes) == len(w.files), s), "the start's hashes"


@pytest.fixture(autouse=True)
def _every_call(monkeypatch):
    monkeypatch.setattr(su, "CODE_CHECK_S", 0.0)              # (the page's rate limit: every call looks here)



# ------------------------------------------------------------------------------------------------- the fingerprint
def test_an_edit_counts_a_touch_or_an_edit_put_back_does_not(tmp_path):
    pkg = str(tmp_path / "celeris")
    _write(os.path.join(pkg, "__init__.py"), "")
    _write(os.path.join(pkg, "a.py"), "x = 1\n")
    _write(os.path.join(pkg, "sub", "b.py"), "y = 2\n")
    _write(os.path.join(pkg, "__pycache__", "a.cpython-312.py"), "not ours\n")
    _write(os.path.join(pkg, "web", "page.js"), "// not python\n")
    w = su.CodeWatch(pkg)
    assert set(w.files) == {"__init__.py", "a.py", "sub/b.py"}
    _hashed(w)
    assert w.changes()["files"] == []
    def touch(rel):
        st = os.stat(os.path.join(pkg, rel))
        os.utime(os.path.join(pkg, rel), ns=(st.st_atime_ns, st.st_mtime_ns + 5_000_000_000))
    touch("sub/b.py")                                                                                      # a touch
    _write(os.path.join(pkg, "web", "page.js"), "// changed, not python\n")
    assert w.changes()["files"] == []
    _write(os.path.join(pkg, "a.py"), "x = 22\n")                                                          # an edit
    c = w.changes()
    assert c["files"] == ["a.py"] and c["n"] == 1 and c["digest"]
    touch("a.py")
    assert w.changes()["digest"] == c["digest"]                  # (by content: a touch keeps a dismissed notice dismissed)
    _write(os.path.join(pkg, "a.py"), "x = 1\n")                                                           # put back
    assert w.changes()["files"] == []
    _write(os.path.join(pkg, "sub", "new.py"), "z = 3\n")
    os.remove(os.path.join(pkg, "sub", "b.py"))
    c = w.changes()
    assert c["files"] == ["sub/b.py", "sub/new.py"] and c["added"] == ["sub/new.py"] and c["removed"] == ["sub/b.py"]
    d1 = c["digest"]
    _write(os.path.join(pkg, "a.py"), "x = 333\n")      # (another size: "x = 3" within the same clock tick as the
    assert w.changes()["digest"] != d1                  # last write of "x = 1" had the same size and mtime) another set: another key


def test_the_rate_limit_answers_from_the_last_look(tmp_path, monkeypatch):
    pkg = str(tmp_path / "celeris")
    _write(os.path.join(pkg, "a.py"), "x = 1\n")
    w = su.CodeWatch(pkg)
    monkeypatch.setattr(su, "CODE_CHECK_S", 60.0)
    assert w.changes()["files"] == []
    _write(os.path.join(pkg, "a.py"), "x = 1234\n")
    assert w.changes()["files"] == []                         # (within CODE_CHECK_S: the last look's answer)
    assert w.changes(0.0)["files"] == ["a.py"]


def test_a_file_changed_after_the_import_counts_and_modules_are_named(tmp_path, monkeypatch):
    """The window between importing the package and the record (a licence question waiting at the terminal): a file modified
    after the import may or may not be what runs, so it counts - for the package this process imported only."""
    import celeris
    pkg = str(tmp_path / "celeris")
    _write(os.path.join(pkg, "old.py"), "a = 1\n")
    t0 = time.time_ns()
    time.sleep(0.05)
    _write(os.path.join(pkg, "later.py"), "b = 1\n")
    monkeypatch.setattr(celeris, "_IMPORTED_NS", t0)
    assert su.CodeWatch(pkg).changes()["files"] == []          # another folder: the record's own time decides
    monkeypatch.setattr(su, "_loaded_dir", lambda: pkg)
    w = su.CodeWatch(pkg)
    assert w.early == {"later.py"} and w.changes()["files"] == ["later.py"]
    assert su._module_name("webapp.py") == "celeris.webapp" and su._module_name("sub/__init__.py") == "celeris.sub"


def test_boot_is_recorded_once_for_the_package_this_process_runs(monkeypatch):
    monkeypatch.setattr(su, "_BOOT", None)
    b = su.boot()
    assert su.boot() is b and b["watch"].pkg == os.path.dirname(os.path.abspath(su.__file__))
    assert b["version"]["commit"] == su.install()["head"]


# ------------------------------------------------------------------------------------------------- notices
def test_notice_kinds_an_edit_not_committed_a_commit_by_hand_and_files_with_it(flow):
    repo, done, w = flow
    u = _updates(w)
    _hashed(u.watch)
    assert u.payload()["notice"] is None and not u.payload()["restart_needed"]
    _write(os.path.join(repo.clone, "celeris", "__init__.py"), "EDITED = 1\n")      # an edit not committed (git status: modified)
    d = u.payload()
    n = d["notice"]
    assert d["restart_needed"] and n["kind"] == "restart" and not n["commit_moved"] and n["files"] == ["__init__.py"] and n["n_files"] == 1
    assert d["code"]["running"] == d["head"] == u.running["commit"]
    key = n["key"]
    g(repo.clone, "commit", "-qam", "by hand")                                     # the same files, committed: HEAD moved too
    n = u.payload()["notice"]
    assert n["kind"] == "restart" and n["commit_moved"] and n["head"] == repo.head() and n["key"] != key
    g(repo.clone, "reset", "-q", "--hard", u.running["commit"])                    # back where it started: nothing to say
    assert u.payload()["notice"] is None and not u.payload()["restart_needed"]


def test_a_pip_package_notices_replaced_files_and_can_restart(tmp_path, monkeypatch):
    """A wheel (site-packages/celeris): no git, no update button, but pip install --upgrade replacing its files is seen, and the
    restart is there."""
    sp = tmp_path / "site-packages"
    _write(str(sp / "celeris" / "__init__.py"), "")
    _write(str(sp / "celeris" / "webapp.py"), "x = 1\n")
    monkeypatch.setattr(su, "package_root", lambda: str(sp))
    monkeypatch.setattr(su, "_dist", lambda: ("0.2.0", {}))
    restarted = []
    monkeypatch.setattr(su, "restart", lambda state: restarted.append(state))
    monkeypatch.setattr(su, "verify_code", lambda: (True, ""))
    u = _updates(str(tmp_path / "w"))
    assert u.payload()["install"]["kind"] == "wheel" and u.payload()["no_button"] and u.payload()["no_restart"] == ""
    _write(str(sp / "celeris" / "webapp.py"), "x = 2  # 0.2.1\n")
    n = u.payload()["notice"]
    assert n["kind"] == "restart" and not n["commit_moved"] and n["files"] == ["webapp.py"]
    assert u.begin_restart()[0]
    _finish(u)
    assert restarted and restarted[0]["kind"] == "restart" and restarted[0]["files_changed"] == 1 and restarted[0]["to_commit"] == ""


# ------------------------------------------------------------------------------------------------- the restart
def test_restart_with_nothing_changed_never_pulls_and_keeps_who_asked(flow):
    repo, done, w = flow
    new = repo.push()                                         # origin is ahead: a restart does not take it
    u = _updates(w)
    head = repo.head()
    ok, why = u.begin_restart(by=dict(name="ana", frontend="dashboard"))
    assert ok, why
    p = _finish(u)
    assert p["phase"] == "restarting", p
    assert repo.head() == head != new and len(done) == 1 and u.released == [1]
    s = done[0]
    assert s["kind"] == "restart" and s["from_commit"] == s["to_commit"] == head and s["project"] == "/p"
    assert s["requested_by"]["name"] == "ana" and s["files_changed"] == 0
    hist = su._rescue.read_history(repo.clone)["entries"]
    assert hist[-1]["what"] == "restart" and hist[-1]["result"] == "restarting"


def test_restart_of_code_that_does_not_load_changes_nothing_and_pauses_nothing(flow, monkeypatch):
    repo, done, w = flow
    monkeypatch.setattr(su, "verify_code", lambda: (False, "SyntaxError: invalid syntax (webapp.py, line 1)"))
    _write(os.path.join(repo.clone, "celeris", "__init__.py"), "this is not python\n")
    u = _updates(w)
    head = repo.head()
    assert u.begin_restart()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "does not load" in p["error"] and "SyntaxError" in p["error"] and "fix it" in p["error"]
    assert not done and repo.head() == head and u.paused == "" and u.released == [1]
    assert open(os.path.join(repo.clone, "celeris", "__init__.py"), encoding="utf-8").read() == "this is not python\n"   # (an edit is never touched)


def test_restart_whose_code_loads_ends_an_earlier_pause_even_when_it_does_not_restart(flow):
    repo, done, w = flow
    u = _updates(w, drain=lambda: False)
    u.paused = "an earlier update did not load"
    held = []
    u._held = lambda: held.append(1)                         # (the queue held since then)
    assert u.begin_restart()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "still running" in p["error"] and not done
    assert u.paused == "" and held == [1] and u._held is None  # the code loads: the queue goes on


def test_restart_after_a_pull_by_hand_is_the_updates_restart(flow):
    repo, done, w = flow
    u = _updates(w)
    old = u.running["commit"]
    new = repo.push()
    g(repo.clone, "pull", "-q", "--ff-only", "origin", "main")
    assert u.begin_restart()[0]
    _finish(u)
    assert done and done[0]["kind"] == "restart" and done[0]["from_commit"] == old and done[0]["to_commit"] == new


def test_restart_refusals_and_blocks(flow, tmp_path):
    repo, done, w = flow
    u = su.Updates(w, served=False)
    assert "cannot restart itself" in u.begin_restart()[1]
    u = su.Updates(w, served=True, host="0.0.0.0", password=False)
    assert "without a password" in u.begin_restart()[1] and "without a password" in u.payload()["no_restart"]
    u = _updates(w, context=lambda: dict(blocks=["a 2D run inside"], notes=[]))
    ok, why = u.begin_restart()
    assert not ok and "2D run" in why and not done
    u = _updates(w, drain=lambda: False)
    assert u.begin_restart()[0]
    p = _finish(u)
    assert p["phase"] == "failed" and "still running" in p["error"] and not done
    u.progress["phase"] = "pulling"
    assert "already going on" in u.begin_restart()[1]


def test_restart_route_needs_the_header_confirm_and_a_dashboard_started_by_celeris_web(client):
    c, repo, done = client
    assert c.post("/api/project/update/restart", json={"confirm": True}).status_code == 400              # no header
    assert c.post("/api/project/update/restart", json={}, headers={"X-Celeris-Update": "1"}).status_code == 400
    r = c.post("/api/project/update/restart", json={"confirm": True}, headers={"X-Celeris-Update": "1"})
    assert r.status_code == 409 and "cannot restart itself" in r.json()["detail"]                       # (TestClient: not served)
    r = c.post("/api/project/update/restart", json={"confirm": True}, headers={"X-Celeris-Update": "1", "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    b = c.get("/api/project/update/boot")
    assert b.status_code == 200 and b.headers["cache-control"] == "no-store" and set(b.json()) == {"boot", "pid", "commit", "label"}
    assert not done


def test_restart_route_refused_without_a_login_and_for_a_viewer(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from celeris import users, webapp
    from celeris.project import Project
    from test_multiuser import PW, _people
    prj = _people(tmp_path)
    asked = []
    monkeypatch.setattr(su.Updates, "begin_restart", lambda self, by=None: (asked.append(by), (True, ""))[1])
    app = webapp.create(str(tmp_path / "wd"), prj.root)
    webapp.stop_background()

    def client(name=None):
        c = TestClient(app, raise_server_exceptions=False)
        c.headers["X-Celeris-Project"] = prj.root
        if name:
            r = c.post("/login", data=dict(user=name, password=PW[name], next="/project"), follow_redirects=False)
            assert r.status_code == 303
        return c
    h = {"X-Celeris-Update": "1"}
    assert client().post("/api/project/update/restart", json={"confirm": True}, headers=h).status_code == 401
    r = client("Cy").post("/api/project/update/restart", json={"confirm": True}, headers=h)             # a viewer
    assert r.status_code == 403
    r = client("Ben").post("/api/project/update/restart", json={"confirm": True}, headers=h)            # an editor
    assert r.status_code == 403 and not asked
    r = client("Ana").post("/api/project/update/restart", json={"confirm": True}, headers=h)            # the owner
    assert r.status_code == 200 and asked and asked[0]["name"] == "Ana"
    assert users.can(users.find(prj.root, "Ana"), "dashboard") and isinstance(prj, Project)


# ------------------------------------------------------------------------------------------------- celeris web restart
def test_cli_finds_this_accounts_dashboard_restarts_and_waits(monkeypatch, capsys):
    from celeris import dashboards
    rec = dict(pid=4242, port=8799, base="http://127.0.0.1:8799", key="k")
    monkeypatch.setattr(dashboards, "running", lambda: [rec])
    monkeypatch.setattr(dashboards, "verify", lambda r: "answers")
    calls, boots = [], iter([dict(boot=1.0, label="aaaaaaa"), dict(boot=1.0, label="aaaaaaa"), dict(boot=2.0, pid=4242, label="aaaaaaa")])

    def call(base, path, headers, body=None, timeout=20.0):
        calls.append((path, body))
        if path.endswith("/boot"):
            return 200, next(boots)
        if path.endswith("/restart"):
            return 200, {}
        return 200, dict(progress=dict(phase="restarting", log=["Restarting the dashboard."]))
    monkeypatch.setattr(su, "_dashboard_call", call)
    monkeypatch.setattr(su.time, "sleep", lambda s: None)
    assert su.cli_restart([]) == 0
    out = capsys.readouterr().out
    assert "Restarting the dashboard at http://127.0.0.1:8799" in out and "Restarted at" in out and "process 4242" in out
    assert ("/api/project/update/restart", dict(confirm=True)) in calls
    monkeypatch.setattr(dashboards, "running", lambda: [rec, dict(rec, pid=4343, port=8800, base="http://127.0.0.1:8800")])
    assert su.cli_restart([]) == 2 and "--port" in capsys.readouterr().out
    assert su.cli_restart(["--port", "8801"]) == 1 and "No dashboard" in capsys.readouterr().out
    monkeypatch.setattr(dashboards, "running", lambda: [rec])
    monkeypatch.setattr(dashboards, "verify", lambda r: "silent")
    for supported in (True, False):
        monkeypatch.setattr(dashboards, "supports_replace", lambda supported=supported: supported)
        assert su.cli_restart([]) == 1
        out = capsys.readouterr().out
        assert "by hand" in out and ("--replace" in out) == supported
    monkeypatch.setattr(dashboards, "verify", lambda r: "answers")
    monkeypatch.setattr(su, "_dashboard_call", lambda base, path, headers, body=None, timeout=20.0:
                        (409, dict(detail="This dashboard was not started by celeris-web")) if body else (200, dict(boot=1.0)))
    assert su.cli_restart([]) == 1 and "not started by celeris-web" in capsys.readouterr().out


def test_cli_entry_points():
    from celeris import webapp
    assert webapp.main.__code__.co_varnames[:1] == ("argv",)
    r = subprocess.run([sys.executable, "-m", "celeris.webapp", "restart", "--help"], capture_output=True, text=True,
                       env=dict(os.environ, PYTHONPATH=REPO), timeout=HANG_S)
    assert r.returncode == 0 and "celeris web restart" in r.stdout and "--port" in r.stdout


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc and pthread_exit: Linux")
def test_a_zombie_main_thread_beside_a_running_thread_is_alive_to_the_guard():
    """A restart's exec runs on the dashboard's "update" thread: the kernel ends the main thread first, a zombie in
    /proc/<pid>/stat until the exec'ing thread takes its pid over. The guard read that as the dashboard gone (pre-gate,
    load ~66: "the dashboard process ended", the restart marked put back while the new process served). Here the main
    thread ends (pthread_exit) beside a sleeping thread: alive to the guard; once the process is killed, not."""
    from celeris import _rescue
    code = ("import ctypes, threading, time\n"
            "threading.Thread(target=time.sleep, args=(60,)).start()\n"
            "ctypes.CDLL(None).pthread_exit(None)\n")
    p = subprocess.Popen([sys.executable, "-c", code])
    try:
        t0 = time.monotonic()
        while time.monotonic() - t0 < HANG_S and (_rescue.proc_start(p.pid) or ("?",))[0] != "Z":
            time.sleep(0.05)
        st = _rescue.proc_start(p.pid)
        assert st is not None and st[0] == "Z", st
        assert _rescue.alive(p.pid) and _rescue.alive(p.pid, st[1]) and not _rescue.alive(p.pid, st[1] + 1)
    finally:
        p.kill()
        p.wait(20)
    assert not _rescue.alive(p.pid)


@pytest.mark.skipif(not os.path.isdir("/proc/self/task"), reason="exec + /proc: Linux")
def test_real_dashboard_sees_an_edit_and_restarts_onto_it(tmp_path, monkeypatch):
    """A scratch checkout served by a real dashboard: an edit not committed is in the header's notice with its file; celeris web
    restart restarts it in place (same pid, port, command line) onto the edit, the page's boot changes, the restart is kept in
    the restart state and the history."""
    repo = Repo(tmp_path, fill=_fill)
    port = _free_port()
    conf = tmp_path / "config"
    env = {k: v for k, v in os.environ.items() if not k.startswith(("CELERIS", "GIT_"))}
    env.update(CELERIS_ACCEPT_LICENSE="1", PYTHONPATH=repo.clone, CELERIS_GPU_LOCKS="off", CELERIS_DEVICE="cpu", CELERIS_UPDATE_CHECK="off",
               CELERIS_LANES=str(tmp_path / "lanes.yaml"), CELERIS_CONFIG_DIR=str(conf), CELERIS_PROJECTS=str(conf / "projects.json"),
               CELERIS_CACHE_DIR=str(tmp_path / "cache"), CELERIS_WEB_NO_PASSWORD="1")
    log = open(tmp_path / "dash.log", "ab")
    dash = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--workdir", str(tmp_path / "w")], env=env,
                            cwd=str(tmp_path), stdout=log, stderr=log)
    try:
        web = Web(port)
        d0 = web.wait_up()
        assert d0["notice"] is None and d0["no_restart"] == ""
        p = os.path.join(repo.clone, "celeris", "selfupdate_api.py")
        with open(p, encoding="utf-8") as f:
            text = f.read()
        with open(p, "w", encoding="utf-8") as f:
            f.write(text.replace("    return r\n", '    @r.get("/edited")\n    def edited():\n        return dict(yes=True)\n\n    return r\n'))
        assert _wait(lambda: (web.get("/api/project/update").get("notice") or {}).get("kind") == "restart", HANG_S)
        n = web.get("/api/project/update")["notice"]
        assert n["files"] == ["selfupdate_api.py"] and not n["commit_moved"] and n["n_loaded"] == 1
        with pytest.raises(Exception):
            web.get("/api/project/update/edited")
        monkeypatch.setenv("CELERIS_CONFIG_DIR", str(conf))          # (this account's dashboards: the scratch config's)
        monkeypatch.setenv("CELERIS_WEB_NO_PASSWORD", "1")
        boot0 = web.get("/api/project/update/boot")
        # (--timeout: how long the command waits for the restarted dashboard - a hang guard; 180 s ran out on a 4-core runner)
        assert su.cli_restart(["--timeout", str(HANG_S)]) == 0, open(tmp_path / "dash.log", encoding="utf-8").read()[-3000:]
        b = web.get("/api/project/update/boot")
        assert b["boot"] != boot0["boot"] and b["pid"] == boot0["pid"] == dash.pid and dash.poll() is None
        assert web.get("/api/project/update/edited") == dict(yes=True)                       # the edit runs now
        d = web.get("/api/project/update")
        assert d["notice"] is None and d["restarted"]["kind"] == "restart" and d["restarted"]["files_changed"] == 1
        assert d["restarted"]["from_commit"] == d["restarted"]["to_commit"] == repo.head()
        hist = su._rescue.read_history(repo.clone)["entries"]
        assert hist[-1]["what"] == "restart" and _wait(lambda: su._rescue.read_history(repo.clone)["entries"][-1]["result"] == "started", HANG_S)
    finally:
        dash.terminate()
        try:
            dash.wait(20)
        except subprocess.TimeoutExpired:
            dash.kill()
            dash.wait()
        log.close()


# ------------------------------------------------------------------------------------------------- update.js: a new process reloads
NODE_HARNESS = r'''
const vm = require('vm'), fs = require('fs');
const src = fs.readFileSync(process.argv[2], 'utf8');
const answers = JSON.parse(process.argv[3]);
let boot = answers.boot0, reloads = 0, openDialog = null, focused = null;
const intervals = [], timeouts = [];
function el(tag) {
  return {tagName: tag.toUpperCase(), dataset: {}, style: {}, children: [], className: '', textContent: '', title: '', innerHTML: '',
          append(c) { this.children.push(c); }, setAttribute() {}, addEventListener() {}, removeEventListener() {}, querySelector() { return null; },
          showModal() { openDialog = this; this.open = true; }, close() { this.open = false; }, remove() {}};
}
const body = el('body'), chipHost = el('div'), store = {};
const document = {
  body, hidden: false, get activeElement() { return focused; },
  querySelector(s) { if (s === '.top .proj') return chipHost; if (s === '#updhd') return chipHost.children[0] || null;
                     if (s === 'dialog[open]') return openDialog && openDialog.open ? openDialog : null; return null; },
  createElement: el, addEventListener() {}, getElementById() { return null; },
};
const payload = () => ({boot, pid: 7, version: {commit: 'a'.repeat(40), label: 'aaaaaaa', short: 'aaaaaaa'}, notice: null,
                        install: {kind: 'checkout', how: 'editable', root: '/x', branch: 'main'}, check: {on: true}, progress: {phase: 'idle'}});
const fetch = async (u) => ({ok: true, status: 200, json: async () => (u.includes('/boot') ? {boot, pid: 7, commit: 'a'.repeat(40), label: 'bbbbbbb'} : payload())});
const storage = {getItem: k => store[k] ?? null, setItem: (k, v) => { store[k] = String(v); }, removeItem: k => { delete store[k]; }};
const ctx = {document, window: {}, fetch, localStorage: storage, sessionStorage: storage, navigator: {userAgent: 'node'},
             location: {reload() { reloads++; }, pathname: '/project', hash: ''}, encodeURIComponent, console,
             setInterval: (f, ms) => intervals.push([f, ms]), setTimeout: (f, ms) => timeouts.push([f, ms]), Date, JSON, String, Math, isNaN};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(src, ctx);
const tick = () => new Promise(r => setImmediate(r));
(async () => {
  const out = {};
  await tick(); await tick();
  const bootCheck = intervals.find(x => x[1] === 15000)[0];
  await bootCheck(); await tick();
  out.same_boot_reloads = reloads;
  boot = answers.boot1;
  if (answers.dialog) { openDialog = el('dialog'); openDialog.open = true; }
  await bootCheck(); await tick();
  out.after_new_boot = reloads;
  out.chip = chipHost.children[0] && chipHost.children[0].textContent;
  out.just = store['celeris-updated'] ? JSON.parse(store['celeris-updated']) : null;
  if (answers.dialog) {
    openDialog.open = false;
    const retry = timeouts.filter(x => x[1] === 5000).pop();
    retry[0]();
    out.after_dialog_closed = reloads;
  }
  process.stdout.write(JSON.stringify(out));
})();
'''


@pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")
@pytest.mark.parametrize("dialog", [False, True])
def test_update_js_reloads_on_a_new_process_but_not_over_an_open_dialog(tmp_path, dialog):
    h = tmp_path / "harness.js"
    h.write_text(NODE_HARNESS, encoding="utf-8")
    r = subprocess.run(["node", str(h), UPDATE_JS, json.dumps(dict(boot0=100.5, boot1=200.25, dialog=dialog))], capture_output=True,
                       text=True, timeout=HANG_S, encoding="utf-8")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["same_boot_reloads"] == 0
    assert out["just"]["kind"] == "restart" and out["just"]["to"] == "bbbbbbb" and out["just"]["at"] == 200.25
    if dialog:
        assert out["after_new_boot"] == 0 and out["chip"] == "Dashboard restarted: reload" and out["after_dialog_closed"] == 1
    else:
        assert out["after_new_boot"] == 1
