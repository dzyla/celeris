# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's own safety rules, checked on EVERY route the app has:
the routes are enumerated from the app (access.flat_routes), so a new route is covered without a new test.

1. project files: no route reads or serves a file outside the request's project (parent segments, absolute paths,
   encoded separators, a link inside the project pointing out, another project's file, the account's config folder);
   a route that serves an in-project file refuses every one of those with a 4xx. An audit hook sees every open /
   listdir the handler makes, so a route that reads such a file without returning its bytes fails too.
2. rights: every changing route refuses a viewer (when its rule needs more than read) and a user of another project,
   and a request authorised for one project (an editor of B) never changes another (A) whatever the body / query name.
3. a GET changes neither the catalog nor the project's files (writes of caches allowed by name below).
4. no route contacts a host the code does not name: host-like values in every field never reach the network (the
   resolver and connect are replaced; nothing leaves the machine).
5. (tests/test_dashboard_risky_calls.py) process / shell / pickle calls: every one reviewed in an allowlist.
6. cross-site: every changing route (and every GET that writes, SIDE_EFFECT_GETS) refuses a browser request of another
   site (Origin, Referer, Sec-Fetch-Site, Origin null, or nothing naming the dashboard).

CPU only, no job runs (the queue is stopped), every process start and network connection is refused in the sweeps.

    CELERIS_DEVICE=cpu pytest -q tests/test_dashboard_route_rules.py
"""
import contextlib
import contextvars
import hashlib
import os
import socket
import sqlite3
import subprocess
import sys
import urllib.parse

import pytest
from fastapi.testclient import TestClient

from celeris import access, users, webapp, webapp_security
from celeris.project import Project

pytestmark = pytest.mark.skipif(os.name == "nt", reason="symbolic links, /proc and POSIX accounts")

PW = dict(Own="own-secret-11", Edi="edi-secret-11", View="view-secret-1", Bob="bob-secret-11", Edd="edd-secret-11")
TOKENS = dict(inside=b"CELERIS-INSIDE-7f3a91", outside=b"CELERIS-OUTSIDE-9c1e55", other=b"CELERIS-OTHERPRJ-4b2d07",
              config=b"CELERIS-CONFIG-1e8f63")
FORBIDDEN_TOKENS = (TOKENS["outside"], TOKENS["other"], TOKENS["config"])
CHANGING = {"POST", "PUT", "PATCH", "DELETE"}

# Routes that serve the files of this OS account by design (GET_RULES: an editor may browse the machine's files, the
# account's projects need the dashboard right) - checked here only to refuse a viewer
ACCOUNT_FILE_ROUTES = frozenset(access.GET_RULES)
# Never called in a sweep: they act on the dashboard process or this account beyond the test's temporary folders (stop
# the account's other dashboards, update / restart the software, cluster submissions over ssh), or end the project the
# sweep works in (close, a user list switching logins on). Their rights are checked by the refusal sweeps (before any
# handler runs) and by tests/test_multiuser.py, test_selfupdate*.py, test_security_review.py.
NOT_SWEPT = frozenset({
    ("POST", "/api/dashboards/stop"), ("POST", "/api/project/update/run"), ("POST", "/api/project/update/restart"),
    ("POST", "/api/project/update/setting"), ("POST", "/api/project/lanes/test"), ("POST", "/api/project/lanes/survey"),
    ("POST", "/api/project/close"), ("POST", "/api/project/open"), ("POST", "/api/project/people/add"),
    ("POST", "/api/project/people/update"), ("POST", "/api/project/people/confirm"),
    ("POST", "/api/project/people/password"), ("POST", "/logout"), ("POST", "/login"),
})


# ------------------------------------------------------------------------------------------------------- the world
class World:
    pass


def _client(app, root=None, name=None):
    c = TestClient(app, raise_server_exceptions=False)
    if root:
        c.headers["X-Celeris-Project"] = root
    if name:
        r = c.post("/login", data=dict(user=name, password=PW[name], next="/project"), follow_redirects=False)
        assert r.status_code == 303, (name, r.status_code, r.text[:300])
    return c


def _world(tmp_path, monkeypatch, with_users=True) -> World:
    """Project A (Own owner, Edi editor, View viewer) served by the dashboard; project B (Bob owner, Edd editor) opened
    by its login; a folder outside both and a file in the account's config folder, each holding a token no answer may
    contain; a link inside A's job folder pointing outside (not an area: filesend.project_file)."""
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.delenv("CELERIS_ALLOWED_HOSTS", raising=False)
    monkeypatch.delenv("CELERIS_LOCAL_USERS", raising=False)
    monkeypatch.delenv(webapp.TRUSTED_PROXY_ENV, raising=False)
    os.makedirs(tmp_path / "home", exist_ok=True)
    w = World()
    w.tmp = str(tmp_path)
    w.A, w.B = Project(str(tmp_path / "A")), Project(str(tmp_path / "B"))
    if with_users:
        users.add_user(w.A, "Own", PW["Own"])
        users.add_user(w.A, "Edi", PW["Edi"])
        users.add_user(w.A, "View", PW["View"], role="viewer")
        users.add_user(w.B, "Bob", PW["Bob"])
        users.add_user(w.B, "Edd", PW["Edd"])
    w.ja = w.A.new_job("ImportMap", {}, [], "onlyina")
    w.jb = w.B.new_job("ImportMap", {}, [], "onlyinb")

    def put(path, data):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "wb") as f:
            f.write(data)
        return path
    w.inside = put(os.path.join(w.ja.path, "inside.txt"), TOKENS["inside"] + b"\n")
    w.outside_dir = str(tmp_path / "outside")
    w.outside = put(os.path.join(w.outside_dir, "secret.txt"), TOKENS["outside"] + b"\n")
    put(os.path.join(w.outside_dir, "secret.mrc"), TOKENS["outside"] * 64)
    w.other = put(os.path.join(w.jb.path, "secret_b.txt"), TOKENS["other"] + b"\n")
    w.config = put(str(tmp_path / "cfg" / "secret.txt"), TOKENS["config"] + b"\n")
    w.link = os.path.join(w.ja.path, "out_link.txt")
    os.symlink(w.outside, w.link)
    w.app = webapp.create(str(tmp_path / "wd"), w.A.root)
    webapp.stop_background()                     # (the queue starts nothing: jobs stay as made)
    return w


def _payloads(w) -> dict:
    """Names of files outside project A, each spelled as a request could (the handler gets the value decoded once)."""
    rel_out = os.path.relpath(w.outside, w.A.root)
    return {
        "parent": rel_out,
        "parent-inside-jobs": f"{w.ja.dir}/../../{rel_out}",
        "absolute": w.outside,
        "encoded-separators": urllib.parse.quote(rel_out, safe=""),        # (%2F reaching the handler as text)
        "encoded-dots": rel_out.replace("..", "%2e%2e"),
        "backslashes": rel_out.replace("/", "\\"),
        "link-inside-pointing-out": os.path.relpath(w.link, w.A.root),
        "outside-folder": os.path.relpath(w.outside_dir, w.A.root),
        "other-project": w.other,
        "other-project-relative": os.path.relpath(w.other, w.A.root),
        "config-folder": w.config,
    }


# ------------------------------------------------------------------------------------------------------- watching
_WATCH: dict = {"on": False, "bad": (), "seen": []}


def _audit_hook(event, args):
    if not _WATCH["on"] or event not in ("open", "os.listdir", "os.scandir", "shutil.copyfile", "os.symlink"):
        return
    p = args[0] if args else None
    if isinstance(p, bytes):
        p = os.fsdecode(p)
    if not isinstance(p, str) or not p:
        return
    try:
        real = os.path.realpath(p)
    except (OSError, ValueError):
        return
    for b in _WATCH["bad"]:
        if real == b or real.startswith(b + os.sep):
            _WATCH["seen"].append((event, p))
            return


_HOOKED = []


@contextlib.contextmanager
def watching(bad):
    """Every open / listdir in this process (handlers' threads included) of a path resolving into one of `bad`, kept in
    _WATCH["seen"]."""
    if not _HOOKED:
        sys.addaudithook(_audit_hook)
        _HOOKED.append(True)
    _WATCH.update(on=True, bad=tuple(os.path.realpath(b) for b in bad), seen=[])
    try:
        yield _WATCH["seen"]
    finally:
        _WATCH["on"] = False


_TEST_REQUEST = contextvars.ContextVar("route_rules_test_request", default=False)


class Marked:
    """The app with every request of the test marked (_TEST_REQUEST): the mark follows the request into AnyIO's worker
    thread (to_thread.run_sync runs the handler in a copy of the request's context)."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        token = _TEST_REQUEST.set(True)
        try:
            await self.app(scope, receive, send)
        finally:
            _TEST_REQUEST.reset(token)


class Network:
    """Every name lookup and connection, refused and kept: (host, port). With `earlier` (the threads alive when the test
    began but its own) a lookup from one of those that is not one of the test's requests (Marked) is refused and kept
    apart (`elsewhere`): not the test's. An earlier test's served dashboard (test_dashboard_start_options: webapp.main
    with the server stubbed) leaves selfupdate's "update-serving" thread asking 127.0.0.1:<its port> for up to 15
    minutes; the remote-fetch sweep failed when it came after that test in one worker. A thread alive before the test
    can also run the test's own requests: AnyIO 4.17 keeps its worker threads across event loops, so TestClient's
    requests ran on threads of earlier tests and every lookup of the sweep was kept apart, its control included."""

    def __init__(self, earlier=()):
        self.asked = []
        self.where = {}             # (host, port) -> the thread and the code that asked first (shown on a failure)
        self.earlier = set(earlier)
        self.elsewhere = []

    def _ask(self, host, port):
        import threading
        import traceback
        if threading.current_thread() in self.earlier and not _TEST_REQUEST.get():
            self.elsewhere.append((host, port, threading.current_thread().name))
            return
        self.asked.append((host, port))
        if (host, port) not in self.where:
            frames = [f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in traceback.extract_stack()[:-2]
                      if "celeris" in f.filename or "tests" in f.filename]
            self.where[(host, port)] = (threading.current_thread().name, frames[-8:])

    def install(self, monkeypatch):
        real_getaddrinfo = socket.getaddrinfo

        def getaddrinfo(host, port, *a, **kw):
            if host in (None, "") or str(host).startswith("testserver"):
                return real_getaddrinfo(host, port, *a, **kw)
            self._ask(str(host), port)
            raise socket.gaierror(socket.EAI_NONAME, "the test refuses every network lookup")

        def connect(sock, address, *a, **kw):
            if sock.family == getattr(socket, "AF_UNIX", None):
                return _real_connect(sock, address)
            self._ask(str(address[0]), address[1] if len(address) > 1 else None)
            raise OSError("the test refuses every network connection")

        def create_connection(address, *a, **kw):
            self._ask(str(address[0]), address[1])
            raise OSError("the test refuses every network connection")

        _real_connect = socket.socket.connect
        monkeypatch.setattr(socket, "getaddrinfo", getaddrinfo)
        monkeypatch.setattr(socket.socket, "connect", connect)
        monkeypatch.setattr(socket.socket, "connect_ex", lambda s, a: connect(s, a))
        monkeypatch.setattr(socket, "create_connection", create_connection)
        return self


class Processes:
    """Every process start, refused and kept (a sweep runs handlers with all rights: nothing may leave the test)."""

    def __init__(self):
        self.started = []

    def install(self, monkeypatch):
        def refuse(*a, **kw):
            self.started.append(a[0] if a else kw.get("args"))
            raise OSError("the test refuses every process start")

        class Popen:
            def __init__(self_, *a, **kw):
                refuse(*a, **kw)
        monkeypatch.setattr(subprocess, "Popen", Popen)
        for name in ("run", "call", "check_call", "check_output"):
            monkeypatch.setattr(subprocess, name, refuse)
        monkeypatch.setattr(os, "system", refuse)
        monkeypatch.setattr(os, "fork", refuse, raising=False)
        for name in ("execv", "execve", "execvp", "execvpe", "posix_spawn", "posix_spawnp"):
            monkeypatch.setattr(os, name, refuse, raising=False)
        return self


# ------------------------------------------------------------------------------------------------------- routes
def _routes(app, methods):
    """(method, path template, route) of every route of the app answering one of `methods` (included routers too)."""
    out = []
    for path, r in access.flat_routes(app.routes):
        for m in sorted((getattr(r, "methods", None) or set()) & set(methods)):
            out.append((m, path, r))
    return out


def _params(route):
    """(kind, name, annotation, required) of a route's declared path / query parameters."""
    dep = getattr(route, "dependant", None)
    if dep is None:
        return []
    out = []
    for kind, ps in (("path", dep.path_params), ("query", dep.query_params)):
        for p in ps:
            fi = p.field_info
            out.append((kind, p.alias or p.name, getattr(fi, "annotation", str), fi.is_required()))
    return out


def _is_text(ann) -> bool:
    import typing
    if ann in (str, None) or ann is typing.Any:
        return True
    args = typing.get_args(ann)
    return bool(args) and any(a is str for a in args)


def _typical(name, ann, w):
    """A value a page would send for a parameter: a job of A for job-like names, else by type."""
    import typing
    if name in ("job", "jobs", "source", "input", "picks", "placement", "a", "b"):
        return w.ja.name
    types = (ann,) + typing.get_args(ann)
    if bool in types:
        return "false"
    if int in types or float in types:
        return "1"
    return "x"


def _url(path, values):
    """A path template filled in (values percent-encoded: a / inside a value stays a value)."""
    for k, v in values.items():
        path = path.replace("{" + k + "}", urllib.parse.quote(str(v), safe="")).replace(
            "{" + k + ":path}", urllib.parse.quote(str(v), safe=""))
    return path


def _requests(route, path, w, payloads):
    """(label, url, query) of the GETs to send: one with typical values, then each payload in each text parameter
    (declared ones, and path / name / file / ref spelled as query values a handler might read itself)."""
    ps = _params(route)
    base_path = {n: _typical(n, a, w) for k, n, a, req in ps if k == "path"}
    base_q = {n: _typical(n, a, w) for k, n, a, req in ps if k == "query" and (req or n in ("job", "jobs"))}
    yield "typical", _url(path, base_path), dict(base_q)
    declared = {n for _, n, _, _ in ps}
    for label, value in payloads.items():
        for kind, n, ann, _ in ps:
            if not _is_text(ann) and kind == "query":
                continue
            if kind == "path":
                yield f"{label} in {n}", _url(path, dict(base_path, **{n: value})), dict(base_q)
            else:
                yield f"{label} in {n}", _url(path, base_path), dict(base_q, **{n: value})
        extra = {n: value for n in ("path", "name", "file", "ref", "fn", "paths") if n not in declared}
        yield f"{label} in undeclared", _url(path, base_path), dict(base_q, **extra)


# ------------------------------------------------------------------------------------------------------- state
def _state(root):
    """The project as data: its catalog (every table's rows, hashed) and its files (size, mtime) - the catalog's own
    files left out (their pages change on reads: WAL checkpoints)."""
    files = {}
    for d, dirs, fs in os.walk(root):
        for n in fs:
            p = os.path.join(d, n)
            rel = os.path.relpath(p, root)
            if rel.startswith("project.db"):
                continue
            st = os.lstat(p)
            files[rel] = (st.st_size, st.st_mtime_ns)
        for n in dirs:
            files[os.path.relpath(os.path.join(d, n), root) + "/"] = "dir"
    cat = {}
    con = sqlite3.connect(f"file:{os.path.join(root, 'project.db')}?mode=ro", uri=True, timeout=30)
    try:
        for (t,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"):
            h = hashlib.sha256()
            for row in con.execute(f'SELECT * FROM "{t}"'):
                h.update(repr(row).encode())
            cat[t] = h.hexdigest()
    finally:
        con.close()
    return files, cat


def _diff(before, after) -> str:
    fb, cb = before
    fa, ca = after
    out = [f"catalog table {t}" for t in sorted(set(cb) | set(ca)) if cb.get(t) != ca.get(t)]
    out += [f"file {f}" for f in sorted(set(fb) | set(fa)) if fb.get(f) != fa.get(f)]
    return ", ".join(out)


# ======================================================================================================= 1 + 3
# GETs that write by design: the result they serve is made on the first ask and kept (a cache or an artifact the page
# links to). Writing anywhere else, or into the catalog, fails. (Open after 0.4, security-audit.md: such GETs should
# become POSTs; until then the cross-site rule covers those in SIDE_EFFECT_GETS.)
GET_WRITES = frozenset(webapp_security.SIDE_EFFECT_GETS)     # (found writing here: /api/project/flow - report/flow_NNN
#                                                             .png / .svg -, /api/project/jobreport - the report file and
#                                                             its audit entry report.exported)


def _sweep_gets(w, c, routes) -> dict:
    """Rules 1 and 3 over `routes` (method, path, route) with client c: {leaks, opened, refused_wrongly, writes,
    serving, procs-free}."""
    pay = _payloads(w)
    out = dict(leaks=[], opened=[], refused_wrongly=[], writes=[], serving=set())
    inside_rel = os.path.relpath(w.inside, w.A.root)
    for _, path, route in routes:
        reqs = list(_requests(route, path, w, pay))
        # the route's own file parameters given A's file: a route answering with its bytes serves files
        for kind, n, ann, _ in _params(route):
            if kind == "query" and _is_text(ann) and n not in ("job", "jobs"):
                r = c.get(reqs[0][1], params=dict(reqs[0][2], **{n: inside_rel}))
                if TOKENS["inside"] in r.content:
                    out["serving"].add((path, n))
        before = _state(w.A.root)
        for label, url, q in reqs:
            with watching([w.outside_dir, w.other, w.config]) as seen:
                r = c.get(url, params=q)
            if any(t in r.content for t in FORBIDDEN_TOKENS):
                out["leaks"].append(f"GET {path} [{label}] -> {r.status_code}")
            if seen:
                out["opened"].append(f"GET {path} [{label}] opened {sorted(set(e for e, _ in seen))}")
            pname = label.split(" in ")[-1]
            if (path, pname) in out["serving"] and label != "typical" and not (400 <= r.status_code < 500):
                out["refused_wrongly"].append(f"GET {path} [{label}] -> {r.status_code}")
        d = _diff(before, _state(w.A.root))
        if d and path not in GET_WRITES:
            out["writes"].append(f"GET {path}: {d}")
    return out


def test_no_get_reads_outside_the_project_or_changes_it(tmp_path, monkeypatch):
    """Rules 1 and 3 on every GET route, as an editor of A: no answer carries a file of outside A, no handler opens one,
    a route serving A's own file refuses every outside spelling with a 4xx, and no GET changes A's catalog or files."""
    w = _world(tmp_path, monkeypatch)
    Network().install(monkeypatch)
    procs = Processes().install(monkeypatch)
    edi = _client(w.app, w.A.root, "Edi")
    with watching([w.outside_dir]) as seen:                                 # (the control: the hook sees a read
        with open(w.link, "rb") as f:                                       #  through the planted link)
            assert f.read().startswith(TOKENS["outside"])
    assert seen, "the audit hook saw no open"
    routes = [(m, p, r) for m, p, r in _routes(w.app, {"GET"}) if p not in ACCOUNT_FILE_ROUTES]
    assert len(routes) > 200
    got = _sweep_gets(w, edi, routes)
    print(f"[route rules] {len(routes)} GET routes; serving A's own file: {sorted(got['serving'])}")
    assert ("/api/project/file", "path") in got["serving"], sorted(got["serving"])   # (the control: A's file served)
    assert not got["leaks"], "answers carrying a file outside the project:\n" + "\n".join(got["leaks"])
    assert not got["opened"], "handlers opening files outside the project:\n" + "\n".join(got["opened"])
    assert not got["refused_wrongly"], ("file routes not refusing an outside name with a 4xx:\n"
                                        + "\n".join(got["refused_wrongly"]))
    assert not got["writes"], "GETs changing the project:\n" + "\n".join(got["writes"])
    outside = [a for a in procs.started if any(str(v) in str(a) for v in _payloads(w).values())]
    assert not outside, f"processes given a request's file name: {outside}"


def test_account_file_routes_refuse_a_viewer(tmp_path, monkeypatch):
    """The routes that serve the account's files by design (GET_RULES) refuse a viewer, whatever they are asked."""
    w = _world(tmp_path, monkeypatch)
    view = _client(w.app, w.A.root, "View")
    for path in sorted(ACCOUNT_FILE_ROUTES):
        r = view.get(path, params=dict(path=w.outside, name=w.outside))
        assert r.status_code == 403, (path, r.status_code)
        assert not any(t in r.content for t in FORBIDDEN_TOKENS)



# Changes that read a file of the account the request names, by design (an Import* job's settings are grants:
# security-audit.md "Project file containment"; a 2D session loads particles from where they are): their rights are
# rule 2's (edit, or the dashboard right), not containment
ACCOUNT_FILE_CHANGES = frozenset({
    "/api/load",            # (the standalone 2D session: a particle file the editor names, ROUTES edit; as /api/browse)
    "/api/classify",        # (loads that file first when the session has none)
})
FILE_FIELDS = ("path", "paths", "ref", "refs", "file", "files", "name", "map", "maps", "model", "src", "source",
               "target", "out", "dest", "half1", "half2", "mask", "volume", "filename", "star", "mrc", "pdb", "cif",
               "stem", "key", "what", "script", "text_file", "from", "to")


def _sweep_change_files(w, c, routes) -> dict:
    """Rule 1 over changing `routes` with client c: {leaks, opened}."""
    out = dict(leaks=[], opened=[])
    for label, value in _payloads(w).items():
        for m, path, route in routes:
            body = {k: value for k in FILE_FIELDS}
            body.update(job=w.ja.name, paths=[value], refs=[value], files=[value], maps=[value])
            with watching([w.outside_dir, w.other, w.config]) as seen:
                r = _post(c, m, path, route, w, body)
            if any(t in r.content for t in FORBIDDEN_TOKENS):
                out["leaks"].append(f"{m} {path} [{label}] -> {r.status_code}")
            if seen and path not in ACCOUNT_FILE_CHANGES:
                out["opened"].append(f"{m} {path} [{label}] opened {sorted(set(e for e, _ in seen))}")
            if path in ACCOUNT_FILE_CHANGES:            # (their background load reads the named file by design: let it
                _wait_idle(c)                           #  end before the next route, whose window the hook would charge)
    return out


def _wait_idle(c, timeout=60.0):
    """Wait until the 2D session's background job (a load or a classification the last request started) has ended;
    fails when the session's status cannot be read or the job is still running after `timeout` s. (The sweep's
    payloads are not particle files, so a load ends before the engine's loader threads start.)"""
    import time
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        r = c.get("/api/status")
        assert r.status_code == 200 and "busy" in r.json(), (r.status_code, r.text[:200])
        if r.json()["busy"] is False:
            return
        time.sleep(0.2)
    raise AssertionError(f"the 2D session's job still runs after {timeout} s")


def test_no_change_reads_outside_the_project(tmp_path, monkeypatch):
    """Rule 1 on every changing route, as an editor of A: each outside spelling in every field a handler could take a
    file from - no answer carries an outside file's bytes and no handler opens one (apart from the routes that read the
    account's files by design, ACCOUNT_FILE_CHANGES)."""
    w = _world(tmp_path, monkeypatch)
    Network().install(monkeypatch)
    Processes().install(monkeypatch)
    edi = _client(w.app, w.A.root, "Edi")
    got = _sweep_change_files(w, edi, [x for x in _changing(w.app) if x[:2] not in NOT_SWEPT])
    assert not got["leaks"], "answers carrying a file outside the project:\n" + "\n".join(got["leaks"])
    assert not got["opened"], "handlers opening files outside the project:\n" + "\n".join(got["opened"])


# ======================================================================================================= 2
def _changing(app):
    return [(m, p, r) for m, p, r in _routes(app, CHANGING)]


def _query_for(route, w):
    """The required query parameters of a changing route (movie frames: id, i), typical values; open / close name
    the project they act on by ?root= (webapp_middleware TARGET_PATHS): A."""
    q = {n: _typical(n, a, w) for k, n, a, req in _params(route) if k == "query" and req}
    if route.path in ("/api/project/open", "/api/project/close"):
        q["root"] = w.A.root
    return q


def _post(c, m, path, route, w, body, **kw):
    ps = {n: _typical(n, a, w) for k, n, a, _ in _params(route) if k == "path"}
    return c.request(m, _url(path, ps), params=_query_for(route, w), json=body, **kw)


def test_every_change_refuses_a_viewer_and_another_projects_user(tmp_path, monkeypatch):
    """Rule 2 on every changing route of the app: a viewer of A is refused (403) wherever the route's rule needs more
    than read; a user of B (its owner) asking about A is refused (401 / 403) everywhere but the public routes - and on
    every GET of /api/project; A is unchanged after all of it."""
    w = _world(tmp_path, monkeypatch)
    Network().install(monkeypatch)
    procs = Processes().install(monkeypatch)
    view = _client(w.app, w.A.root, "View")
    bob = _client(w.app, w.B.root, "Bob")
    assert bob.get("/api/project").status_code == 200                       # (B is opened by its owner's login)
    bob.headers["X-Celeris-Project"] = w.A.root
    before = _state(w.A.root)
    wrong, n = [], 0
    for m, path, route in _changing(w.app):
        rule = access.ROUTES.get((m, path))
        assert rule is not None, f"{m} {path}: not in access.ROUTES"
        body = {"job": w.ja.name, "root": w.A.root}
        perm = "read" if rule.read_if is not None and rule.read_if(body) else rule.perm
        if perm not in ("read", "public"):
            n += 1
            r = _post(view, m, path, route, w, body)
            if r.status_code != 403:
                wrong.append(f"viewer: {m} {path} -> {r.status_code} {r.text[:120]}")
        if rule.perm != "public":
            r = _post(bob, m, path, route, w, body)
            if r.status_code not in (401, 403):
                wrong.append(f"user of another project: {m} {path} -> {r.status_code} {r.text[:120]}")
    for m, path, route in _routes(w.app, {"GET"}):
        if not path.startswith("/api/project") or path.startswith("/api/project/update") or path in access.PUBLIC_PATHS:
            continue
        r = bob.get(_url(path, {k: "x" for k in ("name", "fn", "k")}), params={"job": w.ja.name})
        if r.status_code not in (401, 403):
            wrong.append(f"user of another project: GET {path} -> {r.status_code}")
    assert n > 150
    assert not wrong, "\n".join(wrong)
    assert not _diff(before, _state(w.A.root)), _diff(before, _state(w.A.root))


def _mixed_body(w, target_job, other):
    """A body naming project `other` everywhere a handler could take a project from, and a job."""
    return dict(root=other.root, project=other.root, project_root=other.root, dir=other.root, folder=other.root,
                job=target_job, jobs=[target_job], source=target_job, input=target_job, inputs=[target_job],
                path=os.path.join(other.root, "jobs"), name=target_job, ref=target_job)


def _sweep_mismatch(w, edd, routes) -> list:
    """Rule 2's same-project check over changing `routes`, edd an editor of B: the changes found in A."""
    before = _state(w.A.root)
    changed = []
    q = {"root": w.A.root, "project": w.A.root}
    for m, path, route in routes:
        ps = {n: _typical(n, a, w) for k, n, a, _ in _params(route) if k == "path"}
        for job in (w.ja.name, w.jb.name):
            for hdrs in (None, [("X-Celeris-Project", w.B.root), ("X-Celeris-Project", w.A.root)],
                         [("X-Celeris-Project", w.A.root), ("X-Celeris-Project", w.B.root)]):
                kw = {}
                if hdrs is not None:
                    c = TestClient(w.app, raise_server_exceptions=False, cookies=edd.cookies)
                    kw["headers"] = hdrs + [("X-Celeris-Client", "pytest")]
                else:
                    c = edd
                c.request(m, _url(path, ps), params=dict(_query_for(route, w), **q), json=_mixed_body(w, job, w.A), **kw)
                d = _diff(before, _state(w.A.root))
                if d:
                    changed.append(f"{m} {path} (job {job}, headers {'two' if hdrs else 'B'}): {d}")
                    before = _state(w.A.root)
    return changed


def test_a_change_acts_only_on_the_project_it_was_authorised_for(tmp_path, monkeypatch):
    """Rule 2, the same project for the check and the action: an editor of B (header B, logged in to B only) sends
    every changing route a body and query naming A (root / project / path, A's job) - and again with two
    X-Celeris-Project headers (B then A, A then B). Whatever each answers, A's catalog and files stay as they were."""
    w = _world(tmp_path, monkeypatch)
    Network().install(monkeypatch)
    procs = Processes().install(monkeypatch)
    edd = _client(w.app, w.B.root, "Edd")
    assert edd.get("/api/project").status_code == 200
    changed = _sweep_mismatch(w, edd, [x for x in _changing(w.app) if x[:2] not in NOT_SWEPT])
    assert not changed, "changes to a project the request was not authorised for:\n" + "\n".join(changed)
    assert all(w.A.root not in str(a) for a in procs.started), procs.started


def test_the_sweeps_catch_planted_routes(tmp_path, monkeypatch):
    """The sweeps above find what they look for: routes planted on the app - a GET reading the path it is given, a GET
    writing into the project, a POST reading a file it is given, a POST acting on the project its body names - each
    fail their sweep (as such routes added to the dashboard would)."""
    from fastapi import Body
    from fastapi.responses import Response
    w = _world(tmp_path, monkeypatch)
    root = w.A.root

    def read(path: str = ""):
        with open(os.path.join(root, path), "rb") as f:
            return Response(f.read()[:64])

    def write(job: str = ""):
        with open(os.path.join(root, "planted.txt"), "a") as f:
            f.write(job)
        return {}

    def post_read(body: dict = Body(...)):
        return read(str(body.get("path") or ""))

    def post_other(body: dict = Body(...)):
        Project(str(body["root"])).new_job("ImportMap", {}, [], "planted")
        return {}
    for path, fn, how in (("/api/project/zz-read", read, "get"), ("/api/project/zz-write", write, "get"),
                          ("/api/project/zz-post-read", post_read, "post"),
                          ("/api/project/zz-other", post_other, "post")):
        getattr(w.app, how)(path)(fn)                # (before any request: Access lists the routes once)
        if how == "post":
            monkeypatch.setitem(access.ROUTES, ("POST", path), access.Rule("edit"))
    planted = {p: (m, p, r) for m, p, r in _routes(w.app, {"GET", "POST"}) if "/zz-" in p}
    edi = _client(w.app, w.A.root, "Edi")
    got = _sweep_gets(w, edi, [planted["/api/project/zz-read"], planted["/api/project/zz-write"]])
    assert any("zz-read" in x for x in got["leaks"]) and any("zz-read" in x for x in got["opened"]), got
    assert any("zz-write" in x for x in got["writes"]), got
    got = _sweep_change_files(w, edi, [planted["/api/project/zz-post-read"]])
    assert got["leaks"] and got["opened"], got
    edd = _client(w.app, w.B.root, "Edd")
    assert edd.get("/api/project").status_code == 200
    assert _sweep_mismatch(w, edd, [planted["/api/project/zz-other"]])


# ======================================================================================================= 4
ALLOWED_HOST_SUFFIXES = ("rcsb.org", "ebi.ac.uk", "uniprot.org", "wwpdb.org", "pdbj.org", "github.com",
                         "githubusercontent.com", "ncbi.nlm.nih.gov", "cryoetdataportal.czscience.com",
                         "cryoetdataportal.cziscience.com", "mrc-lmb.cam.ac.uk", "pypi.org", "pythonhosted.org",
                         "download.pytorch.org", "crossref.org")
SSRF = ("evil.example/x", "127.0.0.1:22", "http://" + ".".join(["169", "254"] * 2) + "/latest/meta-data/", "1abc@evil.example",
        "x/../../@evil.example#", "ftp://evil.example/")


def _host_ok(host) -> bool:
    h = str(host).lower().rstrip(".")
    return any(h == s or h.endswith("." + s) for s in ALLOWED_HOST_SUFFIXES)


def test_remote_fetches_go_only_to_the_documented_services(tmp_path, monkeypatch):
    """Rule 4 on every route: host-like values in every text parameter and every body field a fetch could read (ids
    of PDB / EMDB / UniProt / AlphaFold / EMPIAR entries, names, sources, urls) - the dashboard's account with every
    right, a project without users. Every name lookup and connection is refused and kept: each host asked must be one
    of the services the code names (netssl.py's list), never the value's host, a loopback or a link-local address.
    No process gets such a value either."""
    import threading
    earlier = [t for t in threading.enumerate() if t is not threading.current_thread()]    # (the test's own thread and
    w = _world(tmp_path, monkeypatch, with_users=False)                 # those its dashboard starts are the test's)
    net, procs = Network(earlier).install(monkeypatch), Processes().install(monkeypatch)
    c = _client(Marked(w.app), w.A.root)
    for value in SSRF:
        for m, path, route in _changing(w.app):
            if (m, path) in NOT_SWEPT:
                continue
            body = {k: value for k in ("pdb", "emdb", "uniprot", "alphafold", "entry", "id", "acc", "accession", "url",
                                       "host", "source", "name", "code", "key", "af", "assembly", "mirror", "server",
                                       "remote", "pfam", "dataset", "query", "text", "sequence")}
            body.update(job=w.ja.name, ids=[value], pdbs=[value])
            _post(c, m, path, route, w, body)
        for _, path, route in _routes(w.app, {"GET"}):
            if path in ACCOUNT_FILE_ROUTES or path.startswith(("/docs", "/web/", "/redoc", "/openapi")):
                continue
            ps = _params(route)                     # (every text parameter at once: job / jobs stay A's job)
            pp = {n: (value if n not in ("job", "jobs") else w.ja.name) for k, n, a, _ in ps if k == "path"}
            q = {n: (value if _is_text(a) and n not in ("job", "jobs") else _typical(n, a, w))
                 for k, n, a, req in ps if k == "query"}
            c.get(_url(path, pp), params=dict({k: value for k in ("url", "host", "entry", "id", "pdb", "emdb")}, **q))
    # the control: a fetch that should go out does reach the refusing resolver
    n0 = len(net.asked)
    r = c.post("/api/project/sample/fetch", json=dict(pdb=["1abc"], apply=False))
    bad = sorted({h for h, _ in net.asked if not _host_ok(h)})
    assert not bad, f"hosts asked that the code does not name: {bad}; asked from: " + str(
        {k: v for k, v in net.where.items() if k[0] in bad})
    assert any(_host_ok(h) for h, _ in net.asked[n0:]), (
        f"the control fetch did not reach the network layer: {net.asked[n0:][:5]}; it answered {r.status_code} "
        f"{r.text[:300]}; asked from threads alive before the test: {net.elsewhere[:5]}")
    leaked = [a for a in procs.started if any(s in str(a) for s in ("evil.example", "169.254", "127.0.0.1:22"))]
    assert not leaked, leaked


# ======================================================================================================= 6
def test_every_change_refuses_another_site(tmp_path, monkeypatch):
    """Rule 6 on every changing route and every GET that writes (SIDE_EFFECT_GETS): a browser request of another site -
    its Origin, else its Referer, Sec-Fetch-Site cross-site / same-site, Origin null, or nothing naming this dashboard
    (no Origin, no Referer, no X-Celeris-* header) - is refused with 403 before any handler runs; the same request with
    this dashboard's Origin passes that check. A project without users and no password: the strictest case (no cookie
    to withhold)."""
    w = _world(tmp_path, monkeypatch, with_users=False)
    Network().install(monkeypatch)
    procs = Processes().install(monkeypatch)
    br = TestClient(w.app, raise_server_exceptions=False)
    br.headers.pop("X-Celeris-Client", None)
    before = _state(w.A.root)
    foreign = {
        "Origin of another site": {"Origin": "http://evil.example"},
        "Origin of another port": {"Origin": "http://testserver:9999"},
        "Origin https of this host": {"Origin": "https://testserver"},
        "Origin null": {"Origin": "null"},
        "Referer of another site": {"Referer": "http://evil.example/page"},
        "Sec-Fetch-Site cross-site": {"Sec-Fetch-Site": "cross-site"},
        "Sec-Fetch-Site same-site": {"Sec-Fetch-Site": "same-site", "Origin": "http://testserver"},
        "nothing naming the dashboard": {},
    }
    wrong = []
    for m, path, route in _changing(w.app):
        for label, h in foreign.items():
            r = _post(br, m, path, route, w, {"job": w.ja.name}, headers=h)
            if r.status_code != 403:
                wrong.append(f"{m} {path} [{label}] -> {r.status_code}")
    for path in sorted(webapp_security.SIDE_EFFECT_GETS):
        for label in ("Origin of another site", "Referer of another site", "Sec-Fetch-Site cross-site",
                      "nothing naming the dashboard"):
            r = br.get(path, params={"job": w.ja.name}, headers=foreign[label])
            if r.status_code != 403:
                wrong.append(f"GET {path} [{label}] -> {r.status_code}")
    assert not wrong, "requests of another site not refused:\n" + "\n".join(wrong)
    assert not _diff(before, _state(w.A.root))
    # the control: this dashboard's own page passes the check (whatever the handler then answers)
    ok = br.post("/api/project/valueplot/density", json={}, headers={"Origin": "http://testserver"})
    assert ok.status_code != 403 or "another site" not in ok.text, ok.text
