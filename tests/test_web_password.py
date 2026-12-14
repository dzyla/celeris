# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Every dashboard has a password (webauth.py): a dashboard started without one
uses this account's generated password, prints it with a login link at a terminal (elsewhere: where to find it),
keeps it - and its logins - across a restart,
and Logout ends a login on the server. celeris web --show-password prints it again. A real dashboard process each."""
import http.client
import os
import re
import socket
import subprocess
import sys
import time
import urllib.parse

import pytest

pytestmark = pytest.mark.skipif(sys.platform == "win32", reason="POSIX file modes")
NO_PW = ("CELERIS_WEB_PASSWORD", "CELERIS_WEB_PASSWORD_FILE", "CELERIS_WEB_NO_PASSWORD")


def _env(tmp_path):
    env = {k: v for k, v in os.environ.items() if k not in NO_PW}
    env.update(PYTHONPATH=os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]),
               CELERIS_CONFIG_DIR=str(tmp_path / "cfg"), CELERIS_PROJECTS=str(tmp_path / "cfg" / "projects.json"),
               CELERIS_GPU_LOCKS="off", CELERIS_DEVICE="cpu", CELERIS_UPDATE_CHECK="off", CUDA_VISIBLE_DEVICES="")
    return env


def _port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def _start(tmp_path, port, stdout=subprocess.PIPE):
    pr = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--workdir", str(tmp_path / "w")],
                          stdout=stdout, stderr=subprocess.STDOUT, text=True, env=_env(tmp_path), cwd=str(tmp_path))
    return pr


def _lines(pr, until="log in:", wait=90):
    """Its output up to the line with until (or what came within wait seconds: a dashboard that prints no such line
    keeps running silently)."""
    import selectors
    sel = selectors.DefaultSelector()
    sel.register(pr.stdout, selectors.EVENT_READ)
    fd = pr.stdout.fileno()
    buf, t0 = b"", time.time()                  # (read from the descriptor: a text readline buffers lines that came in
    while time.time() - t0 < wait:              # one write, which select then never reports)
        if not sel.select(timeout=1.0):
            if buf and b"Celeris dashboard on" in buf and time.time() - t0 > 20:
                break                                   # (started, and nothing more is coming)
            continue
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        buf += chunk
        if until.encode() in buf and buf.endswith(b"\n"):
            break
    return buf.decode("utf-8", "replace")


def _ready(port, wait=60):
    t0 = time.time()
    while time.time() - t0 < wait:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return
        except OSError:
            time.sleep(0.2)
    raise AssertionError("the dashboard did not start")


def _get(port, path, cookie=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = dict(headers or {})
    if cookie:
        h["Cookie"] = cookie
    c.request("GET", path, headers=h)
    r = c.getresponse()
    r.read()
    return r


def _cookie(r):
    for k, v in r.getheaders():
        if k.lower() == "set-cookie" and v.startswith("celeris_session_"):
            return v.split(";")[0]
    return None


def _stop(pr):
    pr.terminate()
    try:
        pr.wait(15)
    except subprocess.TimeoutExpired:
        pr.kill()
        pr.wait(5)


def _post(port, path, cookie=None, headers=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    h = {"Origin": f"http://127.0.0.1:{port}", **(headers or {})}       # (the dashboard's own page posts it)
    if cookie:
        h["Cookie"] = cookie
    c.request("POST", path, headers=h)
    r = c.getresponse()
    r.read()
    return r


def _show(tmp_path, port):
    return subprocess.run([sys.executable, "-m", "celeris.webapp", "--show-password", "--port", str(port)],
                          capture_output=True, text=True, env=_env(tmp_path), cwd=str(tmp_path), timeout=60)


def test_shown_login_link_logs_in_and_a_restart_keeps_it(tmp_path):
    """The start's output is a pipe here: it names where the password is, never the password or a link (a terminal
    gets both: tests/test_dashboard_hardening.py); --show-password prints them."""
    port = _port()
    pr = _start(tmp_path, port)
    try:
        out = _lines(pr, until="login required")
        _ready(port)
        f = tmp_path / "cfg" / "dashboard" / "password"
        pw = f.read_text(encoding="utf-8").strip()
        assert pw and (f.stat().st_mode & 0o077) == 0
        assert pw not in out and "token=" not in out and "--show-password" in out, out
        show = _show(tmp_path, port)
        assert show.returncode == 0 and f"password: {pw}" in show.stdout, show.stdout
        link = re.search(r"^log in:\s+(\S+)", show.stdout, re.M).group(1)
        assert _get(port, "/api/projects").status == 401                      # nothing without a login
        assert _get(port, "/project", headers={"Accept": "text/html"}).status == 303
        u = urllib.parse.urlsplit(link)
        assert u.netloc == f"127.0.0.1:{port}"
        r = _get(port, f"{u.path}?{u.query}")
        assert r.status == 303 and r.getheader("location") == "/project"     # the token leaves the address bar
        ck = _cookie(r)
        assert ck and _get(port, "/api/projects", ck).status == 200
        assert _cookie(_get(port, f"{u.path}?{u.query}")) is None             # a link works once
        assert _get(port, "/api/projects", headers={"X-Celeris-Password": pw}).status == 200   # scripts
    finally:
        _stop(pr)
    pr = _start(tmp_path, port)                                              # the same command again
    try:
        _lines(pr, until="login required")
        _ready(port)
        assert f.read_text(encoding="utf-8").strip() == pw
        assert _get(port, "/api/projects", ck).status == 200                  # still logged in
        _get(port, "/logout", ck)                                            # (a GET: a page, it ends nothing)
        assert _get(port, "/api/projects", ck).status == 200
        _post(port, "/logout", ck)
        assert _get(port, "/api/projects", ck).status == 401                  # Logout ended it on the server
    finally:
        _stop(pr)
    show = _show(tmp_path, port)
    assert show.returncode == 0 and f"password: {pw}" in show.stdout and f"127.0.0.1:{port}/login?token=" in show.stdout


def test_a_log_file_others_can_read_gets_no_password(tmp_path):
    port = _port()
    log = tmp_path / "web.log"
    with open(log, "w", encoding="utf-8") as fh:
        os.chmod(log, 0o644)
        pr = _start(tmp_path, port, stdout=fh)
        try:
            _ready(port)
            t0 = time.time()
            while "login required" not in log.read_text(encoding="utf-8") and time.time() - t0 < 30:
                time.sleep(0.2)
        finally:
            _stop(pr)
    text = log.read_text(encoding="utf-8")
    pw = (tmp_path / "cfg" / "dashboard" / "password").read_text(encoding="utf-8").strip()
    assert pw not in text and "token=" not in text and "--show-password" in text, text
