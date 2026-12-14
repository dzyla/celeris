# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""celeris-web on a taken port: the next free one, with a warning (several dashboards on one workstation)."""
import os
import socket
import subprocess
import sys
import time

from celeris import webapp


def _taken():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    s.listen(1)
    return s, s.getsockname()[1]


def test_free_port_skips_a_taken_one():
    s, p = _taken()
    try:
        q = webapp.free_port("127.0.0.1", p)
        assert q is not None and q > p
        assert webapp.free_port("127.0.0.1", p, tries=0) is None
    finally:
        s.close()


def test_dashboard_starts_on_the_next_port_with_a_warning(tmp_path):
    s, p = _taken()
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([os.getcwd(), os.environ.get("PYTHONPATH", "")]))
    env.pop(webapp.PORT_ENV, None)
    pr = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(p), "--workdir", str(tmp_path / "w")],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, cwd=str(tmp_path))
    try:
        lines, t0 = [], time.time()
        while time.time() - t0 < 60:
            ln = pr.stdout.readline()
            if not ln:
                break
            lines.append(ln)
            if "Celeris dashboard on" in ln:
                break
        out = "".join(lines)
        assert f"port {p} on 127.0.0.1 is in use" in out and "WARNING" in out, out
        served = int(out.split("Celeris dashboard on http://127.0.0.1:")[1].split()[0])
        assert served > p
    finally:
        pr.terminate()
        pr.wait(10)
        s.close()


def test_free_port_takes_a_port_whose_connections_are_closing():
    """After a dashboard restart the port's last connections sit in TIME_WAIT for a minute: uvicorn can bind it
    (SO_REUSEADDR), so free_port must not move to the next port (the cluster's restarted dashboard came up on 8800)."""
    import os
    import socket
    if os.name == "nt":
        return
    srv = socket.socket()
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    port = srv.getsockname()[1]
    cl = socket.create_connection(("127.0.0.1", port))
    conn, _ = srv.accept()
    conn.close()                    # the server side closes first: its end goes to TIME_WAIT
    cl.close()
    srv.close()
    assert webapp.free_port("127.0.0.1", port, tries=0) == port
