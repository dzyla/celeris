# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The dashboard's start-up text (celeris/startinfo.py): addresses for other computers, the ssh tunnel command, the
lines for a dashboard on this computer only or on the network, colours only on a terminal (CPU, no network)."""
import io
import shutil
import subprocess

import pytest

from celeris import startinfo as S


def _text(lines):
    return "\n".join(t for _, t in lines)


ADDR = {"name": "scope-pc.lab.example", "ips": ["192.0.2.3"], "ssh": None}


def test_ssh_session_and_tunnel():
    s = S.ssh_session({"SSH_CONNECTION": "198.51.100.9 50122 192.0.2.3 2222"})
    assert s == {"client": "198.51.100.9", "server": "192.0.2.3", "port": 2222}
    assert S.ssh_session({}) is None and S.ssh_session({"SSH_CONNECTION": "x"}) is None
    assert S.tunnel_command(8765, "ann", "192.0.2.3", "127.0.0.1", 2222) == "ssh -N -L 8765:localhost:8765 -p 2222 ann@192.0.2.3"
    assert S.tunnel_command(8770, "ann", "h", "0.0.0.0", 22) == "ssh -N -L 8770:localhost:8770 ann@h"
    assert S.tunnel_command(8765, "ann", "h", "192.0.2.3") == "ssh -N -L 8765:192.0.2.3:8765 ann@h"


def test_usable_addresses():
    assert S._usable("192.0.2.3") and S._usable("203.0.113.50")
    bridge = str(next(S._BRIDGES[0].hosts()))                  # (docker's default bridge)
    for bad in ("127.0.0.1", "fe80::1", "0.0.0.0", bridge, "::1", "nonsense"):
        assert not S._usable(bad), bad


def test_addresses_of_one_listen_address_and_ssh_server_first():
    a = S.addresses("203.0.113.9", {})
    assert a["ips"] == ["203.0.113.9"]
    b = S.addresses("0.0.0.0", {"SSH_CONNECTION": "198.51.100.9 50122 203.0.113.4 22"})
    assert b["ips"][0] == "203.0.113.4" and b["ssh"]["server"] == "203.0.113.4"


def test_loopback_skips_route_and_dns_lookups(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("loopback dashboard should not probe the network")

    monkeypatch.setattr(S, "_route_ip", unexpected)
    monkeypatch.setattr(S.socket, "getfqdn", unexpected)
    monkeypatch.setattr(S.socket, "getaddrinfo", unexpected)
    monkeypatch.setattr(S.socket, "gethostname", lambda: "scope-pc")
    for host in ("127.0.0.1", "localhost", "::1"):
        addr = S.addresses(host, {"SSH_CONNECTION": "198.51.100.9 50122 203.0.113.4 2222"})
        assert addr["name"] == "scope-pc" and not addr["ips"]
        assert addr["ssh"]["server"] == "203.0.113.4" and addr["ssh"]["port"] == 2222


def test_network_dashboard_names_host_and_ip():
    L = S.banner(scheme="http", port=8765, listen_host="0.0.0.0", local_base="http://127.0.0.1:8765", addr=ADDR,
                 version="0.4.2", user="ann")
    t = _text(L)
    assert "Celeris 0.4.2 dashboard is running (port 8765)" in t
    assert "from another computer:   http://scope-pc.lab.example:8765/project" in t
    assert "or  http://192.0.2.3:8765/project" in t and "firewall blocks port 8765" in t
    assert "ssh -N -L 8765:localhost:8765 ann@scope-pc.lab.example" in t
    assert S.network_base("http", 8765, "0.0.0.0", ADDR) == "http://scope-pc.lab.example:8765"
    c = _text(S.closing(listen_host="0.0.0.0", tls=False, prefix="", local_base="http://127.0.0.1:8765"))
    assert "unencrypted" in c and "Celeris dashboard on http://127.0.0.1:8765 " in c


def test_local_dashboard_says_how_to_reach_it():
    addr = {"name": "scope-pc", "ips": ["203.0.113.4"], "ssh": {"client": "1.2.3.4", "server": "203.0.113.4", "port": 22}}
    L = S.banner(scheme="http", port=8765, listen_host="127.0.0.1", local_base="http://127.0.0.1:8765", addr=addr,
                 user="ann", has_screen=False, open_asked=True)
    t = _text(L)
    assert "not directly" in t and "--host 0.0.0.0" in t and "No screen here" in t
    assert "ssh -N -L 8765:localhost:8765 ann@203.0.113.4" in t           # the address the ssh client reached
    assert S.network_base("http", 8765, "127.0.0.1", addr) is None
    assert "unencrypted" not in _text(S.closing(listen_host="127.0.0.1", tls=False, prefix=""))


def test_proxy_and_tls():
    L = S.banner(scheme="https", port=8765, listen_host="0.0.0.0", local_base="https://127.0.0.1:8765", addr=ADDR,
                 prefix="/celeris", tls=True)
    t = _text(L)
    assert "/celeris/project" in t and "ssh -N" not in t
    assert "unencrypted" not in _text(S.closing(listen_host="0.0.0.0", tls=True, prefix=""))


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_colours_only_on_a_terminal(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm")
    plain, tty = io.StringIO(), _Tty()
    S.render([("title", "hello"), ("text", "")], plain)
    S.render([("title", "hello"), ("text", "")], tty)
    assert plain.getvalue() == "hello\n\n" and "\x1b[" in tty.getvalue()
    monkeypatch.setenv("NO_COLOR", "1")
    t2 = _Tty()
    S.render([("title", "hello")], t2)
    assert "\x1b[" not in t2.getvalue()


@pytest.mark.parametrize("launcher", ["wslview", "powershell.exe"])
def test_wsl_interop_opens_the_windows_browser_without_display(monkeypatch, launcher):
    import webbrowser
    from celeris import dashboards, webapp

    monkeypatch.setattr(S.sys, "platform", "linux")
    for name in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "WSL_INTEROP"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(shutil, "which", lambda name, **kwargs: launcher if name == launcher else None)
    assert not S.has_screen()
    monkeypatch.setenv("WSL_INTEROP", "/run/WSL/1_interop")
    assert S.has_screen()
    monkeypatch.setattr(dashboards, "ping", lambda *args, **kwargs: ("answers", None))
    monkeypatch.setattr(webbrowser, "open", lambda url: pytest.fail("unexpected Linux browser"))
    calls = []

    def launch(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0)

    monkeypatch.setattr(subprocess, "run", launch)
    base, page = "http://127.0.0.1:8765", "/studio?x=1&y=2#view"
    assert webapp._open_in_browser(base, "", page)
    (cmd, kwargs), = calls
    assert cmd[0] == launcher and not kwargs.get("shell")
    assert base + page in cmd or kwargs.get("input", "").strip() == base + page


def test_login_node_is_recognised_and_only_warned_about(tmp_path):
    bin_ = tmp_path / "bin"
    bin_.mkdir()
    (bin_ / "sbatch").write_text("#!/bin/sh\n")
    (bin_ / "sbatch").chmod(0o755)
    (bin_ / "sbatch.bat").write_text("@echo off\n")             # (Windows finds a command by its extension)
    env = {"PATH": str(bin_)}
    for host in ("login1", "login-ci2.site.example", "hpc-login10", "submit", "head01", "mycluster-headnode"):
        assert S.login_node(env, host) == host.split(".")[0], host
    for host in ("lab-workstation", "gpu-node7", "headphones", "ahead", "node-12"):
        assert S.login_node(env, host) is None, host
    assert S.login_node({"PATH": str(tmp_path)}, "login1") is None                      # no scheduler here
    assert S.login_node(dict(env, SLURM_JOB_ID="12"), "login1") is None                 # inside a job
    assert S.login_node(dict(env, CELERIS_LOGIN_NODE="off"), "login1") is None
    assert S.login_node({"PATH": "", "CELERIS_LOGIN_NODE": "on"}, "hpc2") == "hpc2"     # a name nobody can guess
    text = " ".join(S.login_warning("login1"))
    assert "login1" in text and "check your site's rules" in text and "compute node" in text
