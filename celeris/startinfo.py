# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""What the dashboard prints when it starts: where to open it (this computer, other computers), how to log in, and the
ssh tunnel command for a laptop, grouped under short headings so that the one line a user needs stands out.

`addresses` finds the names other computers can use: this machine's host name (its FQDN when it has one), the address
of the network interface that carries the default route (a UDP socket "connected" to a private address: no packet is
sent), and, in an ssh session, the address the user's ssh client reached (SSH_CONNECTION). Loopback, link-local and
container-bridge addresses are left out. `banner` returns (style, text) lines; `render` writes them, with colours only
on a terminal that shows them (NO_COLOR and TERM=dumb respected).
"""
from __future__ import annotations

import ipaddress
import os
import re
import shutil
import socket
import sys

ANY = ("0.0.0.0", "::", "")
LOOPBACK = ("127.0.0.1", "localhost", "::1")
_BRIDGES = (ipaddress.ip_network((0xAC110000, 16)),)      # docker's default bridge 172.17/16: not reachable from other computers


def _usable(ip: str) -> bool:
    try:
        a = ipaddress.ip_address(ip)
    except ValueError:
        return False
    return not (a.is_loopback or a.is_link_local or a.is_unspecified or a.is_multicast
                or any(a in n for n in _BRIDGES))


def ssh_session(env=None) -> dict | None:
    """The ssh connection this process runs in: {client, server, port} (SSH_CONNECTION = client_ip client_port
    server_ip server_port), None outside one."""
    env = os.environ if env is None else env
    parts = (env.get("SSH_CONNECTION") or "").split()
    if len(parts) != 4:
        return None
    try:
        return {"client": parts[0], "server": parts[2], "port": int(parts[3])}
    except ValueError:
        return None


def _route_ip() -> str | None:
    """The address of the interface that carries the default route (no packet is sent by a UDP connect)."""
    lan = str(ipaddress.IPv4Address(0x0AFFFFFF))            # (the last address of 10/8: a LAN route without a default one)
    for target in ((lan, 1), ("192.0.2.1", 1)):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect(target)
                ip = s.getsockname()[0]
            if _usable(ip):
                return ip
        except OSError:
            continue
    return None


def _short_name() -> str:
    try:
        return socket.gethostname()
    except OSError:
        return ""


def host_name() -> str:
    """This machine's name for other computers: its FQDN when it has a dotted one that resolves, else the host name."""
    short = _short_name()
    try:
        fqdn = socket.getfqdn()
    except OSError:
        fqdn = ""
    if fqdn and "." in fqdn and not fqdn.startswith("localhost") and fqdn != short:
        try:
            socket.getaddrinfo(fqdn, None)
            return fqdn
        except OSError:
            pass
    return short


def addresses(listen_host: str, env=None) -> dict:
    """{"name": host name, "ips": [addresses other computers may use], "ssh": ssh_session or None}. For a dashboard
    listening on one address, that address alone."""
    ssh = ssh_session(env)
    if listen_host in LOOPBACK:  # Only the ssh example needs a name. Avoid route probes and DNS on local starts.
        return {"name": _short_name(), "ips": [], "ssh": ssh}
    if listen_host not in ANY:
        return {"name": "", "ips": [listen_host], "ssh": ssh}
    ips: list[str] = []
    if ssh and _usable(ssh["server"]):
        ips.append(ssh["server"])
    ip = _route_ip()
    if ip and ip not in ips:
        ips.append(ip)
    name = host_name()
    try:
        for info in socket.getaddrinfo(name, None, socket.AF_INET):
            a = info[4][0]
            if _usable(a) and a not in ips:
                ips.append(a)
    except OSError:
        pass
    return {"name": name, "ips": ips[:3], "ssh": ssh}


def _url_part(host: str) -> str:
    return f"[{host}]" if ":" in host and not host.startswith("[") else host


def tunnel_command(port: int, user: str, target: str, listen_host: str, ssh_port: int | None = None) -> str:
    """The ssh command a user runs on their own computer: this dashboard's port forwarded to the same port there."""
    to = "localhost" if listen_host in ANY or listen_host in LOOPBACK else _url_part(listen_host)
    p = f" -p {ssh_port}" if ssh_port and ssh_port != 22 else ""
    return f"ssh -N -L {port}:{to}:{port}{p} {user}@{target}"


def network_base(scheme: str, port: int, listen_host: str, addr: dict) -> str | None:
    """The address another computer opens, None when the dashboard listens on this computer only."""
    if listen_host in LOOPBACK:
        return None
    host = addr["name"] or (addr["ips"][0] if addr["ips"] else "")
    if listen_host not in ANY:
        host = listen_host
    return f"{scheme}://{_url_part(host)}:{port}" if host else None


def banner(*, scheme: str, port: int, listen_host: str, local_base: str, addr: dict, page: str = "/project",
           version: str = "", project: str | None = None, prefix: str = "", user: str = "",
           has_screen: bool = True, open_asked: bool = False, tls: bool = False) -> list[tuple[str, str]]:
    """The start-up lines up to (not including) the login: (style, text); styles title / head / url / text / warn /
    cmd / key / dim."""
    L: list[tuple[str, str]] = []
    add = lambda style, text="": L.append((style, text))      # noqa: E731
    add("text")
    add("title", f"  Celeris{' ' + version if version else ''} dashboard is running (port {port})")
    add("dim", f"  project: {project}" if project else "  no project open yet: open or make one on the page")
    add("text")
    add("head", "  Open it")
    if prefix:
        add("text", f"    through the proxy that forwards {prefix}/ to this port:  {prefix}{page}")
    add("url", f"    on this computer:        {local_base}{page}")
    net = network_base(scheme, port, listen_host, addr)
    if net:
        others = [f"{scheme}://{_url_part(ip)}:{port}{page}" for ip in addr["ips"] if f"//{_url_part(ip)}:" not in net]
        add("url", f"    from another computer:   {net}{page}")
        for o in others[:2]:
            add("url", f"                         or  {o}")
        add("dim", f"    (If it does not load there, a firewall blocks port {port}: use the ssh tunnel below.)")
    else:
        add("text", "    from another computer:   not directly - this dashboard listens on this computer only.")
        add("dim", "    Use the ssh tunnel below, or start it with --host 0.0.0.0 to listen on the network.")
    if open_asked and not has_screen:
        add("dim", "    (No screen here, so no browser was opened: open the address on your own computer.)")
    if not prefix:
        target = (addr["ssh"]["server"] if addr.get("ssh") else "") or addr.get("name") or \
                 (addr["ips"][0] if addr.get("ips") else "this-computer")
        cmd = tunnel_command(port, user or "you", target, listen_host, (addr.get("ssh") or {}).get("port"))
        add("text")
        add("head", "  From a laptop through ssh (works through most firewalls, and is encrypted)")
        add("text", "    1. On the laptop, run:")
        add("cmd", f"         {cmd}")
        add("text", f"    2. Then open {scheme}://localhost:{port}{page} in the laptop's browser.")
        add("dim", "    (Use the same name or address you use for ssh if it differs; keep that window open.)")
    return L


SUBMIT = ("sbatch", "bsub", "qsub")
_LOGIN_NAME = re.compile(r"(^|[-_])(login|logon|submit|frontend|headnode|head)(node)?[-_]?[a-z]{0,3}\d*($|[-_])", re.I)


def login_node(env=None, host: str | None = None) -> str | None:
    """The host name when this machine looks like a cluster's login node, else None: a scheduler's submit command on
    PATH, no batch job around this process, and a host name like login1, hpc-login2, submit, head01. CELERIS_LOGIN_NODE
    on / off says it instead (login nodes have other names too). Only for a warning: nothing is refused by it."""
    from .gpulock import BATCH_ENV, _OFF, _ON
    env = os.environ if env is None else env
    host = (socket.gethostname() if host is None else host).split(".")[0]
    said = str(env.get("CELERIS_LOGIN_NODE") or "").strip().lower()
    if said in _ON:
        return host or "this computer"
    if said and said in _OFF or any(env.get(k) for k in BATCH_ENV):
        return None
    if not _LOGIN_NAME.search(host):
        return None
    return host if any(shutil.which(c, path=env.get("PATH", os.defpath)) for c in SUBMIT) else None


def login_warning(host: str) -> list[str]:
    """What the start-up text and the page say on a login node: what may be forbidden, what runs here, what to do."""
    return [f"{host} looks like a cluster's login node. Some sites allow a dashboard there, others allow no computation "
            "or long-running programs: check your site's rules.",
            "The dashboard itself computes a little (previews, training the hand picker). Where that is not allowed, "
            "start it inside a job on a compute node, and send jobs to the cluster (Project > Compute & storage)."]


def closing(*, listen_host: str, tls: bool, prefix: str, local_base: str = "") -> list[tuple[str, str]]:
    """The lines after the login: the security note (plain http on the network) and how to stop."""
    L: list[tuple[str, str]] = [("text", "")]
    if listen_host not in LOOPBACK and not tls:
        if prefix:
            L.append(("warn", "  Note: plain http between the proxy and this port; the proxy's own address should be "
                              "https."))
        else:
            L.append(("warn", "  Note: other computers reach this page over plain http, so the password crosses the "
                              "network unencrypted."))
            L.append(("warn", "        The ssh tunnel above encrypts it; for https see docs/guide-shared.md."))
        L.append(("text", ""))
    on = f" on {local_base}" if local_base else ""       # (scripts and tests find the dashboard by this phrase)
    L.append(("text", f"  Keep this window open. Ctrl+C stops the Celeris dashboard{on} (running jobs keep going)."))
    L.append(("text", ""))
    return L


_STYLE = {"key": "1;33", "title": "1;32", "head": "1", "url": "36", "cmd": "1;36", "warn": "33", "dim": "2", "text": ""}


def colours_ok(out, env=None) -> bool:
    env = os.environ if env is None else env
    try:
        return not (env.get("NO_COLOR") or env.get("TERM") == "dumb") and bool(out.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def render(lines, out=None) -> None:
    out = out or sys.stdout
    c = colours_ok(out)
    for style, text in lines:
        code = _STYLE.get(style, "")
        out.write((f"\x1b[{code}m{text}\x1b[0m" if c and code and text else text) + "\n")
    out.flush()


def wsl_browser(env=None, platform: str | None = None) -> str | None:
    """A Windows URL launcher for a local WSL session without a Linux display."""
    env = os.environ if env is None else env
    if not (platform or sys.platform).startswith("linux") or not env.get("WSL_INTEROP") or env.get("SSH_CONNECTION"):
        return None
    if env.get("DISPLAY") or env.get("WAYLAND_DISPLAY"):
        return None
    path = env.get("PATH", os.defpath)
    return shutil.which("wslview", path=path) or shutil.which("powershell.exe", path=path)


def has_screen(env=None, platform: str | None = None) -> bool:
    """A browser can open on Windows, macOS, a Linux display, or through WSL interop."""
    env = os.environ if env is None else env
    platform = platform or sys.platform
    return platform.startswith(("win", "darwin")) or bool(env.get("DISPLAY") or env.get("WAYLAND_DISPLAY")
                                                         or wsl_browser(env, platform))
