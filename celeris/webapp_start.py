# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Dashboard: the process - its listening socket and port, the server's log without login tokens, the lines printed at
the start, the browser opened, a running dashboard handed the request instead of starting another (_hand_over), the
supervised start, and the background loops' stop (stop_background). webapp.main uses these. Moved from webapp.py.
"""
from __future__ import annotations

import logging
import os
import socket
import time

__all__ = ('CWD_PROJECT_ENV', 'LISTEN_FD_ENV', 'OLD_WORKDIR', 'OLD_WORKDIR_FILES', 'PORT_ENV', 'PORT_TRIES',
           'REPLACED', 'REPLACED_ENV', '_RedactLog', '_dashboard_page', '_hand_over', '_interactive',
           '_keep_window_on_error', '_loopback', '_open_in_browser', '_print_login', '_running', '_started_text',
           '_supervised_command', '_url_host', 'bind_socket', 'default_workdir', 'free_port', 'listen_socket',
           'redact_server_logs', 'show_password', 'stop_background')


_running = []                            # one stop function per create() of this process
REPLACED: set = set()                    # pids of dashboards this start ended (--replace): their served projects come back
REPLACED_ENV = "CELERIS_REPLACED_PIDS"


def stop_background(timeout: float = 10.0):
    """End the background loops (queue, previews, live ticks, catalog closer) of every dashboard this process created.
    A served dashboard lives as long as its process and never calls this. Tests do (tests/conftest.py): a loop left
    running follows the environment of whichever test comes next, and the queue's forget_other_tickets drops that
    test's tickets from its ledger."""
    while _running:
        _running.pop()(timeout)
    from . import integrity                     # (the hashers its queue loop started: they end with it)
    integrity.stop_started(timeout)
LISTEN_FD_ENV = "CELERIS_WEB_LISTEN_FD"     # the listening socket, kept open across an update's exec (listen_socket)


def _loopback(addr: str) -> bool:
    import ipaddress
    try:
        ip = ipaddress.ip_address(addr.split("%")[0])
    except ValueError:
        return addr == "localhost"
    return ip.is_loopback or (getattr(ip, "ipv4_mapped", None) is not None and ip.ipv4_mapped.is_loopback)


def listen_socket(host: str, port: int):
    """The dashboard's listening socket, inheritable, its number in LISTEN_FD_ENV: an update's restart (os.execv) keeps it
    open, so requests that arrive while the new code loads (8 s warm, 40 s cold on a network file system) wait in the
    socket's backlog instead of being refused. After such a restart the inherited socket is taken; None when there is no
    exec (Windows) or it cannot be bound - uvicorn binds then, as before.
    The socket is made with its protocol named (IPPROTO_TCP): asyncio turns Nagle's algorithm off (TCP_NODELAY) only on
    connections whose socket says proto 6, and a connection accepted from socket(fam, SOCK_STREAM) says 0. With Nagle on,
    every answer on a kept-alive connection whose body follows its headers in a second write waited for the browser's
    delayed ACK: +40 ms per request on Linux (measured: /api/project 2 ms of work, 43 ms to the browser), up to 200 ms
    on Windows - a project switch is a chain of such requests."""
    from . import selfupdate, siteconfig
    fd = os.environ.pop(LISTEN_FD_ENV, "")
    sock = None
    if fd:
        try:
            probe = socket.socket(fileno=int(fd))  # (family and type read from the descriptor; the protocol is not
            fam, typ = probe.family, probe.type    # off Linux - no SO_PROTOCOL -, so it is named again: NODELAY)
            probe.detach()
            sock = socket.socket(fam, typ, socket.IPPROTO_TCP if typ == socket.SOCK_STREAM else 0, fileno=int(fd))
            if sock.type != socket.SOCK_STREAM or sock.getsockname()[1] != port:
                sock.detach()
                sock = None
            elif not siteconfig.allowed("dashboard_network") and not _loopback(sock.getsockname()[0]):
                sock.close()                       # (the administrator's policy: this computer only, whatever was passed on)
                sock = None
        except (OSError, ValueError):
            sock = None
    if sock is None and selfupdate.uses_exec():
        try:
            fam = socket.AF_INET6 if ":" in host else socket.AF_INET
            sock = socket.socket(fam, socket.SOCK_STREAM, socket.IPPROTO_TCP)     # (proto named: see the docstring)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, port))
            sock.listen(2048)
        except OSError:
            sock = None
    if sock is not None:
        os.set_inheritable(sock.fileno(), True)
        os.environ[LISTEN_FD_ENV] = str(sock.fileno())
    return sock


def bind_socket(host: str, port: int):
    """The listening socket where listen_socket gives none (Windows), bound as uvicorn binds; SystemExit with the reason
    when the port cannot be bound (taken since free_port looked)."""
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    sock = socket.socket(fam, socket.SOCK_STREAM, socket.IPPROTO_TCP)     # (proto named: see listen_socket)
    try:
        if os.name != "nt":                 # (as free_port: Windows' SO_REUSEADDR would take a port in use)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((host, port))
        # (Windows' event loop makes the accepted sockets itself, without the protocol: they take the option from here)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.listen(2048)
    except OSError as e:
        sock.close()
        raise SystemExit(f"cannot serve on {host}:{port} ({e.strerror or e}): another program has the port; the dashboard "
                         f"did not start - choose another with --port") from None
    return sock


PORT_TRIES = 40                            # ports after --port tried when it is taken
PORT_ENV = "CELERIS_WEB_PORT"               # the port served on, for the process after an update's restart
CWD_PROJECT_ENV = "CELERIS_WEB_CWD_PROJECT"


def free_port(host: str, first: int, tries: int = PORT_TRIES) -> int | None:
    """The first port from `first` that can be bound on host (several dashboards on one workstation each take their
    own), None when all `tries` + 1 are taken."""
    fam = socket.AF_INET6 if ":" in host else socket.AF_INET
    for p in range(first, min(first + tries, 65535) + 1):
        try:
            with socket.socket(fam) as s:
                if os.name != "nt":        # as uvicorn binds: a port whose last connections are closing (TIME_WAIT, a
                    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)   # minute after a restart) is free; on
                s.bind((host, p))          # Windows SO_REUSEADDR would take a port in use
            return p
        except OSError:
            continue
    return None


class _RedactLog(logging.Filter):
    """Secrets out of uvicorn's log records (its access lines carry the query string: a login link's token=)."""

    def filter(self, record):
        from ._rescue import scrub
        try:
            msg = record.getMessage()               # (rendered first: a placeholder is never redacted away)
            if scrub(msg) == msg:
                return True
            args = record.args                      # each argument first: uvicorn's access formatter unpacks all five
            if isinstance(args, tuple) and args:
                record.args = tuple(scrub(a) if isinstance(a, str) else a for a in args)
            elif isinstance(args, dict) and args:
                record.args = {k: scrub(a) if isinstance(a, str) else a for k, a in args.items()}
            msg = record.getMessage()
            clean = scrub(msg)
            if clean != msg:                        # (a secret the arguments make only together, or in the text)
                record.msg, record.args = clean, ()
        except Exception:                    # noqa: BLE001 - a log line is never lost over its redaction
            pass
        return True


def redact_server_logs():
    """Every log sink of the server this process runs (uvicorn's access and error loggers) redacts secrets
    (_rescue.scrub: token=, password=, Authorization). Their access lines are off at log_level warning; a site that
    turns them on gets no login token in them."""
    for name in ("uvicorn.access", "uvicorn.error", "uvicorn"):
        lg = logging.getLogger(name)
        if not any(isinstance(f, _RedactLog) for f in lg.filters):
            lg.addFilter(_RedactLog())


def _url_host(host: str) -> str:
    """The host part of a URL that reaches a dashboard listening on host, from this machine."""
    from .dashboards import url_host
    return url_host(host)


def _print_login(password: str, kind: str, base: str, out=None, *, page: str = "/project"):
    """The start-up lines about the login: a generated password and a login link (good once, LINK_START_S) only to a
    terminal (webauth.safe_to_print); to anything else - a service manager's journal, a pipe, a file - where to find
    them (a log keeps them for as long as it is kept, and is read by whoever reads the log)."""
    import sys
    from . import webauth
    out = out or sys.stdout
    from . import startinfo
    if kind != "generated":
        startinfo.render([("head", "  Log in"),
                          ("text", "    with the password given by --password-file / CELERIS_WEB_PASSWORD")], out)
        return
    if webauth.safe_to_print(out):
        startinfo.render([("head", "  Log in"),
                          ("key", f"    password:  {password}"),
                          ("dim", f"               (this account's dashboard password, saved in {webauth.password_path()})"),
                          ("text", "    or open this one-time link (valid for "
                                   f"{webauth.LINK_START_S // 3600} h):"),
                          ("url", f"      {webauth.login_url(base, password, webauth.LINK_START_S, page)}")], out)
    else:
        print(f"login required: this output is not a terminal, so the password is not written here. It is in "
              f"{webauth.password_path()}; `celeris web --show-password` prints it with a login link",
              file=out, flush=True)


def show_password(port: int = 8765, host: str = "127.0.0.1", https: bool = False) -> int:
    """celeris web --show-password: the password a dashboard started with the same options uses, and a login link for
    the port (good once, for LINK_SHOW_S)."""
    from . import webauth
    try:
        password, kind = webauth.resolve()
    except OSError as e:
        print(f"the dashboard password: {e}")
        return 1
    if not password:
        print(f"no password: {webauth.NO_PASSWORD_ENV} is set")
        return 0
    where = webauth.password_path() if kind == "generated" else "the password given with --password-file / " \
        "CELERIS_WEB_PASSWORD"
    here = _url_host(host)
    print(f"password: {password}   ({where})")
    base = ("https" if https else "http") + f"://{here}:{port}"
    print(f"log in:   {webauth.login_url(base, password, webauth.LINK_SHOW_S)}"
          f"   (works once, for {webauth.LINK_SHOW_S // 60} min; another dashboard: --port N)")
    return 0


def _started_text(t) -> str:
    """When a dashboard started, in words: 09:52 today, else YYYY-MM-DD 09:52."""
    try:
        t = float(t)
    except (TypeError, ValueError):
        return "at an unknown time"
    if not t:
        return "at an unknown time"
    fmt = "%H:%M" if time.strftime("%Y-%m-%d", time.localtime(t)) == time.strftime("%Y-%m-%d") else "%Y-%m-%d %H:%M"
    return "at " + time.strftime(fmt, time.localtime(t))


def _dashboard_page(page: str) -> str:
    return page if page.startswith("/") and not page.startswith("//") else "/project"


def _open_in_browser(base: str, password: str, page: str = "/project", wait_s: float = 60.0, out=None) -> bool:
    """The page in the default browser (logged in by a login link, good once for LINK_OPEN_S) once the dashboard at base
    answers /api/ping - not when its port merely accepts connections (bound before the server runs). False when it did
    not answer within wait_s."""
    import sys
    import webbrowser
    from . import dashboards, startinfo, webauth
    out = out or sys.stdout
    page = _dashboard_page(page)
    t0 = time.monotonic()
    while dashboards.ping(base, timeout=2.0)[0] != "answers":
        if time.monotonic() - t0 > wait_s:
            print(f"The dashboard has not answered within {int(wait_s)} s, so no browser was opened: open {base}{page} "
                  "once it does.", file=out, flush=True)
            return False
        time.sleep(0.3)
    url = webauth.login_url(base, password, webauth.LINK_OPEN_S, page) if password else f"{base}{page}"
    if launcher := startinfo.wsl_browser():
        import subprocess
        # Pass the URL as data. Query parameters and one-time links can contain shell metacharacters.
        ps = os.path.basename(launcher).lower() == "powershell.exe"
        cmd = ([launcher, "-NoProfile", "-NonInteractive", "-Command", "Start-Process -FilePath ([Console]::ReadLine())"]
               if ps else [launcher, url])
        try:
            subprocess.run(cmd, input=url + "\n" if ps else None, text=True, check=True, timeout=10,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        except (OSError, subprocess.SubprocessError):
            print(f"Windows could not open the browser. Open {base}{page} manually.", file=out, flush=True)
            return False
    else:
        webbrowser.open(url)
    return True


def _interactive() -> bool:
    """A person can answer at this terminal: stdin a console, and not CELERIS_NONINTERACTIVE."""
    import sys
    if (os.environ.get("CELERIS_NONINTERACTIVE") or "").strip().lower() in ("1", "yes", "true", "on"):
        return False
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (OSError, ValueError):
        return False


def _hand_over(a, password: str, project: str | None, scheme: str, prompt=None) -> int | None:
    """Before a new dashboard starts: this account's dashboards already running are named, and the one serving the asked
    port (or the project) is used instead of starting a second one beside it - opened in the browser when it answers,
    said to be stuck (with how to end it) when it does not. On Linux and Windows, --replace ends it and starts here,
    and an interactive start offers the same choice for each dashboard of this account. The exit code when this start ends here,
    None when it goes on. Only a dashboard proven this account's (dashboards.verify: its private record, its process
    run by this account, its ping's proof or, silent, its start time) gets a login link, the offer, or is ended; one
    known only from the project's owner record is named by its address as text, and this start ends."""
    from urllib.parse import parse_qsl, urlencode, urlsplit
    from . import catalogdb, dashboards, startinfo
    can_replace = dashboards.supports_replace()
    if not can_replace:
        prompt = None
    elif prompt is None and _interactive():
        prompt = input

    def told(rec, how):
        pid, base = int(rec.get("pid") or 0), rec.get("base") or ""
        prj = rec.get("project")
        print(f"Another Celeris dashboard of yours is running: {base} (process {pid}"
              + (f", project {prj}" if prj else ", no project open") + f", started {_started_text(rec.get('time'))})"
              + ("" if how == "answers" else ", and it is not responding") + "."
              + (" It keeps its project open, so this dashboard can't open that project." if prj else ""), flush=True)

    def offer(rec, how) -> bool:
        """Asked (a person at the terminal) about one already named (all are named first): y = stop it."""
        if prompt is None:
            return False
        try:
            return str(prompt(f"Stop the dashboard at {rec.get('base')} (process {rec.get('pid')}) and start here? "
                              "[y/N] ")).strip().lower() in ("y", "yes")
        except (EOFError, OSError, KeyboardInterrupt):
            return False

    def there(rec, for_project=False):
        base, pid = rec.get("base") or "", rec.get("pid")
        page = _dashboard_page(a.page)
        print(f"Your Celeris dashboard is already running at {base}{page} (process {pid}, started "
              f"{_started_text(rec.get('time'))}).", flush=True)
        if project and getattr(a, "project", "") and not getattr(a, "project_from_cwd", False):
            requested = os.path.abspath(project)
            current = rec.get("project")
            parts = urlsplit(page)
            roots = (rec.get("projects") or [current]) if parts.path == "/project" else [current]
            if not any(isinstance(root, str) and os.path.normcase(os.path.abspath(root)) == os.path.normcase(requested)
                       for root in roots if root):
                print(f"Open {requested} from the Project menu at {base}/project.", flush=True)
                return 1
            if parts.path == "/project":
                query = [(k, v) for k, v in parse_qsl(parts.query, keep_blank_values=True) if k != "project"]
                page = parts._replace(query=urlencode([*query, ("project", requested)])).geturl()
        if a.open_browser and startinfo.has_screen():
            if _open_in_browser(base, password, page, wait_s=10.0):
                print("It is open in the browser now.", flush=True)
        else:
            if a.open_browser:
                print("No screen here, so no browser was opened.", flush=True)
            print(f"Open {base}{page} in the browser.", flush=True)
        replace_hint = ("To start a new dashboard in its place, add --replace to the command." if can_replace else
                        "Stop the running dashboard by hand before starting a replacement.")
        if for_project:                                  # (another port does not help: the project is the conflict)
            print(f"It serves this project, and one dashboard works on a project at a time. {replace_hint} "
                  "To run a second dashboard beside it, start it with another project or no project.", flush=True)
        else:
            print(f"{replace_hint} To run a second one beside it, give it another port with --port.", flush=True)
        return 0

    def stuck(rec):
        pid = int(rec.get("pid") or 0)
        print(f"Your Celeris dashboard at {rec.get('base')}/project (process {pid}, started "
              f"{_started_text(rec.get('time'))}) does not answer: it may be stuck.", flush=True)
        command = dashboards.end_command(pid)
        if can_replace:
            print(f"Start again with --replace to end it and start a new one, or end it by hand ({command}) first.",
                  flush=True)
        else:
            print(f"End it by hand ({command}), then start again.", flush=True)
        return 1

    def replace(rec):
        pid = int(rec.get("pid") or 0)
        REPLACED.add(pid)                                # (and for a supervised child: its environment)
        os.environ[REPLACED_ENV] = ",".join(str(x) for x in sorted(REPLACED))
        print(f"Ending your dashboard at {rec.get('base')} (process {pid}) ...", flush=True)
        if not dashboards.stop(rec):
            print(f"Process {pid} was not ended (it did not end, or this system gives no safe way to end exactly that "
                  f"process from here). End it by hand ({dashboards.end_command(pid)}), then start again.",
                  flush=True)
            return 1
        print("It has ended (its running jobs go on).", flush=True)
        return None

    def own(rec, how, for_project=False):
        if can_replace and (a.replace or offer(rec, how)):
            return replace(rec)
        return there(rec, for_project) if how == "answers" else stuck(rec)

    why = dashboards.records_problem()
    if why:                                              # (no record believed: no hand-over, no --replace)
        print(f"(Your running dashboards cannot be recognised: {why}. Make that folder private to your account.)",
              flush=True)
    # every other dashboard of this account, proven, named first - whatever is asked or decided after (the port's,
    # the project's, the rest): a "no" on the first one must not leave the others unsaid
    mine = [(r, h) for r in dashboards.running() for h in [dashboards.verify(r)] if h]
    for r, h in mine:
        told(r, h)
        if h != "answers" and prompt is None:
            print(f"  End it with {dashboards.end_command(int(r.get('pid') or 0))} if it is stuck.", flush=True)
    handled = set()
    rec, how = next(((r, h) for r, h in mine if int(r.get("port") or 0) == int(a.port)), (None, None))
    if rec is not None:
        handled.add(int(rec["pid"]))
        code = own(rec, how)
        if code is not None:
            return code
    if project:
        other = catalogdb.other_dashboard(project)
        how = dashboards.state_of(other) if other else "gone"
        if other and how == "gone":
            catalogdb.drop_stale_owner(project, other)
        elif other and int(other.get("pid") or 0) not in handled:
            rec, how_own = next(((r, h) for r, h in mine if int(r.get("pid") or 0) == int(other.get("pid") or 0)),
                                (None, None))
            if rec is not None and rec.get("base") != dashboards.base_of(other.get("url") or ""):
                rec = None                               # (the record names another address than that dashboard's)
            if rec is not None:                          # (one of this account's own, proven)
                handled.add(int(rec["pid"]))
                code = own(rec, how_own, for_project=True)
                if code is not None:
                    return code
            else:                                        # (known only from the project's record: an address, nothing more)
                base = dashboards.base_of(other.get("url") or "")
                where = f" at {base}/project" if base else ""
                print(f"The project {os.path.abspath(project)} is served by another Celeris dashboard on this machine"
                      f"{where} (process {other.get('pid')}"
                      + (", which does not answer" if how == "silent" else "") + "), not one this start can identify as "
                      "yours. One dashboard works on a project at a time: use that dashboard, or have it stopped, then "
                      "start again." + (" (--replace ends only your own dashboards.)" if can_replace else ""),
                      flush=True)
                return 1
    for r, h in mine:                                    # (the others, any port, any project: offered one by one)
        if int(r.get("pid") or 0) not in handled and offer(r, h) and replace(r) is not None:
            return 1
    return None


def _keep_window_on_error(code, programs=None, ask=input, interactive=None) -> bool:
    """A start that ended with an error, in a window made for it (a shortcut, a double click: no shell attached to its
    console - dashboards.started_without_a_shell): waits for Enter, so its message is read before the window closes.
    True when it waited."""
    import sys
    from . import dashboards
    if not code or code in (0xC000013A, -1073741510, 130, -2) or (os.name != "nt" and programs is None):
        return False                        # (ended by Ctrl+C: nothing to read)
    if (os.environ.get("CELERIS_NONINTERACTIVE") or "").strip().lower() in ("1", "yes", "true", "on"):
        return False                        # (an unattended start: nobody to press Enter)
    if not dashboards.started_without_a_shell(dashboards.console_programs() if programs is None else programs):
        return False
    try:
        if not (interactive if interactive is not None else sys.stdin is not None and sys.stdin.isatty()):
            return False
        ask("Press Enter to close this window.")
    except (EOFError, OSError, KeyboardInterrupt):
        pass
    return True


OLD_WORKDIR = "celeris_web"                 # the default before it moved to the user's folder: in the start folder
OLD_WORKDIR_FILES = (".web_key", "recent.json", "projects.json", ".update_check.json")


def default_workdir() -> str:
    """The dashboard's folder without --workdir: <config>/web (webauth.config_dir), never the folder it was started in
    (a project, a read-only share). A ./celeris_web a dashboard used before (its files in it: a restart after an update
    runs the same command in the same folder) is kept while this account can write it."""
    from . import webauth
    old = os.path.abspath(OLD_WORKDIR)
    if (os.path.isdir(old) and any(os.path.exists(os.path.join(old, n)) for n in OLD_WORKDIR_FILES)
            and os.access(old, os.W_OK | os.X_OK)):      # (a read-only one, on a share: its key could not be written)
        return old
    return os.path.join(webauth.config_dir(), "web")


def _supervised_command(a) -> tuple[list, dict, str]:
    """The dashboard command a supervisor runs (selfupdate.supervise), its environment and folder: `python -m
    celeris.webapp` with the parsed options, absolute filesystem paths, PYTHONSAFEPATH (scheduler.safe_path_env) and a
    folder of this account's - never the folder it was started in, which others may write (a celeris/ planted there ran
    as the user before the child's own safety step)."""
    import sys
    from .scheduler import safe_path_env
    from . import selfupdate
    args = ["--host", a.host, "--port", str(a.port), "--workdir", os.path.abspath(a.workdir), "--page", a.page]
    if base_url := getattr(a, "base_url", ""):
        args += ["--base-url", base_url]
    project = a.project or (os.getcwd() if os.path.isfile("project.db") else "")
    for opt, v in (("--project", project), ("--password-file", a.password_file), ("--ssl-certfile", a.ssl_certfile),
                   ("--ssl-keyfile", a.ssl_keyfile)):
        if v:
            args += [opt, os.path.abspath(v)]
    for opt, on in (("--open", a.open_browser), ("--replace", a.replace), ("--accept-license", a.accept_license)):
        if on:
            args.append(opt)
    env = safe_path_env(dict(os.environ))          # (in the folder it was started in: a checkout run there stays found)
    env.pop(CWD_PROJECT_ENV, None)
    if project and not a.project:
        # The child starts in another folder. It needs the inferred path for startup and its origin for reuse.
        env[CWD_PROJECT_ENV] = os.path.abspath(project)
    if env.get("PYTHONPATH"):                      # (the user's own entries keep their meaning in the other folder)
        env["PYTHONPATH"] = os.pathsep.join(os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
    return [selfupdate._python() or sys.executable, "-m", "celeris.webapp", *args], env, os.path.expanduser("~")
