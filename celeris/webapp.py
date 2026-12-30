# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""Celeris web dashboard: a processing project (web/project.html at /project) - movies to maps, a job queue,
selections that wait for the user, live progress, interactive figures, 3D maps, the publication report.

    celeris-web --port 8765 --project DIR   # then open http://<host>:8765  (or tunnel: ssh -L 8765:localhost:8765 host)
    celeris-web --host 0.0.0.0 --password-file ~/.config/celeris/web_password   # on the network (or an ssh tunnel)
    celeris web --show-password             # this account's dashboard password (every dashboard has one: webauth.py)

The /api/* Session endpoints (one dataset held in memory for 2D runs) remain for scripts and tests.

The code is in parts (webapp_<part>.py), each owning its names (their __all__). This module holds `create` (the app
object, then one line per part in the order the routes and the middleware are added) and `main` (the server's
start), and forwards every other name to its part, so `webapp.peek` and `from .webapp import login_name` work as
before. A name is set (a test's monkeypatch) on its part - `webapp_start.free_port` - which every caller sees;
setting it here is refused.

  settings    the 2D Session's settings table and app state (App)
  browse      the file browser, particle files, cryoSPARC / RELION / Celeris projects found, Projects, Recent
  security    Host and same-origin checks, a proxy's scheme, the peer's account, the password and login
  start       the listening socket and port, the start's printed lines, the browser, hand-over, stop_background
  served      create: the served projects (_project, _serve, _leave, _prj, _batched)
  middleware  create: the request's project, who may ask, the middleware chain
  reads       create: summaries, catalog rows, _view, _job, _in_project, the idle sleep
  routes      create: the pages' files, every *_api router and route module, in order
  queue       create: the queue's loop, previews, the Live ticks, stop_loops
  upkeep      create: the catalog's care and routes, the update's hooks
The routes themselves are in webapp_jobs, webapp_open, webapp_report, webapp_lanes, webapp_edit, webapp_views and
webapp_session2d (add_routes) and the *_api routers; webapp_routes registers them.
"""
from __future__ import annotations

import argparse
import contextlib
import os
import sys
import threading
import time
import types

from . import (webapp_settings, webapp_browse, webapp_security, webapp_start, webapp_served,
               webapp_middleware, webapp_reads, webapp_routes, webapp_queue, webapp_upkeep)


def create(workdir, project_dir=None, password: str = "", host: str = "127.0.0.1", served: bool = False,
           view_only: bool = False, port: int | None = None, password_kind: str = "explicit", *,
           owner_url: str = "", previous_dashboard: dict | None = None):
    """The app. host: where it listens; served: started by main(), so it can check for updates and restart itself (selfupdate.py).
    view_only: a viewer of the project (render.py's temporary server for GET /view): no queue, preview, live-session loops
    and nothing written into the project (3D payloads cached in memory only; the user's project list untouched).
    port: the port it serves on (its session cookie's name and session file, add_login); password_kind: explicit /
    generated (webauth.resolve: the login page says where a generated one is). owner_url is the serving address saved
    in catalog claims. previous_dashboard identifies the prior process before startup overwrites its record."""
    from fastapi import FastAPI
    from . import selfupdate
    from .optimize import apply as apply_settings
    from .optimize import optimize
    from .session import Session

    wake = threading.Event()             # (the queue's: runs at the next pass)
    end_loops = threading.Event()        # (ends the loops below: stop_background)
    live_wake = threading.Event()
    restarted = selfupdate.take_restart_state()
    if restarted:                        # the update's exec: the job processes are still this pid's children, and a zombie reads as alive
        selfupdate.adopt_children(lambda pid: wake.set())
        if restarted.get("project"):     # the project that was open, which may not be the command line's
            project_dir = restarted["project"]

    app = FastAPI(title="Celeris")
    st = webapp_settings.App(workdir)

    # what the parts share: this call's arguments and the names above; each part takes what it reads from ctx
    # at its top and leaves on it what a later part reads (a name of a LATER part is read `ctx.name` when the
    # line runs). The parts run in create's old order: the routes' and the middleware's order is theirs.
    ctx = types.SimpleNamespace(host=host, owner_url=owner_url, password=password, password_kind=password_kind,
                                port=port, previous_dashboard=previous_dashboard, project_dir=project_dir,
                                served=served, view_only=view_only, workdir=workdir, app=app, end_loops=end_loops,
                                live_wake=live_wake, restarted=restarted, st=st, wake=wake)
    webapp_settings.add_session(ctx)       # the Session routes' helpers
    webapp_routes.add_static(ctx)          # /, /web/*, the icon, the ping
    webapp_served.add_served(ctx)          # the served projects: _project, _serve, _leave, _prj
    webapp_middleware.add_middleware(ctx)  # the request's project, who may ask, and every middleware
    webapp_reads.add_reads(ctx)            # summaries, catalog rows, _view, _job, the idle sleep
    webapp_routes.add_routers(ctx)         # the *_api routers; jobs, open / close, report routes
    webapp_queue.add_queue(ctx)            # the queue's loop and the previews loop
    webapp_routes.add_queue_routes(ctx)    # queue settings, lanes, monitor; editing routes
    webapp_queue.add_live(ctx)             # the Live session's ticks; stop_loops
    webapp_upkeep.add_catalog_care(ctx)    # the catalog's claim, checks and repair; the first projects opened
    webapp_upkeep.add_updates(ctx)         # the update's hooks; what a restart says
    webapp_routes.add_view_routes(ctx)     # values, micrographs, maps, models; the Session routes
    return app


def main(argv=None):
    import socket
    import sys
    from . import dashboards, selfupdate
    from .oomguard import drop
    drop()                                  # (a worker's CELERIS_OOM_ADJ, inherited: never this dashboard's nor its children's)
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(line_buffering=True)
        except Exception:
            pass

    args = sys.argv[1:] if argv is None else list(argv)
    if args and args[0] == "restart":      # celeris web restart: a running dashboard of this account (selfupdate.cli_restart)
        return selfupdate.cli_restart(args[1:])
    if args and args[0] == "update":       # celeris web update: the same, onto origin's newest commit (selfupdate.cli_update)
        return selfupdate.cli_update(args[1:])
    can_replace = dashboards.supports_replace()
    ap = argparse.ArgumentParser(description="Celeris web dashboard (celeris web restart [--port N]: restart a running one; "
                                 "celeris web update [--port N] [--reason TEXT]: update it to origin's newest commit)")
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to serve on the network")
    replace_help = " or use --replace to start a new one" if can_replace else ""
    ap.add_argument("--port", type=int, default=8765, help=f"the port (default 8765). Reuse your dashboard on this port"
                    f"{replace_help}. If the start reports a project conflict, open it from the "
                    "running dashboard's Project menu. When another program has the port, the next free one up to "
                    "+%d is used, with a warning" % webapp_start.PORT_TRIES)
    ap.add_argument("--workdir", default="", help="the dashboard's own folder (recently opened inputs, its key, its "
                    "update state; default: web/ in the user's Celeris folder, CELERIS_CONFIG_DIR or ~/.config/celeris)")
    ap.add_argument("--project", default="", help="a Celeris project directory: its jobs at /project "
                    "(default: the current directory, if it is a project). More projects can be opened on the page: "
                    "the dashboard serves several at once (each tab its own; CELERIS_MAX_PROJECTS, default 8)")
    ap.add_argument("--password-file", default="", help="file whose first line is the dashboard password (or set "
                    "CELERIS_WEB_PASSWORD). Without one the dashboard uses this account's own generated password, "
                    "printed when it starts (CELERIS_WEB_NO_PASSWORD=1: none, for tests and embedded use)")
    ap.add_argument("--show-password", action="store_true", help="print the password a dashboard started like this "
                    "uses (this account's generated one unless one is given) with a login link for --port, and exit")
    ap.add_argument("--ssl-certfile", default="", help="serve https with this certificate (PEM; with --ssl-keyfile). "
                    "On the network use https (this, or a reverse proxy with TLS) or an ssh tunnel: over plain http the "
                    "password and the session cookie cross the network readable")
    ap.add_argument("--ssl-keyfile", default="", help="the certificate's private key (PEM)")
    ap.add_argument("--open", "-o", "--browser", "-b", dest="open_browser", action="store_true",
                    help="open the dashboard in the default web browser")
    ap.add_argument("--replace", action="store_true", help=(
        "end your dashboard that serves --port (or --project) on this machine, then start here; its running jobs go on "
        "(they run in processes of their own)" if can_replace else argparse.SUPPRESS))
    ap.add_argument("--page", default="/project", help="the page --open opens (e.g. /studio?load=7A4M: the Studio)")
    ap.add_argument("--base-url", default=os.environ.get("CELERIS_BASE_URL", ""),
                    help="serve the dashboard below this path, for a reverse proxy that forwards a path to it "
                         "(Open OnDemand: /rnode/HOST/PORT; or CELERIS_BASE_URL). Its pages are then reached through "
                         "the proxy only (basepath.py)")
    ap.add_argument("--accept-license", "--accept-licence", dest="accept_license", action="store_true",
                    help="acknowledge the licence terms printed at the start (noncommercial use; a commercial licence "
                    "for for-profit organisations: terms.py). Without it, or CELERIS_ACCEPT_LICENSE=1, the dashboard "
                    "asks at the terminal and does not start unanswered")
    had_second = "--second" in args
    a = ap.parse_args([arg for arg in args if arg != "--second"] if had_second else args)
    # A restart replays the original command of a running dashboard, including flags accepted when it started.
    restarting = bool(os.environ.get(selfupdate.RESTART_ENV))
    if had_second and not restarting:
        requested = os.path.abspath(os.path.expanduser(a.project)) if a.project else "the project"
        print(f"Open {requested} from the Project menu in the running dashboard.", file=sys.stderr, flush=True)
        raise SystemExit(2)
    if a.replace and not can_replace and not restarting:
        print("Stop the running dashboard by hand, then start again.", file=sys.stderr, flush=True)
        raise SystemExit(1)
    a.workdir = os.path.abspath(os.path.expanduser(a.workdir)) if a.workdir else webapp_start.default_workdir()
    from . import siteconfig                # the administrator's policy: a dashboard on the network may be off (siteconfig.py)
    if not webapp_start._loopback(a.host) and not siteconfig.allowed("dashboard_network"):
        raise SystemExit(f"--host {a.host}: {siteconfig.policy('dashboard_network')['text']}")
    if a.password_file:
        for name in ("CELERIS_WEB_PASSWORD_FILE", "CELERIS_WEB_PASSWORD"):
            if siteconfig.locked_env(name):
                raise SystemExit(f"--password-file: the administrator's configuration ({siteconfig.path()}) sets {name} "
                                 "for every account")
        os.environ["CELERIS_WEB_PASSWORD_FILE"] = a.password_file
    from . import webauth
    if a.show_password:
        return webapp_start.show_password(a.port, a.host, bool(a.ssl_certfile))
    if selfupdate.needs_supervisor() and not restarting:
        # no exec here (Windows, macOS): the dashboard runs as a child of this process, which starts it again after an
        # update - the command keeps running in its window instead of handing over to a process nobody sees
        cmd, env, cwd = webapp_start._supervised_command(a)
        code = selfupdate.supervise(cmd, env, cwd=cwd)
        webapp_start._keep_window_on_error(code)
        raise SystemExit(code)
    a.project_from_cwd = a.project == os.environ.pop(webapp_start.CWD_PROJECT_ENV, None)
    selfupdate.boot()                       # the commit and files this process starts on, before anything can wait (the licence
                                            # question at the terminal): what the header's "code changed on disk" compares with
    from . import terms
    terms.acknowledge(a.accept_license)     # the licence reminder, acknowledged before anything is served (kept in the user's config: asked once per version of the terms)
    if bool(a.ssl_certfile) != bool(a.ssl_keyfile):
        raise SystemExit("https needs both --ssl-certfile and --ssl-keyfile")
    from . import gpu
    gpu.host_only()                         # (first: this process never starts the GPU backend - gpu.host_only)
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    from .scheduler import safe_path_env    # its python -m children never import from the folder it was started in
    safe_path_env(os.environ)
    try:
        os.makedirs(a.workdir, exist_ok=True)
    except OSError as e:
        raise SystemExit(f"The dashboard's folder {a.workdir} cannot be made ({e.strerror or e}): give one this "
                         "account can write with --workdir.") from None
    project = a.project or (os.getcwd() if os.path.isfile("project.db") else None)
    if project and not os.path.isfile(os.path.join(project, "project.db")):
        print(f"There is no Celeris project in {os.path.abspath(project)} (that folder has no project.db).", flush=True)
        project = None

    try:                                    # every dashboard has a password: the given one, else this account's own
        password, pw_kind = webauth.resolve()
    except OSError as e:
        raise SystemExit(f"the dashboard password: {e}")
    from . import users as _users
    with_users = bool(project) and _users.has_users(os.path.abspath(project))
    loopback_host = a.host in ("127.0.0.1", "localhost", "::1")
    if not password and not loopback_host and not with_users:
        raise SystemExit("serving on the network needs a password: CELERIS_WEB_NO_PASSWORD is set (unset it to use "
                         "this account's own, or give one with --password-file), or a project with users (Project > "
                         "People, `celeris users PROJECT add NAME`)")
    if project and (why := _users.serve_refusal(os.path.abspath(project))):
        raise SystemExit(why)

    scheme = "https" if a.ssl_certfile else "http"
    restart_state = selfupdate.take_restart_state()
    asked = a.port
    previous_dashboard = {}
    starting = contextlib.ExitStack()       # one start of this account at a time, until this one has published its
    if not restart_state:                   # record and claimed its project (dashboards.starting); (a restart's process
        try:                                              # before may still be ending)
            starting.enter_context(dashboards.starting(say=lambda s: print(s, flush=True)))
        except dashboards.StartBusy as e:
            print(e, flush=True)
            raise SystemExit(1) from None
        except OSError as e:                              # (the lock itself cannot be used: said as such)
            print(f"The start lock in {os.path.join(webauth.config_dir(), 'dashboard')} cannot be used ({e}): the dashboard did not "
                  "start. Check that folder (its disk, its access rights).", flush=True)
            raise SystemExit(1) from None
        previous_dashboard = dashboards.recovery_record(asked)
        code = webapp_start._hand_over(a, password, project, scheme)
        if code is not None:
            starting.close()
            raise SystemExit(code)
    sock = None
    if restart_state:                       # (restarted by an update: the port it served on, chosen or given - in its
        a.port = int(restart_state.get("port") or os.environ.get(webapp_start.PORT_ENV) or a.port)   # state: a supervisor's child)
        if os.environ.get(webapp_start.LISTEN_FD_ENV):   # (its socket, kept open by the exec: nothing to wait for)
            sock = webapp_start.listen_socket(a.host, a.port)
        if sock is None:
            selfupdate.wait_before_serving(a.host, a.port, restart_state)
    else:
        a.port = webapp_start.free_port(a.host, asked)
        if a.port is None:
            starting.close()
            raise SystemExit(f"ports {asked} - {asked + webapp_start.PORT_TRIES} on {a.host} are all in use: choose another range with --port")
        if a.port != asked:
            print(f"WARNING: port {asked} on {a.host} is in use by another program: serving on port {a.port} instead",
                  flush=True)
    os.environ[webapp_start.PORT_ENV] = str(a.port)      # (an update's restart serves on the same port again)
    if sock is None:                        # the port is bound before anything starts (create's loops): a dashboard
        os.environ.pop(webapp_start.LISTEN_FD_ENV, None)  # that cannot serve ends here instead of running its loops for days
        try:
            sock = webapp_start.listen_socket(a.host, a.port) or webapp_start.bind_socket(a.host, a.port)
        except BaseException:               # (the start lock given back at once, not when the process ends: main may
            starting.close()                # run inside another process - tests)
            raise
    if restart_state or a.port != asked:
        previous_dashboard = dashboards.recovery_record(a.port)
    dashboards.write(a.port, a.host, scheme, a.workdir, project)    # (a new start finds this one: _hand_over)

    here = webapp_start._url_host(a.host)
    from .basepath import normal as _base_normal
    try:
        prefix = _base_normal(a.base_url)
    except ValueError as e:
        ap.error(str(e))
    webapp_security._BEHIND_PROXY[0] = bool(prefix)         # (served through the proxy only: its X-Forwarded-Host names this dashboard)
    from . import startinfo
    local_base = f"{scheme}://{here}:{a.port}"
    addr = startinfo.addresses(a.host)
    screen = startinfo.has_screen()
    try:
        from . import __version__ as _ver
    except Exception:                                   # noqa: BLE001 - a version is only shown
        _ver = ""
    import getpass
    try:
        _user = getpass.getuser()
    except Exception:                                   # noqa: BLE001
        _user = ""
    page = webapp_start._dashboard_page(a.page)
    startinfo.render(startinfo.banner(scheme=scheme, port=a.port, listen_host=a.host, local_base=local_base, addr=addr, page=page,
                                      version=str(_ver or ""), project=os.path.abspath(project) if project else None,
                                      prefix=prefix, user=_user, has_screen=screen,
                                      open_asked=bool(a.open_browser and not restart_state), tls=bool(a.ssl_certfile)))
    if password:
        startinfo.render([("text", "")])
        webapp_start._print_login(password, pw_kind, local_base, page=page)
    else:
        startinfo.render([("text", ""), ("text", "  the project's users log in" if with_users else
                          f"  no password ({webauth.NO_PASSWORD_ENV}; this machine's other accounts are refused)")])
    login_host = startinfo.login_node()
    if login_host:
        import textwrap
        startinfo.render([("text", "")] + [("warn", ln) for para in startinfo.login_warning(login_host) for ln in
                                           textwrap.wrap(para, 100, initial_indent="  ", subsequent_indent="  ")])
    startinfo.render(startinfo.closing(listen_host=a.host, tls=bool(a.ssl_certfile), prefix=prefix,
                                       local_base=local_base))

    if a.open_browser and not restart_state and screen:   # (a restart after an update: the open pages reconnect - no new
        # tab; without a screen webbrowser would start a text browser in this terminal)
        threading.Thread(target=webapp_start._open_in_browser, args=(local_base, password, page), daemon=True,
                         name="open-browser").start()

    import uvicorn
    try:                                    # (its project claimed in create: catalogdb.hold)
        app = create(a.workdir, project, password, host=a.host, served=True, port=a.port, password_kind=pw_kind,
                     owner_url=f"https://{here}:{a.port}/project" if a.ssl_certfile else "",
                     previous_dashboard=previous_dashboard)
    except BaseException:
        starting.close()
        raise

    def release_when_serving():             # (a start waiting meanwhile then finds this one answering, not "stuck")
        t0 = time.monotonic()
        while time.monotonic() - t0 < 60 and dashboards.ping(f"{scheme}://{here}:{a.port}", timeout=2.0)[0] != "answers":
            time.sleep(0.2)
        starting.close()
    threading.Thread(target=release_when_serving, daemon=True, name="start-lock").start()
    def stopping():
        print("Stopping the dashboard (running jobs go on)...", flush=True)
        dashboards.remove(a.port)
        webapp_start.stop_background(5.0)
    app.router.on_shutdown.append(stopping)  # (Ctrl+C / SIGTERM: uvicorn re-raises the signal after its shutdown, so
    tls = dict(ssl_certfile=a.ssl_certfile, ssl_keyfile=a.ssl_keyfile) if a.ssl_certfile else {}   # the finally may
    import inspect                                                                                 # not run)
    if "timeout_graceful_shutdown" in inspect.signature(uvicorn.Config).parameters:   # (uvicorn >= 0.25)
        tls["timeout_graceful_shutdown"] = SHUTDOWN_WAIT_S
    try:
        served = app
        if prefix:                          # (outermost: every request and answer, basepath.py)
            from .basepath import BasePath
            served = BasePath(app, prefix)
        config = uvicorn.Config(served, log_level="warning", **tls)
        webapp_start.redact_server_logs()                # (after Config: it sets uvicorn's loggers up)
        uvicorn.Server(config).run(sockets=[sock])
    except KeyboardInterrupt:               # Ctrl+C: uvicorn has shut down and re-raised it; no traceback for that
        pass
    finally:                                # (its loops end with it: none goes on without the server)
        dashboards.remove(a.port)
        webapp_start.stop_background(5.0)
    print("Dashboard stopped.", flush=True)
    return 0


SHUTDOWN_WAIT_S = 5                         # Ctrl+C: open requests (long polls) get this long before they are cut


PARTS = (webapp_settings, webapp_browse, webapp_security, webapp_start, webapp_served,
         webapp_middleware, webapp_reads, webapp_routes, webapp_queue, webapp_upkeep)
_OWNER = {n: m for m in PARTS for n in m.__all__}
__all__ = tuple(sorted({"create", "main", *(n for n in _OWNER if not n.startswith("_"))}))


def __getattr__(name):
    try:
        return getattr(_OWNER[name], name)
    except KeyError:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from None


def __dir__():
    return sorted({*globals(), *_OWNER})


class _Facade(types.ModuleType):
    """A name is set where its callers read it: a part's name on the part, and nothing new here (a patch of a name
    this module does not hold would reach no caller)."""

    def __setattr__(self, name, value):
        if name in _OWNER:
            raise AttributeError(f"webapp.{name} belongs to {_OWNER[name].__name__.rsplit('.', 1)[1]}: set it there")
        if name not in self.__dict__:
            raise AttributeError(f"webapp holds no name {name!r}: set it on the part whose code reads it")
        super().__setattr__(name, value)


sys.modules[__name__].__class__ = _Facade


if __name__ == "__main__":
    raise SystemExit(main())
