# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The licence terms shown to the user: one place for their wording, the reminder printed when a program starts, and
the acknowledgement a dashboard needs before it serves.

Celeris is licensed for noncommercial use (PolyForm Noncommercial License 1.0.0, the LICENSE file); for-profit
organisations and commercial use need a separate commercial licence from the university's technology-transfer office
(COMMERCIAL). The LICENSE file is what binds; the texts here summarise it for the console, the dashboard and the
documents, and must be changed together with it (VERSION names the terms a user acknowledged).

    terms.remind()                      a program that starts (cli, mcp server): the reminder on stderr, never blocks;
                                        nothing once acknowledged, the whole text once per terms before that
    terms.acknowledge(flag)             the dashboard: the reminder, then the acknowledgement - `--accept-license`, the
                                        environment (ACCEPT_ENV), or "yes" typed at the terminal; without one of them
                                        the dashboard does not start (SystemExit 2)

An acknowledgement is recorded (who, when, how, which terms) in the user's Celeris folder
(licence_acknowledged.json, the last 200) and kept: a later start by the same user finds it there and does not ask
again until the terms change (VERSION), so a restart does not ask for "yes" again. A
service or a script gives it with the flag or the variable, which is itself the statement.
"""
from __future__ import annotations

import getpass
import json
import os
import socket
import sys
import time
from . import pathmap

VERSION = "2026-11-27"                  # the terms' date: a change of LICENSE or of these texts changes it
LICENCE = "PolyForm Noncommercial License 1.0.0"
COMMERCIAL = "CU Anschutz Innovations (University of Colorado Anschutz Medical Campus)"
COMMERCIAL_URL = "https://www.cuanschutz.edu/cu-innovations"
ACCEPT_ENV = "CELERIS_ACCEPT_LICENSE"   # 1 / yes / true: the acknowledgement of a start nobody is at the terminal of

BROWSER_KEY = "celeris-terms-acknowledged"  # = web/terms.js KEY: the browser's acknowledgement (localStorage, per version)


def browser_seen() -> str:
    """JavaScript for a checking browser's add_init_script (scripts/*_check.py, dashboard_layout.py): the terms of this
    VERSION marked as acknowledged, so web/terms.js's dialog does not cover the page being checked."""
    import json
    return f"try {{ localStorage.setItem({json.dumps(BROWSER_KEY)}, {json.dumps(VERSION)}); }} catch (e) {{}}"

SUMMARY = (
    f"Celeris is licensed for noncommercial use only, under the {LICENCE} (the LICENSE file).",
    "Free of charge: research, teaching and personal use at academic, non-profit and government institutions, "
    "with the source code, which may be studied, changed and shared under the same terms.",
    f"For-profit organisations, and any commercial use, need a commercial licence first: {COMMERCIAL}, "
    f"{COMMERCIAL_URL}.",
    "Celeris comes with no warranty.",
)


def reminder() -> str:
    """The reminder as console text."""
    return "\n".join(["-" * 78] + [_wrap(s) for s in SUMMARY] + ["-" * 78])


def _wrap(s: str, width: int = 78) -> str:
    import textwrap
    return "\n".join(textwrap.wrap(s, width, subsequent_indent="  "))


def remind(out=None):
    """The reminder on stderr (a program that starts and must not wait: the command line, the MCP server), once per
    process. Nothing when this user acknowledged the present terms (kept: the installer, a dashboard start); before
    that, the whole reminder at the first command of these terms and one line at later ones (each command printed
    the 11 lines, pushing its own first lines off a small terminal)."""
    if getattr(remind, "done", False):
        return
    remind.done = True
    if kept() is not None:
        return
    out = out or sys.stderr
    seen = _reminded_path()
    try:
        with open(seen, encoding="utf-8") as fh:
            shown = fh.read().strip() == VERSION
    except OSError:
        shown = False
    if shown:
        print(f"Celeris: {LICENCE} (noncommercial use; commercial licences: {COMMERCIAL_URL})", file=out, flush=True)
        return
    print(reminder(), file=out, flush=True)
    try:                                            # (best effort: a folder that cannot be written shows it again)
        os.makedirs(os.path.dirname(seen), exist_ok=True)
        with open(seen, "w", encoding="utf-8") as fh:
            fh.write(VERSION)
    except OSError:
        pass


RESTART_ENV = "CELERIS_WEB_RESTART"     # = selfupdate.RESTART_ENV (not imported: terms.py stays import-light)


def _given(flag: bool) -> str | None:
    """How the acknowledgement was given without the terminal: "flag", "environment", "update" (a dashboard that was
    serving and restarts itself after an update: the same start - a dashboard started before the terms existed has no
    ACCEPT_ENV to pass on, and its restart, with nobody at a terminal, ended with SystemExit 2 and no dashboard; each browser still acknowledges the terms on the page),
    or None."""
    if flag:
        return "flag"
    if str(os.environ.get(ACCEPT_ENV, "")).strip().lower() in ("1", "yes", "true", "y"):
        return "environment"
    if os.environ.get(RESTART_ENV):
        return "update"
    return None


def record(how: str):
    """One acknowledgement kept in the user's Celeris folder (best effort: a folder that cannot be written does not
    stop the program)."""
    try:
        p = _path()
        os.makedirs(os.path.dirname(p), exist_ok=True)
        try:
            with open(p, encoding="utf-8") as fh:
                rows = json.load(fh)
        except (OSError, ValueError):
            rows = []
        rows.append(dict(terms=VERSION, licence=LICENCE, time=time.strftime("%Y-%m-%dT%H:%M:%S%z"), how=how,
                         user=getpass.getuser(), host=socket.gethostname()))
        tmp = f"{p}.tmp{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as fh:
            json.dump(rows[-200:], fh, indent=1)
        pathmap.replace(tmp, p)
    except Exception:                               # noqa: BLE001 - a record, not a gate
        pass


def _path() -> str:
    from .webauth import config_dir
    return os.path.join(config_dir(), "licence_acknowledged.json")


def _reminded_path() -> str:
    """Where remind() notes the terms whose whole reminder this user was shown (not an acknowledgement)."""
    from .webauth import config_dir
    return os.path.join(config_dir(), "licence_reminded")


def kept() -> dict | None:
    """This user's recorded acknowledgement of the present terms, or None."""
    try:
        with open(_path(), encoding="utf-8") as fh:
            rows = json.load(fh)
        me = getpass.getuser()
        for r in reversed(rows):
            if r.get("terms") == VERSION and r.get("user") == me:
                return r
    except Exception:                               # noqa: BLE001 - no record: asked
        pass
    return None


def acknowledge(flag: bool = False, out=None, ask=None) -> str:
    """The reminder, then the acknowledgement a dashboard needs before it serves. Returns how it was given ("flag",
    "environment", "typed", or "kept": recorded at an earlier start, not asked again); raises SystemExit(2) when it was not. A start with it sets ACCEPT_ENV for the processes
    it starts and for its own restart after an update (they are the same acknowledged start). ask: the prompt
    function (tests)."""
    out = out or sys.stdout
    how = _given(flag)
    was = kept() if how is None else None
    if was is not None:                             # acknowledged at an earlier start: one line, no question
        print(f"Celeris: {LICENCE} (noncommercial use; commercial licences: {COMMERCIAL_URL})\n"
              f"  terms of {VERSION} acknowledged on {str(was.get('time', ''))[:10]}", file=out, flush=True)
        os.environ[ACCEPT_ENV] = "1"
        return "kept"
    print(reminder(), file=out, flush=True)
    if how is None:
        def no_one():
            print("The dashboard does not start without an acknowledgement of these terms: start it at a terminal, "
                  f"or with --accept-license, or with {ACCEPT_ENV}=1 in the environment.", file=out, flush=True)
            raise SystemExit(2)
        if ask is None and (sys.stdin is None or not sys.stdin.isatty()):
            no_one()
        try:
            answer = (ask or input)('Type "yes" to acknowledge these terms and start the dashboard: ')
        except EOFError:                            # (Windows: NUL says it is a terminal and has no answer)
            print(file=out)
            no_one()
        except KeyboardInterrupt:
            answer = ""
        if str(answer).strip().lower() not in ("yes", "y"):
            print("Not acknowledged: the dashboard was not started.", file=out, flush=True)
            raise SystemExit(2)
        how = "typed"
    else:
        print("Terms acknowledged (" + {"flag": "--accept-license", "environment": ACCEPT_ENV,
                                        "update": "a restart after an update"}[how] + ").", file=out, flush=True)
    os.environ[ACCEPT_ENV] = "1"
    record(how)
    return how
