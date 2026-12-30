# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The licence reminder and the acknowledgement a dashboard needs before it serves (celeris/terms.py)."""
import io
import json
import os
import subprocess
import sys

import pytest

from celeris import terms


def test_reminder_names_the_licence_and_where_a_commercial_one_comes_from():
    t = " ".join(terms.reminder().split())             # (the console text is wrapped)
    assert terms.LICENCE in t and "noncommercial" in t and "For-profit" in t and terms.COMMERCIAL_URL in t
    assert "no warranty" in t
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(terms.__file__))), "LICENSE")
    if not os.path.isfile(path):                        # (an installed wheel: the licence is in its dist-info)
        from importlib.metadata import distribution
        path = next(str(f.locate()) for f in distribution("celeris").files if f.name == "LICENSE")
    lic = open(path, encoding="utf-8").read()
    assert "PolyForm Noncommercial License 1.0.0" in lic and terms.COMMERCIAL_URL in lic and "Required Notice:" in lic


def test_acknowledged_by_flag_environment_or_typed(monkeypatch, tmp_path):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(terms.ACCEPT_ENV, raising=False)
    out = io.StringIO()
    assert terms.acknowledge(True, out=out) == "flag" and terms.LICENCE in " ".join(out.getvalue().split())
    monkeypatch.setenv(terms.ACCEPT_ENV, "yes")
    assert terms.acknowledge(False, out=io.StringIO()) == "environment"
    monkeypatch.delenv(terms.ACCEPT_ENV)
    os.remove(tmp_path / "licence_acknowledged.json")
    assert terms.acknowledge(False, out=io.StringIO(), ask=lambda q: " YES ") == "typed"
    assert os.environ[terms.ACCEPT_ENV] == "1"          # (the processes it starts, its restart after an update)
    rows = json.load(open(tmp_path / "licence_acknowledged.json", encoding="utf-8"))
    assert [r["how"] for r in rows] == ["typed"] and rows[0]["terms"] == terms.VERSION
    # kept: the next start does not ask (a prompt would raise here), says so in one line, and adds no record
    monkeypatch.delenv(terms.ACCEPT_ENV)
    out = io.StringIO()
    assert terms.acknowledge(False, out=out, ask=lambda q: 1 / 0) == "kept" and "acknowledged on" in out.getvalue()
    assert len(json.load(open(tmp_path / "licence_acknowledged.json", encoding="utf-8"))) == 1
    monkeypatch.setattr(terms, "VERSION", "later terms")    # changed terms: asked again
    monkeypatch.delenv(terms.ACCEPT_ENV)
    assert terms.acknowledge(False, out=io.StringIO(), ask=lambda q: "yes") == "typed"


@pytest.mark.parametrize("answer", ["", "no", "maybe"])
def test_not_acknowledged_does_not_start(monkeypatch, tmp_path, answer):
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(terms.ACCEPT_ENV, raising=False)
    out = io.StringIO()
    with pytest.raises(SystemExit) as e:
        terms.acknowledge(False, out=out, ask=lambda q: answer)
    assert e.value.code == 2 and "not started" in out.getvalue()
    assert not (tmp_path / "licence_acknowledged.json").exists()


def test_dashboard_without_a_terminal_or_the_flag_refuses_and_with_the_flag_goes_on(tmp_path):
    """celeris.webapp's main: no terminal, no flag, no variable -> the reminder, the reason, exit 2 before any port is
    bound; --show-password (no server) needs none; with --accept-license the start goes past the acknowledgement."""
    env = {k: v for k, v in os.environ.items() if k != terms.ACCEPT_ENV}
    env.update(CELERIS_CONFIG_DIR=str(tmp_path), CELERIS_DEVICE="cpu", PYTHONPATH=os.pathsep.join(sys.path))
    r = subprocess.run([sys.executable, "-m", "celeris.webapp", "--port", "8791", "--workdir", str(tmp_path / "w")],
                       env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=120)
    assert r.returncode == 2 and terms.LICENCE in " ".join(r.stdout.split()) and "--accept-license" in r.stdout, \
        r.stdout + r.stderr
    assert "Celeris dashboard on" not in r.stdout
    r = subprocess.run([sys.executable, "-m", "celeris.webapp", "--show-password"], env=env, stdin=subprocess.DEVNULL,
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stdout + r.stderr
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", "8792", "--workdir", str(tmp_path / "w"),
                          "--accept-license"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        seen = ""
        for line in p.stdout:
            seen += line
            if "Celeris dashboard on" in line:
                break
        assert "Terms acknowledged (--accept-license)" in seen and "Celeris dashboard on" in seen, seen
    finally:
        p.terminate()
        p.wait(timeout=30)


def test_dashboard_page_asks_once_per_browser(tmp_path):
    """The page shows the terms in a dialog that closes only with its button; the acknowledgement is kept by the
    browser for this version of the terms (a reload or a restart of the dashboard does not ask again), and /api/terms gives the wording of terms.py. Headless
    Chromium; skipped without playwright."""
    try:
        from playwright.sync_api import sync_playwright
    except Exception:                                   # noqa: BLE001
        pytest.skip("needs playwright")
    import socket
    import time
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp_path), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="1", PYTHONPATH=os.pathsep.join(sys.path))
    p = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--workdir", str(tmp_path / "w"),
                          "--accept-license"], env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                         stderr=subprocess.STDOUT, text=True)
    try:
        for line in p.stdout:
            if "Celeris dashboard on" in line:
                break
        time.sleep(1.5)
        try:
            with sync_playwright() as pw:
                b = pw.chromium.launch()
                pg = b.new_page()
                pg.goto(f"http://127.0.0.1:{port}/project", wait_until="domcontentloaded")
                pg.wait_for_selector("#terms-dialog", timeout=20000)
                text = pg.inner_text("#terms-dialog")
                pg.keyboard.press("Escape")
                still = pg.locator("#terms-dialog").count()
                pg.click("#terms-ok")
                gone = pg.locator("#terms-dialog").count()
                pg.reload(wait_until="domcontentloaded")
                time.sleep(2)
                again = pg.locator("#terms-dialog").count()
                api = pg.evaluate("fetch('/api/terms').then(r => r.json())")
                kept = pg.evaluate("localStorage.getItem('celeris-terms-acknowledged')")
                b.close()
        except Exception as e:                          # noqa: BLE001 - no browser installed
            pytest.skip(f"needs playwright's Chromium ({type(e).__name__})")
    finally:
        p.terminate()
        p.wait(timeout=30)
    assert "noncommercial" in text and "commercial licence" in text and "I acknowledge" in text, text
    assert still == 1 and gone == 0 and again == 0
    assert api["licence"] == terms.LICENCE and api["version"] == terms.VERSION and api["summary"] == list(terms.SUMMARY)
    assert kept == str(terms.VERSION), kept             # (no start id in it: a restarted dashboard does not ask again)


def test_a_dashboard_restarting_after_an_update_is_not_stopped(monkeypatch, tmp_path):
    """A dashboard started before the terms existed restarts itself after an update with selfupdate's RESTART_ENV
    and no ACCEPT_ENV (its code never set one): the restart is the same start and goes on (a
    dashboard had died during an update with SystemExit 2). The names agree with selfupdate's."""
    from celeris import selfupdate
    assert terms.RESTART_ENV == selfupdate.RESTART_ENV
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(terms.ACCEPT_ENV, raising=False)
    monkeypatch.delenv(terms.RESTART_ENV, raising=False)
    with pytest.raises(SystemExit):                 # a plain start with nobody at the terminal still refuses
        terms.acknowledge(False, out=io.StringIO())
    monkeypatch.setenv(terms.RESTART_ENV, json.dumps({"project": "x"}))
    out = io.StringIO()
    assert terms.acknowledge(False, out=out) == "update" and "after an update" in out.getvalue()
    assert os.environ[terms.ACCEPT_ENV] == "1"
    assert json.load(open(tmp_path / "licence_acknowledged.json", encoding="utf-8"))[-1]["how"] == "update"


def test_the_checking_browsers_acknowledgement_is_the_pages_key():
    """terms.browser_seen (the layout / check scripts' init script) writes web/terms.js's own localStorage key and this
    version: a renamed key or a new version would bring the dialog back over every checked page."""
    import json
    import re
    from pathlib import Path
    from celeris import terms
    js = (Path(terms.__file__).parent / "web" / "terms.js").read_text(encoding="utf-8")
    assert re.search(r"const KEY = '([^']+)'", js).group(1) == terms.BROWSER_KEY
    assert json.dumps(terms.VERSION) in terms.browser_seen() and json.dumps(terms.BROWSER_KEY) in terms.browser_seen()


def test_the_command_line_reminder_is_shown_once(monkeypatch, tmp_path):
    """Every `celeris ...` command printed the 11-line reminder, also after the installer or a dashboard start had
    recorded the acknowledgement. Now: the whole text at the first command of these terms, one line at later ones,
    nothing once acknowledged."""
    monkeypatch.setenv("CELERIS_CONFIG_DIR", str(tmp_path))
    monkeypatch.delenv(terms.ACCEPT_ENV, raising=False)

    def shown():
        terms.remind.done = False
        out = io.StringIO()
        terms.remind(out=out)
        return out.getvalue()
    first, later = shown(), shown()
    assert "no warranty" in first and later.count("\n") == 1 and terms.COMMERCIAL_URL in later
    terms.acknowledge(True, out=io.StringIO())
    assert shown() == ""
    monkeypatch.setattr(terms, "VERSION", "later terms")    # changed terms: the whole text again
    assert "no warranty" in shown()
