# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""A running job's page in headless Chromium against a dashboard on a temporary project (CPU, ~1 min): the run strip
follows the job by /api/project/jobstate and the log's tail, and a figure made during the run is shown by the strip
while the request for the job's file list fails; the open Plots tab asks for the list again at each poll and shows
the figure once it answers. Skipped without playwright and its Chromium."""
import base64
import os
import socket
import threading
import time

import pytest

ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNkYPhfDwAChwGA60e6kgAAAABJRU5ErkJggg==")


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=ARGS).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.fixture
def dash(tmp_path, monkeypatch):
    if not _chromium():
        pytest.skip("needs playwright and its Chromium")
    import uvicorn
    from playwright.sync_api import sync_playwright
    from celeris import scheduler, webapp
    from celeris.project import Project
    for k, v in dict(CELERIS_WEB_NO_PASSWORD="1", CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1",
                     CELERIS_UPDATE_CHECK="off").items():
        monkeypatch.setenv(k, v)
    p = Project(str(tmp_path / "prj"))
    s = p.new_job("Select", {}, [], "s")
    p.set_status(s, "finished", dict(n=1))
    j = p.new_job("Reconstruct", {}, [s.id], "r")
    p.set_status(j, "running")
    p.update_params(j, run_pid=os.getpid())             # (run "here": not reaped while the test's process lives)
    monkeypatch.setattr(scheduler, "_RUNNING_HERE", scheduler._RUNNING_HERE | {(os.path.normcase(os.path.abspath(p.root)), j.id)})
    os.makedirs(os.path.dirname(j.log_path), exist_ok=True)
    with open(j.log_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("".join(f"2026-01-01 00:00:00 line {i} of the run\n" for i in range(20000)))

    def figure(name):
        d = os.path.join(j.path, "figures")
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, name + ".tmp"), "wb") as fh:
            fh.write(PNG)
        os.replace(os.path.join(d, name + ".tmp"), os.path.join(d, name))
    figure(f"j{j.id:03d}_first.png")
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    app = webapp.create(str(tmp_path / "w"), project_dir=p.root)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    th = threading.Thread(target=server.run, daemon=True)
    th.start()
    t0 = time.monotonic()
    while not server.started and time.monotonic() - t0 < 60:
        time.sleep(0.1)
    pw = sync_playwright().start()
    b = pw.chromium.launch(args=ARGS)
    try:
        yield dict(browser=b, port=port, job=j, figure=figure)
    finally:
        b.close(); pw.stop()
        server.should_exit = True
        th.join(20)
        stop = getattr(app.state, "stop_loops", None)
        if stop:
            stop(10)


def test_new_figure_reaches_the_strip_and_then_the_plots_tab(dash):
    j = dash["job"]
    pg = dash["browser"].new_page(viewport={"width": 1400, "height": 900})
    pg.set_default_timeout(45000)
    errs, asked, fail, failed = [], [], [], []
    pg.on("pageerror", lambda e: errs.append(f"{e}\n{e.stack or ''}"))
    pg.on("request", lambda r: "/api/project/" in r.url and asked.append(r.url.split("/api/project/")[1]))

    def whole_job(route):
        if fail:                                        # (while set: every request for the whole job fails)
            failed.append(1)
            return route.abort()
        route.continue_()
    pg.route("**/api/project/job?job=*", whole_job)
    pg.goto(f"http://127.0.0.1:{dash['port']}/project#{j.name}", wait_until="domcontentloaded")
    pg.wait_for_selector("#lfig img")
    assert "first" in pg.inner_text("#lfig figcaption")
    assert "line 19999" in pg.inner_text("#llast")
    logs = [a for a in asked if a.startswith("log?")]
    assert "tail=200000" in logs[0], logs               # the strip: the log's tail, then by offset
    pg.click(".tabs button[data-t=plots]")
    pg.wait_for_function("document.querySelectorAll('#pane .fig').length === 1")
    asked.clear()
    fail.append(True)
    dash["figure"](f"j{j.id:03d}_second.png")
    # the strip shows the new figure although the Plots tab's file list cannot be read ...
    pg.wait_for_function("document.querySelector('#lfig figcaption').textContent.includes('second')")
    t0 = time.monotonic()
    while len(failed) < 2 and time.monotonic() - t0 < 40:    # ... and the list is asked again at each poll
        pg.wait_for_timeout(500)
    assert len(failed) >= 2, failed
    assert pg.evaluate("document.querySelectorAll('#pane .fig').length") == 1
    fail.clear()
    pg.wait_for_function("document.querySelectorAll('#pane .fig').length === 2")     # once it answers: in the tab
    n = sum(a.startswith("job?") for a in asked)
    pg.wait_for_timeout(8000)                           # (and then not asked again: the count is as shown)
    assert sum(a.startswith("job?") for a in asked) == n, asked
    assert any(a.startswith("jobstate?") for a in asked), asked
    assert all("tail=" not in a for a in asked if a.startswith("log?")), asked
    assert not errs, "\n".join(errs)
    pg.close()
