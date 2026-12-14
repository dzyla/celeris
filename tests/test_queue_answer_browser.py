# Copyright (c) 2026 Dawid Zyla. Part of Celeris.
# SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
# Source-available: free for noncommercial use under the PolyForm Noncommercial License 1.0.0 with the contribution
# terms of LICENSE; commercial use requires a separate written licence. See LICENSE in the repository root.

"""The job list's queue answer in headless Chromium against a dashboard on a temporary project (CPU, ~1 min): an answer
of /api/project/queue without its running / queued / waiting lists (an empty object; one cut short) is not taken as the
queue - no page error, the pulse keeps its text, and the list asks the queue again and takes the next good answer.
Before, renderPulse read queue.running.length of that answer, threw inside drawProjectList, and the poll that schedules
the next one never ran: the job list stopped following the project. Skipped without playwright and its Chromium."""
import os
import socket
import subprocess
import sys
import time

import pytest

ARGS = ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]


def _chromium():
    try:
        from playwright.sync_api import sync_playwright
        with sync_playwright() as p:
            p.chromium.launch(args=ARGS).close()
        return True
    except Exception:                                   # noqa: BLE001 - no playwright or no browser: skipped
        return False


@pytest.fixture(scope="module")
def dash(tmp_path_factory):
    if not _chromium():
        pytest.skip("needs playwright and its Chromium")
    from playwright.sync_api import sync_playwright
    from test_dashboard_nav import _project
    tmp = tmp_path_factory.mktemp("queueanswer")
    root = str(tmp / "prj")
    _project(root)
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    env = dict(os.environ, CELERIS_CONFIG_DIR=str(tmp / "cfg"), CELERIS_DEVICE="cpu", CELERIS_WEB_NO_PASSWORD="1",
               CELERIS_TERMS_DIALOG="0", CELERIS_ACCEPT_LICENSE="1", CELERIS_UPDATE_CHECK="off",
               PYTHONPATH=os.pathsep.join(sys.path))
    proc = subprocess.Popen([sys.executable, "-m", "celeris.webapp", "--port", str(port), "--project", root,
                             "--workdir", str(tmp / "w")], env=env, stdin=subprocess.DEVNULL,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        if "Celeris dashboard on" in line:
            break
    time.sleep(1.0)
    pw = sync_playwright().start()
    b = pw.chromium.launch(args=ARGS)
    try:
        yield dict(browser=b, port=port, root=root)
    finally:
        b.close(); pw.stop(); proc.terminate()


@pytest.mark.parametrize("bad", ["{}", '{"running": []}', '{"task": "x", "detail": "still working"}'])
def test_a_queue_answer_without_its_lists_keeps_the_list_polling(dash, bad):
    from urllib.parse import quote
    pg = dash["browser"].new_page(viewport={"width": 1400, "height": 900})
    pg.set_default_timeout(120000)
    errs = []
    pg.on("pageerror", lambda e: errs.append(f"{e}\n{e.stack or ''}"))
    asked = []

    def queue(route):
        asked.append(time.monotonic())
        if len(asked) <= 2:                             # (the first two answers: malformed; then a good one, marked)
            route.fulfill(status=200, content_type="application/json", body=bad)
        else:
            route.fulfill(status=200, content_type="application/json",
                          body='{"running": [], "queued": [], "waiting": [], "live": [], "auto_select": true, "mark": 7}')
    pg.route("**/api/project/queue*", queue)
    pg.goto(f"http://127.0.0.1:{dash['port']}/project?project={quote(dash['root'])}", wait_until="domcontentloaded")
    pg.wait_for_function("typeof jobs !== 'undefined' && jobs.length > 0 && !!document.querySelector('#pulse')")
    # the list asks again (4 s after a refused answer) and takes the next good one
    deadline = time.monotonic() + 60
    while len(asked) < 3 and time.monotonic() < deadline:
        pg.wait_for_timeout(500)
    assert len(asked) >= 3, f"the job list stopped asking for the queue after {len(asked)} answers"
    assert asked[2] - asked[1] < 10, f"asked again {asked[2] - asked[1]:.1f} s after a refused answer (a retry: 4 s)"
    pg.wait_for_function("queue.mark === 7 && /idle/.test(document.querySelector('#pulse').textContent)")   # (taken)
    assert not errs, "\n".join(errs)
    pg.close()
